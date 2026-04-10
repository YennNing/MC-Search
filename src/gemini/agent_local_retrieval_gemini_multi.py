#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, base64
import re
import json
import argparse
import threading
from typing import Tuple, List, Dict, Optional, Any, Union
from collections import defaultdict

import numpy as np
import torch
from tqdm import tqdm
import faiss
from visual_bge.modeling import Visualized_BGE
import requests
from io import BytesIO
from PIL import Image
from concurrent.futures import ThreadPoolExecutor, as_completed

_turns_stat = {}
_turns_lock = threading.Lock()


# ========== Gemini ==========
from google.genai import Client, types

SYS_PROMPT = """You are a helpful multimodal QA assistant that works with a external text knowledge base and a external image knowledge base.
You must use the knowledge from the external knowledge I provided. You must NOT retrieve by yourself. You can only answer based on the retrieved local context that I give to you.
In the "Search" step, You can call "Image Retrieval with Input Image" to seek the information of the image (its caption), "Text Retrieval" with a specific query to fetch the pertinent document content, "Image Retrieval with Text Query" to fetch a pertinent image and its caption related to the entered keywords.

Follow this protocol strictly:

<Thought>
Analyze the original question and decide the next minimal sub-question that can be solved in one step.

<Sub-Question>
Write one sub-question that should be solved in one step (no references).

<Search>
Choose exactly ONE of:
- Image Retrieval with Text Query: <your concise query for local KB>
- Text Retrieval: <your concise query for local KB>
- Image Retrieval with Input Image
- No Retrieval

... (the block <Thought>/<Sub-Question>/<Search> can repeat zero or more times) ...

<Thought>
Integrate the retrieved content and reason to the final answer.

<End>
Final Answer: <one-sentence answer to the original question>

Extra notes:
1) Encourage not to generate the answer in the first shot. Do not search by yourself. The user will perform search after you provide the query. The local text knowledge base contains short factual passages ("facts"). Retrieval returns at most ONE passage each time.
2) Your answer must be grounded ONLY in the content returned after your <Search> steps.
3) If the retrieved context is insufficient, continue with more <Thought>/<Sub-Question>/<Search> rounds.
4) Keep every step concise; do not include citations or URLs.
5) Do not hallucinate; if not enough info is retrieved, say you cannot answer.

Input Question: {QUESTION}
"""

_thread_local = threading.local()
def get_gemini_client() -> Client:
    cli = getattr(_thread_local, "gemini_client", None)
    if cli is None:
        assert GEMINI_API_KEY, "Please set GEMINI_API_KEY in environment."
        cli = Client()
        _thread_local.gemini_client = cli
    return cli

# ===================== Wikimedia Utilities =====================

WIKIMEDIA_THUMB_STEPS = [20, 40, 60, 120, 250, 330, 500, 960, 1280, 1920, 3840]

WIKIMEDIA_HEADERS = {
    "User-Agent": "https://mc-search-project.github.io/; xuyingn2@illinois.edu",
    "Accept": "image/webp,image/png,image/jpeg,image/*,*/*;q=0.8",
}

def _snap_to_wikimedia_thumb_size(url: str) -> str:
    """Replace non-standard size in Wikimedia thumbnail URL with the nearest valid size."""
    match = re.search(r'/(\d+)px-([^/]+)$', url)
    if not match:
        return url
    requested = int(match.group(1))
    filename  = match.group(2)
    snapped = next((s for s in WIKIMEDIA_THUMB_STEPS if s >= requested), WIKIMEDIA_THUMB_STEPS[-1])
    if snapped == requested:
        return url
    new_url = re.sub(r'/\d+px-([^/]+)$', f'/{snapped}px-{filename}', url)
    # print(f"[Wikimedia] Snap thumbnail size {requested}px → {snapped}px")
    return new_url

def _maybe_snap(url: str) -> str:
    if "upload.wikimedia.org" in url and "/thumb/" in url:
        return _snap_to_wikimedia_thumb_size(url)
    return url

# ---------- Basic Utilities ----------
def l2_normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-12
    return mat / norms

def safe_write(file_path: str, data: dict):
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    with threading.Lock():
        with open(file_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(data, ensure_ascii=False) + "\n")

def _load_ordered_id_list(mapping_path: str) -> List[str]:
    with open(mapping_path, "r", encoding="utf-8") as f:
        m = json.load(f)
    if isinstance(m, list):
        return m
    return [sid for _, sid in sorted(((int(k), v) for k, v in m.items()), key=lambda x: x[0])]

# ---- Change 1: add Wikimedia headers + snap in url_to_base64 ----
def url_to_base64(url: str) -> str:
    try:
        url = _maybe_snap(url)
        resp = requests.get(url, headers=WIKIMEDIA_HEADERS, timeout=10)
        resp.raise_for_status()
        return base64.b64encode(resp.content).decode("utf-8")
    except Exception as e:
        print(f"⚠️ Image download failed {url}: {e}")
        return ""

def build_kb_index(
    emb_path_or_dir: str,
    mapping_path: str,
    mmap: bool = True
) -> Tuple[faiss.IndexFlatIP, List[str], int]:
    id_list = _load_ordered_id_list(mapping_path)

    if os.path.isdir(emb_path_or_dir):
        npy_files = [f for f in os.listdir(emb_path_or_dir) if f.endswith(".npy")]
        if not npy_files:
            raise RuntimeError(f"No .npy under {emb_path_or_dir}")
        emb_list = []
        dim = None
        for sid in id_list:
            vec = np.load(os.path.join(emb_path_or_dir, f"{sid}.npy")).astype("float32")
            if dim is None: dim = vec.shape[0]
            emb_list.append(vec)
        mat = np.stack(emb_list, axis=0)
    else:
        mat = np.load(emb_path_or_dir, mmap_mode="r" if mmap else None).astype("float32")
        if mat.ndim != 2:
            raise ValueError(f"Expected 2D matrix in {emb_path_or_dir}, got shape {mat.shape}")
        if len(id_list) != mat.shape[0]:
            raise ValueError(f"Row count mismatch: embeddings {mat.shape[0]} vs mapping {len(id_list)}")

    mat = l2_normalize(mat)
    dim = mat.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(mat)
    return index, id_list, dim

def load_sid2fact(all_docs_file: str) -> Dict[str, str]:
    sid2fact: Dict[str, str] = {}
    try:
        with open(all_docs_file, "r", encoding="utf-8") as fin:
            first = fin.read(1); fin.seek(0)
            if first == "[":
                arr = json.load(fin)
                for obj in arr:
                    sid = obj.get("snippet_id"); fact = obj.get("fact")
                    if sid and fact: sid2fact[sid] = fact
            else:
                for line in fin:
                    try:
                        obj = json.loads(line)
                        sid = obj.get("snippet_id"); fact = obj.get("fact")
                        if sid and fact: sid2fact[sid] = fact
                    except Exception:
                        pass
    except Exception as e:
        raise RuntimeError(f"Failed to load facts from {all_docs_file}: {e}")
    if not sid2fact:
        raise RuntimeError(f"No facts found in {all_docs_file}")
    return sid2fact

# ---------- Local Text Retriever (top-1) ----------
class LocalRetriever:
    def __init__(
        self,
        doc_emb_dir: str,
        all_docs_file: str,
        bge_weight: str,
        bge_name: str = "BAAI/bge-base-en-v1.5",
        device: Optional[str] = None,
        score_threshold: float = 0.0,
    ):
        emb_path = os.path.join(doc_emb_dir, "docs_embeddings.npy")
        mapping_path = os.path.join(doc_emb_dir, "doc_index2snippet.json")
        self.index, self.sid_list, self.dim = build_kb_index(emb_path, mapping_path)
        self.sid_lookup = np.array(self.sid_list)
        self.sid2fact = load_sid2fact(all_docs_file)

        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.encoder = Visualized_BGE(model_name_bge=bge_name, model_weight=bge_weight).to(device)
        self.encoder.eval()
        torch.set_grad_enabled(False)

        self.score_threshold = score_threshold

    def encode_query(self, text: str) -> np.ndarray:
        with torch.no_grad():
            q = self.encoder.encode(text=text)
        q = q.cpu().numpy().astype("float32")
        q = l2_normalize(q)
        return q

    def top1(self, query_text: str) -> Tuple[List[str], List[str], float]:
        try:
            q = self.encode_query(query_text)
            D, I = self.index.search(q, 1)
            idx = int(I[0][0]); score = float(D[0][0])
            if idx < 0 or score < self.score_threshold:
                return [], [], 0.0
            sid = self.sid_lookup[idx]
            fact = self.sid2fact.get(sid, "")
            if not fact: return [], [], 0.0
            return [fact], [sid], score
        except Exception as e:
            print(f"[Retriever] search error: {e}")
            return [], [], 0.0

# ---------- Local Image Retriever ----------
class LocalImageRetriever:
    def __init__(
        self,
        img_emb_dir: str,
        cap_emb_dir: str,
        image_captions_file: str,
        image_id2path_file: Optional[str],
        bge_weight: str,
        bge_name: str = "BAAI/bge-base-en-v1.5",
        device: Optional[str] = None,
        score_threshold: float = 0.0,
        topk: int = 5,
    ):
        img_emb_path = os.path.join(img_emb_dir, "img_embeddings.npy")
        img_map_path = os.path.join(img_emb_dir, "img_index2imageid.json")
        self.img_index, self.img_ids, self.img_dim = build_kb_index(img_emb_path, img_map_path)
        self.img_ids_np = np.array(self.img_ids)

        cap_emb_path = os.path.join(cap_emb_dir, "cap_embeddings.npy")
        cap_map_path = os.path.join(cap_emb_dir, "cap_index2imageid.json")
        self.cap_index, self.cap_ids, self.cap_dim = build_kb_index(cap_emb_path, cap_map_path)
        self.cap_ids_np = np.array(self.cap_ids)

        with open(image_captions_file, "r", encoding="utf-8") as f:
            image_id2caption = json.load(f)
        self.image_id2caption = {item['image_id']: item['title'] for item in image_id2caption}
        self.image_id2path: Dict[str, str] = {}
        if image_id2path_file and os.path.exists(image_id2path_file):
            with open(image_id2path_file, "r", encoding="utf-8") as f:
                image_id2path = json.load(f)
        self.image_id2path = {item['image_id']: item['imgUrl'] for item in image_id2path}

        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.encoder = Visualized_BGE(model_name_bge=bge_name, model_weight=bge_weight).to(device)
        self.encoder.eval()
        torch.set_grad_enabled(False)

        self.score_threshold = score_threshold
        self.topk = topk

    def encode_text(self, text: str) -> np.ndarray:
        with torch.no_grad():
            q = self.encoder.encode(text=text)
        q = q.cpu().numpy().astype("float32")
        return l2_normalize(q)

    def encode_image(self, image_path: str) -> np.ndarray:
        with torch.no_grad():
            q = self.encoder.encode(image=image_path)
        q = q.cpu().numpy().astype("float32")
        return l2_normalize(q)

    # ---- Change 2: add snap + Wikimedia headers in search_with_input_image ----
    def search_with_input_image(self, image_path: str) -> Dict[str, Any]:
        """Use the input image to retrieve Top-1 from the image embedding index; return image_id, score, caption, and image_path"""
        try:
            image_path = _maybe_snap(image_path)
            r = requests.get(image_path, headers=WIKIMEDIA_HEADERS, timeout=12)
            r.raise_for_status()
            img = Image.open(BytesIO(r.content)).convert("RGB")
            temp_path = os.path.join("images", "input_image.png")
            os.makedirs(os.path.dirname(temp_path), exist_ok=True)
            img.save(temp_path, format="PNG")
            q = self.encode_image(temp_path)
            D, I = self.img_index.search(q, 1)
            idx = int(I[0][0]); score = float(D[0][0])
            if idx < 0 or score < self.score_threshold:
                return {}
            image_id = self.img_ids_np[idx].item() if isinstance(self.img_ids_np[idx], np.generic) else self.img_ids_np[idx]
            cap = self.image_id2caption.get(int(image_id), "")
            print(f"[ImageRetriever] search_with_input_image: image_id={image_id}, caption={cap}")
            path = self.image_id2path.get(int(image_id), "")
            return {"image_id": image_id, "score": score, "caption": cap, "image_path": path}
        except Exception as e:
            print(f"[ImageRetriever] search_with_input_image error: {e}")
            return {}

    def search_with_text_query(self, query_text: str) -> Dict[str, Any]:
        try:
            q = self.encode_text(query_text)

            D_img, I_img = self.img_index.search(q, self.topk)
            img_hits = []
            for rank in range(min(self.topk, I_img.shape[1])):
                idx = int(I_img[0][rank]); score = float(D_img[0][rank])
                if idx >= 0:
                    img_id = self.img_ids_np[idx].item() if isinstance(self.img_ids_np[idx], np.generic) else self.img_ids_np[idx]
                    img_hits.append((img_id, score))

            D_cap, I_cap = self.cap_index.search(q, self.topk)
            cap_hits = []
            for rank in range(min(self.topk, I_cap.shape[1])):
                idx = int(I_cap[0][rank]); score = float(D_cap[0][rank])
                if idx >= 0:
                    img_id = self.cap_ids_np[idx].item() if isinstance(self.cap_ids_np[idx], np.generic) else self.cap_ids_np[idx]
                    cap_hits.append((img_id, score))

            bucket: Dict[str, List[float]] = defaultdict(list)
            for iid, s in img_hits:
                bucket[iid].append(s)
            for iid, s in cap_hits:
                bucket[iid].append(s)

            if not bucket:
                return {}

            best_id, best_score = None, -1e9
            for iid, scores in bucket.items():
                avg = sum(scores) / len(scores)
                if avg > best_score:
                    best_score = avg
                    best_id = iid

            if best_id is None or best_score < self.score_threshold:
                return {}

            cap = self.image_id2caption.get(best_id, "")
            path = self.image_id2path.get(best_id, "")
            return {"image_id": best_id, "score": float(best_score), "caption": cap, "image_path": path}
        except Exception as e:
            print(f"[ImageRetriever] search_with_text_query error: {e}")
            return {}

# ---------- Gemini Conversation ----------
GEMINI_MODEL   = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

def _decode_data_uri_to_part(uri: str) -> Optional[types.Part]:
    try:
        if not uri.startswith("data:"):
            return None
        head, b64 = uri.split(",", 1)
        mime = head.split(";")[0].split(":", 1)[1] if ";" in head else "image/jpeg"
        raw = base64.b64decode(b64)
        return types.Part.from_bytes(data=raw, mime_type=mime)
    except Exception as e:
        print(f"[Gemini] decode data URI failed: {e}")
        return None

# ---- Change 3: add snap + Wikimedia headers + Content-Type fix in _http_url_to_part ----
def _http_url_to_part(url: str) -> Optional[types.Part]:
    try:
        url = _maybe_snap(url)
        r = requests.get(url, headers=WIKIMEDIA_HEADERS, timeout=20)
        r.raise_for_status()
        mime = r.headers.get("Content-Type", "").split(";")[0].strip()  # Strip charset and other extra params
        if not mime.startswith("image/"):
            lu = url.lower()
            if   lu.endswith(".png"):  mime = "image/png"
            elif lu.endswith(".webp"): mime = "image/webp"
            elif lu.endswith(".gif"):  mime = "image/gif"
            elif lu.endswith(".bmp"):  mime = "image/bmp"
            else:                       mime = "image/jpeg"
        return types.Part.from_bytes(data=r.content, mime_type=mime)
    except Exception as e:
        print(f"[Gemini] download image failed: {e}")
        return None

def _messages_to_contents(messages: List[Dict[str, Any]]) -> List[Union[str, types.Part]]:
    contents: List[Union[str, types.Part]] = []
    for m in messages:
        c = m.get("content")
        if c is None:
            continue
        if isinstance(c, str):
            contents.append(c)
        elif isinstance(c, list):
            for part in c:
                ptype = part.get("type")
                if ptype == "text":
                    contents.append(part.get("text", ""))
                elif ptype == "image_url":
                    url = (part.get("image_url") or {}).get("url", "")
                    if not url:
                        continue
                    if url.startswith("data:"):
                        img_part = _decode_data_uri_to_part(url)
                    elif url.startswith(("http://", "https://")):
                        img_part = _http_url_to_part(url)
                    else:
                        img_part = None
                    if img_part:
                        contents.append(img_part)
        else:
            contents.append(str(c))
    return contents

def gemini_call(client: Client, model: str, messages: List[Dict[str, Any]], max_tokens: int = 512) -> str:
    contents = _messages_to_contents(messages)
    for attempt in range(3):
        try:
            resp = client.models.generate_content(
                model=model,
                contents=contents,
            )
            if getattr(resp, "text", None):
                return resp.text.strip()
            try:
                cand = resp.candidates[0]
                p0 = cand.content.parts[0]
                if hasattr(p0, "text") and p0.text:
                    return p0.text.strip()
            except Exception:
                pass
            return ""
        except Exception as e:
            print(f"[Gemini] retry on error: {type(e).__name__}: {e}")
    return ""

def parse_search_block(resp: str) -> Dict[str, Any]:
    m_img_txt = re.search(r"Image Retrieval with Text Query\s*:\s*(.+)", resp, flags=re.IGNORECASE)
    if m_img_txt:
        q = m_img_txt.group(1).strip().replace(">", "").strip().strip('"')
        return {"type": "img_text", "query": q}

    m_txt = re.search(r"Text Retrieval\s*:\s*(.+)", resp, flags=re.IGNORECASE)
    if m_txt:
        q = m_txt.group(1).strip().replace(">", "").strip().strip('"')
        return {"type": "text", "query": q}

    if re.search(r"Image Retrieval with Input Image", resp, flags=re.IGNORECASE):
        return {"type": "img_input"}

    if re.search(r"No Retrieval", resp, flags=re.IGNORECASE):
        return {"type": "none"}

    return {"type": "none"}

def extract_final_answer(resp: str) -> Optional[str]:
    if "Final Answer" not in resp:
        return None
    return resp.split("Final Answer:")[-1].strip()

def vqa_agent_local_gemini(
    client: Client,
    gemini_model: str,
    retriever: LocalRetriever,
    image_retriever: Optional[LocalImageRetriever],
    question: str,
    input_image_urls: Optional[List[str]],
    max_turns: int = 8,
    max_tokens: int = 512,
):
    sys_text = SYS_PROMPT.format(QUESTION=question)
    messages = [{"role": "system", "content": sys_text}]
    messages_record = [{"role": "system", "content": sys_text}]

    pat_any     = re.compile(r"\b(?:image|images|picture|pictures|photo|photos)\b", flags=re.I)
    pat_plural  = re.compile(r"\b(?:images|pictures|photos)\b", flags=re.I)

    question_mentions_image  = bool(pat_any.search(question))
    question_mentions_plural = bool(pat_plural.search(question))

    begin_parts: List[Dict[str, Any]] = [{"type": "text", "text": "Begin."}]
    begin_record: List[Dict[str, Any]] = [{"type": "text", "text": "Begin."}]

    if question_mentions_image and input_image_urls:
        max_init_images = 2 if (question_mentions_plural and len(input_image_urls) >= 2) else 1
        for url in input_image_urls[:max_init_images]:
            if isinstance(url, str) and url.startswith(("http://", "https://")):
                b64 = url_to_base64(url)
                if b64:
                    begin_parts.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
                    begin_record.append({"type": "image_url", "image_url": {"url": url}})

    messages.append({"role": "user", "content": begin_parts})
    messages_record.append({"role": "user", "content": begin_record})

    response = gemini_call(client, gemini_model, messages, max_tokens=max_tokens)
    messages.append({"role": "assistant", "content": response})
    messages_record.append({"role": "assistant", "content": response})

    turns = 0
    last_image_hit: Dict[str, Any] = {}

    while turns < max_turns:
        fa = extract_final_answer(response)
        if fa is not None:
            print(f"[ProcessItem] turns={turns}")
            return fa, messages_record, last_image_hit, turns

        intent = parse_search_block(response)
        itype = intent.get("type", "none")

        if itype == "text":
            q_txt = intent.get("query", "")
            facts, sids, score = retriever.top1(q_txt)
            if facts:
                messages.append({"role": "user", "content": "Contents of retrieved documents:\n" + facts[0]})
                messages_record.append({"role": "user", "content": "Contents of retrieved documents:\n" + facts[0]})
            else:
                messages.append({"role": "user", "content": "No relevant information found."})
                messages_record.append({"role": "user", "content": "No relevant information found."})

        elif itype == "img_input":
            if not input_image_urls:
                messages.append({"role": "user", "content": "No input images provided. You can conduct a search with text queries for images when needed."})
                messages_record.append({"role": "user", "content": "No input images provided. You can conduct a search with text queries for images when needed."})
            else:
                parts: List[Dict[str, Any]] = [{"type": "text", "text": "Content of retrieved images (input images):"}]
                parts_record: List[Dict[str, Any]] = [{"type": "text", "text": "Content of retrieved images (input images):"}]
                MAX_FEED_IMAGES = 6
                for url in input_image_urls[:MAX_FEED_IMAGES]:
                    if isinstance(url, str) and url.startswith(("http://", "https://")):
                        b64 = url_to_base64(url)
                        if b64:
                            parts.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
                            parts_record.append({"type": "image_url", "image_url": {"url": url}})
                        if image_retriever:
                            hit = image_retriever.search_with_input_image(url)
                            print(f"[ImageRetriever] Search result for input image {url}: {hit}")
                            if hit:
                                last_image_hit = hit
                                cap = hit.get("caption", "") or "No caption provided."
                                parts.append({"type": "text", "text": f"Caption: {cap}"})
                                parts_record.append({"type": "text", "text": f"Caption: {cap}"})
                messages.append({"role": "user", "content": parts})
                messages_record.append({"role": "user", "content": parts_record})

        elif itype == "img_text":
            if image_retriever is None:
                messages.append({"role": "user", "content": "Image retriever is not available."})
                messages_record.append({"role": "user", "content": "Image retriever is not available."})
            else:
                q_txt = intent.get("query", "")
                hit = image_retriever.search_with_text_query(q_txt)
                if hit:
                    last_image_hit = hit
                    url = hit.get("image_path", "")
                    caption = hit.get("caption", "")
                    if isinstance(url, str) and url.startswith(("http://", "https://")):
                        parts = [{"type": "text", "text": "Contents of retrieved image (from text query):"}]
                        parts_record = [{"type": "text", "text": "Contents of retrieved image (from text query):"}]
                        b64 = url_to_base64(url)
                        if b64:
                            parts.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
                            parts_record.append({"type": "image_url", "image_url": {"url": url}})
                            if caption:
                                parts.append({"type": "text", "text": f"Caption: {caption}"})
                                parts_record.append({"type": "text", "text": f"Caption: {caption}"})
                        messages.append({"role": "user", "content": parts})
                        messages_record.append({"role": "user", "content": parts_record})
                    else:
                        desc = f"Retrieved Image Caption: {caption}"
                        messages.append({"role": "user", "content": "Contents of retrieved image:\n" + desc})
                        messages_record.append({"role": "user", "content": "Contents of retrieved image:\n" + desc})
                else:
                    messages.append({"role": "user", "content": "No relevant image found."})
                    messages_record.append({"role": "user", "content": "No relevant image found."})

        else:
            messages.append({"role": "user", "content": "No retrieval executed."})
            messages_record.append({"role": "user", "content": "No retrieval executed."})

        response = gemini_call(client, gemini_model, messages, max_tokens=max_tokens)
        messages.append({"role": "assistant", "content": response})
        messages_record.append({"role": "assistant", "content": response})
        turns += 1

    print(f"[ProcessItem] turns={turns}")
    return response, messages_record, last_image_hit, turns


# ---------- Batch run ----------
def process_item(
    item: dict,
    out_dir: str,
    gemini_model: str,
    retriever: LocalRetriever,
    image_retriever: Optional[LocalImageRetriever],
    image_id2path: Dict[str, str],
):
    client = get_gemini_client()
    pr = item
    output = {}

    img_ids = pr.get("image_ids") or pr.get("image_id") or None
    if img_ids is None:
        input_image_urls: List[str] = []
    else:
        if isinstance(img_ids, (str, int)):
            img_ids = [img_ids]
        input_image_urls = []
        for iid in img_ids:
            key_str = str(iid)
            key_int = None
            try:
                key_int = int(iid)
            except Exception:
                pass
            url = (
                image_id2path.get(key_str)
                or (image_id2path.get(key_int) if key_int is not None else None)
            )
            if isinstance(url, str) and url.startswith(("http://", "https://")):
                input_image_urls.append(url)

    idx = item.get("index")

    try:
        ans, conv, img_hit, turns = vqa_agent_local_gemini(
            client=client,
            gemini_model=gemini_model,
            retriever=retriever,
            image_retriever=image_retriever,
            question=pr.get("question", item.get("question", "")),
            input_image_urls=input_image_urls,
            max_turns=8
        )
        with _turns_lock:
            _turns_stat[turns] = _turns_stat.get(turns, 0) + 1
            print(f"[Turns Stat] after sample {idx}: {_turns_stat}")

    except Exception as e:
        print(f"[ProcessItem] qid={idx} error: {e}")
        ans, conv, img_hit = "", [], {}

    output["index"] = idx
    output["prediction"] = ans
    output["conversation"] = conv
    if img_hit:
        output["retrieved_image"] = img_hit

    single_out_dir = os.path.join(out_dir, "output")
    os.makedirs(single_out_dir, exist_ok=True)
    out_file = os.path.join(single_out_dir, f"{idx}.json")
    tmp_file = out_file + ".part"
    try:
        with open(tmp_file, "w", encoding="utf-8") as f:
            json.dump(output, f, ensure_ascii=False)
        os.replace(tmp_file, out_file)
    except Exception as e:
        print(f"[Write] qid={idx} write failed: {e}")
        try:
            if os.path.exists(tmp_file):
                os.remove(tmp_file)
        except Exception:
            pass

def main():
    parser = argparse.ArgumentParser(description="Local-RAG (Text + Image) QA with Gemini")
    parser.add_argument("--test_dataset",      type=str, required=True)
    parser.add_argument("--dataset_name",      type=str, required=True)
    parser.add_argument("--meta_save_path",    type=str, required=True)

    parser.add_argument("--doc_emb_dir",       type=str, required=True)
    parser.add_argument("--all_docs_file",     type=str, required=True)
    parser.add_argument("--bge_weight",        type=str, required=True)
    parser.add_argument("--bge_name",          type=str, default="BAAI/bge-base-en-v1.5")
    parser.add_argument("--score_threshold",   type=float, default=0.0)

    parser.add_argument("--img_emb_dir",         type=str, required=True)
    parser.add_argument("--cap_emb_dir",         type=str, required=True)
    parser.add_argument("--image_captions_file", type=str, required=True)
    parser.add_argument("--image_id2path_file",  type=str, required=False, default="")
    parser.add_argument("--img_topk",           type=int, default=5)

    parser.add_argument("--gemini_model",  type=str, default=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"))
    parser.add_argument("--max_workers",   type=int, default=8)

    args = parser.parse_args()
    assert GEMINI_API_KEY, "Please set GEMINI_API_KEY in environment."

    device = "cuda" if torch.cuda.is_available() else "cpu"
    retriever = LocalRetriever(
        doc_emb_dir=args.doc_emb_dir,
        all_docs_file=args.all_docs_file,
        bge_weight=args.bge_weight,
        bge_name=args.bge_name,
        device=device,
        score_threshold=args.score_threshold
    )

    image_retriever = LocalImageRetriever(
        img_emb_dir=args.img_emb_dir,
        cap_emb_dir=args.cap_emb_dir,
        image_captions_file=args.image_captions_file,
        image_id2path_file=args.image_id2path_file if args.image_id2path_file else None,
        bge_weight=args.bge_weight,
        bge_name=args.bge_name,
        device=device,
        score_threshold=args.score_threshold,
        topk=args.img_topk
    )

    image_id2path: Dict[str, str] = {}
    if args.image_id2path_file and os.path.exists(args.image_id2path_file):
        with open(args.image_id2path_file, "r", encoding="utf-8") as f:
            image_id2path = json.load(f)
    image_id2path = {item['image_id']: item['imgUrl'] for item in image_id2path}

    with open(args.test_dataset, "r", encoding="utf-8") as f:
        data = json.load(f)

    out_dir = os.path.join(args.meta_save_path, args.dataset_name)
    os.makedirs(os.path.join(out_dir, "output"), exist_ok=True)

    tasks = []
    with ThreadPoolExecutor(max_workers=max(1, int(args.max_workers))) as ex:
        for item in data:
            tasks.append(
                ex.submit(
                    process_item,
                    item,
                    out_dir,
                    args.gemini_model,
                    retriever,
                    image_retriever,
                    image_id2path
                )
            )
        for _ in tqdm(as_completed(tasks), total=len(tasks), desc="Local-RAG Gemini (multithread)"):
            pass

    print("Done. Per-sample JSONs are under:", os.path.join(out_dir, "output"))


if __name__ == "__main__":
    main()
