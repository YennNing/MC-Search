#!/usr/bin/env python3
# -*- coding: utf-8 -*-


import os
import re
import json
import argparse
import threading
from typing import Tuple, List, Dict, Optional, Any, Union
from collections import defaultdict
from uuid import uuid4
from io import BytesIO

import base64
import numpy as np
import torch
from tqdm import tqdm
import faiss
import requests
from PIL import Image
from concurrent.futures import ThreadPoolExecutor, as_completed

# Qwen2-VL (HF official)
from transformers import Qwen2VLForConditionalGeneration, AutoTokenizer, AutoProcessor
# from transformers import Qwen2_5_VLForConditionalGeneration, AutoTokenizer, AutoProcessor
from qwen_vl_utils import process_vision_info

# Local vector retriever (same interface as previous versions)
from visual_bge.modeling import Visualized_BGE


# =================== Globals ===================
_turns_stat: Dict[int, int] = {}
_turns_lock = threading.Lock()

# ===================== Wikimedia Utilities =====================
WIKIMEDIA_THUMB_STEPS = [20, 40, 60, 120, 250, 330, 500, 960, 1280, 1920, 3840]

WIKIMEDIA_HEADERS = {
    "User-Agent": "https://mc-search-project.github.io/; xuyingn2@illinois.edu",
    "Accept": "image/webp,image/png,image/jpeg,image/*,*/*;q=0.8",
}

def _snap_to_wikimedia_thumb_size(url: str) -> str:
    """Replace non-standard size in Wikimedia thumbnail URL with the nearest valid size."""
    match = re.search(r"/(\d+)px-([^/]+)$", url)
    if not match:
        return url
    requested = int(match.group(1))
    filename = match.group(2)
    snapped = next((s for s in WIKIMEDIA_THUMB_STEPS if s >= requested), WIKIMEDIA_THUMB_STEPS[-1])
    if snapped == requested:
        return url
    return re.sub(r"/\d+px-([^/]+)$", f"/{snapped}px-{filename}", url)

def _maybe_snap(url: str) -> str:
    if "upload.wikimedia.org" in url and "/thumb/" in url:
        return _snap_to_wikimedia_thumb_size(url)
    return url

# =================== Utils ===================
def l2_normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-12
    return mat / norms

def _load_ordered_id_list(mapping_path: str) -> List[Union[str, int]]:
    with open(mapping_path, "r", encoding="utf-8") as f:
        m = json.load(f)
    if isinstance(m, list):
        return m
    return [sid for _, sid in sorted(((int(k), v) for k, v in m.items()), key=lambda x: x[0])]

def build_kb_index(
    emb_path_or_dir: str,
    mapping_path: str,
    mmap: bool = True
) -> Tuple[faiss.IndexFlatIP, List[Union[str, int]], int]:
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
                    sid = obj.get("snippet_id") or obj.get("sid") or obj.get("id") or obj.get("doc_id")
                    fact = obj.get("fact") or obj.get("text") or obj.get("content") or obj.get("passage")
                    if sid and fact: sid2fact[str(sid)] = str(fact)
            else:
                for line in fin:
                    try:
                        obj = json.loads(line)
                        sid = obj.get("snippet_id") or obj.get("sid") or obj.get("id") or obj.get("doc_id")
                        fact = obj.get("fact") or obj.get("text") or obj.get("content") or obj.get("passage")
                        if sid and fact: sid2fact[str(sid)] = str(fact)
                    except Exception:
                        pass
    except Exception as e:
        raise RuntimeError(f"Failed to load facts from {all_docs_file}: {e}")
    if not sid2fact:
        raise RuntimeError(f"No facts found in {all_docs_file}")
    return sid2fact

def download_image_as_pil(url: str, timeout: int = 12) -> Optional[Image.Image]:
    try:
        url = _maybe_snap(url)
        r = requests.get(url, headers=WIKIMEDIA_HEADERS, timeout=timeout)
        r.raise_for_status()
        return Image.open(BytesIO(r.content)).convert("RGB")
    except Exception as e:
        print(f"⚠️ Image download failed {url}: {e}")
        return None

def url_to_data_uri(url: str, timeout: float = 15.0) -> str:
    """Download an HTTP(S) image URL and encode it as data:image;base64,... for model input only."""
    url = _maybe_snap(url)
    r = requests.get(url, headers=WIKIMEDIA_HEADERS, timeout=timeout)
    r.raise_for_status()
    data = r.content
    mime = r.headers.get("Content-Type", "") or "image/jpeg"
    if not mime.startswith("image/"):
        mime = "image/jpeg"
    b64 = base64.b64encode(data).decode("utf-8")
    return f"data:{mime};base64,{b64}"

# =================== Local Text Retriever ===================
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
        self.sid_lookup = np.array(self.sid_list, dtype=object)
        self.sid2fact = load_sid2fact(all_docs_file)

        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.encoder = Visualized_BGE(model_name_bge=bge_name, model_weight=bge_weight).to(device)
        self.encoder.eval()
        torch.set_grad_enabled(False)

        self.score_threshold = score_threshold
        self._enc_lock = threading.Lock()

    def encode_query(self, text: str) -> np.ndarray:
        with self._enc_lock:
            with torch.no_grad():
                q = self.encoder.encode(text=text)
        q = q.cpu().numpy().astype("float32")
        return l2_normalize(q)

    def top1(self, query_text: str) -> Tuple[List[str], List[str], float]:
        try:
            q = self.encode_query(query_text)
            D, I = self.index.search(q, 1)
            idx = int(I[0][0]); score = float(D[0][0])
            if idx < 0 or score < self.score_threshold:
                return [], [], 0.0
            sid = str(self.sid_lookup[idx])
            fact = self.sid2fact.get(sid, "")
            if not fact: return [], [], 0.0
            return [fact], [sid], score
        except Exception as e:
            print(f"[Retriever] search error: {e}")
            return [], [], 0.0

# =================== Local Image Retriever ===================
class LocalImageRetriever:
    """
    Dual-index retriever (image embeddings + caption embeddings), supporting:
      1) Input image -> top-1 retrieval from image index
      2) Text query -> top-K from image and caption indexes, aggregate by image_id
         with average score, then select global top-1
    """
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
        # Image embedding index
        img_emb_path = os.path.join(img_emb_dir, "img_embeddings.npy")
        img_map_path = os.path.join(img_emb_dir, "img_index2imageid.json")
        self.img_index, self.img_ids, self.img_dim = build_kb_index(img_emb_path, img_map_path)
        self.img_ids_np = np.array(self.img_ids, dtype=object)

        # Caption embedding index
        cap_emb_path = os.path.join(cap_emb_dir, "cap_embeddings.npy")
        cap_map_path = os.path.join(cap_emb_dir, "cap_index2imageid.json")
        self.cap_index, self.cap_ids, self.cap_dim = build_kb_index(cap_emb_path, cap_map_path)
        self.cap_ids_np = np.array(self.cap_ids, dtype=object)

        # image_id -> caption
        with open(image_captions_file, "r", encoding="utf-8") as f:
            captions_obj = json.load(f)
        if isinstance(captions_obj, dict):
            tmp = {}
            for k, v in captions_obj.items():
                if isinstance(v, dict):
                    tmp[int(k)] = v.get("title", "")
                else:
                    tmp[int(k)] = str(v)
            self.image_id2caption = tmp
        else:
            self.image_id2caption = {int(item['image_id']): item.get('title', "") for item in captions_obj}

        # image_id -> url/path
        self.image_id2path: Dict[int, str] = {}
        if image_id2path_file and os.path.exists(image_id2path_file):
            with open(image_id2path_file, "r", encoding="utf-8") as f:
                path_obj = json.load(f)
            if isinstance(path_obj, dict):
                tmp = {}
                for k, v in path_obj.items():
                    if isinstance(v, dict):
                        tmp[int(k)] = v.get("imgUrl", "") or v.get("url", "") or v.get("image_url", "") or v.get("image_path", "")
                    else:
                        tmp[int(k)] = str(v)
                self.image_id2path = tmp
            else:
                self.image_id2path = {int(item['image_id']): (item.get('imgUrl', "") or item.get("url","")) for item in path_obj}

        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.encoder = Visualized_BGE(model_name_bge=bge_name, model_weight=bge_weight).to(device)
        self.encoder.eval()
        torch.set_grad_enabled(False)

        self.score_threshold = score_threshold
        self.topk = topk
        self._enc_lock = threading.Lock()

    def encode_text(self, text: str) -> np.ndarray:
        with self._enc_lock:
            with torch.no_grad():
                q = self.encoder.encode(text=text)
        q = q.cpu().numpy().astype("float32")
        return l2_normalize(q)

    def encode_image_path(self, image_path: str) -> np.ndarray:
        with self._enc_lock:
            with torch.no_grad():
                q = self.encoder.encode(image=image_path)  # expects local path
        q = q.cpu().numpy().astype("float32")
        return l2_normalize(q)

    def search_with_input_image(self, image_url: str) -> Dict[str, Any]:
        """Download input image to a unique temp file before encoding."""
        try:
            image_url = _maybe_snap(image_url)
            r = requests.get(image_url, headers=WIKIMEDIA_HEADERS, timeout=12)
            r.raise_for_status()
            img = Image.open(BytesIO(r.content)).convert("RGB")
            os.makedirs("images", exist_ok=True)
            temp_path = os.path.join("images", f"input_{uuid4().hex}.png")
            img.save(temp_path, format="PNG")

            q = self.encode_image_path(temp_path)
            try:
                os.remove(temp_path)
            except Exception:
                pass

            D, I = self.img_index.search(q, 1)
            idx = int(I[0][0]); score = float(D[0][0])
            if idx < 0 or score < self.score_threshold:
                return {}
            image_id_raw = self.img_ids_np[idx]
            image_id = int(image_id_raw) if not isinstance(image_id_raw, (int, np.integer)) else int(image_id_raw)
            cap = self.image_id2caption.get(image_id, "")
            path = self.image_id2path.get(image_id, "")
            print(f"[ImageRetriever] search_with_input_image: image_id={image_id}, caption={cap}")
            return {"image_id": image_id, "score": score, "caption": cap, "image_path": path}
        except Exception as e:
            print(f"[ImageRetriever] search_with_input_image error: {e}")
            return {}

    def search_with_text_query(self, query_text: str) -> Dict[str, Any]:
        """Text -> retrieve top-K from image/caption indexes, aggregate by image_id, return global top-1."""
        try:
            q = self.encode_text(query_text)

            # Image index
            D_img, I_img = self.img_index.search(q, self.topk)
            img_hits = []
            for rank in range(min(self.topk, I_img.shape[1])):
                idx = int(I_img[0][rank]); score = float(D_img[0][rank])
                if idx >= 0:
                    img_id_raw = self.img_ids_np[idx]
                    img_id = int(img_id_raw) if not isinstance(img_id_raw, (int, np.integer)) else int(img_id_raw)
                    img_hits.append((img_id, score))

            # Caption index
            D_cap, I_cap = self.cap_index.search(q, self.topk)
            cap_hits = []
            for rank in range(min(self.topk, I_cap.shape[1])):
                idx = int(I_cap[0][rank]); score = float(D_cap[0][rank])
                if idx >= 0:
                    img_id_raw = self.cap_ids_np[idx]
                    img_id = int(img_id_raw) if not isinstance(img_id_raw, (int, np.integer)) else int(img_id_raw)
                    cap_hits.append((img_id, score))

            bucket: Dict[int, List[float]] = defaultdict(list)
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
            return {"image_id": int(best_id), "score": float(best_score), "caption": cap, "image_path": path}
        except Exception as e:
            print(f"[ImageRetriever] search_with_text_query error: {e}")
            return {}

# =================== Agent protocol ===================
SYS_PROMPT = """You are a helpful QA assistant that collaborates with a USER-SIDE external retriever and a USER-SIDE external text knowledge base over multiple turns.

HARD RULES (read carefully and obey exactly):
1) You DO NOT have retrieval or browsing capability. You MUST NOT fabricate or summarize any retrieval results.
2) You MUST NEVER write anything that looks like a user/retreiver message or a search return. In particular, DO NOT write lines starting with:
   "Contents of retrieved documents:", URLs, citations, or any pseudo-results.
3) You collaborate with a USER-SIDE retriever and a USER-SIDE text KB. You cannot browse or retrieve yourself.

FORMAT CONTRACT (STRICT):
- Every assistant message MUST start with these three blocks in order:
  1) <Thought>
  2) <Sub-Question>
  3) <Search>
- In the final turn ONLY, use:
  <Thought>
  <End>
  Final Answer: <one-sentence answer>

RULES:
1)Do NOT output <End> or "Final Answer:" until I have supplied a message starting with "Contents of retrieved".
- If you need information, output ONLY the <Search> block (and optionally <Thought>/<Sub-Question>) and STOP. Do not include <End>.
2) Never fabricate retrieval results or write anything resembling user/KV output (e.g., “Contents of retrieved documents:”).
3) <Search> MUST be exactly one of:
    - Image Retrieval with Text Query: <your concise query for local KB>
    - Text Retrieval: <your concise query for local KB>
    - Image Retrieval with Input Image
    - No Retrieval
4) If any required block is missing or out of order, your output is INVALID and will be rejected and you must re-emit.
5) Keep <Thought> to one short sentence (≤12 words). Do not include citations or URLs.
6) Use “No Retrieval” only if the user has already provided all needed passages in this chat.
Input Question: {QUESTION}
"""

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

# =================== Qwen2-VL backend ===================
_QWEN_MODEL = None
_QWEN_PROCESSOR = None
_QWEN_TOKENIZER = None
_backend_lock = threading.Lock()

def qwen_init(model_id: str, attn_impl: Optional[str] = None, dtype: str = "auto"):
    global _QWEN_MODEL, _QWEN_PROCESSOR, _QWEN_TOKENIZER
    with _backend_lock:
        kw = {"torch_dtype": "auto", "device_map": "auto"}
        if dtype == "bfloat16":
            kw["torch_dtype"] = torch.bfloat16
        elif dtype == "float16":
            kw["torch_dtype"] = torch.float16
        if attn_impl:
            kw["attn_implementation"] = attn_impl

        _QWEN_MODEL = Qwen2VLForConditionalGeneration.from_pretrained(
            model_id, **kw
        )
        _QWEN_PROCESSOR = AutoProcessor.from_pretrained(model_id)
        _QWEN_TOKENIZER = AutoTokenizer.from_pretrained(model_id)

def qwen_generate(messages_runtime: List[Dict[str, Any]], max_new_tokens: int = 128) -> str:
    """
    Run inference with the official Qwen interface:
      - Image fields in messages_runtime must be data:image;base64,... (ensured by this script)
      - Do not write base64 messages to output JSON; use URL-based messages_record instead
    """
    with _backend_lock:
        text = _QWEN_PROCESSOR.apply_chat_template(
            messages_runtime, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages_runtime)
        inputs = _QWEN_PROCESSOR(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        inputs = inputs.to(_QWEN_MODEL.device)
        generated_ids = _QWEN_MODEL.generate(**inputs, max_new_tokens=max_new_tokens)
        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = _QWEN_PROCESSOR.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        return (output_text[0] if output_text else "").strip()

# =================== Message helpers ===================
def add_user_text(msgs: List[Dict[str, Any]], text: str):
    msgs.append({"role": "user", "content": [{"type": "text", "text": text}]})

def add_user_images_runtime(msgs: List[Dict[str, Any]], urls: List[str],
                            header_text: Optional[str] = None, captions: Optional[List[str]] = None):
    """For runtime inference only: convert URLs to data:image;base64 and append to messages."""
    content: List[Dict[str, Any]] = []
    if header_text:
        content.append({"type": "text", "text": header_text})
    for i, url in enumerate(urls):
        if isinstance(url, str) and url.startswith(("http://", "https://")):
            try:
                data_uri = url_to_data_uri(url)
                content.append({"type": "image", "image": data_uri})
                if captions and i < len(captions) and captions[i]:
                    content.append({"type": "text", "text": f"Caption: {captions[i]}"})
            except Exception as e:
                print(f"[base64] fail {url}: {e}")
                continue
    if content:
        msgs.append({"role": "user", "content": content})

def add_user_images_record(msgs: List[Dict[str, Any]], urls: List[str],
                           header_text: Optional[str] = None, captions: Optional[List[str]] = None):
    """For output recording only: keep URLs, never write base64."""
    content: List[Dict[str, Any]] = []
    if header_text:
        content.append({"type": "text", "text": header_text})
    for i, url in enumerate(urls):
        if isinstance(url, str) and url.startswith(("http://", "https://")):
            content.append({"type": "image", "image": url})
            if captions and i < len(captions) and captions[i]:
                content.append({"type": "text", "text": f"Caption: {captions[i]}"})
    if content:
        msgs.append({"role": "user", "content": content})

# =================== Agent (single sample) ===================
def vqa_agent_local_qwen(
    retriever: LocalRetriever,
    image_retriever: Optional[LocalImageRetriever],
    question: str,
    input_image_urls: Optional[List[str]],
    max_turns: int = 8,
    max_new_tokens: int = 128,
):
    sys_text = SYS_PROMPT.format(QUESTION=question)

    # Dual tracks: runtime (for model, includes base64) and record (for output, keeps URLs).
    messages_runtime: List[Dict[str, Any]] = [{"role": "system", "content": [{"type": "text", "text": sys_text}]}]
    messages_record:  List[Dict[str, Any]] = [{"role": "system", "content": [{"type": "text", "text": sys_text}]}]

    # Opening behavior: if question mentions images, attach 1-2 sample images first.
    pat_any     = re.compile(r"\b(?:image|images|picture|pictures|photo|photos)\b", flags=re.I)
    pat_plural  = re.compile(r"\b(?:images|pictures|photos)\b", flags=re.I)
    question_mentions_image  = bool(pat_any.search(question or ""))
    question_mentions_plural = bool(pat_plural.search(question or ""))

    begin_runtime: List[Dict[str, Any]] = [{"type": "text", "text": "Begin."}]
    begin_record:  List[Dict[str, Any]] = [{"type": "text", "text": "Begin."}]

    if question_mentions_image and input_image_urls:
        max_init = 2 if (question_mentions_plural and len(input_image_urls) >= 2) else 1
        urls0 = input_image_urls[:max_init]

        tmp_rt: List[Dict[str, Any]] = []
        add_user_images_runtime(tmp_rt, urls0)
        if tmp_rt:
            begin_runtime.extend(tmp_rt[0]["content"])

        tmp_rd: List[Dict[str, Any]] = []
        add_user_images_record(tmp_rd, urls0)
        if tmp_rd:
            begin_record.extend(tmp_rd[0]["content"])

    messages_runtime.append({"role": "user", "content": begin_runtime})
    messages_record.append({"role": "user", "content": begin_record})

    # First generation
    response = qwen_generate(messages_runtime, max_new_tokens=max_new_tokens)
    messages_runtime.append({"role": "assistant", "content": [{"type": "text", "text": response}]})
    messages_record.append({"role": "assistant", "content": response})

    turns = 0
    last_image_hit: Dict[str, Any] = {}

    while turns < max_turns:
        fa = extract_final_answer(response)
        if fa is not None:
            return fa, messages_record, last_image_hit, turns

        intent = parse_search_block(response)
        itype = intent.get("type", "none")

        if itype == "text":
            q_txt = intent.get("query", "")
            facts, sids, score = retriever.top1(q_txt)
            if facts:
                add_user_text(messages_runtime, "Contents of retrieved documents:\n" + facts[0])
                messages_record.append({"role": "user", "content": "Contents of retrieved documents:\n" + facts[0]})
            else:
                add_user_text(messages_runtime, "No relevant information found.")
                messages_record.append({"role": "user", "content": "No relevant information found."})

        elif itype == "img_input":
            if not input_image_urls:
                add_user_text(messages_runtime, "No input images provided. You can conduct a search with text queries for images when needed.")
                messages_record.append({"role": "user", "content": "No input images provided. You can conduct a search with text queries for images when needed."})
            else:
                header = "Content of retrieved images (input images):"
                caps: List[str] = []
                if image_retriever:
                    for url in input_image_urls:
                        hit = image_retriever.search_with_input_image(url)
                        if hit:
                            last_image_hit = hit
                            caps.append(hit.get("caption", "") or "")
                        else:
                            caps.append("")
                add_user_images_runtime(messages_runtime, input_image_urls, header_text=header, captions=caps)
                add_user_images_record(messages_record,  input_image_urls, header_text=header, captions=caps)

        elif itype == "img_text":
            if image_retriever is None:
                add_user_text(messages_runtime, "Image retriever is not available.")
                messages_record.append({"role": "user", "content": "Image retriever is not available."})
            else:
                q_txt = intent.get("query", "")
                hit = image_retriever.search_with_text_query(q_txt)
                if hit:
                    last_image_hit = hit
                    url = hit.get("image_path", "")
                    cap = hit.get("caption", "")
                    if isinstance(url, str) and url.startswith(("http://", "https://")):
                        add_user_images_runtime(messages_runtime, [url], header_text="Contents of retrieved image (from text query):", captions=[cap] if cap else None)
                        add_user_images_record(messages_record,  [url], header_text="Contents of retrieved image (from text query):", captions=[cap] if cap else None)
                    else:
                        add_user_text(messages_runtime, "Contents of retrieved image:\nRetrieved Image Caption: " + cap)
                        messages_record.append({"role": "user", "content": "Contents of retrieved image:\nRetrieved Image Caption: " + cap})
                else:
                    add_user_text(messages_runtime, "No relevant image found.")
                    messages_record.append({"role": "user", "content": "No relevant image found."})

        else:
            add_user_text(messages_runtime, "No retrieval executed.")
            messages_record.append({"role": "user", "content": "No retrieval executed."})

        # Next turn
        response = qwen_generate(messages_runtime, max_new_tokens=max_new_tokens)
        messages_runtime.append({"role": "assistant", "content": [{"type": "text", "text": response}]})
        messages_record.append({"role": "assistant", "content": response})
        turns += 1

    return response, messages_record, last_image_hit, turns

# =================== Batch runner ===================
def process_item(
    item: dict,
    out_dir: str,
    retriever: LocalRetriever,
    image_retriever: Optional[LocalImageRetriever],
    image_id2path: Dict[Union[int, str], str],
    max_new_tokens: int,
):
    pr = item
    output: Dict[str, Any] = {}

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
                input_image_urls.append(_maybe_snap(url))

    idx = item.get("index")

    try:
        ans, conv, img_hit, turns = vqa_agent_local_qwen(
            retriever=retriever,
            image_retriever=image_retriever,
            question=pr.get("question", item.get("question", "")),
            input_image_urls=input_image_urls,
            max_turns=8,
            max_new_tokens=max_new_tokens
        )
        with _turns_lock:
            _turns_stat[turns] = _turns_stat.get(turns, 0) + 1
            print(f"[Turns Stat] after sample {idx}: {_turns_stat}")
    except Exception as e:
        print(f"[ProcessItem] qid={idx} error: {e}")
        ans, conv, img_hit = "", [], {}

    output["index"] = idx
    output["prediction"] = ans
    output["conversation"] = conv        # Record track contains URLs only (no base64)
    if img_hit:
        output["retrieved_image"] = img_hit  # {"image_id","image_path","caption","score"}

    # Write one file per sample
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

    parser = argparse.ArgumentParser(description="Local-RAG (Text + Image) QA with Qwen2-VL-7B-Instruct")
    parser.add_argument("--test_dataset", type=str, required=True)    # JSON array
    parser.add_argument("--dataset_name", type=str, required=True)
    parser.add_argument("--meta_save_path", type=str, required=True)

    # Text KB
    parser.add_argument("--doc_emb_dir", type=str, required=True)
    parser.add_argument("--all_docs_file", type=str, required=True)
    parser.add_argument("--bge_weight", type=str, required=True)
    parser.add_argument("--bge_name", type=str, default="BAAI/bge-base-en-v1.5")
    parser.add_argument("--score_threshold", type=float, default=0.0)

    # Image KB
    parser.add_argument("--img_emb_dir", type=str, required=True, help="dir with img_embeddings.npy & img_index2imageid.json")
    parser.add_argument("--cap_emb_dir", type=str, required=True, help="dir with cap_embeddings.npy & cap_index2imageid.json")
    parser.add_argument("--image_captions_file", type=str, required=True, help="JSON list OR dict for {image_id: caption/title}")
    parser.add_argument("--image_id2path_file", type=str, required=False, default="", help="JSON list OR dict for {image_id: url}")
    parser.add_argument("--img_topk", type=int, default=5)

    # Qwen2-VL backend/model
    parser.add_argument("--model_id", type=str, default="Qwen/Qwen2-VL-7B-Instruct")
    parser.add_argument("--attn_impl", type=str, default="", help="e.g., flash_attention_2")
    parser.add_argument("--dtype", type=str, default="auto", choices=["auto", "bfloat16", "float16"])
    parser.add_argument("--max_new_tokens", type=int, default=128)

    # Concurrency
    parser.add_argument("--max_workers", type=int, default=8)

    args = parser.parse_args()

    # Initialize Qwen2-VL
    qwen_init(args.model_id, attn_impl=args.attn_impl or None, dtype=args.dtype)

    # Local text retriever
    device = "cuda" if torch.cuda.is_available() else "cpu"
    retriever = LocalRetriever(
        doc_emb_dir=args.doc_emb_dir,
        all_docs_file=args.all_docs_file,
        bge_weight=args.bge_weight,
        bge_name=args.bge_name,
        device=device,
        score_threshold=args.score_threshold
    )

    # Local image retriever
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

    # Load image_id -> url (supports list or dict format)
    image_id2path: Dict[Union[int, str], str] = {}
    if args.image_id2path_file and os.path.exists(args.image_id2path_file):
        with open(args.image_id2path_file, "r", encoding="utf-8") as f:
            obj = json.load(f)
        if isinstance(obj, dict):
            for k, v in obj.items():
                if isinstance(v, dict):
                    image_id2path[k] = v.get("imgUrl", "") or v.get("url","") or v.get("image_url","") or v.get("image_path","")
                else:
                    image_id2path[k] = str(v)
        else:
            image_id2path = {it.get("image_id"): (it.get("imgUrl", "") or it.get("url","")) for it in obj}

    # Data
    with open(args.test_dataset, "r", encoding="utf-8") as f:
        data = json.load(f)  # JSON array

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
                    retriever,
                    image_retriever,
                    image_id2path,
                    args.max_new_tokens
                )
            )
        for _ in tqdm(as_completed(tasks), total=len(tasks), desc=f"Local-RAG (Qwen2-VL)"):
            pass

    print("Done. Per-sample JSONs are under:", os.path.join(out_dir, "output"))

if __name__ == "__main__":
    main()
