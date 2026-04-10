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

# ========== OpenAI (GPT) ==========
from openai import OpenAI, APIError, RateLimitError, APITimeoutError

# ---------- GPT Prompt (local retrieval version, covers both image retrieval modes) ----------
SYS_PROMPT = """You are a helpful multimodal QA assistant that works with a LOCAL text knowledge base and a LOCAL image knowledge base.
You must NOT use any outside knowledge. You can only answer based on the retrieved local context.
In the "Search" step, You can use "Local Image Retrieval with Input Image" to seek the information of the image (its caption), "Local Text Retrieval" with a specific query to fetch the pertinent document content, "Local Image Retrieval with Text Query" to fetch a pertinent image and its caption related to the entered keywords.

Follow this protocol strictly:

<Thought>
Analyze the original question and decide the next minimal sub-question that can be solved in one step.

<Sub-Question>
Write one sub-question that should be solved in one step (no references).

<Search>
Choose exactly ONE of:
- Local Image Retrieval with Text Query: <your concise query for local KB>
- Local Text Retrieval: <your concise query for local KB>
- Local Image Retrieval with Input Image
- No Retrieval

... (the block <Thought>/<Sub-Question>/<Search> can repeat zero or more times) ...

<Thought>
Integrate the retrieved content and reason to the final answer.

<End>
Final Answer: <one-sentence answer to the original question>

Extra notes:
1) The local text knowledge base contains short factual passages ("facts"). Retrieval returns at most ONE passage each time.
2) Your answer must be grounded ONLY in the content returned after your <Search> steps.
3) If the retrieved context is insufficient, continue with more <Thought>/<Sub-Question>/<Search> rounds.
4) Keep every step concise; do not include citations or URLs.
5) Do not hallucinate; if not enough info is retrieved, say you cannot answer.

Input Question: {QUESTION}
"""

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
        self.encoder = Visualized_BGE(
            model_name_bge=bge_name,
            model_weight=bge_weight
        ).to(device)
        self.encoder.eval()
        torch.set_grad_enabled(False)

        self.score_threshold = score_threshold

    def encode_query(self, text: str) -> np.ndarray:
        with torch.no_grad():
            q = self.encoder.encode(text=text)  # torch [1, D]
        q = q.cpu().numpy().astype("float32")
        q = l2_normalize(q)
        return q

    def top1(self, query_text: str) -> Tuple[List[str], List[str], float]:
        try:
            q = self.encode_query(query_text)  # [1, D]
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
    """
    Manages two indexes:
      - image embedding index (image embeddings)
      - image caption embedding index (caption embeddings)
    Supports two retrieval modes:
      1) Input image -> retrieve in image index
      2) Text query -> search image and caption indexes, merge by image_id with average score, and choose global Top-1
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
        # image embedding index
        img_emb_path = os.path.join(img_emb_dir, "img_embeddings.npy")
        img_map_path = os.path.join(img_emb_dir, "img_index2imageid.json")
        self.img_index, self.img_ids, self.img_dim = build_kb_index(img_emb_path, img_map_path)
        self.img_ids_np = np.array(self.img_ids)

        # caption embedding index
        cap_emb_path = os.path.join(cap_emb_dir, "cap_embeddings.npy")
        cap_map_path = os.path.join(cap_emb_dir, "cap_index2imageid.json")
        self.cap_index, self.cap_ids, self.cap_dim = build_kb_index(cap_emb_path, cap_map_path)
        self.cap_ids_np = np.array(self.cap_ids)

        # image_id -> caption / path
        with open(image_captions_file, "r", encoding="utf-8") as f:
            image_id2caption = json.load(f)
        self.image_id2caption = {item['image_id']: item['title'] for item in image_id2caption}
        self.image_id2path: Dict[str, str] = {}
        if image_id2path_file and os.path.exists(image_id2path_file):
            with open(image_id2path_file, "r", encoding="utf-8") as f:
                image_id2path = json.load(f)
        self.image_id2path = {item['image_id']: item['imgUrl'] for item in image_id2path}

        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.encoder = Visualized_BGE(
            model_name_bge=bge_name,
            model_weight=bge_weight
        ).to(device)
        self.encoder.eval()
        torch.set_grad_enabled(False)

        self.score_threshold = score_threshold
        self.topk = topk

    # ---- Encoding ----
    def encode_text(self, text: str) -> np.ndarray:
        with torch.no_grad():
            q = self.encoder.encode(text=text)  # [1, D]
        q = q.cpu().numpy().astype("float32")
        return l2_normalize(q)

    def encode_image(self, image_path: str) -> np.ndarray:
        with torch.no_grad():
            q = self.encoder.encode(image=image_path)  # [1, D] compatible with Visualized_BGE image input
        q = q.cpu().numpy().astype("float32")
        return l2_normalize(q)

    # ---- Retrieval ----
    def search_with_input_image(self, image_path: str) -> Dict[str, Any]:
        """Use input image to retrieve Top-1 from image embedding index; return image_id, score, caption, image_path (the matched one)."""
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
        """
        Text -> retrieve TopK from image and caption indexes, merge by image_id, and **average** scores,
        then select the global best Top-1.
        """
        try:
            q = self.encode_text(query_text)

            # image index
            D_img, I_img = self.img_index.search(q, self.topk)
            img_hits = []
            for rank in range(min(self.topk, I_img.shape[1])):
                idx = int(I_img[0][rank]); score = float(D_img[0][rank])
                if idx >= 0:
                    img_id = self.img_ids_np[idx].item() if isinstance(self.img_ids_np[idx], np.generic) else self.img_ids_np[idx]
                    img_hits.append((img_id, score))

            # caption index
            D_cap, I_cap = self.cap_index.search(q, self.topk)
            cap_hits = []
            for rank in range(min(self.topk, I_cap.shape[1])):
                idx = int(I_cap[0][rank]); score = float(D_cap[0][rank])
                if idx >= 0:
                    img_id = self.cap_ids_np[idx].item() if isinstance(self.cap_ids_np[idx], np.generic) else self.cap_ids_np[idx]
                    cap_hits.append((img_id, score))

            # Fusion (average score)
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

# ---------- GPT Conversation ----------
def gpt_call(client: OpenAI, model: str, messages: List[Dict], max_tokens: int = 512) -> str:
    for _ in range(3):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0.0,
                max_tokens=max_tokens,
            )
            return resp.choices[0].message.content or ""
        except (RateLimitError, APITimeoutError, APIError) as e:
            print(f"[GPT] retry on error: {type(e).__name__}: {e}")
        except Exception as e:
            print(f"[GPT] error: {e}")
            break
    return ""

def parse_search_block(resp: str) -> Dict[str, Any]:
    """
    Parse <Search>, returns:
      {"type": "text", "query": "..."}  → Local Text Retrieval
      {"type": "img_text", "query": "..."}  → Local Image Retrieval with Text Query
      {"type": "img_input"}  → Local Image Retrieval with Input Image
      {"type": "none"}       → No Retrieval / unrecognized
    """
    # Prefer matching image retrieval with text query first
    m_img_txt = re.search(r"Local Image Retrieval with Text Query\s*:\s*(.+)", resp, flags=re.IGNORECASE)
    if m_img_txt:
        q = m_img_txt.group(1).strip().replace(">", "").strip().strip('"')
        return {"type": "img_text", "query": q}

    # Then match text retrieval
    m_txt = re.search(r"Local Text Retrieval\s*:\s*(.+)", resp, flags=re.IGNORECASE)
    if m_txt:
        q = m_txt.group(1).strip().replace(">", "").strip().strip('"')
        return {"type": "text", "query": q}

    # Match input-image retrieval
    if re.search(r"Local Image Retrieval with Input Image", resp, flags=re.IGNORECASE):
        return {"type": "img_input"}

    # No retrieval
    if re.search(r"No Retrieval", resp, flags=re.IGNORECASE):
        return {"type": "none"}

    return {"type": "none"}

def extract_final_answer(resp: str) -> Optional[str]:
    if "Final Answer" not in resp:
        return None
    return resp.split("Final Answer:")[-1].strip()

def vqa_agent_local_gpt(
    client: OpenAI,
    gpt_model: str,
    retriever: LocalRetriever,
    image_retriever: Optional[LocalImageRetriever],
    question: str,
    input_image_urls: Optional[List[str]],   # ← changed to multi-image URL list
    max_turns: int = 8
):
    sys_text = SYS_PROMPT.format(QUESTION=question)
    messages = [{"role": "system", "content": sys_text}]

    # -- Opening logic: only attach sample images when the question mentions images --
    # Keywords: image/images, picture/pictures, photo/photos (case-insensitive)
    pat_any     = re.compile(r"\b(?:image|images|picture|pictures|photo|photos)\b", flags=re.I)
    pat_plural  = re.compile(r"\b(?:images|pictures|photos)\b", flags=re.I)

    question_mentions_image  = bool(pat_any.search(question))
    question_mentions_plural = bool(pat_plural.search(question))

    begin_parts: List[Dict[str, Any]] = [{"type": "text", "text": "Begin."}]

    if question_mentions_image and input_image_urls:
        # If plural and at least two images exist => 2 images, otherwise 1
        max_init_images = 2 if (question_mentions_plural and len(input_image_urls) >= 2) else 1

        for url in input_image_urls[:max_init_images]:
            if isinstance(url, str) and url.startswith(("http://", "https://")):
                # begin_parts.append({"type": "image_url", "image_url": {"url": url}})
                b64 = url_to_base64(url)
                if b64:
                    begin_parts.append({
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{b64}"}
                    })

    messages.append({"role": "user", "content": begin_parts})

    # First GPT call
    response = gpt_call(client, gpt_model, messages, max_tokens=512)
    messages.append({"role": "assistant", "content": response})

    turns = 0
    last_image_hit: Dict[str, Any] = {}

    while turns < max_turns:
        fa = extract_final_answer(response)
        if fa is not None:
            return fa, messages, last_image_hit

        intent = parse_search_block(response)
        itype = intent.get("type", "none")

        # === Dispatch among three retrieval types ===
        if itype == "text":
            q_txt = intent.get("query", "")
            facts, sids, score = retriever.top1(q_txt)
            if facts:
                messages.append({"role": "user", "content": "Contents of retrieved documents:\n" + facts[0]})
            else:
                messages.append({"role": "user", "content": "No relevant information found."})

        elif itype == "img_input":
            # Feed sample-provided images to the model; if none, provide a hint message
            if not input_image_urls:
                messages.append({"role": "user", "content": "No input images provided. You can conduct a search with text queries for images when needed."})
            else:
                parts: List[Dict[str, Any]] = [{"type": "text", "text": "Content of retrieved images (input images):"}]
                MAX_FEED_IMAGES = 6
                for url in input_image_urls[:MAX_FEED_IMAGES]:
                    if isinstance(url, str) and url.startswith(("http://", "https://")):
                        b64 = url_to_base64(url)
                        if b64:
                            parts.append({
                                "type": "image_url",
                                "image_url": {"url": f"data:image/jpeg;base64,{b64}"}
                            })
                        if image_retriever:
                            hit = image_retriever.search_with_input_image(url)
                            print(f"[ImageRetriever] Search result for input image {url}: {hit}")
                            if hit:
                                last_image_hit = hit  # record the last hit
                                cap = hit.get("caption", "") or "No caption provided."
                                parts.append({"type": "text", "text": f"Caption: {cap}"})
                messages.append({"role": "user", "content": parts})
                            

        elif itype == "img_text":
            # Text-to-image retrieval (average similarity over image and caption embeddings)
            if image_retriever is None:
                messages.append({"role": "user", "content": "Image retriever is not available."})
            else:
                q_txt = intent.get("query", "")
                hit = image_retriever.search_with_text_query(q_txt)
                if hit:
                    last_image_hit = hit
                    url = hit.get("image_path", "")
                    caption = hit.get("caption", "")
                    if isinstance(url, str) and url.startswith(("http://", "https://")):
                        parts = [{"type": "text", "text": "Contents of retrieved image (from text query):"}]
                        b64 = url_to_base64(url)
                        if b64:
                            parts.append({
                                "type": "image_url",
                                "image_url": {"url": f"data:image/jpeg;base64,{b64}"}
                            })
                            if caption:
                                parts.append({"type": "text", "text": f"Caption: {caption}"})
                        messages.append({"role": "user", "content": parts})
                    else:
                        # If no usable URL, return text description only (rare; URL usually exists)
                        desc = f"Retrieved Image Caption: {caption}"
                        messages.append({"role": "user", "content": "Contents of retrieved image:\n" + desc})
                else:
                    messages.append({"role": "user", "content": "No relevant image found."})

        else:
            messages.append({"role": "user", "content": "No retrieval executed."})

        # Next round
        response = gpt_call(client, gpt_model, messages, max_tokens=512)
        messages.append({"role": "assistant", "content": response})
        turns += 1

    return response, messages, last_image_hit


# ---------- Batch run ----------
def process_item(
    item: dict,
    out_dir: str,
    client: OpenAI,
    gpt_model: str,
    retriever: LocalRetriever,
    image_retriever: Optional[LocalImageRetriever],
    image_id2path: Dict[str, str],
):
    # Prepare input_image_path for input-image retrieval (if sample has image_id)
    input_image_path = None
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

    # Logging
    print(f"[ProcessItem] qid={item.get('index')} images={len(input_image_urls)}")
    
    try:
        ans, conv, img_hit = vqa_agent_local_gpt(
            client=client,
            gpt_model=gpt_model,
            retriever=retriever,
            image_retriever=image_retriever,
            question=pr.get("question", item.get("question", "")),
            input_image_urls=input_image_urls,
            max_turns=8
        )
    except Exception as e:
        print(f"[ProcessItem] qid={item.get('index')} error: {e}")
        ans, conv, img_hit = "", [], {}

    # Write back
    output["index"] = item.get("index")
    output["prediction"] = ans
    output["conversation"] = conv
    if img_hit:
        output["retrieved_image"] = img_hit  # {"image_id","image_path","caption","score"}

    out_path = os.path.join(out_dir, "output.jsonl")
    safe_write(out_path, output)

def main():
    parser = argparse.ArgumentParser(description="Local-RAG (Text + Image) QA with GPT")
    parser.add_argument("--test_dataset", type=str, required=True)    # .jsonl
    parser.add_argument("--dataset_name", type=str, required=True)
    parser.add_argument("--meta_save_path", type=str, required=True)

    # Text KB
    parser.add_argument("--doc_emb_dir", type=str, required=True)
    parser.add_argument("--all_docs_file", type=str, required=True)
    parser.add_argument("--bge_weight", type=str, required=True)
    parser.add_argument("--bge_name", type=str, default="BAAI/bge-base-en-v1.5")
    parser.add_argument("--score_threshold", type=float, default=0.0)

    # Image KB (added)
    parser.add_argument("--img_emb_dir", type=str, required=True, help="dir with img_embeddings.npy & img_index2imageid.json")
    parser.add_argument("--cap_emb_dir", type=str, required=True, help="dir with cap_embeddings.npy & cap_index2imageid.json")
    parser.add_argument("--image_captions_file", type=str, required=True, help="JSON {image_id: caption}")
    parser.add_argument("--image_id2path_file", type=str, required=False, default="", help="JSON {image_id: /abs/path/to/image}")
    parser.add_argument("--img_topk", type=int, default=5)

    # GPT
    parser.add_argument("--gpt_model", type=str, default="gpt-4o-mini")
    # Read OpenAI API key from OPENAI_API_KEY or pass directly

    args = parser.parse_args()

    # OpenAI client
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
    if not OPENAI_API_KEY:
        print("Error: OPENAI_API_KEY is not set")
        exit(1)
    client = OpenAI(api_key=OPENAI_API_KEY)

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

    # Load image_id->path (for input-image retrieval to get real path from sample)
    image_id2path: Dict[str, str] = {}
    if args.image_id2path_file and os.path.exists(args.image_id2path_file):
        with open(args.image_id2path_file, "r", encoding="utf-8") as f:
            image_id2path = json.load(f)
    image_id2path = {item['image_id']: item['imgUrl'] for item in image_id2path}

    # Data
    with open(args.test_dataset, "r", encoding="utf-8") as f:
        data = json.load(f)

    out_dir = os.path.join(args.meta_save_path, args.dataset_name)
    os.makedirs(out_dir, exist_ok=True)

    for item in tqdm(data, desc="Local-RAG GPT (Text+Image)"):
        process_item(item, out_dir, client, args.gpt_model, retriever, image_retriever, image_id2path)

    print("Done.")

if __name__ == "__main__":
    main()
