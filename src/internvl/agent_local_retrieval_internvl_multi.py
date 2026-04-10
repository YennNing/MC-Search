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

import numpy as np
import torch
from tqdm import tqdm
import faiss
from visual_bge.modeling import Visualized_BGE
import requests
from PIL import Image
from concurrent.futures import ThreadPoolExecutor, as_completed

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

# ========== Local helpers ==========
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
                    sid = obj.get("snippet_id"); fact = obj.get("fact")
                    if sid and fact: sid2fact[str(sid)] = fact
            else:
                for line in fin:
                    try:
                        obj = json.loads(line)
                        sid = obj.get("snippet_id"); fact = obj.get("fact")
                        if sid and fact: sid2fact[str(sid)] = fact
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
                        tmp[int(k)] = v.get("imgUrl", "")
                    else:
                        tmp[int(k)] = str(v)
                self.image_id2path = tmp
            else:
                self.image_id2path = {int(item['image_id']): item.get('imgUrl', "") for item in path_obj}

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
        """Download input image to a unique temp file before encoding to avoid race conditions."""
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


# =================== InternVL Official Backends ===================
# ---- lmdeploy backend ----
_LMDEPLOY_PIPE = None
_IMAGE_TOKEN = None
def _lmdeploy_init(model_id: str, session_len: int = 32768, tp: int = 1):
    global _LMDEPLOY_PIPE, _IMAGE_TOKEN
    from lmdeploy import pipeline, PytorchEngineConfig
    from lmdeploy.vl.constants import IMAGE_TOKEN
    _IMAGE_TOKEN = IMAGE_TOKEN
    _LMDEPLOY_PIPE = pipeline(model_id, backend_config=PytorchEngineConfig(session_len=session_len, tp=tp))

def _lmdeploy_generate(prompt: str, images: List[Image.Image]) -> str:
    assert _LMDEPLOY_PIPE is not None, "lmdeploy pipeline not initialized"
    resp = _LMDEPLOY_PIPE((prompt, images))
    return getattr(resp, "text", "").strip()

# ---- HuggingFace backend ----
_HF_MODEL = None
_HF_TOKENIZER = None
_HF_GENCFG = None
def _hf_init(model_id: str, torch_dtype: str = "bfloat16", use_flash_attn: bool = True, max_new_tokens: int = 128, do_sample: bool = True):
    global _HF_MODEL, _HF_TOKENIZER, _HF_GENCFG
    from transformers import AutoModel, AutoTokenizer
    dtype = torch.bfloat16 if torch_dtype == "bfloat16" else torch.float16
    _HF_MODEL = AutoModel.from_pretrained(
        model_id,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        use_flash_attn=use_flash_attn,
        trust_remote_code=True
    ).eval().cuda()
    _HF_TOKENIZER = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True, use_fast=False)
    _HF_GENCFG = dict(max_new_tokens=max_new_tokens, do_sample=do_sample)

def _hf_generate(prompt: str, images: List[Image.Image]) -> str:
    assert _HF_MODEL is not None and _HF_TOKENIZER is not None, "HF InternVL not initialized"
    # InternVL2.5 usually exposes model.chat(tokenizer, images=<list>, question=<str>, generation_config=<dict>)
    try:
        out = _HF_MODEL.chat(_HF_TOKENIZER, images=images, question=prompt, generation_config=_HF_GENCFG)
        if isinstance(out, (list, tuple)) and len(out) > 0:
            # Some implementations return (text, history)
            if isinstance(out[0], str):
                return out[0].strip()
        if isinstance(out, str):
            return out.strip()
        return str(out)
    except Exception as e:
        print(f"[HF] generate error: {e}")
        return ""


def parse_search_block(resp: str) -> Dict[str, Any]:
    """
    Parse only the last <Search>...</Search> block, then infer retrieval type.
    Query is truncated before newline or '<', with tags and smart quotes removed.
    """
    def _sanitize(s: str) -> str:
        s = re.sub(r"<[^>]+>", " ", s)            # Remove any <tag>
        s = s.replace("“", '"').replace("”", '"').replace("’", "'")
        s = re.sub(r"\s+", " ", s)
        return s.strip().strip('"').strip("'")

    # 1) Locate the inner text of the last <Search> ... </Search> block first.
    blocks = list(re.finditer(r"<Search>\s*(.*?)\s*</Search>", resp, flags=re.I | re.S))
    inner = blocks[-1].group(1) if blocks else resp  # Fallback to full response when no tag exists.

    # 2) Match the four commands in order; truncate query at newline or '<'.
    m = re.search(r"^\s*Image Retrieval with Text Query\s*:\s*([^\n<]+)", inner, flags=re.I | re.M)
    if m:
        return {"type": "img_text", "query": _sanitize(m.group(1))}

    m = re.search(r"^\s*Text Retrieval\s*:\s*([^\n<]+)", inner, flags=re.I | re.M)
    if m:
        return {"type": "text", "query": _sanitize(m.group(1))}

    if re.search(r"Image Retrieval with Input Image", inner, flags=re.I):
        return {"type": "img_input"}

    if re.search(r"No Retrieval", inner, flags=re.I):
        return {"type": "none"}

    return {"type": "none"}


def extract_final_answer(resp: str) -> Optional[str]:
    if "Final Answer" not in resp:
        return None
    return resp.split("Final Answer:")[-1].strip()

def _flatten_messages_to_internvl_prompt_and_images(
    messages: List[Dict[str, Any]],
    backend: str
) -> Tuple[str, List[Image.Image]]:
    """
    Convert internal messages (text + image_url) into:
      - prompt: numbered 'Image-i: <IMG>' lines + concatenated plain text
      - images: ordered PIL.Image list matching numbering

    Rules:
    - For each image, append a line 'Image-k: <IMAGE_TOKEN>' (lmdeploy) or 'Image-k: <image>' (HF).
    - Concatenate text line by line across system/user/assistant to preserve dialogue context.
    """
    texts: List[str] = []
    imgs: List[Image.Image] = []
    img_count = 0

    image_token = "<image>"  # for HF
    if backend == "lmdeploy":
        assert _IMAGE_TOKEN is not None, "IMAGE_TOKEN not set"
        image_token = _IMAGE_TOKEN

    for m in messages:
        c = m.get("content")
        if isinstance(c, str):
            if c.strip():
                texts.append(c.strip())
        elif isinstance(c, list):
            # May contain {"type":"text"} and {"type":"image_url"} entries.
            line_texts: List[str] = []
            for p in c:
                if p.get("type") == "text":
                    t = p.get("text", "")
                    if t.strip():
                        line_texts.append(t.strip())
                elif p.get("type") == "image_url":
                    url = (p.get("image_url") or {}).get("url", "")
                    if url:
                        # Always download to PIL first, then pass PIL to backend.
                        # This avoids backend internal URL loaders bypassing Wikimedia snapping logic.
                        im = download_image_as_pil(url)
                        if im is not None:
                            img_count += 1
                            imgs.append(im)
                            texts.append(f"Image-{img_count}: {image_token}")
            if line_texts:
                texts.append("\n".join(line_texts))
        else:
            if c:
                texts.append(str(c))

    prompt = "\n".join(texts).strip()
    return prompt, imgs

# =================== Agent (single sample) ===================
def vqa_agent_local_internvl(
    backend: str,
    retriever: LocalRetriever,
    image_retriever: Optional[LocalImageRetriever],
    question: str,
    input_image_urls: Optional[List[str]],
    max_turns: int = 8,
):
    sys_text = SYS_PROMPT.format(QUESTION=question)
    messages = [{"role": "system", "content": sys_text}]
    messages_record = [{"role": "system", "content": sys_text}]

    # Opening behavior: if the question mentions images, attach 1-2 sample images first.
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
                safe_url = _maybe_snap(url)
                begin_parts.append({"type": "image_url", "image_url": {"url": safe_url}})
                begin_record.append({"type": "image_url", "image_url": {"url": safe_url}})

    messages.append({"role": "user", "content": begin_parts})
    messages_record.append({"role": "user", "content": begin_record})

    # First generation
    prompt, images = _flatten_messages_to_internvl_prompt_and_images(messages, backend=backend)
    response = internvl_generate(backend, prompt, images)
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
                parts = [{"type": "text", "text": "Captions of retrieved images (from input images):"}]      # <-- CHANGED
                parts_record = [{"type": "text", "text": "Captions of retrieved images (from input images):"}]  # <-- CHANGED
                MAX_FEED_IMAGES = 6
                for url in input_image_urls[:MAX_FEED_IMAGES]:
                    if isinstance(url, str) and url.startswith(("http://", "https://")):
                        hit = image_retriever.search_with_input_image(url)
                        print(f"[ImageRetriever] Search result for input image {url}: {hit}")
                        if hit:
                            last_image_hit = hit
                            cap = hit.get("caption", "") or "No caption provided."
                            parts.append({"type": "text", "text": f"Caption: {cap}"})          # <-- only caption
                            parts_record.append({"type": "text", "text": f"Caption: {cap}"})   # <-- only caption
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
                        safe_url = _maybe_snap(url)
                        parts = [{"type": "text", "text": "Contents of retrieved image (from text query):"}]
                        parts_record = [{"type": "text", "text": "Contents of retrieved image (from text query):"}]
                        parts.append({"type": "image_url", "image_url": {"url": safe_url}})
                        parts_record.append({"type": "image_url", "image_url": {"url": safe_url}})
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

        # Next turn
        prompt, images = _flatten_messages_to_internvl_prompt_and_images(messages, backend=backend)
        response = internvl_generate(backend, prompt, images)
        messages.append({"role": "assistant", "content": response})
        messages_record.append({"role": "assistant", "content": response})
        turns += 1

    print(f"[ProcessItem] turns={turns}")
    return response, messages_record, last_image_hit, turns

# =================== Inference dispatch ===================
_backend_lock = threading.Lock()  # Avoid backend init/inference race conditions.

def internvl_init(backend: str, model_id: str, **kwargs):
    backend = backend.lower()
    with _backend_lock:
        if backend == "lmdeploy":
            # kwargs: session_len, tp
            _lmdeploy_init(model_id, session_len=kwargs.get("session_len", 32768), tp=kwargs.get("tp", 1))
        elif backend == "hf":
            # kwargs: torch_dtype, use_flash_attn, max_new_tokens, do_sample
            _hf_init(
                model_id,
                torch_dtype=kwargs.get("torch_dtype", "bfloat16"),
                use_flash_attn=kwargs.get("use_flash_attn", True),
                max_new_tokens=kwargs.get("max_new_tokens", 128),
                do_sample=kwargs.get("do_sample", True)
            )
        else:
            raise ValueError(f"Unknown backend: {backend}")

def internvl_generate(backend: str, prompt: str, images: List[Image.Image]) -> str:
    backend = backend.lower()
    with _backend_lock:
        if backend == "lmdeploy":
            return _lmdeploy_generate(prompt, images)
        elif backend == "hf":
            return _hf_generate(prompt, images)
        else:
            raise ValueError(f"Unknown backend: {backend}")

# =================== Batch runner ===================
def process_item(
    item: dict,
    out_dir: str,
    backend: str,
    retriever: LocalRetriever,
    image_retriever: Optional[LocalImageRetriever],
    image_id2path: Dict[Union[int, str], str],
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
        ans, conv, img_hit, turns = vqa_agent_local_internvl(
            backend=backend,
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
        output["retrieved_image"] = img_hit  # {"image_id","image_path","caption","score"}

    # One output file per sample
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
    parser = argparse.ArgumentParser(description="Local-RAG (Text + Image) QA with InternVL official")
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

    # InternVL backend/model
    parser.add_argument("--backend", type=str, default="lmdeploy", choices=["lmdeploy", "hf"])
    parser.add_argument("--model_id", type=str, default="OpenGVLab/InternVL3_5-8B",
                        help="For hf backend, recommend OpenGVLab/InternVL2_5-8B")

    # lmdeploy options
    parser.add_argument("--session_len", type=int, default=32768)
    parser.add_argument("--tp", type=int, default=1)

    # hf options
    parser.add_argument("--torch_dtype", type=str, default="bfloat16", choices=["bfloat16", "float16"])
    parser.add_argument("--use_flash_attn", action="store_true", default=True)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--do_sample", action="store_true", default=True)

    # Concurrency
    parser.add_argument("--max_workers", type=int, default=8)

    args = parser.parse_args()

    # Initialize backend
    if args.backend == "lmdeploy":
        internvl_init("lmdeploy", args.model_id, session_len=args.session_len, tp=args.tp)
    else:
        internvl_init("hf", args.model_id,
                      torch_dtype=args.torch_dtype,
                      use_flash_attn=args.use_flash_attn,
                      max_new_tokens=args.max_new_tokens,
                      do_sample=args.do_sample)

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
                    image_id2path[k] = v.get("imgUrl", "")
                else:
                    image_id2path[k] = str(v)
        else:
            image_id2path = {it["image_id"]: it.get("imgUrl", "") for it in obj}

    # Data
    with open(args.test_dataset, "r", encoding="utf-8") as f:
        data = json.load(f)  # JSON array

    out_dir = os.path.join(args.meta_save_path, args.dataset_name)
    os.makedirs(os.path.join(out_dir, "output"), exist_ok=True)

    # Multithreading: each call flattens full message history into prompt + images
    tasks = []
    with ThreadPoolExecutor(max_workers=max(1, int(args.max_workers))) as ex:
        for item in data:
            tasks.append(
                ex.submit(
                    process_item,
                    item,
                    out_dir,
                    args.backend,
                    retriever,
                    image_retriever,
                    image_id2path
                )
            )
        for _ in tqdm(as_completed(tasks), total=len(tasks), desc=f"Local-RAG (InternVL/{args.backend})"):
            pass

    print("Done. Per-sample JSONs are under:", os.path.join(out_dir, "output"))

if __name__ == "__main__":
    main()
