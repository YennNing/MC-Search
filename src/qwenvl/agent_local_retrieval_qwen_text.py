#!/usr/bin/env python3
# -*- coding: utf-8 -*-


import os
import re
import json
import argparse
import threading
from typing import Tuple, List, Dict, Optional, Any, Union

import numpy as np
import torch
from tqdm import tqdm
import faiss
from concurrent.futures import ThreadPoolExecutor, as_completed

# Qwen2-VL (HF official)
from transformers import Qwen2VLForConditionalGeneration, AutoTokenizer, AutoProcessor
from qwen_vl_utils import process_vision_info  # Multimodal utility; still reusable with empty vision inputs.

# Local vector retriever
from visual_bge.modeling import Visualized_BGE


# =================== Prompt (aligned with InternVL text-only version) ===================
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
   - Text Retrieval: <concise query (≤16 words, single question)>
   - No Retrieval
4) If any required block is missing or out of order, your output is INVALID and will be rejected and you must re-emit.
5) Keep <Thought> to one short sentence (≤12 words). Do not include citations or URLs.
6) Use “No Retrieval” only if the user has already provided all needed passages in this chat.

Input Question: {QUESTION}
"""


# =================== Globals ===================
_turns_stat: Dict[int, int] = {}
_turns_lock = threading.Lock()

# =================== Helpers ===================
def l2_normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-12
    return mat / norms

def _load_sid_list(mapping_path: str) -> List[Union[str, int]]:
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
    sid_list = _load_sid_list(mapping_path)

    if os.path.isdir(emb_path_or_dir):
        npy_files = [f for f in os.listdir(emb_path_or_dir) if f.endswith(".npy")]
        if not npy_files:
            raise RuntimeError(f"No .npy under {emb_path_or_dir}")
        emb_list = []
        dim = None
        for sid in sid_list:
            vec = np.load(os.path.join(emb_path_or_dir, f"{sid}.npy")).astype("float32")
            if dim is None: dim = vec.shape[0]
            emb_list.append(vec)
        mat = np.stack(emb_list, axis=0)
    else:
        mat = np.load(emb_path_or_dir, mmap_mode="r" if mmap else None).astype("float32")
        if mat.ndim != 2:
            raise ValueError(f"Expected 2D matrix in {emb_path_or_dir}, got shape {mat.shape}")
        if len(sid_list) != mat.shape[0]:
            raise ValueError(f"Row count mismatch: embeddings {mat.shape[0]} vs mapping {len(sid_list)}")

    mat = l2_normalize(mat)
    dim = mat.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(mat)
    return index, sid_list, dim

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


# =================== Text Retriever ===================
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

    def top1(self, query_text: str) -> Tuple[List[str], List[str]]:
        try:
            q = self.encode_query(query_text)
            D, I = self.index.search(q, 1)
            idx = int(I[0][0]); score = float(D[0][0])
            if idx < 0 or score < self.score_threshold:
                return [], []
            sid = str(self.sid_lookup[idx])
            fact = self.sid2fact.get(sid, "")
            if not fact:
                return [], []
            return [fact], [sid]
        except Exception as e:
            print(f"[Retriever] search error: {e}")
            return [], []


# =================== Qwen2-VL backend (text-only) ===================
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
    Run inference with the official Qwen interface (text-only):
      - messages_runtime: [{"role":"system/user/assistant","content":[{"type":"text","text":"..."}]}]
    """
    with _backend_lock:
        text = _QWEN_PROCESSOR.apply_chat_template(
            messages_runtime, tokenize=False, add_generation_prompt=True
        )
        # Text-only: no image/video inputs.
        image_inputs, video_inputs = process_vision_info(messages_runtime)
        inputs = _QWEN_PROCESSOR(
            text=[text],
            images=image_inputs,    # empty
            videos=video_inputs,    # empty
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


# =================== Agent utils ===================
def _clean_query(q: str) -> str:
    # Keep only first line; trim quotes, extra angle brackets, and trailing spaces.
    q = (q or "").strip()
    q = q.splitlines()[0]
    q = q.strip().strip(">")  # Handle patterns like "Search: > xxx"
    if (q.startswith('"') and q.endswith('"')) or (q.startswith("'") and q.endswith("'")):
        q = q[1:-1]
    # Remove a trailing </Search> if present.
    q = re.sub(r"</\s*Search\s*>\s*$", "", q, flags=re.IGNORECASE).strip()
    return q

def parse_local_text_query(resp: str) -> Optional[str]:
    """
    Support multiple formats:
      - 'Text Retrieval: <query>'
      - 'Search: <query>'
      - '<Search> <query>' or '<Search> Text Retrieval: <query>'
    Return None for 'No Retrieval' / 'None' / 'N/A'.
    """
    if not isinstance(resp, str) or not resp:
        return None

    # 1) Prefer the canonical "Text Retrieval:" format.
    m = re.search(r"(?:^|\n)\s*Text\s+Retrieval\s*:\s*(.+)", resp, flags=re.IGNORECASE)
    if m:
        q = _clean_query(m.group(1))
        if q.lower() in {"no retrieval", "none", "n/a"}:
            return None
        return q if q else None

    # 2) Support 'Search: <query>'
    m = re.search(r"(?:^|\n)\s*Search\s*[:\-]\s*(.+)", resp, flags=re.IGNORECASE)
    if m:
        q = _clean_query(m.group(1))
        if q.lower() in {"no retrieval", "none", "n/a"}:
            return None
        return q if q else None

    # 3) Support XML-style: <Search> ... </Search>
    m = re.search(r"<\s*Search\s*>\s*(.+?)(?:</\s*Search\s*>|$)", resp, flags=re.IGNORECASE | re.DOTALL)
    if m:
        inner = _clean_query(m.group(1))
        # If inner content contains 'Text Retrieval: ...', parse that value.
        m2 = re.search(r"Text\s+Retrieval\s*:\s*(.+)", inner, flags=re.IGNORECASE)
        q = _clean_query(m2.group(1)) if m2 else inner
        if q.lower() in {"no retrieval", "none", "n/a"}:
            return None
        return q if q else None

    # 4) Fallback: no recognizable search intent.
    return None


def extract_final_answer(resp: str) -> Optional[str]:
    if "Final Answer" not in resp:
        return None
    return resp.split("Final Answer:")[-1].strip()

def add_user_text(msgs: List[Dict[str, Any]], text: str):
    msgs.append({"role": "user", "content": [{"type": "text", "text": text}]})

def add_assistant_text(msgs: List[Dict[str, Any]], text: str):
    msgs.append({"role": "assistant", "content": [{"type": "text", "text": text}]})

def add_system_text(msgs: List[Dict[str, Any]], text: str):
    msgs.append({"role": "system", "content": [{"type": "text", "text": text}]})

# =================== Agent (text-only, single sample) ===================
def rag_agent_text_only_qwen(
    retriever: LocalRetriever,
    question: str,
    max_turns: int = 8,
    max_new_tokens: int = 128
):
    sys_text = SYS_PROMPT.format(QUESTION=question)

    # Runtime and record share the same message list in text-only mode.
    messages: List[Dict[str, Any]] = []
    add_system_text(messages, sys_text)
    add_user_text(messages, "Begin.")

    # First generation
    response = qwen_generate(messages, max_new_tokens=max_new_tokens)
    add_assistant_text(messages, response)

    turns = 0
    retrieved_any = False

    while turns < max_turns:
        # Parse <Search>
        q_txt = parse_local_text_query(response)

        if q_txt:
            facts, _ = retriever.top1(q_txt)
            if facts:
                add_user_text(messages, "Contents of retrieved documents:\n" + facts[0])
                retrieved_any = True
            else:
                add_user_text(messages, "No relevant information found.")
        else:
            add_user_text(messages, "No retrieval executed.")

        # Next turn
        response = qwen_generate(messages, max_new_tokens=max_new_tokens)
        add_assistant_text(messages, response)
        turns += 1

        fa = extract_final_answer(response)
        if fa is not None and retrieved_any:
            return fa, messages

        # If the model answers too early, force one more round to request <Search>.
        if fa is not None and not retrieved_any:
            add_user_text(messages, "No retrieval executed. Please provide a <Search> step first.")
            response = qwen_generate(messages, max_new_tokens=max_new_tokens)
            add_assistant_text(messages, response)
            turns += 1

    return response, messages


# =================== Batch & IO ===================
def process_item(
    item: dict,
    out_dir: str,
    retriever: LocalRetriever,
    max_new_tokens: int,
):
    idx = item.get("index")
    try:
        ans, conv = rag_agent_text_only_qwen(
            retriever=retriever,
            question=item.get("question", ""),
            max_turns=8,
            max_new_tokens=max_new_tokens
        )
        with _turns_lock:
            _turns_stat[len(conv)//2] = _turns_stat.get(len(conv)//2, 0) + 1
    except Exception as e:
        print(f"[ProcessItem] qid={idx} error: {e}")
        ans, conv = "", []

    output = {"index": idx, "prediction": ans, "conversation": conv}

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
    parser = argparse.ArgumentParser(description="Text-Only Local RAG with Qwen2-VL-7B-Instruct — per-sample files + multithread + resume")
    parser.add_argument("--test_dataset", type=str, required=True)    # JSON array
    parser.add_argument("--dataset_name", type=str, required=True)
    parser.add_argument("--meta_save_path", type=str, required=True)

    # Text KB
    parser.add_argument("--doc_emb_dir", type=str, required=True)
    parser.add_argument("--all_docs_file", type=str, required=True)
    parser.add_argument("--bge_weight", type=str, required=True)
    parser.add_argument("--bge_name", type=str, default="BAAI/bge-base-en-v1.5")
    parser.add_argument("--score_threshold", type=float, default=0.0)

    # Qwen2-VL model
    parser.add_argument("--model_id", type=str, default="Qwen/Qwen2-VL-7B-Instruct")
    parser.add_argument("--attn_impl", type=str, default="", help="e.g., flash_attention_2")
    parser.add_argument("--dtype", type=str, default="auto", choices=["auto", "bfloat16", "float16"])
    parser.add_argument("--max_new_tokens", type=int, default=128)

    # Concurrency
    parser.add_argument("--max_workers", type=int, default=8)

    args = parser.parse_args()

    # Initialize Qwen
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

    # Load data (JSON array)
    with open(args.test_dataset, "r", encoding="utf-8") as f:
        data = json.load(f)

    out_dir = os.path.join(args.meta_save_path, args.dataset_name)
    out_output_dir = os.path.join(out_dir, "output")
    os.makedirs(out_output_dir, exist_ok=True)

    # ===== Resume: load completed indices =====
    done_idx: set = set()
    for fname in os.listdir(out_output_dir):
        if not fname.endswith(".json"):
            continue
        fpath = os.path.join(out_output_dir, fname)
        try:
            with open(fpath, "r", encoding="utf-8") as f:
                obj = json.load(f)
            if isinstance(obj, dict) and "index" in obj:
                done_idx.add(obj["index"])
            else:
                stem = os.path.splitext(fname)[0]
                if stem.isdigit():
                    done_idx.add(int(stem))
        except Exception:
            # Corrupted or partial file; recompute in this run.
            pass

    # Filter out completed samples
    to_run: List[dict] = []
    skipped_now = 0
    for item in data:
        idx = item.get("index")
        if idx in done_idx:
            skipped_now += 1
            continue
        to_run.append(item)

    print(f"[Resume] total={len(data)}, done={len(done_idx)}, to_run={len(to_run)}, skipped_now={skipped_now}")

    # ===== Run only unfinished samples =====
    tasks = []
    with ThreadPoolExecutor(max_workers=max(1, int(args.max_workers))) as ex:
        for item in to_run:
            tasks.append(
                ex.submit(
                    process_item,
                    item,
                    out_dir,
                    retriever,
                    args.max_new_tokens
                )
            )
        for _ in tqdm(as_completed(tasks), total=len(tasks), desc=f"Text-Only RAG (Qwen2-VL)"):
            pass

    print("Done. Per-sample JSONs are under:", out_output_dir)


if __name__ == "__main__":
    main()
