#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Text-only Local RAG with InternVL (no multimodal; only Local Text Retrieval).

Backends:
- lmdeploy  (default):  InternVL via lmdeploy.pipeline
- hf (huggingface):     InternVL via AutoModel/AutoTokenizer (model.chat)

Key design:
- Strict agent protocol: <Thought>/<Sub-Question>/<Search> ... then <End> + Final Answer.
- The model only proposes <Search>; retrieval is executed by the local retriever, and results
  are injected as "Contents of retrieved documents:\n<passage>" to drive the next turn.
- Final Answer is accepted only after at least one retrieval (to prevent zero-turn answers).
- Batched multithreading; one JSON output per sample.
"""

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

from visual_bge.modeling import Visualized_BGE

# =================== Prompt ===================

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

# =================== InternVL Backends (text-only) ===================
_backend_lock = threading.Lock()
_LMDEPLOY_PIPE = None
_HF_MODEL = None
_HF_TOKENIZER = None
_HF_GENCFG = None

def internvl_init(backend: str, model_id: str, **kwargs):
    backend = backend.lower()
    with _backend_lock:
        if backend == "lmdeploy":
            from lmdeploy import pipeline, PytorchEngineConfig
            # Text-only mode can call pipeline(model) directly; session_len can be increased.
            _session_len = kwargs.get("session_len", 32768)
            _tp = kwargs.get("tp", 1)
            globals()["_LMDEPLOY_PIPE"] = pipeline(
                model_id,
                backend_config=PytorchEngineConfig(session_len=_session_len, tp=_tp)
            )
        elif backend == "hf":
            from transformers import AutoModel, AutoTokenizer
            dtype = torch.bfloat16 if kwargs.get("torch_dtype", "bfloat16") == "bfloat16" else torch.float16
            model = AutoModel.from_pretrained(
                model_id,
                torch_dtype=dtype,
                low_cpu_mem_usage=True,
                use_flash_attn=kwargs.get("use_flash_attn", True),
                trust_remote_code=True
            ).eval().cuda()
            tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True, use_fast=False)
            globals()["_HF_MODEL"] = model
            globals()["_HF_TOKENIZER"] = tok
            globals()["_HF_GENCFG"] = dict(
                max_new_tokens=kwargs.get("max_new_tokens", 128),
                do_sample=kwargs.get("do_sample", True)
            )
        else:
            raise ValueError(f"Unknown backend: {backend}")

def internvl_generate(backend: str, prompt: str) -> str:
    backend = backend.lower()
    with _backend_lock:
        if backend == "lmdeploy":
            pipe = globals()["_LMDEPLOY_PIPE"]
            assert pipe is not None, "lmdeploy pipeline not initialized"
            # Text-only: most versions accept a plain string; fallback to (prompt, []) if needed.
            try:
                out = pipe(prompt)
            except Exception:
                out = pipe((prompt, []))
            return getattr(out, "text", str(out)).strip()
        elif backend == "hf":
            model = globals()["_HF_MODEL"]; tok = globals()["_HF_TOKENIZER"]; gcfg = globals()["_HF_GENCFG"]
            assert model is not None and tok is not None, "HF InternVL not initialized"
            try:
                # InternVL chat: images can be omitted or set to None.
                out = model.chat(tok, question=prompt, images=None, generation_config=gcfg)
                if isinstance(out, (list, tuple)) and out and isinstance(out[0], str):
                    return out[0].strip()
                if isinstance(out, str):
                    return out.strip()
                return str(out)
            except Exception as e:
                print(f"[HF] generate error: {e}")
                return ""
        else:
            raise ValueError(f"Unknown backend: {backend}")

# =================== Agent utils ===================
def parse_local_text_query(resp: str) -> Optional[str]:
    m = re.search(r"(?:Local\s+)?Text Retrieval\s*:\s*(.+)", resp, flags=re.IGNORECASE)
    if not m:
        m = re.search(r"Text Retrieval\s*:\s*(.+)", resp, flags=re.IGNORECASE)
        if not m:
            return None
    q = m.group(1).strip().replace(">", "").replace('"', "").strip()
    return q

def extract_final_answer(resp: str) -> Optional[str]:
    if "Final Answer" not in resp:
        return None
    return resp.split("Final Answer:")[-1].strip()

# =================== Agent (text-only, single sample) ===================
def rag_agent_text_only_internvl(
    backend: str,
    retriever: LocalRetriever,
    question: str,
    max_turns: int = 8
):
    sys_text = SYS_PROMPT.format(QUESTION=question)
    messages = [{"role": "system", "content": sys_text}]
    messages.append({"role": "user", "content": "Begin."})

    # First generation
    prompt = _flatten_messages_to_prompt(messages)
    response = internvl_generate(backend, prompt)
    messages.append({"role": "assistant", "content": response})

    turns = 0
    retrieved_any = False  # Do not accept Final Answer before any retrieval.

    while turns < max_turns:
        # Run <Search> first (if present), then inject retrieval output.
        q_txt = parse_local_text_query(response)

        if q_txt:
            facts, _ = retriever.top1(q_txt)
            if facts:
                user_msg = "Contents of retrieved documents:\n" + facts[0]
                retrieved_any = True
            else:
                user_msg = "No relevant information found."
        else:
            user_msg = "No retrieval executed."

        messages.append({"role": "user", "content": user_msg})

        # Generate next turn
        prompt = _flatten_messages_to_prompt(messages)
        response = internvl_generate(backend, prompt)
        messages.append({"role": "assistant", "content": response})
        turns += 1

        # Check Final Answer after generation, and only if retrieval has happened.
        fa = extract_final_answer(response)
        if fa is not None and retrieved_any:
            return fa, messages

        # If Final Answer appears too early, force another round to request <Search>.
        if fa is not None and not retrieved_any:
            messages.append({"role": "user", "content": "No retrieval executed. Please provide a <Search> step first."})
            prompt = _flatten_messages_to_prompt(messages)
            response = internvl_generate(backend, prompt)
            messages.append({"role": "assistant", "content": response})
            turns += 1

    return response, messages  # Fallback when max_turns is reached.

def _flatten_messages_to_prompt(messages: List[Dict[str, Any]]) -> str:
    """Flatten system/user/assistant content into a plain text prompt (text-only, no images)."""
    parts: List[str] = []
    for m in messages:
        c = m.get("content")
        if isinstance(c, str):
            if c.strip():
                parts.append(c.strip())
        elif isinstance(c, list):
            # Handle list[{"type":"text","text":...}] style content.
            for p in c:
                if p.get("type") == "text":
                    t = p.get("text", "")
                    if t.strip():
                        parts.append(t.strip())
        elif c:
            parts.append(str(c))
    return "\n".join(parts).strip()

# =================== Batch & IO ===================
def process_item(
    item: dict,
    out_dir: str,
    backend: str,
    retriever: LocalRetriever,
):
    idx = item.get("index")
    try:
        ans, conv = rag_agent_text_only_internvl(
            backend=backend,
            retriever=retriever,
            question=item.get("question", ""),
            max_turns=8
        )
        with _turns_lock:
            _turns_stat[len(conv) // 2] = _turns_stat.get(len(conv) // 2, 0) + 1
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
    parser = argparse.ArgumentParser(description="Text-Only Local RAG with InternVL — per-sample files + multithread")
    parser.add_argument("--test_dataset", type=str, required=True)    # JSON array (adjust manually for JSONL)
    parser.add_argument("--dataset_name", type=str, required=True)
    parser.add_argument("--meta_save_path", type=str, required=True)

    # Text KB
    parser.add_argument("--doc_emb_dir", type=str, required=True)
    parser.add_argument("--all_docs_file", type=str, required=True)
    parser.add_argument("--bge_weight", type=str, required=True)
    parser.add_argument("--bge_name", type=str, default="BAAI/bge-base-en-v1.5")
    parser.add_argument("--score_threshold", type=float, default=0.0)

    # InternVL backend
    parser.add_argument("--backend", type=str, default="lmdeploy", choices=["lmdeploy", "hf"])
    parser.add_argument("--model_id", type=str, default="OpenGVLab/InternVL3_5-8B",
                        help="For hf backend you may prefer OpenGVLab/InternVL2_5-8B")

    # lmdeploy opts
    parser.add_argument("--session_len", type=int, default=32768)
    parser.add_argument("--tp", type=int, default=1)

    # hf opts
    parser.add_argument("--torch_dtype", type=str, default="bfloat16", choices=["bfloat16", "float16"])
    parser.add_argument("--use_flash_attn", action="store_true", default=True)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--do_sample", action="store_true", default=True)

    # Concurrency
    parser.add_argument("--max_workers", type=int, default=8)

    args = parser.parse_args()

    # Initialize InternVL backend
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

    # Data
    with open(args.test_dataset, "r", encoding="utf-8") as f:
        data = json.load(f)

    out_dir = os.path.join(args.meta_save_path, args.dataset_name)
    os.makedirs(os.path.join(out_dir, "output"), exist_ok=True)

    # Multithreading
    tasks = []
    with ThreadPoolExecutor(max_workers=max(1, int(args.max_workers))) as ex:
        for item in data:
            tasks.append(ex.submit(process_item, item, out_dir, args.backend, retriever))
        for _ in tqdm(as_completed(tasks), total=len(tasks), desc=f"Text-Only RAG (InternVL/{args.backend})"):
            pass

    print("Done. Per-sample JSONs are under:", os.path.join(out_dir, "output"))

if __name__ == "__main__":
    main()
