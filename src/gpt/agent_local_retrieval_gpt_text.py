#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import re
import json
import argparse
import threading
from typing import Tuple, List, Dict, Optional

import numpy as np
import torch
from tqdm import tqdm
import faiss
from visual_bge.modeling import Visualized_BGE

# ========== OpenAI (GPT) ==========
# pip install openai>=1.0.0
from openai import OpenAI, APIError, RateLimitError, APITimeoutError

# ---------- GPT Prompt (local retrieval version) ----------
SYS_PROMPT = """You are a helpful multimodal QA assistant that works with a LOCAL text knowledge base.
You must NOT use any outside knowledge. You can only answer based on the retrieved local context.

Follow this protocol strictly:

<Thought>
Analyze the original question and decide the next minimal sub-question that can be solved in one step.

<Sub-Question>
Write one sub-question that should be solved in one step (no references).

<Search>
Choose exactly ONE of:
- Local Text Retrieval: <your concise query for local KB>
- No Retrieval

... (the block <Thought>/<Sub-Question>/<Search> can repeat zero or more times) ...

<Thought>
Integrate the retrieved content and reason to the final answer.

<End>
Final Answer: <one-sentence answer to the original question>

Extra notes:
1) The local knowledge base contains short factual passages ("facts"). Retrieval returns at most ONE passage each time.
2) Your answer must be grounded ONLY in the passages returned after your <Search> steps.
3) If the retrieved context is insufficient, continue with more <Thought>/<Sub-Question>/<Search> rounds.
4) Keep every step concise; do not include citations or URLs.
5) Do not hallucinate; if not enough info is retrieved, say you cannot answer.

Input Question: {QUESTION}
"""

# ---------- Basic Utilities ----------
def l2_normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-12
    return mat / norms

def safe_write(file_path: str, data: dict):
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    with threading.Lock():
        with open(file_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(data, ensure_ascii=False) + "\n")

def _load_sid_list(mapping_path: str) -> List[str]:
    with open(mapping_path, "r", encoding="utf-8") as f:
        m = json.load(f)
    # Compatible with two formats: list or dict(idx->sid)
    if isinstance(m, list):
        return m
    # Dict keys may be strings
    return [sid for _, sid in sorted(((int(k), v) for k, v in m.items()), key=lambda x: x[0])]

# ---------- KB Loading ----------
def build_kb_index(
    emb_path_or_dir: str,
    mapping_path: str,
    mmap: bool = True
) -> Tuple[faiss.IndexFlatIP, List[str], int]:
    """
    emb_path_or_dir:
      - If it is a directory: contains per-snippet_id vector files (*.npy, filename=snippet_id)
      - If it is a file: like docs_embeddings.npy, matrix shape [N, D]
    mapping_path:
      - Required. Provides aligned mapping from index -> snippet_id (list or dict)
    Returns: (faiss_index, sid_list, dim)
    """
    sid_list = _load_sid_list(mapping_path)

    if os.path.isdir(emb_path_or_dir):
        # Directory mode (per-file) — only when compatibility with old format is needed
        npy_files = [f for f in os.listdir(emb_path_or_dir) if f.endswith(".npy")]
        if not npy_files:
            raise RuntimeError(f"No .npy under {emb_path_or_dir}")
        # Ensure alignment with sid_list (filename must be <snippet_id>.npy)
        emb_list = []
        dim = None
        for sid in sid_list:
            vec = np.load(os.path.join(emb_path_or_dir, f"{sid}.npy")).astype("float32")
            if dim is None: dim = vec.shape[0]
            emb_list.append(vec)
        mat = np.stack(emb_list, axis=0)  # [N, D]
    else:
        # Single-matrix-file mode (recommended)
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
    # Compatible with JSONL or JSON array
    try:
        with open(all_docs_file, "r", encoding="utf-8") as fin:
            first = fin.read(1)
            fin.seek(0)
            if first == "[":
                # JSON array
                arr = json.load(fin)
                for obj in arr:
                    sid = obj.get("snippet_id"); fact = obj.get("fact")
                    if sid and fact: sid2fact[sid] = fact
            else:
                # JSON lines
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

# ---------- Local Retriever (top-1) ----------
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

    def top1(self, query_text: str) -> Tuple[List[str], List[str]]:
        try:
            q = self.encode_query(query_text)  # [1, D]
            D, I = self.index.search(q, 1)
            idx = int(I[0][0]); score = float(D[0][0])
            if idx < 0 or score < self.score_threshold:
                return [], []
            sid = self.sid_lookup[idx]
            fact = self.sid2fact.get(sid, "")
            if not fact: return [], []
            return [fact], [sid]
        except Exception as e:
            print(f"[Retriever] search error: {e}")
            return [], []

# ---------- GPT Conversation ----------
def gpt_call(client: OpenAI, model: str, messages: List[Dict], max_tokens: int = 512) -> str:
    # Simple retry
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

def parse_local_query(resp: str) -> Optional[str]:
    m = re.search(r"Local Text Retrieval\s*:\s*(.+)", resp)
    if not m: return None
    q = m.group(1).strip().replace(">", "").replace('"', "").strip()
    return q

def extract_final_answer(resp: str) -> Optional[str]:
    if "Final Answer" not in resp: return None
    return resp.split("Final Answer:")[-1].strip()

def vqa_agent_local_gpt(
    client: OpenAI,
    gpt_model: str,
    retriever: LocalRetriever,
    question: str,
    max_turns: int = 8
):
    # Initialize messages: put full protocol into system prompt
    sys_text = SYS_PROMPT.format(QUESTION=question)
    print(f"System Prompt:\n{sys_text}\n")
    messages = [{"role": "system", "content": sys_text}]
    # Add a minimal user trigger
    messages.append({"role": "user", "content": "Begin."})

    response = gpt_call(client, gpt_model, messages, max_tokens=512)
    messages.append({"role": "assistant", "content": response})
    print("first response:\n", response)

    turns = 0
    while turns < max_turns:
        fa = extract_final_answer(response)
        if fa is not None:
            return fa, messages

        q_txt = parse_local_query(response)
        if q_txt:
            facts, _ = retriever.top1(q_txt)
            if facts:
                user_msg = "Contents of retrieved documents:\n" + facts[0]
            else:
                user_msg = "No relevant information found."
        else:
            user_msg = "No retrieval executed."

        messages.append({"role": "user", "content": user_msg})
        response = gpt_call(client, gpt_model, messages, max_tokens=512)
        messages.append({"role": "assistant", "content": response})
        turns += 1

    # If max turns are reached without a clear Final Answer, return the last response
    return response, messages

# ---------- Batch run ----------
def process_item(
    item: dict,
    out_dir: str,
    client: OpenAI,
    gpt_model: str,
    retriever: LocalRetriever,
):
    try:
        ans, conv = vqa_agent_local_gpt(
            client=client,
            gpt_model=gpt_model,
            retriever=retriever,
            question=item.get("question", ""),
            max_turns=5
        )
    except Exception as e:
        print(f"[ProcessItem] qid={item.get('index')} error: {e}")
        ans, conv = "", []

    item["prediction"] = ans
    item["conversation"] = conv
    out_path = os.path.join(out_dir, "output.jsonl")
    safe_write(out_path, item)

def main():
    parser = argparse.ArgumentParser(description="Local-RAG QA with GPT")
    parser.add_argument("--test_dataset", type=str, required=True)    # .jsonl
    parser.add_argument("--dataset_name", type=str, required=True)
    parser.add_argument("--meta_save_path", type=str, required=True)

    # Local KB
    parser.add_argument("--doc_emb_dir", type=str, required=True, help="dir of <snippet_id>.npy")
    parser.add_argument("--all_docs_file", type=str, required=True, help="JSONL or JSON array with snippet_id & fact")
    parser.add_argument("--bge_weight", type=str, required=True)
    parser.add_argument("--bge_name", type=str, default="BAAI/bge-base-en-v1.5")
    parser.add_argument("--score_threshold", type=float, default=0.0)

    # GPT
    parser.add_argument("--gpt_model", type=str, default="gpt-4o-mini")
    # Read OpenAI API key from environment variable OPENAI_API_KEY

    args = parser.parse_args()

    # OpenAI client
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
    if not OPENAI_API_KEY:
        print("Error: OPENAI_API_KEY is not set")
        exit(1)
    client = OpenAI(api_key=OPENAI_API_KEY)

    # Local retriever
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
    # data = data[:2]
    out_dir = os.path.join(args.meta_save_path, args.dataset_name)
    os.makedirs(out_dir, exist_ok=True)

    # Resume from checkpoint
    output_file = os.path.join(out_dir, "output.jsonl")
    # if os.path.exists(output_file):
    #     with open(output_file, "r", encoding="utf-8") as fin:
    #         done = {json.loads(line).get("index") for line in fin}
    #     data = [d for d in data if d.get("index") not in done]

    for item in tqdm(data, desc="Local-RAG GPT"):
        process_item(item, out_dir, client, args.gpt_model, retriever)

    print("Done.")

if __name__ == "__main__":
    main()
