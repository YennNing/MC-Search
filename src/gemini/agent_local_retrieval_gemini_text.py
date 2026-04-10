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
from concurrent.futures import ThreadPoolExecutor, as_completed

from visual_bge.modeling import Visualized_BGE

# ========== Gemini ==========
# pip install -U google-genai
from google.genai import Client, types


SYS_PROMPT = """You are a helpful multimodal QA assistant that works with a LOCAL text knowledge base. You DO NOT have retrieval or browsing capability. You MUST NOT fabricate or summarize any retrieval results.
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

# ---------- 工具 ----------
_turns_stat: Dict[int, int] = {}
_turns_lock = threading.Lock()

def l2_normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-12
    return mat / norms

def _load_sid_list(mapping_path: str) -> List[str]:
    with open(mapping_path, "r", encoding="utf-8") as f:
        m = json.load(f)
    if isinstance(m, list):
        return m
    return [sid for _, sid in sorted(((int(k), v) for k, v in m.items()), key=lambda x: x[0])]

# ---------- KB 载入 ----------
def build_kb_index(
    emb_path_or_dir: str,
    mapping_path: str,
    mmap: bool = True
) -> Tuple[faiss.IndexFlatIP, List[str], int]:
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

# ---------- 本地文本检索器（Top-1） ----------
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
            q = self.encode_query(query_text)
            D, I = self.index.search(q, 1)
            idx = int(I[0][0]); score = float(D[0][0])
            if idx < 0 or score < self.score_threshold:
                return [], []
            sid = self.sid_lookup[idx]
            fact = self.sid2fact.get(sid, "")
            if not fact:
                return [], []
            return [fact], [sid]
        except Exception as e:
            print(f"[Retriever] search error: {e}")
            return [], []

# ---------- Gemini Chat 适配（只支持 Text Retrieval / No Retrieval） ----------
_thread_local = threading.local()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

def get_gemini_client() -> Client:
    cli = getattr(_thread_local, "gemini_client", None)
    if cli is None:
        assert GEMINI_API_KEY, "Please set GEMINI_API_KEY in environment."
        cli = Client()
        _thread_local.gemini_client = cli
    return cli

def _messages_to_contents(messages: List[Dict]) -> List[object]:
    contents: List[object] = []
    for m in messages:
        c = m.get("content")
        if c is None:
            continue
        if isinstance(c, str):
            contents.append(c)
        elif isinstance(c, list):
            for part in c:
                if part.get("type") == "text":
                    contents.append(part.get("text", ""))
        else:
            contents.append(str(c))
    return contents

def gemini_call(client: Client, model: str, messages: List[Dict], max_tokens: int = 512) -> str:
    contents = _messages_to_contents(messages)
    for _ in range(3):
        try:
            resp = client.models.generate_content(model=model, contents=contents)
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

def parse_local_query(resp: str) -> Optional[str]:
    m = re.search(r"Text Retrieval\s*:\s*(.+)", resp, flags=re.IGNORECASE)
    if not m:
        return None
    q = m.group(1).strip().replace(">", "").replace('"', "").strip()
    return q

def extract_final_answer(resp: str) -> Optional[str]:
    if "Final Answer" not in resp:
        return None
    return resp.split("Final Answer:")[-1].strip()

def rag_agent_text_only_gemini(
    client: Client,
    gemini_model: str,
    retriever: LocalRetriever,
    question: str,
    max_turns: int = 8
):
    sys_text = SYS_PROMPT.format(QUESTION=question)
    messages = [{"role": "system", "content": sys_text}]
    messages.append({"role": "user", "content": "Begin."})

    response = gemini_call(client, gemini_model, messages, max_tokens=512)
    messages.append({"role": "assistant", "content": response})

    turns = 0
    while turns < max_turns:
        fa = extract_final_answer(response)
        if fa is not None:
            return fa, messages

        q_txt = parse_local_query(response)
        if q_txt:
            facts, _ = retriever.top1(q_txt)
            user_msg = "Contents of retrieved documents:\n" + facts[0] if facts else "No relevant information found."
        else:
            user_msg = "No retrieval executed."

        messages.append({"role": "user", "content": user_msg})
        response = gemini_call(client, gemini_model, messages, max_tokens=512)
        messages.append({"role": "assistant", "content": response})
        turns += 1

    return response, messages

# ---------- 多线程 + 每样本独立文件 ----------
def process_item(
    item: dict,
    out_dir: str,
    gemini_model: str,
    retriever: LocalRetriever,
):
    # 线程内各自的 client（线程安全）
    client = get_gemini_client()

    idx = item.get("index")
    try:
        ans, conv = rag_agent_text_only_gemini(
            client=client,
            gemini_model=gemini_model,
            retriever=retriever,
            question=item.get("question", ""),
            max_turns=8
        )
        with _turns_lock:
            _turns_stat[len(conv)//2] = _turns_stat.get(len(conv)//2, 0) + 1
    except Exception as e:
        print(f"[ProcessItem] qid={idx} error: {e}")
        ans, conv = "", []

    output = {
        "index": idx,
        "prediction": ans,
        "conversation": conv,
    }

    # 每样本独立写入 output/<index>.json（原子替换避免并发写损坏）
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
    parser = argparse.ArgumentParser(description="Local-RAG (TEXT ONLY) QA with Gemini — per-sample files + multithread")
    parser.add_argument("--test_dataset", type=str, required=True)    # .json（数组）或 .jsonl（改下读取即可）
    parser.add_argument("--dataset_name", type=str, required=True)
    parser.add_argument("--meta_save_path", type=str, required=True)

    # 文本 KB
    parser.add_argument("--doc_emb_dir", type=str, required=True)
    parser.add_argument("--all_docs_file", type=str, required=True)
    parser.add_argument("--bge_weight", type=str, required=True)
    parser.add_argument("--bge_name", type=str, default="BAAI/bge-base-en-v1.5")
    parser.add_argument("--score_threshold", type=float, default=0.0)

    # Gemini
    parser.add_argument("--gemini_model", type=str, default=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"))

    # 并发
    parser.add_argument("--max_workers", type=int, default=8)

    args = parser.parse_args()

    # 必须：API KEY
    assert GEMINI_API_KEY, "Please set GEMINI_API_KEY in environment."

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

    # 数据（默认 JSON 数组；如 jsonl 改为逐行 loads）
    with open(args.test_dataset, "r", encoding="utf-8") as f:
        data = json.load(f)

    out_dir = os.path.join(args.meta_save_path, args.dataset_name)
    os.makedirs(os.path.join(out_dir, "output"), exist_ok=True)

    # 多线程并发
    tasks = []
    with ThreadPoolExecutor(max_workers=max(1, int(args.max_workers))) as ex:
        for item in data:
            tasks.append(
                ex.submit(
                    process_item,
                    item,
                    out_dir,
                    args.gemini_model,
                    retriever
                )
            )
        # 进度条基于任务完成数
        for _ in tqdm(as_completed(tasks), total=len(tasks), desc="Text-Only RAG Gemini (multithread)"):
            pass

    print("Done. Per-sample JSONs are under:", os.path.join(out_dir, "output"))

if __name__ == "__main__":
    main()
