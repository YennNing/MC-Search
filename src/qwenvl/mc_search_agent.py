#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import json
import argparse
import threading
from typing import List, Dict, Optional, Any, Union

import torch
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed

# Ensure sibling modules are importable no matter where script is launched from.
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Reuse multimodal logic/backend from qwen_multi
from agent_local_retrieval_qwen_multi import (
    LocalRetriever,
    LocalImageRetriever,
    qwen_init,
    qwen_generate,
    vqa_agent_local_qwen,
)

# Reuse text-only prompt/parsing style from qwen_text
from agent_local_retrieval_qwen_text import (
    SYS_PROMPT as TEXT_SYS_PROMPT,
    parse_local_text_query,
    extract_final_answer,
)

_turns_stat: Dict[int, int] = {}
_turns_lock = threading.Lock()


def _normalize_graph_type(item: dict) -> str:
    gt = item.get("graphtype")
    if gt is None:
        gt = item.get("graph_type")
    if gt is None:
        return ""
    return str(gt).strip().lower()


def _is_text_sample(item: dict) -> bool:
    gt = _normalize_graph_type(item)
    return gt in {"text chain", "text-initiated chain", "text"}


def rag_agent_text_only_qwen_with_multi_backend(
    retriever: LocalRetriever,
    question: str,
    max_turns: int = 8,
    max_new_tokens: int = 128,
):
    """
    Keep text-only control flow aligned with agent_local_retrieval_qwen_text.py,
    while reusing Qwen backend initialized in agent_local_retrieval_qwen_multi.py.
    """
    sys_text = TEXT_SYS_PROMPT.format(QUESTION=question)
    messages: List[Dict[str, Any]] = []
    messages.append({"role": "system", "content": [{"type": "text", "text": sys_text}]})
    messages.append({"role": "user", "content": [{"type": "text", "text": "Begin."}]})

    response = qwen_generate(messages, max_new_tokens=max_new_tokens)
    messages.append({"role": "assistant", "content": [{"type": "text", "text": response}]})

    turns = 0
    retrieved_any = False

    while turns < max_turns:
        q_txt = parse_local_text_query(response)
        if q_txt:
            facts, _, _ = retriever.top1(q_txt)
            if facts:
                messages.append({"role": "user", "content": [{"type": "text", "text": "Contents of retrieved documents:\n" + facts[0]}]})
                retrieved_any = True
            else:
                messages.append({"role": "user", "content": [{"type": "text", "text": "No relevant information found."}]})
        else:
            messages.append({"role": "user", "content": [{"type": "text", "text": "No retrieval executed."}]})

        response = qwen_generate(messages, max_new_tokens=max_new_tokens)
        messages.append({"role": "assistant", "content": [{"type": "text", "text": response}]})
        turns += 1

        fa = extract_final_answer(response)
        if fa is not None and retrieved_any:
            return fa, messages, turns

        if fa is not None and not retrieved_any:
            messages.append({"role": "user", "content": [{"type": "text", "text": "No retrieval executed. Please provide a <Search> step first."}]})
            response = qwen_generate(messages, max_new_tokens=max_new_tokens)
            messages.append({"role": "assistant", "content": [{"type": "text", "text": response}]})
            turns += 1

    return response, messages, turns


def process_item(
    item: dict,
    out_dir: str,
    retriever: LocalRetriever,
    image_retriever: Optional[LocalImageRetriever],
    image_id2path: Dict[Union[int, str], str],
    max_new_tokens: int,
):
    pr = item
    idx = item.get("index")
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
                input_image_urls.append(url)

    try:
        if _is_text_sample(item):
            ans, conv, turns = rag_agent_text_only_qwen_with_multi_backend(
                retriever=retriever,
                question=pr.get("question", item.get("question", "")),
                max_turns=8,
                max_new_tokens=max_new_tokens,
            )
            img_hit: Dict[str, Any] = {}
        else:
            ans, conv, img_hit, turns = vqa_agent_local_qwen(
                retriever=retriever,
                image_retriever=image_retriever,
                question=pr.get("question", item.get("question", "")),
                input_image_urls=input_image_urls,
                max_turns=8,
                max_new_tokens=max_new_tokens,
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
    parser = argparse.ArgumentParser(description="Adaptive Local-RAG (Text-only + Multimodal) QA with Qwen2-VL")
    parser.add_argument("--test_dataset", type=str, required=True)
    parser.add_argument("--dataset_name", type=str, required=True)
    parser.add_argument("--meta_save_path", type=str, required=True)

    # Text KB
    parser.add_argument("--doc_emb_dir", type=str, required=True)
    parser.add_argument("--all_docs_file", type=str, required=True)
    parser.add_argument("--bge_weight", type=str, required=True)
    parser.add_argument("--bge_name", type=str, default="BAAI/bge-base-en-v1.5")
    parser.add_argument("--score_threshold", type=float, default=0.0)

    # Image KB
    parser.add_argument("--img_emb_dir", type=str, required=True)
    parser.add_argument("--cap_emb_dir", type=str, required=True)
    parser.add_argument("--image_captions_file", type=str, required=True)
    parser.add_argument("--image_id2path_file", type=str, required=False, default="")
    parser.add_argument("--img_topk", type=int, default=5)

    # Qwen2-VL backend/model
    parser.add_argument("--model_id", type=str, default="Qwen/Qwen2-VL-7B-Instruct")
    parser.add_argument("--attn_impl", type=str, default="", help="e.g., flash_attention_2")
    parser.add_argument("--dtype", type=str, default="auto", choices=["auto", "bfloat16", "float16"])
    parser.add_argument("--max_new_tokens", type=int, default=128)

    # Concurrency
    parser.add_argument("--max_workers", type=int, default=8)

    args = parser.parse_args()

    # Initialize Qwen backend once (shared by both text and multimodal routes)
    qwen_init(args.model_id, attn_impl=args.attn_impl or None, dtype=args.dtype)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    retriever = LocalRetriever(
        doc_emb_dir=args.doc_emb_dir,
        all_docs_file=args.all_docs_file,
        bge_weight=args.bge_weight,
        bge_name=args.bge_name,
        device=device,
        score_threshold=args.score_threshold,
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
        topk=args.img_topk,
    )

    # Load image_id -> url/path (compatible with list or dict)
    image_id2path: Dict[Union[int, str], str] = {}
    if args.image_id2path_file and os.path.exists(args.image_id2path_file):
        with open(args.image_id2path_file, "r", encoding="utf-8") as f:
            obj = json.load(f)
        if isinstance(obj, dict):
            for k, v in obj.items():
                if isinstance(v, dict):
                    image_id2path[k] = v.get("imgUrl", "") or v.get("url", "") or v.get("image_url", "") or v.get("image_path", "")
                else:
                    image_id2path[k] = str(v)
        else:
            image_id2path = {it["image_id"]: (it.get("imgUrl", "") or it.get("url", "")) for it in obj}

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
                    retriever,
                    image_retriever,
                    image_id2path,
                    args.max_new_tokens,
                )
            )
        for _ in tqdm(as_completed(tasks), total=len(tasks), desc="MC-Search (Qwen2-VL)"):
            pass

    print("Done. Per-sample JSONs are under:", os.path.join(out_dir, "output"))


if __name__ == "__main__":
    main()

