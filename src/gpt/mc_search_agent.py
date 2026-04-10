#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import json
import argparse
import threading
from typing import List, Dict, Optional

import torch
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed

# Ensure sibling modules are importable no matter where script is launched from.
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# OpenAI client
from openai import OpenAI

# Reuse multimodal logic from gpt_multi
from agent_local_retrieval_gpt_multi import (
    LocalRetriever,
    LocalImageRetriever,
    vqa_agent_local_gpt as vqa_agent_local_gpt_multi,
)

# Reuse text-only prompt/parsing/calling style from gpt.py
from agent_local_retrieval_gpt_text import (
    SYS_PROMPT as TEXT_SYS_PROMPT,
    gpt_call as text_gpt_call,
    parse_local_query,
    extract_final_answer,
)

_turns_stat: Dict[int, int] = {}
_turns_lock = threading.Lock()
_thread_local = threading.local()


def _normalize_graph_type(item: dict) -> str:
    gt = item.get("graphtype")
    if gt is None:
        gt = item.get("graph_type")
    if gt is None:
        return ""
    return str(gt).strip().lower()


def _is_text_sample(item: dict) -> bool:
    gt = _normalize_graph_type(item)
    # Compatible with common text-only variants in datasets.
    return gt in {"text chain", "text-initiated chain", "text"}


def get_openai_client(api_key: str) -> OpenAI:
    cli = getattr(_thread_local, "openai_client", None)
    if cli is None:
        cli = OpenAI(api_key=api_key)
        _thread_local.openai_client = cli
    return cli


def rag_agent_text_only_gpt_with_multi_retriever(
    client: OpenAI,
    gpt_model: str,
    retriever: LocalRetriever,
    question: str,
    max_turns: int = 8,
):
    """
    Keep text-only control flow aligned with agent_local_retrieval_gpt.py,
    while reusing LocalRetriever from agent_local_retrieval_gpt_multi.py.
    """
    sys_text = TEXT_SYS_PROMPT.format(QUESTION=question)
    messages = [{"role": "system", "content": sys_text}]
    messages.append({"role": "user", "content": "Begin."})

    response = text_gpt_call(client, gpt_model, messages, max_tokens=512)
    messages.append({"role": "assistant", "content": response})

    turns = 0
    while turns < max_turns:
        fa = extract_final_answer(response)
        if fa is not None:
            return fa, messages, turns

        q_txt = parse_local_query(response)
        if q_txt:
            facts, _sids, _score = retriever.top1(q_txt)
            user_msg = "Contents of retrieved documents:\n" + facts[0] if facts else "No relevant information found."
        else:
            user_msg = "No retrieval executed."

        messages.append({"role": "user", "content": user_msg})
        response = text_gpt_call(client, gpt_model, messages, max_tokens=512)
        messages.append({"role": "assistant", "content": response})
        turns += 1

    return response, messages, turns


def process_item(
    item: dict,
    out_dir: str,
    gpt_model: str,
    retriever: LocalRetriever,
    image_retriever: Optional[LocalImageRetriever],
    image_id2path: Dict[str, str],
    openai_api_key: str,
):
    client = get_openai_client(openai_api_key)
    pr = item

    idx = item.get("index")
    output: Dict[str, object] = {}

    # Prepare input image URLs (same behavior as gpt_multi)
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
            ans, conv, turns = rag_agent_text_only_gpt_with_multi_retriever(
                client=client,
                gpt_model=gpt_model,
                retriever=retriever,
                question=pr.get("question", item.get("question", "")),
                max_turns=8,
            )
            img_hit: Dict[str, object] = {}
        else:
            ans, conv, img_hit = vqa_agent_local_gpt_multi(
                client=client,
                gpt_model=gpt_model,
                retriever=retriever,
                image_retriever=image_retriever,
                question=pr.get("question", item.get("question", "")),
                input_image_urls=input_image_urls,
                max_turns=8,
            )
            # gpt_multi returns no turns count, infer from assistant count
            turns = sum(1 for m in conv if m.get("role") == "assistant")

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
    parser = argparse.ArgumentParser(description="Adaptive Local-RAG (Text-only + Multimodal) QA with GPT")
    parser.add_argument("--test_dataset", type=str, required=True)
    parser.add_argument("--dataset_name", type=str, required=True)
    parser.add_argument("--meta_save_path", type=str, required=True)

    # Text KB
    parser.add_argument("--doc_emb_dir", type=str, required=True)
    parser.add_argument("--all_docs_file", type=str, required=True)
    parser.add_argument("--bge_weight", type=str, required=True)
    parser.add_argument("--bge_name", type=str, default="BAAI/bge-base-en-v1.5")
    parser.add_argument("--score_threshold", type=float, default=0.0)

    # Image KB (required for multimodal samples)
    parser.add_argument("--img_emb_dir", type=str, required=True)
    parser.add_argument("--cap_emb_dir", type=str, required=True)
    parser.add_argument("--image_captions_file", type=str, required=True)
    parser.add_argument("--image_id2path_file", type=str, required=False, default="")
    parser.add_argument("--img_topk", type=int, default=5)

    # GPT
    parser.add_argument("--gpt_model", type=str, default="gpt-4o-mini")
    parser.add_argument("--openai_api_key", type=str, default=os.getenv("OPENAI_API_KEY", ""))

    # Concurrency
    parser.add_argument("--max_workers", type=int, default=8)

    args = parser.parse_args()

    if not args.openai_api_key:
        raise RuntimeError("Please set OPENAI_API_KEY or pass --openai_api_key")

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

    image_id2path: Dict[str, str] = {}
    if args.image_id2path_file and os.path.exists(args.image_id2path_file):
        with open(args.image_id2path_file, "r", encoding="utf-8") as f:
            _image_id2path_raw = json.load(f)
        image_id2path = {item["image_id"]: item["imgUrl"] for item in _image_id2path_raw}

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
                    args.gpt_model,
                    retriever,
                    image_retriever,
                    image_id2path,
                    args.openai_api_key,
                )
            )
        for _ in tqdm(as_completed(tasks), total=len(tasks), desc="MC-Search GPT (multithread)"):
            pass

    print("Done. Per-sample JSONs are under:", os.path.join(out_dir, "output"))


if __name__ == "__main__":
    main()
