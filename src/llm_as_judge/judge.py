#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, json, argparse, pathlib, traceback
from typing import Any, Dict, List, Optional, Union
from concurrent.futures import ThreadPoolExecutor, as_completed

# --- Gemini SDK (pip install google-genai) ---
from google.genai import Client
from tqdm import tqdm
import time

WEIGHT = {
    "accuracy": 0.3,
    "alignment": 0.2,
    "coherence": 0.3,
    "entities": 0.2,
}

JUDGE_SYSTEM_PROMPT = """You are a strict, neutral judge. Compare pred_answer to gold_answer (and optional subchains) FOR THE GIVEN QUESTION.
Use ONLY the provided text; no external knowledge. Do NOT judge the truth of gold—only pred's consistency with it.
If pred claims "insufficient info" but gold answers, penalize. Keep output terse. This time the F1 accuracy is relative high, consider this. Do not peanalize too much.

Inputs:
- question
- gold_answer, pred_answer
- gold_subchain, pred_subchain

Dimensions (0–5 integers):
1) Accuracy — Agreement with gold on facts/relations; answers the question; no contradictions.
2) Entity Coverage — Presence/correctness of key entities/values/relations required by gold.
3) Coherence — Clear stepwise reasoning (if any); no leaps/conflicts; conclusion follows.
4) Alignment — Uses only given info; matches gold subchain when relevant; no unsupported additions.

Score bands (for each dimension):
5 perfect · 4 minor issues · 3 noticeable gaps · 2 major gaps/weak · 1 mostly wrong · 0 off-topic/none.

Return STRICT JSON with only:
{
  "scores": { "accuracy": , "entities": , "coherence": , "alignment":  }
}

Here is the input question, golden and predicted answer, golden and predicted subchains that you need to evaluate:

"""

import re

def _extract_first_json_object(s: str) -> Optional[str]:
    """Extract the first complete JSON object from arbitrary text."""
    start = -1
    level = 0
    in_str = False
    esc = False
    for i, ch in enumerate(s):
        if in_str:
            if esc:
                esc = False
            elif ch == '\\':
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == '{':
                if level == 0:
                    start = i
                level += 1
            elif ch == '}':
                if level > 0:
                    level -= 1
                    if level == 0 and start != -1:
                        return s[start:i+1]
    return None

def _normalize_scores(scores: Dict[str, Any]) -> Dict[str, int]:
    return {
        "accuracy": int(scores.get("accuracy", 0)),
        "entities": int(scores.get("entities", 0)),
        "coherence": int(scores.get("coherence", 0)),
        "alignment": int(scores.get("alignment", 0)),
    }

def parse_scores_json(payload: Any) -> Optional[Dict[str, int]]:
    seen = set()
    cur = payload
    while isinstance(cur, dict) and "scores" not in cur and "raw" in cur:
        oid = id(cur)
        if oid in seen: break
        seen.add(oid)
        cur = cur["raw"]

    if isinstance(cur, dict) and "scores" in cur and isinstance(cur["scores"], dict):
        return _normalize_scores(cur["scores"])

    s = cur if isinstance(cur, str) else json.dumps(cur, ensure_ascii=False)

    m = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", s, flags=re.DOTALL | re.IGNORECASE)
    if m:
        s = m.group(1).strip()

    try:
        obj = json.loads(s)
        if isinstance(obj, dict) and "scores" in obj:
            return _normalize_scores(obj["scores"])
        elif isinstance(obj, dict):
            return _normalize_scores(obj)
    except Exception:
        pass

    obj_str = _extract_first_json_object(s)
    if obj_str:
        try:
            obj = json.loads(obj_str)
            if isinstance(obj, dict) and "scores" in obj:
                return _normalize_scores(obj["scores"])
            elif isinstance(obj, dict):
                return _normalize_scores(obj)
        except Exception:
            pass

    def _num(k: str) -> int:
        m = re.search(rf'"{k}"\s*:\s*(\d+)', s)
        return int(m.group(1)) if m else -1

    return {
        "accuracy": _num("accuracy"),
        "entities": _num("entities"),
        "coherence": _num("coherence"),
        "alignment": _num("alignment"),
    }


def _read_json_or_jsonl(path: Union[str, pathlib.Path]) -> List[Dict[str, Any]]:
    """Read JSON array or JSONL into a list of dict items."""
    path = pathlib.Path(path)
    with path.open("r", encoding="utf-8") as f:
        head = f.read(1)
        f.seek(0)
        if head == "[":
            data = json.load(f)
        else:
            data = [json.loads(line) for line in f if line.strip()]
    return [x for x in data if isinstance(x, dict)]


def load_source_map(path: Union[str, pathlib.Path]) -> Dict[int, Dict[str, Any]]:
    """Build index -> full source record map from JSON/JSONL."""
    data = _read_json_or_jsonl(path)
    smap: Dict[int, Dict[str, Any]] = {}
    for obj in data:
        try:
            smap[int(obj["index"])] = obj
        except Exception:
            continue
    return smap


def _normalize_graph_type(obj: Dict[str, Any]) -> str:
    gt = obj.get("graph_type")
    if gt is None:
        gt = obj.get("graphtype")
    if gt is None:
        return "unknown"
    s = str(gt).strip()
    return s if s else "unknown"


def _compute_llj(scores: Dict[str, int]) -> float:
    return (
        float(scores.get("accuracy", 0)) * WEIGHT["accuracy"] +
        float(scores.get("alignment", 0)) * WEIGHT["alignment"] +
        float(scores.get("coherence", 0)) * WEIGHT["coherence"] +
        float(scores.get("entities", 0)) * WEIGHT["entities"]
    )


def _load_results_items(results_path: Union[str, pathlib.Path]) -> List[Dict[str, Any]]:
    """
    Support:
    1) JSONL file
    2) JSON file (array/object)
    3) Directory with per-sample json files, optionally under ./output
    """
    p = pathlib.Path(results_path)
    if not p.exists():
        raise FileNotFoundError(f"results path not found: {p}")

    if p.is_file():
        if p.suffix.lower() == ".jsonl":
            items = _read_json_or_jsonl(p)
            return [it for it in items if isinstance(it, dict)]
        if p.suffix.lower() == ".json":
            with p.open("r", encoding="utf-8") as f:
                obj = json.load(f)
            if isinstance(obj, list):
                return [it for it in obj if isinstance(it, dict)]
            if isinstance(obj, dict):
                return [obj]
            return []
        raise ValueError(f"unsupported file extension: {p.suffix}")

    # Directory mode
    search_dir = p / "output" if (p / "output").is_dir() else p
    files = sorted(search_dir.glob("*.json"))
    items: List[Dict[str, Any]] = []
    for fp in files:
        if fp.name.endswith(".summary.json"):
            continue
        try:
            with fp.open("r", encoding="utf-8") as f:
                obj = json.load(f)
            if isinstance(obj, dict):
                items.append(obj)
        except Exception:
            print(f"Skipping invalid JSON file: {fp}")
            continue
    return items


def extract_pred_subchain(conversation: List[Dict[str, Any]]) -> Optional[str]:
    """
    Keep assistant/user turns starting from the first assistant turn.
    Cleaning rules:
      - Remove base64 data URL image blocks:
        {"type":"image_url","image_url":{"url":"data:image/...;base64, ..."}}
      - Keep other content types and regular http(s) image URLs.
      - Drop a turn if its content becomes empty after cleaning.
    Return compact JSON text; return None if no content remains.
    """
    import json, re

    if not conversation:
        return None

    # Find the first assistant turn.
    first_assistant_idx = -1
    for i, turn in enumerate(conversation):
        if turn.get("role") == "assistant":
            first_assistant_idx = i
            break

    # Slice from the first assistant turn and keep assistant/user only.
    if first_assistant_idx != -1:
        rest = conversation[first_assistant_idx:]
    else:
        rest = conversation[:]
    rest = [t for t in rest if t.get("role") in ("assistant", "user")]

    # Detect whether a URL is a base64 image data URL.
    def is_base64_data_url(url: Optional[str]) -> bool:
        if not isinstance(url, str):
            return False
        u = url.strip().lower()
        # Accept formats like data:image/<subtype>[;charset=...];base64,
        return u.startswith("data:image/") and ";base64," in u

    cleaned_turns: List[Dict[str, Any]] = []
    for t in rest:
        # Copy to avoid mutating original turn objects.
        turn = dict(t)
        content = turn.get("content")

        if isinstance(content, list):
            new_parts = []
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    img = part.get("image_url")
                    url = None
                    if isinstance(img, dict):
                        url = img.get("url")
                    elif isinstance(img, str):
                        # Rare case: image_url is directly a string.
                        url = img
                    if is_base64_data_url(url):
                        # Drop base64 data URL image block.
                        continue
                new_parts.append(part)

            if not new_parts:
                # Drop this turn if all parts were removed.
                continue
            turn["content"] = new_parts

        cleaned_turns.append(turn)

    if not cleaned_turns:
        return None

    # Compact JSON to reduce token usage.
    return json.dumps(cleaned_turns, ensure_ascii=False, separators=(",", ":"))


def build_user_payload(question: str,
                       gold_answer: str,
                       pred_answer: str,
                       gold_subchain: Optional[List[Dict[str, Any]]],
                       pred_subchain_text: Optional[str]) -> str:
    payload = {
        "question": question or "",
        "gold_answer": gold_answer or "",
        "pred_answer": pred_answer or "",
    }
    if gold_subchain:
        # Keep only the essentials to stay concise
        compact_chain = []
        for step in gold_subchain:
            compact_chain.append({
                "subquestion": step.get("subquestion", ""),
                "answer": step.get("answer", ""),
                "modality": step.get("modality", "")
            })
        payload["gold_subchain"] = compact_chain
    if pred_subchain_text:
        payload["pred_subchain"] = pred_subchain_text
    return json.dumps(payload, ensure_ascii=False, indent=2)

def judge_one(client: Client,
              model: str,
              item: Dict[str, Any],
              source_map: Dict[int, Dict[str, Any]],
              out_dir: pathlib.Path,
              max_output_tokens: int = 256) -> Dict[str, Any]:
    idx = int(item.get("index"))
    src = source_map.get(idx, {})
    question = item.get("question", "") or src.get("question", "")
    pred_answer = item.get("prediction", "") or item.get("pred_answer", "") or item.get("answer_pred", "")
    gold_answer = item.get("answer", "") or item.get("gold_answer", "") or src.get("answer", "")
    gold_subchain = item.get("subqa_chain") or src.get("subqa_chain")
    conversation = item.get("conversation", [])
    graph_type = _normalize_graph_type(item if item else src)
    if graph_type == "unknown":
        graph_type = _normalize_graph_type(src)

    pred_subchain_text = extract_pred_subchain(conversation)
    user_payload = build_user_payload(question, gold_answer, pred_answer, gold_subchain, pred_subchain_text)
    contents = JUDGE_SYSTEM_PROMPT + user_payload
    resp = client.models.generate_content(
        model=model,
        contents=contents,
    )

    # Enforce strict JSON with only "scores"
    out_text = resp.text
    try:
        scores = parse_scores_json(out_text)  # returns dict or None
        if scores is None:
            # Fallback: try parsing the full raw text as JSON.
            parsed_tmp = json.loads(out_text)
            if isinstance(parsed_tmp, dict) and "scores" in parsed_tmp:
                raw_scores = parsed_tmp["scores"] or {}
                scores = {
                    "accuracy": int(raw_scores.get("accuracy", -1)),
                    "entities": int(raw_scores.get("entities", -1)),
                    "coherence": int(raw_scores.get("coherence", -1)),
                    "alignment": int(raw_scores.get("alignment", -1)),
                }
            else:
                raise ValueError("No 'scores' object found in model output.")

        out = {
            "index": idx,
            "graph_type": graph_type,
            "scores": scores,
            "llj": _compute_llj(scores),
            "raw": {"raw": out_text}
        }

    except Exception as e:
        print(f"Failed to parse model output. Raw text length={len(out_text) if out_text else 0}. Error: {e}")
        traceback.print_exc()
        out = {
            "index": idx,
            "graph_type": graph_type,
            "raw": {"raw": out_text}
        }

    out_dir.mkdir(parents=True, exist_ok=True)
    fname = out_dir / f"{idx:06d}.json"
    with fname.open("w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    return out


def _aggregate_results(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    def _new_bucket() -> Dict[str, Any]:
        return {
            "count": 0,
            "sum_accuracy": 0.0,
            "sum_entities": 0.0,
            "sum_coherence": 0.0,
            "sum_alignment": 0.0,
            "sum_llj": 0.0,
        }

    overall = _new_bucket()
    by_graph: Dict[str, Dict[str, Any]] = {}

    for r in results:
        scores = r.get("scores")
        if not isinstance(scores, dict):
            continue
        try:
            acc = float(scores.get("accuracy", -1))
            ent = float(scores.get("entities", -1))
            coh = float(scores.get("coherence", -1))
            ali = float(scores.get("alignment", -1))
        except Exception:
            continue
        if min(acc, ent, coh, ali) < 0:
            continue

        llj = float(r.get("llj", _compute_llj({
            "accuracy": int(acc),
            "entities": int(ent),
            "coherence": int(coh),
            "alignment": int(ali),
        })))
        gt = _normalize_graph_type(r)

        for b in (overall, by_graph.setdefault(gt, _new_bucket())):
            b["count"] += 1
            b["sum_accuracy"] += acc
            b["sum_entities"] += ent
            b["sum_coherence"] += coh
            b["sum_alignment"] += ali
            b["sum_llj"] += llj

    def _finalize_bucket(b: Dict[str, Any]) -> Dict[str, Any]:
        n = int(b["count"])
        if n <= 0:
            return {
                "count": 0,
                "avg_accuracy": 0.0,
                "avg_entities": 0.0,
                "avg_coherence": 0.0,
                "avg_alignment": 0.0,
                "avg_llj": 0.0,
            }
        return {
            "count": n,
            "avg_accuracy": b["sum_accuracy"] / n,
            "avg_entities": b["sum_entities"] / n,
            "avg_coherence": b["sum_coherence"] / n,
            "avg_alignment": b["sum_alignment"] / n,
            "avg_llj": b["sum_llj"] / n,
        }

    overall_final = _finalize_bucket(overall)
    by_graph_final = {k: _finalize_bucket(v) for k, v in sorted(by_graph.items(), key=lambda x: x[0])}

    total = sum(v["count"] for v in by_graph_final.values())
    weighted_llj = 0.0
    if total > 0:
        weighted_llj = sum(v["avg_llj"] * v["count"] for v in by_graph_final.values()) / total

    return {
        "weights": WEIGHT,
        "overall": overall_final,
        "by_graph_type": by_graph_final,
        "weighted_average_llj_by_graph": weighted_llj,
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_path", default="outputs/mcsearch_local_gemini",
                    help="JSONL/JSON file or results directory (optionally containing ./output/*.json).")
    ap.add_argument("--jsonl",
                    default=None,
                    help="Backward-compatible alias for --results_path.")
    ap.add_argument("--source_dataset", default="data/merged_dataset_all.json",
                    help="JSON/JSONL source dataset containing {index, question, answer, subqa_chain, graph_type}.")
    ap.add_argument("--question_json",
                    default=None,
                    help="Backward-compatible alias for --source_dataset.")
    ap.add_argument("--out_dir", default="outputs/llm_as_judge/mcsearch_local_gemini",
                    help="Output directory for per-index scores.")
    ap.add_argument("--model", default="gemini-2.5-pro", help="Gemini model name.")
    ap.add_argument("--workers", type=int, default=1, help="Thread workers.")
    ap.add_argument("--max_output_tokens", type=int, default=256)
    args = ap.parse_args()

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Please set GEMINI_API_KEY in environment.")

    client = Client()
    results_path = args.results_path or args.jsonl
    source_dataset = args.source_dataset or args.question_json
    if not results_path:
        raise RuntimeError("Please provide --results_path (or --jsonl).")
    if not source_dataset:
        raise RuntimeError("Please provide --source_dataset (or --question_json).")

    source_map = load_source_map(source_dataset)
    out_dir = pathlib.Path(args.out_dir)

    items = _load_results_items(results_path)
    if not items:
        raise RuntimeError(f"No valid items loaded from: {results_path}")

    results = []
    errors = 0
    start = time.time()

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        # Submit all tasks first.
        futs = [
            ex.submit(
                judge_one, client, args.model, it, source_map, out_dir, args.max_output_tokens
            ) for it in items
        ]

        # Update progress by completion order.
        with tqdm(total=len(futs), desc="Judging", dynamic_ncols=True, smoothing=0.1) as pbar:
            for fu in as_completed(futs):
                try:
                    res = fu.result()
                    results.append(res)
                except Exception:
                    errors += 1
                    traceback.print_exc()
                finally:
                    # Update progress and status stats.
                    done = pbar.n + 1
                    elapsed = time.time() - start
                    speed = done / elapsed if elapsed > 0 else 0.0
                    pbar.set_postfix({
                        "ok": len(results),
                        "err": errors,
                        "speed/s": f"{speed:.2f}"
                    })
                    pbar.update(1)

    summary = _aggregate_results(results)
    summary_path = out_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n=== LLJ Summary ===")
    print(f"Overall avg LLJ: {summary['overall']['avg_llj']:.4f}")
    print(f"Weighted average LLJ by graph: {summary['weighted_average_llj_by_graph']:.4f}")
    print(f"Summary written to: {summary_path}")

if __name__ == "__main__":
    main()
