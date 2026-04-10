#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, re, json, argparse, glob
from collections import defaultdict
from typing import List, Dict, Tuple, Optional, Any
from tqdm import tqdm
import numpy as np
import torch

# ===================== Common utils =====================
def count_tokens(text: str) -> int:
    try:
        import tiktoken
        enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text or ""))
    except Exception:
        return len([t for t in re.split(r"\s+", (text or "").strip()) if t])

def normalize_text(s: str) -> str:
    s = (s or "").lower()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = re.sub(r"[^a-z0-9]", " ", s)
    return re.sub(r"\s+", " ", s).strip()

def f1_recall_score(pred: str, gt: str) -> float:
    pt = normalize_text(pred).split()
    gt = normalize_text(gt).split()
    if not pt or not gt: return 0.0
    common = set(pt) & set(gt)
    if not common: return 0.0
    p = len(common)/len(pt); r = len(common)/len(gt)
    return 2*p*r/(p+r) if (p+r)>0 else 0.0

def load_jsonl_or_json(path: str) -> List[dict]:
    with open(path, "r", encoding="utf-8") as f:
        first = f.read(1); f.seek(0)
        if first == "[":
            return json.load(f)
        out = []
        for ln in f:
            ln = ln.strip()
            if ln:
                try: out.append(json.loads(ln))
                except: pass
        return out

def _sort_key_by_filename(path: str):
    base = os.path.basename(path)
    stem, _ext = os.path.splitext(base)
    if stem.isdigit():
        return (0, int(stem))
    return (1, stem)

def load_results_auto(path: str) -> List[dict]:
    """
    Support either:
      1) a json/jsonl file
      2) a directory containing per-sample jsons (e.g., <run_dir>/output/*.json)
    """
    if os.path.isfile(path):
        return load_jsonl_or_json(path)

    if not os.path.isdir(path):
        raise FileNotFoundError(f"results path does not exist: {path}")

    candidate_files: List[str] = []
    output_dir = os.path.join(path, "output")
    if os.path.isdir(output_dir):
        candidate_files = glob.glob(os.path.join(output_dir, "*.json"))
    else:
        candidate_files = glob.glob(os.path.join(path, "*.json"))

    candidate_files = [p for p in candidate_files if os.path.isfile(p)]
    candidate_files.sort(key=_sort_key_by_filename)

    rows: List[dict] = []
    for fp in candidate_files:
        try:
            with open(fp, "r", encoding="utf-8") as f:
                obj = json.load(f)
            if isinstance(obj, dict):
                rows.append(obj)
        except Exception:
            pass
    return rows

def enrich_rows_with_source(rows: List[dict], source_rows: List[dict]) -> List[dict]:
    """
    Merge source gold fields by index when rows only contain model outputs.
    Keeps existing prediction/conversation from rows.
    """
    src_by_index: Dict[Any, dict] = {x.get("index"): x for x in source_rows if x.get("index") is not None}
    out: List[dict] = []
    for r in rows:
        idx = r.get("index")
        src = src_by_index.get(idx)
        if not src:
            out.append(r)
            continue
        merged = dict(src)
        merged.update(r)
        out.append(merged)
    return out

def load_sid2fact(all_docs_path: str) -> Dict[str, str]:
    sid2fact = {}
    data = load_jsonl_or_json(all_docs_path)
    for obj in data:
        sid = obj.get("snippet_id"); fact = obj.get("fact")
        if sid and fact: sid2fact[sid] = fact
    if not sid2fact:
        raise RuntimeError(f"No facts in {all_docs_path}")
    return sid2fact

# ===================== Matrix loaders =====================
def l2_normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-12
    return mat / norms

def load_text_matrix_and_mapping(emb_matrix_path: str, mapping_path: str):
    M = np.load(emb_matrix_path, mmap_mode="r").astype("float32")
    with open(mapping_path, "r", encoding="utf-8") as f:
        m = json.load(f)
    if isinstance(m, list):
        sid_list = m
    else:
        sid_list = [sid for _, sid in sorted(((int(k), v) for k, v in m.items()), key=lambda x: x[0])]
    if M.shape[0] != len(sid_list):
        raise ValueError(f"Emb rows {M.shape[0]} != mapping size {len(sid_list)}")
    M = l2_normalize(M)
    sid2idx = {sid: i for i, sid in enumerate(sid_list)}
    return M, sid2idx

def load_image_matrix_and_mapping(img_emb_matrix_path: str, img_mapping_path: str):
    IM = np.load(img_emb_matrix_path, mmap_mode="r").astype("float32")
    with open(img_mapping_path, "r", encoding="utf-8") as f:
        m = json.load(f)
    if isinstance(m, list):
        iid_list = m
    else:
        iid_list = [iid for _, iid in sorted(((int(k), v) for k, v in m.items()), key=lambda x: x[0])]
    if IM.shape[0] != len(iid_list):
        raise ValueError(f"Image emb rows {IM.shape[0]} != mapping size {len(iid_list)}")
    IM = l2_normalize(IM)
    iid2idx = {str(iid): i for i, iid in enumerate(iid_list)}
    return IM, iid2idx

# ===================== Caption / URL → image_id =====================
def load_url2imageid(filtered_image_infos_path: str) -> Dict[str, str]:
    data = load_jsonl_or_json(filtered_image_infos_path)
    url2iid: Dict[str, str] = {}
    for obj in data:
        url = obj.get("imgUrl") or obj.get("url")
        iid = obj.get("image_id")
        if url and iid is not None:
            url2iid[str(url).strip()] = str(iid)
    return url2iid

def load_caption2imageid(filtered_image_infos_path: str) -> Dict[str, str]:
    data = load_jsonl_or_json(filtered_image_infos_path)
    cap2iid: Dict[str, str] = {}
    for obj in data:
        title = obj.get("title")
        iid = obj.get("image_id")
        if title and iid is not None:
            cap2iid[str(title).strip()] = str(iid)
    return cap2iid

# ===================== Parse Multi-turn <Search> (including pseudo-search + caption) =====================
def _extract_caption_texts_from_user_content(user_content: Any) -> List[str]:
    caps = []
    if isinstance(user_content, str):
        for m in re.finditer(r"Caption\s*:\s*(.+)", user_content, flags=re.I):
            caps.append(m.group(1).strip())
        return caps
    if isinstance(user_content, list):
        for part in user_content:
            if isinstance(part, dict) and part.get("type") == "text":
                t = (part.get("text") or "").strip()
                m = re.match(r"Caption\s*:\s*(.+)", t, flags=re.I)
                if m:
                    caps.append(m.group(1).strip())
    return caps

import re
from typing import List, Dict, Any

def _extract_image_urls_from_user_content(user_content: Any) -> List[str]:
    urls: List[str] = []
    if isinstance(user_content, str):
        for m in re.finditer(r"https?://[^\s\"']+", user_content):
            urls.append(m.group(0))
        return urls
    if isinstance(user_content, list):
        for part in user_content:
            if isinstance(part, dict) and part.get("type") == "image_url":
                u = (((part.get("image_url") or {}).get("url")) or "").strip()
                if u.startswith(("http://", "https://")):
                    urls.append(u)
    return urls

def _extract_docs_from_user_content(user_content: Any) -> str:
    docs = []
    if isinstance(user_content, str):
        if "Contents of retrieved documents:" in user_content:
            docs.append(user_content.split("Contents of retrieved documents:", 1)[1].strip())
    elif isinstance(user_content, list):
        for part in user_content:
            if isinstance(part, dict) and part.get("type") == "text":
                t = (part.get("text") or "")
                if t.startswith("Contents of retrieved documents:"):
                    docs.append(t.split("Contents of retrieved documents:", 1)[1].strip())
    return "\n\n".join(docs) if docs else None

def _clean_query(q: str) -> str:
    return (q or "").strip().strip('>"').strip()

# ---------- Multi-turn assistant: capture all <Search> entries within one assistant message ----------
def parse_retrieval_turns_mm(conversation: List[dict]) -> List[Dict[str, Any]]:
    """
    Returns list of dict:
      {
        "type": "text" | "img_input" | "img_text",
        "query": str or None,
        "retrieved_text": str or None,
        "image_urls": List[str]
      }
    Rules: for each assistant message:
      1) Find *all* <Search> directives in content in appearance order (finditer)
      2) Copy the immediate next user returned text/images to these retrieval turns
    """
    turns: List[Dict[str, Any]] = []
    i = 0
    while i < len(conversation):
        msg = conversation[i]
        if msg.get("role") != "assistant":
            i += 1
            continue

        content = msg.get("content", "") or ""
        # Scan in order: extract all three <Search> types as events and preserve order
        events = []
        for m in re.finditer(r"(?:^|\n)\s*<Search>\s*(.+?)(?=(?:\n\s*<|\Z))", content, flags=re.S):
            body = m.group(1)
            # Determine type + query
            if re.search(r"(?:Local\s+)?No\s+Retrieval", body, flags=re.I):
                continue
            if re.search(r"(?:Local\s+)?Image Retrieval with Input Image", body, flags=re.I):
                events.append(("img_input", None))
            else:
                m_img_text = re.search(r"(?:Local\s+)?Image Retrieval with Text Query\s*:\s*(.+)", body, flags=re.I)
                m_text = re.search(r"(?:Local\s+)?Text Retrieval\s*:\s*(.+)", body, flags=re.I)
                if m_img_text:
                    events.append(("img_text", _clean_query(m_img_text.group(1))))
                elif m_text:
                    events.append(("text", _clean_query(m_text.group(1))))
                else:
                    # Unrecognized; skip
                    pass

        if not events:
            i += 1
            continue

        # Use the immediate next user message (if any) as returned content
        retrieved_text = None
        image_urls: List[str] = []
        if i + 1 < len(conversation) and conversation[i + 1].get("role") == "user":
            uc = conversation[i + 1].get("content", "")
            retrieved_text = _extract_docs_from_user_content(uc)
            image_urls = _extract_image_urls_from_user_content(uc)

        # Emit one turn for each <Search> event in this assistant message (in order)
        for rtype, query in events:
            turns.append({
                "type": rtype,
                "query": query,
                "retrieved_text": retrieved_text,
                "image_urls": image_urls if rtype != "text" else [],  # Text retrieval does not need images
            })

        i += 1
    return turns

def _parse_one_assistant_strict(a_msg: dict, next_user_msg: Optional[dict]) -> List[Dict[str, Any]]:
    """
    Strict parser for one assistant message:
    - Segment by '<Sub-Question>' start positions.
    - Parse all <Search> entries in each segment.
    - Skip 'No Retrieval'.
    - Keep turns even when next user feedback is missing.
    """
    content = (a_msg.get("content") or "")
    retrieved_text_joined = None
    if next_user_msg and next_user_msg.get("role") == "user":
        retrieved_text_joined = _extract_docs_from_user_content(next_user_msg.get("content"))

    turns: List[Dict[str, Any]] = []
    subq_iter = list(re.finditer(r"<Sub-Question>", content))
    if subq_iter:
        boundaries = [m.start() for m in subq_iter]
        boundaries.append(len(content))
        m_end = re.search(r"<End>", content)
        end_pos = m_end.start() if m_end else len(content)

        for i in range(len(boundaries) - 1):
            start = boundaries[i]
            stop = min(boundaries[i + 1], end_pos)
            seg = content[start:stop]

            for sm in re.finditer(r"<Search>\s*(?P<sbody>.+?)(?=(?:\n\s*<[^>]+>|$))", seg, flags=re.S):
                sbody = sm.group("sbody")
                if re.search(r"\bNo\s+Retrieval\b", sbody, flags=re.I):
                    continue
                if re.search(r"(?:Local\s+)?Image Retrieval with Input Image", sbody, flags=re.I):
                    turns.append({"type": "img_input", "query": None, "retrieved_text": retrieved_text_joined, "image_urls": []})
                    continue
                m_img_text = re.search(r"(?:Local\s+)?Image Retrieval with Text Query\s*:\s*(.+)", sbody, flags=re.I)
                if m_img_text:
                    turns.append({"type": "img_text", "query": _clean_query(m_img_text.group(1)), "retrieved_text": retrieved_text_joined, "image_urls": []})
                    continue
                m_text = re.search(r"(?:Local\s+)?Text Retrieval\s*:\s*(.+)", sbody, flags=re.I)
                if m_text:
                    turns.append({"type": "text", "query": _clean_query(m_text.group(1)), "retrieved_text": retrieved_text_joined, "image_urls": []})
                    continue
        if turns:
            return turns

    for sm in re.finditer(r"<Search>\s*(?P<sbody>.+?)(?=(?:\n\s*<[^>]+>|$))", content, flags=re.S):
        sbody = sm.group("sbody")
        if re.search(r"\bNo\s+Retrieval\b", sbody, flags=re.I):
            continue
        if re.search(r"(?:Local\s+)?Image Retrieval with Input Image", sbody, flags=re.I):
            turns.append({"type": "img_input", "query": None, "retrieved_text": retrieved_text_joined, "image_urls": []})
            continue
        m_img_text = re.search(r"(?:Local\s+)?Image Retrieval with Text Query\s*:\s*(.+)", sbody, flags=re.I)
        if m_img_text:
            turns.append({"type": "img_text", "query": _clean_query(m_img_text.group(1)), "retrieved_text": retrieved_text_joined, "image_urls": []})
            continue
        m_text = re.search(r"(?:Local\s+)?Text Retrieval\s*:\s*(.+)", sbody, flags=re.I)
        if m_text:
            turns.append({"type": "text", "query": _clean_query(m_text.group(1)), "retrieved_text": retrieved_text_joined, "image_urls": []})
            continue
    return turns

# ---------- Auto selection ----------
def parse_retrieval_turns_auto(conversation: List[dict]) -> List[Dict[str, Any]]:
    a_indices = [i for i, m in enumerate(conversation) if m.get("role") == "assistant"]
    if not a_indices:
        return []

    if len(a_indices) == 1:
        a_idx = a_indices[0]
        a_msg = conversation[a_idx]
        content = (a_msg.get("content") or "")
        num_search = len(re.findall(r"<Search>\s*", content))
        has_subq = bool(re.search(r"<Sub-Question>", content))
        if num_search >= 2 and has_subq:
            next_user = conversation[a_idx + 1] if (a_idx + 1 < len(conversation) and conversation[a_idx + 1].get("role") == "user") else None
            return _parse_one_assistant_strict(a_msg, next_user)
        return parse_retrieval_turns_mm(conversation)

    last_a_idx = a_indices[-1]
    head_conv = conversation[:last_a_idx]
    head_turns = parse_retrieval_turns_mm(head_conv)

    a_msg = conversation[last_a_idx]
    next_user = conversation[last_a_idx + 1] if (last_a_idx + 1 < len(conversation) and conversation[last_a_idx + 1].get("role") == "user") else None
    tail_turns = _parse_one_assistant_strict(a_msg, next_user)
    return head_turns + tail_turns


# ===================== Maximum-weight matching =====================
def max_weight_matching(sim: np.ndarray) -> List[Tuple[int, int]]:
    if sim.size == 0:
        return []
    try:
        from scipy.optimize import linear_sum_assignment
        row_ind, col_ind = linear_sum_assignment(-sim)  # maximize
        return list(zip(row_ind.tolist(), col_ind.tolist()))
    except Exception:
        pairs = []
        used_p = set(); used_g = set()
        flat = [ (i, j, sim[i, j]) for i in range(sim.shape[0]) for j in range(sim.shape[1]) ]
        flat.sort(key=lambda x: -x[2])
        for i, j, _ in flat:
            if i in used_p or j in used_g: continue
            pairs.append((i, j)); used_p.add(i); used_g.add(j)
        return pairs

# ===================== LocalRetriever (as provided in your implementation) =====================
from visual_bge.modeling import Visualized_BGE
import faiss

def build_kb_index(emb_path_or_dir: str, mapping_path: str, mmap: bool = True):
    mat = np.load(emb_path_or_dir, mmap_mode="r" if mmap else None).astype("float32")
    with open(mapping_path, "r", encoding="utf-8") as f:
        m = json.load(f)
    if isinstance(m, list):
        id_list = m
    else:
        id_list = [sid for _, sid in sorted(((int(k), v) for k, v in m.items()), key=lambda x: x[0])]
    mat = l2_normalize(mat)
    dim = mat.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(mat)
    return index, id_list, dim

def load_sid2fact_file(all_docs_file: str) -> Dict[str, str]:
    sid2fact: Dict[str, str] = {}
    data = load_jsonl_or_json(all_docs_file)
    for obj in data:
        sid = obj.get("snippet_id"); fact = obj.get("fact")
        if sid and fact: sid2fact[sid] = fact
    return sid2fact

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
        self.sid2fact = load_sid2fact_file(all_docs_file)

        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.encoder = Visualized_BGE(model_name_bge=bge_name, model_weight=bge_weight).to(device)
        self.encoder.eval()
        torch.set_grad_enabled(False)

        self.score_threshold = score_threshold

    def encode_query(self, text: str) -> np.ndarray:
        with torch.no_grad():
            q = self.encoder.encode(text=text)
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

# ===================== Image hits: maximum-weight matching + ID equality =====================
def compute_image_hits(
    pred_image_iids: List[str],
    gold_sid_image: List[str],
    iid2idx: Dict[str, int],
    IM: np.ndarray
) -> List[int]:
    hits = [0] * len(gold_sid_image)
    pred_keep = [(i, iid) for i, iid in enumerate(pred_image_iids) if iid in iid2idx]
    gold_keep = [(pos, iid) for pos, iid in enumerate(gold_sid_image) if iid in iid2idx]
    if not pred_keep or not gold_keep:
        return hits
    P_idx = np.array([iid2idx[iid] for _, iid in pred_keep], dtype=int)
    G_idx = np.array([iid2idx[iid] for _, iid in gold_keep], dtype=int)
    sim = IM[P_idx] @ IM[G_idx].T
    pairs = max_weight_matching(sim)
    for pi, gj in pairs:
        pred_iid = pred_keep[pi][1]
        gold_iid = gold_keep[gj][1]
        gold_pos = gold_keep[gj][0]
        if pred_iid == gold_iid:
            hits[gold_pos] = 1
    return hits


def aggregate_reports_by_graph_type(
    reports: List[Dict[str, Any]],
    metrics: Tuple[str, ...] = (
        "f1", "hit_per_step_rate","deviation_rollouts",
    ),
) -> Dict[str, Any]:
    sums: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    counts: Dict[str, int] = defaultdict(int)
    missing_type = 0

    for rec in reports:
        gtype = rec.get("graph_type") or rec.get("graphtype")
        if not gtype:
            missing_type += 1
            continue
        gtype = str(gtype)
        counts[gtype] += 1

        for m in metrics:
            v = rec.get(m)
            if m in ("redundancy_rollouts", "deviation_rollouts") and isinstance(v, (int, float)) and v > 8:
                v = 8
            if isinstance(v, (int, float)):
                sums[gtype][m] += float(v)

    print("\n=== Averages by graph_type ===")
    for gtype in sorted(counts.keys()):
        n = counts[gtype]
        print(f"\n[{gtype}]  count={n}")
        for m in metrics:
            if m not in sums[gtype]:
                continue
            avg = sums[gtype][m] / max(1, n)
            if ("tokens" not in m) and ("steps" not in m) and ("deviation" not in m) and ("redundancy" not in m):
                print(f"{m}: {avg * 100:.2f}")
            else:
                print(f"{m}: {avg:.2f}")

    if missing_type:
        print(f"\n[Note] {missing_type} records had no graph_type.")

    return {
        "counts": dict(counts),
        "averages": {
            gt: {m: (sums[gt][m] / max(1, counts[gt])) for m in sums[gt].keys()}
            for gt in counts.keys()
        },
        "missing_graph_type": missing_type,
    }

# ===================== Evaluate =====================
def evaluate(
    results_path: str,
    all_docs_path: str,
    emb_matrix_path: str,
    mapping_path: str,
    img_emb_matrix_path: str,
    img_mapping_path: str,
    filtered_image_infos_path: str,
    # retriever params
    doc_emb_dir: str,
    bge_weight: str,
    bge_name: str = "BAAI/bge-base-en-v1.5",
    score_threshold: float = 0.0,
    source_dataset_path: Optional[str] = None,
    save_detail: Optional[str] = None
):
    rows = load_results_auto(results_path)
    if source_dataset_path:
        source_rows = load_jsonl_or_json(source_dataset_path)
        rows = enrich_rows_with_source(rows, source_rows)

    sid2fact = load_sid2fact(all_docs_path)

    M, sid2idx = load_text_matrix_and_mapping(emb_matrix_path, mapping_path)
    IM, iid2idx = load_image_matrix_and_mapping(img_emb_matrix_path, img_mapping_path)
    caption2iid = load_caption2imageid(filtered_image_infos_path)
    url2iid = load_url2imageid(filtered_image_infos_path)  # kept for potential future use
    device = "cuda" if torch.cuda.is_available() else "cpu"
    retriever = LocalRetriever(
        doc_emb_dir=doc_emb_dir,
        all_docs_file=all_docs_path,
        bge_weight=bge_weight,
        bge_name=bge_name,
        device=device,
        score_threshold=score_threshold
    )

    reports = []
    agg = dict(n=0, f1_sum=0.0, hit_overall_sum=0, hit_per_step_sum=0.0,
               deviation_sum=0, over_tokens_sum=0)

    for rec in tqdm(rows, desc="Eval"):
        idx = rec.get("index")
        pr = rec
        graph_type = pr.get("graph_type") or pr.get("graphtype")
        gt_answer = (pr.get("answer") or "").strip()
        pred = (rec.get("prediction") or "").strip()
        conv = rec.get("conversation") or []
        subqa_chain = pr.get("subqa_chain") or []

        if not gt_answer or len(subqa_chain) == 0:
            continue

        # 1) F1
        f1 = 0.0 if "<Thought>" in pred or "I cannot answer" in pred else f1_recall_score(pred, gt_answer)

        # 2) gold steps & tokens
        gold_steps = 0
        gold_query_tokens = 0
        gold_doc_tokens = 0
        gold_sid_ordered_text: List[str] = []
        gold_sid_image: List[str] = []

        for s in subqa_chain:
            modality = s.get("modality", "")
            sid = s.get("supporting_fact_id")
            if not sid: continue
            if modality == "text":
                gold_steps += 1
                gold_query_tokens += count_tokens(s.get("subquestion", ""))
                gold_doc_tokens += count_tokens(sid2fact.get(sid, ""))
                gold_sid_ordered_text.append(sid)
            elif modality == "image":
                gold_sid_image.append(str(sid))
                gold_steps += 1

        # 3) parse turns
        turns = parse_retrieval_turns_auto(conv)
        gold_steps = 0
        gold_query_tokens = 0
        gold_doc_tokens = 0

        gold_sid_ordered_text: List[str] = []
        gold_sid_image: List[str] = []
        gold_order: List[Tuple[str, str]] = []  # original order [('text'|'image', sid_str), ...]

        for s in subqa_chain:
            modality = s.get("modality", "")
            sid = s.get("supporting_fact_id")
            if not sid:
                continue
            sid_str = str(sid)

            if modality == "text":
                gold_steps += 1
                gold_query_tokens += count_tokens(s.get("subquestion", ""))
                gold_doc_tokens += count_tokens(sid2fact.get(sid, ""))
                gold_sid_ordered_text.append(sid)  # keep original string/ID
                gold_order.append(("text", sid_str))
            elif modality == "image":
                gold_steps += 1
                gold_sid_image.append(sid_str)
                gold_order.append(("image", sid_str))

        # 3) parse model retrieval turns (multi-modal)
        turns = parse_retrieval_turns_auto(conv)

        # tokens (model side)
        model_steps = len(turns)
        model_query_tokens = sum(count_tokens(t.get("query") or "") for t in turns)
        model_doc_tokens = sum(sum(count_tokens(rt) for rt in (t.get("retrieved_texts") or [])) for t in turns)
        model_total_tokens = model_query_tokens + model_doc_tokens
        gold_total_tokens = gold_query_tokens + gold_doc_tokens
        # can be positive/negative
        over_tokens = model_total_tokens - gold_total_tokens

        # 4) text hits: use LocalRetriever.top1(query) -> sid
        pred_text_sids: List[str] = []
        for t in turns:
            if t.get("type") == "text":
                q = (t.get("query") or "").strip()
                if not q:
                    continue
                _, sids, score = retriever.top1(q)
                if sids:
                    pred_text_sids.append(sids[0])

        # 5) image hits: URL -> image_id (or your existing caption->iid logic)
        pred_image_iids: List[str] = []
        for t in turns:
            if t.get("type") in ("img_input", "img_text"):
                for url in (t.get("image_urls") or []):
                    iid = url2iid.get(url)
                    if iid:
                        pred_image_iids.append(str(iid))

        # 6) image hits: max-weight matching + ID equality
        image_hits = compute_image_hits(
            pred_image_iids=pred_image_iids,
            gold_sid_image=gold_sid_image,  # already a str list
            iid2idx=iid2idx,
            IM=IM
        )

        # 7) text hits: max-weight matching + exact ID equality
        text_hits: List[int] = []
        if pred_text_sids and gold_sid_ordered_text:
            P = len(pred_text_sids); G = len(gold_sid_ordered_text)
            sim = np.zeros((P, G), dtype="float32")
            for i, psid in enumerate(pred_text_sids):
                for j, gsid in enumerate(gold_sid_ordered_text):
                    sim[i, j] = 1.0 if psid == gsid else 0.0
            pairs = max_weight_matching(sim)
            gold_matched = {str(gsid): 0 for gsid in gold_sid_ordered_text}
            for pi, gj in pairs:
                if sim[pi, gj] >= 1.0:
                    gold_matched[str(gold_sid_ordered_text[gj])] = 1
            text_hits = [gold_matched[str(gsid)] for gsid in gold_sid_ordered_text]
        else:
            text_hits = [0] * len(gold_sid_ordered_text)

        # 8) combine: strictly align by original gold order & force length == gold_steps
        text_hit_map = {str(sid): h for sid, h in zip(gold_sid_ordered_text, text_hits)}
        image_hit_map = {sid: h for sid, h in zip(gold_sid_image, image_hits)}

        step_hits: List[int] = []
        for typ, sid_str in gold_order:
            if typ == "text":
                step_hits.append(int(text_hit_map.get(sid_str, 0)))
            else:
                step_hits.append(int(image_hit_map.get(sid_str, 0)))

        # Enforce length; if mismatched, pad with zeros / truncate (should be equal in theory)
        if len(step_hits) < gold_steps:
            step_hits += [0] * (gold_steps - len(step_hits))
        elif len(step_hits) > gold_steps:
            step_hits = step_hits[:gold_steps]

        hit_overall = 1 if any(step_hits) else 0
        hit_per_step = sum(step_hits) / max(1, len(step_hits))
        deviation = abs(model_steps - gold_steps)  # can be positive/negative


        reports.append({
            "index": idx,
            "graph_type": graph_type,
            "f1": f1,
            "hit_per_step": step_hits,
            "hit_overall": hit_overall,
            "hit_per_step_rate": hit_per_step,
            "model_steps": model_steps,
            "gold_steps": gold_steps,
            "deviation_rollouts": deviation,
            "model_query_tokens": model_query_tokens,
            "model_retrieved_tokens": model_doc_tokens,
            "model_total_tokens": model_total_tokens,
            "gold_query_tokens": gold_query_tokens,
            "gold_retrieved_tokens": gold_doc_tokens,
            "gold_total_tokens": gold_total_tokens,
            "overretrieval_tokens": over_tokens,
        })

        # agg
        agg["n"] = agg.get("n", 0) + 1
        agg["f1_sum"] = agg.get("f1_sum", 0.0) + f1
        agg["hit_overall_sum"] = agg.get("hit_overall_sum", 0) + hit_overall
        agg["hit_per_step_sum"] = agg.get("hit_per_step_sum", 0.0) + hit_per_step
        agg["deviation_sum"] = agg.get("deviation_sum", 0) + deviation
        agg["over_tokens_sum"] = agg.get("over_tokens_sum", 0) + over_tokens

    # summary
    n = max(1, agg["n"])
    summary = {
        "count": agg["n"],
        "f1_avg": agg["f1_sum"]/n,
        "hit_overall_rate": agg["hit_overall_sum"]/n,
        "hit_per_step_rate": agg["hit_per_step_sum"]/n,
        "rollouts_deviation": agg["deviation_sum"]/n,
        "overretrieval_tokens_avg": agg["over_tokens_sum"]/n,
    }
    print("\n=== Summary ===")
    for k, v in summary.items():
        print(f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}")

    by_graph_type = aggregate_reports_by_graph_type(reports)

    if save_detail:
        with open(save_detail, "w", encoding="utf-8") as f:
            for r in reports:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        with open(save_detail + ".summary.json", "w", encoding="utf-8") as f:
            json.dump(
                {"overall": summary, "by_graph_type": by_graph_type},
                f, ensure_ascii=False, indent=2
            )

    return summary, reports


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    # Supports both a file (json/jsonl) and a directory (e.g., .../mrag_local_internvl_new)
    ap.add_argument("--results_path",
                    default="/home/xuyingn2/MMAG/webqa/outputs/mrag_local_internvl_new")
    # Backward-compatible alias
    ap.add_argument("--results_jsonl", default=None)

    # Text gold and matrices
    ap.add_argument("--all_docs",
                    default="/home/xuyingn2/MMAG/data3/all_docs.json")
    ap.add_argument("--emb_matrix",
                    default="/home/xuyingn2/MMAG/data3/base/docs_embeddings.npy")
    ap.add_argument("--doc_mapping",
                    default="/home/xuyingn2/MMAG/data3/base/doc_index2snippet.json")

    # Image embeddings and mapping
    ap.add_argument("--img_emb_matrix",
                    default="/home/xuyingn2/MMAG/data3/base/img_embeddings.npy")
    ap.add_argument("--img_mapping",
                    default="/home/xuyingn2/MMAG/data3/base/img_index2imageid.json")

    # caption/url mapping
    ap.add_argument("--filtered_image_infos",
                    default="/home/xuyingn2/MMAG/data3/filtered_image_infos.json")

    # Retriever config (for text retrieval accuracy)
    ap.add_argument("--doc_emb_dir",
                    default="/home/xuyingn2/MMAG/data3/base")
    ap.add_argument("--bge_weight",
                    default="/home/xuyingn2/MMAG/webqa/Visualized_base_en_v1.5.pth",
                    help="Path to Visualized_BGE weights (consistent with trained/exported BGE weights)")
    ap.add_argument("--bge_name",
                    default="BAAI/bge-base-en-v1.5")
    ap.add_argument("--score_threshold",
                    type=float, default=0.0)

    # Optional source dataset for merging gold fields (answer/subqa_chain/etc.) by index
    ap.add_argument("--source_dataset",
                    default=None)

    ap.add_argument("--save_detail",
                    default="/home/xuyingn2/MMAG/webqa/src/internvl/save_detail_internvl_mc_search.jsonl")

    args = ap.parse_args()
    results_path = args.results_jsonl if args.results_jsonl else args.results_path

    evaluate(
        results_path=results_path,
        all_docs_path=args.all_docs,
        emb_matrix_path=args.emb_matrix,
        mapping_path=args.doc_mapping,
        img_emb_matrix_path=args.img_emb_matrix,
        img_mapping_path=args.img_mapping,
        filtered_image_infos_path=args.filtered_image_infos,
        doc_emb_dir=args.doc_emb_dir,
        bge_weight=args.bge_weight,
        bge_name=args.bge_name,
        score_threshold=args.score_threshold,
        source_dataset_path=args.source_dataset,
        save_detail=args.save_detail or None
    )
