#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Download merged MC-Search dataset + KB files.

Default source:
  - repo_id: YennNing/MC-Search
  - repo_type: dataset
"""

import argparse
import base64
import json
import os
import sys
from datetime import date, datetime
from typing import Any, Dict, Iterator, List, Optional


_DROP = object()


DEFAULT_EXPORT_FIELDS = [
    "index",
    "question",
    "answer",
    "image_ids",
    "graph_type",
    "subqa_chain",
]


def _iter_rows_with_split(dataset: Any, include_split: bool = False) -> Iterator[Dict[str, Any]]:
    """
    Yield rows from Dataset or DatasetDict.
    Adds a 'split' field when source is DatasetDict.
    """
    try:
        # DatasetDict-like
        items = dataset.items()  # type: ignore[attr-defined]
        for split_name, split_ds in items:
            for row in split_ds:
                if isinstance(row, dict):
                    out = dict(row)
                else:
                    out = {"value": row}
                if include_split:
                    out["split"] = split_name
                yield out
        return
    except Exception:
        pass

    # Single Dataset-like
    for row in dataset:
        if isinstance(row, dict):
            yield dict(row)
        else:
            yield {"value": row}


def _to_jsonable(obj: Any) -> Any:
    """
    Recursively convert common non-JSON-serializable objects to JSON-safe values.
    """
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj

    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            vv = _to_jsonable(v)
            if vv is _DROP:
                continue
            out[str(k)] = vv
        return out

    if isinstance(obj, (list, tuple, set)):
        out = []
        for v in obj:
            vv = _to_jsonable(v)
            if vv is _DROP:
                continue
            out.append(vv)
        return out

    if isinstance(obj, (datetime, date)):
        return obj.isoformat()

    if isinstance(obj, (bytes, bytearray)):
        return {
            "__type__": "bytes",
            "base64": base64.b64encode(bytes(obj)).decode("utf-8"),
        }

    # numpy support (without importing hard dependency)
    try:
        import numpy as np  # type: ignore

        if isinstance(obj, np.generic):
            return obj.item()
        if isinstance(obj, np.ndarray):
            return obj.tolist()
    except Exception:
        pass

    # PIL image support (e.g., PngImageFile)
    try:
        from PIL import Image  # type: ignore

        if isinstance(obj, Image.Image):
            return _DROP
    except Exception:
        pass

    # Hugging Face image object with to_dict()
    if hasattr(obj, "to_dict") and callable(getattr(obj, "to_dict")):
        try:
            return _to_jsonable(obj.to_dict())
        except Exception:
            pass

    # Final fallback
    return str(obj)


def _normalize_row_for_export(row: Dict[str, Any], export_fields: List[str]) -> Dict[str, Any]:
    """
    Project each row to target schema/field order.
    Also normalize common alias keys.
    """
    alias_map = {
        "graph_type": ["graph_type", "graphtype"],
    }
    out: Dict[str, Any] = {}
    for k in export_fields:
        if k in row:
            out[k] = row[k]
            continue
        alias_candidates = alias_map.get(k, [])
        found = False
        for ak in alias_candidates:
            if ak in row:
                out[k] = row[ak]
                found = True
                break
        if not found:
            out[k] = None
    return out


def _dataset_total_rows(dataset: Any) -> Optional[int]:
    try:
        # DatasetDict: num_rows is usually a dict {split: n}
        n = getattr(dataset, "num_rows", None)
        if isinstance(n, dict):
            return int(sum(int(v) for v in n.values()))
        if isinstance(n, int):
            return int(n)
    except Exception:
        pass
    return None


def _export_merged_json(
    dataset: Any,
    out_path: str,
    fmt: str,
    export_fields: List[str],
    include_split: bool = False,
) -> int:
    """
    Export Dataset/DatasetDict to one merged file:
    - jsonl: one JSON object per line
    - json: one JSON array containing all rows
    Returns number of exported rows.
    """
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    n = 0
    total = _dataset_total_rows(dataset)

    try:
        from tqdm import tqdm
    except Exception:
        def tqdm(x, **kwargs):  # type: ignore
            return x

    if fmt == "jsonl":
        with open(out_path, "w", encoding="utf-8") as f:
            for row in tqdm(
                _iter_rows_with_split(dataset, include_split=include_split),
                total=total,
                desc="Export",
                unit="row",
            ):
                row2 = _normalize_row_for_export(row, export_fields=export_fields)
                f.write(json.dumps(_to_jsonable(row2), ensure_ascii=False) + "\n")
                n += 1
        return n

    if fmt == "json":
        with open(out_path, "w", encoding="utf-8") as f:
            f.write("[\n")
            first = True
            for row in tqdm(
                _iter_rows_with_split(dataset, include_split=include_split),
                total=total,
                desc="Export",
                unit="row",
            ):
                if not first:
                    f.write(",\n")
                row2 = _normalize_row_for_export(row, export_fields=export_fields)
                f.write(json.dumps(_to_jsonable(row2), ensure_ascii=False))
                first = False
                n += 1
            f.write("\n]\n")
        return n

    raise ValueError(f"Unsupported export format: {fmt}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download merged MC-Search dataset and KB files only."
    )
    parser.add_argument(
        "--repo-id",
        type=str,
        default="YennNing/MC-Search",
        help="Hugging Face repository id.",
    )
    parser.add_argument(
        "--dataset-name",
        type=str,
        default=None,
        help="Optional config name for load_dataset(). Leave empty if not needed.",
    )
    parser.add_argument(
        "--revision",
        type=str,
        default="main",
        help="Branch, tag, or commit hash.",
    )
    parser.add_argument(
        "--token",
        type=str,
        default=None,
        help="Hugging Face access token. If omitted, HF_TOKEN/HUGGINGFACE_TOKEN is used.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./data/MC-Search-clean",
        help="Root output directory.",
    )
    parser.add_argument(
        "--save-format",
        type=str,
        default="hf",
        choices=["hf", "parquet"],
        help=(
            "How to save the merged dataset locally: "
            "'hf' = save_to_disk() directory, "
            "'parquet' = one parquet file per split."
        ),
    )
    parser.add_argument(
        "--streaming",
        action="store_true",
        help=(
            "Use streaming=True when loading dataset. "
            "Note: streaming datasets cannot be saved with save_to_disk() directly."
        ),
    )
    parser.add_argument(
        "--export-merged",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Export one merged file after loading dataset. "
            "Default: enabled. Disable with --no-export-merged."
        ),
    )
    parser.add_argument(
        "--export-format",
        type=str,
        default="json",
        choices=["jsonl", "json"],
        help="Format of merged export file.",
    )
    parser.add_argument(
        "--export-path",
        type=str,
        default=None,
        help=(
            "Path for merged export file. "
            "Default: <output-dir>/merged_dataset_all.<jsonl|json>"
        ),
    )
    parser.add_argument(
        "--export-fields",
        nargs="*",
        default=DEFAULT_EXPORT_FIELDS,
        help=(
            "Field list for exported records (preserves this order). "
            "Default matches MC-Search training JSON format."
        ),
    )
    parser.add_argument(
        "--include-split",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Include split in exported records. Default: disabled.",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=8,
        help="Parallel workers for KB download.",
    )
    args = parser.parse_args()

    try:
        from datasets import DatasetDict, load_dataset
    except Exception:
        print(
            "Missing dependency: datasets\n"
            "Install it with:\n"
            "  pip install datasets",
            file=sys.stderr,
        )
        return 1

    try:
        from huggingface_hub import snapshot_download
    except Exception:
        print(
            "Missing dependency: huggingface_hub\n"
            "Install it with:\n"
            "  pip install huggingface_hub",
            file=sys.stderr,
        )
        return 1

    token = args.token or os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_TOKEN")
    output_dir = os.path.abspath(args.output_dir)
    merged_dir = os.path.join(output_dir, "merged_dataset")
    kb_dir = os.path.join(output_dir, "KB")

    os.makedirs(output_dir, exist_ok=True)

    print("=" * 80)
    print("[1/2] Loading merged dataset via datasets.load_dataset(...)")
    print(f"repo_id   : {args.repo_id}")
    print(f"revision  : {args.revision}")
    print(f"streaming : {args.streaming}")
    print(f"save_fmt  : {args.save_format}")
    print(f"output_dir: {output_dir}")
    print("=" * 80)

    load_kwargs = {
        "path": args.repo_id,
        "revision": args.revision,
    }
    if token:
        load_kwargs["token"] = token
    if args.dataset_name:
        load_kwargs["name"] = args.dataset_name
    if args.streaming:
        load_kwargs["streaming"] = True

    dataset = load_dataset(**load_kwargs)

    if args.streaming:
        print(
            "\n[Warning] You enabled --streaming.\n"
            "Streaming dataset is iterable and cannot be directly saved with save_to_disk()."
        )
        print("For a local saved merged dataset, please run without --streaming.")
        print("Continuing to download KB only...\n")
    else:
        print("[Info] Dataset loaded successfully.")
        if isinstance(dataset, DatasetDict):
            print(f"[Info] Splits: {list(dataset.keys())}")
        else:
            print("[Info] Single split dataset detected.")

        if args.export_merged:
            export_ext = "jsonl" if args.export_format == "jsonl" else "json"
            export_path = (
                os.path.abspath(args.export_path)
                if args.export_path
                else os.path.join(output_dir, f"merged_dataset_all.{export_ext}")
            )
            print(f"[Export] Writing merged {args.export_format} file to: {export_path}")
            print(f"[Export] Fields: {args.export_fields}")
            exported_n = _export_merged_json(
                dataset,
                export_path,
                args.export_format,
                export_fields=args.export_fields,
                include_split=bool(args.include_split),
            )
            print(f"[Done] Exported {exported_n} rows.")

        if args.save_format == "hf":
            print(f"[Save] Saving merged dataset to: {merged_dir}")
            dataset.save_to_disk(merged_dir)
            print("[Done] Merged dataset saved with save_to_disk().")
            print(
                "[Load later] from datasets import load_from_disk\n"
                f"             ds = load_from_disk('{merged_dir}')"
            )

        elif args.save_format == "parquet":
            parquet_dir = os.path.join(output_dir, "merged_parquet")
            os.makedirs(parquet_dir, exist_ok=True)

            if isinstance(dataset, DatasetDict):
                for split_name, split_ds in dataset.items():
                    out_path = os.path.join(parquet_dir, f"{split_name}.parquet")
                    print(f"[Save] Exporting split '{split_name}' to: {out_path}")
                    split_ds.to_parquet(out_path)
            else:
                out_path = os.path.join(parquet_dir, "data.parquet")
                print(f"[Save] Exporting dataset to: {out_path}")
                dataset.to_parquet(out_path)

            print("[Done] Merged dataset exported to parquet.")
            print(f"[Info] Output dir: {parquet_dir}")

    print("\n" + "=" * 80)
    print("[2/2] Downloading KB files only")
    print(f"target_dir: {kb_dir}")
    print("=" * 80)

    snapshot_path = snapshot_download(
        repo_id=args.repo_id,
        repo_type="dataset",
        revision=args.revision,
        local_dir=kb_dir,
        allow_patterns=["data/KB/**"],
        token=token,
        max_workers=max(1, int(args.max_workers)),
    )

    print(f"[Done] KB downloaded to: {snapshot_path}")
    print("\nAll finished.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
