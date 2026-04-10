#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Unified entrypoint for MC-Search evaluation.

This launcher delegates to backbone-specific evaluators.
"""

import argparse
import os
import runpy
import sys
from typing import Dict


SCRIPT_BY_BACKBONE: Dict[str, str] = {
    "gpt": "gpt/mc_search_evaluate.py",
    "gemini": "gemini/mc_search_evaluate.py",
    "internvl": "internvl/mc_search_evaluate.py",
    "qwenvl": "qwenvl/mc_search_evaluate.py",
    "qwen": "qwenvl/mc_search_evaluate.py",
}


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--backbone", type=str, default=None)
    p.add_argument("--launch_llm_judge", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--judge_model", type=str, default="gemini-2.5-pro")
    p.add_argument("--judge_workers", type=int, default=1)
    p.add_argument("--judge_max_output_tokens", type=int, default=256)
    p.add_argument("--judge_out_dir", type=str, default=None)
    p.add_argument("-h", "--help", action="store_true")
    return p


def _extract_arg_value(argv: list[str], names: list[str]) -> str | None:
    """Extract first matching CLI arg value from passthrough argv."""
    for i, tok in enumerate(argv):
        for name in names:
            if tok == name:
                if i + 1 < len(argv):
                    return argv[i + 1]
            if tok.startswith(name + "="):
                return tok.split("=", 1)[1]
    return None


def _print_wrapper_help() -> None:
    msg = """
Usage:
  python src/mc_search_evaluate_unified.py --backbone <name> [evaluator args...]

Backbones:
  gpt | gemini | internvl | qwenvl | qwen

Examples:
  python src/mc_search_evaluate_unified.py --backbone gpt
  python src/mc_search_evaluate_unified.py --backbone internvl --results_path /path/to/results
  python src/mc_search_evaluate_unified.py --backbone qwenvl --help

Notes:
  - All non-wrapper args are passed through directly to the selected evaluator.
  - Behavior stays identical to running each backbone's original mc_search_evaluate.py.
  - Set --launch_llm_judge to run src/llm_as_judge/judge.py after evaluator finishes.
""".strip()
    print(msg)


def main() -> None:
    parser = _build_parser()
    known, passthrough = parser.parse_known_args(sys.argv[1:])

    if known.help and not known.backbone:
        _print_wrapper_help()
        return

    if not known.backbone:
        raise SystemExit("Missing required --backbone. Use --help for usage.")

    backbone = known.backbone.strip().lower()
    target_rel = SCRIPT_BY_BACKBONE.get(backbone)
    if not target_rel:
        valid = ", ".join(sorted(set(SCRIPT_BY_BACKBONE.keys())))
        raise SystemExit(f"Unsupported --backbone '{known.backbone}'. Valid: {valid}")

    base_dir = os.path.dirname(os.path.abspath(__file__))
    target_path = os.path.join(base_dir, target_rel)
    if not os.path.exists(target_path):
        raise SystemExit(f"Target evaluator not found: {target_path}")

    forwarded = list(passthrough)
    if known.help:
        forwarded.append("--help")

    old_argv = sys.argv[:]
    try:
        sys.argv = [target_path] + forwarded
        runpy.run_path(target_path, run_name="__main__")
    finally:
        sys.argv = old_argv

    if known.launch_llm_judge:
        judge_rel = "llm_as_judge/judge.py"
        judge_path = os.path.join(base_dir, judge_rel)
        if not os.path.exists(judge_path):
            raise SystemExit(f"LLM-as-judge script not found: {judge_path}")

        results_path = _extract_arg_value(forwarded, ["--results_path", "--results_jsonl"])
        if not results_path:
            results_path = os.path.join("outputs", f"mcsearch_local_{backbone}")

        source_dataset = _extract_arg_value(forwarded, ["--source_dataset", "--question_json"])
        if not source_dataset:
            source_dataset = os.path.join("data", "merged_dataset_all.json")

        save_detail = _extract_arg_value(forwarded, ["--save_detail"])
        if save_detail:
            eval_base_dir = os.path.dirname(save_detail) or "."
        else:
            rp = results_path.rstrip("/\\")
            if os.path.basename(rp) == "output":
                eval_base_dir = os.path.dirname(rp) or "."
            else:
                eval_base_dir = rp
        judge_out_dir = known.judge_out_dir or os.path.join(eval_base_dir, "llm_as_judge")

        judge_argv = [
            judge_path,
            "--results_path", results_path,
            "--source_dataset", source_dataset,
            "--out_dir", judge_out_dir,
            "--model", known.judge_model,
            "--workers", str(known.judge_workers),
            "--max_output_tokens", str(known.judge_max_output_tokens),
        ]
        old_argv = sys.argv[:]
        try:
            sys.argv = judge_argv
            runpy.run_path(judge_path, run_name="__main__")
        finally:
            sys.argv = old_argv


if __name__ == "__main__":
    main()
