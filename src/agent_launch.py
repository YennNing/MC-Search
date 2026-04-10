#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Unified entrypoint for MC-Search agent runners.

This launcher delegates to backbone-specific mc_search_agent.py scripts so
backbone behavior remains unchanged.
"""

import argparse
import os
import runpy
import sys
from typing import Dict


SCRIPT_BY_BACKBONE: Dict[str, str] = {
    "gpt": "gpt/mc_search_agent.py",
    "gemini": "gemini/mc_search_agent.py",
    "internvl": "internvl/mc_search_agent.py",
    "qwenvl": "qwenvl/mc_search_agent.py",
    "qwen": "qwenvl/mc_search_agent.py",
}


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--backbone", type=str, default=None)
    p.add_argument("-h", "--help", action="store_true")
    return p


def _print_wrapper_help() -> None:
    msg = """
Usage:
  python src/launch_agent.py --backbone <name> [agent args...]

Backbones:
  gpt | gemini | internvl | qwenvl | qwen

Examples:
  python src/launch_agent.py --backbone gpt
  python src/launch_agent.py --backbone internvl
  python src/launch_agent.py --backbone qwenvl --help

Notes:
  - All non-wrapper args are forwarded directly to the selected agent script.
  - This wrapper does not change any backbone-specific logic.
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
        valid = ", ".join(sorted(SCRIPT_BY_BACKBONE.keys()))
        raise SystemExit(
            f"Unsupported --backbone '{known.backbone}'. "
            f"Accepted values: {valid}"
        )

    base_dir = os.path.dirname(os.path.abspath(__file__))
    target_path = os.path.join(base_dir, target_rel)
    if not os.path.exists(target_path):
        available = sorted(
            b for b, rel in SCRIPT_BY_BACKBONE.items()
            if os.path.exists(os.path.join(base_dir, rel))
        )
        raise SystemExit(
            f"Target agent script not found for backbone '{known.backbone}': {target_path}\n"
            f"Available backbones in current workspace: {', '.join(available) if available else '(none)'}"
        )

    forwarded = list(passthrough)
    if known.help:
        forwarded.append("--help")

    old_argv = sys.argv[:]
    try:
        sys.argv = [target_path] + forwarded
        runpy.run_path(target_path, run_name="__main__")
    finally:
        sys.argv = old_argv


if __name__ == "__main__":
    main()
