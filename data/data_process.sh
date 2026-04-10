#!/usr/bin/env bash

# If launched via `sh`, re-exec with bash.
if [ -z "${BASH_VERSION:-}" ]; then
  exec bash "$0" "$@"
fi

set -euo pipefail

# Complete data processing pipeline:
# 1) Download Visualized_base_en_v1.5.pth
# 2) Download and export MC-Search data via Python script
# 3) Remove unnecessary local HF Arrow folder (merged_dataset)
# 4) Extract KB embedding tarball

# -----------------------------
# Config (override by env vars)
# -----------------------------
REPO_ID="${REPO_ID:-YennNing/MC-Search}"
REVISION="${REVISION:-main}"
OUTPUT_DIR="${OUTPUT_DIR:-data}"
EXPORT_FORMAT="${EXPORT_FORMAT:-json}"  # json | jsonl
KEEP_MERGED_DATASET_DIR="${KEEP_MERGED_DATASET_DIR:-0}"  # 1=keep, 0=remove
REMOVE_TAR_AFTER_EXTRACT="${REMOVE_TAR_AFTER_EXTRACT:-1}" # 1=remove tar.gz (default on)
DOWNLOAD_MODEL="${DOWNLOAD_MODEL:-1}" # 1=download model before data pipeline

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"     # .../data
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"                    # repo root
if [[ -f "${SCRIPT_DIR}/download_mc_search_data.py" ]]; then
  DOWNLOAD_PY="${SCRIPT_DIR}/download_mc_search_data.py"
elif [[ -f "${REPO_ROOT}/src/download_mc_search_data.py" ]]; then
  DOWNLOAD_PY="${REPO_ROOT}/src/download_mc_search_data.py"
else
  echo "ERROR: download_mc_search_data.py not found in:" >&2
  echo "  - ${SCRIPT_DIR}/download_mc_search_data.py" >&2
  echo "  - ${REPO_ROOT}/src/download_mc_search_data.py" >&2
  exit 1
fi

if [[ -f "${SCRIPT_DIR}/model.sh" ]]; then
  MODEL_SH="${SCRIPT_DIR}/model.sh"
elif [[ -f "${REPO_ROOT}/model.sh" ]]; then
  MODEL_SH="${REPO_ROOT}/model.sh"
else
  MODEL_SH=""
fi

OUTPUT_DIR_ABS="${REPO_ROOT}/${OUTPUT_DIR}"

MERGED_DIR="${OUTPUT_DIR_ABS}/merged_dataset"
KB_ROOT="${OUTPUT_DIR_ABS}/KB"
NESTED_KB_DIR="${KB_ROOT}/data/KB"
KB_TAR="${KB_ROOT}/knowledge_base_emb.tar.gz"

if [[ "${DOWNLOAD_MODEL}" == "1" ]]; then
  echo "============================================================"
  echo "[Step 1/4] Download Visualized_base_en_v1.5.pth"
  echo "============================================================"
  if [[ -z "${MODEL_SH}" ]]; then
    echo "ERROR: model.sh not found in:" >&2
    echo "  - ${SCRIPT_DIR}/model.sh" >&2
    echo "  - ${REPO_ROOT}/model.sh" >&2
    exit 1
  fi
  bash "${MODEL_SH}"
else
  echo "[Skip] DOWNLOAD_MODEL=0, skip model download step."
fi

echo "============================================================"
echo "[Step 2/4] Download and export merged dataset"
echo "repo_id      : ${REPO_ID}"
echo "revision     : ${REVISION}"
echo "output_dir   : ${OUTPUT_DIR} (repo-relative)"
echo "export_format: ${EXPORT_FORMAT}"
echo "============================================================"

python "${DOWNLOAD_PY}" \
  --repo-id "${REPO_ID}" \
  --revision "${REVISION}" \
  --output-dir "${OUTPUT_DIR_ABS}" \
  --export-format "${EXPORT_FORMAT}"

# Flatten KB path: KB/data/KB/* -> KB/*
if [[ -d "${NESTED_KB_DIR}" ]]; then
  shopt -s dotglob nullglob
  for p in "${NESTED_KB_DIR}"/*; do
    mv -f "$p" "${KB_ROOT}/"
  done
  shopt -u dotglob nullglob
  rm -rf "${KB_ROOT}/data"
  echo "Flattened KB path to: ${KB_ROOT}"
fi

echo
echo "============================================================"
echo "[Step 3/4] Remove unnecessary files/folders"
echo "============================================================"
if [[ "${KEEP_MERGED_DATASET_DIR}" == "1" ]]; then
  echo "KEEP_MERGED_DATASET_DIR=1, skip removing: ${MERGED_DIR}"
else
  if [[ -d "${MERGED_DIR}" ]]; then
    rm -rf "${MERGED_DIR}"
    echo "Removed: ${MERGED_DIR}"
  else
    echo "Not found, skip: ${MERGED_DIR}"
  fi
fi

# Remove stale jsonl when exporting json (optional cleanup)
if [[ "${EXPORT_FORMAT}" == "json" ]]; then
  STALE_JSONL="${OUTPUT_DIR_ABS}/merged_dataset_all.jsonl"
  if [[ -f "${STALE_JSONL}" ]]; then
    rm -f "${STALE_JSONL}"
    echo "Removed stale file: ${STALE_JSONL}"
  fi
fi

echo
echo "============================================================"
echo "[Step 4/4] Extract KB embeddings"
echo "============================================================"
if [[ ! -f "${KB_TAR}" ]]; then
  echo "ERROR: tar file not found: ${KB_TAR}" >&2
  exit 1
fi

mkdir -p "${KB_ROOT}"
tar -xzf "${KB_TAR}" -C "${KB_ROOT}"
echo "Extracted: ${KB_TAR} -> ${KB_ROOT}"

if [[ "${REMOVE_TAR_AFTER_EXTRACT}" == "1" ]]; then
  rm -f "${KB_TAR}"
  echo "Removed tar archive: ${KB_TAR}"
fi

echo
echo "Done."
echo "Export file:"
if [[ "${EXPORT_FORMAT}" == "json" ]]; then
  echo "  ${OUTPUT_DIR}/merged_dataset_all.json"
else
  echo "  ${OUTPUT_DIR}/merged_dataset_all.jsonl"
fi
