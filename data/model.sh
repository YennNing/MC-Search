#!/usr/bin/env bash

# If launched via `sh`, re-exec with bash.
if [ -z "${BASH_VERSION:-}" ]; then
  exec bash "$0" "$@"
fi

set -euo pipefail

# Download Visualized_base_en_v1.5.pth from Hugging Face:
#   repo: BAAI/bge-visualized
#   file: Visualized_base_en_v1.5.pth

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"  # .../data
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"                 # repo root

REPO_ID="${REPO_ID:-BAAI/bge-visualized}"
FILENAME="${FILENAME:-Visualized_base_en_v1.5.pth}"
REVISION="${REVISION:-main}"
OUT_PATH="${OUT_PATH:-${REPO_ROOT}/${FILENAME}}"
FORCE="${FORCE:-0}"  # 1 = overwrite existing file

if [[ -f "${OUT_PATH}" && "${FORCE}" != "1" ]]; then
  echo "[Skip] File already exists: ${OUT_PATH}"
  echo "Set FORCE=1 to re-download."
  exit 0
fi

mkdir -p "$(dirname "${OUT_PATH}")"

echo "============================================================"
echo "[Model Download]"
echo "repo_id : ${REPO_ID}"
echo "file    : ${FILENAME}"
echo "revision: ${REVISION}"
echo "output  : ${OUT_PATH}"
echo "============================================================"

# Prefer huggingface_hub if available; fallback to curl.
if python - <<'PY' >/dev/null 2>&1
import importlib.util
raise SystemExit(0 if importlib.util.find_spec("huggingface_hub") else 1)
PY
then
  HF_TOKEN_VALUE="${HF_TOKEN:-${HUGGINGFACE_TOKEN:-}}"
  export REPO_ID FILENAME REVISION OUT_PATH HF_TOKEN_VALUE
  python - <<'PY'
import os
from huggingface_hub import hf_hub_download

repo_id = os.environ["REPO_ID"]
filename = os.environ["FILENAME"]
revision = os.environ["REVISION"]
out_path = os.environ["OUT_PATH"]
token = os.environ.get("HF_TOKEN_VALUE") or None

local_dir = os.path.dirname(out_path)
hf_hub_download(
    repo_id=repo_id,
    filename=filename,
    revision=revision,
    local_dir=local_dir,
    local_dir_use_symlinks=False,
    token=token,
    repo_type="model",
)
print(f"[Done] Downloaded to: {out_path}")
PY
else
  URL="https://huggingface.co/${REPO_ID}/resolve/${REVISION}/${FILENAME}"
  echo "[Info] huggingface_hub not found, fallback to curl."
  echo "[Info] URL: ${URL}"
  curl -L "${URL}" -o "${OUT_PATH}"
  echo "[Done] Downloaded to: ${OUT_PATH}"
fi
