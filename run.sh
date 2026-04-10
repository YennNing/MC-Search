#!/usr/bin/env bash
set -euo pipefail

# Unified runner for agent + evaluation.
# Supports backbone: gpt | gemini | internvl | qwenvl
# Uses launchers:
#   - src/agent_launch.py
#   - src/eval_launch.py

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT_DIR}"

KEY_FILE="${ROOT_DIR}/.api_keys.sh"

OPENAI_API_KEY_ARG="" # <- Your OpenAI API key here
GEMINI_API_KEY_ARG="" # <- Your Gemini API key here
SAVE_KEYS="0"

# -----------------------------
# Defaults (override via args)
# -----------------------------
BACKBONE=""
MODE="all"                      # agent | eval | all
DATASET_PATH="data/merged_dataset_all.json"
OUTPUT_ROOT="outputs"
DATA_ROOT="data/KB"

DOC_EMB_DIR="${DATA_ROOT}/knowledge_base_emb"
IMG_EMB_DIR="${DATA_ROOT}/knowledge_base_emb"
CAP_EMB_DIR="${DATA_ROOT}/knowledge_base_emb"
ALL_DOCS_FILE="${DATA_ROOT}/all_docs.json"
IMAGE_CAPTIONS_FILE="${DATA_ROOT}/filtered_image_infos.json"
IMAGE_ID2PATH_FILE="${DATA_ROOT}/filtered_image_infos.json"
EMB_MATRIX="${DATA_ROOT}/knowledge_base_emb/docs_embeddings.npy"
DOC_MAPPING="${DATA_ROOT}/knowledge_base_emb/doc_index2snippet.json"
IMG_EMB_MATRIX="${DATA_ROOT}/knowledge_base_emb/img_embeddings.npy"
IMG_MAPPING="${DATA_ROOT}/knowledge_base_emb/img_index2imageid.json"
BGE_WEIGHT="${ROOT_DIR}/Visualized_base_en_v1.5.pth"
BGE_NAME="BAAI/bge-base-en-v1.5"
SCORE_THRESHOLD="0.0"
MAX_WORKERS="1"

GPT_MODEL="gpt-4o-mini"
GEMINI_MODEL="gemini-2.5-flash"
INTERNVL_BACKEND="lmdeploy"     # lmdeploy | hf
INTERNVL_MODEL_ID="OpenGVLab/InternVL3_5-8B"
INTERNVL_SESSION_LEN="32768"
INTERNVL_TP="1"
INTERNVL_TORCH_DTYPE="bfloat16" # bfloat16 | float16
INTERNVL_MAX_NEW_TOKENS="128"

QWEN_MODEL_ID="Qwen/Qwen2-VL-7B-Instruct"
QWEN_ATTN_IMPL=""
QWEN_DTYPE="auto"               # auto | bfloat16 | float16
QWEN_MAX_NEW_TOKENS="128"
CUDA_VISIBLE_DEVICES_ARG="4"

# Optional LLM-as-Judge (triggered during eval stage)
LAUNCH_LLM_JUDGE="0"
JUDGE_MODEL="gemini-2.5-pro"
JUDGE_WORKERS="1"
JUDGE_MAX_OUTPUT_TOKENS="256"
JUDGE_OUT_DIR=""


print_help() {
  cat <<'EOF'
Usage:
  bash run.sh --backbone <gpt|gemini|internvl|qwenvl> [options]

Options:
  --mode <agent|eval|all>          Run stage(s). Default: all
  --dataset <path>                 Test dataset JSON. Default: data/merged_dataset_all.json
  --output-root <dir>              Output root directory. Default: outputs
  --data-root <dir>                KB root directory. Default: data/KB
  --run-name <name>                Dataset/output run name. Default: mrag_local_<backbone>_new
  --max-workers <n>                Parallel workers. Default: 1
  --score-threshold <float>        Retriever threshold. Default: 0.0
  --bge-weight <path>              BGE weight path
  --bge-name <name>                BGE model name. Default: BAAI/bge-base-en-v1.5

Model options:
  --gpt-model <name>               Default: gpt-4o-mini
  --gemini-model <name>            Default: gemini-2.5-flash
  --internvl-backend <name>        lmdeploy|hf. Default: lmdeploy
  --internvl-model-id <name>       Default: OpenGVLab/InternVL3_5-8B
  --internvl-session-len <int>     Default: 32768
  --internvl-tp <int>              Default: 1
  --internvl-torch-dtype <name>    bfloat16|float16. Default: bfloat16
  --internvl-max-new-tokens <int>  Default: 128
  --qwen-model-id <name>           Default: Qwen/Qwen2-VL-7B-Instruct
  --qwen-attn-impl <name>          e.g. flash_attention_2
  --qwen-dtype <name>              auto|bfloat16|float16. Default: auto
  --qwen-max-new-tokens <int>      Default: 128
  --cuda <id>                      Set CUDA_VISIBLE_DEVICES for gemini run

API key options:
  --openai-api-key <key>           OPENAI API key
  --gemini-api-key <key>           GEMINI API key
  --save-keys                      Save provided keys to .api_keys.sh

LLM-as-Judge options (eval stage):
  --launch-llm-judge               Run LLM-as-Judge after evaluator
  --judge-model <name>             Default: gemini-2.5-pro
  --judge-workers <n>              Default: 1
  --judge-max-output-tokens <n>    Default: 256
  --judge-out-dir <path>           Optional override for judge output dir

Examples:
  bash run.sh --backbone gpt --mode all --openai-api-key "sk-..."
  bash run.sh --backbone gemini --mode agent --gemini-api-key "AIza..."
  bash run.sh --backbone internvl --mode all --internvl-backend lmdeploy
  bash run.sh --backbone qwenvl --mode all --qwen-dtype bfloat16
  bash run.sh --backbone gpt --mode eval --run-name mcsearch_local_gpt
EOF
}

die() {
  echo "ERROR: $*" >&2
  exit 1
}

# Load stored keys if present
if [[ -f "${KEY_FILE}" ]]; then
  # shellcheck source=/dev/null
  source "${KEY_FILE}"
fi

RUN_NAME=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --backbone) BACKBONE="${2:-}"; shift 2 ;;
    --mode) MODE="${2:-}"; shift 2 ;;
    --dataset) DATASET_PATH="${2:-}"; shift 2 ;;
    --output-root) OUTPUT_ROOT="${2:-}"; shift 2 ;;
    --data-root) DATA_ROOT="${2:-}"; shift 2 ;;
    --run-name) RUN_NAME="${2:-}"; shift 2 ;;
    --max-workers) MAX_WORKERS="${2:-}"; shift 2 ;;
    --score-threshold) SCORE_THRESHOLD="${2:-}"; shift 2 ;;
    --bge-weight) BGE_WEIGHT="${2:-}"; shift 2 ;;
    --bge-name) BGE_NAME="${2:-}"; shift 2 ;;
    --gpt-model) GPT_MODEL="${2:-}"; shift 2 ;;
    --gemini-model) GEMINI_MODEL="${2:-}"; shift 2 ;;
    --internvl-backend) INTERNVL_BACKEND="${2:-}"; shift 2 ;;
    --internvl-model-id) INTERNVL_MODEL_ID="${2:-}"; shift 2 ;;
    --internvl-session-len) INTERNVL_SESSION_LEN="${2:-}"; shift 2 ;;
    --internvl-tp) INTERNVL_TP="${2:-}"; shift 2 ;;
    --internvl-torch-dtype) INTERNVL_TORCH_DTYPE="${2:-}"; shift 2 ;;
    --internvl-max-new-tokens) INTERNVL_MAX_NEW_TOKENS="${2:-}"; shift 2 ;;
    --qwen-model-id) QWEN_MODEL_ID="${2:-}"; shift 2 ;;
    --qwen-attn-impl) QWEN_ATTN_IMPL="${2:-}"; shift 2 ;;
    --qwen-dtype) QWEN_DTYPE="${2:-}"; shift 2 ;;
    --qwen-max-new-tokens) QWEN_MAX_NEW_TOKENS="${2:-}"; shift 2 ;;
    --launch-llm-judge) LAUNCH_LLM_JUDGE="1"; shift 1 ;;
    --judge-model) JUDGE_MODEL="${2:-}"; shift 2 ;;
    --judge-workers) JUDGE_WORKERS="${2:-}"; shift 2 ;;
    --judge-max-output-tokens) JUDGE_MAX_OUTPUT_TOKENS="${2:-}"; shift 2 ;;
    --judge-out-dir) JUDGE_OUT_DIR="${2:-}"; shift 2 ;;
    --cuda) CUDA_VISIBLE_DEVICES_ARG="${2:-}"; shift 2 ;;
    --openai-api-key) OPENAI_API_KEY_ARG="${2:-}"; shift 2 ;;
    --gemini-api-key) GEMINI_API_KEY_ARG="${2:-}"; shift 2 ;;
    --save-keys) SAVE_KEYS="1"; shift 1 ;;
    -h|--help) print_help; exit 0 ;;
    *) die "Unknown argument: $1" ;;
  esac
done

[[ -n "${BACKBONE}" ]] || die "Missing --backbone"
[[ "${BACKBONE}" == "gpt" || "${BACKBONE}" == "gemini" || "${BACKBONE}" == "internvl" || "${BACKBONE}" == "qwenvl" ]] || die "--backbone must be gpt|gemini|internvl|qwenvl"
[[ "${MODE}" == "agent" || "${MODE}" == "eval" || "${MODE}" == "all" ]] || die "--mode must be agent|eval|all"

if [[ -z "${RUN_NAME}" ]]; then
  RUN_NAME="mcsearch_local_${BACKBONE}"
fi

# Recompute path family from DATA_ROOT (can be overridden by --data-root)
DOC_EMB_DIR="${DATA_ROOT}/knowledge_base_emb"
IMG_EMB_DIR="${DATA_ROOT}/knowledge_base_emb"
CAP_EMB_DIR="${DATA_ROOT}/knowledge_base_emb"
ALL_DOCS_FILE="${DATA_ROOT}/all_docs.json"
IMAGE_CAPTIONS_FILE="${DATA_ROOT}/all_image_infos.json"
IMAGE_ID2PATH_FILE="${DATA_ROOT}/all_image_infos.json"
EMB_MATRIX="${DATA_ROOT}/knowledge_base_emb/docs_embeddings.npy"
DOC_MAPPING="${DATA_ROOT}/knowledge_base_emb/doc_index2snippet.json"
IMG_EMB_MATRIX="${DATA_ROOT}/knowledge_base_emb/img_embeddings.npy"
IMG_MAPPING="${DATA_ROOT}/knowledge_base_emb/img_index2imageid.json"

# Apply key args to env
if [[ -n "${OPENAI_API_KEY_ARG}" ]]; then
  export OPENAI_API_KEY="${OPENAI_API_KEY_ARG}"
fi
if [[ -n "${GEMINI_API_KEY_ARG}" ]]; then
  export GEMINI_API_KEY="${GEMINI_API_KEY_ARG}"
fi

if [[ "${SAVE_KEYS}" == "1" ]]; then
  {
    echo "#!/usr/bin/env bash"
    if [[ -n "${OPENAI_API_KEY:-}" ]]; then
      echo "export OPENAI_API_KEY='${OPENAI_API_KEY}'"
    fi
    if [[ -n "${GEMINI_API_KEY:-}" ]]; then
      echo "export GEMINI_API_KEY='${GEMINI_API_KEY}'"
    fi
  } > "${KEY_FILE}"
  chmod 600 "${KEY_FILE}"
  echo "[Info] Saved keys to ${KEY_FILE}"
fi

mkdir -p "${OUTPUT_ROOT}"

run_agent() {
  echo "[Run] Agent (${BACKBONE})"
  if [[ "${BACKBONE}" == "gpt" ]]; then
    [[ -n "${OPENAI_API_KEY:-}" ]] || die "OPENAI_API_KEY is not set. Pass --openai-api-key or use --save-keys."
    python src/agent_launch.py \
      --backbone gpt \
      --test_dataset "${DATASET_PATH}" \
      --dataset_name "${RUN_NAME}" \
      --meta_save_path "${OUTPUT_ROOT}" \
      --doc_emb_dir "${DOC_EMB_DIR}" \
      --img_emb_dir "${IMG_EMB_DIR}" \
      --cap_emb_dir "${CAP_EMB_DIR}" \
      --all_docs_file "${ALL_DOCS_FILE}" \
      --image_captions_file "${IMAGE_CAPTIONS_FILE}" \
      --image_id2path_file "${IMAGE_ID2PATH_FILE}" \
      --bge_weight "${BGE_WEIGHT}" \
      --bge_name "${BGE_NAME}" \
      --score_threshold "${SCORE_THRESHOLD}" \
      --gpt_model "${GPT_MODEL}" \
      --max_workers "${MAX_WORKERS}"
  elif [[ "${BACKBONE}" == "gemini" ]]; then
    [[ -n "${GEMINI_API_KEY:-}" ]] || die "GEMINI_API_KEY is not set. Pass --gemini-api-key or use --save-keys."
    if [[ -n "${CUDA_VISIBLE_DEVICES_ARG}" ]]; then
      CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES_ARG}" python src/agent_launch.py \
        --backbone gemini \
        --test_dataset "${DATASET_PATH}" \
        --dataset_name "${RUN_NAME}" \
        --meta_save_path "${OUTPUT_ROOT}" \
        --doc_emb_dir "${DOC_EMB_DIR}" \
        --img_emb_dir "${IMG_EMB_DIR}" \
        --cap_emb_dir "${CAP_EMB_DIR}" \
        --all_docs_file "${ALL_DOCS_FILE}" \
        --image_captions_file "${IMAGE_CAPTIONS_FILE}" \
        --image_id2path_file "${IMAGE_ID2PATH_FILE}" \
        --bge_weight "${BGE_WEIGHT}" \
        --bge_name "${BGE_NAME}" \
        --score_threshold "${SCORE_THRESHOLD}" \
        --gemini_model "${GEMINI_MODEL}" \
        --max_workers "${MAX_WORKERS}"
    else
      python src/agent_launch.py \
        --backbone gemini \
        --test_dataset "${DATASET_PATH}" \
        --dataset_name "${RUN_NAME}" \
        --meta_save_path "${OUTPUT_ROOT}" \
        --doc_emb_dir "${DOC_EMB_DIR}" \
        --img_emb_dir "${IMG_EMB_DIR}" \
        --cap_emb_dir "${CAP_EMB_DIR}" \
        --all_docs_file "${ALL_DOCS_FILE}" \
        --image_captions_file "${IMAGE_CAPTIONS_FILE}" \
        --image_id2path_file "${IMAGE_ID2PATH_FILE}" \
        --bge_weight "${BGE_WEIGHT}" \
        --bge_name "${BGE_NAME}" \
        --score_threshold "${SCORE_THRESHOLD}" \
        --gemini_model "${GEMINI_MODEL}" \
        --max_workers "${MAX_WORKERS}"
    fi
  elif [[ "${BACKBONE}" == "internvl" ]]; then
    if [[ -n "${CUDA_VISIBLE_DEVICES_ARG}" ]]; then
      CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES_ARG}" python src/agent_launch.py \
        --backbone internvl \
        --test_dataset "${DATASET_PATH}" \
        --dataset_name "${RUN_NAME}" \
        --meta_save_path "${OUTPUT_ROOT}" \
        --doc_emb_dir "${DOC_EMB_DIR}" \
        --img_emb_dir "${IMG_EMB_DIR}" \
        --cap_emb_dir "${CAP_EMB_DIR}" \
        --all_docs_file "${ALL_DOCS_FILE}" \
        --image_captions_file "${IMAGE_CAPTIONS_FILE}" \
        --image_id2path_file "${IMAGE_ID2PATH_FILE}" \
        --bge_weight "${BGE_WEIGHT}" \
        --bge_name "${BGE_NAME}" \
        --score_threshold "${SCORE_THRESHOLD}" \
        --backend "${INTERNVL_BACKEND}" \
        --model_id "${INTERNVL_MODEL_ID}" \
        --session_len "${INTERNVL_SESSION_LEN}" \
        --tp "${INTERNVL_TP}" \
        --torch_dtype "${INTERNVL_TORCH_DTYPE}" \
        --max_new_tokens "${INTERNVL_MAX_NEW_TOKENS}" \
        --max_workers "${MAX_WORKERS}"
    else
      python src/agent_launch.py \
        --backbone internvl \
        --test_dataset "${DATASET_PATH}" \
        --dataset_name "${RUN_NAME}" \
        --meta_save_path "${OUTPUT_ROOT}" \
        --doc_emb_dir "${DOC_EMB_DIR}" \
        --img_emb_dir "${IMG_EMB_DIR}" \
        --cap_emb_dir "${CAP_EMB_DIR}" \
        --all_docs_file "${ALL_DOCS_FILE}" \
        --image_captions_file "${IMAGE_CAPTIONS_FILE}" \
        --image_id2path_file "${IMAGE_ID2PATH_FILE}" \
        --bge_weight "${BGE_WEIGHT}" \
        --bge_name "${BGE_NAME}" \
        --score_threshold "${SCORE_THRESHOLD}" \
        --backend "${INTERNVL_BACKEND}" \
        --model_id "${INTERNVL_MODEL_ID}" \
        --session_len "${INTERNVL_SESSION_LEN}" \
        --tp "${INTERNVL_TP}" \
        --torch_dtype "${INTERNVL_TORCH_DTYPE}" \
        --max_new_tokens "${INTERNVL_MAX_NEW_TOKENS}" \
        --max_workers "${MAX_WORKERS}"
    fi
  else
    if [[ -n "${CUDA_VISIBLE_DEVICES_ARG}" ]]; then
      CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES_ARG}" python src/agent_launch.py \
        --backbone qwenvl \
        --test_dataset "${DATASET_PATH}" \
        --dataset_name "${RUN_NAME}" \
        --meta_save_path "${OUTPUT_ROOT}" \
        --doc_emb_dir "${DOC_EMB_DIR}" \
        --img_emb_dir "${IMG_EMB_DIR}" \
        --cap_emb_dir "${CAP_EMB_DIR}" \
        --all_docs_file "${ALL_DOCS_FILE}" \
        --image_captions_file "${IMAGE_CAPTIONS_FILE}" \
        --image_id2path_file "${IMAGE_ID2PATH_FILE}" \
        --bge_weight "${BGE_WEIGHT}" \
        --bge_name "${BGE_NAME}" \
        --score_threshold "${SCORE_THRESHOLD}" \
        --model_id "${QWEN_MODEL_ID}" \
        --attn_impl "${QWEN_ATTN_IMPL}" \
        --dtype "${QWEN_DTYPE}" \
        --max_new_tokens "${QWEN_MAX_NEW_TOKENS}" \
        --max_workers "${MAX_WORKERS}"
    else
      python src/agent_launch.py \
        --backbone qwenvl \
        --test_dataset "${DATASET_PATH}" \
        --dataset_name "${RUN_NAME}" \
        --meta_save_path "${OUTPUT_ROOT}" \
        --doc_emb_dir "${DOC_EMB_DIR}" \
        --img_emb_dir "${IMG_EMB_DIR}" \
        --cap_emb_dir "${CAP_EMB_DIR}" \
        --all_docs_file "${ALL_DOCS_FILE}" \
        --image_captions_file "${IMAGE_CAPTIONS_FILE}" \
        --image_id2path_file "${IMAGE_ID2PATH_FILE}" \
        --bge_weight "${BGE_WEIGHT}" \
        --bge_name "${BGE_NAME}" \
        --score_threshold "${SCORE_THRESHOLD}" \
        --model_id "${QWEN_MODEL_ID}" \
        --attn_impl "${QWEN_ATTN_IMPL}" \
        --dtype "${QWEN_DTYPE}" \
        --max_new_tokens "${QWEN_MAX_NEW_TOKENS}" \
        --max_workers "${MAX_WORKERS}"
    fi
  fi
}

run_eval() {
  echo "[Run] Evaluation (${BACKBONE})"
  local run_dir="${OUTPUT_ROOT}/${RUN_NAME}"
  local results_path="${run_dir}/output"
  local save_detail="${run_dir}/save_detail_${BACKBONE}_${RUN_NAME}.jsonl"
  local judge_out_default="${run_dir}/llm_as_judge"
  local cmd=(
    python src/eval_launch.py
    --backbone "${BACKBONE}"
    --results_path "${results_path}"
    --source_dataset "${DATASET_PATH}"
    --all_docs "${ALL_DOCS_FILE}"
    --emb_matrix "${EMB_MATRIX}"
    --doc_mapping "${DOC_MAPPING}"
    --img_emb_matrix "${IMG_EMB_MATRIX}"
    --img_mapping "${IMG_MAPPING}"
    --filtered_image_infos "${IMAGE_CAPTIONS_FILE}"
    --doc_emb_dir "${DOC_EMB_DIR}"
    --bge_weight "${BGE_WEIGHT}"
    --bge_name "${BGE_NAME}"
    --score_threshold "${SCORE_THRESHOLD}"
    --save_detail "${save_detail}"
  )

  if [[ "${LAUNCH_LLM_JUDGE}" == "1" ]]; then
    cmd+=(
      --launch_llm_judge
      --judge_model "${JUDGE_MODEL}"
      --judge_workers "${JUDGE_WORKERS}"
      --judge_max_output_tokens "${JUDGE_MAX_OUTPUT_TOKENS}"
    )
    if [[ -n "${JUDGE_OUT_DIR}" ]]; then
      cmd+=(--judge_out_dir "${JUDGE_OUT_DIR}")
    else
      cmd+=(--judge_out_dir "${judge_out_default}")
    fi
  fi

  "${cmd[@]}"

  # Merge LLJ summary into eval summary (save_detail.summary.json)
  if [[ "${LAUNCH_LLM_JUDGE}" == "1" ]]; then
    local judge_summary=""
    if [[ -n "${JUDGE_OUT_DIR}" ]]; then
      judge_summary="${JUDGE_OUT_DIR}/summary.json"
    else
      judge_summary="${judge_out_default}/summary.json"
    fi
    local eval_summary="${save_detail}.summary.json"
    if [[ -f "${judge_summary}" && -f "${eval_summary}" ]]; then
      python - <<PY
import json
from pathlib import Path

eval_summary = Path(${eval_summary@Q})
judge_summary = Path(${judge_summary@Q})

try:
    with eval_summary.open("r", encoding="utf-8") as f:
        eval_obj = json.load(f)
except Exception:
    eval_obj = {}

with judge_summary.open("r", encoding="utf-8") as f:
    llj_obj = json.load(f)

eval_obj["llm_as_judge"] = llj_obj

with eval_summary.open("w", encoding="utf-8") as f:
    json.dump(eval_obj, f, ensure_ascii=False, indent=2)
print(f"[Run] Merged LLM-as-Judge summary into: {eval_summary}")
PY
    fi
  fi
}

echo "[Config] backbone=${BACKBONE} mode=${MODE}"
echo "[Config] dataset=${DATASET_PATH}"
echo "[Config] data_root=${DATA_ROOT}"
echo "[Config] output_root=${OUTPUT_ROOT} run_name=${RUN_NAME}"

if [[ "${MODE}" == "agent" || "${MODE}" == "all" ]]; then
  run_agent
fi

if [[ "${MODE}" == "eval" || "${MODE}" == "all" ]]; then
  run_eval
fi

echo "[Done]"
