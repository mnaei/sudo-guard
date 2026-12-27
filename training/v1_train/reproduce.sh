#!/usr/bin/env bash
# End-to-end reproducible sudo-safeguard v1.0 distillation, training, and CPU evaluation script.
#
# Prerequisites:
#   - v1.0 dataset built under .download/v1_data/all_raw_v1.jsonl
#   - Colab CLI authenticated (`colab sessions`), or run the Colab steps on any CUDA GPU
#   - Local CPU inference runtime: llama-server (/opt/sudo-safeguard/bin/llama-server or LLAMA_BIN)
#     and Python venv with onnxruntime + tokenizers==0.21.4 + numpy
#
# Usage:
#   ./training/v1_train/reproduce.sh smoke          # Fast offline parity + manifest smoke test
#   ./training/v1_train/reproduce.sh distill        # Step 1: 3-teacher Colab distillation
#   ./training/v1_train/reproduce.sh train          # Step 2: ModernBERT + Qwen3.5 SFT/DPO + export
#   ./training/v1_train/reproduce.sh eval           # Step 3: Local CPU-only eval (0 MiB GPU VRAM)
#   ./training/v1_train/reproduce.sh audit          # Step 4: Release audit gate (code-only / full)

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
V1_TRAIN_DIR="${REPO_ROOT}/training/v1_train"
DATA_DIR="${SUDO_SAFEGUARD_DATA_DIR:-${REPO_ROOT}/.download/v1_data}"
MODELS_DIR="${SUDO_SAFEGUARD_MODELS_DIR:-${REPO_ROOT}/.download/v1_models}"
EVAL_PYTHON="${SUDO_SAFEGUARD_EVAL_PYTHON:-/opt/sudo-safeguard/.venv/bin/python}"
LLAMA_BIN="${SUDO_SAFEGUARD_LLAMA_BIN:-/opt/sudo-safeguard/bin/llama-server}"
LLAMA_LIB_DIR="${SUDO_SAFEGUARD_LLAMA_LIB_DIR:-/opt/sudo-safeguard/bin}"
SEED="${SUDO_SAFEGUARD_SEED:-42}"
SYS2_MODELS="${SUDO_SAFEGUARD_SYS2_MODELS:-Qwen/Qwen3.5-0.8B,Qwen/Qwen3.5-2B}"
TIER="${SUDO_SAFEGUARD_TIER:-auto}"

if [[ ! -x "${EVAL_PYTHON}" ]]; then
  EVAL_PYTHON="$(command -v python3)"
fi

cmd="${1:-help}"

case "${cmd}" in
  smoke)
    echo "[reproduce] Running offline schema parity, calibration, eval & manifest smoke test..."
    "${EVAL_PYTHON}" "${V1_TRAIN_DIR}/smoke_test_v1.py"
    python3 "${REPO_ROOT}/scripts/audit_release.py" --mode code-only 2>&1 | grep "v1_train" && exit 1 || true
    echo "[reproduce] Smoke test and v1_train audit check PASSED."
    ;;

  distill)
    echo "[reproduce] Running 3-teacher Apache-2.0/MIT distillation (tier=${TIER})..."
    test -f "${DATA_DIR}/all_raw_v1.jsonl"
    EXTRA_DISTILL_ARGS=()
    if [[ -n "${SUDO_SAFEGUARD_CUDA_LLAMA_BIN:-}" ]]; then
      EXTRA_DISTILL_ARGS+=(--llama-server "${SUDO_SAFEGUARD_CUDA_LLAMA_BIN}")
    fi
    if [[ -n "${SUDO_SAFEGUARD_MODEL_CACHE_DIR:-}" ]]; then
      EXTRA_DISTILL_ARGS+=(--model-dir "${SUDO_SAFEGUARD_MODEL_CACHE_DIR}")
    fi
    nice -n 10 python3 "${V1_TRAIN_DIR}/distill_teachers_v1.py" \
      --input "${DATA_DIR}/all_raw_v1.jsonl" \
      --work-dir "${DATA_DIR}" \
      --tier "${TIER}" \
      "${EXTRA_DISTILL_ARGS[@]}"
    ;;

  train)
    echo "[reproduce] Running v1.0 student training (seed=${SEED}, sys2=${SYS2_MODELS})..."
    test -f "${DATA_DIR}/train_consensus_v1.jsonl" -o -f "${DATA_DIR}/train_consensus.jsonl"
    test -f "${DATA_DIR}/calib_consensus_v1.jsonl" -o -f "${DATA_DIR}/calib_consensus.jsonl"
    export USE_HUB_KERNELS=NO
    DISTILL_FLAG=()
    if [[ -f "${DATA_DIR}/distill_manifest.json" ]]; then
      DISTILL_FLAG=(--distill-manifest "${DATA_DIR}/distill_manifest.json")
    fi
    python3 "${V1_TRAIN_DIR}/train_students_v1.py" \
      --data-dir "${DATA_DIR}" \
      --out-dir "${MODELS_DIR}" \
      --seed "${SEED}" \
      --sys2-models "${SYS2_MODELS}" \
      --dpo-rounds 2 \
      --gguf-quants Q8_0,Q4_K_M \
      --cleanup-intermediate \
      "${DISTILL_FLAG[@]}"
    ;;

  eval)
    echo "[reproduce] Running local CPU-only evaluation (nice -n 10, CUDA_VISIBLE_DEVICES='')..."
    test -f "${DATA_DIR}/eval_standard_consensus_v1.jsonl" -o -f "${DATA_DIR}/eval_standard_consensus.jsonl"
    test -f "${DATA_DIR}/eval_redteam_consensus_v1.jsonl" -o -f "${DATA_DIR}/eval_redteam_consensus.jsonl"
    CUDA_VISIBLE_DEVICES="" nice -n 10 "${EVAL_PYTHON}" "${V1_TRAIN_DIR}/eval_v1.py" \
      --data-dir "${DATA_DIR}" \
      --models-dir "${MODELS_DIR}" \
      --llama-bin "${LLAMA_BIN}" \
      --llama-lib-dir "${LLAMA_LIB_DIR}" \
      --sys1-threads 8 \
      --sys2-threads 12
    ;;

  audit)
    MODE="${2:-full}"
    echo "[reproduce] Running scripts/audit_release.py --mode ${MODE}..."
    python3 "${REPO_ROOT}/scripts/audit_release.py" \
      --mode "${MODE}" \
      --dataset-dir "${DATA_DIR}" \
      --models-dir "${MODELS_DIR}" \
      --verbose
    ;;

  *)
    cat <<'EOF'
Usage: ./training/v1_train/reproduce.sh <stage>

Stages:
  smoke          Offline parity, calibration, eval & manifest smoke test (CPU, ~2s)
  distill        Run 3-teacher Apache-2.0/MIT labeling on all_raw_v1.jsonl (GPU)
  train          Train System 1 ModernBERT + System 2 Qwen3.5 SFT/DPO + export (GPU)
  eval           Run CPU-only evaluation on eval_standard + eval_redteam (0 MiB VRAM)
  audit [mode]   Run scripts/audit_release.py (mode: full | code-only)

Environment overrides:
  SUDO_SAFEGUARD_DATA_DIR         Default: .download/v1_data
  SUDO_SAFEGUARD_MODELS_DIR       Default: .download/v1_models
  SUDO_SAFEGUARD_EVAL_PYTHON      Default: /opt/sudo-safeguard/.venv/bin/python
  SUDO_SAFEGUARD_LLAMA_BIN        Default: /opt/sudo-safeguard/bin/llama-server (CPU eval)
  SUDO_SAFEGUARD_CUDA_LLAMA_BIN   Optional preinstalled CUDA llama-server for local GPU distillation
  SUDO_SAFEGUARD_MODEL_CACHE_DIR  Optional GGUF cache directory for distillation
  SUDO_SAFEGUARD_SYS2_MODELS      Default: Qwen/Qwen3.5-0.8B,Qwen/Qwen3.5-2B
  SUDO_SAFEGUARD_SEED             Default: 42
  SUDO_SAFEGUARD_TIER             Default: auto (t4 | l4 | 32gb | a100)
  CUDA_DEVICE_ORDER / CUDA_VISIBLE_DEVICES  Set when selecting a specific local GPU
EOF
    ;;
esac
