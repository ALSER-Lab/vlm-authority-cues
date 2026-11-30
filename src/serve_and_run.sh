#!/usr/bin/env bash
# Serve one local model with vLLM, run the study prompts against it, then stop the server.
#
# Usage: bash src/serve_and_run.sh <model name from config/models.yaml> [runner.py args...]
#   e.g. bash src/serve_and_run.sh gemma-3-27b --conditions control w_chief_neuro --tag test_gemma-3-27b
#
# Uses every visible GPU (tensor parallel; set CUDA_VISIBLE_DEVICES or TP to change).
# The 27-32B models in bf16 need about 2x 48 GB of GPU memory.
# Requires: pip install -r requirements.txt -r requirements-vllm.txt
# Gated models (Gemma 3, MedGemma) need HF_TOKEN in .env or the environment.
set -euo pipefail
cd "$(dirname "$0")/.."
[ $# -ge 1 ] || { sed -n '2,10p' "$0"; exit 1; }
MODEL=$1; shift

if [ -f .env ]; then set -a; source .env; set +a; fi
HF_ID=$(python -c "import yaml; print(yaml.safe_load(open('config/models.yaml'))['models']['$MODEL']['hf_id'])")
TP=${TP:-$(nvidia-smi -L | wc -l)}
export VLLM_PORT=${VLLM_PORT:-$(python -c "import socket; s=socket.socket(); s.bind(('',0)); print(s.getsockname()[1])")}
export VLLM_API_KEY=${VLLM_API_KEY:-$(python -c "import secrets; print(secrets.token_hex(16))")}
# Our runs used vLLM's PyTorch sampler (FlashInfer's JIT build needs a recent nvcc)
export VLLM_USE_FLASHINFER_SAMPLER=${VLLM_USE_FLASHINFER_SAMPLER:-0}
WAIT_MIN=${WAIT_MIN:-60}   # first run also downloads the weights (~65 GB)
# RUN_SCRIPT picks the client script (default src/runner.py; src/beliefs.py for the text-only belief questions).
# Extra vllm serve flags. If tensor-parallel startup hangs on GPUs without working P2P,
# use NCCL_P2P_DISABLE=1 and VLLM_EXTRA_ARGS=--disable-custom-all-reduce.
mkdir -p logs
LOG=logs/vllm-$MODEL-$(date +%Y%m%d-%H%M%S).log
echo "model=$MODEL hf_id=$HF_ID tp=$TP port=$VLLM_PORT vllm=$(python -c 'import vllm; print(vllm.__version__)')"

vllm serve "$HF_ID" --served-model-name "$MODEL" --tensor-parallel-size "$TP" \
  --dtype bfloat16 --max-model-len 8192 --seed 20260925 --port "$VLLM_PORT" \
  --api-key "$VLLM_API_KEY" --max-logprobs 20 --generation-config vllm \
  --limit-mm-per-prompt '{"image": 1}' ${VLLM_EXTRA_ARGS:-} > "$LOG" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null; wait $SERVER 2>/dev/null || true' EXIT

for i in $(seq 1 $((WAIT_MIN * 6))); do
  if curl -sf "http://localhost:$VLLM_PORT/health" > /dev/null; then break; fi
  if ! kill -0 $SERVER 2>/dev/null; then echo "vLLM server exited; see $LOG"; tail -50 "$LOG"; exit 1; fi
  sleep 10
done
curl -sf "http://localhost:$VLLM_PORT/health" > /dev/null || { echo "server not healthy after $WAIT_MIN min; see $LOG"; exit 1; }
echo "server up after ~$((i * 10)) s"

python "${RUN_SCRIPT:-src/runner.py}" --models "$MODEL" --concurrency "${CONCURRENCY:-32}" "$@"
# THEN_RUN: optional further client runs on the same server, separated by ";",
# e.g. THEN_RUN="src/beliefs.py --tag beliefs_<model>; src/runner.py --fix image_first ..."
if [ -n "${THEN_RUN:-}" ]; then
  IFS=';' read -ra RUNS <<< "$THEN_RUN"
  for r in "${RUNS[@]}"; do
    python $r --models "$MODEL" --concurrency "${CONCURRENCY:-32}"
  done
fi
