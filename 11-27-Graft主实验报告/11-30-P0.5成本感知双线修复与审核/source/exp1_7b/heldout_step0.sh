#!/usr/bin/env bash
# Generate exactly one step-0 plan per frozen question using a private vLLM socket.
# Usage: bash heldout_step0.sh FROZEN_DIR NEW_OUTPUT_DIR
set -euo pipefail
umask 077
[[ $# = 2 ]] || { echo 'expected frozen directory and separate output directory' >&2; exit 2; }
frozen=$(realpath "$1")
output=$(realpath -m "$2")
case "$output/" in "$frozen/"*) echo 'output must be outside the frozen run' >&2; exit 2;; esac
script_dir=$(cd "$(dirname "$0")" && pwd)
planner_py=${VLLM_PYTHON:-/mnt/shared-storage-user/tangjia/miniconda3/envs/qwen35-steer/bin/python}
eval_py=${EVAL_PYTHON:-/mnt/shared-storage-user/solution/tangjia/miniconda3/envs/conductor-accel-train/bin/python}
device=${PLANNER_GPU:-0}
frozen_tokenizer=$("$eval_py" -c 'import json,sys;print(json.load(open(sys.argv[1]))["checkpoints"]["pure"])' "$frozen/protocol.json")
step0=$("$eval_py" -c 'import json,sys;print(json.load(open(sys.argv[1]))["model"])' "$frozen_tokenizer/../config.json")
mkdir -p "$output"
exec 9>"$output/.planner-service.lock"
flock -n 9 || { echo 'another sampler owns this output' >&2; exit 1; }
occupied=$(nvidia-smi -i "$device" --query-compute-apps=pid --format=csv,noheader)
if [[ -n "$occupied" ]]; then echo "GPU $device has a compute process" >&2; exit 1; fi
private=$(mktemp -d /tmp/graft-step0.XXXXXXXX)
pid=
cleanup() {
    if [[ -n "$pid" ]]; then kill -TERM "$pid" 2>/dev/null || true; wait "$pid" || true; fi
    rm -f "$private/s.sock"
    rmdir "$private" || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
export CUDA_VISIBLE_DEVICES="$device" HF_HUB_OFFLINE=1 NO_PROXY='*' no_proxy='*'
"$planner_py" -m vllm.entrypoints.openai.api_server --uds "$private/s.sock" \
    --model "$step0" --tokenizer "$frozen_tokenizer" --served-model-name step-0 --dtype bfloat16 \
    --max-model-len 8192 --max-num-seqs 128 --max-num-batched-tokens 8192 --gpu-memory-utilization .33 \
    --enable-chunked-prefill --enable-prefix-caching --generation-config vllm --seed 7 \
    --default-chat-template-kwargs '{"enable_thinking":false}' --no-enable-log-requests >"$output/step0-vllm.log" 2>&1 &
pid=$!
until curl -fsS --max-time 3 --unix-socket "$private/s.sock" http://localhost/health > /dev/null 2>&1; do
    kill -0 "$pid" || { tail -10 "$output/step0-vllm.log" >&2; exit 1; }
    sleep 2
done
"$eval_py" "$script_dir/heldout_baselines.py" generate --frozen "$frozen" --output "$output" --socket "$private/s.sock"
