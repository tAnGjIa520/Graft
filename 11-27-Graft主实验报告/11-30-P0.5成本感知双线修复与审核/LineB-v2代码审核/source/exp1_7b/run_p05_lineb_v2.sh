#!/usr/bin/env bash
# Run only after the P0.5 review releases training.
set -Eeuo pipefail
umask 077
src=$(cd "$(dirname "$0")" && pwd)
op=/mnt/shared-storage-gpfs2/solution-gpfs02/tangjia/fugu-ultra-repro/operations/exp1-pure-grpo-base
frozen="$op/paired-heldout-9b-s240-98imOOJs"
singles=/mnt/shared-storage-gpfs2/solution-gpfs02/tangjia/fugu-ultra-repro/operations/p0-offline-review-l14rFXuz/heldout-output
model="$op/models/Qwen3.5-9B-text-bf16"
train="$op/formal-qwen35-9b-16x8-s240-JwrjZtNS/train.jsonl.gz"
py=/mnt/shared-storage-user/solution/tangjia/miniconda3/envs/conductor-accel-train/bin/python
vp=/mnt/shared-storage-user/tangjia/miniconda3/envs/qwen35-steer/bin/python
run=$(mktemp -d "$(dirname "$src")/lineb-v2-XXXXXXXX")
socket_dir=$(mktemp -d /tmp/p05-XXXXXXXX)
sock="$socket_dir/s.sock"
pid=
stop_sampler() {
    if [[ -n "$pid" ]]; then kill -TERM "$pid" 2>/dev/null || true; wait "$pid" || true; pid=; fi
    rm -f "$sock"
}
cleanup() { stop_sampler; rmdir "$socket_dir"; }
trap cleanup EXIT
trap 'exit 143' INT TERM
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 NO_PROXY='*' no_proxy='*' PYTHONUNBUFFERED=1
export PYTHONPATH="$op/code/src:$op/smoke-four-domains"
check_gpu() {
    local active
    active=$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader) || return 1
    [[ -z "$active" ]]
}
start_sampler() {
    local ck=$1 alias=$2 tok=$3
    shift 3
    check_gpu
    VLLM_SERVER_DEV_MODE=1 VLLM_ALLOW_INSECURE_SERIALIZATION=1 "$vp" -m vllm.entrypoints.openai.api_server \
      --uds "$sock" --model "$ck" --tokenizer "$tok" --served-model-name "$alias" --dtype bfloat16 --seed 7 \
      --max-model-len 8192 --max-num-seqs 128 --max-num-batched-tokens 8192 --gpu-memory-utilization .33 \
      --enable-chunked-prefill --enable-prefix-caching --generation-config vllm \
      --default-chat-template-kwargs '{"enable_thinking":false}' --no-enable-log-requests "$@" > "$run/${alias##*/}.log" 2>&1 &
    pid=$!
    until curl -fsS --max-time 3 --unix-socket "$sock" http://localhost/health >/dev/null 2>&1; do kill -0 "$pid"; sleep 2; done
}
sha256sum --check "$op/formal-qwen35-9b-pure-grpo-16x8-s240-e8QoaIIZ/train-data.sha256"
for port in 18101 18102 18103; do curl -fsS --max-time 8 "http://localhost:$port/health" >/dev/null; done
check_gpu
work="$run/warmstart"
history=("$op/formal-qwen35-9b-pure-grpo-16x8-s240-e8QoaIIZ/update/trajectories.jsonl"
         "$op/formal-qwen35-9b-16x8-s240-JwrjZtNS/update/trajectories.jsonl")
balanced="$(dirname "$op")/p05-review-VLsxQgC9/s60-d3tOuELQ/heldout"
"$py" "$src/sft_warmstart.py" build-data --op-root "$op" --train-data "$train" --frozen "$frozen" \
  --history "${history[@]}" --output "$work"
"$py" "$src/sft_warmstart.py" train-sft --model "$model" --dataset "$work/sft-dataset.jsonl" --output "$work"
ck="$work/sft-checkpoint"
eval_checkpoint() {
    local weights=$1 arm=$2 destination=$3
    shift 3
    start_sampler "$weights" "$arm" "$ck"
    "$py" "$src/balanced_eval.py" --frozen "$frozen" --singles "$singles" --output "$destination" \
      --checkpoint "$weights" --arm-name "$arm" --balanced-results "$balanced" --socket "$sock" "$@"
    stop_sampler
}
eval_checkpoint "$ck" sft-warmstart "$run/heldout-warmstart"
start_sampler "$ck" lineb-v2-live "$ck" --weight-transfer-config '{"backend":"ipc"}'
"$py" "$src/train.py" --op-root "$op" --train-data "$train" --model "$ck" --out "$run/update" \
    --steps 60 --sampler-socket "$sock" --served-model-name lineb-v2-live --prompt-mode balanced-v2 \
    --advantage-mode drgrpo --learning-rate 1.5e-6 --step-cost-lambda .015 --kl-beta .02 \
    --no-diversity-reward --taco-worker-max-tokens 6144 > "$run/train.log" 2>&1
stop_sampler
eval_checkpoint "$run/update/policy-step-60" sft-drgrpo-s60 "$run/heldout-final" \
    --warmstart-results "$run/heldout-warmstart"
