#!/usr/bin/env bash
# Run only after the P0.5 review releases training.
set -Eeuo pipefail
umask 077
src=$(cd "$(dirname "$0")" && pwd)
node=$(dirname "$src")
max_calls=${1:?supply the approved global maximum, at most 5000}
[[ "$max_calls" =~ ^[1-9][0-9]*$ ]] && ((max_calls <= 5000)) || exit 2
op=/mnt/shared-storage-gpfs2/solution-gpfs02/tangjia/fugu-ultra-repro/operations/exp1-pure-grpo-base
frozen="$op/paired-heldout-9b-s240-98imOOJs"
singles=/mnt/shared-storage-gpfs2/solution-gpfs02/tangjia/fugu-ultra-repro/operations/p0-offline-review-l14rFXuz/heldout-output
model="$op/models/Qwen3.5-9B-text-bf16"
train="$op/formal-qwen35-9b-16x8-s240-JwrjZtNS/train.jsonl.gz"
py=/mnt/shared-storage-user/solution/tangjia/miniconda3/envs/conductor-accel-train/bin/python
vp=/mnt/shared-storage-user/tangjia/miniconda3/envs/qwen35-steer/bin/python
export STEP2_REPLAY=0
if [[ -n ${2:-} ]]; then
    run=$(cd "$2" && pwd -P)
    [[ -s "$run/responses/requests.sqlite" && -s "$run/budget.json" ]] || exit 2
    if [[ -f "$run/locked.json" ]]; then
        [[ "$max_calls" == 5000 && ! -e "$run/continued-budget.json" ]] || exit 2
        if [[ -e "$run/continued" ]]; then
            [[ -s "$run/continued/steps.jsonl" && ! -e "$run/continued-interrupted" ]] || exit 2
            export STEP2_REPLAY=1
        fi
    fi
else
    run=$(mktemp -d "$node/formal-XXXXXXXX")
fi
exec 9>"$run/step2-run.lock"
flock -n 9 || exit 2
echo "Step 2 output: $run"
export STEP2_RUN="$run"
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
export PYTHONPATH="$node/exp1_7b:/mnt/shared-storage-gpfs2/solution-gpfs02/tangjia/fugu-ultra-repro/operations/p05-lineb-v2-00CD1k41/exp1_7b:$node/lib:$op/smoke-four-domains"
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
      --default-chat-template-kwargs '{"enable_thinking":false}' --no-enable-log-requests "$@" >> "$run/${alias##*/}.log" 2>&1 &
    pid=$!
    until curl -fsS --max-time 3 --unix-socket "$sock" http://localhost/health >/dev/null 2>&1; do kill -0 "$pid"; sleep 2; done
}
base=/mnt/shared-storage-gpfs2/solution-gpfs02/tangjia/fugu-ultra-repro/operations/p05-lineb-v2-00CD1k41/lineb-v2-2SukcU7w/update/policy-step-60
check_gpu
for port in 18101 18102 18103; do curl -fsS --max-time 5 "http://localhost:$port/health" >/dev/null; done
if [[ -z ${2:-} ]]; then
    "$py" "$src/driver.py" audit --run "$run/preflight" --max-api-calls 0
    "$py" "$src/driver.py" plans --run "$run" --max-api-calls "$max_calls"
fi
if [[ ! -f "$run/locked.json" ]]; then
    "$py" "$src/driver.py" adapt --run "$run" --max-api-calls "$max_calls"
fi
start_sampler "$base" step2-live "$base" --weight-transfer-config '{"backend":"ipc"}'
"$py" "$src/continued.py" --op-root "$op" --train-data "$run/graft_train.jsonl" --out "$run/continued" \
    --model "$base" --served-model-name step2-live --sampler-socket "$sock" --steps 40 \
    --advantage-mode drgrpo --learning-rate 1.5e-6 --kl-beta .02 --prompt-mode balanced-v2 \
    --no-diversity-reward --step-cost-lambda 0 --taco-worker-max-tokens 6144
stop_sampler
for stage in blind-plans blind; do
    "$py" "$src/driver.py" "$stage" --run "$run" --max-api-calls "$max_calls"
done
