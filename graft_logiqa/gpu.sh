#!/bin/bash
set -eu
cd "$(dirname "$0")"
py=/mnt/shared-storage-user/solution/tangjia/miniconda3/envs/ms-swift/bin/python
out=$("$py" -c 'from settings import OUT; print(OUT)')
export GRAFT_RUN_DIR="$out"
mkdir -p "$out"
# The two training arms share worker servers. Isolate them for the wall-time comparison.
if [ "$1" = grpo.py ]; then
    while [ ! -s "$out/graft/completed.json" ]; do
        adapt_pid=$(cat "$out/adapt.pid" 2>/dev/null || true)
        if [ -z "$adapt_pid" ] || [ "$(ps -p "$adapt_pid" -o stat= | cut -c1)" = Z ] || ! kill -0 "$adapt_pid" 2>/dev/null; then
            CUDA_VISIBLE_DEVICES="" NO_PROXY="*" no_proxy="*" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
                /mnt/shared-storage-user/solution/tangjia/miniconda3/envs/ms-swift/bin/python -u adapt.py >> "$out/adapt.log" 2>&1
        else
            sleep 30
        fi
    done
fi
exec 8>"$out/gpu.lock"
flock -n 8
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 NO_PROXY='*' no_proxy='*' OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
if nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader | grep -q '[0-9]'; then echo 'GPU 0 occupied'; exit 1; fi
key="$(date +%s)-$$"
cmd="$*"
printf '{"key":"%s","command":"%s","event":"start","time":%s}\n' "$key" "$cmd" "$(date +%s)" >> "$out/gpu-events.jsonl"
ret=0
/mnt/shared-storage-user/solution/tangjia/miniconda3/envs/ms-swift/bin/python "$@" || ret=$?
printf '{"key":"%s","command":"%s","event":"end","time":%s}\n' "$key" "$cmd" "$(date +%s)" >> "$out/gpu-events.jsonl"
exit "$ret"
