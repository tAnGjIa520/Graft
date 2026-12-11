#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
py=/mnt/shared-storage-user/solution/tangjia/miniconda3/envs/ms-swift/bin/python
out=$("$py" -c 'from settings import OUT; print(OUT)')
export GRAFT_RUN_DIR="$out"
mkdir -p "$out"
export NO_PROXY='*' no_proxy='*' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec 7>"$out/suite.lock"
flock -n 7
if [ ! -s "$out/manifest.json" ]; then "$py" prepare.py; fi
phase=waiting_for_planner
trap 'code=$?; echo "$(date -u +%FT%TZ) exit=$code phase=$phase"' EXIT
while [ "$(find "$out/plans/base/train" -name "*.json" | wc -l)" -lt 1024 ]; do
    if flock -n "$out/gpu.lock" true; then bash gpu.sh plans.py train; else sleep 20; fi
done
while ! flock -n "$out/gpu.lock" true; do sleep 2; done
if ! grep -q '"key":"first-planner".*"end"' "$out/gpu-events.jsonl"; then
    printf '{"key":"first-planner","command":"plans.py train","event":"end","time":%s}\n' "$(date +%s)" >> "$out/gpu-events.jsonl"
fi
phase=grpo
if [ ! -s "$out/grpo/completed.json" ]; then bash gpu.sh grpo.py; fi
phase=validation
if [ ! -s "$out/evaluation/lock.json" ]; then bash gpu.sh plans.py validation; fi
while [ ! -s "$out/graft/completed.json" ]; do
    if ! kill -0 "$(cat "$out/adapt.pid" 2>/dev/null)" 2>/dev/null; then "$py" -u adapt.py; else sleep 30; fi
done
"$py" evaluate.py validation
phase=blind
bash gpu.sh plans.py blind --all-budgets
"$py" evaluate.py blind
"$py" account.py
phase=completed
