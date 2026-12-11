#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
op=$PWD
root=/mnt/shared-storage-user/solution/tangjia/gpfs2/fugu-ultra-repro
out=$root/runs/conductor-logiqa-pure-grpo-s50-v1
model=/mnt/shared-storage-user/gpfs2-shared-public/huggingface/zskj-hub/models--Qwen--Qwen2.5-7B-Instruct
py=/mnt/shared-storage-user/solution/tangjia/miniconda3/envs/ms-swift/bin/python
args=("$op/code/scripts/train_conductor_main.py" --model "$model" --output "$out" --data-dir "$root/operations/diversity-bench-20261125/logiqa" --max-steps 50 --candidates 16 --worker-backend h --tuning full --micro-batch 1 --domains logiqa --worker-concurrency 8 --pool-experiment-profile glm-expansion --wandb-mode auto --eval-samples 1 --scheduled-eval-steps 0 25 50)
if [[ ${1:-} == --dry-run ]]; then exec "$py" "${args[@]}" --dry-run; fi
exec 9>"$op/queue.lock"
flock -n 9
stage() { echo "$1" > "$op/phase.tmp"; mv "$op/phase.tmp" "$op/phase"; }
if [[ -e "$out" ]]; then echo "Existing run: $out"; exit 1; fi
trap 'rc=$?; if ((rc)); then stage failed; fi' EXIT
stage training
bash "$op/gpu.sh" "${args[@]}"
"$py" - "$out" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1])
assert json.loads((p/'status.json').read_text())['phase']=='completed'
assert json.loads((p/'summary.json').read_text())['parameters_changed']
assert json.loads((p/'checkpoint-50/trainer_state.json').read_text())['global_step']==50
checks=list(map(json.loads,(p/'advantage-checks.jsonl').open()))
assert len(checks)==50 and all(r['verified'] and r['count']==64 for r in checks)
assert (p/'inference-checkpoints/step-000050/export.json').is_file()
assert (p/'checkpoint-50/optimizer.pt').is_file()
PY
stage completed
