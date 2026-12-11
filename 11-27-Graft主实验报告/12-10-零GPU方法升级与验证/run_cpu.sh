#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cd -- "$(dirname -- "$0")"
ops=${PWD%/*}
export PYTHONPATH="$ops/icml2027-rebuttal-upgrade/code:$ops/prospective-1360-paper:$ops/deorch-commercial-review-zrv57Dt6:$ops/graft-v3-review-hZRRodlk:$ops/deepseek-flash-probe-HyMI7mZ0:$ops/p1-multi-graft-oof-dmmBc1m8:$ops/p1-iid-diagnostic-eUqxs1B6:$ops/graft-v21-hybrid-revised-pyyaG6QM:$ops/graft-v2-cascade-zj4w2VlP:$ops/step2-graft-4dom-oe8F7Owh/lib:$ops/step2-graft-4dom-oe8F7Owh/step2:$ops/p05-lineb-v2-00CD1k41/exp1_7b:$ops/exp1-pure-grpo-base/smoke-four-domains"
runner=/mnt/shared-storage-user/solution/tangjia/miniconda3/envs/conductor-accel-train/bin/python
prospective="$ops/prospective-1360-paper"
case "${1:-}" in
    replay) unshare -n "$runner" -B run_replay.py "$prospective" "${2:-results}" ;;
    paired) unshare -n "$runner" -B run_replay.py "$prospective" "${2:-exp1-paired}" --exp1-only ;;
    lengths) unshare -n "$runner" -B audit_lengths.py "$prospective" "${2:-lengths}" ;;
    routing) unshare -n "$runner" -B run_routing.py "$prospective" routing --seed "${2:-all-prospective}" ;;
    raw-token) unshare -n "$runner" -B run_routing.py "$prospective" raw-token --seed "$2" --token-only ;;
    historical)
        archive="$ops/graft-v3-review-hZRRodlk"
        cache=$(mktemp -d /tmp/graft-phase2-peers.XXXXXX)
        cp "$archive/peer-cache/peer-verify.sqlite" "$archive/peer-cache/peer-verify-index.json" "$cache/"
        unshare -n "$runner" -B run_routing.py "$prospective" routing --seed "${2:-all-historical}" --history "$ops/graft-v2-cascade-zj4w2VlP" --peers "$cache/peer-verify.sqlite" --archive "$archive/eval"
        ;;
    *) printf "%s\n" "Usage: bash run_cpu.sh {replay|paired|lengths|historical|routing|raw-token} [seed or output directory]" >&2; exit 2 ;;
esac
