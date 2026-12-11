#!/usr/bin/env bash
set -euo pipefail
node=$(cd "$(dirname "$0")" && pwd)
ops=/mnt/shared-storage-gpfs2/solution-gpfs02/tangjia/fugu-ultra-repro/operations
op="$ops/exp1-pure-grpo-base"
v2="$ops/p05-lineb-v2-00CD1k41"
mkdir -p "$node/lib"
cp -a "$op/code/src/fugu_ultra_repro" "$node/lib/"
cp -a "$v2/compat/src/fugu_ultra_repro/graft" "$node/lib/fugu_ultra_repro/"
cp "$node/src/fugu_ultra_repro/graft/head.py" "$node/lib/fugu_ultra_repro/graft/head.py"
if [[ ! -e "$node/references" ]]; then ln -s "$op/code/references" "$node/references"; fi
cmp "$node/lib/fugu_ultra_repro/mixed_scoring.py" "$op/code/src/fugu_ultra_repro/mixed_scoring.py"
