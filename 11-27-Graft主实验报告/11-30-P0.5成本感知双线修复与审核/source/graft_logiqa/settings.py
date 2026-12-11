from pathlib import Path
import os

HOME = Path('/mnt/shared-storage-user/solution/tangjia')
ROOT = HOME / 'gpfs2/fugu-ultra-repro'
BENCH = ROOT / 'operations/diversity-bench-20261125'
CODE = BENCH / 'code'
BASE = ROOT / 'runs/conductor-logiqa-diversity020-s50-20261125'
GRAFT = HOME / 'fugu/conductor-graft'
OUT = Path(os.environ.get('GRAFT_RUN_DIR', ROOT / 'runs/graft-logiqa-glm-low-p0-v2')).resolve()
LEVELS = (1024, 2048, 4096, 8192)
MODEL = 'glm-5.3-flash'
INSTRUCTION = 'When giving the final answer to the original question, output only its option letter inside <answer>...</answer>.'
