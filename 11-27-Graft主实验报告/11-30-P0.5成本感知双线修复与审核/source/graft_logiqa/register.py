import hashlib
import json
from pathlib import Path
from settings import BASE,BENCH,CODE,GRAFT,OUT,LEVELS,MODEL
from prepare import freeze

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    codefiles=[*Path(__file__).parent.glob('*.py'),*Path(__file__).parent.glob('*.sh'),*(GRAFT/'src/fugu_ultra_repro/graft').glob('*.py')]
    codefiles += [CODE/'src/fugu_ultra_repro'/(n+'.py') for n in ('conductor','math_training','mixed_scoring','gateway_workers','chunked_grpo','inference_checkpoint','algorithms')]
    spec=dict(base=str(BASE),planner_weights=str(BASE/'inference-checkpoints/step-000050'),grpo_resume=str(BASE/'checkpoint-50'),worker_id=3,model=MODEL,reasoning_effort='low',budget_points=[0,*LEVELS],alpha=.05,multiplicity='Holm across Graft and GRPO budget comparisons vs frozen base',gain_target=.05,call_speedup_target=2,planner_temperature=1.,worker_temperature=.2,seed=7,training_seeds=1,task_utility='correctness',manifest=json.loads((OUT/'manifest.json').read_text()),sources={str(p):digest(p) for p in sorted(codefiles) if not p.name.startswith('._')},base_manifest=digest(BASE/'run.json'))
    freeze(OUT/'protocol.json',json.dumps(spec,indent=2,sort_keys=True).encode())
if __name__=='__main__':main()
