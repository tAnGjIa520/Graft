import json
from pathlib import Path
from settings import OUT, LEVELS

def status():
    result={}
    for arm in ('graft','grpo','eval-validation','eval-blind'):
        root=OUT/arm
        log=root/'requests.jsonl'
        counts=dict(start=0,finish=0,error=0)
        if log.exists():
            with log.open() as f:
                for line in f:
                    if line.endswith('\n'):counts[json.loads(line)['event']]+=1
        result[arm]=dict(attempts=counts['start'],completed=counts['finish'],errors=counts['error'])
        if arm in ('graft','grpo'):
            result[arm]['checkpoints']=[b for b in LEVELS if (root/(f'model-{b}.pt' if arm=='graft' else f'model-{b}/export.json')).exists()]
    result['labels']=sum(1 for _ in (OUT/'graft/labels').glob('*.json'))
    result['frozen_training_plans']=sum(1 for _ in (OUT/'plans/base/train').glob('*.json'))
    result['gates_locked']=(OUT/'evaluation/lock.json').exists()
    result['blind_result_ready']=(OUT/'evaluation/results.json').exists()
    return result
if __name__=='__main__':print(json.dumps(status(),indent=2))
