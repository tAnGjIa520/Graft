import datetime
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from runtime import OUT, LEVELS, rows, save

def account(root=OUT):
    metrics=json.loads((root/'evaluation/results.json').read_text())
    costs={}
    for arm in ('graft','grpo','eval-validation','eval-blind'):
        events=rows(root/arm/'requests.jsonl')
        starts={e['n']:e for e in events if e['event']=='start'}
        ends={e['n']:e for e in events if e['event']=='finish'}
        assert arm.startswith('eval') or len(starts)<=8192
        costs[arm]={}
        for b in ((*LEVELS,) if arm in ('graft','grpo') else (len(starts),)):
            ids=[i for i in starts if i<=b]
            completed=[ends[i] for i in ids if i in ends]
            costs[arm][b]=dict(attempts=len(ids),success=len(completed),glm=sum(starts[i]['model']=='glm-5.3-flash' for i in ids),prompt_tokens=sum(e['usage']['prompt_tokens'] for e in completed),completion_tokens=sum(e['usage']['completion_tokens'] for e in completed),seconds=(max(e['time'] for e in completed)-min(starts[i]['time'] for i in ids)) if completed else None)
    # Include planner generation and optimizer time in budget-to-checkpoint elapsed time.
    times=rows(root/'gpu-events.jsonl')
    sessions={}
    for e in times:sessions.setdefault(e['key'],{}).update({e['event']:e['time'],'command':e['command']})
    for v in sessions.values():
        if 'end' in v and 'start' in v:v['gpu_hours']=(v['end']-v['start'])/3600
    for arm in ('graft','grpo'):
        cmd='plans.py train' if arm=='graft' else 'grpo.py'
        start=min(s['start'] for s in sessions.values() if s['command']==cmd and 'start' in s)
        for b in LEVELS:
            path=root/arm/(f'model-{b}.pt' if arm=='graft' else f'budget-{b}.json')
            end=path.stat().st_mtime
            costs[arm][b]['checkpoint_wall_seconds']=end-start
            costs[arm][b]['gpu_hours_to_checkpoint']=sum(max(0,min(end,s['end'])-s['start'])/3600 for s in sessions.values() if s['command']==cmd and 'end' in s)
    save(root/'evaluation/accounting.json',dict(ledgers=costs,gpu_sessions=sessions,gateway_probe_requests=7))
    plt.figure(figsize=(6.5,4))
    for arm,label in [('graft','Graft'),('grpo','Continued GRPO')]:
        acc=[metrics['budget_points'].get(f'{arm}-{b}',{}).get('accuracy',metrics['base_accuracy'])*100 for b in (0,*LEVELS)]
        plt.plot((0,*LEVELS),acc,'o-',label=label)
    plt.axhline(100*metrics['base_accuracy']+5,ls='--',color='gray',label='Target (+5 pp)')
    plt.xlabel('Additional training worker calls (budget)');plt.ylabel('LogiQA blind accuracy (%)')
    plt.legend();plt.tight_layout();plt.savefig(root/'evaluation/adaptation-curve.png',dpi=180);plt.close()

if __name__=='__main__':account()
