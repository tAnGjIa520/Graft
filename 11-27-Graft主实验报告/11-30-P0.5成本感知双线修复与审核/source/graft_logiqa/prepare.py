import hashlib
import json
import re
from pathlib import Path
from settings import BENCH, BASE, OUT, CODE, INSTRUCTION
import sys
sys.path.insert(0, str(CODE / 'src'))
from fugu_ultra_repro.conductor import parse_workflow, execute, worker_messages
from fugu_ultra_repro.mixed_scoring import grade_task

def lines(path):
    with path.open() as f:
        for line in f:
            yield json.loads(line)

def norm(s):
    return re.sub(r'\W+', '', s.casefold())

def draw(split, used, count):
    raw = (BENCH / 'raw' / (split + '.txt')).read_text(encoding='utf-8-sig').strip()
    blocks = re.split(r'\n\s*\n', raw)
    order = sorted(enumerate(blocks), key=lambda pair: hashlib.sha256(f'7:{split}:{pair[0]}'.encode()).digest())
    rows = []
    for i, block in order:
        answer, passage, question, *options = block.splitlines()
        key = norm(passage)
        if key in used:
            continue
        assert len(options) == 4 and answer in 'abcd'
        rows.append(dict(id=f'logiqa-en-{split.lower()}-{i}', question='\n'.join([passage, question, *options]), domain='logiqa', answer=answer.upper()))
        used.add(key)
        if len(rows) == count:
            return rows
    raise ValueError('Insufficient disjoint passages')

def freeze(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f'Artifact changed: {path}')
    else:
        with path.open('xb') as f:
            f.write(data)

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    used = {norm(row['question'].splitlines()[0]) for n in ['train','pilot','indomain'] for row in lines(BENCH/'logiqa'/(n+'.jsonl'))}
    split = {n:draw(s,used,k) for n,s,k in [('blind','Eval',600),('validation','Train',128),('train','Train',1024)]}
    manifest = {}
    for n, rows in split.items():
        data = ''.join(json.dumps(row)+'\n' for row in rows).encode()
        freeze(OUT/(n+'.jsonl'), data)
        manifest[n] = dict(n=len(rows),sha256=hashlib.sha256(data).hexdigest())
    tasks={r['id']:r for r in lines(BENCH/'logiqa/indomain.jsonl')}
    req={(r['job_key'],r['step']):r for r in lines(BASE/'api-started.jsonl') if r['job_key'].startswith('indomain-final:')}
    valid=0
    for row in lines(BASE/'indomain-final-evaluation.jsonl'):
        t=tasks[row['task_id']]
        for wf in row['results']:
            if not wf['valid']:
                continue
            trace=wf['trace']; key=wf['key']
            def replay(role):
                def call(q,s,c):
                    i=call_state[0];call_state[0]+=1
                    assert role==trace[i]['worker'] and req[key,i]['messages']==[dict(role='system',content=INSTRUCTION)]+worker_messages(q,s,c)
                    return trace[i]['answer']
                return call
            call_state=[0]
            answer,reconstructed=execute(parse_workflow(wf['workflow_text'],range(3)),t['question'],{j:replay(j) for j in range(3)})
            assert reconstructed==trace and answer==wf['answer']
            assert grade_task(answer,t,allow_unanchored=wf['final_finish_reason']=='stop')['correct']==wf['correct']
            valid+=1
    assert valid
    manifest['replayed_valid_workflows']=valid
    freeze(OUT/'manifest.json',json.dumps(manifest,indent=2).encode())
    print(json.dumps(manifest))
if __name__=='__main__':
    main()
