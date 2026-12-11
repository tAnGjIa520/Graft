"""Read or execute the two GLM-only controls for the frozen LogiQA blind panel."""
import argparse
import fcntl
import hashlib
from pathlib import Path

from runtime import (CacheMiss, MODEL, RESPONSE_PROTOCOL, Workers, correct, json,
                     parallel, parse_workflow, rows, save)
from fugu_ultra_repro.workflow import Step


def control_plan(name, steps):
    if name=='single-glm':
        return [Step('Answer the original question directly.',3,())],[3],'single-glm-direct'
    if name!='all-glm':raise ValueError('unknown control')
    assignment=[3]*len(steps)
    return steps,assignment,'rewrite-'+''.join(map(str,assignment))


def run(source, output, protocol='legacy-v1', *, execute=False):
    source=Path(source).resolve();output=Path(output).resolve()
    if source==output or source in output.parents:
        raise ValueError('choose an appendix output directory outside the historical run')
    if not execute:return _controls(source,output,protocol,False)
    output.mkdir(parents=True,exist_ok=True)
    with (output/'.controls.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        return _controls(source,output,protocol,True)


def _controls(source,output,protocol,execute):
    tasks=rows(source/'blind.jsonl')
    paired=json.loads((source/'evaluation/blind-paired.json').read_text())
    ids=[t['id'] for t in tasks]
    if len(set(ids))!=600 or len(ids)!=600 or ids!=paired['ids']:
        raise ValueError('expected the complete aligned 600-question blind panel')
    archive=source/'evaluation/blind-comparison-2048.json'
    frozen=Path(__file__).parent/'results/blind-comparison-2048.json'
    same_legacy=archive.is_file() and archive.read_bytes()==frozen.read_bytes()
    if same_legacy!=(protocol=='legacy-v1'):
        raise ValueError('the chosen request protocol does not match the archived comparison')
    if same_legacy:
        reference=json.loads(archive.read_text())
        if (reference['ids']!=ids or reference['base']!=paired['correct']['base'] or
            reference['graft']!=paired['correct']['graft-2048']):
            raise ValueError('reference predictions do not match the historical Graft comparison')
    plans=[]; manifest=hashlib.sha256()
    for t in tasks:
        data=(source/'plans/base/blind'/(t['id']+'.json')).read_bytes()
        manifest.update(hashlib.sha256(data).digest())
        plan=json.loads(data)
        plans.append(parse_workflow(plan['text'],range(3)) if plan['valid'] else [])
    config=dict(protocol=protocol,model=MODEL,reasoning_effort='low',temperature=.2,
                source=str(source),plans_sha256=manifest.hexdigest(),
                blind_sha256=hashlib.sha256((source/'blind.jsonl').read_bytes()).hexdigest())
    marker=output/'controls-protocol.json'
    if marker.exists() and json.loads(marker.read_text())!=config:
        raise ValueError('incompatible control cache')
    if execute:save(marker,config)
    w=Workers('eval-blind',output=output,roles=(3,),read_roots=(source/'eval-blind',),
              protocol=protocol,cache_only=not execute)
    result={}
    for name in ('single-glm','all-glm'):
        before_hits,before_success,before_starts=w.cache_hits,w.successful_calls,w.count
        def one(item):
            t,base_steps=item
            steps,a,key=control_plan(name,base_steps)
            if not steps:return dict(id=t['id'],valid=False,correct=0,steps=0)
            try:
                answers=w.branch(t,steps,a,key)
            except CacheMiss as exc:
                return dict(id=t['id'],valid=True,correct=None,steps=len(a),first_missing_step=exc.step)
            return dict(id=t['id'],valid=True,correct=correct(t,answers),steps=len(a))
        data=parallel(one,zip(tasks,plans))
        missing=sum(r['correct'] is None for r in data)
        nominal=sum(r['steps'] for r in data)
        score=None if missing else sum(r['correct'] for r in data)
        hits=w.cache_hits-before_hits; generated=w.successful_calls-before_success
        result[name]=dict(n=len(data),valid=sum(r['valid'] for r in data),correct=score,
            accuracy=score/len(data) if score is not None else None,cache_hits=hits,
            generated_calls=generated,attempted_calls=w.count-before_starts,
            missing_questions=missing,nominal_glm_calls=nominal,
            missing_calls_upper_bound=nominal-hits-generated,rows=data)
        if execute and missing:raise RuntimeError('unfinished blind outcomes')
    info=dict(config=config,arms=result)
    if execute:
        from evaluate import paired as comparison
        info['paired_vs_controls']={k:{name:comparison(paired['correct'][k],[x['correct'] for x in arm['rows']])
                                    for name,arm in result.items()} for k in ('graft-1024','graft-2048')}
        save(output/'strong-controls.json',info)
    return info


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--protocol',choices=('legacy-v1',RESPONSE_PROTOCOL),default='legacy-v1')
    p.add_argument('--execute',action='store_true',help='send missing worker requests')
    a=p.parse_args(); result=run(a.source,a.output,a.protocol,execute=a.execute)
    print(json.dumps({name:{k:v for k,v in arm.items() if k!='rows'} for name,arm in result['arms'].items()},indent=2))
