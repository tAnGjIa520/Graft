"""Shared training and held-out policy contract for the 60-step trial."""
from collections import Counter
import hashlib
import math


def reward(valid, correct, steps, penalty):
    if not math.isfinite(penalty) or penalty < 0:
        raise ValueError('step cost must be nonnegative')
    if not valid or not correct:return 0.
    if steps < 1:raise ValueError('a correct workflow must execute a worker')
    return max(.1,1.-penalty*(steps-1))


def demo_routes(task_id):
    shift=int.from_bytes(hashlib.sha256(task_id.encode()).digest()[:8],'big')%3
    # Across all three examples each role appears exactly twice.
    return [[(i+shift)%3 for i in ids] for ids in ((0,),(1,2),(2,0,1))]


def render(row, mode):
    from fugu_ultra_repro.math_training import REFERENCE, planner_prompt
    if mode=='legacy':return planner_prompt(row['question'],active_ids=(0,1,2),example_ids=(1,2))
    if mode!='balanced-v2':raise ValueError(mode)
    hints=[('What is the capital of Spain?',['Answer the factual question directly.'],[[]]),
           ('Which of two given timelines is longer?',['Calculate both durations.','Compare the durations and answer.'],[[],[0]]),
           ('Do the two supplied passages support the same conclusion?',['Extract the first claim.','Extract the second claim.','Compare the claims and answer.'],[[],[],[0,1]])]
    examples=[]
    for n,(roles,(question,subs,access)) in enumerate(zip(demo_routes(row['id']),hints),1):
        examples.append(f'EXAMPLE {n}:\nQuestion: {question}\nAssistant Response:\nmodel_id = {roles!r}\nsubtasks = {subs!r}\naccess_list = {access!r}')
    return (REFERENCE/'figure13.txt').read_text().replace('{few-shot examples}','\n\n'.join(examples)).replace('{available_models}','Model 0\nModel 1\nModel 2').replace('{user_question}',row['question'])


def collapse(outcomes,kl):
    routes=Counter(tuple(r['route']) for r in outcomes if r['valid'])
    calls=Counter(w for r in outcomes for w in r['route'])
    n=sum(routes.values());top=routes.most_common(1)
    return dict(mean_valid_steps=sum(len(r)*v for r,v in routes.items())/max(n,1),
        single_step_rate=sum(v for r,v in routes.items() if len(r)==1)/max(n,1),
        unique_valid_sequences=len(routes),top1_sequence=list(top[0][0]) if top else [],
        top1_sequence_share=top[0][1]/n if n else 0.,worker_call_share={str(i):calls[i]/max(1,sum(calls.values())) for i in range(3)},kl_mean=kl)

