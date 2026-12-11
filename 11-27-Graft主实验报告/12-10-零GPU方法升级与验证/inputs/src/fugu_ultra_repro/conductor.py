"""Conductor Figure 13 protocol, with explicitly documented two-worker examples."""
import ast
import hashlib
import json
import re
from pathlib import Path
from .workflow import InvalidWorkflow, parse_workflow as parse_json_workflow

REFERENCE = Path(__file__).resolve().parents[2] / 'references/conductor'
PROFILE = 'conductor-figure13-two-workers-v1'


def prompt_metadata():
    return {'profile': PROFILE, 'source': 'arXiv:2512.04388v5, Appendix E, Figures 13/16/17',
            'examples': 'four published examples, mixed ID/OOD; not the undisclosed full four-shot set',
            'adaptation': 'per-example first-seen worker IDs mapped cyclically onto 0,1',
            'sha256': {f: hashlib.sha256((REFERENCE/f).read_bytes()).hexdigest()
                       for f in ('figure13.txt', 'examples.json')}}


def orchestration_prompt(question, worker_descriptions):
    if set(worker_descriptions) != {0, 1}:
        raise ValueError('This example mapping is only defined for workers 0 and 1')
    demos = []
    for i, e in enumerate(json.loads((REFERENCE/'examples.json').read_text())):
        demos.append(f'EXAMPLE {i+1}:\nQuestion: {e["question"]}\n\nAssistant Response: '
                     + e['rationale'] + '\n\nmodel_id = ' + repr(e['model_ids'])
                     + '\nsubtasks = ' + repr(e['subtasks'])
                     + '\naccess_list = ' + repr(e['access']))
    template = (REFERENCE/'figure13.txt').read_text()
    return (template.replace('{few-shot examples}', '\n\n'.join(demos))
            .replace('{user_question}', question)
            .replace('{available_models}', 'Model 0\nModel 1'))


def _list_literal(text, label):
    pattern = r'^\s*' + label.replace(' ', r'[ _]') + r'\s*=\s*'
    matches = list(re.finditer(pattern, text, re.M))
    if len(matches) != 1:
        raise InvalidWorkflow('expected one ' + label + ' assignment')
    start = matches[0].end()
    if start >= len(text) or text[start] != '[':
        raise InvalidWorkflow(label + ' must be a list literal')
    depth, quote, escaped = 0, None, False
    for i in range(start, len(text)):
        ch = text[i]
        if quote:
            if escaped: escaped = False
            elif ch == '\\': escaped = True
            elif ch == quote: quote = None
            continue
        if ch in ('"', "'"): quote = ch
        elif ch == '[': depth += 1
        elif ch == ']':
            depth -= 1
            if depth == 0:
                if text[i+1:].split('\n', 1)[0].strip():
                    raise InvalidWorkflow('unexpected expression after ' + label)
                try:
                    return ast.literal_eval(text[start:i+1])
                except (ValueError, SyntaxError, RecursionError) as exc:
                    raise InvalidWorkflow('invalid ' + label + ' literal') from exc
    raise InvalidWorkflow('unterminated ' + label)


def parse_workflow(text, worker_ids, max_steps=5):
    if not isinstance(text, str) or len(text) > 100000:
        raise InvalidWorkflow('invalid workflow text')
    ids = _list_literal(text, 'model id')
    tasks = _list_literal(text, 'subtasks')
    access = _list_literal(text, 'access list')
    if not (1 <= len(ids) <= max_steps and len(ids) == len(tasks) == len(access)):
        raise InvalidWorkflow('lists must have equal lengths and 1..5 steps')
    steps = []
    for i, (worker, task, refs) in enumerate(zip(ids, tasks, access)):
        if refs == 'all' or refs == ['all']:
            refs = list(range(i))
        steps.append({'worker': worker, 'subtask': task, 'access': refs})
    return parse_json_workflow(json.dumps({'steps': steps}), worker_ids, max_steps)


def execute(steps, question, workers):
    outputs, trace = [], []
    for i, step in enumerate(steps):
        context = [{'step': j, 'subtask': steps[j].subtask, 'answer': outputs[j]}
                   for j in step.access]
        answer = workers[step.worker](question, step.subtask, context)
        if not isinstance(answer, str):
            raise TypeError('worker must return text')
        outputs.append(answer)
        trace.append({'step': i, 'worker': step.worker, 'subtask': step.subtask,
                      'access': list(step.access), 'context': context, 'answer': answer})
    return outputs[-1], trace


def worker_messages(question, subtask, context):
    # Alternating user/assistant messages retain only access-selected prior work.
    messages = []
    for row in context:
        messages.extend([{'role': 'user', 'content': 'Original question:\n' + question
                          + '\nAssigned subtask:\n' + row['subtask']},
                         {'role': 'assistant', 'content': row['answer']}])
    messages.append({'role': 'user', 'content': 'Original question:\n' + question
                     + '\nAssigned subtask:\n' + subtask})
    return messages
