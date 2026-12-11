"""Reads the original experiment as evidence, without instantiating any transport."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from uuid import uuid4

from fugu_ultra_repro.conductor import parse_workflow, worker_messages
from fugu_ultra_repro.workflow import Step

MANIFEST_SHA = "1dd4423a5b02fbca93f83905de3b3e6ddcb7bfef5339a7d7a740cf40384663a6"
CHECKPOINT = "4ee0cdd3fc3e347e8328845752d7c865754b0b97ccadfa5a2f0eba210f34618f"
MODELS = ("mistralai/Devstral-Small-2-24B-Instruct-2512", "google/gemma-3-27b-it",
          "Qwen/Qwen3-32B", "glm-5.3-flash")
DIRECT_TASK = "Solve the original question directly and give the final answer."
SYSTEM = {
    "taco": "When giving the final solution, output a complete Python 3 program in a fenced python block that reads stdin and writes stdout.",
    "musique": "When answering the original question, put only the short answer span in <answer>...</answer>.",
    "dapo": "When answering the original problem, put the final integer in <answer>...</answer>.",
    "logiqa": "For the final answer, return the option letter inside <answer>...</answer>.",
}
WS_STOPS = ["\n    " * 12, "\n        " * 12, "\n" * 16]
SPLITS = {"graft_train": 400, "graft_val": 200, "blind": 385}


def canonical(value, compact=True):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":") if compact else None).encode()


def digest(value):
    return hashlib.sha256(value).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, obj):
    tmp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with open(tmp, "xb", opener=lambda p, flags: os.open(p, flags, 0o600)) as stream:
            stream.write(canonical(obj) + b"\n")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def load_splits(formal, blind_file):
    path = formal / "preflight/split-audit.json"
    if digest(path.read_bytes()) != MANIFEST_SHA:
        raise ValueError("Frozen split manifest SHA-256 mismatch")
    manifest = read(path)
    parts, seen_ids, seen_questions = {}, set(), set()
    for name, n in SPLITS.items():
        source = blind_file if name == "blind" else path.parent / f"{name}.jsonl"
        expected = manifest["test_sha"] if name == "blind" else manifest["training_files"][name]
        if digest(source.read_bytes()) != expected:
            raise ValueError(f"Dataset SHA-256 mismatch for {name}")
        opener = gzip.open if name == "blind" else open
        with opener(source, "rt") as stream:
            tasks = [json.loads(line) for line in stream]
        ids = [r["id"] for r in tasks]
        questions = {" ".join(r["question"].split()) for r in tasks}
        if (len(tasks) != n or len(set(ids)) != n or seen_ids.intersection(ids)
                or seen_questions.intersection(questions)):
            raise ValueError(f"Split cardinality or leakage failure for {name}")
        if digest(canonical(ids, compact=False)) != manifest["sets"][name]["ids_sha"]:
            raise ValueError(f"Ordered IDs SHA-256 mismatch for {name}")
        if Counter(r["domain"] for r in tasks) != manifest["sets"][name]["domains"]:
            raise ValueError(f"Domain counts mismatch for {name}")
        seen_ids.update(ids)
        seen_questions.update(questions)
        parts[name] = tasks
    return parts


def ledger_count(formal):
    uri = (formal / "responses/requests.sqlite").resolve().as_uri() + "?mode=ro&immutable=1"
    with sqlite3.connect(uri, uri=True) as database:
        return database.execute("SELECT count(*) FROM attempts").fetchone()[0]


class ReadOnlyResponses:
    def __init__(self, root, ids):
        self.entries = defaultdict(list)
        self.files = 0
        for path in sorted(root.glob("[0-9a-f][0-9a-f]/*.json")):
            stored = read(path)
            spec = stored["request"]
            if digest(canonical(spec)) != path.stem or path.parent.name != path.stem[:2]:
                raise ValueError(f"Cache digest mismatch at {path.name}")
            protocol, task, index, model, messages, options = spec
            if protocol != "step2-4dom-v1":
                raise ValueError("Unexpected response namespace")
            self.files += 1
            if task in ids and model in MODELS:
                self.entries[task, index, model].append((messages, options, stored["reply"]))

    def match(self, task, index, role, messages, seed):
        model = MODELS[role]
        domain = task["domain"]
        if role == 0:
            messages = [dict(m, content=" ") if m["role"] == "assistant" and not m["content"]
                        else m for m in messages]
        matches = []
        for msg, options, reply in self.entries[task["id"], index, model]:
            budget = options.get("max_tokens", 0)
            maximum = 6144 if domain == "taco" else 4096
            if msg != messages or options.get("temperature") != .2 or not 1 <= budget <= maximum:
                continue
            if role == 3:
                expected = dict(temperature=.2, max_tokens=maximum, reasoning_effort="low")
            else:
                expected = dict(temperature=.2, seed=seed + index, max_tokens=budget,
                                stream=(budget > 4096 if domain == "taco" else role == 1))
                if domain != "taco":
                    expected.update(max_tokens=4096, stop=WS_STOPS)
                if role == 2:
                    expected["chat_template_kwargs"] = {"enable_thinking": False}
                if expected["stream"]:
                    expected["stream_options"] = dict(include_usage=True, continuous_usage_stats=True)
            if options == expected:
                matches.append(dict(messages=msg, budget=budget, template=options.get("chat_template_kwargs", {}),
                                    text=reply[0], finish=reply[1], usage=reply[2], guard=reply[3], terminal=reply[4]))
        if len(matches) > 1:
            raise ValueError(f"Ambiguous exact replay for {task['id']} step {index}")
        return matches[0] if matches else None


def branch(cache, task, steps, route, seed):
    answers, calls = [], []
    for index, (step, role) in enumerate(zip(steps, route, strict=True)):
        context = [dict(subtask=steps[i].subtask, answer=answers[i]["text"]) for i in step.access]
        messages = [dict(role="system", content=SYSTEM[task["domain"]]),
                    *worker_messages(task["question"], step.subtask, context)]
        entry = cache.match(task, index, role, messages, seed)
        if entry is None:
            return dict(route=route, calls=calls, answers=answers, state="cache_missing")
        answers.append(entry)
        calls.append(role)
    return dict(route=route, calls=calls, answers=answers, state="complete" if answers else "invalid_plan")


def archive_blind(formal):
    raw = read(formal / "blind-results.json")
    focus = raw["points"]["a0.15-k5"]["paired"]
    arms = {name: {r["id"]: r for r in focus[name]}
            for name in ("Base", "last-API", "Single-API", "all-API")}
    bandit = {point: {r["id"]: r for r in group["paired"]["Domain-Bandit"]}
              for point, group in raw["points"].items()}
    return arms, bandit, raw["order"]


def build(formal, blind_file, score, dest):
    parts = load_splits(formal, blind_file)
    cache = ReadOnlyResponses(formal / "responses", {t["id"] for p in parts.values() for t in p})
    frozen, bandit, order = archive_blind(formal)
    checkpoint = read(formal / "preflight/checkpoint.json")
    if checkpoint["fingerprint"] != CHECKPOINT:
        raise ValueError("Unexpected original planner checkpoint")
    before = ledger_count(formal)
    coverage, misses = {}, {}
    for split, tasks in parts.items():
        def replay(task):
            tid = task["id"]
            seed = 7 + int(digest(tid.encode())[:7], 16)
            plan = read(formal / f"plans/{split}/{digest(tid.encode())}.json")
            if (plan["id"], plan["seed"], plan["expanded"], plan["checkpoint"]) != (tid, seed, False, CHECKPOINT):
                raise ValueError(f"Unexpected plan contract for {tid}")
            steps = parse_workflow(plan["text"], range(3)) if plan["valid"] else []
            route = [s.worker for s in steps]
            last = route[:-1] + [3] if route else []
            outcomes = {
                "Base": branch(cache, task, steps, route, seed),
                "last-API": branch(cache, task, steps, last, seed),
                "Single-API": branch(cache, task, [Step(DIRECT_TASK, 3, ())], [3], seed),
                "all-API": branch(cache, task, steps, [3] * len(steps), seed),
            }
            if len(steps) != len(plan["probs"]):
                raise ValueError("Misaligned planner role likelihoods")
            for name, result in outcomes.items():
                if split == "blind":
                    expected = frozen[name][tid]
                    if (expected["route"], expected["calls"], expected["valid"]) != (
                            result["route"], result["calls"], result["state"] == "complete"):
                        raise ValueError(f"Blind replay mismatch: {name} {tid}")
                    result["correct"] = expected["correct"]
                elif result["state"] == "complete":
                    result["correct"] = score(task, result["answers"][-1]["text"])
                elif result["state"] == "invalid_plan":
                    result["correct"] = 0
                else:
                    result["correct"] = None
            return dict(id=tid, question=task["question"], domain=task["domain"],
                        probs=plan["probs"], arms=outcomes,
                        bandit={p: b[tid] for p, b in bandit.items()} if split == "blind" else {})
        with ThreadPoolExecutor(max_workers=8) as pool:
            rows = list(pool.map(replay, tasks))
        coverage[split] = {arm: Counter(row["arms"][arm]["state"] for row in rows)
                           for arm in rows[0]["arms"]}
        misses[split] = {arm: [row["id"] for row in rows if row["arms"][arm]["state"] == "cache_missing"]
                         for arm in rows[0]["arms"]}
        write(dest / f"{split}.json", dict(rows=rows, order=order if split == "blind" else None))
    after = ledger_count(formal)
    if after != before:
        raise RuntimeError("Original API ledger changed during replay")
    write(dest / "coverage.json", dict(manifest_sha256=MANIFEST_SHA, source_response_files=cache.files,
                                       coverage=coverage, missing_ids=misses, ledger_before=before,
                                       ledger_after=after, external_requests=0))


def grade_with_original(score_path, task, text):
    if task["domain"] == "taco":
        payload = [dict(domain="taco", tests=task["tests"]), text]
        result = subprocess.run(["/usr/bin/python3", str(score_path)], input=json.dumps(payload),
                                text=True, capture_output=True, check=True,
                                timeout=15 + 6 * len(task["tests"]))
        return int(json.loads(result.stdout))
    from score import grade
    return int(grade(task, text))
