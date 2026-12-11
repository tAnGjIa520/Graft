"""Serial per-worker acquisition on the designated GPU-3 server, with exact replay keys."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass
import fcntl
import gzip
import http.client
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
import subprocess
import time

from cache_replay import (DIRECT_TASK, MANIFEST_SHA, SYSTEM, WS_STOPS, canonical, digest,
                          grade_with_original, read, write)
from fugu_ultra_repro.conductor import parse_workflow, worker_messages
from run_v21 import load

HUB = Path("/mnt/shared-storage-user/gpfs2-shared-public/huggingface/hub")
PORT = 18133
GPU3_UUID = "GPU-a18626a4-be9e-480e-e798-b3218256c1e9"
SPLITS = {"graft_train": 400, "graft_val": 200, "blind": 385}
ROLE_MODELS = {
    4: ("Qwen/Qwen3-Coder-30B-A3B-Instruct", "d4add6db775e2ab1471d0dfcd5cd80cc4c541ad7"),
    5: ("Qwen/QwQ-32B", "976055f8c83f394f35dbd3ab09a285a984907bd0"),
    6: ("Qwen/Qwen3-4B", "531c80e289d6cff3a7cd8c0db8110231d23a6f7a"),
}
THINK = re.compile(r"<\s*(/?)think\s*>", re.I)
DOMAINS = tuple(SYSTEM)


def model_path(role):
    model, rev = ROLE_MODELS[role]
    return HUB / ("models--" + model.replace("/", "--")) / "snapshots" / rev


def verify_snapshot(role):
    root = model_path(role)
    index = root / "model.safetensors.index.json"
    weights = set(read(index)["weight_map"].values()) if index.is_file() else {"model.safetensors"}
    if not weights or any(not (root / name).is_file() or (root / name).stat().st_size == 0 for name in weights):
        raise ValueError(f"Missing weight shards for role {role}")
    if not (root / "tokenizer.json").is_file():
        raise ValueError(f"Missing tokenizer for role {role}")
    return str(root.resolve())


def strip_think(content):
    """Remove complete reasoning spans; preserve an unmatched opening for the original grader."""
    closed, start, depth, cursor, clean = 0, None, 0, 0, []
    for match in THINK.finditer(content):
        if not match[1]:
            if depth == 0:
                start = match.start()
            depth += 1
        elif depth:
            depth -= 1
            if depth == 0:
                clean.append(content[cursor:start])
                cursor = match.end()
                closed += 1
        elif cursor == 0:
            # QwQ can emit a closing tag when its template already supplied the opening tag.
            cursor = match.end()
            closed += 1
    clean.append(content[cursor:])
    return "".join(clean).strip(), bool(depth), closed


def process_choice(role, choice):
    message = choice["message"]
    raw = message.get("content") or ""
    reasoning = message.get("reasoning") or message.get("reasoning_content") or ""
    if role != 5:
        return raw, False, 0
    if not raw.strip() and reasoning:
        raw = "<think>" + reasoning
    return strip_think(raw)


def targets(formal, source, split, test_file, smoke=False):
    path = formal / "preflight/split-audit.json"
    manifest_payload = path.read_bytes()
    if digest(manifest_payload) != MANIFEST_SHA:
        raise ValueError("Step 2 data manifest changed")
    manifest = json.loads(manifest_payload)
    if split == "blind":
        data_path, sha = test_file, manifest["test_sha"]
    else:
        data_path = path.parent / f"{split}.jsonl"
        sha = manifest["training_files"][split]
    bytes_ = data_path.read_bytes()
    if digest(bytes_) != sha:
        raise ValueError(f"Grader inputs changed at {split}")
    tasks = [json.loads(line) for line in (gzip.decompress(bytes_) if split == "blind" else bytes_).splitlines()]
    rows = load(source, f"{split}.json")["rows"]
    if [r["id"] for r in tasks] != [r["id"] for r in rows] or len(rows) != SPLITS[split]:
        raise ValueError(f"Task or label alignment error at {split}")
    result, selected = [], Counter()
    for task, row in zip(tasks, rows, strict=True):
        domain = task["domain"]
        base = row["arms"]["Base"]
        valid = base["state"] == "complete"
        if smoke and (not valid or selected[domain] >= 2):
            continue
        options = {"single": ([dict(role="system", content=SYSTEM[domain]),
                               *worker_messages(task["question"], DIRECT_TASK, [])], 0)}
        if valid:
            plan_path = formal / "plans" / split / f"{digest(task['id'].encode())}.json"
            plan = read(plan_path)
            steps = parse_workflow(plan["text"], range(3))
            if ([step.worker for step in steps] != base["route"]
                    or len(base["answers"]) != len(steps) or plan["id"] != task["id"]):
                raise ValueError("Frozen plan no longer matches cached Base")
            context = [dict(subtask=steps[k].subtask, answer=base["answers"][k]["text"]) for k in steps[-1].access]
            options["last"] = ([dict(role="system", content=SYSTEM[domain]),
                                *worker_messages(task["question"], steps[-1].subtask, context)], len(steps)-1)
        result.append((task, options))
        selected[domain] += 1
    if smoke and selected != Counter({d: 2 for d in DOMAINS}):
        raise ValueError("Smoke requires two valid training items per domain")
    return result


def allow_collection():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "3":
        raise ValueError("Collection requires CUDA_VISIBLE_DEVICES=3 on the assigned node")
    actual = subprocess.run(["nvidia-smi", "-i", "3", "--query-gpu=uuid", "--format=csv,noheader"],
                            capture_output=True, text=True, check=True).stdout.strip()
    if actual != GPU3_UUID:
        raise ValueError("GPU 3 UUID is different from the reviewed node")

    def hook(event, args):
        if event in ("socket.connect", "socket.sendto") and args[-1] != ("127.0.0.1", PORT):
            raise PermissionError("Collector may connect only to its loopback server")
        if event in ("socket.getaddrinfo", "socket.gethostbyname", "socket.gethostbyaddr") and args[0] != "127.0.0.1":
            raise PermissionError("Collector denies name resolution outside loopback")
    sys.addaudithook(hook)


@dataclass(frozen=True)
class LocalServer:
    role: int
    context: int

    @classmethod
    def check(cls, role):
        model = ROLE_MODELS[role][0]
        models = request("GET", "/v1/models")["data"]
        card = next((m for m in models if m["id"] == model), None)
        if card is None or type(card.get("max_model_len")) is not int:
            raise ValueError("Wrong model or missing context metadata on local collection server")
        return cls(role, card["max_model_len"])

    def payload(self, task, messages, step_index):
        model = ROLE_MODELS[self.role][0]
        key = dict(model=model, messages=messages)
        if self.role == 6:
            key["chat_template_kwargs"] = {"enable_thinking": False}
        budget = 8192 if self.role == 5 else (6144 if task["domain"] == "taco" else 4096)
        seed = 7 + int(digest(task["id"].encode())[:7], 16)
        return {**key, "max_tokens": budget, "temperature": .2,
                "seed": seed + step_index, "stream": False,
                **({"stop": WS_STOPS} if task["domain"] != "taco" else {})}

    def generate(self, payload):
        tokenize = {k: payload[k] for k in ("model", "messages", "chat_template_kwargs") if k in payload}
        input_tokens = request("POST", "/tokenize", tokenize)["count"]
        budget = min(payload["max_tokens"], self.context - input_tokens)
        if budget < 1:
            raise ValueError("Frozen plan exceeds the available collector context")
        start = time.monotonic()
        reply = request("POST", "/v1/chat/completions", {**payload, "max_tokens": budget})
        elapsed = time.monotonic() - start
        choice, usage = reply["choices"][0], reply["usage"]
        if not isinstance(usage["completion_tokens"], int) or choice["finish_reason"] is None:
            raise ValueError("Completion is missing usage or finish reason")
        text, unclosed, closed = process_choice(self.role, choice)
        return dict(text=text, usage=usage, elapsed_s=elapsed, budget=budget,
                    finish=choice["finish_reason"], think_unclosed=unclosed, think_blocks=closed)


def request(method, resource, data=None):
    with closing(http.client.HTTPConnection("127.0.0.1", PORT, timeout=900)) as connection:
        connection.request(method, resource, body=canonical(data) if data is not None else None,
                           headers={"Content-Type": "application/json"})
        response = connection.getresponse()
        body = response.read()
        if response.status != 200:
            raise RuntimeError(f"Loopback worker returned HTTP {response.status} on {resource}")
        return json.loads(body)


class Cache:
    def __init__(self, path):
        self.path = path
        with closing(self.connect()) as con, con:
            con.execute("PRAGMA journal_mode=WAL")
            con.execute("CREATE TABLE IF NOT EXISTS replies (key TEXT PRIMARY KEY, payload BLOB NOT NULL)")

    def connect(self):
        return sqlite3.connect(self.path, timeout=60)

    def get(self, key):
        with closing(self.connect()) as con:
            row = con.execute("SELECT payload FROM replies WHERE key = ?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def save(self, key, record):
        with closing(self.connect()) as con, con:
            con.execute("INSERT OR IGNORE INTO replies VALUES (?, ?)", (key, canonical(record)))


def collect(args):
    allow_collection()
    for source in (args.source.resolve(), args.formal.resolve()):
        if source == args.run.resolve() or source in args.run.resolve().parents:
            raise ValueError("Use an independent collection directory")
    if args.split == "blind" and not (args.run / "p1-lock.json").is_file():
        raise ValueError("Blind collection requires the frozen P1 validation lock")
    scorer = args.score.resolve()
    sys.path.insert(0, str(scorer.parent))
    items = targets(args.formal, args.source, args.split, args.test_file, args.smoke)
    snapshot = verify_snapshot(args.role)
    server = LocalServer.check(args.role)
    collection = args.run / "specialists"
    collection.mkdir(exist_ok=True)
    destination = collection / f"{'smoke-' if args.smoke else ''}{args.split}-r{args.role}.json"
    cache = Cache(collection / "responses.sqlite")
    score_sha = digest(scorer.read_bytes())

    def task_result(item):
        task, by_route = item
        records = {}
        for route, (messages, step_index) in by_route.items():
            payload = server.payload(task, messages, step_index)
            key = digest(canonical(["p1-routing-v1", task["id"], route, snapshot,
                                    server.context, score_sha, payload]))
            entry = cache.get(key)
            if entry is None:
                reply = server.generate(payload)
                entry = {**reply, "correct": grade_with_original(scorer, task, reply["text"]),
                         "cache_key": key}
                cache.save(key, entry)
            records[route] = entry
        return dict(id=task["id"], routes=records)

    with (collection / "exclusive.lock").open("a+") as file:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            values = list(pool.map(task_result, items))
        write(destination, dict(split=args.split, smoke=args.smoke, role=args.role, model=ROLE_MODELS[args.role][0],
                                snapshot=snapshot, paid_requests=0, score_sha256=score_sha, rows=values,
                                routes=dict(Counter(route for row in values for route in row["routes"])),
                                think_unclosed=sum(v["think_unclosed"] for row in values for v in row["routes"].values())))
    print(destination, flush=True)


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser()
    for name in ("run", "source", "formal", "test-file", "score"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--role", type=int, choices=ROLE_MODELS, required=True)
    p.add_argument("--split", choices=SPLITS, required=True)
    p.add_argument("--workers", type=int, choices=range(1,33), default=8)
    p.add_argument("--smoke", action="store_true")
    args=p.parse_args()
    if args.smoke and args.split != "graft_train":
        p.error("Smoke only accepts the adaptation train split")
    collect(args)


if __name__ == "__main__":
    main()
