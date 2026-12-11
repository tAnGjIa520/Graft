"""Collect split-scoped Last-New and Single-New from the locked commercial roster."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from fractions import Fraction
import json
import os
from pathlib import Path
import sys
from threading import BoundedSemaphore
import time

from build_prospective_panel import (BLIND, DOMAINS, SIZES, canonical, digest, read_manifest,
                                    read_split, require, write)
from collect_prospective_base import PROTOCOL as BASE_PROTOCOL, SCORE_PATH, SCORE_SHA, scoped

PROTOCOL = "prospective-commercial-v1"
TRAP = "commercial-trap"
STRONG = ("glm-5.3-flash", "glm-5.4", "deepseek-v4-pro")


@dataclass(frozen=True)
class Model:
    served: str
    concurrency: int
    retry_fraction: Fraction
    trap: bool = False

    def max_tokens(self, domain):
        return 32 if self.trap else 6144 if domain == "taco" else 4096


MODELS = {
    STRONG[0]: Model(STRONG[0], 4, Fraction(1, 5)),
    STRONG[1]: Model(STRONG[1], 2, Fraction(35, 100)),
    STRONG[2]: Model(STRONG[2], 6, Fraction(1, 5)),
    TRAP: Model(STRONG[0], 4, Fraction(1, 5), True),
}


def config(model, split):
    # Base-invalid plans never create a Last target. The budget is a ceiling on all possible routes.
    n = SIZES[split]*len(DOMAINS)*(2 if split == BLIND else 1)
    return n + (n*MODELS[model].retry_fraction).__ceil__()


@dataclass(frozen=True)
class Target:
    task: dict
    arm: str
    index: int
    payload: dict
    key: str


def payload(task, subtask, context, spec):
    from cache_replay import SYSTEM
    from fugu_ultra_repro.conductor import worker_messages

    return {"model":spec.served, "messages":[{"role":"system","content":SYSTEM[task["domain"]]},
            *worker_messages(task["question"], subtask, context)], "temperature":.2,
            "max_tokens":spec.max_tokens(task["domain"]), "reasoning_effort":"low"}


def targets(tasks, base_rows, model, split, seal, gateway_sha):
    from cache_replay import DIRECT_TASK
    from fugu_ultra_repro.conductor import parse_workflow

    spec = MODELS[model]
    out = []
    for task, base in zip(tasks, base_rows, strict=True):
        require((task["id"], task["domain"], task["question"]) == (base["id"], base["domain"], base["question"]),
                "Local frozen Base and task ordering differ")
        active = base["arms"]["Base"]
        actions = []
        if active["state"] == "complete":
            steps = parse_workflow(base["plan"]["text"], range(3))
            require([s.worker for s in steps] == active["route"] and len(steps) == len(active["answers"]),
                    "Frozen Base route is inconsistent")
            final = steps[-1]
            actions.append(("last", len(steps)-1, final.subtask,
                            [{"subtask":steps[i].subtask, "answer":active["answers"][i]["text"]} for i in final.access]))
        if split == BLIND:
            actions.append(("single", 0, DIRECT_TASK, []))
        for arm, idx, subtask, context in actions:
            request = payload(task, subtask, context, spec)
            key = digest(canonical([PROTOCOL, seal, model, split, task["id"], arm, idx,
                                    digest(canonical(task)), gateway_sha, SCORE_SHA, request]))
            out.append(Target(task, arm, idx, request, key))
    return out


def budget_cache(path, model, manifest_sha, gateway_sha, split, request_keys):
    import deepseek_flash_probe as old

    class Cache(old.ProbeCache):
        def __init__(self):
            self.path = path
            self.keys = frozenset(request_keys)
            self.limit = config(model, split)
            self.maximum = sum(config(model, k) for k in SIZES)
            require(len(self.keys) == len(request_keys) <= self.limit, "Invalid frozen request contract")
            with self.connect() as db:
                db.execute("PRAGMA journal_mode=WAL")
                db.executescript("""
                    CREATE TABLE IF NOT EXISTS contract (id INTEGER PRIMARY KEY, spec BLOB NOT NULL);
                    CREATE TABLE IF NOT EXISTS split_contract (split TEXT PRIMARY KEY, spec BLOB NOT NULL);
                    CREATE TABLE IF NOT EXISTS registered (key TEXT PRIMARY KEY, split TEXT NOT NULL);
                    CREATE TABLE IF NOT EXISTS attempts (
                        id INTEGER PRIMARY KEY, key TEXT NOT NULL, started REAL NOT NULL, state TEXT NOT NULL,
                        status INTEGER, elapsed REAL, error_code TEXT, retry_of INTEGER, split TEXT NOT NULL);
                    CREATE INDEX IF NOT EXISTS attempt_key ON attempts(key);
                    CREATE INDEX IF NOT EXISTS attempt_split ON attempts(split);
                    CREATE TABLE IF NOT EXISTS replies (key TEXT PRIMARY KEY, payload BLOB NOT NULL);
                """)
                contract = canonical([PROTOCOL, model, manifest_sha, gateway_sha, self.maximum,
                                      {name:config(model, name) for name in SIZES}])
                db.execute("BEGIN IMMEDIATE")
                db.execute("INSERT OR IGNORE INTO contract VALUES (1,?)", (contract,))
                require(db.execute("SELECT spec FROM contract WHERE id=1").fetchone()[0] == contract,
                        "Budget DB belongs to a different model or panel")
                signature = canonical(request_keys)
                db.execute("INSERT OR IGNORE INTO split_contract VALUES (?,?)", (split, signature))
                require(db.execute("SELECT spec FROM split_contract WHERE split=?", (split,)).fetchone()[0] == signature,
                        "A split request set changed across resume")
                db.executemany("INSERT OR IGNORE INTO registered VALUES (?,?)", ((key, split) for key in request_keys))
                require(db.execute("SELECT count(*) FROM registered WHERE split=?", (split,)).fetchone()[0] ==
                        len(self.keys), "Request key ownership mismatch")

        def reserve(self, key):
            if key not in self.keys:
                raise old.BudgetStop("Unregistered prospective request")
            with self.connect() as db:
                db.execute("BEGIN IMMEDIATE")
                n, n_split = db.execute("SELECT count(*),count(CASE WHEN split=? THEN 1 END) FROM attempts",
                                        (split,)).fetchone()
                if n >= self.maximum or n_split >= self.limit:
                    raise old.BudgetStop("Prospective HTTP budget exhausted")
                prior = db.execute("SELECT state,status FROM attempts WHERE key=? ORDER BY id", (key,)).fetchall()
                if prior and (prior[-1][0] != "transient" or len(prior) > len(old.RETRY_DELAYS)):
                    raise old.BudgetStop("No repeat for this prospective request")
                return db.execute("INSERT INTO attempts(key,started,state,retry_of,split) VALUES(?,?,?,?,?)",
                                  (key, time.time(), "reserved", prior[-1][1] if prior else None, split)).lastrowid

        def report(self):
            return {**self.audit(self.keys), "maximum_http_attempts":self.limit,
                    "model_panel_http_cap":self.maximum}

    return Cache()


def safe_output(root, panel, frozen_base, gateway, secret_path):
    from commercial_pool_probe import exclusive, private_file

    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    require(not root.is_symlink(), "Commercial root cannot be a symlink")
    out = root.resolve()
    protected = (panel.resolve(), frozen_base.resolve(), gateway.resolve().parent,
                 secret_path.resolve().parent, SCORE_PATH.resolve().parent)
    require(all(out != base and base not in out.parents for base in protected), "Commercial cache must be independent")
    # The independent root carries a different contract from the prior smoke, pilot and Step 2.
    path = private_file(root / "prospective-contract.json")
    receipt = {"protocol":PROTOCOL}
    with exclusive(root, ".prospective-init.lock"):
        if path.exists():
            require(json.loads(path.read_bytes()) == receipt, "Unexpected commercial output contract")
        else:
            require(all(p.name==".prospective-init.lock" for p in root.iterdir()),
                    "Use a new prospective commercial directory")
            write(path, receipt)
    return root


def base_bundle(root, split, seal):
    path = scoped(root, split) / "results.json"
    require(all(not p.is_symlink() for p in (root,path.parent.parent,path.parent,path)),
            "Indirect Base receipt")
    raw = path.read_bytes()
    data = json.loads(raw)
    require((data["protocol"], data["split"], data["manifest_sha256"], data["paid_api_requests"]) ==
            (BASE_PROTOCOL, split, seal, 0), "Unexpected Base collection contract")
    return data,digest(raw)


def collect(args, tasks, seal):
    import deepseek_flash_probe as old
    from cache_replay import grade_with_original
    from commercial_pool_probe import child, exclusive, gateway_client, private_file

    url, gateway_sha, secret_file = old.gateway_config(args.gateway)
    require(digest(SCORE_PATH.read_bytes()) == SCORE_SHA, "Original grader signature changed")
    base, base_sha = base_bundle(args.base_run, args.split, seal)
    bases = base["rows"]
    queue = targets(tasks, [item["row"] for item in bases], args.model, args.split, seal, gateway_sha)
    parent = safe_output(args.out, args.panel, args.base_run, args.gateway, secret_file)
    ledger_root = child(parent, "ledgers")
    model_root = child(ledger_root, args.model)
    split_root = child(parent, "sealed" if args.split == BLIND else "adaptation")
    split_root = child(child(split_root, args.split), args.model)
    for suffix in ("", "-wal", "-shm", "-journal"):
        private_file(model_root / ("attempts.sqlite"+suffix))
    receipt_file = private_file(split_root / "results.json")
    sys.path.insert(0, str(SCORE_PATH.parent))
    with exclusive(model_root):
        cache = budget_cache(model_root / "attempts.sqlite", args.model, seal, gateway_sha,
                             args.split, [t.key for t in queue])
        spec = MODELS[args.model]
        client, decoder = gateway_client(secret_file)
        with client, ThreadPoolExecutor(max_workers=spec.concurrency) as pool:
            probe = old.Probe(cache, lambda req: client.post(url+"/chat/completions",json=req),
                              lambda task, text: grade_with_original(SCORE_PATH, task, text), decoder)
            probe.gate = BoundedSemaphore(spec.concurrency)
            results = list(pool.map(probe.run, queue))
        rows = [{"id": t.task["id"], "kind": t.arm, "cache_key": t.key, "issue": issue,
                 "result": ({k:v for k,v in reply.items() if k not in ("reasoning_content","text")}
                            if reply is not None else None)}
                for t, (reply, _, issue) in zip(queue, results, strict=True)]
        output = {"protocol":PROTOCOL, "manifest_sha256":seal, "split":args.split, "model":args.model,
                  "requested_model":spec.served, "reasoning_effort":"low", "concurrency":spec.concurrency,
                  "logical_requests":len(queue), "returned_models":dict(Counter(
                      row["result"]["model_returned"] or "unknown" for row in rows if row["result"] is not None)),
                  "base_results_sha256":base_sha,
                  **cache.report(), "rows":rows}
        write(receipt_file, output)
        print(json.dumps({k:output[k] for k in ("model","split","logical_requests","http_attempts","returned_models")}))
    return 0 if all(row["result"] is not None for row in rows) else 2


def main(argv=None):
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("panel", "base-run", "gateway", "out", "policy-lock"):
        parser.add_argument(f"--{name}",type=Path,required=name!="policy-lock")
    parser.add_argument("--split", choices=tuple(SIZES), required=True)
    parser.add_argument("--model", choices=tuple(MODELS), required=True)
    parser.add_argument("--policy-lock-sha256")
    args = parser.parse_args(argv)
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "Use an empty CUDA_VISIBLE_DEVICES")
    tasks = read_split(args.panel, args.split, lock_path=args.policy_lock, lock_sha=args.policy_lock_sha256)
    _, seal = read_manifest(args.panel)
    return collect(args, tasks, seal)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as err:
        print(f"Commercial prospective collection failed ({type(err).__name__}).", file=sys.stderr)
        sys.exit(2)
