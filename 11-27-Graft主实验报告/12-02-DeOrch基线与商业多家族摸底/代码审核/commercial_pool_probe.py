"""Review-gated smoke and train-only commercial last-step probes."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from dataclasses import replace
import fcntl
from itertools import combinations
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
import time

import httpx

import deepseek_flash_probe as old


MODELS = (
    "kimi-for-coding-highspeed", "k3.1-pro-highspeed", "glm-5.4",
    "deepseek-v4-pro", "glm-4.5-air", "glm-5.3-flashx-legal",
)
REFERENCE_SHA = "d2cbb706dcd39c7cc07c082e3a5f8988cd82f60af44edcbf9298f1520e5151d3"
PROTOCOL = "commercial-last-new-train-v1"
SMOKE_DB = "smoke.sqlite"
PILOT_DB = "commercial.sqlite"


def private_file(path):
    if path.is_symlink() or (path.exists() and (not path.is_file() or path.stat().st_nlink != 1)):
        raise ValueError("Commercial probe artifacts must be private regular files")
    return path


@contextmanager
def exclusive(directory, filename="exclusive.lock"):
    with private_file(directory / filename).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def prepare_root(out, protected):
    if out.is_symlink():
        raise ValueError("Probe root cannot be a symbolic link")
    out = out.resolve()
    if any(out == root or root in out.parents for root in protected):
        raise ValueError("Probe output must be independent of frozen and original probe inputs")
    if any((parent / old.DB_NAME).exists() for parent in (out, *out.parents)):
        raise ValueError("Probe output cannot share the original DeepSeek run tree")
    out.mkdir(parents=True, exist_ok=True)
    contract = private_file(out / "commercial-contract.json")
    with exclusive(out, ".commercial-init.lock"):
        if contract.exists():
            if json.loads(contract.read_bytes()) != {"protocol": PROTOCOL}:
                raise ValueError("Unexpected commercial output directory contract")
        else:
            if any(path.name != ".commercial-init.lock" for path in out.iterdir()):
                raise ValueError("First use requires a fresh commercial output directory")
            old.write(contract, {"protocol": PROTOCOL})
    return out


def child(parent, name):
    path = parent / name
    if path.is_symlink():
        raise ValueError("Probe directories cannot be symbolic links")
    path.mkdir(exist_ok=True)
    return path


def validate_phase(directory, db):
    for filename in (db, db + "-wal", db + "-shm", db + "-journal", "results.json", "exclusive.lock"):
        private_file(directory / filename)


def payload_for(target, model, mode):
    if model not in MODELS or mode not in ("low", "none"):
        raise ValueError("Unknown commercial pilot model or reasoning mode")
    payload = {**target.payload, "model": model}
    if mode == "none":
        del payload["reasoning_effort"]
    return payload


def transform_targets(original, model, mode, gateway_sha):
    if (len(original) != old.TASK_CAP
            or old.digest(old.canonical([target.key for target in original])) != old.SAMPLE_SHA):
        raise ValueError("Selected original request hashes are outside the frozen 80-question panel")
    transformed = []
    for target in original:
        payload = payload_for(target, model, mode)
        transformed.append(replace(target, payload=payload,
                                   key=old.cache_key(target.task, target.step_index, payload, gateway_sha)))
    return transformed


class SmokeLedger:
    def __init__(self, directory, gateway_sha):
        validate_phase(directory, SMOKE_DB)
        self.path = directory / SMOKE_DB
        with self.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS contract (id INTEGER PRIMARY KEY, spec BLOB NOT NULL);
                CREATE TABLE IF NOT EXISTS calls (model TEXT PRIMARY KEY, receipt BLOB);
            """)
            spec = old.canonical([PROTOCOL, "smoke", list(MODELS), gateway_sha, "low", 32, .2])
            db.execute("INSERT OR IGNORE INTO contract VALUES (1, ?)", (spec,))
            if db.execute("SELECT spec FROM contract WHERE id=1").fetchone()[0] != spec:
                raise ValueError("Smoke budget belongs to a different frozen protocol")

    @contextmanager
    def connect(self):
        with closing(sqlite3.connect(self.path, timeout=30)) as db, db:
            yield db

    def reserve(self, model):
        if model not in MODELS:
            raise ValueError("Smoke request is outside the candidate list")
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            return db.execute("INSERT OR IGNORE INTO calls (model) VALUES (?)", (model,)).rowcount == 1

    def complete(self, model, receipt):
        with self.connect() as db:
            if db.execute("UPDATE calls SET receipt=? WHERE model=? AND receipt IS NULL",
                          (old.canonical(receipt), model)).rowcount != 1:
                raise ValueError("Smoke receipt must close exactly one reservation")

    def receipts(self):
        with self.connect() as db:
            records = dict(db.execute("SELECT model, receipt FROM calls"))
        return {model: (json.loads(records[model]) if records[model] else {"state": "reserved_unknown"})
                for model in MODELS if model in records}


def smoke_result(response, decoder, elapsed):
    status = response.status_code
    receipt = {"state": "http_response", "http_status": status, "elapsed_s": elapsed,
               "model_returned": None, "supports_reasoning_effort_low": None,
               "suggested_pilot_reasoning_mode": None}
    try:
        body = response.json()
    except (ValueError, TypeError):
        body = {}
    if not isinstance(body, dict):
        body = {}
    if status == 200:
        receipt["model_returned"] = decoder.safe_label(body.get("model"))
        try:
            decoder.completion(body, "smoke", elapsed)
        except (ValueError, TypeError, IndexError, KeyError, AttributeError):
            receipt["state"] = "malformed_completion"
        else:
            receipt["supports_reasoning_effort_low"] = True
            receipt["suggested_pilot_reasoning_mode"] = "low"
    elif status == 400 and isinstance(body.get("error"), dict):
        info = body["error"]
        diagnostic = " ".join(str(info.get(field, "")) for field in ("param", "code", "type", "message"))
        if (info.get("param") in (None, "", "reasoning_effort") and re.search(r"reasoning[_ -]effort", diagnostic, re.I)
                and re.search(r"unsupported|not.support|unrecognized|not.allowed|unexpected|invalid|unknown|"
                              r"not.a.valid|不支持|无效|未知", diagnostic, re.I)):
            receipt["supports_reasoning_effort_low"] = False
            receipt["suggested_pilot_reasoning_mode"] = "none"
    return receipt


def run_smoke(ledger, send, decoder):
    for model in MODELS:
        if not ledger.reserve(model):
            continue
        payload = {"model": model, "messages": [{"role": "user", "content": "What is 2+3? Reply with one number only."}],
                   "max_tokens": 32, "temperature": .2, "reasoning_effort": "low"}
        started = time.monotonic()
        try:
            response = send(payload)
        except httpx.HTTPError:
            receipt = {"state": "transport_error", "http_status": None, "elapsed_s": time.monotonic() - started}
        else:
            receipt = smoke_result(response, decoder, time.monotonic() - started)
        ledger.complete(model, receipt)
    records = ledger.receipts()
    return {"protocol": PROTOCOL, "reasoning_effort_sent": "low", "max_tokens": 32,
            "http_attempts_reserved": len(records), "maximum_http_attempts": len(MODELS),
            "successful_completions": sum(r.get("supports_reasoning_effort_low") is True for r in records.values()),
            "models": records}


def pinned_deepseek(path, original):
    items = json.loads(old.checked_bytes(path, REFERENCE_SHA))["rows"]
    if len(items) != old.TASK_CAP:
        raise ValueError("Historical DeepSeek panel size differs")
    index = {}
    for target, row in zip(original, items, strict=True):
        pair = (target.task["id"], target.task["domain"], target.key, target.base, target.glm)
        if pair != tuple(row[k] for k in ("id", "domain", "cache_key", "base", "glm")):
            raise ValueError("Historical DeepSeek row is out of alignment")
        index[row["id"]] = row["deepseek"]
    if sum(valid(r) for r in index.values()) != 77:
        raise ValueError("Historical DeepSeek coverage changed")
    return index


def valid(result):
    return result is not None and result.get("correct") in (0, 1)


def tokens(record):
    return record.get("completion_tokens", (record.get("usage") or {}).get("completion_tokens"))


def arm_stats(rows, arm):
    values = [row[arm] for row in rows]
    return {"n": len(values), "correct": sum(v["correct"] for v in values),
            "accuracy": sum(v["correct"] for v in values) / len(values) if values else None,
            "elapsed_s": old.average([v.get("elapsed_s") for v in values]),
            "completion_tokens": old.average([tokens(v) for v in values])}


def summary(rows, commercial):
    arms = ("Base", "Last-GLM-5.3-flash (low)", "Last-DeepSeek-flash (low)", *commercial)
    experts = arms[1:]
    result = {}
    for scope in ("overall", *old.DOMAINS):
        intended = [row["arms"] for row in rows if scope == "overall" or row["domain"] == scope]
        common = [row for row in intended if all(valid(row[arm]) for arm in arms)]
        per_arm = {arm: arm_stats([row for row in intended if valid(row[arm])], arm) for arm in arms}
        paired = {arm: arm_stats(common, arm) for arm in arms}
        union = sum(any(row[arm]["correct"] for arm in experts) for row in common)
        unique = {arm: sum(row[arm]["correct"] and not any(row[other]["correct"] for other in experts if other != arm)
                           for row in common) for arm in experts}
        pairs = []
        for left, right in combinations(arms, 2):
            subset = [row for row in intended if valid(row[left]) and valid(row[right])]
            counts = {(a, b): 0 for a in (0, 1) for b in (0, 1)}
            for row in subset:
                counts[row[left]["correct"], row[right]["correct"]] += 1
            pairs.append({"left": left, "right": right, "paired_n": len(subset), "both_correct": counts[1, 1],
                          "left_only": counts[1, 0], "right_only": counts[0, 1], "both_wrong": counts[0, 0],
                          "union_correct": len(subset) - counts[0, 0]})
        result[scope] = {"intended_n": len(intended), "common_n": len(common), "available_per_arm": per_arm,
                         "common_per_arm": paired, "common_expert_union": union, "common_expert_unique": unique,
                         "common_expert_union_accuracy": union / len(common) if common else None,
                         "pairwise": pairs}
    return result


def receipt_rows(path, original, model, gateway_sha):
    receipt = json.loads(private_file(path).read_bytes())
    if (receipt["protocol"] != PROTOCOL or receipt["sample_sha256"] != old.SAMPLE_SHA or receipt["model"] != model
            or receipt["gateway_sha256"] != gateway_sha or len(receipt["rows"]) != len(original)):
        raise ValueError("Previous commercial pilot belongs to a different frozen panel")
    expected = transform_targets(original, model, receipt["reasoning_mode"], gateway_sha)
    if (receipt["request_keys_sha256"] != old.digest(old.canonical([t.key for t in expected]))
            or not 0 <= receipt["http_attempts"] <= old.HTTP_CAP):
        raise ValueError("Previous commercial pilot has an unexpected request or budget contract")
    results = {}
    for target, row in zip(expected, receipt["rows"], strict=True):
        if (target.task["id"], target.task["domain"], target.key) != (row["id"], row["domain"], row["cache_key"]):
            raise ValueError("Previous commercial pilot row is out of alignment")
        results[row["id"]] = row["result"]
    return results


def gateway_client(key_file):
    secret = key_file.read_text().strip()
    if not secret or any(c.isspace() for c in secret):
        raise ValueError("Missing or malformed gateway credential")
    client = httpx.Client(headers={"Authorization": "Bearer " + secret}, trust_env=False,
                          follow_redirects=False, timeout=httpx.Timeout(300., connect=10.),
                          transport=httpx.HTTPTransport(retries=0))
    return client, old.ReplyDecoder(secret)


def pilot(args, root, url, gateway_sha, key_file):
    old.checked_bytes(args.score, old.SCORE_SHA)
    original = old.read_train_targets(args.source, args.formal, gateway_sha)
    targets = transform_targets(original, args.model, args.reasoning_mode, gateway_sha)
    previous = pinned_deepseek(args.deepseek_results, original)
    pilots = child(root, "pilot")
    out = child(pilots, args.model)
    validate_phase(out, PILOT_DB)
    keys = [t.key for t in targets]
    sys.path.insert(0, str(args.score.resolve().parent))
    with exclusive(out):
        cache = old.ProbeCache(out / PILOT_DB, keys)
        client, decoder = gateway_client(key_file)
        start = time.monotonic()
        with client, ThreadPoolExecutor(max_workers=old.CONCURRENCY) as pool:
            probe = old.Probe(cache, lambda payload: client.post(url + "/chat/completions", json=payload),
                              lambda task, text: old.grade_with_original(args.score, task, text), decoder)
            outcomes = list(pool.map(probe.run, targets))
        rows = []
        for target, (reply, hit, issue) in zip(targets, outcomes, strict=True):
            filtered = ({k: v for k, v in reply.items() if k not in ("text", "reasoning_content")}
                        if reply is not None else None)
            rows.append({"id": target.task["id"], "domain": target.task["domain"], "cache_key": target.key,
                         "cached": hit, "issue": issue, "result": filtered})
        receipt = {"protocol": PROTOCOL, "model": args.model, "reasoning_mode": args.reasoning_mode,
                   "split": "graft_train", "seed": old.SEED, "sample_sha256": old.SAMPLE_SHA,
                   "request_keys_sha256": old.digest(old.canonical(keys)), "gateway_sha256": gateway_sha,
                   "parallel_limit": old.CONCURRENCY, "train_sha256": old.TRAIN_SHA, "score_sha256": old.SCORE_SHA,
                   "wall_clock_s": time.monotonic() - start, **cache.audit(), "rows": rows}
        old.write(out / "results.json", receipt)
    with exclusive(pilots, "comparison.lock"):
        collected = {}
        for model in MODELS:
            candidate = pilots / model
            if candidate.is_symlink():
                raise ValueError("Pilot comparison cannot inherit symlinked results")
            path = private_file(candidate / "results.json")
            if path.is_file():
                collected[model] = receipt_rows(path, original, model, gateway_sha)
        panel = [{"domain": t.task["domain"], "arms": {
            "Base": t.base, "Last-GLM-5.3-flash (low)": t.glm,
            "Last-DeepSeek-flash (low)": previous[t.task["id"]],
            **{model: values[t.task["id"]] for model, values in collected.items()}}}
                 for t in original]
        comparison = {"protocol": PROTOCOL, "split": "graft_train", "seed": old.SEED,
                      "sample_sha256": old.SAMPLE_SHA, "deepseek_sha256": REFERENCE_SHA,
                      "commercial_models": list(collected), "results": summary(panel, tuple(collected))}
        old.write(private_file(pilots / "comparison.json"), comparison)
    observed = sum(valid(row["result"]) for row in rows)
    print(json.dumps({"model": args.model, "observed_n": observed, "reserved_http_attempts": receipt["http_attempts"]}))
    return 0 if observed == old.TASK_CAP else 2


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    phases = parser.add_mutually_exclusive_group(required=True)
    phases.add_argument("--smoke-models", action="store_true")
    phases.add_argument("--pilot", action="store_true")
    for name in ("gateway", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("source", "formal", "score", "deepseek-results"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--reasoning-mode", choices=("low", "none"))
    args = parser.parse_args()
    pilot_args = (args.source, args.formal, args.score, args.deepseek_results, args.model, args.reasoning_mode)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        parser.error("CUDA_VISIBLE_DEVICES must be set to an empty string.")
    if args.pilot and not all(pilot_args):
        parser.error("--pilot requires source, formal, score, deepseek-results, model and reasoning-mode.")
    if args.smoke_models and any(pilot_args):
        parser.error("--smoke-models only accepts gateway and out.")
    url, gateway_sha, key_file = old.gateway_config(args.gateway)
    protected = [args.gateway.resolve().parent, key_file.resolve().parent]
    if args.pilot:
        protected.extend((args.source.resolve(), args.formal.resolve(),
                          args.score.resolve().parent, args.deepseek_results.resolve().parent))
    root = prepare_root(args.out, protected)
    with exclusive(root, ".commercial-dispatch.lock"):
        if args.pilot:
            return pilot(args, root, url, gateway_sha, key_file)
        directory = child(root, "smoke")
        ledger = SmokeLedger(directory, gateway_sha)
        client, decoder = gateway_client(key_file)
        with client:
            receipt = run_smoke(ledger, lambda payload: client.post(url + "/chat/completions", json=payload), decoder)
        old.write(directory / "results.json", receipt)
    print(json.dumps({k: receipt[k] for k in ("http_attempts_reserved", "successful_completions")}))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as error:
        print(f"Commercial probe failed ({type(error).__name__}).", file=sys.stderr)
        sys.exit(2)
