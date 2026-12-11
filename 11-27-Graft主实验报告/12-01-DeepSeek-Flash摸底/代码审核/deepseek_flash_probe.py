"""Run the fixed four-domain, graft_train-only DeepSeek Flash Last-New probe."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from dataclasses import dataclass
import fcntl
import ipaddress
import json
import os
from pathlib import Path
import random
import re
import sqlite3
import statistics
import sys
from threading import BoundedSemaphore, Event
import time
from urllib.parse import urlsplit

import httpx

from cache_replay import CHECKPOINT, MANIFEST_SHA, SYSTEM, canonical, digest, grade_with_original, write
from fugu_ultra_repro.conductor import parse_workflow, worker_messages


TRAIN_SHA = "6ea13c2f6a979e613a28a336871886ebc0149bdf2e59bfbacb06b33dd0eb0251"
SCORE_SHA = "5af6848052869b198852970f54f1c7af7e12aff972bd75bd8a61dd9c8ca298b3"
API_BASE_SHA = "985a50eb6a36771a5e86ba1372893d71e11ffdb0a4668ecb18109ffc88867c30"
SAMPLE_SHA = "492d9e319350012c57cd2415f8f75524da3a471659ea7166a554a907bf1e0f09"
MODEL = "deepinfer/deepseek-flash"
DOMAINS = ("taco", "musique", "dapo", "logiqa")
SEED = 19
PER_DOMAIN = 20
TASK_CAP = PER_DOMAIN * len(DOMAINS)
HTTP_CAP = 96
CONCURRENCY = 4
TRANSIENT = frozenset((429, 502, 503, 504))
RETRY_DELAYS = (5, 15, 30, 60)
PROTOCOL = "deepseek-flash-low-step2-last-v1"
DB_NAME = "deepseek_flash_cache.sqlite"


@dataclass(frozen=True)
class Target:
    task: dict
    step_index: int
    payload: dict
    key: str
    base: dict
    glm: dict


def checked_bytes(path, expected):
    data = path.read_bytes()
    if digest(data) != expected:
        raise ValueError(f"SHA-256 mismatch for {path.name}")
    return data


def request_payload(domain, messages):
    if domain not in DOMAINS:
        raise ValueError("Unsupported domain")
    return {"model": MODEL, "messages": messages, "temperature": .2,
            "max_tokens": 6144 if domain == "taco" else 4096, "reasoning_effort": "low"}


def cache_key(task, step_index, payload, gateway_sha):
    return digest(canonical([PROTOCOL, task["id"], "Last-New", step_index,
                             gateway_sha, SCORE_SHA, digest(canonical(task)), payload]))


def metric_from_old(arm):
    reply = arm["answers"][-1]
    tokens = (reply["usage"] or {}).get("completion_tokens")
    return {"correct": arm["correct"], "finish_reason": reply["finish"], "completion_tokens": tokens,
            "elapsed_s": reply.get("elapsed_s"), "http_status": None,
            "error_code": str(reply["guard"]) if reply.get("terminal") == "provider_refusal" else None}


def read_train_targets(source, formal, gateway_sha):
    """Use explicitly named train inputs and open plans only after sampling."""
    labeled = json.loads(checked_bytes(source / "graft_train.json", TRAIN_SHA))["rows"]
    preflight = formal / "preflight"
    manifest = json.loads(checked_bytes(preflight / "split-audit.json", MANIFEST_SHA))
    train_bytes = checked_bytes(preflight / "graft_train.jsonl", manifest["training_files"]["graft_train"])
    tasks = [json.loads(line) for line in train_bytes.splitlines()]
    ids = [task["id"] for task in tasks]
    if len(ids) != 400 or len(set(ids)) != 400 or ids != [r["id"] for r in labeled]:
        raise ValueError("Frozen train task order or cardinality changed")
    if Counter(t["domain"] for t in tasks) != Counter(dict.fromkeys(DOMAINS, 100)):
        raise ValueError("Expected 100 frozen training tasks in each domain")
    if any((t["domain"], t["question"]) != (r["domain"], r["question"]) for t, r in zip(tasks, labeled)):
        raise ValueError("Frozen task text and signed labels are misaligned")
    pool = {domain: [] for domain in DOMAINS}
    for task, row in zip(tasks, labeled):
        if row["arms"]["Base"]["state"] == "complete":
            pool[task["domain"]].append((task, row))
    rng = random.Random(SEED)
    selected = [pair for domain in DOMAINS for pair in
                rng.sample(sorted(pool[domain], key=lambda item: item[0]["id"]), PER_DOMAIN)]
    rng.shuffle(selected)
    targets = []
    for task, row in selected:
        plan_path = formal / "plans" / "graft_train" / f"{digest(task['id'].encode())}.json"
        plan = json.loads(plan_path.read_bytes())
        base, glm = (row["arms"][name] for name in ("Base", "last-API"))
        steps = parse_workflow(plan["text"], range(3))
        route = [step.worker for step in steps]
        if (not route or not plan["valid"] or plan["id"] != task["id"] or plan["checkpoint"] != CHECKPOINT
                or plan["expanded"] or plan["probs"] != row["probs"] or base["route"] != route
                or glm["route"] != [*route[:-1], 3] or glm["state"] != "complete"
                or len(base["answers"]) != len(steps) or len(glm["answers"]) != len(steps)
                or base["answers"][:-1] != glm["answers"][:-1]
                or any(arm["correct"] not in (0, 1) for arm in (base, glm))):
            raise ValueError("Frozen plan no longer matches paired Base/GLM responses")
        step = steps[-1]
        context = [{"subtask": steps[i].subtask, "answer": base["answers"][i]["text"]} for i in step.access]
        messages = [{"role": "system", "content": SYSTEM[task["domain"]]},
                    *worker_messages(task["question"], step.subtask, context)]
        payload = request_payload(task["domain"], messages)
        historical = glm["answers"][-1]
        if historical["messages"] != messages or historical["budget"] != payload["max_tokens"]:
            raise ValueError("Last-New messages or token ceiling differ from the historical GLM request")
        index = len(steps) - 1
        targets.append(Target(task, index, payload, cache_key(task, index, payload, gateway_sha),
                              metric_from_old(base), metric_from_old(glm)))
    return targets


def gateway_config(path):
    spec = json.loads(path.read_bytes())
    base = spec["base_url"].rstrip("/")
    url = urlsplit(base)
    gateway_sha = digest(base.encode())
    if (gateway_sha != API_BASE_SHA or url.scheme not in ("http", "https") or url.path != "/v1"
            or not url.hostname or any((url.username, url.password, url.query, url.fragment))):
        raise ValueError("Expected the reviewed Graft external gateway")
    if url.scheme == "http" and not ipaddress.ip_address(url.hostname).is_private:
        raise ValueError("Unencrypted gateway address must be private")
    key_path = Path(spec["api_key_file"])
    if not key_path.is_absolute():
        raise ValueError("Credential configuration requires an absolute key file")
    return base, gateway_sha, key_path


class BudgetStop(RuntimeError):
    pass


class ProbeCache:
    """Append-only attempt reservations and content-addressed replies in a new run DB."""
    def __init__(self, path, keys):
        if len(keys) != TASK_CAP or len(set(keys)) != TASK_CAP:
            raise ValueError("The run must have exactly 80 unique request keys")
        self.path = path
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS contract (id INTEGER PRIMARY KEY, spec BLOB NOT NULL);
                CREATE TABLE IF NOT EXISTS attempts (
                    id INTEGER PRIMARY KEY, key TEXT NOT NULL, started REAL NOT NULL,
                    state TEXT NOT NULL, status INTEGER, elapsed REAL, error_code TEXT, retry_of INTEGER);
                CREATE INDEX IF NOT EXISTS attempt_key ON attempts(key);
                CREATE TABLE IF NOT EXISTS replies (key TEXT PRIMARY KEY, payload BLOB NOT NULL);
            """)
            spec = canonical([PROTOCOL, TASK_CAP, HTTP_CAP, list(keys)])
            db.execute("INSERT OR IGNORE INTO contract VALUES (1, ?)", (spec,))
            if db.execute("SELECT spec FROM contract WHERE id=1").fetchone()[0] != spec:
                raise ValueError("The cache belongs to a different frozen panel or HTTP budget")
        self.keys = frozenset(keys)

    @contextmanager
    def connect(self):
        with closing(sqlite3.connect(self.path, timeout=30)) as db, db:
            yield db

    def get(self, key):
        with self.connect() as db:
            value = db.execute("SELECT payload FROM replies WHERE key=?", (key,)).fetchone()
        return json.loads(value[0]) if value else None

    def attempts(self, key):
        with self.connect() as db:
            return db.execute("SELECT state,status FROM attempts WHERE key=? ORDER BY id", (key,)).fetchall()

    def reserve(self, key):
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if key not in self.keys:
                raise BudgetStop("Request outside the frozen 80-task budget")
            if db.execute("SELECT COUNT(*) FROM attempts").fetchone()[0] >= HTTP_CAP:
                raise BudgetStop("HTTP attempt ceiling reached")
            previous = db.execute(
                "SELECT state,status FROM attempts WHERE key=? ORDER BY id", (key,)).fetchall()
            if previous and (previous[-1][0] != "transient" or len(previous) > len(RETRY_DELAYS)):
                raise BudgetStop("This request has no remaining approved retry")
            return db.execute("INSERT INTO attempts (key,started,state,retry_of) VALUES (?,?,?,?)",
                              (key, time.time(), "reserved", previous[-1][1] if previous else None)).lastrowid

    def complete(self, attempt, state, status, elapsed, error_code=None, reply=None):
        with self.connect() as db:
            claim = db.execute("SELECT key,state FROM attempts WHERE id=?", (attempt,)).fetchone()
            if claim is None or claim[1] != "reserved":
                raise RuntimeError("HTTP attempt is not an open reservation")
            db.execute("UPDATE attempts SET state=?, status=?, elapsed=?, error_code=? WHERE id=?",
                       (state, status, elapsed, error_code, attempt))
            if reply is not None:
                db.execute("INSERT INTO replies VALUES (?,?)", (claim[0], canonical(reply)))

    def score(self, key, response, correct):
        with self.connect() as db:
            db.execute("UPDATE replies SET payload=? WHERE key=?", (canonical({**response, "correct": correct}), key))

    def audit(self, keys=None):
        query = "SELECT state,status,retry_of,elapsed,error_code FROM attempts"
        params = tuple(keys) if keys is not None else ()
        if keys is not None:
            query += " WHERE key IN (" + ",".join("?" for _ in params) + ")"
        with self.connect() as db:
            rows = db.execute(query, params).fetchall()
        return {"maximum_http_attempts": HTTP_CAP, "http_attempts": len(rows),
                "attempt_states": dict(Counter(row[0] for row in rows)),
                "http_status": dict(Counter(str(row[1]) if row[1] is not None else "no_http_status" for row in rows)),
                "retry_attempts": sum(row[2] is not None for row in rows),
                "retry_by_previous_http_status": dict(Counter(str(row[2]) for row in rows if row[2] is not None)),
                "error_codes": dict(Counter(row[4] for row in rows if row[4])),
                "http_elapsed_total_s": sum(row[3] or 0. for row in rows)}


class ReplyDecoder:
    """Keep usable reply fields only. Provider error bodies and headers are never stored."""
    def __init__(self, secret):
        self.secret = secret

    def safe_text(self, value):
        if not isinstance(value, str):
            return ""
        if self.secret:
            value = value.replace(self.secret, "[redacted]")
        return re.sub(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]+|\bsk-[A-Za-z0-9_-]{8,}",
                      "[redacted]", value)

    def safe_label(self, value):
        safe = self.safe_text(str(value)) if type(value) in (int, str) else ""
        return safe if re.fullmatch(r"[a-zA-Z0-9_./:-]{1,120}", safe) else None

    def usage(self, usage):
        if not isinstance(usage, dict):
            return None
        out = {k: usage[k] for k in ("prompt_tokens", "completion_tokens", "total_tokens")
               if type(usage.get(k)) is int and usage[k] >= 0}
        details = usage.get("completion_tokens_details")
        if isinstance(details, dict) and type(details.get("reasoning_tokens")) is int:
            out["completion_tokens_details"] = {"reasoning_tokens": details["reasoning_tokens"]}
        return out or None

    def completion(self, body, key, elapsed):
        choice = body["choices"][0]
        msg = choice["message"]
        if not isinstance(msg, dict) or any(msg.get(k) is not None and not isinstance(msg[k], str)
                                           for k in ("content", "reasoning_content", "reasoning")):
            raise ValueError("Unexpected message shape")
        text = self.safe_text(msg.get("content"))
        reasoning = self.safe_text(msg.get("reasoning_content") or msg.get("reasoning"))
        return {"cache_key": key, "text": text, "reasoning_content": reasoning,
                "reasoning_only": not text.strip() and bool(reasoning.strip()),
                "usage": self.usage(body.get("usage")), "elapsed_s": elapsed,
                "finish_reason": self.safe_label(choice.get("finish_reason")),
                "model_returned": self.safe_label(body.get("model")), "http_status": 200,
                "error_code": None, "correct": None}

    def error(self, response):
        try:
            error = response.json()["error"]
        except (ValueError, TypeError, KeyError):
            return None, False
        if not isinstance(error, dict):
            return None, False
        code = self.safe_label(error.get("code")) or self.safe_label(error.get("type"))
        raw = " ".join(str(error.get(name, "")) for name in ("code", "type", "message"))
        refusal = bool(code == "1301" or re.search(
            r"content[ _-]?filter|content[ _-]?policy|content[ _-]?moderation|data_inspection_failed|"
            r"moderation[ _-]?blocked|content[ _-]?safety|responsibleaipolicyviolation|safety[ _-]?violation|"
            r"sensitive[ _-]?(content|word)|内容审核|内容安全", raw, flags=re.I))
        return code, refusal


class Probe:
    def __init__(self, cache, send, grader, decoder, *, wait=None):
        self.cache, self.send, self.grader, self.decoder = cache, send, grader, decoder
        self.halt = Event()
        self.gate = BoundedSemaphore(CONCURRENCY)
        self.wait = wait or self.halt.wait

    def generate(self, target):
        key = target.key
        while not self.halt.is_set():
            prior = self.cache.attempts(key)
            if prior:
                state, _ = prior[-1]
                if state != "transient" or len(prior) > len(RETRY_DELAYS):
                    return None
                if self.wait(RETRY_DELAYS[len(prior) - 1]):
                    return None
            with self.gate:
                if self.halt.is_set():
                    return None
                try:
                    claim = self.cache.reserve(key)
                except BudgetStop:
                    self.halt.set()
                    return None
                started = time.monotonic()
                try:
                    response = self.send(target.payload)
                except httpx.HTTPError:
                    self.cache.complete(claim, "transport_error", None, time.monotonic() - started, "transport_error")
                    return None
                elapsed = time.monotonic() - started

            status = response.status_code
            if status == 200:
                try:
                    reply = self.decoder.completion(response.json(), key, elapsed)
                except (ValueError, TypeError, IndexError, KeyError, AttributeError):
                    self.cache.complete(claim, "malformed_reply", status, elapsed, "malformed_reply")
                    return None
                self.cache.complete(claim, "completed", status, elapsed, reply=reply)
                return reply
            code, moderated = self.decoder.error(response)
            if status == 400 and moderated:
                reply = {"cache_key": key, "text": "", "reasoning_content": "", "reasoning_only": False,
                         "usage": None, "elapsed_s": elapsed, "finish_reason": "content_filter",
                         "model_returned": None, "http_status": status, "error_code": code, "correct": 0}
                self.cache.complete(claim, "content_filter", status, elapsed, code, reply)
                return reply
            if status in TRANSIENT:
                self.cache.complete(claim, "transient", status, elapsed, code)
                continue
            self.cache.complete(claim, "http_error", status, elapsed, code)
            if status in (400, 401, 403, 404, 422):
                self.halt.set()
            return None
        return None

    def run(self, target):
        cached = self.cache.get(target.key)
        reply = cached if cached is not None else self.generate(target)
        if reply is not None and reply["correct"] is None:
            try:
                correct = self.grader(target.task, reply["text"]) if reply["text"].strip() else 0
                if correct not in (0, 1):
                    raise ValueError("Invalid binary grade")
                reply = {**reply, "correct": int(correct)}
                self.cache.score(target.key, reply, int(correct))
            except Exception:
                return None, cached is not None, "grade_error"
        return reply, cached is not None, None if reply is not None else "missing_reply"


def average(values):
    nums = [v for v in values if isinstance(v, (float, int))]
    return {"mean": statistics.fmean(nums) if nums else None, "observed_n": len(nums)}


def summaries(rows):
    out = {}
    for scope in ("overall", *DOMAINS):
        intended = [r for r in rows if scope == "overall" or r["domain"] == scope]
        paired = [r for r in intended if r["deepseek"] is not None and r["deepseek"]["correct"] in (0, 1)]
        stats = {}
        for arm in ("base", "glm", "deepseek"):
            values = [row[arm] for row in paired]
            tokens = [(v["usage"] or {}).get("completion_tokens") if arm == "deepseek"
                      else v["completion_tokens"] for v in values]
            stats[arm] = {"correct": sum(v["correct"] for v in values),
                          "accuracy": statistics.fmean(v["correct"] for v in values) if values else None,
                          "rescues": sum(not r["base"]["correct"] and r[arm]["correct"] for r in paired),
                          "harms": sum(r["base"]["correct"] and not r[arm]["correct"] for r in paired),
                          "elapsed_s": average([v["elapsed_s"] for v in values]),
                          "completion_tokens": average(tokens),
                          "finish_reason": dict(Counter(v["finish_reason"] or "unknown" for v in values)),
                          "reasoning_only": sum(bool(v.get("reasoning_only")) for v in values),
                          "errors": sum(bool(v["error_code"]) or v["http_status"] == 400 for v in values)}
        union = Counter((r["glm"]["correct"], r["deepseek"]["correct"]) for r in paired)
        out[scope] = {"intended_n": len(intended), "paired_n": len(paired), "arms": stats,
                      "glm_deepseek_union": sum(count for labels, count in union.items() if any(labels)),
                      "glm_only": union[1, 0], "deepseek_only": union[0, 1], "both_correct": union[1, 1],
                      "deepseek_model_returned": dict(Counter(r["deepseek"].get("model_returned") or "unknown"
                                                              for r in paired))}
    return out


def safe_destination(out, sources):
    out = out.resolve()
    if any(root == out or root in out.parents for root in sources):
        raise ValueError("Probe output must be independent of the original experiment and configs")
    out.mkdir(parents=True, exist_ok=True)
    for name in (DB_NAME, DB_NAME + "-wal", DB_NAME + "-shm", "exclusive.lock", "results.json"):
        file = out / name
        if file.is_symlink() or (file.exists() and (not file.is_file() or file.stat().st_nlink != 1)):
            raise ValueError("Existing probe artifact is not a private regular file")
    return out


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "formal", "score", "gateway"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--out", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--audit-only", action="store_true")
    mode.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        parser.error("CUDA_VISIBLE_DEVICES must be empty")
    if args.execute and args.out is None:
        parser.error("--out is required to execute")
    checked_bytes(args.score, SCORE_SHA)
    base_url, gateway_sha, key_path = gateway_config(args.gateway)
    targets = read_train_targets(args.source, args.formal, gateway_sha)
    keys = [target.key for target in targets]
    if digest(canonical(keys)) != SAMPLE_SHA:
        raise ValueError("Selected request hashes no longer match the reviewed panel")
    audit = {"seed": SEED, "split": "graft_train", "route": "Last-New",
             "domains": dict(Counter(t.task["domain"] for t in targets)), "sample_sha256": SAMPLE_SHA,
             "train_sha256": TRAIN_SHA, "split_manifest_sha256": MANIFEST_SHA, "score_sha256": SCORE_SHA,
             "gateway_sha256": gateway_sha, "model": MODEL, "http_budget": HTTP_CAP, "concurrency": CONCURRENCY}
    if args.audit_only:
        print(json.dumps(audit))
        return 0
    out = safe_destination(args.out, (args.source.resolve(), args.formal.resolve(),
                                      args.score.resolve().parent, args.gateway.resolve().parent,
                                      key_path.resolve().parent))
    sys.path.insert(0, str(args.score.resolve().parent))
    with (out / "exclusive.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cache = ProbeCache(out / DB_NAME, keys)
        secret = key_path.read_text().strip()
        if not secret or any(char.isspace() for char in secret):
            raise ValueError("External gateway credential is missing or malformed")
        started = time.monotonic()
        with httpx.Client(headers={"Authorization": "Bearer " + secret},
                          trust_env=False, follow_redirects=False,
                          timeout=httpx.Timeout(300., connect=10.), transport=httpx.HTTPTransport(retries=0)) as client:
            probe = Probe(cache, lambda payload: client.post(base_url + "/chat/completions", json=payload),
                          lambda task, text: grade_with_original(args.score, task, text), ReplyDecoder(secret))
            with ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
                outcomes = list(pool.map(probe.run, targets))
        rows = []
        for target, (reply, hit, issue) in zip(targets, outcomes):
            public = ({k: v for k, v in reply.items() if k not in ("text", "reasoning_content")}
                      if reply is not None else None)
            rows.append({"id": target.task["id"], "domain": target.task["domain"],
                         "cache_key": target.key, "cache_hit": hit, "issue": issue,
                         "base": target.base, "glm": target.glm, "deepseek": public})
        summary = summaries(rows)
        for domain in DOMAINS:
            summary[domain]["transport"] = cache.audit(row["cache_key"] for row in rows if row["domain"] == domain)
        receipt = {**audit, **cache.audit(), "cache_hits": sum(row["cache_hit"] for row in rows),
                   "wall_clock_s": time.monotonic() - started,
                   "issues": dict(Counter(row["issue"] for row in rows if row["issue"])),
                   "results": summary, "rows": rows}
        write(out / "results.json", receipt)
        print(json.dumps({"paired_n": summary["overall"]["paired_n"],
                          "http_attempts": receipt["http_attempts"], "cache_hits": receipt["cache_hits"]}))
    return 0 if summary["overall"]["paired_n"] == TASK_CAP else 2


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as error:
        # Keep credential-bearing request objects and provider bodies out of traceback output.
        print(f"Probe failed ({type(error).__name__}).", file=sys.stderr)
        sys.exit(2)
