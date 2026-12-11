"""Collect one-token verification from the three frozen loopback workers."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass
import fcntl
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import sqlite3
import sys
import time

import httpx

from cache_replay import MODELS, canonical, digest, write
from run_v21 import EXPECTED, signed_split
from telemetry import TOKENIZERS, install_network_guard, tokenizer

SPLITS = {"graft_train": 400, "graft_val": 200, "blind": 385}
ROLES = (0, 1, 2)
PROTOCOL = "graft-v3-yes-no-top20-v2"
CONTEXT_MARGIN = 128
OMISSION = "\n[... omitted middle of question ...]\n"
PROMPT = (
    "Decide if the proposed answer correctly answers the question. "
    "Respond with exactly one word, Yes or No.\n"
    "Question: {question}\nProposed answer: {answer}\nVerdict:"
)
KEY_FILE = Path("/mnt/shared-storage-user/solution/tangjia/services/h-vllm-0930/api_key")


def load_panel(source):
    rows, features = [], {}
    for name, count in SPLITS.items():
        cohort, telemetry, _ = signed_split(source, name, count)
        rows.extend(cohort)
        for tier, values in telemetry.items():
            features.setdefault(tier, {}).update(values)
    if len({r["id"] for r in rows}) != 985 or len({" ".join(r["question"].split()) for r in rows}) != 985:
        raise ValueError("Historical panel lacks 985 distinct questions")
    return rows, features


def eligible(row):
    return row["arms"]["Base"]["state"] == "complete"


def make_query(row, role, *, question=None):
    base = row["arms"]["Base"]
    if not eligible(row) or role not in ROLES or base["route"][-1] not in ROLES:
        raise ValueError("Verification requires a complete local Base answer and a frozen worker")
    user = PROMPT.format(question=row["question"] if question is None else question,
                         answer=base["answers"][-1]["text"])
    payload = dict(model=MODELS[role], messages=[dict(role="user", content=user)], temperature=0.0,
                   max_tokens=1, logprobs=True, top_logprobs=20)
    if role == 2:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    return digest(canonical([PROTOCOL, payload])), payload


@lru_cache
def context_tokenizer(role):
    if role != 0:
        return tokenizer(role)
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(TOKENIZERS[role], local_files_only=True, trust_remote_code=False,
                                         fix_mistral_regex=True)


def prompt_length(role, payload):
    tokens = context_tokenizer(role).apply_chat_template(
        payload["messages"], tokenize=True, add_generation_prompt=True,
        **payload.get("chat_template_kwargs", {}))
    return len(tokens["input_ids"] if hasattr(tokens, "keys") else tokens)


@dataclass(frozen=True)
class Query:
    key: str
    original_key: str
    payload: dict | None
    truncated: bool
    original_tokens: int
    sent_tokens: int | None


def fit_context(row, role, limit, length=prompt_length):
    """Keep the full answer and both ends of the question within the worker limit."""
    original, payload = make_query(row, role)
    initial = length(role, payload)
    budget = limit - 1 - min(CONTEXT_MARGIN, max(2, limit // 32))
    if initial <= budget:
        return Query(original, original, payload, False, initial, initial)
    question = row["question"]

    def candidate(keep):
        head = (keep + 1) // 2
        tail = keep // 2
        shorter = question[:head] + OMISSION + question[-tail:]
        _, request = make_query(row, role, question=shorter)
        return request, length(role, request)

    if len(question) < 3:
        return Query(digest(canonical([original, "unfit", limit])), original, None, False, initial, None)
    best, best_tokens = candidate(2)
    if best_tokens > budget:
        return Query(digest(canonical([original, "unfit", limit])), original, None, False, initial, None)
    lo, hi = 3, len(question) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        request, count = candidate(mid)
        if count <= budget:
            best, best_tokens = request, count
            lo = mid + 1
        else:
            hi = mid - 1
    key = digest(canonical([PROTOCOL, original, best]))
    return Query(key, original, best, True, initial, best_tokens)


def context_limits(listings):
    result = {}
    for role in ROLES:
        card = next((row for row in listings[role]["data"] if row["id"] == MODELS[role]), None)
        limit = card.get("max_model_len") if card else None
        if type(limit) is not int or limit < 128:
            raise ValueError(f"Missing frozen model or context limit for worker {role}")
        result[role] = limit
    return result


def planned_requests(rows, limits):
    identities, requests = {}, {}
    by_role = {role: {"estimated_longest_original_prompt_tokens":0, "estimated_longest_sent_prompt_tokens":0,
                      "truncated":0, "unfit":0, "max_model_len":limits[role]} for role in ROLES}
    max_question = max_answer = 0
    for row in rows:
        if not eligible(row):
            continue
        max_question = max(max_question, len(row["question"]))
        max_answer = max(max_answer, len(row["arms"]["Base"]["answers"][-1]["text"]))
        ids, originals = {}, {}
        for role in ROLES:
            query = fit_context(row, role, limits[role])
            ids[str(role)], originals[str(role)] = query.key, query.original_key
            requests[query.key] = role, query
            stats = by_role[role]
            stats["estimated_longest_original_prompt_tokens"] = max(
                stats["estimated_longest_original_prompt_tokens"], query.original_tokens)
            stats["estimated_longest_sent_prompt_tokens"] = max(
                stats["estimated_longest_sent_prompt_tokens"], query.sent_tokens or 0)
            stats["truncated"] += int(query.truncated)
            stats["unfit"] += int(query.payload is None)
        identities[row["id"]] = {"answering_worker":row["arms"]["Base"]["route"][-1],
                                    "keys":ids, "original_keys":originals}
    return identities, requests, {"by_worker":by_role, "longest_question_chars":max_question,
                                  "longest_answer_chars":max_answer, "logical_plans":len(identities)}


def logsum(values):
    largest = max(values)
    return largest + math.log(sum(math.exp(v-largest) for v in values))


def parse_logprobs(reply, elapsed):
    choices = reply["choices"]
    if len(choices) != 1:
        raise ValueError("Expected one verification choice")
    content = choices[0]["logprobs"]["content"]
    usage = reply["usage"]
    if len(content) != 1 or usage["completion_tokens"] != 1 or type(usage["prompt_tokens"]) is not int:
        raise ValueError("Expected exactly one scored verification token")
    top = content[0]["top_logprobs"]
    if len(top) < 20:
        raise ValueError("Missing requested top-20 distribution")
    values = {}
    for item in top:
        lp = float(item["logprob"])
        if not math.isfinite(lp) or lp > 1e-6:
            raise ValueError("Invalid verification log probability")
        # Identical API entries are counted once. Distinct token forms retain their own mass.
        key = item["token"], tuple(item["bytes"] or ()) if "bytes" in item else ()
        values[key] = max(lp, values.get(key, -math.inf))
    floor = min(values.values())
    groups = {label: [lp for (token, _), lp in values.items() if token.strip().casefold() == label]
              for label in ("yes", "no")}
    yes, no = (logsum(groups[label]) if groups[label] else floor for label in ("yes", "no"))
    prefill = (reply.get("metrics") or {}).get("prefill_time")
    return dict(score=yes-no, yes_logmass=yes, no_logmass=no, yes_seen=bool(groups["yes"]),
                no_seen=bool(groups["no"]), floor_logprob=floor, prompt_tokens=usage["prompt_tokens"],
                elapsed_s=elapsed, prefill_s=(prefill if isinstance(prefill, (float, int)) and
                                              math.isfinite(prefill) and prefill >= 0 else None))


class Cache:
    def __init__(self, path, readonly=False):
        self.path = path
        self.readonly = readonly
        if not readonly:
            with closing(self.connect()) as db, db:
                db.execute("PRAGMA journal_mode=WAL")
                db.execute("CREATE TABLE IF NOT EXISTS responses (key TEXT PRIMARY KEY, payload BLOB NOT NULL)")

    def connect(self):
        if self.readonly:
            return sqlite3.connect(self.path.resolve().as_uri()+"?mode=ro", uri=True, timeout=30)
        return sqlite3.connect(self.path, timeout=30)

    def all(self):
        with closing(self.connect()) as db:
            return {key: json.loads(payload) for key, payload in db.execute("SELECT key,payload FROM responses")}

    def save(self, key, response):
        with closing(self.connect()) as db, db:
            db.execute("INSERT OR IGNORE INTO responses VALUES (?,?)", (key, canonical(response)))


class ContextLimitError(RuntimeError):
    pass


def trusted_local(client, role, resource, method="GET", payload=None):
    if role not in ROLES or (method, resource) not in (("GET", "models"), ("POST", "chat/completions")):
        raise ValueError("Unknown local worker request")
    response = client.request(method, f"http://127.0.0.1:{18101+role}/v1/{resource}", json=payload)
    if response.status_code != 200:
        if response.status_code == 400 and method == "POST":
            try:
                message = str(response.json().get("error", {}).get("message", "")).casefold()
            except (ValueError, AttributeError):
                message = ""
            if any(word in message for word in ("context length", "max_model_len", "longer than the model")):
                raise ContextLimitError(f"Worker {role} rejected a prompt length")
        raise RuntimeError(f"Local worker {role} returned HTTP {response.status_code}")
    return response.json()


def collect(rows, out, client):
    limits = context_limits({role:trusted_local(client, role, "models") for role in ROLES})
    identities, requests, context = planned_requests(rows, limits)
    expected = 980 * len(ROLES)
    if len(identities) != 980 or len(requests) > expected:
        raise ValueError("Outside the reviewed 980-plan collection scope")
    cache = Cache(out / "peer-verify.sqlite")
    existing = cache.all()

    def fetch(item):
        key, (role, query) = item
        metadata = {"worker":role, "protocol":PROTOCOL, "original_key":query.original_key,
                    "truncated":query.truncated, "estimated_prompt_tokens":query.sent_tokens}
        if query.payload is None:
            result = {"context_status":"unfit"}
        else:
            start = time.monotonic()
            try:
                data = trusted_local(client, role, "chat/completions", "POST", query.payload)
            except ContextLimitError:
                result = {"context_status":"server_rejected"}
            else:
                if data.get("model") != MODELS[role]:
                    raise ValueError(f"Unexpected generation model label for worker {role}")
                result = {**parse_logprobs(data, time.monotonic()-start), "context_status":"ok"}
        cache.save(key, {**metadata, **result})

    # Each pool supplies at most two requests to one already running worker.
    with ThreadPoolExecutor(max_workers=3) as per_role:
        def run_worker(role):
            items = [(k, v) for k, v in requests.items() if v[0] == role and k not in existing]
            with ThreadPoolExecutor(max_workers=2) as workers:
                list(workers.map(fetch, items))
        list(per_role.map(run_worker, ROLES))
    final = cache.all()
    if set(requests) - final.keys():
        raise ValueError("Verifier cache is incomplete")
    per_worker = Counter(v["worker"] for k, v in final.items() if k in requests)
    statuses = Counter(v["context_status"] for k,v in final.items() if k in requests)
    write(out / "peer-verify-index.json", dict(protocol=PROTOCOL, expected_logical=expected, rows=identities,
                                               records_by_worker=per_worker, paid_api_requests=0,
                                               context_audit=context, context_status=statuses,
                                               source_sha={f"{name}.json": EXPECTED[f"{name}.json"] for name in SPLITS}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path)
    p.add_argument("--context-limits", type=Path, help="Sanitized GET /models snapshot for offline context audit")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--audit-only", action="store_true")
    mode.add_argument("--execute-local", action="store_true")
    a = p.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        p.error("Use an empty CUDA_VISIBLE_DEVICES for the client")
    os.umask(0o077)
    rows, _ = load_panel(a.source)
    if a.audit_only:
        report = dict(plans=sum(map(eligible, rows)), total=len(rows), protocol=PROTOCOL)
        if a.context_limits:
            cards = json.loads(a.context_limits.read_bytes())
            limits = context_limits({
                role:{"data":[dict(id=cards[str(role)]["model"], max_model_len=cards[str(role)]["max_model_len"])]}
                for role in ROLES})
            report["context"] = planned_requests(rows, limits)[2]
        print(json.dumps(report, indent=2))
        return
    if a.out is None:
        p.error("--out is required for local collection")
    out, source = a.out.resolve(), a.source.resolve()
    if out == source or source in out.parents:
        raise ValueError("Use an independent cache directory")
    out.mkdir(parents=True, exist_ok=True)
    install_network_guard(allow_local=True)
    key = KEY_FILE.read_text().strip()
    with (out / "exclusive.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with httpx.Client(headers={"Authorization": "Bearer "+key}, trust_env=False, follow_redirects=False,
                          transport=httpx.HTTPTransport(retries=0), timeout=120.) as client:
            collect(rows, out, client)


if __name__ == "__main__":
    try:
        main()
    except (httpx.HTTPError, RuntimeError, ValueError, KeyError, OSError) as error:
        print(f"Local verifier collection stopped ({type(error).__name__}).", file=sys.stderr)
        sys.exit(2)
