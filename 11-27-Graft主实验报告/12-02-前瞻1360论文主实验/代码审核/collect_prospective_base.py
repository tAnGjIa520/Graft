"""Freeze Step 2 plans, run only local Base and collect Tier1+2 and peer telemetry."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

from build_prospective_panel import (BLIND, SIZES, canonical, digest, read_manifest, read_split,
                                    require, write)

PROTOCOL = "prospective-local-base-v1"
OPS = Path("/mnt/shared-storage-gpfs2/solution-gpfs02/tangjia/fugu-ultra-repro/operations")
ORIGIN = OPS / "exp1-pure-grpo-base"
CHECKPOINT_PATH = OPS / "p05-lineb-v2-00CD1k41/lineb-v2-2SukcU7w/update/policy-step-60"
COLLECT_HOSTS = frozenset(("15311701-shpwx", "rjob-a675255a49f6ff43-f61eb500bddbbf61-0"))
PLANNER_GPU = "GPU-a18626a4-be9e-480e-e798-b3218256c1e9"
SCORE_PATH = ORIGIN / "smoke-four-domains/score.py"
SCORE_SHA = "5af6848052869b198852970f54f1c7af7e12aff972bd75bd8a61dd9c8ca298b3"


def assert_collect_host():
    require(platform.node() in COLLECT_HOSTS, "Only the reviewed 15311701-shpwx local worker host is allowed")


def read_command(cmd):
    return subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=30).stdout.strip()


def gpu_idle(read=read_command):
    inventory = read(["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"])
    require(PLANNER_GPU in {line.strip() for line in inventory.splitlines()},
            "The reviewed planner GPU UUID is absent on this host")
    device = "--id=" + PLANNER_GPU
    pids = read(["nvidia-smi", device, "--query-compute-apps=pid", "--format=csv,noheader,nounits"])
    memory = read(["nvidia-smi", device, "--query-gpu=memory.used", "--format=csv,noheader,nounits"])
    require(pids in ("", "No running processes found") and memory.isdecimal() and int(memory) <= 128,
            "The reviewed planner GPU must be idle before and after planning")


def bind(root, manifest_sha):
    require(not root.is_symlink(), "Local output cannot be a symlink")
    root.mkdir(parents=True, exist_ok=True)
    path = root / "contract.json"
    expected = {"protocol": PROTOCOL, "manifest_sha256": manifest_sha}
    require(not path.is_symlink(), "Indirect local collection contract")
    if path.exists():
        require(json.loads(path.read_bytes()) == expected, "Local run belongs to another panel")
    else:
        require(not any(root.iterdir()), "Use a new local collection directory")
        write(path, expected)


def scoped(root, split):
    return root / ("sealed" if split == BLIND else "adaptation") / split


def plan_taskfile(folder, *, lock_path, lock_sha, panel, split):
    """Launch the existing planner in a short-lived child that owns the CUDA context."""
    with Path(f"/tmp/prospective-paper-planner-{PLANNER_GPU}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        gpu_idle()
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": PLANNER_GPU,
               "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
        args = [sys.executable, str(Path(__file__).resolve()), "--planner-child", "--panel", str(panel),
                "--run", str(folder), "--split", split]
        if split == BLIND:
            args.extend(("--policy-lock", str(lock_path), "--policy-lock-sha256", lock_sha))
        result = subprocess.run(args, check=False, env=env)
        for _ in range(15):
            try:
                gpu_idle()
                break
            except ValueError:
                time.sleep(1)
        else:
            raise RuntimeError("Planning subprocess exited but the reviewed planner GPU did not return to idle")
        result.check_returncode()


def run_planner_child(root, tasks):
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == PLANNER_GPU,
            "Planner child must see only the reviewed physical GPU UUID")
    gpu_idle()
    from cache_replay import CHECKPOINT
    from planner import generate
    from protocol import checkpoint

    receipt = checkpoint(CHECKPOINT_PATH)
    require(receipt["fingerprint"] == CHECKPOINT, "Step 2 checkpoint changed")
    generate(tasks, CHECKPOINT_PATH, False, root / "plans", CHECKPOINT)


def local_transport(root, split):
    from cache_replay import MODELS, SYSTEM
    from executor import Transport
    from responses import Responses
    from rollout import Workers

    class TimingCache(Responses):
        def request(self, stage, task, idx, payload, paid, invoke, ceiling=None, *, retryable=False):
            require(not paid and not retryable and payload["model"] in MODELS[:3], "Base may only call local workers")

            def timed():
                start = time.monotonic()
                text, finish, usage, guard, terminal = invoke()
                return {"text": text, "finish": finish, "usage": usage, "guard": guard, "terminal": terminal,
                        "elapsed_s": time.monotonic()-start, "messages": payload["messages"],
                        "budget": payload["max_tokens"], "template": payload.get("chat_template_kwargs", {})}

            response = super().request(stage, task, idx, payload, False, timed, ceiling)
            # The reviewed Step 2 transport unwraps item zero from the cache return.
            return (response,)

    class BaseTransport(Transport):
        def __init__(self, cache):
            # Transport.__init__ would attach a paid worker. Share only its already-reviewed local call path.
            Workers.__init__(self, ORIGIN, lambda *_: None, loop_guard=True, taco_max_tokens=6144,
                             diversity_reward=False)
            require(set(self.models) == {0, 1, 2} and tuple(self.models[r] for r in range(3)) == MODELS[:3],
                    "Local worker roster changed")
            require(set(self.max_tokens) == set(SYSTEM) and self.max_tokens["taco"] == 6144
                    and all(self.max_tokens[d] == 4096 for d in SYSTEM if d != "taco"), "Step 2 token budgets changed")
            self.cache = cache
            for client in self.http_clients.values():
                client.event_hooks["response"].append(self.check_local_response)

        def call(self, task, index, role, subtask, context, seed, stage, ceiling=None):
            require(role in (0, 1, 2), "Unexpected role in Base")
            return super().call(task, index, role, subtask, context, seed, stage, ceiling)

    return BaseTransport(TimingCache(root / "base-response-cache", 0, {split: 0}))


def run_base_task(task, plan, split, transport, grader, parse):
    from rollout import WorkerContextOverflow

    route, calls, answers = [], [], []
    terminal = "invalid_plan"
    steps = parse(plan["text"], range(3)) if plan["valid"] else []
    if steps:
        route = [s.worker for s in steps]
        try:
            for k, s in enumerate(steps):
                context = [{"subtask": steps[j].subtask, "answer": answers[j]["text"]} for j in s.access]
                answers.append(transport.call(task, k, s.worker, s.subtask, context, plan["seed"], split))
                calls.append(s.worker)
        except WorkerContextOverflow:
            terminal = "context_overflow"
        else:
            terminal = "complete"
    correct = int(grader(task, answers[-1]["text"])) if terminal == "complete" else 0
    require(correct in (0, 1), "Unexpected grader value")
    return {"id": task["id"], "domain": task["domain"], "question": task["question"], "probs": plan["probs"],
            "plan": {k: plan[k] for k in ("seed", "text", "valid", "prompt_sha")},
            "arms": {"Base": {"state": terminal, "route": route, "calls": calls, "answers": answers, "correct": correct}}}


def collect_peers(rows, root, client):
    import collect_peer_verify as peer
    from cache_replay import MODELS

    limits = peer.context_limits({r:peer.trusted_local(client, r, "models") for r in peer.ROLES})
    identities, requests, audit = peer.planned_requests(rows, limits)
    cache = peer.Cache(root / "peer-verify.sqlite")
    already = cache.all()

    def request(item):
        key, (role, query) = item
        info = {"worker": role, "protocol": peer.PROTOCOL, "original_key": query.original_key,
                "truncated": query.truncated, "estimated_prompt_tokens": query.sent_tokens}
        if query.payload is None:
            receipt = {"context_status": "unfit"}
        else:
            start = time.monotonic()
            try:
                response = peer.trusted_local(client, role, "chat/completions", "POST", query.payload)
            except peer.ContextLimitError:
                receipt = {"context_status": "server_rejected"}
            else:
                require(response.get("model") == MODELS[role], "Unexpected verifier model")
                receipt = {**peer.parse_logprobs(response, time.monotonic()-start), "context_status": "ok"}
        cache.save(key, {**info, **receipt})

    def per_worker(role):
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(request, [item for item in requests.items() if item[1][0] == role and item[0] not in already]))

    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(per_worker, peer.ROLES))
    done = cache.all()
    result = {tid: {role: done[key] for role, key in row["keys"].items()} for tid, row in identities.items()}
    return result, audit


def collect(root, tasks, split, seal):
    from cache_replay import CHECKPOINT, grade_with_original
    from fugu_ultra_repro.conductor import parse_workflow
    from planner import load_plans, seed_for
    import collect_peer_verify as peer
    from telemetry import LocalVllm, cached_feature, install_network_guard, tier1, tier2
    import httpx

    assert_collect_host()
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "Local collection client must have no CUDA devices")
    output = root / "results.json"
    require(not output.is_symlink(), "Indirect local Base result")
    if output.exists():
        data = json.loads(output.read_bytes())
        require((data["protocol"],data["split"],data["manifest_sha256"],data["paid_api_requests"]) ==
                (PROTOCOL,split,seal,0)
                and [item["row"]["id"] for item in data["rows"]] == [task["id"] for task in tasks],
                "Committed Base result belongs to another panel")
        return
    # No arbitrary external destination or paid worker can be attached to this process.
    install_network_guard(allow_local=True)
    require(digest(SCORE_PATH.read_bytes()) == SCORE_SHA, "Original grader signature changed")
    sys.path.insert(0, str(SCORE_PATH.parent))
    plans = load_plans(tasks, root / "plans")
    for plan, task in zip(plans, tasks, strict=True):
        require((plan["id"], plan["expanded"], plan["checkpoint"], plan["seed"]) ==
                (task["id"], False, CHECKPOINT, seed_for(task)), "Frozen plan contract changed")

    transport = local_transport(root, split)
    try:
        state = root / "base-rows"
        state.mkdir(exist_ok=True)

        def one(pair):
            task, plan = pair
            key = digest(canonical([PROTOCOL, seal, task, plan]))
            path = state / f"{key}.json"
            if path.exists():
                return json.loads(path.read_bytes())
            row = run_base_task(task, plan, split, transport,
                                lambda item, text: grade_with_original(SCORE_PATH, item, text), parse_workflow)
            write(path, row)
            return row

        with ThreadPoolExecutor(max_workers=8) as pool:
            rows = list(pool.map(one, zip(tasks, plans, strict=True)))
        require(transport.cache.count() == 0, "Base client must never reserve paid API")
    finally:
        transport.close()

    feature_dir = root / "tier2-cache"
    feature_dir.mkdir(exist_ok=True)
    client = LocalVllm()

    def features(row):
        one = tier1(row)
        if not peer.eligible(row):
            return {"tier1": one, "tier2_state": "invalid_base", "tier1_plus_2": {}}
        record = cached_feature(feature_dir, PROTOCOL, client, row, tier2)
        two = record["features"]
        return {"tier1": one, "tier2_state": record["state"], "tier1_plus_2": {**one, **two, "tier2_available": int(bool(two))}}

    with ThreadPoolExecutor(max_workers=4) as pool:
        values = list(pool.map(features, rows))
    secret = peer.KEY_FILE.read_text().strip()
    require(secret and not any(c.isspace() for c in secret), "Malformed local worker credential")
    with httpx.Client(headers={"Authorization": "Bearer " + secret}, trust_env=False,
                      follow_redirects=False, timeout=180., transport=httpx.HTTPTransport(retries=0)) as client:
        peers, audit = collect_peers(rows, root, client)
    panel = [{"row": row, "features": value, "peers": peers.get(row["id"], {})}
             for row, value in zip(rows, values, strict=True)]
    write(output, {"protocol": PROTOCOL, "manifest_sha256": seal, "split": split,
                   "paid_api_requests": 0, "peer_context_audit": audit, "rows": panel})


def main(argv=None):
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("panel", "run", "policy-lock"):
        parser.add_argument(f"--{key}", type=Path, required=key != "policy-lock")
    parser.add_argument("--split", choices=tuple(SIZES), required=True)
    parser.add_argument("--policy-lock-sha256")
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--plan", action="store_true")
    modes.add_argument("--collect", action="store_true")
    modes.add_argument("--planner-child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    tasks = read_split(args.panel, args.split, lock_path=args.policy_lock, lock_sha=args.policy_lock_sha256)
    _, seal = read_manifest(args.panel)
    if args.planner_child:
        run_planner_child(args.run, tasks)
        return
    require(args.panel.resolve() != args.run.resolve() and args.panel.resolve() not in args.run.resolve().parents,
            "Use a separate local collection root")
    bind(args.run, seal)
    directory = scoped(args.run, args.split)
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (directory / "local.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        a = args
        if a.plan:
            plan_taskfile(directory, lock_path=a.policy_lock, lock_sha=a.policy_lock_sha256, panel=a.panel, split=a.split)
        else:
            collect(directory, tasks, a.split, seal)


if __name__ == "__main__":
    try:
        main()
    except Exception as err:
        # Provider and candidate texts stay inside private caches.
        print(f"Local prospective collection failed ({type(err).__name__}).", file=sys.stderr)
        sys.exit(2)
