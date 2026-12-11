"""Run the fixed 30-question preflight on the explicitly assigned four-H200 node."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

import httpx

from fugu_ultra_repro import math_training
from fugu_ultra_repro.conductor import execute, parse_workflow, worker_messages
from fugu_ultra_repro.math_training import FORMAT, planner_prompt
from fugu_ultra_repro.workflow import InvalidWorkflow
from gpu_holders import (MAX_COLD_START_S, Lease, cards, install_signal_handlers,
                         register_gpu_process, unregister_gpu_process)
from phase_gate import signed


DOMAINS = ("math", "mmlu", "rlpr")
CAPS = {"math": 2048, "mmlu": 1024, "rlpr": 2048}
INSTRUCTIONS = {
    "math": FORMAT,
    "mmlu": "When giving the final answer, put only its option letter inside <answer>...</answer>.",
    "rlpr": "When giving the final answer, put a concise answer inside <answer>...</answer>.",
}


@dataclass(frozen=True)
class Model:
    name: str
    path: str
    devices: tuple
    thinking_option: bool = False


def read_probe(path):
    data = json.loads(path.read_bytes())
    rows = data["rows"]
    if (data["purpose"] != "development-only" or Counter(row["domain"] for row in rows)
        != dict.fromkeys(DOMAINS, 10) or len({row["id"] for row in rows}) != 30
        or len({row["question_sha256"] for row in rows}) != 30):
        raise ValueError("Expected exactly 30 distinct, pre-reserved development questions")
    return rows


class Service:
    def __init__(self, model, python, devices, sockets, logs, *, startup_timeout=MAX_COLD_START_S):
        self.model = model
        self.socket = sockets / (model.name + ".sock")
        self.logfile = logs / (model.name + ".log")
        self.env = {**os.environ, "CUDA_VISIBLE_DEVICES": ",".join(devices[i] for i in model.devices),
                    "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "VLLM_NO_USAGE_STATS": "1",
                    "DO_NOT_TRACK": "1", "TOKENIZERS_PARALLELISM": "false"}
        self.python = python
        self.capture_logprobs = False
        if not 0 < startup_timeout <= MAX_COLD_START_S:
            raise ValueError("vLLM cold startup is capped at 600 seconds")
        self.startup_timeout = startup_timeout

    def __enter__(self):
        self.started = time.monotonic()
        command = [
            self.python, "-m", "vllm.entrypoints.openai.api_server", "--uds", str(self.socket),
            "--model", self.model.path, "--served-model-name", self.model.name,
            "--tensor-parallel-size", str(len(self.model.devices)), "--gpu-memory-utilization", "0.85",
            "--max-model-len", "12288", "--max-num-seqs", "8", "--enforce-eager", "--disable-log-requests",
            "--generation-config", "vllm",
        ]
        with self.logfile.open("x") as log:
            self.proc = subprocess.Popen(command, env=self.env, stdout=log, stderr=subprocess.STDOUT,
                                         start_new_session=True)
        register_gpu_process(self.proc.pid, group=True)
        self.client = httpx.Client(transport=httpx.HTTPTransport(uds=str(self.socket)),
                                   base_url="http://localhost", trust_env=False, timeout=240.)
        return self

    def ready(self):
        deadline = self.started + self.startup_timeout
        while time.monotonic() < deadline and self.proc.poll() is None:
            if self.socket.exists():
                try:
                    response = self.client.get("/v1/models", timeout=5)
                    response.raise_for_status()
                    if self.model.name in {m["id"] for m in response.json()["data"]}:
                        self.startup_s = time.monotonic() - self.started
                        return
                except httpx.HTTPError:
                    pass
            time.sleep(3)
        raise RuntimeError(f"Local service failed to start: {self.model.name} ({self.logfile})")

    def complete(self, messages, cap):
        params = dict(model=self.model.name, messages=messages, max_tokens=cap, temperature=0.)
        if self.model.thinking_option:
            params["chat_template_kwargs"] = {"enable_thinking": False}
        if self.capture_logprobs:
            params.update(logprobs=True, top_logprobs=5)
        start = time.monotonic()
        response = self.client.post("/v1/chat/completions", json=params)
        response.raise_for_status()
        reply = response.json()
        choice = reply["choices"][0]
        record = dict(text=choice["message"].get("content") or "", finish=choice["finish_reason"],
                    completion_tokens=reply["usage"]["completion_tokens"], prompt_tokens=reply["usage"]["prompt_tokens"],
                    elapsed_s=time.monotonic() - start)
        if self.capture_logprobs:
            scores = [item["logprob"] for item in (choice.get("logprobs") or {}).get("content") or []]
            record["tier2"] = {"available": bool(scores), "mean_logprob": sum(scores) / len(scores) if scores else 0.,
                               "min_logprob": min(scores) if scores else 0.,
                               "low_prob_frac": sum(p < -2.302585 for p in scores) / len(scores) if scores else 0.}
        return record

    def __exit__(self, *_):
        self.client.close()
        try:
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                return
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL)
                self.proc.wait()
        finally:
            unregister_gpu_process(self.proc.pid)


def work(service, row, subtask, context):
    payload = [{"role": "system", "content": INSTRUCTIONS[row["domain"]]}]
    payload.extend(worker_messages(row["question"], subtask, context))
    return service.complete(payload, CAPS[row["domain"]])


def grade(row, answer):
    if row.get("grade_usable") is False:
        return {"correct": None}
    program = ("import json,sys; from fugu_ultra_repro.mixed_scoring import grade_task; "
               "data=json.load(sys.stdin);print(json.dumps(grade_task(data['answer'],data['task'])))")
    result = subprocess.run(
        [sys.executable, "-c", program], input=json.dumps({"task": row, "answer": answer}), text=True,
        capture_output=True, timeout=50, check=False,
    )
    if result.returncode:
        raise RuntimeError(f"Original grader failed for {row['id']}: {result.stderr.splitlines()[-1:]}")
    return json.loads(result.stdout.splitlines()[-1])


def base_rollout(row, prompt, planner, workers):
    plan = planner.complete([{"role": "user", "content": prompt}], 1024)
    try:
        steps = parse_workflow(plan["text"], range(3), max_steps=5)
    except InvalidWorkflow:
        return {"id": row["id"], "domain": row["domain"], "k": 0, "plan": plan, "correct": False}
    calls = []

    def reply(i, subtask, context):
        result = work(workers[i], row, subtask, context)
        calls.append({"role": i, **{k: v for k, v in result.items() if k != "text"}})
        return result["text"]

    methods = {i: (lambda _question, step, context, i=i: reply(i, step, context)) for i in range(3)}
    answer, trace = execute(steps, row["question"], methods)
    result = grade(row, answer)
    last = trace[-1]
    return {"id": row["id"], "domain": row["domain"], "k": len(steps), "plan": plan,
            "correct": result["correct"], "terminal_context": last["context"],
            "terminal_subtask": last["subtask"], "terminal_worker": last["worker"],
            "terminal_answer": answer, "calls": calls}


def expert_rollout(row, base, service):
    def solve(task, context):
        result = work(service, row, task, context)
        return {**result, "correct": grade(row, result["text"])["correct"]}

    direct = solve("Solve the original question.", [])
    final = solve(base["terminal_subtask"], base["terminal_context"]) if base["k"] else None
    return {"id": row["id"], "domain": row["domain"], "direct": direct, "last": final,
            "base_correct": base["correct"]}


def statistics(values, duration):
    calls = [answer for row in values for answer in (row["direct"], row["last"]) if answer]
    return {
        "wall_seconds": duration,
        "output_tokens_per_wall_second": sum(r["completion_tokens"] for r in calls) / duration,
        "by_domain": {
            name: {
                "direct": sum(r["direct"]["correct"] is True for r in values if r["domain"] == name),
                "direct_n": sum(r["domain"] == name and r["direct"]["correct"] is not None for r in values),
                "last": sum(r["last"]["correct"] is True for r in values if r["domain"] == name and r["last"]),
                "last_n": sum(r["last"]["correct"] is not None for r in values if r["domain"] == name and r["last"]),
                "last_wins": sum(r["last"]["correct"] is True and r["base_correct"] is False
                                 for r in values if r["domain"] == name and r["last"]),
                "last_harms": sum(r["base_correct"] is True and r["last"]["correct"] is False
                                  for r in values if r["domain"] == name and r["last"]),
                "mean_direct_tokens": sum(r["direct"]["completion_tokens"] for r in values if r["domain"] == name)
                / sum(r["domain"] == name for r in values),
            } for name in DOMAINS
        },
    }


def save(path, data):
    with path.open("x", encoding="utf-8") as output:
        json.dump(data, output, ensure_ascii=False, indent=2)
        output.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--vllm-python", required=True)
    parser.add_argument("--references", required=True, type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reuse-base", type=Path)
    parser.add_argument("--reuse-base-sha256")
    parser.add_argument("--only-model")
    parser.add_argument("--startup-timeout-s", type=int, default=MAX_COLD_START_S)
    args = parser.parse_args()
    if not 0 < args.startup_timeout_s <= MAX_COLD_START_S:
        parser.error("vLLM cold startup is capped at 600 seconds")
    rows = read_probe(args.probe)
    math_training.REFERENCE = args.references.resolve(strict=True)
    prompts = [planner_prompt(row["question"]) for row in rows]
    if any(not text or "{few-shot examples}" in text for text in prompts):
        raise ValueError("Original Conductor Figure 13 prompt package is incomplete")
    for row in rows:
        if row["domain"] == "math":
            try:
                grade(row, row["answer"])
            except RuntimeError as error:
                if "Reference answer cannot be parsed" not in str(error):
                    raise
                row["grade_usable"] = False
                print(f"Ungradable original gold: {row['id']}", flush=True)
    models = json.loads(args.models.read_bytes())
    planner = Model(**models["planner"])
    old = [Model(**item) for item in models["old"]]
    candidates = [Model(**item) for item in models["candidates"]]
    if len(old) != 3 or len(candidates) != 3:
        raise ValueError("Expected three original workers and three candidates")
    if args.only_model:
        candidates = [model for model in candidates if model.name == args.only_model]
        if not candidates or not args.reuse_base:
            raise ValueError("A single-candidate retry requires the same committed Base traces")
    cards()
    args.out.mkdir(mode=0o700)
    result = {}
    with tempfile.TemporaryDirectory(prefix="icml-r3-dev-") as temp:
        def server(model, devices):
            return Service(model, args.vllm_python, devices, Path(temp), args.out,
                           startup_timeout=args.startup_timeout_s)

        if args.reuse_base is not None:
            base = signed(args.reuse_base, args.reuse_base_sha256)
            if [(r["id"], r["domain"]) for r in base] != [(r["id"], r["domain"]) for r in rows]:
                raise ValueError("Saved Base does not match the fixed development probe")
            elapsed, startup = None, {}
        else:
            with Lease(range(4), args.out, "base") as devices:
                with ExitStack() as stack, ThreadPoolExecutor(max_workers=4) as pool:
                    plan_server = stack.enter_context(server(planner, devices))
                    workers = [stack.enter_context(server(model, devices)) for model in old]
                    list(pool.map(Service.ready, [plan_server, *workers]))
                    start = time.monotonic()
                    base = list(pool.map(lambda pair: base_rollout(*pair, plan_server, workers), zip(rows, prompts)))
                    elapsed = time.monotonic() - start
            startup = {s.model.name: s.startup_s for s in [plan_server, *workers]}
            save(args.out / "base.json", base)
        result["base"] = {
            "wall_seconds": elapsed,
            "k": dict(sorted(Counter(row["k"] for row in base).items())),
            "startup_seconds": startup,
            "base_reused": args.reuse_base is not None,
            "base_sha256": args.reuse_base_sha256,
            "by_domain": {name: {"correct": sum(row["correct"] is True for row in base if row["domain"] == name),
                                 "n": sum(row["correct"] is not None for row in base if row["domain"] == name)}
                          for name in DOMAINS},
        }
        print("Base development probe complete", flush=True)
        for model in candidates:
            with Lease(model.devices, args.out, model.name) as devices:
                try:
                    with server(model, devices) as service, ThreadPoolExecutor(max_workers=4) as pool:
                        service.ready()
                        start = time.monotonic()
                        values = list(pool.map(lambda pair: expert_rollout(*pair, service), zip(rows, base)))
                        result[model.name] = {**statistics(values, time.monotonic() - start),
                                              "startup_seconds": service.startup_s}
                    save(args.out / f"{model.name}.json", values)
                    print(f"{model.name} development probe complete", flush=True)
                except (httpx.HTTPError, RuntimeError) as error:
                    result[model.name] = {"error": str(error), "service_log": f"{model.name}.log"}
                    print(f"{model.name} development probe failed", flush=True)
    result["holders_after_probe"] = cards()
    save(args.out / "development-summary.json", result)
    if any("error" in item for item in result.values()):
        raise SystemExit(2)


if __name__ == "__main__":
    install_signal_handlers()
    main()
