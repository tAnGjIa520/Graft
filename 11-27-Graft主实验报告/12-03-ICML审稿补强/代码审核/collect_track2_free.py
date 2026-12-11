"""Execute approved free SFT plans through the old or full local worker pool."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import tempfile

from build_prospective_panel import BLIND, read_manifest, read_split
from cache_replay import SYSTEM, grade_with_original
from collect_prospective_base import SCORE_PATH, SCORE_SHA
from fugu_ultra_repro.conductor import parse_workflow, worker_messages
from fugu_ultra_repro.workflow import InvalidWorkflow
from gpu_holders import Lease, install_signal_handlers
from phase_gate import require_approval, sha, signed
from probe_local_pool import INSTRUCTIONS, Model, Service, grade, save


CAPS = {"taco": 6144, "dapo": 4096, "musique": 4096, "logiqa": 4096,
        "math": 2048, "mmlu": 1024, "rlpr": 2048}


def execute(tasks, plans, models, vllm, output):
    valid, outcomes = {}, {}
    replies = {row["id"]: [] for row in tasks}
    for row in plans:
        try:
            valid[row["id"]] = parse_workflow(row["plan"], range(len(models)), max_steps=5)
        except InvalidWorkflow:
            outcomes[row["id"]] = {"correct": False, "status": "invalid-or-out-of-pool"}
    if sha(SCORE_PATH.read_bytes()) != SCORE_SHA:
        raise ValueError("Original scoring source has changed")
    sys.path.insert(0, str(SCORE_PATH.parent))
    with tempfile.TemporaryDirectory(prefix="icml-full-plan-") as sockets:
        for depth in range(5):
            for i, model in enumerate(models):
                active = [t for t in tasks if len(valid.get(t["id"], ())) > depth
                          and valid[t["id"]][depth].worker == i]
                if not active:
                    continue
                tag = output / f"step-{depth + 1}-worker-{i}"
                tag.mkdir(mode=0o700)
                with Lease(model.devices, tag, model.name) as devices, (
                    Service(model, vllm, devices, Path(sockets), tag)
                ) as engine, ThreadPoolExecutor(max_workers=4) as pool:
                    engine.ready()

                    def request(row):
                        tid = row["id"]
                        current = valid[tid][depth]
                        prior = [{"subtask": valid[tid][j].subtask, "answer": replies[tid][j]["text"]}
                                 for j in current.access]
                        messages = [{"role": "system", "content": (SYSTEM | INSTRUCTIONS)[row["domain"]]}]
                        messages.extend(worker_messages(row["question"], current.subtask, prior))
                        return engine.complete(messages, CAPS[row["domain"]])

                    completed = list(pool.map(request, active))
                for row, response in zip(active, completed, strict=True):
                    replies[row["id"]].append(response)
    for row in tasks:
        tid = row["id"]
        if tid not in valid:
            continue
        answer = replies[tid][-1]["text"]
        if row["domain"] in ("math", "mmlu", "rlpr"):
            correct = grade(row, answer)["correct"]
        else:
            correct = grade_with_original(SCORE_PATH, row, answer)
            if isinstance(correct, dict):
                correct = correct["correct"]
        outcomes[tid] = {"correct": bool(correct), "status": "complete",
                         "calls": len(replies[tid]), "tokens": sum(r["completion_tokens"] for r in replies[tid])}
    return outcomes


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "plans", "approval", "panel", "policy", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--approval-sha256", required=True)
    cli.add_argument("--plans-sha256", required=True)
    cli.add_argument("--policy-sha256", required=True)
    args = cli.parse_args()
    cfg = json.loads(args.config.read_bytes())
    require_approval(args.approval, args.approval_sha256, "track2-free-local-execution",
                     {"collector": Path(__file__), "config": args.config, "plans": args.plans,
                      "manifest": args.panel / "manifest.json", "policy": args.policy})
    traces = signed(args.plans, args.plans_sha256)["rows"]
    if cfg["source"] == "prospective1360":
        _, _ = read_manifest(args.panel)
        rows = read_split(args.panel, BLIND, lock_path=args.policy, lock_sha=args.policy_sha256)
    elif cfg["source"] == "track3":
        from phase_gate import read_selection
        rows = read_selection(args.panel, "blind", policy=args.policy, policy_sha=args.policy_sha256,
                              approval=Path(cfg["release"]), approval_sha=cfg["release_sha256"])
    else:
        raise ValueError("Unsupported panel")
    if [row["id"] for row in traces] != [row["id"] for row in rows]:
        raise ValueError("Free generation receipts and test panel do not align")
    models = [Model(**config) for config in cfg["models"]]
    if len(models) not in (3, 6):
        raise ValueError("Expected the original or expanded local roster")
    args.out.mkdir(mode=0o700)
    install_signal_handlers()
    graded = execute(rows, traces, models, cfg["vllm_python"], args.out)
    load = [{"id": row["id"], **graded[row["id"]]} for row in rows]
    save(args.out / "free-execution.json", {"n": len(load), "correct": sum(r["correct"] for r in load),
         "states": Counter(r["status"] for r in load), "rows": load})


if __name__ == "__main__":
    main()
