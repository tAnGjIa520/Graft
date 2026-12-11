"""Formal Track 3 planner-only depth receipt and frozen Base collection."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
from pathlib import Path
import tempfile

from fugu_ultra_repro import math_training
from fugu_ultra_repro.workflow import InvalidWorkflow

from gpu_holders import Lease, install_signal_handlers
from phase_gate import read_selection, require_approval, sha, signed
from probe_local_pool import Model, Service, base_rollout, parse_workflow, planner_prompt, save


def arguments(cli):
    for name in ("models", "approval", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--approval-sha256", required=True)
    cli.add_argument("--vllm-python", required=True)


def split_arguments(cli):
    for name in ("panel", "policy", "release"):
        cli.add_argument(f"--{name}", type=Path, required=name == "panel")
    cli.add_argument("--policy-sha256")
    cli.add_argument("--release-sha256")
    cli.add_argument("--split", choices=("train", "val", "blind"))


def rows_for(args):
    return read_selection(args.panel, args.split, policy=args.policy, policy_sha=args.policy_sha256,
                          approval=args.release, approval_sha=args.release_sha256)


def plan_depth(rows, engine):
    result = {}
    for row in rows:
        if set(row) != {"question_sha256", "question"}:
            raise ValueError("Depth-only source must contain no labels or metadata")
        response = engine.complete([{"role": "user", "content": planner_prompt(row["question"])}], 1024)
        try:
            depth = len(parse_workflow(response["text"], range(3), max_steps=5))
        except InvalidWorkflow:
            depth = 0
        result[row["question_sha256"]] = depth
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    arguments(cli)
    split_arguments(cli)
    cli.add_argument("--references", type=Path, required=True)
    cli.add_argument("--question-only", type=Path)
    args = cli.parse_args()
    if bool(args.question_only) == bool(args.split):
        cli.error("Supply exactly one of --question-only or --split")
    phase = "track3-depth-only" if args.question_only else "track3-collect-base"
    artifacts = {"collector": Path(__file__), "models": args.models,
                 "prompts": args.references / "figure13.txt", "examples": args.references / "examples.json"}
    if args.question_only:
        artifacts["question-only"] = args.question_only
    else:
        artifacts["panel"] = args.panel / "manifest.json"
    approval = require_approval(args.approval, args.approval_sha256, phase, artifacts)
    math_training.REFERENCE = args.references
    models = json.loads(args.models.read_bytes())
    model = Model(**models["planner"])
    old = [Model(**config) for config in models["old"]]
    rows = signed(args.question_only, approval["inputs"]["question-only"]) if args.question_only else rows_for(args)
    if len({row["question_sha256"] for row in rows}) != len(rows):
        raise ValueError("Duplicate question in approved collection")
    args.out.mkdir(mode=0o700)
    indices = model.devices if args.question_only else range(4)
    with tempfile.TemporaryDirectory(prefix="icml-depth-") as temporary, Lease(indices, args.out, phase) as devices:
        with ExitStack() as stack, ThreadPoolExecutor(max_workers=4) as pool:
            def open_service(config):
                return stack.enter_context(Service(config, args.vllm_python, devices, Path(temporary), args.out))
            planner = open_service(model)
            if args.question_only:
                planner.ready()
                depths = plan_depth(rows, planner)
                save(args.out / "depth-receipt.json", {"provenance": "frozen-7b-question-only-no-grading",
                                                     "input_sha256": sha(args.question_only.read_bytes()),
                                                     "steps": depths})
            else:
                workers = [open_service(config) for config in old]
                for worker in workers:
                    worker.capture_logprobs = True
                list(pool.map(Service.ready, [planner, *workers]))
                scores = list(pool.map(lambda row: base_rollout(
                    row, planner_prompt(row["question"]), planner, workers), rows))
                if any(score["k"] != row["locked_depth"] for row, score in zip(rows, scores, strict=True)):
                    raise ValueError("Deterministic planner drifted from the signed depth receipt")
                save(args.out / "base.json", {"split": args.split, "panel_sha256": sha(
                    (args.panel / "manifest.json").read_bytes()), "rows": scores})


if __name__ == "__main__":
    install_signal_handlers()
    main()
