"""Approved cached terminal evaluation and free-plan compatibility audit."""

import argparse
import json
import multiprocessing
import os
from pathlib import Path

from audit_icml_r3_offline import paper
from build_prospective_panel import BLIND, read_manifest, verify_lock
from fugu_ultra_repro.conductor import parse_workflow
from fugu_ultra_repro.workflow import InvalidWorkflow
from gpu_holders import Lease, install_signal_handlers, register_gpu_process, unregister_gpu_process
from phase_gate import read_selection, require_approval, sha, signed
from prepare_track2 import example
from train_track2 import batch, format_input, free_prompt, logits


def compatibility(plan, frozen):
    try:
        new = parse_workflow(plan, range(6), max_steps=5)
    except InvalidWorkflow:
        return {"valid": False, "prefix_drift": None, "depth": 0}
    try:
        old = parse_workflow(frozen, range(3), max_steps=5)
    except InvalidWorkflow:
        return {"valid": True, "prefix_drift": None, "depth": len(new)}
    prefix = len(old) - 1
    drift = len(new) != len(old) or old[:prefix] != new[:prefix]
    return {"valid": True, "prefix_drift": drift, "depth": len(new)}


def infer(cfg, records, out, uuid):
    os.environ["CUDA_VISIBLE_DEVICES"] = uuid
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(cfg["checkpoint"], trust_remote_code=False,
            local_files_only=True, torch_dtype=torch.bfloat16).to("cuda")
    model = PeftModel.from_pretrained(model, cfg["adapter"], is_trainable=False).eval()
    tokenizer = AutoTokenizer.from_pretrained(cfg["checkpoint"], trust_remote_code=False, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    metadata = json.loads((Path(cfg["adapter"]) / "router-metadata.json").read_bytes())
    free = metadata["mode"] == "sft-full-plan"
    if free:
        from fugu_ultra_repro import math_training
        math_training.REFERENCE = Path(cfg["references"])
    result = []
    for start in range(0, len(records), cfg["batch_size"]):
        cohort = records[start:start + cfg["batch_size"]]
        active = cohort if free else [r for r in cohort if r["constrained"] is not None]
        for row in active:
            item = free_prompt(row["question"]) if free else row["constrained"]["constrained_prompt"]
            row["prefix"] = format_input(tokenizer, item)
        with torch.inference_mode():
            if free:
                ids, mask = batch(tokenizer, [r["prefix"] for r in active], "cuda")
                output = model.generate(input_ids=ids, attention_mask=mask, do_sample=False, max_new_tokens=1024,
                                        use_cache=True)
                prediction = tokenizer.batch_decode(output[:, ids.shape[1]:], skip_special_tokens=True)
            elif active:
                prediction = logits(model, tokenizer, active, metadata["tokens"],
                                    metadata["bias"]).argmax(dim=-1).tolist()
            else:
                prediction = []
        by_id = dict(zip((r["id"] for r in active), prediction, strict=True))
        for row in cohort:
            action = by_id.get(row["id"])
            if free:
                result.append({"id": row["id"], "plan": action, **compatibility(action, row["frozen"])})
            elif action is None:
                result.append({"id": row["id"], "action": 0, **row["fallback"]})
            else:
                result.append({"id": row["id"], "action": action, **{
                    key: row["constrained"][key][action] for key in ("accuracy", "utility", "cost")}})
    with (out / "track2-evaluation.json").open("x") as stream:
        json.dump({"mode": metadata["mode"], "rows": result}, stream, ensure_ascii=False, indent=2)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "approval", "prospective", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--approval-sha256", required=True)
    cli.add_argument("--lock-sha256", required=True)
    cli.add_argument("--track3-panel", type=Path)
    cli.add_argument("--track3-base", type=Path)
    cli.add_argument("--track3-policy", type=Path)
    cli.add_argument("--track3-release", type=Path)
    args = cli.parse_args()
    cfg = json.loads(args.config.read_bytes())
    root = args.prospective
    origin = root / "eval-lock" / "policy-lock.json"
    checks = {"evaluator": Path(__file__), "original-policy": origin, "config": args.config,
              "adapter": Path(cfg["adapter"]) / "adapter_model.safetensors"}
    metadata_file = Path(cfg["adapter"]) / "router-metadata.json"
    checks["adapter-metadata"] = metadata_file
    if json.loads(metadata_file.read_bytes())["mode"] == "sft-full-plan":
        reference = Path(cfg["references"])
        checks.update({"prompt": reference / "figure13.txt", "examples": reference / "examples.json"})
    if args.track3_panel:
        if not all((args.track3_base, args.track3_policy, args.track3_release)):
            cli.error("Expanded-pool plans require Track 3 Base, strategy lock and release receipt")
        checks.update({"track3-panel": args.track3_panel / "manifest.json", "track3-base": args.track3_base,
                       "track3-policy": args.track3_policy, "track3-release": args.track3_release})
    require_approval(args.approval, args.approval_sha256, "track2-evaluate", checks)
    _, manifest = read_manifest(root / "panel")
    lock = verify_lock(origin, args.lock_sha256, manifest)
    records = []
    if args.track3_panel:
        metadata = json.loads((Path(cfg["adapter"]) / "router-metadata.json").read_bytes())
        if metadata["mode"] != "sft-full-plan":
            raise ValueError("Expanded local execution is defined for the free-generation arm")
        questions = read_selection(args.track3_panel, "blind", policy=args.track3_policy,
                                   policy_sha=cfg["track3_policy_sha256"], approval=args.track3_release,
                                   approval_sha=cfg["track3_release_sha256"])
        base = signed(args.track3_base, cfg["track3_base_sha256"])
        if base["split"] != "blind" or base["panel_sha256"] != sha((args.track3_panel/"manifest.json").read_bytes()):
            raise ValueError("Expanded Base receipt belongs to another split")
        for task, trace in zip(questions, base["rows"], strict=True):
            if task["id"] != trace["id"]:
                raise ValueError("Expanded Base receipt reordered the test panel")
            records.append({"id": task["id"], "question": task["question"], "frozen": trace["plan"]["text"]})
    else:
        test, _, _, _, _ = paper.read_inputs(root / "panel", root / "base-run", root / "commercial-run-v2", BLIND,
                                             manifest, lock_path=origin, lock_sha=args.lock_sha256)
        point = next(p for p in lock["cases"]["S1"]["points"]
                     if p["price"]["key"].startswith("heterogeneous/empirical_rtt/") and p["price"]["lam"] == cfg["lambda"])
        cost = paper.Price(**point["price"])
        for row in test:
            base = paper.realized(row, paper.KEEP, cost)
            records.append({"id": row["id"], "question": row["question"], "frozen": row["plan"]["text"],
                            "constrained": example(row, cost, tuple(paper.STRONG)),
                            "fallback": {"accuracy": base["correct"], "utility": base["utility"], "cost": base["cost"]}})
    args.out.mkdir(mode=0o700)
    install_signal_handlers()
    with Lease([cfg["gpu"]], args.out, "track2-eval") as devices:
        child = multiprocessing.get_context("spawn").Process(
            target=infer, args=(cfg, records, args.out, devices[cfg["gpu"]]),
        )
        child.start()
        register_gpu_process(child.pid)
        try:
            child.join()
            if child.exitcode:
                raise RuntimeError(f"Owned evaluation exit code {child.exitcode}")
        finally:
            if child.is_alive():
                child.terminate()
                child.join(timeout=30)
            if child.is_alive():
                child.kill()
                child.join()
            unregister_gpu_process(child.pid)


if __name__ == "__main__":
    main()
