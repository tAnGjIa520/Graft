"""Collect the local specialist outcomes used by both controlled GRPO arms."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import tempfile

from build_prospective_panel import read_manifest, read_split, verify_lock
from cache_replay import SYSTEM, grade_with_original
from collect_prospective_base import SCORE_PATH, SCORE_SHA
from collect_prospective_commercial import base_bundle
from fugu_ultra_repro.conductor import parse_workflow, worker_messages
from gpu_holders import Lease, install_signal_handlers
from phase_gate import require_approval, sha
from probe_local_pool import Model, Service, save


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "prospective", "out", "approval"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--approval-sha256", required=True)
    cli.add_argument("--lock-sha256", required=True)
    args = cli.parse_args()
    root = args.prospective
    policy = root / "eval-lock" / "policy-lock.json"
    require_approval(args.approval, args.approval_sha256, "track2-collect-local",
                     {"collector": Path(__file__), "config": args.config, "original-policy": policy})
    _, manifest = read_manifest(root / "panel")
    lock = verify_lock(policy, args.lock_sha256, manifest)
    cfg = json.loads(args.config.read_bytes())
    models = [Model(**item) for item in cfg["models"]]
    if set(cfg["tariffs"]) != {model.name for model in models} or len(models) != 3:
        raise ValueError("Match the original three new actions with fixed local tariffs")
    if sha(SCORE_PATH.read_bytes()) != SCORE_SHA:
        raise ValueError("Original scoring source has changed")
    sys.path.insert(0, str(SCORE_PATH.parent))
    panels = {}
    for split in ("graft_train", "graft_val"):
        tasks = read_split(root / "panel", split)
        base, digest = base_bundle(root / "base-run", split, manifest)
        if digest != lock["source_sha256"][split]["base"]:
            raise ValueError("Base receipt differs from the original lock")
        pairs = [(t, r["row"]) for t, r in zip(tasks, base["rows"], strict=True)]
        if any(t["id"] != r["id"] for t, r in pairs):
            raise ValueError("Unaligned Base tasks")
        panels[split] = [(t, r) for t, r in pairs if r["arms"]["Base"]["state"] == "complete"]
    args.out.mkdir(mode=0o700)
    install_signal_handlers()
    new = {split: {row["id"]: {} for row, _ in pairs} for split, pairs in panels.items()}
    with tempfile.TemporaryDirectory(prefix="icml-grpo-local-") as temporary:
        for model in models:
            with Lease(model.devices, args.out, model.name) as devices, (
                Service(model, cfg["vllm_python"], devices, Path(temporary), args.out)
            ) as service, ThreadPoolExecutor(max_workers=4) as pool:
                service.ready()

                def collect(pair):
                    task, row = pair
                    steps = parse_workflow(row["plan"]["text"], range(3))
                    last = steps[-1]
                    stored = row["arms"]["Base"]["answers"]
                    context = [{"subtask": steps[j].subtask, "answer": stored[j]["text"]} for j in last.access]
                    messages = [{"role": "system", "content": SYSTEM[task["domain"]]}]
                    messages.extend(worker_messages(task["question"], last.subtask, context))
                    reply = service.complete(messages, 6144 if task["domain"] == "taco" else 4096)
                    correct = grade_with_original(SCORE_PATH, task, reply["text"])
                    return task["id"], {"correct": int(correct), "usage": {"completion_tokens": reply["completion_tokens"]}}

                for split, pairs in panels.items():
                    for tid, result in pool.map(collect, pairs):
                        new[split][tid][model.name] = result
    save(args.out / "local-specialist-cache.json", {"panel_sha256": manifest, "roster": [m.name for m in models],
         "tariffs": cfg["tariffs"], "splits": new, "reviewed_source": "on-cluster-local-weights"})


if __name__ == "__main__":
    main()
