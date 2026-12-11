"""Materialize the approved depth-filtered 1200-question panel without scoring."""

import argparse
from collections import Counter
import json
from pathlib import Path

from build_panel import DOMAINS, candidates, digest, excluded, inventory, jsonl, write_new
from phase_gate import require_approval, sha


def partition(clean, development, depths):
    results = {"train": [], "val": [], "blind": []}
    for domain in DOMAINS:
        rows = [r for r in clean[domain] if r["question_sha256"] not in development
                and depths.get(r["question_sha256"]) in (3, 4, 5)]
        rows.sort(key=lambda r: digest("icml-r3-track3-panel-v1|" + r["question_sha256"]))
        if len(rows) < 400:
            raise ValueError(f"{domain} has only {len(rows)} eligible K=3–5 questions")
        for name, subset in zip(results, (rows[:120], rows[120:180], rows[180:400])):
            results[name].extend({**r, "locked_depth": depths[r["question_sha256"]]} for r in subset)
    for split, rows in results.items():
        rows.sort(key=lambda r: digest(f"icml-r3-track3-order-v1|{split}|" + r["question_sha256"]))
    return results


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("rebuilt", "checkpoint-dataset", "omni", "development-inventory", "math-eligibility",
                 "depth-receipt", "out", "approval"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--approval-sha256", required=True)
    args = cli.parse_args()
    require_approval(args.approval, args.approval_sha256, "track3-build-panel", {
        "builder": Path(__file__), "depth-receipt": args.depth_receipt,
        "development-inventory": args.development_inventory, "train-id-list": args.checkpoint_dataset,
        "math-eligibility": args.math_eligibility,
    })
    source = json.loads(args.checkpoint_dataset.read_bytes())
    exclude, text = excluded(source, [*jsonl(args.rebuilt / "train.jsonl"), *jsonl(args.rebuilt / "eval.jsonl")])
    eligible, _ = inventory(candidates(args.rebuilt / "raw", args.omni), exclude, text)
    compatible = set(json.loads(args.math_eligibility.read_bytes())["eligible_normalized_sha256"])
    eligible["math"] = [row for row in eligible["math"] if row["question_sha256"] in compatible]
    dev = json.loads(args.development_inventory.read_bytes())
    depths = json.loads(args.depth_receipt.read_bytes())
    if depths["provenance"] != "frozen-7b-question-only-no-grading":
        raise ValueError("Depth receipt must come from the frozen question-only planner")
    results = partition(eligible, {r["sha256"] for r in dev["probe_exclusions"]}, depths["steps"])
    args.out.mkdir(mode=0o700)
    (args.out / "sealed").mkdir(mode=0o700)
    (args.out / "adaptation").mkdir(mode=0o700)
    manifest = {"splits": {}, "counts": {}, "depth_receipt_sha256": sha(args.depth_receipt.read_bytes())}
    for split, rows in results.items():
        path = args.out / ("sealed" if split == "blind" else "adaptation") / f"{split}.json"
        write_new(path, rows)
        path.chmod(0o600)
        manifest["splits"][split] = sha(path.read_bytes())
        manifest["counts"][split] = Counter(r["domain"] for r in rows)
    write_new(args.out / "manifest.json", manifest)
    print(sha((args.out / "manifest.json").read_bytes()))


if __name__ == "__main__":
    main()
