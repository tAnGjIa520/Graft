"""Create train and validation tables for terminal SFT and locally cached GRPO."""

import argparse
import json
from pathlib import Path
import re

import eval_prospective_paper as paper
from build_prospective_panel import read_manifest, verify_lock
from phase_gate import require_approval, signed


ROLE_LIST = re.compile(r"(?m)^(\s*model[ _]id\s*=\s*\[)([0-9,\s]+)(\]\s*)$")


def terminal_role(plan, role):
    matches = list(ROLE_LIST.finditer(plan))
    if len(matches) != 1:
        raise ValueError("Expected precisely one frozen worker list")
    record = matches[0]
    numbers = list(re.finditer(r"\d+", record[2]))
    if not numbers or not 0 <= role < 6:
        raise ValueError("Unexpected terminal role")
    start, stop = numbers[-1].span()
    return plan[:record.start(2) + start] + str(role) + plan[record.start(2) + stop:]


def example(row, price, roster):
    plan = row["plan"]["text"]
    base = row["arms"]["Base"]
    if base["state"] != "complete":
        return None
    expert = [paper.realized(row, paper.last_action(row, name), price) for name in roster]
    estimates = [paper.realized(row, paper.KEEP, price), *expert]
    if any(value is None or value["utility"] is None for value in estimates):
        return None
    roles = [base["route"][-1], 3, 4, 5]
    pointer = max(range(len(estimates)), key=lambda i: estimates[i]["utility"])
    constrained = ("Choose the terminal worker action for the frozen Conductor plan. Answer with one "
                   "digit only. 0 keeps the incumbent. 1, 2 and 3 replace it with the corresponding new worker.\n\n"
                   f"Question:\n{row['question']}\n\nFrozen plan:\n{plan}")
    return {"id": row["id"], "question": row["question"], "frozen_plan": plan,
            "constrained_prompt": constrained, "target_role": pointer, "deployed_role_ids": roles,
            "tuned_plan": terminal_role(plan, roles[pointer]), "utility": [x["utility"] for x in estimates],
            "accuracy": [x["correct"] for x in estimates], "cost": [x["cost"] for x in estimates]}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("prospective", "out", "approval", "local-experts"):
        cli.add_argument(f"--{name}", type=Path, required=name != "local-experts")
    cli.add_argument("--approval-sha256", required=True)
    cli.add_argument("--original-lock-sha256", required=True)
    cli.add_argument("--local-experts-sha256")
    cli.add_argument("--lambda", type=float, choices=(.002, .01), required=True)
    args = cli.parse_args()
    root = args.prospective
    lock_file = root / "eval-lock/policy-lock.json"
    checks = {"preparation": Path(__file__), "original-policy": lock_file}
    if args.local_experts:
        checks["local-experts"] = args.local_experts
    require_approval(args.approval, args.approval_sha256, "track2-prepare", checks)
    _, manifest = read_manifest(root / "panel")
    lock = verify_lock(lock_file, args.original_lock_sha256, manifest)
    local = signed(args.local_experts, args.local_experts_sha256) if args.local_experts else None
    lam = getattr(args, "lambda")
    result = {"source": "local-expert-cache" if local else "existing-locked-receipts", "lambda": lam,
              "panel_sha256": manifest, "original_lock_sha256": args.original_lock_sha256, "splits": {}}
    for split in ("graft_train", "graft_val"):
        rows, _, _, signatures, _ = paper.read_inputs(root / "panel", root / "base-run",
            root / "commercial-run-v2", split, manifest)
        if signatures != lock["source_sha256"][split]:
            raise ValueError("Prospective adaptation archive differs from the original lock")
        point = next(p for p in lock["cases"]["S1"]["points"]
                     if p["price"]["key"].startswith("heterogeneous/empirical_rtt/") and p["price"]["lam"] == lam)
        price = paper.Price(**point["price"])
        roster = paper.STRONG
        if local:
            if local["panel_sha256"] != manifest or local["reviewed_source"] != "on-cluster-local-weights":
                raise ValueError("GRPO requires a signed local expert cache for this exact panel")
            roster = tuple(local["roster"])
            if len(roster) != 3:
                raise ValueError("Track 2 expects three new roles")
            price = paper.Price("track2-local", lam, 0., local["tariffs"], {}, {})
            cache = local["splits"][split]
            for row in rows:
                row["specialists"] = {name: {"last": cache.get(row["id"], {}).get(name)} for name in roster}
        data = [example(row, price, roster) for row in rows]
        result["roster"] = roster
        result["splits"][split] = {"assigned": len(rows), "eligible": [row for row in data if row]}
    with args.out.open("x") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
