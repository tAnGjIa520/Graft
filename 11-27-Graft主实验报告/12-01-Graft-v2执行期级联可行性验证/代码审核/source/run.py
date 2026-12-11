"""Explicit local-only audit, telemetry, fit and locked evaluation entry points."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import os
from pathlib import Path

from cache_replay import SPLITS, build, digest, grade_with_original, read, write
from cascade import TIERS, eligible, evaluate, make_lock
from telemetry import LocalVllm, cached_feature, install_network_guard, tier1, tier2, tier3, tokenizer


def load_rows(root, split):
    return read(root / f"{split}.json")["rows"]


def probe(root, role):
    path = root / ("probe.json" if role == 0 else f"probe-role{role}.json")
    if path.exists():
        raise FileExistsError("Single local compatibility probe already recorded")
    candidates = [row for row in load_rows(root, "graft_train")
                  if eligible(row) and row["arms"]["Base"]["route"][-1] == role
                  and row["arms"]["Base"]["answers"][-1]["text"].strip()]
    def length(row):
        entry = row["arms"]["Base"]["answers"][-1]
        return len(entry["text"]) + sum(len(m["content"]) for m in entry["messages"])
    example = min(candidates, key=length)
    client = LocalVllm(limit=1)
    try:
        result = tier2(client, example)
        write(path, dict(result=result, local_requests=client.requests, external_requests=0,
                         context_windows=client.context_windows))
    except Exception as exc:
        write(path, dict(error=str(exc), local_requests=client.requests, external_requests=0))
        raise


def acquire(root, split, workers):
    client = LocalVllm()
    # Transformers lazily imports model-specific tokenizers. Initialize them serially.
    for role in range(3):
        tokenizer(role)
    rows = [row for row in load_rows(root, split) if eligible(row)]
    states = {}
    for version, extract in (("tier2-v2", tier2), ("tier3-v2", tier3)):
        directory = root / version
        directory.mkdir(exist_ok=True)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            values = list(pool.map(partial(cached_feature, directory, version, client, extraction=extract), rows))
        states[version] = dict(zip((r["id"] for r in rows), values, strict=True))
    info = {version: dict(Counter(v["state"] for v in values.values())) for version, values in states.items()}
    write(root / f"{split}-telemetry.json", dict(telemetry=states, acquired_local_requests=client.requests,
                                               external_requests=0, context_windows=client.context_windows, coverage=info))


def features(root, split, rows):
    telemetry = read(root / f"{split}-telemetry.json")["telemetry"]
    groups = {tier: {} for tier in TIERS[:3]}
    for row in rows:
        if not eligible(row):
            continue
        tid = row["id"]
        one = tier1(row)
        two = telemetry["tier2-v2"][tid]["features"]
        three = telemetry["tier3-v2"][tid]["features"]
        groups[TIERS[0]][tid] = one
        groups[TIERS[1]][tid] = {**one, **two, "tier2_available": int(bool(two))}
        groups[TIERS[2]][tid] = {**groups[TIERS[1]][tid], **three,
                                  "verifier_available": int(bool(three))}
    return groups


def fit(root):
    if (root / "cascade-lock.json").exists():
        raise FileExistsError("Cascade policy lock already exists")
    train, val = [load_rows(root, split) for split in ("graft_train", "graft_val")]
    lock = make_lock(train, val, features(root, "graft_train", train), features(root, "graft_val", val))
    inputs = {p.name: digest(p.read_bytes()) for split in ("graft_train", "graft_val") for p in
              (root / f"{split}.json", root / f"{split}-telemetry.json")}
    lock["train_val_sha256"] = inputs
    write(root / "cascade-lock.json", lock)


def blind(root):
    lock_path = root / "cascade-lock.json"
    lock = read(lock_path)
    if (root / "cascade-blind.json").exists():
        raise FileExistsError("Blind scores already committed")
    for name, sha in lock["train_val_sha256"].items():
        if digest((root / name).read_bytes()) != sha:
            raise ValueError("Training or validation input changed after lock")
    raw = read(root / "blind.json")
    rows, order = raw["rows"], raw["order"]
    if len(rows) != 385 or sorted(order) != list(range(385)):
        raise ValueError("Invalid frozen panel order or count")
    output = evaluate(rows, features(root, "blind", rows), lock, order)
    output.update(lock_sha256=digest(lock_path.read_bytes()), external_requests=0,
                  scope="pointwise fixed-policy tests; panel reused for exploratory v2")
    write(root / "cascade-blind.json", output)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    commands = parser.add_subparsers(dest="action", required=True)
    audit = commands.add_parser("audit")
    audit.add_argument("--formal", type=Path, required=True)
    audit.add_argument("--blind-file", type=Path, required=True)
    audit.add_argument("--score", type=Path, required=True)
    collect = commands.add_parser("acquire")
    collect.add_argument("--split", choices=SPLITS, required=True)
    collect.add_argument("--workers", type=int, choices=range(1, 33), default=16)
    one = commands.add_parser("probe")
    one.add_argument("--role", type=int, choices=(0, 1, 2), default=0)
    commands.add_parser("fit")
    commands.add_parser("blind")
    args = parser.parse_args()
    root = args.run.resolve()
    if args.action == "audit" and (root == args.formal.resolve() or args.formal.resolve() in root.parents):
        parser.error("Use an independent output directory")
    install_network_guard(allow_local=args.action in ("acquire", "probe"))
    if args.action == "audit":
        build(args.formal, args.blind_file, partial(grade_with_original, args.score), root)
    elif args.action == "probe":
        probe(root, args.role)
    elif args.action == "acquire":
        if args.split == "blind" and not (root / "cascade-lock.json").exists():
            raise ValueError("Freeze validation thresholds before processing blind telemetry")
        acquire(root, args.split, args.workers)
    elif args.action == "fit":
        fit(root)
    else:
        blind(root)


if __name__ == "__main__":
    main()
