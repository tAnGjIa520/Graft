"""Audit and seal the 1,360-row prospective Graft panel without judging it."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys
import tempfile

from audit_prospective_pool import (BLIND_SHA, DOMAINS, SFT_SHA, SPLIT_SHA, TRAIN_SHA,
                                    normalized, overlaps, read)

VERSION = "graft-prospective-1360-v1"
SEED = 20261202
COUNTS = dict(zip(DOMAINS, (440, 440, 344, 440)))
SOURCE_SHA = dict(zip(DOMAINS, (
    "1ab570a7c629e1b3fddd40129af2ee1d6f440bc9c1e702f842c73a4284801759",
    "29a1013dd38b7f6def9c7da92361d4999c292283ae15c8a75d9e59b31a6cd168",
    "bf0000b2aa65c8ec050f582b45ca28b0cabbd357f7f74bcad65c58be9d6057c2",
    "274cce7c7014b4315b1e07c447b6257b375aaad76df1e4ac4df1c69084981e3e",
)))
ADAPT = ("graft_train", "graft_val")
BLIND = "prospective_blind"
SIZES = {**dict(zip(ADAPT, (100, 50))), BLIND: 190}
ROUNDS = dict(zip(DOMAINS, ((64, 63, 63), (63, 64, 63), (63, 63, 64), (63, 63, 64))))
LENGTH_EDGES = (512, 1024, 2048, 4096, 8192)
LOCK_VERSION = "prospective-paper-lock-v1"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def write(path, obj):
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=".writing-")
    try:
        with os.fdopen(fd, "wb") as file:
            file.write(canonical(obj) + b"\n")
            file.flush()
            os.fsync(file.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def check_bytes(path, expected):
    raw = path.read_bytes()
    require(digest(raw) == expected, f"Signature mismatch for {path.name}")
    return raw


def candidates(train_dir, historical_dir, formal):
    rl = read(train_dir / "train.jsonl.gz", TRAIN_SHA)
    # This is the already-run historical Step 2 panel, not the prospective blind panel.
    old_test = read(historical_dir / "test.jsonl.gz", BLIND_SHA)
    old_preflight = formal / "preflight"
    old = json.loads(check_bytes(old_preflight / "split-audit.json", SPLIT_SHA))
    history = [*old_test, *(row for split in ADAPT for row in
                           read(old_preflight / f"{split}.jsonl", old["training_files"][split]))]
    sft = [row for d in DOMAINS for row in [r for r in rl[960:] if r["domain"] == d][:150]]
    require((len(rl), len(history), len(sft)) == (3840, 985, 600), "Historical exclusion cardinality changed")
    require(digest(json.dumps([r["id"] for r in sft], ensure_ascii=False, sort_keys=True).encode()) == SFT_SHA,
            "Historical SFT exclusion signature changed")
    used = {"historical_985": history, "sft_600": sft, "rl_3840": rl}
    ids, texts = set(), set()
    for rows in used.values():
        ids.update(r["id"] for r in rows)
        texts.update(normalized(r["question"]) for r in rows)
    result = []
    for domain in DOMAINS:
        rows = read(train_dir / f"{domain}.jsonl.gz", SOURCE_SHA[domain])
        for row in rows:
            key = normalized(row["question"])
            require(row["domain"] == domain and key, "Malformed pure-train source row")
            if row["id"] not in ids and key not in texts:
                result.append({**row, "source_split": "train"})
                ids.add(row["id"])
                texts.add(key)
    require(Counter(r["domain"] for r in result) == COUNTS, "The signed clean pure-train pool changed")
    return result, used


def stratum(row):
    domain, task = row["domain"], row["id"]
    special = "all"
    if domain == "taco":
        special = str(row.get("difficulty") or "missing")
    if domain == "musique":
        match = re.match(r"\d+hop", task)
        special = match.group() if match else "unknown"
    n = len(normalized(row["question"]))
    return domain, special, sum(n >= edge for edge in LENGTH_EDGES)


def allocate(rows, count, rng):
    """Hamilton apportionment, independently shuffled inside each joint stratum."""
    require(0 <= count <= len(rows), "Quota exceeds remaining rows")
    groups = defaultdict(list)
    for row in sorted(rows, key=lambda r: r["id"]):
        groups[stratum(row)].append(row)
    if not groups:
        return [], []
    keys = sorted(groups)
    quota, residues = {}, []
    for k in keys:
        quota[k], mod = divmod(count * len(groups[k]), len(rows))
        residues.append((mod, rng.random(), k))
    for _, _, k in sorted(residues, reverse=True)[:count - sum(quota.values())]:
        quota[k] += 1
    selected, remaining = [], []
    for k in keys:
        group = groups[k]
        rng.shuffle(group)
        selected.extend(group[:quota[k]])
        remaining.extend(group[quota[k]:])
    return selected, remaining


def partition(rows, seed=SEED, sizes=SIZES, rounds=ROUNDS):
    rng = random.Random(seed)
    require(len({r["id"] for r in rows}) == len({normalized(r["question"]) for r in rows}) == len(rows),
            "Duplicate tasks or normalized questions in clean pool")
    parts = {split: [] for split in sizes}
    for domain in DOMAINS:
        remaining = [r for r in rows if r["domain"] == domain]
        # Freeze total inclusion before allocating the adaptation and blind cohorts.
        remaining, _ = allocate(remaining, sum(sizes.values()), rng)
        for split in sizes:
            subset, remaining = allocate(remaining, sizes[split], rng)
            if split == BLIND:
                for i, quota in enumerate(rounds[domain], 1):
                    current, subset = allocate(subset, quota, rng)
                    parts[split].extend({**r, "s4_round": i} for r in current)
                require(not subset, "S4 round quotas do not exhaust blind domain")
            else:
                parts[split].extend(subset)
        require(not remaining, "Selected cohort not fully partitioned")
    for part in parts.values():
        rng.shuffle(part)
    return parts


def encode(rows):
    return b"".join(canonical(row) + b"\n" for row in rows)


def stats(rows):
    return {"n": len(rows), "domains": dict(Counter(r["domain"] for r in rows)),
            "strata": dict(Counter("/".join(map(str, stratum(r))) for r in rows)),
            "ordered_ids_sha256": digest(canonical([r["id"] for r in rows]))}


def audit(parts, used, pool):
    selected = [r for rows in parts.values() for r in rows]
    historical = {name: overlaps(selected, rows) for name, rows in used.items()}
    require(all(pair == {"id": 0, "question": 0} for pair in historical.values()), "Historical source overlap")
    require(all(row["source_split"] == "train" for row in selected), "Non-train dataset provenance")
    inter = {f"{a}/{b}": overlaps(parts[a], parts[b]) for i, a in enumerate(parts) for b in list(parts)[i+1:]}
    require(all(pair == {"id": 0, "question": 0} for pair in inter.values()), "Panel split overlap")
    require(len(selected) == 1360 and all(Counter(r["domain"] for r in parts[name]) ==
            dict.fromkeys(DOMAINS, n) for name, n in SIZES.items()), "Panel split quota mismatch")
    rounds = {str(i): stats([r for r in parts[BLIND] if r["s4_round"] == i]) for i in (1, 2, 3)}
    require([s["n"] for s in rounds.values()] == [253, 253, 254], "S4 cardinality mismatch")
    for d in DOMAINS:
        require(tuple(s["domains"].get(d) for s in rounds.values()) == ROUNDS[d], "S4 domain quota mismatch")
    return {"protocol": VERSION, "seed": SEED, "question_length_edges": list(LENGTH_EDGES),
            "candidate_pool": stats(pool), "train_source_sha256": SOURCE_SHA, "historical_exclusion_sha256":
            {"rl_train": TRAIN_SHA, "historical_test": BLIND_SHA, "sft_ordered_ids": SFT_SHA,
             "historical_split_manifest": SPLIT_SHA},
            "overlap_with_history": historical, "between_splits": inter,
            "splits": {name: {**stats(rows), "sha256": digest(encode(rows))} for name, rows in parts.items()},
            "s4_rounds": rounds}


def read_manifest(root):
    path = root / "split-audit.json"
    require(not root.is_symlink() and not path.is_symlink(), "Indirect panel manifest")
    raw = path.read_bytes()
    info = json.loads(raw)
    require((info["protocol"], info["seed"]) == (VERSION, SEED), "Unexpected panel version")
    require(set(info["splits"]) == set(SIZES), "Unexpected manifest split keys")
    return info, digest(raw)


def verify_lock(path, expected, manifest_sha):
    require(path is not None and isinstance(expected, str) and re.fullmatch(r"[0-9a-f]{64}", expected),
            "A separately retained policy-lock SHA is required before opening the sealed split")
    lock = json.loads(check_bytes(path, expected))
    require((lock["protocol"], lock["manifest_sha256"]) == (LOCK_VERSION, manifest_sha),
            "Policy lock is for a different prospective panel")
    return lock


def read_split(root, name, *, lock_path=None, lock_sha=None):
    require(name in SIZES, "Unknown split")
    manifest, seal = read_manifest(root)
    if name == BLIND:
        verify_lock(lock_path, lock_sha, seal)
    subdir = "sealed" if name == BLIND else "adaptation"
    path = root / subdir / f"{name}.jsonl"
    require(not path.is_symlink() and not path.parent.is_symlink(), "Indirect split file")
    expected = manifest["splits"][name]
    rows = [json.loads(line) for line in check_bytes(path, expected["sha256"]).splitlines()]
    require(stats(rows) == {k:v for k,v in expected.items() if k != "sha256"}
            and Counter(r["domain"] for r in rows) == dict.fromkeys(DOMAINS, SIZES[name]), "Split row contract mismatch")
    return rows


def materialize(out, parts, report):
    out.parent.mkdir(parents=True, exist_ok=True)
    require(not out.exists() and not out.is_symlink(), "Use a new panel directory")
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".prospective-stage-") as folder:
        stage = Path(folder) / "panel"
        stage.mkdir(mode=0o700)
        for name, rows in parts.items():
            sub = stage / ("sealed" if name == BLIND else "adaptation")
            sub.mkdir(mode=0o700, exist_ok=True)
            with open(sub / f"{name}.jsonl", "xb", opener=lambda p, f: os.open(p, f, 0o600)) as file:
                file.write(encode(rows))
        write(stage / "split-audit.json", report)
        stage.rename(out)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("train-dir", "historical-dir", "formal"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--audit-only", action="store_true")
    mode.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    rows, used = candidates(args.train_dir, args.historical_dir, args.formal)
    parts = partition(rows)
    report = audit(parts, used, rows)
    if args.audit_only:
        print(json.dumps({"audit_only": True, "wrote_split_files": False,
                          "expected_manifest_sha256":digest(canonical(report)+b"\n"), **report},
                         ensure_ascii=False, indent=2))
    else:
        out = args.out.resolve()
        for root in (args.train_dir, args.historical_dir, args.formal):
            root = root.resolve()
            require(out != root and root not in out.parents, "Prospective outputs require an independent root")
        materialize(out, parts, report)
        print(digest((out / "split-audit.json").read_bytes()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
