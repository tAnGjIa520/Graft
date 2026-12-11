"""Read the retained candidate pools and emit aggregate provenance without exporting questions."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import re
import statistics
import unicodedata


DOMAINS = ("taco", "musique", "dapo", "logiqa")
TRAIN_SHA = "192b8b7f0953ecf2ea97c77faa4e01a30c822b56442c1dd27569487f8b68781b"
BLIND_SHA = "8817d5d19821e377b72c00265dbf54174ebab84ded96bde13340b41c18e7d0ec"
SFT_SHA = "32a980d616494f327785e71ee956ea98af19abcb7abbdfd9061bbeaac515362e"
SPLIT_SHA = "1dd4423a5b02fbca93f83905de3b3e6ddcb7bfef5339a7d7a740cf40384663a6"
SOURCES = {"taco": ("train", "test"), "musique": ("train", "val"),
           "dapo": ("train", "train"), "logiqa": ("train", "test")}


def read(path, expected=None):
    data = path.read_bytes()
    if expected and hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Hash mismatch: {path.name}")
    content = gzip.decompress(data) if path.suffix == ".gz" else data
    return [json.loads(line) for line in content.splitlines()]


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def overlaps(rows, other):
    return {"id": len({r["id"] for r in rows} & {r["id"] for r in other}),
            "question": len({normalized(r["question"]) for r in rows} &
                            {normalized(r["question"]) for r in other})}


def difficulty(domain, rows):
    lengths = sorted(len(r["question"]) for r in rows)
    return {"median_question_chars": statistics.median(lengths),
            "p90_question_chars": lengths[round((len(lengths) - 1) * .9)],
            "special": (dict(Counter(r.get("difficulty") or "missing" for r in rows)) if domain == "taco"
                        else dict(Counter((re.match(r"\d+hop", r["id"]) or ["unknown"])[0] for r in rows))
                        if domain == "musique" else {})}


def audit(train_dir, heldout_dir, formal):
    train = read(train_dir / "train.jsonl.gz", TRAIN_SHA)
    blind = read(heldout_dir / "test.jsonl.gz", BLIND_SHA)
    manifest_payload = (formal / "preflight/split-audit.json").read_bytes()
    if hashlib.sha256(manifest_payload).hexdigest() != SPLIT_SHA:
        raise ValueError("Historical split audit SHA-256 changed")
    manifest = json.loads(manifest_payload)
    fold_train = read(formal / "preflight/graft_train.jsonl", manifest["training_files"]["graft_train"])
    fold_val = read(formal / "preflight/graft_val.jsonl", manifest["training_files"]["graft_val"])
    prefix = train[:960]
    sft_by_domain = {d: [r for r in train[960:] if r["domain"] == d][:150] for d in DOMAINS}
    sft = [r for d in DOMAINS for r in sft_by_domain[d]]
    signed_sft = hashlib.sha256(json.dumps([r["id"] for r in sft], ensure_ascii=False, sort_keys=True).encode())
    assert signed_sft.hexdigest() == SFT_SHA
    assert [len(x) for x in (train, blind, fold_train, fold_val, sft)] == [3840, 385, 400, 200, 600]
    historical = fold_train + fold_val + blind
    used = train + historical
    ids = {r["id"] for r in used}
    questions = {normalized(r["question"]) for r in used}
    selected, inventory = [], {}
    for d in DOMAINS:
        stages = [train_dir / f"{d}.jsonl.gz", heldout_dir / f"{d}.jsonl.gz"]
        kept, filtered, flow = [], Counter(), {}
        for path, split in zip(stages, SOURCES[d], strict=True):
            original = read(path)
            flow[str(path)] = {"source_split": split, "size": len(original),
                               "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            for r in original:
                key = normalized(r["question"])
                if r["id"] in ids or key in questions:
                    filtered[str(path)] += 1
                    continue
                ids.add(r["id"])
                questions.add(key)
                kept.append({**r, "source_split": split})
            flow[str(path)]["kept"] = len(original) - filtered[str(path)]
        inventory[d] = {"n": len(kept), "source_splits": dict(Counter(r["source_split"] for r in kept)),
                        "input_paths": flow, "difficulty": difficulty(d, kept),
                        "historical_difficulty": difficulty(d, [r for r in historical if r["domain"] == d])}
        selected.extend(kept)
    comparisons = {name: overlaps(selected, rows) for name, rows in
                   (("historical_985", historical), ("sft_600", sft), ("rl_prefix_960", prefix),
                    ("full_rl_train_3840", train))}
    assert all(v == {"id": 0, "question": 0} for v in comparisons.values())
    return {"total": len(selected), "domains": inventory, "overlaps": comparisons,
            "historical_signatures": {"rl_train":TRAIN_SHA, "blind":BLIND_SHA, "sft_ids":SFT_SHA,
                                      "graft_split_manifest":SPLIT_SHA},
            "candidate_ids_sha256": hashlib.sha256(json.dumps([r["id"] for r in selected]).encode()).hexdigest()}


def main():
    p = argparse.ArgumentParser()
    for name in ("train-dir", "heldout-dir", "formal"):
        p.add_argument(f"--{name}", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(audit(a.train_dir, a.heldout_dir, a.formal), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
