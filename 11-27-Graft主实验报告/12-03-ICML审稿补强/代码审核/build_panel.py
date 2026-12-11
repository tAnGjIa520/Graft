"""Inventory unassigned data and reserve a development-only Conductor probe."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import unicodedata


DOMAINS = ("math", "mmlu", "rlpr")
PROBE_PER_DOMAIN = 10


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def normalized(question):
    return " ".join(unicodedata.normalize("NFKC", question).casefold().split())


def fingerprint(question):
    return digest(normalized(question))


def jsonl(path):
    with path.open() as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def parquet(path):
    from pyarrow.parquet import ParquetFile

    for batch in ParquetFile(path).iter_batches(batch_size=4096):
        yield from batch.to_pylist()


def user_text(messages):
    return "\n".join(m["content"] for m in messages if m["role"] == "user")


def candidates(raw, omni):
    for index, entry in enumerate(jsonl(raw / "math500.jsonl")):
        yield dict(id=f"math500-{index}", domain="math", source="math500",
                   question=entry["problem"], answer=entry["solution"])
    for index, entry in enumerate(parquet(omni)):
        gold = entry["reward_model"]["ground_truth"]
        if isinstance(gold, str) and gold.strip() and not re.search(r"\\(?:boxed|fbox)\s*\{", gold):
            gold = rf"\boxed{{{gold}}}"
        yield dict(id=f"omni-{index}", domain="math", source="omni",
                   question=user_text(entry["prompt"]), answer=gold)
    for index, entry in enumerate(parquet(raw / "mmlu.parquet")):
        options = "\n".join(f"{chr(65 + j)}. {v}" for j, v in enumerate(entry["choices"]))
        yield dict(id=f"mmlu-aux-{index}", domain="mmlu", source="mmlu",
                   question=entry["question"] + "\n" + options, answer=chr(65 + int(entry["answer"])))
    for entry in parquet(raw / "rlpr.parquet"):
        yield dict(id=f"rlpr-{entry['extra_info']['id']}", domain="rlpr", source="rlpr",
                   question=user_text(entry["prompt"]), answer=entry["reward_model"]["ground_truth"])


def excluded(dataset, original):
    blocked = {key: set(dataset[key]) for key in ("included_ids", "eval_ids")}
    resolved = {}
    for row in original:
        if row["id"] in blocked["included_ids"] | blocked["eval_ids"]:
            resolved[row["id"]] = fingerprint(row["question"])
    absent = (blocked["included_ids"] | blocked["eval_ids"]) - resolved.keys()
    if absent:
        raise ValueError(f"{len(absent)} archived IDs could not be resolved to source text")
    return blocked, set(resolved.values())


def inventory(rows, blocked, excluded_hashes):
    all_blocked = blocked["included_ids"] | blocked["eval_ids"]
    seen_text, seen_id = set(), set()
    tallies = {}
    clean = {domain: [] for domain in DOMAINS}
    for row in rows:
        count = tallies.setdefault(row["source"], Counter())
        count["raw"] += 1
        question, answer = row["question"], row["answer"]
        if not question.strip() or not isinstance(answer, (str, int, float)) or not str(answer).strip():
            count["missing_or_unsupported_gold"] += 1
            continue
        key = fingerprint(question)
        if row["id"] in all_blocked:
            count["archived_id"] += 1
        elif key in excluded_hashes:
            count["archived_normalized_text"] += 1
        elif row["id"] in seen_id or key in seen_text:
            count["duplicate_id_or_normalized_text"] += 1
        else:
            count["eligible"] += 1
            seen_id.add(row["id"])
            seen_text.add(key)
            clean[row["domain"]].append({**row, "answer": str(answer), "question_sha256": key})
    return clean, tallies


def reserve_probe(clean):
    selected = []
    for name, rows in clean.items():
        if len(rows) < PROBE_PER_DOMAIN:
            raise ValueError(f"Too few eligible development questions in {name}")
        order = lambda row: digest(f"icml-r3-development-only-1|{name}|{row['question_sha256']}")
        selected += sorted(rows, key=order)[:PROBE_PER_DOMAIN]
    return selected


def write_new(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("rebuilt", "checkpoint-dataset", "omni", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    dataset = json.loads(args.checkpoint_dataset.read_bytes())
    original = [*jsonl(args.rebuilt / "train.jsonl"), *jsonl(args.rebuilt / "eval.jsonl")]
    blocked, text_keys = excluded(dataset, original)
    clean, tallies = inventory(candidates(args.rebuilt / "raw", args.omni), blocked, text_keys)
    dev = reserve_probe(clean)
    counts = {name: len(rows) for name, rows in clean.items()}
    report = {
        "archived_ids_excluded": {name: len(ids) for name, ids in blocked.items()},
        "archived_unique_normalized_questions": len(text_keys),
        "counts_by_source": tallies,
        "eligible_before_probing": counts,
        "remaining_after_reserved_probe": {name: n - PROBE_PER_DOMAIN for name, n in counts.items()},
        "probe_counts": Counter(row["domain"] for row in dev),
        "probe_exclusions": [{"id": row["id"], "sha256": row["question_sha256"]} for row in dev],
        "future_panel_materialized": False,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    write_new(args.out / "inventory.json", report)
    write_new(args.out / "development-probe.json", {"purpose": "development-only", "rows": dev})


if __name__ == "__main__":
    main()
