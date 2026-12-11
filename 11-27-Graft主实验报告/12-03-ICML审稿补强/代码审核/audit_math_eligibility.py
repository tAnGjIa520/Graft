"""Validate the original math scorer's reference coverage before any future split."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

from build_panel import candidates, excluded, inventory, jsonl
from fugu_ultra_repro import math_scoring, math_training


def reference_is_supported(row):
    path = str(math_scoring.DEPS)
    if path not in sys.path:
        sys.path.insert(0, path)
    from math_verify import LatexExtractionConfig, parse

    boxed = math_scoring.boxed_answer(math_training.normalize_math(row["answer"]))
    if boxed is None:
        return row["source"], row["question_sha256"], False
    values = parse(r"\boxed{" + boxed + "}", extraction_config=[LatexExtractionConfig(boxed_match_priority=0)],
                   fallback_mode="no_fallback", parsing_timeout=5)
    return row["source"], row["question_sha256"], bool(values)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("rebuilt", "checkpoint-dataset", "omni", "development-inventory", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    args = cli.parse_args()
    archived = json.loads(args.checkpoint_dataset.read_bytes())
    original = [*jsonl(args.rebuilt / "train.jsonl"), *jsonl(args.rebuilt / "eval.jsonl")]
    blocked, hashes = excluded(archived, original)
    clean, _ = inventory(candidates(args.rebuilt / "raw", args.omni), blocked, hashes)
    old = json.loads(args.development_inventory.read_bytes())
    dev = {row["sha256"] for row in old["probe_exclusions"]}
    totals, valid, valid_withdrawn, flags = Counter(), Counter(), Counter(), []
    with ProcessPoolExecutor(max_workers=6) as executor:
        for source, key, possible in executor.map(reference_is_supported, clean["math"], chunksize=20):
            totals[source] += 1
            if possible:
                valid[source] += 1
                if key in dev:
                    valid_withdrawn[source] += 1
                else:
                    flags.append(key)
    result = {"total_before_reference_check": totals, "compatible_references": valid,
              "compatible_probe_references_withdrawn": valid_withdrawn,
              "eligible_after_reference_check": sum(valid.values()) - sum(valid_withdrawn.values()),
              "eligible_normalized_sha256": sorted(flags),
              "scope": "question-pool reference validation before assigning any future split"}
    with args.out.open("x") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
