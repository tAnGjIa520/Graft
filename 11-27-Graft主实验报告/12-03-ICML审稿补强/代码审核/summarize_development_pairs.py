"""Compare the same capped development questions without exporting their text."""

import argparse
from itertools import combinations
import json
from pathlib import Path
import statistics as st


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base", type=Path, required=True)
    cli.add_argument("--experts", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    raw = json.loads(args.base.read_bytes())
    domains = {row["id"]: row["domain"] for row in raw}
    names = ["llama-3.3-70b", "qwen2.5-72b", "glm-5.3-flash"]
    base = {row["id"]: {"correct": row["correct"],
                        "tokens": sum(v["completion_tokens"] for v in row.get("calls", []))}
            for row in raw}
    outcomes = {"Base": base}
    rates = {}
    for name in names:
        path = args.experts / f"{name}.json"
        if not path.exists():
            continue
        rows = json.loads(path.read_bytes())
        if [r["id"] for r in rows] != list(domains):
            raise ValueError("Development result reordered task identities")
        for mode in ("last", "direct"):
            key = f"{name}/{mode}"
            cohort = {r["id"]: r[mode] for r in rows if r[mode] is not None}
            outcomes[key] = {tid: {"correct": item["correct"], "tokens": item["completion_tokens"]}
                             for tid, item in cohort.items()}
            rates[key] = {"responses": len(cohort),
                         "avg_output_tokens": st.fmean(x["completion_tokens"] for x in cohort.values()),
                         "p50_response_seconds": st.median(x["elapsed_s"] for x in cohort.values()),
                         "capped": sum(x["finish"] == "length" for x in cohort.values())}
    compared = [name for name in outcomes if not name.endswith("/direct")]
    pairs = []
    for left, right in combinations(compared, 2):
        for area in ("all", "math", "mmlu", "rlpr"):
            rows = [(outcomes[left][tid]["correct"], outcomes[right][tid]["correct"])
                    for tid, domain in domains.items() if (area == "all" or area == domain)
                    and tid in outcomes[left] and tid in outcomes[right]
                    and outcomes[left][tid]["correct"] is not None and outcomes[right][tid]["correct"] is not None]
            pairs.append({"domain": area, "left": left, "right": right, "n": len(rows),
                          "left_only": sum(a and not b for a, b in rows),
                          "right_only": sum(b and not a for a, b in rows)})
    with args.out.open("x") as stream:
        json.dump({"paired_last_only": pairs, "per_mode_timing": rates}, stream, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
