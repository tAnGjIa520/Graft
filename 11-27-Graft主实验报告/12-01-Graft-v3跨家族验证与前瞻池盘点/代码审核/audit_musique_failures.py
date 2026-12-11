"""Summarize structural grading failures without printing private cached text."""
import argparse
import json
from pathlib import Path
import re
import sqlite3
import unicodedata


def normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    text = "".join(c for c in text if not unicodedata.category(c).startswith("P"))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def contained(ref, doc):
    return bool(ref and f" {ref} " in f" {doc} ")


def audit(results, train):
    raw = json.loads((results / "results.json").read_bytes())
    tasks = {r["id"]: r for r in map(json.loads, train.read_bytes().splitlines())}
    subset = [r for r in raw["rows"] if r["domain"] == "musique" and r["deepseek"]]
    cohorts = {
        "deepseek_harm": [r for r in subset if r["base"]["correct"] and not r["deepseek"]["correct"]],
        "glm_1301": [r for r in subset if r["glm"]["error_code"] == "1301"],
    }
    assert len(cohorts["deepseek_harm"]) == 4 and len(cohorts["glm_1301"]) == 3
    uri = (results/"deepseek_flash_cache.sqlite").resolve().as_uri()+"?mode=ro"
    report = {}
    with sqlite3.connect(uri, uri=True) as db:
        for label, rows in cohorts.items():
            report[label] = []
            for i, row in enumerate(rows, 1):
                rec = json.loads(db.execute("SELECT payload FROM replies WHERE key=?", (row["cache_key"],)).fetchone()[0])
                task = tasks[row["id"]]
                aliases = {normalize(x) for x in [task["answer"], *task["aliases"]]}
                tags = re.findall(r"<answer>(.*?)</answer>", rec["text"], re.S)
                pred = normalize(tags[-1] if tags else rec["text"].strip())
                reason = normalize(rec["reasoning_content"])
                exact = pred in aliases
                assert exact == bool(rec["correct"]) == bool(row["deepseek"]["correct"])
                in_final = any(contained(a,pred) for a in aliases)
                in_reason = any(contained(a,reason) for a in aliases)
                if exact:
                    category = "matching_alias"
                elif not pred:
                    category = "missing_final"
                elif in_final:
                    category = "answer_alias_with_extra_material"
                elif in_reason:
                    category = "wrong_final_span_alias_seen_in_reasoning"
                else:
                    category = "wrong_final_span_no_alias_observed"
                report[label].append({"case":i,"base_correct":row["base"]["correct"],
                    "deepseek_correct":rec["correct"],"finish":rec["finish_reason"],"answer_tags":len(tags),
                    "normalized_final_words":len(pred.split()),"alias_in_reasoning":in_reason,
                    "category":category})
    return report


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,required=True)
    p.add_argument("--train",type=Path,required=True)
    a=p.parse_args()
    print(json.dumps(audit(a.results,a.train),indent=2))
