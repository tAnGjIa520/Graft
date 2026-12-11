"""Regrade the saved development-only probe and extract workflow DAGs."""
import ast
import csv
import json
from pathlib import Path
import re
import subprocess
import sys
from decimal import Decimal

ROOT = Path(__file__).parent / "inputs"
TIME = re.compile(r"([+-]?\d+(?:\.\d+)?)\s*(years?|months?)", re.I)


def final_tag(output):
    output = re.sub(r"<think>.*?</think>", "", output, flags=re.S)
    matches = re.findall(r"<answer>(.*?)</answer>", output, re.S)
    return matches[-1].strip() if matches else None


def time_equal(answer, reference, tolerance=Decimal(".1")):
    def months(text):
        m = TIME.fullmatch(text.strip())
        if not m:
            return None
        return Decimal(m[1]) * (12 if m[2].lower().startswith("year") else 1)
    a, b = months(answer), months(reference)
    return a is not None and b is not None and abs(a-b) <= tolerance


def dag(text):
    body = text.split("```")[1] if "```" in text else text
    body = body.removeprefix("python\n")
    fields = {}
    for node in ast.parse(body).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            fields[node.targets[0].id] = ast.literal_eval(node.value)
    return [list(range(i)) if refs in ("all", ["all"]) else refs
            for i, refs in enumerate(fields["access_list"])]


def main():
    def read(path):
        return json.loads((ROOT / path).read_text())
    questions = {r["id"]: r for r in read("development-probe.json")["rows"]}
    base = read("development-run-v4/base.json")
    experts = {m: {r["id"]: r for r in read(f"development-candidates-v1/{m}.json")}
               for m in ("llama-3.3-70b", "qwen2.5-72b")}
    results, graphs = [], []
    for row in base:
        q = questions[row["id"]]
        if row["k"]:
            refs = dag(row["plan"]["text"])
            assert len(refs) == row["k"] and all(0 <= j < i for i, ps in enumerate(refs) for j in ps)
            assert refs[-1] == [r["step"] for r in row["terminal_context"]]
            graphs.append(dict(id=row["id"], domain=row["domain"], k=row["k"], parents=refs))
        if q["domain"] != "rlpr":
            continue
        predictions = [("base", "terminal", row["terminal_answer"], row["correct"], row["calls"][-1]["finish"])]
        for name, artifact in experts.items():
            for action in ("direct", "last"):
                part = artifact[row["id"]][action]
                predictions.append((name, action, part["text"], part["correct"], part["finish"]))
        for model, action, output, archived, finish in predictions:
            payload = json.dumps(dict(answer=output, reference=q["answer"]))
            run = subprocess.run([sys.executable, str(ROOT / "scripts/grade_rlpr.py")],
                                 input=payload, text=True, capture_output=True, check=True, timeout=35)
            rescored = json.loads(run.stdout)
            tag = final_tag(output)
            results.append(dict(id=q["id"], question=q["question"], reference=q["answer"], model=model,
                                action=action, archived=archived, rescored=rescored["correct"],
                                extracted=rescored["extracted"], tag=tag, finish=finish,
                                time_equivalent=time_equal(tag or "", q["answer"]), output=output))
    with open("rlpr-diagnosis.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    Path("rlpr-diagnosis.json").write_text(json.dumps(results, indent=2, ensure_ascii=False)+"\n")
    Path("probe-dags.json").write_text(json.dumps(graphs, indent=2)+"\n")


if __name__ == "__main__":
    main()
