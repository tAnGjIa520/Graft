"""Join the archived evidence and fill the measured GPU portion of the report."""

import argparse
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path


def table(path):
    with path.open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def trap_comparison(root, original):
    augmented = table(root / "table3-trap.csv")
    combinations = {(r["case"], r["trap_tariff"], r["arm"]) for r in augmented}
    for r in table(original):
        if r["domain"] != "overall":
            continue
        tariff = r["workpoint"].split("/")[-1]
        if (r["scenario"], tariff, r["arm"]) in combinations:
            continue
        augmented.append({"case": r["scenario"], "pricing": "heterogeneous", "trap_tariff": tariff,
                          **{k: r[k] for k in ("lambda", "verify_fee", "arm", "intended_n", "n", "cost_n",
                                                "correct", "accuracy", "cost", "utility", "actions",
                                                "trap_calls", "trap_rate")},
                          "utility_regression": r["vs_base_utility_regression_rate"]})
    cols = list(augmented[0])
    with (root / "table3-trap-with-original-baselines.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        out = csv.DictWriter(stream, fieldnames=cols)
        out.writeheader()
        out.writerows(augmented)


def development_table(results):
    models = ("llama-3.3-70b", "qwen2.5-72b", "glm-5.3-flash")
    names = ("Llama 3.3 70B", "Qwen2.5 72B", "GLM 5.3 Flash")
    rows = [
        "| 本地专家 | MATH 直答 / 末步 | MMLU 直答 / 末步 | RLPR 直答 / 末步 | 末步相对 Base 赢 / 输 | 采集墙钟 | 输出 tok/s |",
        "|---|---|---|---|---:|---:|---:|",
    ]
    for key, name in zip(models, names):
        values = results.get(key, {})
        if "error" in values or "by_domain" not in values:
            rows.append(f"| {name} | — | — | — | — | — | — |")
            continue
        stats = [values["by_domain"][domain] for domain in ("math", "mmlu", "rlpr")]
        results_str = " | ".join(f"{r['direct']}/{r['direct_n']} · {r['last']}/{r['last_n']}" for r in stats)
        won = sum(r["last_wins"] for r in stats)
        lost = sum(r["last_harms"] for r in stats)
        rows.append(f"| {name} | {results_str} | {won} / {lost} | {values['wall_seconds']:.1f} s | "
                    f"{values['output_tokens_per_wall_second']:.1f} |")
    return "\n".join(rows)


def seal(root):
    allowed = {".py", ".md", ".log", ".csv", ".json", ".png", ".txt"}
    hashed = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix in allowed and path.name != "SHA256.json" and "__pycache__" not in path.parts:
            hashed[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
    with (root / "SHA256.json").open("w", encoding="utf-8") as stream:
        json.dump({"algorithm": "SHA-256", "files": hashed}, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    return len(hashed)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", required=True, type=Path)
    cli.add_argument("--original-trap", required=True, type=Path)
    args = cli.parse_args()
    root = args.root
    trap_comparison(root / "离线审计", args.original_trap)
    development = json.loads((root / "预检证据/development-summary.json").read_bytes())
    pause = development.get("final_pause")
    if pause:
        devices = pause["devices"]
        if len(devices) != 4 or pause["compute_processes"] or any(
            row["memory_mib"] or row["utilization_pct"] for row in devices
        ):
            raise ValueError("The user-requested GPU pause has no clean-device receipt")
        when = datetime.fromisoformat(pause["checked_utc"]).astimezone(timezone(timedelta(hours=8)))
        final_hardware = (f"台北时间 {when:%H:%M:%S} 再次核验，GPU 0–3 均为 0 MiB、0% 利用率和 0 计算进程。"
                          "暂停令生效后保留空卡。")
    else:
        status = development["holders_after_probe"]
        if len(status) != 4 or any(value[1] < 100_000 for value in status.values()):
            raise ValueError("The submitted evidence has not confirmed four restored holders")
        final_hardware = "GPU 0–3 均已恢复占卡。"
    report = root / "12-03-ICML审稿补强Phase1实验报告.md"
    source = report.read_text()
    marker = "<!-- development-table -->"
    if marker not in source:
        raise ValueError("The measured development section was already finalized")
    errors = [info.get("report_note", f"{name} 启动或采集报错，记录见该候选的 vLLM 日志。")
              for name, info in development.items() if isinstance(info, dict) and "error" in info]
    block = "\n\n".join([
        "![本地候选末步替换结果](<预检证据/gpu-results.png>)", development_table(development),
        "采集墙钟包含同一专家的直答和末步两路推理与判分。输出 tok/s 以两路输出总 token 除以采集墙钟。",
        *errors,
        "Llama 和 Qwen 的末步均为 12/28，各自在不同的一道 RLPR 题上超过 Base。分域差异基于 28 道可判分开发题。",
        final_hardware,
        "[开发探针与吞吐 JSON](<预检证据/development-summary.json>) · [逐题配对统计](<预检证据/development-paired-comparison.json>) · [暂停核验回执](<预检证据/gpu-pause-receipt.json>)。",
    ])
    amended = source.replace(marker, block).replace("<离线审计/table3-trap.csv>", "<离线审计/table3-trap-with-original-baselines.csv>")
    temporary = report.with_suffix(".tmp")
    temporary.write_text(amended, encoding="utf-8")
    temporary.replace(report)
    print(f"Verified report inventory: {seal(root)} artifacts")


if __name__ == "__main__":
    main()
