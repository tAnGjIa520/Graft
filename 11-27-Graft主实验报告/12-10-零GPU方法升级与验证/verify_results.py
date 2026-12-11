"""Check coverage and consistency of the completed offline archive."""
from collections import Counter
import json
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text())


def main():
    summary = read("routing/summary.json")
    assert summary["completed"] == dict(prospective=["101", "102", "103", "104", "105"],
        historical=[11, 22, 33, 44, 55], frozen=True, trap=["S2", "S3"])
    arms = {"Base", "Best Last-New", "DeOrch CA Tuned", "Pre-Exec PCA-32 L2-LogReg",
            "Cascade Routing (Tier1+2)", "Cascade Routing + Orthogonal-1Peer", "Graft v1 (Auto)", "Graft v2"}
    for seed in ("frozen", *summary["completed"]["prospective"], *summary["completed"]["historical"]):
        data = read(f"routing/routing-{seed}.json")
        points = data["points"]
        intended_n = 385 if isinstance(seed, int) else 760
        assert all(r["intended_n"] == intended_n for r in points)
        for arm in arms:
            rows = [r for r in points if r["arm"] == arm and r["fee"] == .0302]
            assert len(rows) == 21, (seed, arm, len(rows))
        assert len(data["pairwise"]) == 3*len({(r["family"], r["fee"], r["lam"]) for r in points})
        lock = read(f"routing/routing-lock-{seed}.json")
        assert len(set(lock["partition"].values())) == 3
        if seed in ("104", "105"):
            assert lock["merged_sources_sha256"] == data["merged_sources_sha256"]
    for key, rows in summary.items():
        if key != "completed":
            assert len(rows) and all(r["seeds"] == 5 for r in rows), key

    replay = read("results/replay.json")
    assert replay["isolation"]["cuda_visible_devices"] == ""
    assert replay["isolation"]["loopback_up"] is False
    assert all(r["trials"] == 200 for r in replay["rows"])
    total = Counter(r["stream"][:4] for r in replay["rows"])
    assert total == {"Exp1": 10, "Exp2": 80, "Exp3": 30}, total
    assert all(r["passes"] == 0 for r in replay["rows"] if r["stream"].endswith("silent-trap"))
    null = read("type-i.json")
    assert len(null) == 15 and all(r["trials"] == 5000 and r["fwer"] <= .05 for r in null)
    for name in ("synthetic-power.json", "empirical-power.json"):
        assert all(r["trials"] == 2000 for r in read(name))
    probe = read("rlpr-diagnosis.json")
    assert len(probe) == 50 and len({r["id"] for r in probe}) == 10
    assert all(r["archived"] == r["rescored"] for r in probe)
    assert Counter(r["k"] for r in read("probe-dags.json")) == {3: 13, 4: 2, 5: 15}
    lengths = read("lengths/length-audit.json")
    assert lengths["isolation"]["cuda_visible_devices"] == ""
    assert len(lengths["rows"]) == 30
    print("Archive checks passed for 5 prospective splits, 5 historical seeds, frozen S1/S2/S3, "
          "120 sequential comparisons and 50 RLPR outputs")


if __name__ == "__main__":
    main()
