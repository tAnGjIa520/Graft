"""Evaluate raw Len-Pred against the train median and audit physical clipping."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np

from run_routing import resplit
from routing_model import Router, audit, paper, v3


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("root", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    isolation = v3.require_isolated_cpu()
    root = args.root
    _, manifest = audit.read_manifest(root/"panel")
    lockfile = root/"eval-lock/policy-lock.json"
    sha = (root/"phase2-authorized-lock.sha256").read_text().split()[0]
    lock = audit.verify_lock(lockfile, sha, manifest)
    assert paper.source_fingerprint() == lock["code_sha256"]
    loaded = [paper.read_inputs(root/"panel", root/"base-run", root/"commercial-run-v2", name, manifest,
              lock_path=lockfile, lock_sha=sha) for name in (*paper.ADAPT, audit.BLIND)]
    assert all(x[3] == lock["source_sha256"][s] for x, s in zip(loaded, paper.ADAPT))
    panel = sum((a[0] for a in loaded), [])
    vectors, _ = paper.encode_rows(panel)
    tier = {k: v for part in loaded for k, v in part[1].items()}
    peers = {k: v for part in loaded for k, v in part[2].items()}
    records = v3.records(panel, vectors, {v3.cascade.TIERS[1]: tier}, peers)
    result = []
    for seed in ("frozen", 101, 102, 103, 104, 105):
        train, val, test = [a[0] for a in loaded] if seed == "frozen" else resplit(panel, seed)
        # The cost fitting path depends only on these Router attributes.
        model = Router.__new__(Router)
        model.roster = paper.STRONG
        model.rows = [r for r in train if r["id"] in records and
                     all(r["specialists"][m]["last"] is not None for m in model.roster)]
        model.items = [records[r["id"]] for r in model.rows]
        model.folds = v3.hybrid.split_folds(np.array([r["arms"]["Base"]["correct"] for r in model.rows]))
        groups = tuple(map(int, np.unique(model.folds)))
        train_median = paper.expected_tokens(train)
        test = [r for r in test if r["id"] in records]
        val = [r for r in val if r["id"] in records]
        queries = [records[r["id"]] for r in (*val, *test)]
        local, specialists = model.costs(groups)
        for name, fit in zip(("Local terminal", *model.roster), (local, *specialists), strict=True):
            predicted = fit.predict(queries)[len(val):]
            responses = [r["arms"]["Base"]["answers"][-1] if name == "Local terminal"
                         else r["specialists"][name]["last"] for r in test]
            observed = np.array([paper.tokens(r) if r is not None else None for r in responses], float)
            keep = np.isfinite(observed)
            median = np.array([train_median[str(records[r["id"]]["author"])] if name == "Local terminal"
                               else train_median[name] for r in test])
            result.append(dict(seed=seed, model=name, test_n=int(keep.sum()),
                len_pred_mae=float(np.abs(predicted[keep]-observed[keep]).mean()),
                median_mae=float(np.abs(median[keep]-observed[keep]).mean()),
                len_pred_bias=float((predicted[keep]-observed[keep]).mean()),
                median_bias=float((median[keep]-observed[keep]).mean())))

        def clips(fits, items):
            predicted = np.concatenate([head.predict(items) for head in fits])
            return int(np.sum((predicted < 0.) | (predicted > paper.TOKEN_CAP))), float(predicted.max())

        clipping, maximum = clips([local, *specialists], queries)
        for size in (3, 4):
            for group in combinations(groups, size):
                a, b = model.costs(group)
                excluded = set(groups)-set(group)
                items = [item for item, fold in zip(model.items, model.folds, strict=True) if fold in excluded]
                count, peak = clips([a, *b], items)
                clipping += count
                maximum = max(maximum, peak)
        result.append(dict(seed=seed, model="all clipping checks", clip_count=clipping,
                           maximum_raw_length=maximum, cap=paper.TOKEN_CAP))
        print(f"{seed} length diagnostics complete, clips={clipping}", flush=True)
        Router.costs.cache_clear()
    args.out.mkdir(exist_ok=True, parents=True)
    audit.write_csv(args.out/"length-audit.csv", result)
    paper.write(args.out/"length-audit.json", paper.pure(dict(rows=result, isolation=isolation,
                                                               lock_sha=sha)))


if __name__ == "__main__":
    main()
