"""Export comparator CSs for certified deployment replay without fitting any model."""
import argparse
from pathlib import Path

import numpy as np

import diag_iid_pool as diag
from cache_replay import canonical, digest, read, write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--specialists-run", required=True, type=Path)
    parser.add_argument("--results", required=True, type=Path)
    args = parser.parse_args()
    isolation = diag.require_isolated_cpu()
    rows, telemetry, audit = diag.load_panel(args.source, args.specialists_run)
    encoder = diag.FrozenEncoder(diag.MODEL)
    assert encoder.fingerprint == diag.ENCODER_HASH
    vectors = dict(zip((r["id"] for r in rows), diag.hybrid.embed(rows, encoder), strict=True))
    outputs = {}
    for seed in diag.SEEDS:
        result = read(args.results / f"seed-{seed}.json")
        split = diag.stratify(rows, seed)
        test = split.test
        assert digest(canonical([row["id"] for row in split.train])) == result["fit"]["train_ids_sha256"]
        assert diag.partition_audit(split) == result["split"]
        x = np.stack([vectors[row["id"]] for row in test])
        predicted = diag.predict_seed(test, x, telemetry, result["fit"])
        tables = diag.hybrid.restore_tables(result["fit"]["model"]["tables"])
        outputs[str(seed)] = {}
        for point in diag.points():
            frozen = result["points"][point.name]
            lock = frozen["lock"]
            arms = diag.fixed_outcomes(test, point, lock["controls"], lock["policies"][diag.HYBRID]["selected"]["rate"])
            static_theta = lock["policies"][diag.STATIC]["selected"]["theta"]
            arms[diag.STATIC] = diag.policy_outcomes(test, predicted, point, static_theta, tables, diag.STATIC)
            scores = frozen["results"]["overall"]["scores"]
            for ref in diag.COMPARATORS:
                replayed = diag.join_stats({ref: arms[ref]}, {"overall": list(range(len(test)))}, point)
                assert scores[ref] == replayed["overall"]["scores"][ref]
            base_pairs = {ref: diag.p1.certify(arms["Base"], arms[ref], point, range(len(test)))
                          for ref in diag.COMPARATORS}
            outputs[str(seed)][point.name] = {
                certified: {
                    "gate_passed": frozen["paired"][f"{candidate} vs Base"]["passed"],
                    "replayed_paired": {
                        ref: (frozen["paired"][f"{candidate} vs {ref}"]
                              if frozen["paired"][f"{candidate} vs Base"]["passed"] else base_pairs[ref])
                        for ref in diag.COMPARATORS
                    },
                }
                for candidate, certified in diag.CERTIFIED.items()
            }
    write(args.results / "certified-replay.json", {
        "purpose": "Descriptive same-panel certifications after deployment selection",
        "source_result_sha256": digest((args.results / "diag-iid.json").read_bytes()),
        "input_cache_sha256": audit["sha256"],
        "isolation": isolation,
        "results": outputs,
    })


if __name__ == "__main__":
    main()
