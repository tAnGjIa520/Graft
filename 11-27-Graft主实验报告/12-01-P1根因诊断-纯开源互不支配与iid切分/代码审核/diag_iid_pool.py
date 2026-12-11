"""Read-only, CPU-only resplit diagnosis for the P1 cached model panel."""

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import sys
import unicodedata

import numpy as np

import cascade
import hybrid
import multi_graft as p1
from cache_replay import canonical, digest, write
from fugu_ultra_repro.graft.certify import BettingLowerCS
from fugu_ultra_repro.graft.features import FrozenEncoder
from run_p1_multi import assemble, direct, join_stats, last
from run_v21 import EXPECTED, MODEL, disable_network


SEEDS = (11, 22, 33, 44, 55)
DOMAIN_TEST = {"dapo": 96, "logiqa": 96, "musique": 97, "taco": 96}
TEST_N = sum(DOMAIN_TEST.values())
ORIGINAL_SPLITS = {"graft_train": 400, "graft_val": 200, "blind": TEST_N}
EXPERT_HASHES = {
    "graft_train-r4.json": "5ab3202e8df87376528b5604131efecb40315072e641297ad4cb373876d09c16",
    "graft_train-r5.json": "1117a9061d7b220af861c6c09738faabf85d99444ea6d0e191753dbc0dfad166",
    "graft_train-r6.json": "a59e4e525f99611306497ac0ade7c1172ab8560ed14146934b566ce08b96d8f4",
    "graft_val-r4.json": "60ca07a431a0fcb07ed6a32b65c1758f492b706ea6cf3c0f948b02cc96d077a1",
    "graft_val-r5.json": "35a08bcfd756e0697921c2033fed79f578b13c98b188c0461c2d7c798e94aef5",
    "graft_val-r6.json": "ca5d249b9ebb636c1d5154353af45c664628e9a7c573ad1583b64647477adb36",
    "blind-r4.json": "89c4ae589b20e3b1ad623ac5141cbe03208608e8b267dd73b5adefa595e06f5d",
    "blind-r5.json": "490cfa5a82468b15503cbf2993859f03868ae9ea8954f065c7c13e9f2f147ceb",
    "blind-r6.json": "21e34f4d6521c09bb95af75ef30aec9832af4aadce1c29f0505dfd78eca53326",
}
ENCODER_HASH = "24a538f86ace164fbf1dc4c15cb92d28cb88fcf7665cf643cd1844e5178bfc50"
HISTORICAL = {
    "B1-C1-k5-a0.15": "S1-C1-k5-a0.15",
    "B1-C2-a0.15": "S1-C2-a0.15",
}
HISTORICAL_HASH = "9f59769630655e7c9814b8ef1bdb12d2c9d8809c58fde62b4dac197310c00dc6"
LEGACY = "v2.0-Multi"
DIRECT_CASCADE = "v2.2-Cascade"
DIRECT_HYBRID = "Direct Hybrid VOI"
BUCKET_CASCADE = "Bucket Cascade (shared detector)"
BUCKET_HYBRID = "Bucket Hybrid VOI"
HYBRID = "v2.2b"
STATIC = "Static Pre-Exec"
POLICIES = (LEGACY, BUCKET_CASCADE, BUCKET_HYBRID,
            DIRECT_CASCADE, DIRECT_HYBRID, HYBRID, STATIC)
CERTIFIED = {HYBRID: "Certified v2.2b", DIRECT_CASCADE: "Certified v2.2-Cascade"}
CONTROLS = ("Base", "Best Single-New", "Best Last-New", "Domain-Bandit", "Random Cascade")
COMPARATORS = (*CONTROLS, STATIC)
ABLATIONS = ((DIRECT_CASCADE, BUCKET_CASCADE), (DIRECT_HYBRID, BUCKET_HYBRID),
             (DIRECT_HYBRID, DIRECT_CASCADE), (BUCKET_HYBRID, BUCKET_CASCADE),
             (DIRECT_CASCADE, LEGACY), (BUCKET_CASCADE, LEGACY), (HYBRID, DIRECT_CASCADE))


@dataclass(frozen=True)
class Partitions:
    train: tuple
    val: tuple
    test: tuple


def points():
    families = (
        ("A1-equal-k3", {4: 3, 5: 3}),
        ("A1-equal-k5", {4: 5, 5: 5}),
        ("A1-hetero-2-5", {4: 2, 5: 5}),
        ("A1-hetero-3-8", {4: 3, 5: 8}),
        ("B1-C1-k5", {3: 5, 4: 5, 5: 5}),
        ("B1-C2", {3: 5, 4: 3, 5: 8}),
    )
    return [
        p1.Point(f"{name}-a{alpha:g}", alpha, costs)
        for name, costs in families for alpha in (0., .05, .15)
    ] + [
        p1.Point("A2-trap-a0.15", .15, {6: 1}),
        p1.Point("A3-mixed-trap-a0.15", .15, {4: 2, 5: 5, 6: 1}),
    ]


def require_isolated_cpu():
    """Fail closed unless the Linux namespace has only a disabled loopback."""
    if not sys.platform.startswith("linux"):
        raise RuntimeError("Run the diagnostic in an isolated Linux network namespace")
    import fcntl
    import struct

    if socket.if_nameindex() != [(1, "lo")]:
        raise RuntimeError("Expected the dedicated network namespace to contain only loopback")
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        request = struct.pack("256s", b"lo")
        flags = struct.unpack_from("H", fcntl.ioctl(probe, 0x8913, request), 16)[0]
    if flags & 1:
        raise RuntimeError("The dedicated network namespace must keep loopback down")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Launch with CUDA_VISIBLE_DEVICES set to an empty value")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    disable_network()
    return {"namespace": os.readlink("/proc/self/ns/net"), "interfaces": ["lo"],
            "loopback_up": False, "python_socket_guard": True, "cuda_visible_devices": ""}


def input_hashes():
    legacy = {name: EXPECTED[name] for split in ORIGINAL_SPLITS
              for name in (f"{split}.json", f"{split}-telemetry.json")}
    return {**legacy, **{f"specialists/{name}": sha for name, sha in EXPERT_HASHES.items()}}


def question_key(row):
    return " ".join(unicodedata.normalize("NFKC", row["question"]).split())


def require_unique_questions(rows):
    for name, keys in (("ID", [row["id"] for row in rows]),
                       ("normalized question", [question_key(row) for row in rows])):
        if len(set(keys)) != len(rows):
            raise ValueError(f"Duplicate {name} in the combined panel")


def coverage(rows):
    valid = [row for row in rows if cascade.eligible(row)]
    return {"n": len(rows), "valid_base": len(valid),
            "single": {str(role): sum(r["specialists"][str(role)]["single"] is not None for r in rows)
                       for role in (3, 4, 5, 6)},
            "last": {str(role): sum(r["specialists"][str(role)]["last"] is not None for r in valid)
                     for role in (3, 4, 5, 6)}}


def load_panel(source, specialists):
    rows = []
    telemetry = {tier: {} for tier in cascade.TIERS[:3]}
    original_coverage = {}
    for split, n in ORIGINAL_SPLITS.items():
        part, features, _, hashes, _ = assemble(source, specialists, split)
        expected = {f"{split}-r{role}.json": EXPERT_HASHES[f"{split}-r{role}.json"]
                    for role in (4, 5, 6)}
        if hashes != expected:
            raise ValueError(f"Specialist cache SHA-256 mismatch on {split}")
        rows.extend({**row, "original_split": split} for row in part)
        for tier, records in features.items():
            telemetry[tier].update(records)
        original_coverage[split] = coverage(part)
    require_unique_questions(rows)
    panel_coverage = coverage(rows)
    if (panel_coverage["valid_base"] != 980
            or any(panel_coverage["single"][str(role)] != 985 for role in (4, 5, 6))
            or any(n != 980 for n in panel_coverage["last"].values())):
        raise ValueError(f"Unexpected replay coverage: {panel_coverage}")
    return rows, telemetry, {"combined": panel_coverage, "original_splits": original_coverage,
                             "sha256": input_hashes()}


def stratify(rows, seed):
    require_unique_questions(rows)
    domains = Counter(row["domain"] for row in rows)
    if domains != Counter({domain: 150 + n for domain, n in DOMAIN_TEST.items()}):
        raise ValueError(f"The panel cannot satisfy the specified strata: {domains}")
    rng = np.random.default_rng(seed)
    train, val, test = [], [], []
    for domain in DOMAIN_TEST:
        group = sorted((r for r in rows if r["domain"] == domain), key=lambda row: row["id"])
        idx = rng.permutation(len(group))
        train.extend(group[i] for i in idx[:100])
        val.extend(group[i] for i in idx[100:150])
        test.extend(group[i] for i in idx[150:])
    return Partitions(*(tuple(part[i] for i in rng.permutation(len(part))) for part in (train, val, test)))


def fit_seed_models(train, embeddings, telemetry):
    """Every dataset-fitted stage receives only the current seed's training rows."""
    if len(train) != 400 or Counter(r["domain"] for r in train) != Counter(dict.fromkeys(DOMAIN_TEST, 100)):
        raise ValueError("Fit requires the stratified 400-row training partition")
    require_unique_questions(train)
    subset = {tier: {r["id"]: telemetry[tier][r["id"]] for r in train if cascade.eligible(r)}
              for tier in cascade.TIERS[:3]}
    legacy_pca = hybrid.fit_pca(train, embeddings, split="graft_train")
    representation = p1.fit_representation(train, embeddings, split="graft_train")
    pre = p1.pre_records(train, embeddings, representation, legacy_pca)
    eligible = [r for r in train if cascade.eligible(r)]
    labels = np.asarray([r["arms"]["Base"]["correct"] for r in eligible], dtype=int)
    legacy_models = {
        tier: cascade.fit_cv([subset[tier][r["id"]] for r in eligible], labels)
        for tier in cascade.TIERS[1:3]
    }
    models = p1.fit_models(train, pre, subset)
    return {"representation": representation, "legacy_pca": legacy_pca, "legacy_models": legacy_models,
            "model": models, "train_ids_sha256": digest(canonical([row["id"] for row in train])),
            "effective_train_n": len(eligible)}


def condition_direct(model):
    """Use the OOF-tuned direct candidate for both controlled direct arms."""
    return {**model, "experts": {
        role: {**expert, "events": {event: {**entry, "selected": "direct"}
                                   for event, entry in expert["events"].items()}}
        for role, expert in model["experts"].items()
    }}


def predict_seed(rows, vectors, telemetry, fit):
    pre = p1.pre_records(rows, vectors, fit["representation"], fit["legacy_pca"])
    legacy = {"models": fit["legacy_models"]}
    selected = p1.predict(rows, pre, telemetry, fit["model"], legacy)
    direct_predictions = p1.predict(rows, pre, telemetry, condition_direct(fit["model"]), legacy)
    bucket_predictions = {
        tid: {**pred, "experts": {
            role: {**spec, "rescue": spec["bucket"][0], "harm": spec["bucket"][1]}
            for role, spec in pred["experts"].items()
        }}
        for tid, pred in selected.items()
    }
    return {LEGACY: selected, STATIC: selected, HYBRID: selected,
            DIRECT_CASCADE: direct_predictions, DIRECT_HYBRID: direct_predictions,
            BUCKET_CASCADE: bucket_predictions, BUCKET_HYBRID: bucket_predictions}


def run_policy(row, estimates, point, theta, tables, arm):
    if arm == LEGACY:
        return p1.execute(row, estimates, point, theta, tables, LEGACY)
    if arm in (STATIC, HYBRID, DIRECT_HYBRID, BUCKET_HYBRID):
        variant = "Static Pre-Exec Multi-Graft" if arm == STATIC else "v2.2b"
        return p1.execute(row, estimates, point, theta, tables, variant)
    if arm not in (DIRECT_CASCADE, BUCKET_CASCADE):
        raise ValueError(f"Unknown policy: {arm}")
    if not cascade.eligible(row) or theta == p1.FALLBACK:
        return p1.realize(row, point, "KEEP")
    pre = estimates[row["id"]]
    candidates = [pre["experts"][role] for role in sorted(point.costs)]
    rescue = np.asarray([m["rescue"] for m in candidates])
    harm = np.asarray([m["harm"] for m in candidates])
    role, _, _ = p1.choose_runtime(pre["plain"], pre["steps"], rescue, harm, point, theta)
    return p1.realize(row, point, "CASCADE", int(role))


def policy_outcomes(rows, estimates, point, theta, tables, arm):
    return [run_policy(row, estimates[arm], point, theta, tables, arm) for row in rows]


def utilities(outcomes, point):
    return point.utility(np.asarray([entry["correct"] for entry in outcomes]),
                         np.asarray([entry["cost"] for entry in outcomes]))


def select_policy(val, estimates, point, tables, arm, base, order):
    curve = []
    base_utility = utilities(base, point)
    for theta in p1.GRID:
        trial = policy_outcomes(val, estimates, point, theta, tables, arm)
        delta = utilities(trial, point) - base_utility
        cs = BettingLowerCS()
        for i in order:
            cs.update(float(delta[i]))
        curve.append({"theta": theta, "mean": float(delta.mean()),
                      "projected": cs.log_null * TEST_N / len(val),
                      "rate": float(np.mean([z["escalate"] for z in trial]))})
    qualified = [v for v in curve if v["mean"] > 0 and v["projected"] > math.log(20.)]
    return {"selected": max(qualified, key=lambda z: (z["mean"], z["theta"]), default=curve[-1]),
            "curve": curve}


def control_lock(val, point):
    roles = sorted(point.costs)
    # Pool B's GLM direct cache is incomplete. This roster is fixed before seeing the new test split.
    direct_roles = [role for role in roles if role != 3]
    counts = coverage(val)
    if not direct_roles or any(counts["single"][str(role)] != len(val) for role in direct_roles):
        raise ValueError("An advertised complete single-expert control is missing validation results")
    base = [p1.realize(r, point, "KEEP") for r in val]
    fixed_last = {0: base, **{role: [last(r, point, role) for r in val] for role in roles}}
    best_single = max(direct_roles, key=lambda role: utilities(
        [direct(row, point, role) for row in val], point).mean())
    best_last = max(roles, key=lambda role: utilities(fixed_last[role], point).mean())
    last_u = {role: utilities(outcomes, point) for role, outcomes in fixed_last.items()}
    bandit = {}
    for domain in DOMAIN_TEST:
        mask = np.asarray([r["domain"] == domain for r in val])
        if mask.any():
            bandit[domain] = max((0, *roles), key=lambda role: last_u[role][mask].mean())
    return {"best_single": best_single, "best_last": best_last,
            "bandit": bandit, "single_roles": direct_roles, "validation_coverage": counts}


def fixed_outcomes(test, point, lock, random_rate):
    roles = sorted(point.costs)
    base = [p1.realize(r, point, "KEEP") for r in test]
    arms = {"Base": base}
    for role in lock["single_roles"]:
        arm = [direct(r, point, role) for r in test]
        if any(item is None for item in arm):
            raise ValueError("Complete single-expert control unexpectedly missing a test item")
        arms[f"Single-New-r{role}"] = arm
    for role in roles:
        arms[f"Last-New-r{role}"] = [last(r, point, role) for r in test]
    arms["Best Single-New"] = arms[f"Single-New-r{lock['best_single']}"]
    arms["Best Last-New"] = arms[f"Last-New-r{lock['best_last']}"]
    arms["Domain-Bandit"] = [
        arms[f"Last-New-r{role}"][i] if role else base[i]
        for i, row in enumerate(test) for role in (lock["bandit"][row["domain"]],)
    ]
    random = []
    for i, row in enumerate(test):
        tid = row["id"]
        if cascade.eligible(row) and cascade.random_score(tid, "p1-escalation") < random_rate:
            target = cascade.random_score(tid, "p1-target")
            role = roles[min(len(roles) - 1, int(target * len(roles)))]
            random.append(p1.realize(row, point, "CASCADE", role))
        else:
            random.append(base[i])
    arms["Random Cascade"] = random
    return arms


def evaluate_point(test, predicted, point, tables, lock):
    policies = lock["policies"]
    rate = policies[HYBRID]["selected"]["rate"]
    arms = fixed_outcomes(test, point, lock["controls"], rate)
    arms.update({arm: policy_outcomes(test, predicted, point, policies[arm]["selected"]["theta"], tables, arm)
                 for arm in POLICIES})
    order = range(len(test))  # stratify() pre-randomizes this seed's complete test partition
    for candidate, certified in CERTIFIED.items():
        certificate = p1.certify(arms[candidate], arms["Base"], point, order)
        arms[certified] = arms[candidate] if certificate["passed"] else arms["Base"]
    group = {"overall": list(order), **{domain: [i for i, r in enumerate(test) if r["domain"] == domain]
                                       for domain in DOMAIN_TEST}}
    pairs = {(arm, ref) for arm in POLICIES for ref in COMPARATORS if arm != ref}
    pairs.update(ABLATIONS)
    return {"lock": lock, "results": join_stats(arms, group, point),
            "paired": {f"{arm} vs {ref}": p1.certify(arms[arm], arms[ref], point, order)
                       for arm, ref in sorted(pairs)}}


def partition_audit(split):
    return {name: {"ids": [r["id"] for r in part],
                   "questions_sha256": digest(canonical([question_key(r) for r in part])),
                   "domains": dict(Counter(r["domain"] for r in part)),
                   "original_split_counts": dict(Counter(r["original_split"] for r in part)),
                   "coverage": coverage(part)}
            for name, part in vars(split).items()}


def base_profile(rows):
    groups = {"overall": rows, **{name: [r for r in rows if r["domain"] == name] for name in DOMAIN_TEST}}
    return {group: {"n": len(part), "correct": sum(r["arms"]["Base"]["correct"] for r in part)}
            for group, part in groups.items()}


def run_seed(seed, rows, all_vectors, telemetry):
    split = stratify(rows, seed)
    vectors = {name: np.stack([all_vectors[row["id"]] for row in part])
               for name, part in vars(split).items()}
    fit = fit_seed_models(split.train, vectors["train"], telemetry)
    val_prediction = predict_seed(split.val, vectors["val"], telemetry, fit)
    tables = hybrid.restore_tables(fit["model"]["tables"])
    val_order = range(len(split.val))
    base = [p1.realize(r, points()[0], "KEEP") for r in split.val]
    locks = {
        point.name: {"alpha": point.alpha, "costs": point.costs, "controls": control_lock(split.val, point),
                     "policies": {arm: select_policy(split.val, val_prediction, point, tables, arm, base, val_order)
                                  for arm in POLICIES}}
        for point in points()
    }
    predicted = predict_seed(split.test, vectors["test"], telemetry, fit)
    results = {point.name: evaluate_point(split.test, predicted, point, tables, locks[point.name])
               for point in points()}
    return {"seed": seed, "split": partition_audit(split), "fit": fit, "points": results,
            "base_profile": {name: base_profile(part) for name, part in vars(split).items()}}


def stat(values):
    return {"mean": float(np.mean(values)),
            "sd": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0}


def delta_stats(values):
    return {**stat(values), "wins": sum(value > 1e-12 for value in values),
            "ties": sum(abs(value) <= 1e-12 for value in values),
            "losses": sum(value < -1e-12 for value in values)}


def summarize_seeds(results):
    aggregate = {}
    for name in results[0]["points"]:
        runs = [seed["points"][name] for seed in results]
        scores = [item["results"]["overall"]["scores"] for item in runs]
        paired = {}
        for label in runs[0]["paired"]:
            arm, ref = label.split(" vs ", 1)
            certs = [item["paired"][label] for item in runs]
            differences = {metric: delta_stats([
                (s[ref][metric] - s[arm][metric]) if metric == "cost"
                else (s[arm][metric] - s[ref][metric]) for s in scores])
                for metric in ("accuracy", "cost", "utility")}
            differences["certification_crossings"] = sum(cert["passed"] for cert in certs)
            differences["both_accuracy_and_cost_wins"] = sum(
                s[arm]["accuracy"] > s[ref]["accuracy"] and s[arm]["cost"] < s[ref]["cost"] for s in scores)
            paired[label] = differences
        aggregate[name] = {
            "scores": {arm: {metric: stat([s[arm][metric] for s in scores])
                             for metric in ("accuracy", "cost", "utility", "trap_share", "escalations",
                                            "mean_known_completion_tokens")}
                       for arm in scores[0]},
            "paired": paired,
            "deployment_crossings": {arm: sum(r["paired"][f"{arm} vs Base"]["passed"] for r in runs)
                                     for arm in CERTIFIED},
        }
    return aggregate


def historical_comparison(path, aggregate):
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != HISTORICAL_HASH:
        raise ValueError("Historical blind audit hash does not match")
    past = json.loads(payload)["points"]
    report = {}
    for iid, original in HISTORICAL.items():
        old = past[original]["results"]["overall"]["scores"]
        current = aggregate[iid]
        report[iid] = {"historical": original, "arms": {}, "deltas_vs_controls": {}}
        for arm in ("Base", HYBRID, LEGACY, "Best Last-New"):
            report[iid]["arms"][arm] = {metric: {"original": old[arm][metric],
                                                   "iid_mean": current["scores"][arm][metric]["mean"],
                                                   "iid_minus_original": current["scores"][arm][metric]["mean"]
                                                   - old[arm][metric]}
                                        for metric in ("accuracy", "cost", "utility")}
        for ref in ("Base", "Best Last-New", "Domain-Bandit", STATIC):
            original_ref = "Static Pre-Exec Multi-Graft" if ref == STATIC else ref
            old_delta = old[HYBRID]["utility"] - old[original_ref]["utility"]
            new_delta = current["paired"][f"{HYBRID} vs {ref}"]["utility"]["mean"]
            report[iid]["deltas_vs_controls"][ref] = {
                "original": old_delta, "iid_mean": new_delta, "iid_minus_original": new_delta - old_delta}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--specialists-run", required=True, type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--check-inputs", action="store_true", help="Verify caches and partition sizes only")
    args = parser.parse_args()
    isolation = require_isolated_cpu()
    if not args.check_inputs:
        if args.out is None:
            parser.error("--out is required for the formal diagnostic")
        out = args.out.resolve()
        sources = (args.source.resolve(), args.specialists_run.resolve())
        if any(root == out or root in out.parents for root in sources):
            raise ValueError("Output must be outside the original runs")
        out.mkdir(parents=True, exist_ok=True)
        if any(out.iterdir()):
            raise FileExistsError(f"Use a new empty output directory: {out}")
    rows, telemetry, audit = load_panel(args.source, args.specialists_run)
    if args.check_inputs:
        print(json.dumps({"isolation": isolation, "cache": audit,
                          "partition_sizes": {seed: {name: dict(Counter(r["domain"] for r in part))
                                                     for name, part in vars(stratify(rows, seed)).items()}
                                              for seed in SEEDS}}, indent=2))
        return
    encoder = FrozenEncoder(MODEL)
    if encoder.fingerprint != ENCODER_HASH:
        raise ValueError("Frozen MiniLM encoder SHA-256 changed")
    embeddings = dict(zip((row["id"] for row in rows), hybrid.embed(rows, encoder), strict=True))
    results = []
    for seed in SEEDS:
        result = run_seed(seed, rows, embeddings, telemetry)
        write(out / f"seed-{seed}.json", result)
        results.append(result)
        print(f"Seed {seed} complete", flush=True)
    aggregate = summarize_seeds(results)
    historical = historical_comparison(args.specialists_run / "p1-blind.json", aggregate)
    original_base = {split: base_profile([r for r in rows if r["original_split"] == split])
                     for split in ORIGINAL_SPLITS}
    write(out / "diag-iid.json", {"seeds": SEEDS, "isolation": isolation, "inputs": audit,
                                "encoder_sha256": ENCODER_HASH, "aggregate": aggregate,
                                "historical_pool_b": historical, "historical_base_profile": original_base,
                                "paid_requests": 0, "local_vllm_requests": 0,
                                "interpretation": "Repeated holdouts overlap across seeds. Historical comparison "
                                "also changes fitting and split composition; differences are descriptive."})


if __name__ == "__main__":
    main()
