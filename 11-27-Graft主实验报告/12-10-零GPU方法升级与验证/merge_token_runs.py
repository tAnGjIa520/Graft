"""Publish consistent raw Len-Pred Token cells while keeping the capped pilot."""
from hashlib import sha256
import json
from pathlib import Path

SEEDS = ("104", "105")


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False)+"\n")


def load(path):
    return json.loads(path.read_text())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    final, raw, capped = map(Path, ("routing", "raw-token", "capped-pilot"))
    capped.mkdir(exist_ok=True)
    for seed in SEEDS:
        results, lock = (f"routing-{seed}.json", f"routing-lock-{seed}.json")
        for name in (results, lock):
            if not (capped/name).exists():
                (capped/name).write_bytes((final/name).read_bytes())
        old, replacement = load(capped/results), load(raw/results)
        previous_lock, fresh_lock = load(capped/lock), load(raw/lock)
        assert previous_lock["partition"] == fresh_lock["partition"]
        assert previous_lock["peer_selection"] == fresh_lock["peer_selection"]
        for key in ("points", "pairwise", "frontiers"):
            ordered = [r for r in old[key] if r["family"] == "token"]
            assert len(ordered) == len(replacement[key])
            assert all(r["family"] == "token" and str(r["seed"]) == seed for r in replacement[key])
            old[key] = [r for r in old[key] if r["family"] != "token"] + replacement[key]
        assert len(fresh_lock["settings"]) == 7
        previous_lock["settings"] = [r for r in previous_lock["settings"] if r["family"] != "token"]
        previous_lock["settings"].extend(fresh_lock["settings"])
        provenance = {"fixed_pricing_base": digest(capped/results), "raw_token": digest(raw/results),
                      "fixed_pricing_lock": digest(capped/lock), "raw_token_lock": digest(raw/lock)}
        old["merged_sources_sha256"] = previous_lock["merged_sources_sha256"] = provenance
        write(final/results, old)
        write(final/lock, previous_lock)


if __name__ == "__main__":
    main()
