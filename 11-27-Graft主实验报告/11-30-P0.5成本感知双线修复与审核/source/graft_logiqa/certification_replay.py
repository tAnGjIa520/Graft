"""CPU-only diagnostics. Historical blind data are not a fresh deployment certificate."""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from fugu_ultra_repro.graft.certify import (
    betting_sequential_certify, empirical_bernstein_hoeffding, exact_mcnemar_certify,
)


def replay(source, seed=7, permutations=100, delta=.05):
    raw = json.loads(Path(source).read_text())
    ids, base, graft = raw['ids'], raw['base'], raw['graft']
    routes = raw['assignments']['graft-2048']
    if len(set(ids)) != len(ids) or not len(ids) == len(base) == len(graft) == len(routes):
        raise ValueError('unaligned blind records')
    if any(x not in (0, 1) for x in base+graft):
        raise ValueError('expected binary task correctness')
    if any(x != y for x, y, a in zip(base, graft, routes) if 3 not in a):
        raise ValueError('unchanged assignments must use the coupled baseline')
    diffs = np.array([y-x for x, y, a in zip(base, graft, routes) if 3 in a])
    def once(ds):
        old = empirical_bernstein_hoeffding(ds, delta)
        old.update(passed=old['deploy']=='graft', stop_n=len(ds))
        return dict(legacy=old, exact=exact_mcnemar_certify(ds, delta),
                    betting=betting_sequential_certify(ds, delta))
    original = once(diffs)
    rng = np.random.default_rng(seed)
    runs = [once(rng.permutation(diffs)) for _ in range(permutations)]
    aggregate = {}
    for method in original:
        decisions = [r[method] for r in runs]
        used = [d['stop_n'] or len(diffs) for d in decisions]
        aggregate[method] = dict(passed=sum(x['passed'] for x in decisions),
            replicates=permutations, mean_used=float(np.mean(used)),
            median_used=float(np.median(used)), min_used=min(used), max_used=max(used),
            savings=1-float(np.mean(used))/len(diffs))
    return dict(seed=seed, delta=delta, tasks=len(ids), swapped=len(diffs),
                differences=dict(Counter(map(int,diffs))), original=original,
                permutations=aggregate, permutation_stop_n=[r['betting']['stop_n'] for r in runs])


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('--output',type=Path)
    args=p.parse_args()
    output=json.dumps(replay(args.source),indent=2,allow_nan=False)+'\n'
    if args.output: args.output.write_text(output)
    else: print(output)
