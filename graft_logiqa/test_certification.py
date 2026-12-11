"""CPU tests of fixed-horizon and anytime-valid certification, including size calibration."""
import json
import math
import os
import sys
import unittest
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from fugu_ultra_repro.graft.certify import (
    BettingLowerCS, betting_sequential_certify, bounds, exact_mcnemar_certify, round_delta)


class Certification(unittest.TestCase):
    def test_edges(self):
        for ds in ([],[0],[1],[-1],[0]*600,[-1]*600):
            self.assertFalse(exact_mcnemar_certify(ds)['passed'])
            self.assertFalse(betting_sequential_certify(ds)['passed'])
        for f in (exact_mcnemar_certify,betting_sequential_certify):
            self.assertTrue(f([1]*100)['passed'])
            for invalid in ([float('nan')],[1.01],[-2]):
                with self.assertRaises(ValueError):f(invalid)
            with self.assertRaises(ValueError):f([],0)
        with self.assertRaises(ValueError):exact_mcnemar_certify([.125])
        self.assertTrue(betting_sequential_certify([.3]*300)['passed'])
        self.assertFalse(betting_sequential_certify([-.01,.01]*80)['passed'])
        self.assertIsNone(bounds([0])['lb'])
        self.assertAlmostEqual(exact_mcnemar_certify([1]*5+[0]*10)['p'],1/32)

    def test_stopping_consumes_only_observed_prefix(self):
        ds=[.4]*150+[-1]*400
        full=betting_sequential_certify(ds)
        early=betting_sequential_certify(iter(ds),stop_early=True)
        self.assertEqual(early['n_s'],full['stop_n'])
        self.assertGreater(early['final_lb'],0)
        self.assertLess(full['final_lb'],0)
        stream=BettingLowerCS()
        prefix=[]
        for d in ds[:30]:
            stream.update(d);prefix.append(stream.result()['final_lb'])
        self.assertAlmostEqual(stream.result()['min_lb'],min(prefix),places=8)

    def test_round_budget(self):
        self.assertLess(sum(round_delta(.05,t) for t in range(1,1001)),.05)
        self.assertAlmostEqual(sum(round_delta(.05,t,20) for t in range(1,21)),.05)
        for t,total in [(0,None),(3,2),(1.2,3),(1,0)]:
            with self.assertRaises(ValueError):round_delta(.05,t,total)

    def test_type_i(self):
        seed=20261129; reps=2000; n=300; delta=.05
        rng=np.random.default_rng(seed); result={}
        @lru_cache(None)
        def fixed(w,l):
            return exact_mcnemar_certify([1]*w+[-1]*l,delta)['passed']
        for name in ('binary-null','binary-negative','continuous-null','continuous-negative'):
            binary=name.startswith('binary');negative=name.endswith('negative')
            datasets=(rng.choice([-1.,0.,1.],size=(reps,n),p=[.2,.61,.19] if negative else [.2,.6,.2])
                      if binary else rng.uniform(-1,.96 if negative else 1,size=(reps,n)))
            count={'betting':0}
            if binary:count['exact']=0
            for ds in datasets:
                state=BettingLowerCS(delta)
                count['betting']+=int(any(state.update(float(d)) for d in ds))
                if binary:count['exact']+=int(fixed(int((ds==1).sum()),int((ds==-1).sum())))
            result[name]={}
            for method, false_accept in count.items():
                rate=false_accept/reps
                self.assertLessEqual(rate,delta,(name,method,rate))
                upper=binomtest(false_accept,reps,alternative='less').proportion_ci(.95).high
                result[name][method]=dict(false_accept=false_accept,rate=rate,mc_upper95=float(upper))
        path=os.environ.get('GRAFT_CALIBRATION_JSON')
        if path:Path(path).write_text(json.dumps(dict(seed=seed,repetitions=reps,horizon=n,delta=delta,
            distributions=result),indent=2)+'\n')


if __name__=='__main__':unittest.main()
