import itertools
import unittest
import numpy as np
from adapt import HashedFeatures,Standardizer,BayesianHead,Utility,restore_features
from runtime import parse_workflow


class CostAndPrior(unittest.TestCase):
    def test_utility_range_and_cost(self):
        for alpha,kappa,cap in itertools.product((0.,.3,.999999),(.1,1.,5.,10.),(.3,25.)):
            u=Utility(alpha,kappa,ceiling=cap)
            for r,s,a,b in itertools.product((0,1),(0,1),([], [0]*5,[3]*5),([], [1], [3]*5)):
                self.assertLessEqual(abs(u.difference(r,a,s,b)),1+1e-12)
                if not alpha:self.assertEqual(u.difference(r,a,s,b),s-r)

    def test_mocked_cost_pipeline(self):
        import json
        from unittest.mock import patch
        import adapt,evaluate,test_stages
        pipeline=adapt.main
        measure=evaluate.main
        u=Utility(.15,5.)
        def train():
            pipeline(feature_kind='struct-only',dims=0,grouped=True,utility=u)
            labels=list((adapt.OUT/'graft/labels').glob('*.json'))
            for p in labels:
                r=json.loads(p.read_text())
                self.assertAlmostEqual(r['utility_gain'],u.difference(r['stay'],r['old_route'],r['swap'],r['new_route']))
        def run(split):
            measure(split,utility=u)
            lock=json.loads((evaluate.OUT/'evaluation/lock.json').read_text())
            self.assertEqual(lock['design']['certificate'],'betting')
            self.assertEqual(lock['design']['utility']['alpha'],.15)
        with patch.object(adapt,'main',train),patch.object(evaluate,'main',run):
            test_stages.EndToEnd('test_stages').test_stages()

    def test_zero_text_width_is_specific_to_struct_only(self):
        from adapt import main
        for kind in ('hashed','frozen-pca'):
            with self.assertRaises(ValueError):main(feature_kind=kind,dims=0)
        with self.assertRaises(ValueError):main(feature_kind='struct-only',dims=0,batch_size=0)

    def test_features_groups_and_precision(self):
        steps=parse_workflow("model_id = [0,2]\nsubtasks = ['a','b']\naccess_list = [[],[0]]",range(3))
        for dims in (0,64):
            f=HashedFeatures(range(3),dims,'grouped',.16)
            x=np.stack([f('q',steps,k,-.5) for k in range(2)])
            self.assertEqual(x.shape,(2,f.bias_index+1))
            np.testing.assert_array_equal(x[1,f.struct_slice],[1,1,1,2,1,0,0,0,1,0,0,1,-.5,.16])
            np.testing.assert_allclose(restore_features(f.state())('q',steps,1,-.5),x[1])
            z=Standardizer().fit(x).transform(x);np.testing.assert_equal(z[:,-1],1.)
            head=BayesianHead.grouped(f,.2).fit(z,[.1,.3])
            expected=np.linalg.solve(np.diag(head.precision)+z.T@z/.2,z.T@np.array([.1,.3])/.2)
            np.testing.assert_allclose(head.m,expected)
            self.assertEqual(head.precision[-1],.0001)

