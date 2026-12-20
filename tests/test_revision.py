from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src/benchmark'), str(ROOT/'src/modeling')]
import protocol
from diagnostics import stability
from revision import report

class ProtocolTests(unittest.TestCase):
    def test_vocabulary_boundary_ties(self):
        from itertools import product
        words = [''.join(t) for t in product('abcdefghijklm',repeat=3)]
        keys = protocol.kmer_design(words[::-1],['zzz'])[2]
        self.assertEqual(list(keys),words[:2000])

    def test_compatibility_exports(self):
        from run_unified_benchmark import export_for_analysis
        x = pd.Series([.1,.2],index=['a','b'])
        keys = [f'D{n}_{m}' for n in [0,310] for m in
                ['BandedRidge','HybridBlend','DualViewNet','HybridLocal']]
        models = dict.fromkeys(keys + ['D310_HybridCalib'],x)
        with TemporaryDirectory() as folder:
            p = Path(folder)
            export_for_analysis(p, models, models, pd.DataFrame({'sample_id':['b','a','b']}))
            scores = pd.read_csv(p/'aintibody_scored.csv')
            self.assertEqual(len(scores),27)
            self.assertEqual(scores.pred.iloc[0],.2)
            self.assertEqual(len(pd.read_csv(p/'gdpa1_oof.csv')),16)

    def test_full_permutation_loop(self):
        import models3
        idx = np.arange(330)
        frame = pd.DataFrame(dict(sample_id=idx,fold=idx%5,near=0,cluster=idx,
                             isotype='G',light_isotype='k',hic=idx*1.))
        src = (idx>=20).astype(int)
        y = np.column_stack([idx,np.where(src==0,idx,np.nan)])
        calls = []
        def trainer(d,s,tr,te,seed):
            self.assertFalse(set(tr)&set(te))
            calls.append(seed)
            return te.astype(float),None
        with TemporaryDirectory() as folder:
            params = (frame,dict(y=y),src,pd.Series(idx),[11,29],2,Path(folder),trainer)
            protocol.permutation_test(*params)
            protocol.permutation_test(*params)
            self.assertEqual(calls,[11,29]*15)
            self.assertTrue((Path(folder)/'permutation.json').is_file())

    def test_vocabulary(self):
        train = np.array(['AAAC','CCCC','GGGC','KKKA','LLLD','WWWE','IIIG','MMMC'])
        test = np.array(['ZZZZ'])
        captured = []
        original = protocol.kmer_design
        def spy(a,b):
            z = original(a,b)
            captured.append((len(a),set(z[2])))
            return z
        with patch('protocol.kmer_design',spy):
            protocol.nested_ridge(np.empty((8,0)), np.arange(8.),np.zeros(8,int),np.arange(8)%4,
                                  np.empty((1,0)),train,test)
        self.assertEqual([n for n,_ in captured],[6,6,6,6,8])
        self.assertTrue(all('zzz' not in keys for _,keys in captured))
        self.assertNotIn('aaa',captured[0][1])

    def test_permutation(self):
        frame = pd.DataFrame(dict(fold=np.repeat(np.arange(5),8),isotype='G',light_isotype=['k','l']*20))
        y = np.arange(40,dtype=float)
        y[2] = np.nan
        v = protocol.permuted_tm(frame,y,0)
        self.assertFalse(np.array_equal(v,y,equal_nan=True))
        np.testing.assert_equal(np.isnan(v),np.isnan(y))
        for ix in frame.groupby(['fold','light_isotype']).indices.values():
            np.testing.assert_equal(np.sort(v[ix]),np.sort(y[ix]))
        np.testing.assert_equal(protocol.permuted_tm(frame,y,-1),y)
        self.assertEqual(len(set(protocol.groups_for_fold(['a','a'],2))),1)

    def test_cache(self):
        with TemporaryDirectory() as folder:
            p = Path(folder)
            protocol.guard(p,{'id':[1,2]})
            protocol.guard(p,{'id':[1,2]})
            with self.assertRaises(ValueError):
                protocol.guard(p,{'id':[2,1]})

    def test_pair_denominators(self):
        rows = [('model',0,i,v, .1*(1-i if v==113 and i in (0,1) else i))
                for i in range(12) for v in (11,113,197)]
        t,_ = stability(pd.DataFrame(rows,columns=['model','fold','sample_id','view','pred']))
        b = t.set_index('gap').loc['all']
        self.assertAlmostEqual(b.zero_fraction,65/66)
        self.assertAlmostEqual(b.mean_flip_rate,1/132)

    def test_raw_rules_no_mae(self):
        rows = []
        z = pd.DataFrame(dict(cluster=range(12),hic=np.arange(12.),Rule_GRAVY=np.arange(12.)))
        report([(0,z)],['Rule_GRAVY'],'hic','gdpa1_cv','all',20,np.random.default_rng(42),rows)
        self.assertNotIn('mae',[r['metric'] for r in rows])

    def test_neural_entry_and_training(self):
        import torch
        import run_unified_benchmark as runner
        import m7, models3, network, fit, residual, stats3, learn
        torch.set_num_threads(1)
        rng = np.random.default_rng(0)
        n = 24
        def noise(*shape):
            return rng.normal(size=(n,*shape)).astype('f')
        d = dict(seq=noise(10,4),meta=noise(5),glob=noise(2,9),local=noise(2,8,5),
                 res=noise(2,2,6,5),support=np.ones((n,2),bool),
                 mask=np.ones((n,1,2,6,1),bool),y=noise(2))
        src = np.arange(n)%2
        d['y'][src==1,1] = np.nan
        p,_ = runner.train_dualview(d,src,np.arange(20),np.arange(20,24),11,epochs=1)
        self.assertTrue(np.isfinite(p).all())
        self.assertEqual(len(p),4)

if __name__=='__main__':
    unittest.main()
