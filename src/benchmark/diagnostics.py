"""Post-unseal, fixed-prediction diagnostics. No training, no access to raw labels."""
from pathlib import Path
import argparse
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from protocol import digest, save_json

def stability(frame):
    rates, selections = [], []
    for (model, fold), b in frame.groupby(['model','fold']):
        p = b.pivot(index='sample_id', columns='view', values='pred')[[11,113,197]]
        if p.shape != (12,3) or not np.isfinite(p.values).all():
            raise ValueError('Incomplete coordinate-seed audit')
        for i,j in combinations(p.to_numpy(),2):
            signs = np.sign(i-j)
            loss = np.abs(signs[0]-signs[1:])/2
            gap = abs(i[0]-j[0])
            rates.append([model,'small' if gap<.05 else 'middle' if gap<.15 else 'large',
                          loss.mean(),int(not loss.any()),int((loss==.5).any())])
        k = int(np.ceil(.2*len(p)))
        # Ascending HIC, stable tie breaking by ID from the sorted pivot.
        chosen = [set(p[v].nsmallest(k).index) for v in p]
        for v,cur in zip((113,197),chosen[1:]):
            selections.append(dict(model=model,fold=fold,view=v,k=k,
                retained=len(chosen[0]&cur),replaced=len(chosen[0]-cur)))
    df = pd.DataFrame(rates,columns=['model','gap','mean_loss','stable','tie'])
    df = pd.concat([df,df.assign(gap='all')])
    summary = df.groupby(['model','gap']).agg(pairs=('stable','size'),zero_flip_pairs=('stable','sum'),
        zero_fraction=('stable','mean'),mean_flip_rate=('mean_loss','mean'),ties=('tie','sum'))
    return summary.reset_index(), pd.DataFrame(selections)

def disagreement(anchors,meta):
    frame = meta[meta.groupby('sample_id').bucket.transform('nunique')==1]
    df = frame.merge(anchors[anchors.benchmark=='aintibody_ext'],on='sample_id',validate='1:1')
    if len(df)!=len(frame):
        raise ValueError('Missing AIntibody anchor')
    y,b,n = df.groupby('bucket')[['hic','D310_BandedRidge','D310_DualViewNet']].rank(pct=True).values.T
    delta = abs(b-n)
    high = delta >= np.quantile(delta,.75)
    rho,p = spearmanr(delta,abs(n-y))
    return dict(n_all=len(y),rho_disagreement_net_error=float(rho),p_spearman_unadjusted=float(p),
                n_high=int(high.sum()),wins_high=int((abs(b-y)[high]<abs(n-y)[high]).sum()))

def seed_check(root, ckpt, anchors):
    # Archived checkpoints are positional. Verify the reconstructed rows against saved ID-linked predictions.
    gd = pd.read_csv(root/'gdpa1_train.csv')
    anchor = anchors[anchors.benchmark=='gdpa1_cv'].set_index('sample_id')
    null = pd.read_csv(root/'unified_50perms.csv')
    if sorted(null.perm_id)!=list(range(50)) or not np.isfinite(null.blend_rho).all():
        raise ValueError('Incomplete null distribution')
    if (root/'checkpoint_hashes.csv').exists():
        for r in pd.read_csv(root/'checkpoint_hashes.csv').itertuples():
            if digest(ckpt/r.file)!=r.sha256:
                raise ValueError('Changed checkpoint '+r.file)
    stats = {5:[],20:[]}
    for f,g in gd.groupby('fold'):
        with np.load(ckpt/f'core_fold{f}.npz',allow_pickle=False) as z:
            for name in ['D310_BandedRidge','D310_DualViewNet','D310_HybridBlend']:
                np.testing.assert_allclose(z[name][:len(g)],anchor.loc[g.sample_id,name],atol=5e-5,rtol=1e-5)
            b,net = z['D310_BandedRidge'][:len(g)],z['b1_te_seeds']
            if net.shape!=(20,len(g)):
                raise ValueError('Unexpected ensemble dimensions')
            np.testing.assert_allclose(net.mean(0),z['D310_DualViewNet'][:len(g)],atol=1e-6)
            for k in stats:
                pred = .5*(b+net[:k].mean(0))
                stats[k].append(spearmanr(g.hic,pred,nan_policy='omit').statistic)
    result = []
    for k, values in stats.items():
        r = float(np.mean(values))
        count = int((null.blend_rho>=r).sum())
        result.append(dict(real_seeds=k,null_seeds=5,rho=r,exceed=count,
                    empirical_tail=(count+1)/51,scope='exploratory' if k==5 else 'unmatched_do_not_infer'))
    return pd.DataFrame(result)

if __name__=='__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir',type=Path,required=True)
    ap.add_argument('--out-dir',type=Path,required=True)
    ap.add_argument('--legacy-ckpt',type=Path)
    args = ap.parse_args()
    root,out = args.data_dir,args.out_dir
    out.mkdir(exist_ok=True,parents=True)
    rates, swaps = stability(pd.read_csv(root/'views.csv'))
    rates.to_csv(out/'structure_pairs.csv',index=False)
    swaps.to_csv(out/'selection_12_per_fold.csv',index=False)
    anchors = pd.read_csv(root/'anchors.csv')
    stats = disagreement(anchors,pd.read_csv(root/'aintibody_scoring.csv'))
    save_json(out/'disagreement.json',stats)
    print(stats)
    print(swaps.groupby('model').replaced.sum())
    if args.legacy_ckpt:
        seed = seed_check(root,args.legacy_ckpt,anchors)
        seed.to_csv(out/'seed_check.csv',index=False)
        print(seed.to_string(index=False))
