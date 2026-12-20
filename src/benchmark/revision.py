"""Retrospective correction. Separate fitting and label-dependent scoring commands."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
import sklearn
import platform
from biophysics import biophys_vector
from protocol import (guard, fingerprint, digest, atomic, save_json, groups_for_fold,
                      nested_ridge, permutation_test)
SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC/'modeling'))
from evaluate2 import metrics, estimate

BENCH = ['gdpa1_cv','gdpa3_ext','aintibody_ext']

def csv(path, table):
    atomic(path, table.to_csv(index=False).encode())

def load_data(root):
    gd, raw, g3, ai = [pd.read_csv(root/f'{n}.csv') for n in
                      ('gdpa1_train','shehata_features','gdpa3_panel','aintibody_panel')]
    sh = raw.merge(pd.read_csv(root/'shehata_labels.csv'), on='sample_id', validate='1:1')
    if len(sh) != len(raw):
        raise ValueError('Unmatched Shehata IDs')
    sh = sh.loc[sh.near.eq(0)].reset_index(drop=True)
    sh['cluster'] = 'she_' + sh.cluster.astype(str)
    ai = ai.loc[ai.available.eq(1)].reset_index(drop=True)
    if set(gd.fold) != set(range(5)) or gd.groupby('fv_sha256').fold.nunique().max() > 1:
        raise ValueError('GDPa1 fold assignment is invalid')
    frames = [gd, sh, g3, ai]
    for i, frame in enumerate(frames):
        if not frame.sample_id.is_unique or frame[['vh','vl','fv_sha256']].isna().any().any():
            raise ValueError('Invalid cohort keys')
        if i >= 2 and {'hic','tm2'} & set(frame):
            raise ValueError('External panels must exclude labels')
        for other in frames[:i]:
            if set(zip(frame.vh, frame.vl)) & set(zip(other.vh, other.vl)):
                raise ValueError('Cross-cohort exact pair overlap')
    return frames

def cached_sequence(root, cache, frames):
    import features
    gd, sh, g3, ai = frames
    with np.load(root/'shehata_inputs.npz', allow_pickle=False) as z:
        ids = pd.Index(z['keys'])
        ix = ids.get_indexer(sh.fv_sha256)
        if (ix < 0).any():
            raise ValueError('Missing Shehata keys')
        seq, glob = z['seq'][ix], z['glob'][ix].mean(1)
    def block(name, frame):
        features.CACHE = cache/name
        a, _, g, *_ = features.load(frame)
        return a, g.mean(1)
    pairs = [block('gdpa1',gd), (seq,glob), block('gdpa3',g3), block('aintibody',ai)]
    x = np.concatenate([a for a,_ in pairs])
    if x.shape[1] != 2:
        raise ValueError('Expected VH and VL only')
    return x.reshape(len(x),-1), np.concatenate([g for _,g in pairs])

def plm_features(out, frame):
    from run_unified_benchmark import extract_hf_plm, atomic_npz
    for key, model, paired in [('ESM2_650M','facebook/esm2_t33_650M_UR50D',False),
                               ('IgBert','Exscientia/IgBert',True)]:
        p = out/(key+'.npz')
        ids = frame.fv_sha256.to_numpy(dtype=str)
        if not p.exists():
            x = extract_hf_plm(model, frame.vh.tolist(), frame.vl.tolist(), paired=paired)
            atomic_npz(p, keys=ids, x=x)
        with np.load(p, allow_pickle=False) as z:
            if not np.array_equal(z['keys'],ids):
                raise ValueError('Mismatched PLM rows')
            yield key, z['x']

def fit(args):
    root, out = args.data_dir, args.out_dir
    frames = load_data(root)
    gd, sh, g3, ai = frames
    all_rows = pd.concat(frames, ignore_index=True)
    files = list(SRC.rglob('*.py')) + [root/(k+'.csv') for k in
        ('gdpa1_train','shehata_features','shehata_labels','gdpa3_panel','aintibody_panel')]
    if args.cache_dir:
        files += [root/'shehata_inputs.npz']
        for f, name in [(gd,'gdpa1'),(ai,'aintibody'),(g3,'gdpa3')]:
            for k in f.fv_sha256.unique():
                for channel in ['seq','views']:
                    files.append(args.cache_dir/name/channel/(k+'.json'))
    versions = dict(python=platform.python_version(),numpy=np.__version__,sklearn=sklearn.__version__)
    if args.plm:
        import torch, transformers
        versions.update(torch=str(torch.__version__),transformers=transformers.__version__,
                        accelerator='cuda' if torch.cuda.is_available() else 'cpu')
    guard(out, dict(files=fingerprint(files), plm=args.plm, versions=versions,
                    ids=all_rows.sample_id.tolist()))
    n, start = len(gd), len(gd)+len(sh)
    source = np.r_[np.zeros(n,int),np.ones(len(sh),int)]
    words = (all_rows.vh+'*'+all_rows.vl).to_numpy()
    bp = np.vstack([biophys_vector(h,l) for h,l in zip(all_rows.vh,all_rows.vl)])
    designs = {'BioPhys_Ridge':bp, 'Kmer_Ridge':np.empty((len(bp),0)), 'BioPhys_Kmer_Ridge':bp}
    if args.cache_dir:
        seq, glob = cached_sequence(root,args.cache_dir,frames)
        designs.update(AbLang2_SeqOnly=seq, AbLang2_PlusGlobal=np.column_stack([seq,glob]))
    if args.plm:
        designs.update(plm_features(out, all_rows))
    meta = np.stack([all_rows.isotype == i for i in ('IgG1','IgG2','IgG4')] +
                    [all_rows.light_isotype == i for i in ('Kappa','Lambda')],axis=1).astype('f')
    for endpoint in ('hic','tm2'):
        # HIC external predictions for both panels share the exact same fitted estimator.
        end = len(all_rows) if endpoint=='hic' else start+len(g3)
        idx = np.r_[np.arange(n), np.arange(start,end)]
        pred = all_rows.iloc[idx][['sample_id']].reset_index(drop=True)
        pred['benchmark'] = np.repeat(BENCH if endpoint=='hic' else BENCH[:2],
                                      [n,len(g3),len(ai)] if endpoint=='hic' else [n,len(g3)])
        if endpoint=='hic':
            pred['Rule_GRAVY'],pred['Rule_WimleyWhite'] = bp[idx,19],bp[idx,20]
        y = all_rows[endpoint].to_numpy(float)
        for dose in ([0,len(sh)] if endpoint=='hic' else [0]):
            for name, x in list(designs.items()) + ([('Thermal_Cat',meta)] if endpoint=='tm2' else []):
                label = f'D{dose}_{name}' if endpoint=='hic' else name
                oof, ext = np.full(n,np.nan), []
                for f in range(5):
                    tr = np.flatnonzero((gd.fold.to_numpy()!=f) & np.isfinite(y[:n]))
                    te = np.flatnonzero(gd.fold.to_numpy()==f)
                    groups = gd.fold.to_numpy()[tr]
                    if dose:
                        tr = np.r_[tr,np.arange(n,start)]
                        groups = np.r_[groups,groups_for_fold(sh.cluster.to_numpy(),f)]
                    target = np.r_[te,np.arange(start,end)]
                    if np.intersect1d(tr,target).size:
                        raise ValueError('Overlapping split')
                    part = out/f'{endpoint}_{label}_fold{f}.json'
                    if part.exists():
                        item = json.loads(part.read_text())
                        if item['test'] != target.tolist() or item['train'] != tr.tolist():
                            raise ValueError('Incompatible split')
                        p = np.asarray(item['pred'])
                    else:
                        if name=='Thermal_Cat':
                            alpha = 1.
                            p = Ridge(alpha=alpha).fit(x[tr],y[tr]).predict(x[target])
                        else:
                            km = (words[tr],words[target]) if 'Kmer' in name else ()
                            p, alpha = nested_ridge(x[tr], y[tr], source[tr], groups, x[target], *km)
                        save_json(part,dict(train=tr.tolist(),test=target.tolist(),alpha=alpha,pred=p.tolist()))
                    oof[te] = p[:len(te)]
                    ext.append(p[len(te):])
                pred[label] = np.r_[oof,np.mean(ext,axis=0)]
                print(endpoint,label,'done',flush=True)
        if not np.isfinite(pred.iloc[:,2:].to_numpy()).all():
            raise ValueError('Invalid predictions')
        csv(out/(endpoint+'_pred.csv'),pred)
    save_json(out/'lock.json',{n:digest(out/n) for n in ('hic_pred.csv','tm2_pred.csv','run.json')})

def report(blocks, names, endpoint, bench, subset, reps, rng, rows):
    pieces = []
    for _, b in blocks:
        pieces.append(metrics(b[endpoint].to_numpy(), {m:b[m].to_numpy() for m in names},
            b.cluster.to_numpy(), .2, 1 if endpoint=='hic' else -1, reps, rng))
    reference = 'D310_BandedRidge' if endpoint=='hic' else 'Thermal_Cat'
    for met in ['rho','hits','precision','enrichment','selected_mean','mae']:
        if met=='mae' and bench=='aintibody_ext':
            continue
        op = np.sum if met=='hits' else np.mean
        vals = {m:op([p[m][met] for p in pieces],axis=0) for m in names
                if not (met=='mae' and m.startswith('Rule_'))}
        pairs = [(reference,m) for m in vals if m!=reference and reference in vals]
        for m in vals:
            if m.startswith('D310_'):
                pairs.append((m,m.replace('D310_','D0_')))
            if m.endswith('PlusGlobal'):
                pairs.append((m,m.replace('PlusGlobal','SeqOnly')))
        final = {**vals, **{a+' - '+b:vals[a]-vals[b] for a,b in pairs if b in vals}}
        for key,val in final.items():
            if not np.isfinite(val[0]):
                continue
            rows.append(dict(endpoint=endpoint,benchmark=bench,subset=subset,metric=met,
                        n=sum(len(b) for _,b in blocks),model=key,**estimate(val)))

def score(args):
    out, root = args.out_dir,args.data_dir
    if args.boot_reps < 1:
        raise ValueError('Positive bootstrap count required')
    for n,h in json.loads((out/'lock.json').read_text()).items():
        if digest(out/n)!=h:
            raise ValueError('Prediction lock changed')
    frozen = json.loads((out/'run.json').read_text())['files']
    for n in ['gdpa1_train.csv','gdpa3_panel.csv','aintibody_panel.csv']:
        if frozen.get(str(root/n)) != digest(root/n):
            raise ValueError('Changed evaluation inputs. Repeat fitting in a new folder.')
    gd = pd.read_csv(root/'gdpa1_train.csv')
    g3 = pd.read_csv(root/'gdpa3_labels.csv')
    ai = pd.read_csv(root/'aintibody_scoring.csv')
    ai = ai[ai.groupby('sample_id').bucket.transform('nunique')==1]
    rng = np.random.default_rng(31243)
    rows = []
    for endpoint in ['hic','tm2']:
        table = pd.read_csv(out/(endpoint+'_pred.csv'))
        if endpoint=='hic' and (root/'anchors.csv').exists():
            table = table.merge(pd.read_csv(root/'anchors.csv'),on=['sample_id','benchmark'],
                                how='left',validate='1:1')
        for bench, p in table.groupby('benchmark'):
            truth = dict(zip(BENCH,[gd,g3,ai]))[bench]
            b = truth.merge(p,on='sample_id',validate='1:1')
            if len(b)!=len(truth) or b[p.columns].isna().any().any():
                raise ValueError(f'Unmatched predictions for {bench}')
            b = b.dropna(subset=[endpoint]).copy()
            if bench!='aintibody_ext':
                b['cluster'] = b.fv_sha256
            for subset in (['all','exclude_near'] if bench=='gdpa3_ext' and 'near' in b else
                           ['unique_bucket'] if bench=='aintibody_ext' else ['all']):
                frame = b[b.near==0] if subset=='exclude_near' else b
                blocks = (list(frame.groupby('fold')) if bench=='gdpa1_cv' else
                          list(frame.groupby('bucket')) if bench=='aintibody_ext' else [(0,frame)])
                report(blocks,list(p.columns[2:]),endpoint,bench,subset,args.boot_reps,rng,rows)
    result = pd.DataFrame(rows)
    csv(out/'scores.csv',result)
    save_json(out/'score_manifest.json',dict(reps=args.boot_reps,sha=digest(out/'scores.csv'),
              files=fingerprint(list(root.glob('*.csv'))+list(SRC.rglob('*.py')))))
    print(result.query("metric=='rho' and subset!='exclude_near' and not model.str.contains(' - ')",engine='python')
          [['benchmark','endpoint','model','value','low','high']].to_string(index=False))

def formal(args):
    import torch, features, fit as netfit, learn, models3
    from run_unified_benchmark import SEEDS_20, train_dualview, ridge_49
    root,out = args.data_dir,args.out_dir
    torch.set_num_threads(2)
    gd, sh, *_ = load_data(root)
    gd = gd.assign(cluster=gd.fv_sha256,near=0)
    sh = sh.assign(tm2=np.nan)
    features.CACHE = args.cache_dir/'gdpa1'
    x = netfit.arrays(gd,features.load(gd))
    with np.load(root/'shehata_inputs.npz',allow_pickle=False) as z:
        cut = np.cumsum(z['lengths'])[:-1]
        take = pd.Index(z['keys']).get_indexer(sh.fv_sha256)
        if (take<0).any():
            raise ValueError('Missing Shehata keys')
        res,gr = np.split(z['res'],cut,axis=1),np.split(z['group'],cut)
        b = netfit.arrays(sh,[z['seq'][take],z['local'][take],z['glob'][take],
            [res[i] for i in take],[gr[i] for i in take],z['regions'][take],z['support'][take]])
    d = learn.join(x,b)
    frame = pd.concat([gd,sh],ignore_index=True)
    src = np.r_[np.zeros(len(gd),int),np.ones(len(sh),int)]
    seeds = SEEDS_20[:args.seeds]
    guard(out,dict(ids=frame.sample_id.tolist(),seeds=seeds,perms=args.perms,torch=str(torch.__version__),
        files=fingerprint(list(SRC.rglob('*.py'))+list(features.CACHE.glob('*/*.json'))+
        [root/n for n in ['gdpa1_train.csv','shehata_inputs.npz','shehata_features.csv','shehata_labels.csv']])))
    ridge = pd.Series(index=gd.sample_id,dtype=float)
    for f in range(5):
        _,tr,te,groups = next(v for v in models3.subsets(frame,src,f,0) if v[0]==310)
        ridge.loc[gd.sample_id.to_numpy()[te]] = ridge_49(d,src,tr,te,groups)[0]
    null = permutation_test(frame,d,src,ridge,seeds,args.perms,out,train_dualview)
    csv(out/'null.csv',null)
    print((out/'permutation.json').read_text())

if __name__=='__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('step',choices=['fit','score','permutation'])
    ap.add_argument('--data-dir',type=Path,required=True)
    ap.add_argument('--out-dir',type=Path,required=True)
    ap.add_argument('--cache-dir',type=Path)
    ap.add_argument('--plm',action='store_true')
    ap.add_argument('--boot-reps',type=int,default=10000)
    ap.add_argument('--seeds',type=int,choices=[1,5,20],default=20)
    ap.add_argument('--perms',type=int,default=50)
    args = ap.parse_args()
    if args.step=='permutation' and not args.cache_dir:
        ap.error('permutation requires --cache-dir')
    with threadpool_limits(limits=2):
        {'fit':fit,'score':score,'permutation':formal}[args.step](args)
