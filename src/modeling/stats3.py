"""Prediction-level inference only. Training repeats are never bootstrap observations."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from evaluate2 import metrics,estimate as base_estimate
def estimate(v):
    return base_estimate(v if np.isfinite(v[1:]).any() else v[:1])

def score(t,y,external=False,reps=10000):
    # t is one row per sample and model after averaging training seeds.
    rng=np.random.default_rng(314015)
    rows=[];folds=[];diff=[]
    models=sorted(t.model.unique())
    subsets={'all':t} if external else {'all':t,'IgG1':t[t.isotype=='IgG1']}
    if external:
        subsets['unique_bucket']=t[t.groupby('sample_id').bucket.transform('nunique')==1]
        subsets['strict']=subsets['unique_bucket'].query('strict==1')
    for subset,tab in subsets.items():
        tab=tab.dropna(subset=[y])
        blocks=[]
        for f,b in tab.groupby('bucket' if external else 'fold'):
            a=b.drop_duplicates('sample_id').set_index('sample_id')
            p=b.pivot(index='sample_id',columns='model',values='pred').loc[a.index,models]
            assert len(a)>=4 and np.isfinite(p.values).all()
            ps={m:p[m].to_numpy() for m in models}
            keys=a.cluster.to_numpy()
            count=0 if external and subset=='all' else reps
            block=metrics(a[y].values,ps,keys,.2,1 if y=='hic' else -1,count,rng)
            for m in models:
                if external:block[m].pop('mae')
                else:
                    i,j=np.triu_indices(len(a),1)
                    yv=a[y].to_numpy()
                    same=(a.isotype.values[i]==a.isotype.values[j])&(yv[i]!=yv[j])
                    i,j=i[same],j[same]
                    if len(i):
                        v=ps[m]
                        hit=.5+.5*np.sign(v[i]-v[j])*np.sign(yv[i]-yv[j])
                        block[m]['within_iso']=np.array([hit.mean()])
                folds.append(dict(endpoint=y,subset=subset,block=f,n=len(a),clusters=len(set(keys)),model=m,
                    **{k:v[0] for k,v in block[m].items()}))
            blocks.append(block)
        assert len(blocks)==5
        allstats={}
        for m in models:
            allstats[m]={}
            for k in blocks[0][m]:
                vals=np.asarray([b[m][k] for b in blocks])
                v=(np.sum if k in ['hits','seats'] else np.mean)(vals,axis=0)
                allstats[m][k]=v
                rows.append(dict(endpoint=y,subset=subset,n=tab.sample_id.nunique(),model=m,metric=k,**estimate(v)))
        sensitivity=[('D310_'+m,arm+'_'+m) for arm in ('stats_only','row','fixed_stats','fixed_mass') for m in ('A','B','B2')]
        for a,b in sensitivity+[('D310_B','D0_B'),('D310_A','D0_A'),('D310_C','D0_C'),('D310_B2','D0_B2'),
                    ('D310_C','D310_B'),('T3','T1'),('T3','T0'),('T4','T4_shared'),('T3','T2'),
                    ('M6','D310_B'),('M6','solo'),('M6','shared'),('M6','M6_fixed'),('M6','M6_neural'),
                    ('M6_T3','shared_tm'),('T3','A_tm'),('M6','D310_C')]:
            if a not in models or b not in models:continue
            for k,v in allstats[a].items():
                if k=='seats':continue
                diff.append(dict(endpoint=y,subset=subset,contrast=a+' - '+b,metric=k,**estimate(v-allstats[b][k])))
    return pd.DataFrame(rows),pd.DataFrame(folds),pd.DataFrame(diff)

def repeats(pred,info,boot=10000):
    """Fold-local score changes. Pairwise flip rates condition on original score gap."""
    data=pred.merge(info[['sample_id','fold','fv_sha256','hic']],on='sample_id',validate='m:1')
    rows=[];flips=[]; draws={}
    for (model,f),b in data.groupby(['model','fold']):
        p=b.pivot(index='sample_id',columns='view',values='pred')[[11,113,197]]
        y=b.drop_duplicates('sample_id').set_index('sample_id').loc[p.index,'hic'].to_numpy()
        assert len(p)==12 and np.isfinite(p.values).all()
        v=p.to_numpy()
        s=np.std(v,axis=1)
        err=np.abs(v[:,0]-y)
        seats=int(np.ceil(len(p)*.2))
        lists=[set(np.argsort(t,kind='stable')[:seats]) for t in v.T]
        i,j=np.triu_indices(len(p),1)
        d=v[i]-v[j]
        scale=max(v[:,0].std(),1e-8)
        rng=np.random.default_rng(315201+int(f))
        freq=rng.multinomial(len(p),np.ones(len(p))/len(p),size=boot)
        weight=freq[:,i]*freq[:,j]
        rev=(d[:,:1]*d[:,1:]<0).mean(1)
        # Half credit for a tied prediction in place of an ordered pair.
        rev+=.5*((d[:,:1]==0)^(d[:,1:]==0)).mean(1)
        swap=np.mean([len(lists[0]-l) for l in lists[1:]])
        for k,(lo,hi) in enumerate([(0,.05),(.05,.15),(.15,np.inf),(0,np.inf)]):
            ix=(abs(d[:,0])>=lo)&(abs(d[:,0])<hi)
            slot=draws.setdefault((model,['small','middle','large','all'][k]),np.zeros((2,boot)))
            slot[0]+=weight[:,ix]@rev[ix]
            slot[1]+=weight[:,ix].sum(1)
            flips.append(dict(model=model,fold=f,gap=['small','middle','large','all'][k],pairs=ix.sum(),sum_reversed=rev[ix].sum()))
        for u,sid in enumerate(p.index):
            rows.append(dict(model=model,fold=f,sample_id=sid,sd=s[u],error=err[u],standard_sd=s[u]/scale,
                   drift=abs(v[u,1:]-v[u,0]).mean(),swap=swap,gap=abs(v[u,0]-np.median(v[:,0]))))
    details=pd.DataFrame(rows)
    bins=pd.DataFrame(flips).groupby(['model','gap'],as_index=False)[['pairs','sum_reversed']].sum()
    bins['flip_rate']=bins.sum_reversed/bins.pairs
    for k,b in bins.iterrows():
        a,n=draws[b.model,b.gap]
        if (n>0).any():
            bins.loc[k,['low','high']]=np.quantile(a[n>0]/n[n>0],[.025,.975])
    results=[]
    for model,b in details.groupby('model'):
        rng=np.random.default_rng(315011)
        from scipy.stats import rankdata
        def corr(x,y):
            a=rankdata(x,axis=1);a-=a.mean(axis=1,keepdims=True)
            c=rankdata(y,axis=1);c-=c.mean(axis=1,keepdims=True)
            with np.errstate(invalid='ignore'):return (a*c).sum(1)/np.sqrt((a*a).sum(1)*(c*c).sum(1))
        block=[]
        for _,q in b.groupby('fold'):
            ix=np.vstack([np.arange(len(q)),rng.integers(len(q),size=(boot,len(q)))])
            block.append(corr(q.sd.values[ix],q.error.values[ix]))
        # Diagnostic at a fixed 75% retention, after removing the most unstable quarter.
        kept=np.mean([q.nsmallest(9,'sd').error.mean() for _,q in b.groupby('fold')])
        results.append(dict(model=model,n=len(b),MAE=b.error.mean(),MAE_keep75=kept,drift=b.drift.mean(),standard_sd=b.standard_sd.mean(),
                            changed_of_15=b.groupby('fold').swap.first().sum(),**estimate(np.mean(block,axis=0))))
    return details,bins,pd.DataFrame(results)
