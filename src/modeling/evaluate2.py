"""Fixed-prediction paired cluster bootstrap. Row zero is the original sample."""
import numpy as np
import pandas as pd

def metrics(y,p,clusters,fraction,sign,reps,rng):
    keys,inv=np.unique(clusters,return_inverse=True)
    k=len(keys)
    w=np.vstack([np.ones(len(y)),rng.multinomial(k,np.ones(k)/k,size=reps)[:,inv]])
    size=w.sum(1,keepdims=True)
    seats=np.ceil(fraction*size)
    def ranks(x):
        x=x*sign
        low=w@(x[:,None]<x)
        tied=w@(x[:,None]==x)
        center=low+.5*tied-.5*size
        scale=np.sqrt((center**2*w).sum(1,keepdims=True))
        normalized=np.divide(center,scale,out=np.full_like(center,np.nan),where=scale>0)
        top=np.clip((seats-low)/np.maximum(1,tied),0,1)
        return normalized,top
    truth,top=ranks(y)
    out={}
    for m,x in p.items():
        assert np.isfinite(x).all()
        r,s=ranks(x)
        hits=(top*s*w).sum(1)
        out[m]=dict(rho=(truth*r*w).sum(1),mae=w@abs(y-x)/size[:,0],hits=hits,
                   precision=hits/seats[:,0],enrichment=hits*size[:,0]/seats[:,0]**2,
                   selected_mean=(w*s)@y/seats[:,0],seats=seats[:,0])
    return out

def estimate(v):
    v=np.asarray(v)
    ci=np.nanquantile(v[1:],[.025,.975]) if len(v)>1 else [np.nan,np.nan]
    return dict(value=v[0],low=ci[0],high=ci[1],valid=int(np.isfinite(v[1:]).sum()))

def report(data,external,reps=10000):
    rng=np.random.default_rng(260214)
    scores=[];diff=[];folds=[]
    base=data.drop_duplicates('sample_id').set_index('sample_id')
    if external:
        subsets={'all':base,'no_near':base[base.near==0]}
        for key in ['light_isotype','source_group']:
            subsets.update({key+'='+str(a):b for a,b in base.groupby(key)})
    else:subsets={'all':base,'IgG1':base[base.isotype=='IgG1']}
    for e in (['hic'] if external else ['hic','tm2']):
        p=data.pivot(index='sample_id',columns='model',values=e+'_pred')
        for label,rows in subsets.items():
            rows=rows.dropna(subset=[e])
            for frac in ([.2,.1,.3] if external and label=='all' else [.2]):
                blocks=[]
                info=dict(endpoint=e,subset=label,fraction=frac,n=len(rows),clusters=rows.cluster.nunique())
                repeat=reps if frac==.2 and (not external or label in ('all','no_near')) else 0
                for f,b in ([(0,rows)] if external else rows.groupby('fold')):
                    block=metrics(b[e].values,{m:p.loc[b.index,m].values for m in p},b.cluster.values,
                                  frac,1 if e=='hic' else -1,repeat,rng)
                    blocks.append(block)
                    for m,x in block.items():
                        vals={k:v[0] for k,v in x.items() if not (external and k=='mae')}
                        folds.append(dict(**info,outer=f,model=m,fold_n=len(b),**vals))
                assert len(blocks)==(1 if external else 5)
                stat={}
                for m in p:
                    stat[m]={}
                    for key in blocks[0][m]:
                        if external and key=='mae':continue
                        op=np.sum if key in ('hits','seats') else np.mean
                        v=op([x[m][key] for x in blocks],axis=0)
                        stat[m][key]=v
                        scores.append(dict(**info,model=m,metric=key,**estimate(v)))
                pairs=([('M5_C','M5_A'),('M5_C','B2'),('M5_C','M5_B'),('M5_F','M5_C'),
                        ('M3','B2'),('M4_mix','M5_C')] if external else
                       [('mixed_'+m,'base_'+m) for m in ['M5_A','B2','M5_B','M5_C','M5_F','M3']]+
                       [(a+'_'+l,a+'_'+r) for a in ['mixed','base'] for l,r in [('M5_C','M5_A'),('M5_C','M5_B'),('M5_F','M5_C'),('M3','B2')]]+
                       [(a+'_'+m,'base_'+m) for a in ['matched','half','three_quarters'] for m in ['M5_A','B2','M5_B']])
                for key in stat[next(iter(stat))]:
                    if key=='seats':continue
                    def add(tag,v):
                        diff.append(dict(**info,contrast=tag,metric=key,**estimate(v)))
                    for l,r in pairs:
                        if l in stat and r in stat:add(l+' - '+r,stat[l][key]-stat[r][key])
                    if not external:
                        for l,r in [('M5_F','M5_C'),('M3','B2')]:
                            def gain(m):return stat['mixed_'+m][key]-stat['base_'+m][key]
                            add('gain_'+l+' - gain_'+r,gain(l)-gain(r))
    return dict(scores=pd.DataFrame(scores),contrasts=pd.DataFrame(diff),folds=pd.DataFrame(folds))
