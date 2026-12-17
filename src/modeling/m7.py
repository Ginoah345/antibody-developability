"""Training on the fixed retrospective GDPa1 folds. No third-panel inputs."""
import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
import models3 as m
import fit,network,residual

# (auxiliary loss weight, fraction of category component subtracted)
GRID=((.25,0.),(.5,0.),(.25,.5),(.5,.5),(.25,1.),(.5,1.))

def targets(d,src,tr,groups,mode,rep=0):
    """Build the auxiliary target only on measured, training-side GDPa1 rows."""
    ids=tr[(src[tr]==0)&np.isfinite(d['y'][tr,1])]
    labels=d['y'].copy()
    labels[:,1]=np.nan
    real=d['y'][ids,1].copy()
    stats={'measured':len(ids)}
    if mode=='category':
        # Same metadata => same target. No validation row enters this fit.
        real=Ridge(alpha=1.).fit(d['meta'][ids],real).predict(d['meta'][ids])
    elif mode=='shuffle':
        rng=np.random.default_rng(72830+rep)
        _,inv=np.unique(d['meta'][ids],axis=0,return_inverse=True)
        stats['eligible']=int((np.bincount(inv)[inv]>1).sum())
        for k in np.unique(inv):
            ix=np.flatnonzero(inv==k)
            real[ix]=real[rng.permutation(ix)]
        stats['changed']=int((real!=d['y'][ids,1]).sum())
    elif mode:
        # The baseline used to form a residual is always out of group.
        assert mode in (.5,1.)
        for k in np.unique(groups[ids]):
            held=groups[ids]==k
            real[held]-=mode*m.category(d,ids[~held],ids[held])
    labels[ids,1]=real
    return dict(d,y=labels),stats

def predict(d,src,tr,te,groups,weight=.5,mode=0.,mass=.5,rep=0,save=None):
    assert 0<=weight<1 and 0<mass<1 and not np.intersect1d(tr,te).size
    modified,info=targets(d,src,tr,groups,mode,rep)
    use,parts=m.parts(modified,src,tr,te,'equal')
    x,v,scale,y,mu,sd,comps,_=parts
    terms=[]
    for c in comps:
        task,valid=c[:2]
        k=np.unique(src[use][valid.numpy()])
        assert len(k)==1
        w=weight if task==1 else (1-weight)*(mass if k[0]==0 else 1-mass)
        if w:terms.append((w,c))
    assert abs(sum(t[0] for t in terms)-1)<1e-8
    result=[]
    for seed in m.SEEDS:
        torch.manual_seed(seed)
        net=network.Net('B2',x['seq'].shape[-1],8)
        opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01)
        for _ in range(network.EPOCHS):
            opt.zero_grad(set_to_none=True)
            out,_=net(x,scale)
            loss=sum(w*fit.objective(out,y,[c],'B2') for w,c in terms)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        with torch.no_grad():
            pred=net.eval()(v,scale)[0][0][:,0].numpy()*sd[te,0]+mu[te,0]
        result.append(pred)
        if save is not None:save[seed]=net.state_dict()
    result=np.array(result)
    assert np.isfinite(result).all()
    return result,info

def normalized(d,src,tr,te,groups):
    """Minimize weighted mean squared error plus lambda times squared norm."""
    grid=[(a/200.,r) for a,r in m.GRID]
    def fit_grid(ix,va,candidates):
        assert not np.intersect1d(ix,va).size
        ix=ix[np.isfinite(d['y'][ix,0])]
        x,g,_=residual.design(d,ix)
        mu,sd=m.old.transform(d['y'],src,ix)
        y=(d['y'][:,0].astype(float)-mu[:,0])/sd[:,0]
        w=.5/np.bincount(src[ix])[src[ix]]
        assert np.isclose(w.sum(),1.)
        scores=[]
        for alpha,ratio in candidates:
            z=np.column_stack([g,x*ratio])
            reg=Ridge(alpha=alpha,solver='lsqr').fit(z[ix],y[ix],sample_weight=w)
            pr=reg.predict(z[va])
            scores.append(pr*sd[va,0]+mu[va,0])
        return np.array(scores)
    errs=[]
    for k in np.unique(groups[tr]):
        ix=tr[groups[tr]!=k]
        va=tr[(groups[tr]==k)&(src[tr]==0)&np.isfinite(d['y'][tr,0])]
        errs.append(abs(fit_grid(ix,va,grid)-d['y'][va,0]).mean(1))
    best=grid[np.argmin(np.mean(errs,0))]
    fixed=(.05,.1)
    a,b=fit_grid(tr,te,[fixed,best])
    return a,b,dict(fixed=fixed,best=best,validation=np.mean(errs,0).tolist())

def mechanism(d,src,tr,te,groups,ref):
    a=ref['A']
    def mix(x):return (a+x)*.5
    base=predict(d,src,tr,te,groups)[0]
    single=predict(d,src,tr,te,groups,weight=0.)[0]
    np.testing.assert_allclose(mix(base),ref['B'],rtol=1e-5,atol=5e-5)
    np.testing.assert_allclose(mix(single),ref['solo'],rtol=1e-5,atol=5e-5)
    out={'E0':ref['B'],'E1':ref['solo'],'E5_mass':ref['mass']}
    log={'replay_max':float(np.max(abs(mix(base)-ref['B'])))}
    for name,opts in [('E2',dict(weight=0.,mass=.75)),('E3',dict(mode='category')),
                      ('E6_25',dict(weight=.25)),('E6_75',dict(weight=.75))]:
        raw,log[name]=predict(d,src,tr,te,groups,**opts)
        out[name]=mix(raw)
    for i in range(5):
        name='perm'+str(i)
        raw,log[name]=predict(d,src,tr,te,groups,mode='shuffle',rep=i)
        out[name]=mix(raw)
    out['E4']=np.mean([out['perm'+str(i)] for i in range(5)],axis=0)
    fixed,tuned,log['E5']=normalized(d,src,tr,te,groups)
    out['E5_fixed']=(fixed+base)/2
    out['E5_tuned']=(tuned+base)/2
    return out,{},log,{}

def candidate(d,src,tr,te,groups,ref):
    """Select task weight and residualization on inner GDPa1 HIC folds only."""
    rows=[]
    for k in np.unique(groups[tr]):
        ix=tr[groups[tr]!=k]
        va=tr[(groups[tr]==k)&(src[tr]==0)&np.isfinite(d['y'][tr,0])]
        assert not np.intersect1d(va,te).size
        a,_=m.ridge(d,src,ix,va,groups,'equal')
        row=[]
        for w,r in GRID:
            raw,_=predict(d,src,ix,va,groups,w,r)
            row.append(float(spearmanr((a+raw.mean(0))/2,d['y'][va,0]).statistic))
        assert np.isfinite(row).all()
        rows.append(row)
    score=np.mean(rows,axis=0)
    pick=int(np.argmax(score))
    plain=max((j for j,h in enumerate(GRID) if h[1]==0.),key=lambda j:score[j])
    # Deterministic all-GDPa1 T1 evaluated on the held-out fold.
    gd=tr[(src[tr]==0)&np.isfinite(d['y'][tr,1])]
    tm=m.category(d,gd,te)
    np.testing.assert_allclose(tm,ref['T1'][0],atol=5e-5,rtol=1e-5)
    weights={}
    chosen=predict(d,src,tr,te,groups,*GRID[pick],save=weights)[0]
    plain_pred=chosen if pick==plain else predict(d,src,tr,te,groups,*GRID[plain])[0]
    out={'B':ref['B'],'C':ref['C'],'solo':ref['solo'],'M7':(ref['A']+chosen)/2,
         'M7_raw':(ref['A']+plain_pred)/2,'M7_network':chosen}
    thermal={k:ref[k] for k in ['T1','T2','T3','shared_tm']}
    thermal['M7_tm']=np.broadcast_to(tm,ref['T1'].shape)
    return out,thermal,dict(grid=GRID,inner_rho=rows,picked=GRID[pick],plain=GRID[plain]),weights
