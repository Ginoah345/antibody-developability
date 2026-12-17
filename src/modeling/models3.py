"""Fixed GDPa1 outer folds. All supervised operations take explicit training indices."""
from itertools import product
import numpy as np
import torch
from sklearn.linear_model import Ridge
import learn as old
import fit,network,residual

SEEDS=(11,29,47,71,97)
GRID=list(product((1.,10.,100.),(.01,.1,1.,10.)))

def subsets(df,src,f,rep):
    tr,te,groups=old.training_indices(df,src,f,'full')
    g=tr[src[tr]==0]
    ext=tr[src[tr]==1]
    assert len(ext)==310 and not df.near.values[ext].any()
    cl=df.cluster.to_numpy()
    ids=np.random.default_rng(31700+rep).permutation(np.unique(cl[ext]))
    blocks=[ext[cl[ext]==k] for k in ids]
    order=np.concatenate(blocks)
    sizes=np.r_[0,np.cumsum([len(b) for b in blocks])]
    for dose in (0,78,155,233,310):
        stop=sizes[np.argmin(abs(sizes-dose))]
        use=np.sort(np.r_[g,order[:stop]])
        assert not set(cl[use])&set(cl[te]) and set(groups[use])==set(range(5))-{f}
        yield dose,use,te,groups

def cases():
    for rep in range(5):
        for n in ([0,78,155,233,310] if not rep else [78,155,233]):
            for arm in (['equal','row'] if n else ['equal']):
                yield rep,n,arm
    for a in ['fixed_stats','stats_only','fixed_mass']:
        yield 0,310,a

def indices(tr,src,arm):
    g=tr[src[tr]==0]
    return (g if arm=='stats_only' else tr,g if arm=='fixed_stats' else tr)

def ridge(d,src,tr,te,groups,arm):
    # Labels and prediction units are always estimated inside this split.
    def solve(available,test,grid):
        use,norm=indices(available,src,arm)
        y=d['y'][:,0].astype(float)
        use=use[np.isfinite(y[use])]
        norm=norm[np.isfinite(y[norm])]
        assert not np.intersect1d(available,test).size
        mu,sd=old.transform(d['y'],src,use)
        y=(y-mu[:,0])/sd[:,0]
        x,g,_=residual.design(d,norm)
        a,c=np.unique(src[use],return_counts=True)
        w=np.ones(len(use))
        if arm!='row':
            mass=(src[use]==0).sum() if arm=='fixed_mass' else len(use)
            for k,b in zip(a,c):w[src[use]==k]=mass/(len(a)*b)
        err=[]
        for alpha,ratio in grid:
            z=np.column_stack((g,x*ratio))
            reg=Ridge(alpha=alpha,solver='lsqr').fit(z[use],y[use],sample_weight=w)
            p=reg.predict(z[test])
            if len(grid)==1:return p*sd[test,0]+mu[test,0]
            err.append(np.mean([abs(p-y[test])[src[test]==k].mean() for k in np.unique(src[test])]))
        return err
    errors=[]
    for k in np.unique(groups[tr]):
        ix,va=tr[groups[tr]!=k],tr[groups[tr]==k]
        if arm=='stats_only':va=va[src[va]==0]
        va=va[np.isfinite(d['y'][va,0])]
        errors.append(solve(ix,va,GRID))
    best=GRID[np.argmin(np.mean(errors,axis=0))]
    return solve(tr,te,[best]),dict(alpha=best[0],ratio=best[1],validation=np.mean(errors,0).tolist())

def parts(d,src,tr,te,arm):
    use,norm=indices(tr,src,arm)
    assert not np.intersect1d(tr,te).size
    # Split only on rows allowed for fitting feature statistics. Other inputs
    # are transformed as validation rows, then reassembled for the loss.
    extra=np.setdiff1d(use,norm)
    x,v,*_=network.split(d,norm,np.r_[extra,te])
    loc=np.searchsorted(norm,use)
    if len(extra):
        loc=np.argsort(np.r_[norm,extra])
        x={k:torch.cat([a,v[k][:len(extra)]])[loc] for k,a in x.items()}
        v={k:a[len(extra):] for k,a in v.items()}
    elif not np.array_equal(norm,use):
        x={k:a[loc] for k,a in x.items()}
    if '_width' in d:
        for k in ('mask','res'):
            x[k]=x[k][:,:,:,:d['_width'],:].contiguous()
    mu,sd=old.transform(d['y'],src,use)
    y=torch.tensor((d['y'][use]-mu[use])/sd[use],dtype=torch.float32)
    comps=[]
    for a in np.unique(src[use]):
        target=y.clone()
        target[src[use]!=a]=float('nan')
        comps+=fit.pairs(target,x['meta'],False,x['support'])
    w=[]
    for t,valid,i,j,*_ in comps:
        assert np.array_equal(src[use][i.numpy()],src[use][j.numpy()])
        w.append(.5*int(valid.sum())/int(torch.isfinite(y[:,t]).sum()) if arm=='row'
                 else .5/sum(c[0]==t for c in comps))
    assert abs(sum(w)-1)<1e-7
    return use,(x,v,network.stats(x),y,mu,sd,comps,w)

def series(d,src,tr,te,groups,arm,local=False):
    a,par=ridge(d,src,tr,te,groups,arm)
    use,full=parts(d,src,tr,te,arm)
    if local:
        assert arm=='equal'
        oof=np.full((len(SEEDS),len(tr),4,2),np.nan)
        for k in np.unique(groups[tr]):
            held=groups[tr]==k
            va=tr[held]
            train,inner=parts(d,src,tr[~held],va,arm)
            for j,s in enumerate(SEEDS):
                oof[j,held]=old.train('B2',s,inner,train,va)[0]
        assert np.isfinite(oof).all()
    for j,s in enumerate(SEEDS):
        b,_=old.train('B2',s,full,use,te)
        res={'A':a,'B2':b[:,0,0],'B':(a+b[:,0,0])/2}
        if local:
            corr,_=old.train('local',s,full,use,te,oof[j],b)
            res['C']=(a+corr[:,0,0])/2
        yield s,res,par

def category(d,ix,te):
    y=d['y'][:,1].astype(float)
    assert not np.intersect1d(ix,te).size and np.isfinite(y[ix]).all()
    return Ridge(alpha=1.).fit(d['meta'][ix],y[ix]).predict(d['meta'][te])

def thermal(d,tr,te,groups):
    # T3 residual targets are re-created at each nesting level.
    y=d['y'][:,1].astype(float)
    tr=tr[np.isfinite(y[tr])]
    def solve(ix,va):
        assert not np.intersect1d(ix,va).size
        anchor=category(d,ix,va)
        oof=np.full(len(ix),np.nan)
        for k in np.unique(groups[ix]):
            b=groups[ix]==k
            oof[b]=category(d,ix[~b],ix[b])
        assert np.isfinite(oof).all()
        x,g,_=residual.design(d,ix,True)
        z=np.column_stack((g,x))
        cand={}
        pooled,glob,_=residual.design(d,ix)
        for alpha,ratio in GRID:
            design=np.column_stack((glob,pooled*ratio))
            cand['A_tm',alpha,ratio]=Ridge(alpha=alpha,solver='lsqr').fit(design[ix],y[ix]).predict(design[va])
        for alpha in (1.,10.,100.,1000.):
            def pred(t):return Ridge(alpha=alpha,solver='lsqr').fit(z[ix],t).predict(z[va])
            cand['T2',alpha,1.]=pred(y[ix])
            delta=pred(y[ix]-oof)
            for weight in (0.,.25,.5,1.):cand['T3',alpha,weight]=anchor+weight*delta
        return cand
    scores=[]
    for k in np.unique(groups[tr]):
        ix,va=tr[groups[tr]!=k],tr[groups[tr]==k]
        scores.append({h:abs(v-y[va]).mean() for h,v in solve(ix,va).items()})
    cand=solve(tr,te)
    iso=d['meta'][:,:3].argmax(1)
    avg={i:y[tr[iso[tr]==i]].mean() for i in np.unique(iso[tr])}
    out={'T0':np.array([avg.get(i,y[tr].mean()) for i in iso[te]]),'T1':category(d,tr,te)}
    par={}
    for name in ('T2','T3','A_tm'):
        h=min((h for h in cand if h[0]==name),key=lambda h:np.mean([s[h] for s in scores]))
        par[name]=h[1:]
        out[name]=cand[h]
    return out,par

def neural(d,src,tr,te,arm,seed,task,adapt):
    use,p=parts(d,src,tr,te,arm)
    x,v,scale,y,mu,sd,comp,w=p
    torch.manual_seed(seed)
    model=network.Net('B2',x['seq'].shape[-1],8)
    # Only the Shehata training branch has a learned shift and log-scale.
    # GDPa1 and an unseen source always use the reference head.
    offset=torch.nn.Parameter(torch.zeros(2))
    opt=torch.optim.AdamW(list(model.parameters())+([offset] if adapt else []),lr=.003,weight_decay=.01)
    mask=torch.tensor(src[use],dtype=torch.float32)
    for _ in range(network.EPOCHS):
        opt.zero_grad(set_to_none=True)
        out,_=model(x,scale)
        if adapt:
            def adjust(t):
                h=t[:,0]+mask*(offset[0]+.5*offset[1].tanh()*t[:,0])
                return torch.stack([h,t[:,1]],1)
            out=tuple(adjust(t) for t in out[:4])+(out[4],)
        loss=sum(a*(1 if task is None else 2)*fit.objective(out,y,[c],'B2')
                 for a,c in zip(w,comp) if task is None or c[0]==task)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
    with torch.no_grad():
        out,_=model.eval()(v,scale)
        return out[0].numpy()*sd[te]+mu[te],offset.detach().tolist()

def m6(d,src,tr,te,groups,arm='equal'):
    a,par=ridge(d,src,tr,te,groups,arm)
    for seed in SEEDS:
        h,_=neural(d,src,tr,te,arm,seed,0,False)
        corrected,cal=neural(d,src,tr,te,arm,seed,0,True)
        shared,aux=neural(d,src,tr,te,arm,seed,None,True)
        yield seed,{'solo':(a+h[:,0])/2,'M6':(a+corrected[:,0])/2,
                    'shared':(a+shared[:,0])/2,'M6_neural':corrected[:,0]},shared[:,1],dict(**par,cal=cal,shared=aux)
