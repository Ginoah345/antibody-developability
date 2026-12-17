"""Frozen inference and source-balanced fitting on a common tensor layout."""
from itertools import product
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from sklearn.linear_model import Ridge
import fit,network as net,residual as rr
from run_stage import check

ENDS=('hic','tm2')
SEEDS=rr.SEEDS
PRED=['hic_pred','tm2_pred']
PRIMARY=('M5_A','B2','M5_B','M5_C','M5_F','M3')
def join(a,b):
    assert a.keys()==b.keys()
    def pad(x):
        n=max(a['mask'].shape[3],b['mask'].shape[3])-x.shape[3]
        return np.pad(x,[(0,0)]*3+[(0,n),(0,0)])
    return {k:np.concatenate([pad(t[k]) if k in ('res','mask') else t[k] for t in (a,b)]) for k in a}

def table(df,mode,seed,p):
    check(np.isfinite(p).all() and p.shape==(len(df),2),mode)
    return df[['sample_id']].assign(model=mode,seed=seed,hic_pred=p[:,0],tm2_pred=p[:,1])

def mix(pred):
    for name,source in [('M5_B','B2'),('M5_C','local'),('M4_mix','M4')]:
        if source in pred:pred[name]=(pred['M5_A']+pred[source])/2
    return pred

def replay(data,tr,te,df,f,z4,z5):
    parts=net.split(data,tr,te)
    linear=[]
    for t,e in enumerate(ENDS):
        with np.load(z5.open(f'result/linear/M5_A_{f}_{e}.npz')) as p:
            # StandardScaler transforms the sequence block in place in float32.
            x=data['seq'][te,:2].reshape(len(te),-1).copy()
            x-=p['xmean']
            x/=p['xscale']
            g=(data['glob'][te].mean(1).astype(float)-p['gmean'])/p['gscale']
            design=np.column_stack((g,x*float(p['seq_scale'])))
            linear.append(design@p['coef']+p['intercept'])
    fixed=np.column_stack(linear)
    def load(z,name):
        with z.open('result/weights/'+name+'.pt') as fp:
            return torch.load(fp,map_location='cpu',weights_only=True)
    old=load(z4,f'fold{f}')
    heads=load(z5,f'M5_F_{f}')
    rows=[]
    dim=data['seq'].shape[-1]
    for s in SEEDS:
        pred={'M5_A':fixed}
        base=None
        for m in ('B2','M3','local','M4'):
            w,state=old[m,s,None]
            assert w==8
            model=net.Net(m,dim,w)
            model.load_state_dict(state)
            p=net.predict(model.eval(),parts,base)[0]
            if m=='B2':base=p
            pred[m]=p[:,0]
        head=rr.Head('M5_F',dim)
        head.load_state_dict(heads[s])
        pred['M5_F']=fixed+rr.correction(head.eval(),parts[:5])
        rows.extend(table(df.iloc[te],k,s,p) for k,p in mix(pred).items())
    return pd.concat(rows,ignore_index=True).assign(outer=f)

def average(tab):
    return tab.groupby(['sample_id','model'],as_index=False)[PRED].mean()

def frozen(data,df,n,z4,z5):
    rows=[]
    for f in range(5):
        mask=(np.arange(len(df))<n)&(df.fold.to_numpy()!=f)
        rows.append(replay(data,np.flatnonzero(mask),np.flatnonzero(~mask),df,f,z4,z5))
        print('FOLD replay',f,flush=True)
    tab=pd.concat(rows,ignore_index=True)
    per=tab.groupby(['sample_id','model','outer'],as_index=False)[PRED].mean()
    g=per[per.sample_id.isin(df.sample_id[:n])]
    ext=per[~per.sample_id.isin(df.sample_id[:n])]
    check(len(g)==9*n and len(ext)==9*(len(df)-n)*5,'frozen coverage')
    orig=pd.read_csv(z5.open('result/tables/fit_oof.csv'))
    matched=g.merge(orig,on=['sample_id','model'],validate='1:1',suffixes=('','_old'))
    check(len(matched)==len(g),'OOF join')
    a=matched[PRED].values
    b=matched[[c+'_old' for c in PRED]].values
    np.testing.assert_allclose(a,b,atol=3.e-5,rtol=1.e-6)
    err=np.abs(a-b).max(0).tolist()
    return tab,average(ext),orig[orig.model.isin(PRIMARY)][['sample_id','model',*PRED]],err

def transform(y,src,tr):
    # Rows from the second source have no Tm2. Use GDPa1 units for that output.
    assert np.isnan(y[src==1,1]).all()
    mu=np.zeros((2,2))
    sd=np.ones((2,2))
    for t in range(2):
        for a in range(2-t):
            v=y[tr[src[tr]==a],t].astype(float)
            if len(v):
                mu[a,t],sd[a,t]=np.nanmean(v),max(1.e-5,np.nanstd(v))
    mu[1,1],sd[1,1]=mu[0,1],sd[0,1]
    return mu[src],sd[src]

def scaled(data,src,tr,te):
    x,v,_,_,_,scale=net.split(data,tr,te)
    mu,sd=transform(data['y'],src,tr)
    y=torch.from_numpy(((data['y'][tr]-mu[tr])/sd[tr]).astype('f'))
    comps=[]
    for a in np.unique(src[tr]):
        masked=y.clone()
        masked[src[tr]!=a]=float('nan')
        comps.extend(fit.pairs(masked,x['meta'],False,x['support']))
    for t,_,i,j,*_ in comps:
        assert np.array_equal(src[tr][i.numpy()],src[tr][j.numpy()])
    weights=[.5/sum(c[0]==t for c in comps) for t,*_ in comps]
    assert abs(sum(weights)-1)<1e-8
    return x,v,scale,y,mu,sd,comps,weights

def train(mode,seed,parts,tr,te,anchor=None,test=None):
    x,v,scale,y,mu,sd,comps,weights=parts
    is_f=mode=='M5_F'
    torch.manual_seed(seed)
    dim=x['seq'].shape[-1]
    model=rr.Head(mode,dim) if is_f else net.Net(mode,dim,8)
    opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.01)
    def normalize(value,ix):
        if value is None:return None
        return net.normalize(value,mu[ix] if is_f else mu[ix,None],sd[ix] if is_f else sd[ix,None])
    tr_base=normalize(anchor,tr)
    trace=[]
    for epoch in range(net.EPOCHS):
        opt.zero_grad(set_to_none=True)
        if is_f:
            delta=model(x)
            out=tr_base+delta
        else:
            out,delta=model(x,scale,tr_base)
        if epoch==0 and delta is not None:assert torch.count_nonzero(delta)==0
        loss=0.
        for w,c in zip(weights,comps):
            if is_f:
                t,valid,i,j,sign,_=c
                term=F.huber_loss(out[valid,t],y[valid,t])
                if len(i):term=term+.25*F.softplus(-(out[i,t]-out[j,t])*sign).mean()
            else:term=fit.objective(out,y,[c],net.lossname(mode))
            loss=loss+w*term
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        if epoch in (0,11,23,net.EPOCHS-1):trace.append((epoch+1,float(loss.detach()),float(grad)))
        opt.step()
    model.eval()
    with torch.no_grad():
        if is_f:p=test+model(v).numpy()*sd[te]
        else:
            out,_=model(v,scale,normalize(test,te))
            p=torch.stack(out[:4],1).numpy()*sd[te,None]+mu[te,None]
    assert np.isfinite(p).all()
    return p,dict(weights=model.state_dict(),trace=trace)

def ridge(data,src,tr,te,groups):
    """Tune on held groups, with train-side transforms for each candidate split."""
    pred=[]
    states={}
    for t in range(2):
        eligible=tr[np.isfinite(data['y'][tr,t])]
        grid=list(product((1.,10.,100.),(.01,.1,1.,10.)))
        def solve(ix,va,candidates):
            assert not np.intersect1d(ix,va).size
            mu,sd=transform(data['y'],src,ix) if t==0 else (np.zeros_like(data['y']),np.ones_like(data['y']))
            y=(data['y'][:,t].astype(float)-mu[:,t])/sd[:,t]
            x,g,par=rr.design(data,ix)
            u,cnt=np.unique(src[ix],return_counts=True)
            weights=np.zeros(len(ix))
            for a,c in zip(u,cnt):weights[src[ix]==a]=len(ix)/(len(u)*c)
            out=[]
            for alpha,r in candidates:
                z=np.column_stack((g,x*r))
                m=Ridge(alpha=alpha,solver='lsqr').fit(z[ix],y[ix],sample_weight=weights)
                p=m.predict(z[va])
                if len(candidates)==1:
                    state=dict(**par,alpha=alpha,seq_scale=r,coef=m.coef_,intercept=m.intercept_,
                               train=ix,mu=mu[:,t],sd=sd[:,t])
                    return p*sd[va,t]+mu[va,t],state
                out.append(np.mean([np.abs(y[va]-p)[src[va]==a].mean() for a in np.unique(src[va])]))
            return out
        folds=groups[eligible]
        errors=[solve(eligible[folds!=f],eligible[folds==f],grid) for f in np.unique(folds)]
        assert len(errors)>=2
        best=grid[np.argmin(np.mean(errors,axis=0))]
        p,state=solve(eligible,te,[best])
        states[ENDS[t]]=dict(**state,errors=np.array(errors))
        pred.append(p)
    return np.column_stack(pred),states

def fit_one(data,src,groups,tr,te,full=True):
    """A and seed-matched B2 anchors are re-estimated inside each outer split."""
    assert not np.intersect1d(tr,te).size and np.all(src[te]==0)
    states={'tr':tr,'te':te,'group':groups,'inner':{}}
    a,states['ridge']=ridge(data,src,tr,te,groups)
    if full:
        ar=np.full((len(tr),2),np.nan)
        br=np.full((len(SEEDS),len(tr),4,2),np.nan)
        for k in sorted(np.unique(groups[tr])):
            held=groups[tr]==k
            use,va=tr[~held],tr[held]
            assert not np.intersect1d(use,va).size
            pp=scaled(data,src,use,va)
            ar[held],pars=ridge(data,src,use,va,groups)
            item=dict(train=use,valid=va,ridge=pars)
            for j,s in enumerate(SEEDS):
                br[j,held],item[s]=train('B2',s,pp,use,va)
            states['inner'][int(k)]=item
        assert np.isfinite(ar).all() and np.isfinite(br).all()
        states.update(a_crossfit=ar,b_crossfit=br)
    parts=scaled(data,src,tr,te)
    pred={}
    for j,s in enumerate(SEEDS):
        pred[s]={'M5_A':a}
        b,states['B2',s]=train('B2',s,parts,tr,te)
        pred[s]['B2']=b[:,0]
        if full:
            pred[s]['M5_F'],states['M5_F',s]=train('M5_F',s,parts,tr,te,ar,a)
            for name,base,test in [('M3',None,None),('local',br[j],b)]:
                p,states[name,s]=train(name,s,parts,tr,te,base,test)
                pred[s][name]=p[:,0]
        mix(pred[s])
    return pred,states

def training_indices(df,src,f,level):
    """Group-preserving prefixes, always excluding the GDPa1 outer fold."""
    folds=df.fold.to_numpy()
    te=np.flatnonzero((src==0)&(folds==f))
    tr=np.flatnonzero(((src==0)&(folds!=f))|((src==1)&(df.near.to_numpy()==0)))
    groups=folds.copy()
    # Map the five external strata onto four inner folds by whole clusters.
    rng=np.random.default_rng(260214+int(f))
    external=tr[src[tr]==1]
    clusters=df.cluster.to_numpy()
    keys=list(rng.permutation(np.unique(clusters[external])))
    ids=[k for k in range(5) if k!=f]
    for j,k in enumerate(keys):
        groups[external[clusters[external]==k]]=ids[j%4]
    assert not (groups[tr]==f).any()
    if level!='full':
        frac={'half':.5,'three_quarters':.75,'matched':np.isfinite(df.hic.values[tr[src[tr]==0]]).sum()/np.isfinite(df.hic.values[tr]).sum()}[level]
        chosen=[]
        for a in (0,1):
            for k in ids:
                block=tr[(groups[tr]==k)&(src[tr]==a)]
                u=rng.permutation(np.unique(clusters[block]))
                chosen.extend(block[np.isin(clusters[block],u[:round(frac*len(u))])])
        tr=np.sort(chosen)
    assert not set(clusters[tr])&set(clusters[te])
    assert df.iloc[tr].assign(group=groups[tr]).groupby('cluster').group.nunique().max()==1
    return tr,te,groups
