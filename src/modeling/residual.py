"""GDPa1 only. All fitted transforms use the supplied training indices."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import fit
from run_stage import check

END=('hic','tm2')
SEEDS=(11,29,47,71,97)
MODES=('M5_D','M5_E','M5_F')
EPOCHS=36

def design(data,ix,pca=False):
    x=data['seq'][:,:2].reshape(len(data['y']),-1)
    sx=StandardScaler().fit(x[ix])
    x=sx.transform(x)
    params=dict(xmean=sx.mean_,xscale=sx.scale_)
    if pca:
        pc=PCA(n_components=64,svd_solver='full').fit(x[ix])
        x=pc.transform(x)
        params.update(pmean=pc.mean_,pcs=pc.components_)
    g=data['glob'].mean(1).astype(float)
    sg=StandardScaler().fit(g[ix])
    params.update(gmean=sg.mean_,gscale=sg.scale_)
    return x,sg.transform(g),params

def linear(data,ix,te,t,par,pca=False):
    y=data['y'][:,t].astype(float)
    ix=ix[np.isfinite(y[ix])]
    check(not np.intersect1d(ix,te).size,'overlapping fold')
    x,g,state=design(data,ix,pca)
    z=np.column_stack((g,x*par['seq_scale']))
    m=Ridge(alpha=par['alpha'],solver='lsqr').fit(z[ix],y[ix])
    state.update(coef=m.coef_,intercept=m.intercept_,**par)
    return m.predict(z[te]),state

def replaced(original,state,old,new):
    # Sequence and ABodyBuilder2 stay fixed. Reuse the fitted global coefficients.
    change=new.mean(1).astype(float)-old.mean(1).astype(float)
    return original+(change/state['gscale'])@state['coef'][:9]

def crossfit(data,fold,exclude,t):
    """Tune on remaining folds only. Do not reuse the outer model's chosen alpha."""
    y=data['y'][:,t].astype(float)
    te=np.flatnonzero(np.isin(fold,exclude))
    ix=np.flatnonzero(~np.isin(fold,exclude)&np.isfinite(y))
    grid=[(a,r) for a in (1.,10.,100.) for r in (.01,.1,1.,10.)]
    losses=[]
    for k in sorted(set(fold[ix])):
        tr=ix[fold[ix]!=k]
        va=ix[fold[ix]==k]
        x,g,_=design(data,tr)
        err=[]
        for a,r in grid:
            z=np.column_stack((g,x*r))
            p=Ridge(alpha=a,solver='lsqr').fit(z[tr],y[tr]).predict(z[va])
            err.append(float(abs(y[va]-p).mean()))
        losses.append(err)
    a,r=grid[np.argmin(np.mean(losses,0))]
    par=dict(alpha=a,seq_scale=r)
    return te,linear(data,ix,te,t,par)[0],par

class Head(nn.Module):
    def __init__(self,mode,dim,w=8):
        super().__init__()
        assert mode in MODES
        self.mode=mode
        self.seq=nn.Sequential(nn.Linear(dim,w),nn.GELU())
        # Same tensor shapes, seed and initialization. Mask unavailable inputs.
        self.conv=nn.Conv1d(5,w,3,padding=1)
        self.read=nn.Sequential(nn.Linear(4*w+5+9,w),nn.GELU(),nn.Linear(w,2))
        nn.init.zeros_(self.read[-1].weight)
        nn.init.zeros_(self.read[-1].bias)
    def forward(self,x):
        n=len(x['seq'])
        s=torch.cat((self.seq(x['seq'][:,:2]).flatten(1),x['meta']),1)
        g=x['glob'] if self.mode!='M5_D' else torch.zeros_like(x['glob'])
        if self.mode=='M5_F':
            h=x['res']
            u=F.gelu(self.conv(h.flatten(0,2).transpose(1,2))).transpose(1,2)
            u=u.reshape(*h.shape[:-1],-1)
            h=((u*x['mask']).sum(3)/x['mask'].sum(3)).flatten(2)
        else:
            h=s.new_zeros(n,2,2*self.conv.out_channels)
        return self.read(torch.cat((s[:,None].expand(-1,2,-1),g,h),2)).mean(1)

def train(mode,seed,parts,base):
    x,_,y,mu,sd=parts
    b=torch.as_tensor((base-mu)/sd,dtype=torch.float32)
    torch.manual_seed(seed)
    net=Head(mode,x['seq'].shape[-1])
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01)
    comps=fit.pairs(y,x['meta'],False,x['support'])
    trace=[]
    for epoch in range(EPOCHS):
        opt.zero_grad(set_to_none=True)
        delta=net(x)
        if epoch==0:
            check(torch.count_nonzero(delta)==0,'initial prediction must equal anchor')
        out=b+delta
        terms=[]
        for t,valid,i,j,sign,_ in comps:
            loss=F.huber_loss(out[valid,t],y[valid,t])
            if len(i):
                loss=loss+.25*F.softplus(-(out[i,t]-out[j,t])*sign).mean()
            terms.append(loss)
        loss=torch.stack(terms).mean()
        loss.backward()
        grad=nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if epoch in (0,11,23,EPOCHS-1):
            trace.append([epoch+1,float(loss.detach()),float(grad)])
    return net.eval(),trace

@torch.no_grad()
def correction(net,parts):
    return net(parts[1]).numpy()*parts[-1]
