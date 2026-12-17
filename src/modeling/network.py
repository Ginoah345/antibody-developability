"""M4. Cross-fitted B2 plus a zero-initialized local correction, or end-to-end training."""
import numpy as np
import torch
from torch import nn
import fit
from run_stage import check

MODES = ['B2','B2_pool','B2_early','M1','M2','M3','M3_open','local','fixed75',
         'constant','shuffle','M4','joint_local','joint_M4','single']
FROZEN = {'local','fixed75','constant','shuffle','M4'}
EPOCHS = 36


def diff(x):
    return (x['local'][:,0]-x['local'][:,1]).abs().mean(-1)


def stats(x):
    q=torch.quantile(diff(x),torch.tensor([.25,.5,.75]),dim=0)
    return q[1],(q[2]-q[0]).clamp_min(.05)


class Head(nn.Module):
    def __init__(self,dim,w,mode):
        super().__init__()
        self.mode=mode
        self.project=nn.Sequential(nn.Linear(dim,w),nn.GELU())
        self.read=nn.Sequential(nn.Linear(w+5+8,w),nn.GELU(),nn.Linear(w,2))
        nn.init.zeros_(self.read[-1].weight)
        nn.init.zeros_(self.read[-1].bias)
        self.amplitude=nn.Parameter(torch.zeros(2))
        self.register_buffer('typ',torch.eye(8))

    def forward(self,x,scale,base):
        mid,iqr=scale
        s=self.project(x['seq'][:,2:])
        feat=torch.cat([s,self.typ.expand(len(s),-1,-1)],-1)
        reg=self.read(torch.cat([feat[:,None].expand(-1,2,-1,-1),x['local']],-1))/8.
        z=((diff(x)-mid)/iqr).tanh()
        if self.mode=='shuffle' and self.training:
            z=torch.stack([col[torch.randperm(len(z))] for col in z.T],1)
        if self.mode in ('local','joint_local','fixed75'):
            gate=torch.full_like(reg[:,0],.75 if self.mode=='fixed75' else 1.)
        elif self.mode=='constant':
            gate=torch.ones_like(reg[:,0])+.25*self.amplitude.tanh()
        else:
            gate=1.-.25*self.amplitude.sigmoid()*z[:,:,None]
        inc=gate*reg.mean(1)
        return (base[:,0]+inc.sum(1),base[:,1]+reg[:,0].sum(1),base[:,2]+reg[:,1].sum(1),
                base[:,3],gate),inc


class Net(nn.Module):
    def __init__(self,mode,dim,width):
        super().__init__()
        self.mode=mode
        if mode not in FROZEN:
            family=mode if mode in ('M1','M2','M3') else 'M3' if mode=='M3_open' else 'B2'
            self.core=fit.Predictor(family,dim,width)
        if mode in FROZEN or mode.startswith('joint'):
            self.head=Head(dim,width,mode)

    def forward(self,x,scale,anchor=None):
        if self.mode in FROZEN:
            return self.head(x,scale,anchor)
        if self.mode=='B2_pool':
            valid=x['mask']
            pooled=(x['res']*valid).sum(3,keepdim=True)/valid.sum(3,keepdim=True)
            x=dict(x,res=pooled*valid)
        out=self.core(x)
        if self.mode=='B2_early':
            shared=dict(x,**{k:x[k].mean(1,keepdim=True).expand_as(x[k]) for k in ['res','glob']})
            out=(self.core(shared)[0],*out[1:])
        if self.mode=='M3_open':
            delta=self.core.whole(x['glob'].mean(1))/3.
            out=(out[0]+(1.-out[4][:,8])*delta,*out[1:4],torch.cat(
                [out[4][:,:8],torch.ones_like(out[4][:,8:])],1))
        if self.mode.startswith('joint'):
            return self.head(x,scale,torch.stack(out[:4],1))
        return out,None


def split(data,tr,te,task=None):
    x,v,y,mu,sd=fit.split(data,tr,te,'B2',task)
    return x,v,y,mu,sd,stats(x)


def lossname(mode):
    return 'M3' if mode in ('M3','M3_open') else 'B2'


def train(mode,width,seed,parts,anchor=None,task=None):
    x,v,y,mu,sd,scale=parts
    torch.manual_seed(seed)
    net=Net(mode,x['seq'].shape[-1],width)
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01)
    pairs=fit.pairs(y,x['meta'],False,x['support'])
    aux=normalize(anchor,mu,sd)
    trace=[]
    for epoch in range(EPOCHS):
        opt.zero_grad(set_to_none=True)
        out,inc=net(x,scale,aux)
        if epoch==0 and inc is not None:
            check(torch.count_nonzero(inc)==0,'identity at initialization')
        loss=fit.objective(out,y,pairs,lossname(mode))
        loss.backward()
        grad=nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        if epoch in (0,11,23,EPOCHS-1):
            trace.append([epoch+1,float(loss.detach()),float(grad)])
        opt.step()
    return net.eval(),trace


def normalize(anchor,mu,sd):
    return None if anchor is None else torch.from_numpy(((anchor-mu)/sd).astype('f'))


@torch.no_grad()
def predict(net,parts,anchor=None):
    _,v,_,mu,sd,scale=parts
    out,inc=net(v,scale,normalize(anchor,mu,sd))
    values=torch.stack(out[:4],1).numpy()*sd+mu
    check(np.isfinite(values).all(),'prediction nonfinite')
    return values,None if out[4] is None else out[4].numpy(),None if inc is None else inc.numpy()*sd
