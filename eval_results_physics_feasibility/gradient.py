from spatial import *
import torch
def loss(d,idx):
    return ((1+d[idx].square()).sqrt()-1).mean()
def main():
    df=read(P/'measurements.csv')
    out=[]
    for (ds,key),g in df.groupby(['ds','key']):
        r=g[g.arm=='real'][names]
        mu=torch.tensor(r.mean().values,dtype=torch.float32)
        sd=torch.tensor(r.std().values,dtype=torch.float32)
        assert (sd>0).all()
        for arm in ['dynamic_005','unconstrained_005']:
            f=g[g.arm==arm].file.iloc[0]
            x=gray(f).requires_grad_()
            z=(calc(x)-mu)/sd
            for fam,cols in groups.items():
                ix=[names.index(c) for c in cols]
                err=loss(z,ix)
                grad=torch.autograd.grad(err,x,retain_graph=True)[0]
                norm=grad.norm()
                assert torch.isfinite(grad).all()
                with torch.no_grad():
                    new=(x-.05*grad/norm.clamp_min(1e-12)).clamp(0,255)
                    after=loss((calc(new)-mu)/sd,ix)
                out.append(dict(ds=ds,key=key,arm=arm,family=fam,loss=float(err.detach()),grad=float(norm),after=float(after),decreased=int(after<err.detach()),mean_shift=float(grad.sum().abs()/(norm*512+1e-12))))
    d=pd.DataFrame(out)
    d.to_csv(P/'gradients.csv',index=False)
    print(d.groupby('family').agg({'decreased':'mean','grad':['min','median','max']}))
    for val in [0,100,255]:
        blank=torch.full((512,512),float(val),requires_grad=True)
        v=calc(blank)
        grad=torch.autograd.grad(v.sum(),blank)[0]
        print(val,torch.isfinite(grad).all().item(),grad.norm().item())
if __name__=='__main__':main()
