"""One GPU, bf16 without a GradScaler. Combine detached vector-Jacobian products in fp32."""
import torch,os,csv
from pathlib import Path
from components import structural_loss
from structural import structural_loss as feature_loss
class Balance:
    def __init__(self,params,args,accelerator):
        assert accelerator.num_processes==1 and accelerator.scaler is None
        assert args.gradient_accumulation_steps==2 and args.train_batch_size==1
        self.params=list(params)
        assert len(self.params)==256 and all(p.requires_grad for p in self.params)
        self.arm=os.environ['PILOT_ARM']
        self.acc=None
        self.f=(Path(args.output_dir)/'ratios.csv').open('w',buffering=1)
        self.log=csv.writer(self.f)
        self.log.writerow('step,t,active,ddpm_norm,aux_norm,lambda_current,lambda_used,ratio,direction,spectrum,curvature,features,accum_ratio,sync'.split(','))
    def grad(self,x,last=False):
        g=torch.autograd.grad(x,self.params,retain_graph=not last)
        return torch.cat([v.detach().flatten().float() for v in g])
    def __call__(self,loss,inputs,step,sync):
        t=int(inputs[4].item())
        active=t<200
        g=self.grad(loss,last=not active)
        dn=g.norm()
        if not torch.isfinite(dn) or dn<=0:raise ValueError('bad DDPM gradient')
        aux=torch.zeros_like(g)
        raw=loss.new_zeros(())
        shares=g.new_zeros(4)
        if active:
            if self.arm=='dynamic':
                v=feature_loss(*inputs,hinge=True)
                aux=self.grad(v,True)
                raw=v.detach()
                shares[3]=(aux.norm()>0).float()
            else:
                values=structural_loss(*inputs,hinge=True)
                phys=g.new_zeros(g.shape)
                for i,v in enumerate(values):
                    h=self.grad(v,i==len(values)-1)
                    den=h.norm().clamp_min(1e-12)
                    h.div_(den)
                    shares[i]=h.norm()
                    if i<3:
                        phys.add_(h,alpha=1/3)
                        raw=raw+v.detach()/den/3
                    else:
                        norm=phys.norm().clamp_min(1e-12)
                        phys=(phys/norm+h)*.5
                        raw=(raw/norm+v.detach()/den)*.5
                shares[:3]/=shares[:3].sum().clamp_min(1e-12)
                aux=phys
        an=aux.norm()
        current=(.05*loss.detach()/(raw+1e-5)).clamp(max=.01) if active else raw
        weight=torch.minimum(current,.1*dn/(an+1e-12))
        aux.mul_(weight)
        ratio=aux.norm()/dn
        if self.acc is None:self.acc=(g,aux)
        else:
            self.acc[0].add_(g)
            self.acc[1].add_(aux)
        acc_ratio=dn.new_zeros(())
        if sync:
            gd,ga=self.acc
            ga.mul_((.1*gd.norm()/(ga.norm()+1e-12)).clamp(max=1))
            acc_ratio=ga.norm()/(gd.norm()+1e-12)
            full=(gd+ga)*.5
            for p,v in zip(self.params,full.split([p.numel() for p in self.params]),strict=True):
                p.grad=v.view_as(p).to(p.dtype)
            self.acc=None
        data=torch.stack([dn,an,current,weight,ratio,*shares,acc_ratio])
        if not torch.isfinite(data).all() or max(ratio.item(),acc_ratio.item())>.10001:
            raise FloatingPointError('gradient audit failed')
        self.log.writerow([step,t,int(active),*data.tolist(),int(sync)])
        return raw,weight,raw*weight
