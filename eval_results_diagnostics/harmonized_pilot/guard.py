"""Bound the auxiliary contribution before global clipping. Single GPU and no accumulation."""
import torch
def combine(pixel,raw,weight,params,accelerator):
    assert accelerator.num_processes==1 and accelerator.scaler is None and accelerator.gradient_accumulation_steps==1
    def flat(v,retain):
        return torch.cat([g.detach().float().reshape(-1) for g in torch.autograd.grad(v,params,retain_graph=retain)])
    with torch.enable_grad():
        gd=flat(pixel,True)
        ga=flat(raw,False)
    dn=gd.norm();an=ga.norm()
    assert torch.isfinite(dn) and torch.isfinite(an) and dn>0
    w=torch.minimum(weight,.10*dn/(an+1e-12))
    before=weight*an/dn
    ga.mul_(w)
    ratio=ga.norm()/dn
    if not torch.isfinite(ratio) or ratio>.10001:raise FloatingPointError('Gradient cap failed')
    gd.add_(ga)
    for par,v in zip(params,gd.split([p.numel() for p in params]),strict=True):
        assert par.grad is None or not par.grad.count_nonzero()
        par.grad=v.view_as(par).to(par.dtype)
    return w,float(before),float(ratio)

