"""Descriptor ablations on the corrected B objective."""
import sys, os
from pathlib import Path
import torch
from standard_methods.guidance import ORDER,features,clean_latents,match_key
from standard_methods.compare import edge,ecc,rgb_to_grayscale
from standard_methods.selection.soft import candidates,N,hinge

def names(arm):
    assert arm in list('BCDEFG')
    freq={'E':'spectral_entropy','G':'spectral_centroid'}.get(arm,'fft_energy')
    return [f if f!='fft_energy' else freq for f in ORDER]+([] if arm=='B' else ['lab_b_mean'])+{
        'D':['orientation_coherence'],'F':['lacunarity']}.get(arm,[])

def measurements(x):
    g=rgb_to_grayscale(x)
    v,ok=features(x)
    vals=dict(zip(ORDER,v.unbind()))
    vals['edge_density']=edge(g,'linked')[0]
    vals['mean_eccentricity']=ecc(g,'covariance')[0]
    vals.update(zip(N,candidates(x)[0].unbind()))
    return vals,dict(zip(ORDER,ok.unbind()))

def penalty(x,profile,arm):
    vals,ok=measurements(x)
    keys=names(arm)
    assert list(profile)==keys
    v=torch.stack([vals[k] for k in keys])
    mu,sd=v.new_tensor([profile[k] for k in keys]).T
    valid=torch.stack([ok.get(k,ok['area_fraction']) for k in keys])
    q=hinge((v-mu)/sd)*valid
    if arm=='D' and q[-1].detach().item()>0:
        # Orientation may add at most 25% of C's RGB gradient norm.
        # When all C terms are inactive, orientation is inactive too.
        base=q[:-1].sum()
        def norm(y):
            return torch.autograd.grad(y,x,retain_graph=True)[0].detach().norm()
        scale=(.25*norm(base)/(norm(q[-1])+1e-12)).clamp(max=1.)
        return (base+scale*q[-1])/valid.sum()
    return q.sum()/valid.sum()

def loss(vae,sched,noisy,pred,t,captions,profiles,maximum,*,hinge,mode):
    assert hinge and len(t)==1 and maximum==200
    key=match_key(captions[0],profiles)
    if t.item()>=maximum:return pred.new_zeros((),dtype=torch.float32)
    a=sched.alphas_cumprod.to(t.device)[t].float().view(-1,1,1,1)
    latent=clean_latents(noisy.float(),pred.float(),a,sched.config.prediction_type)
    decoded=vae.decode((latent/vae.config.scaling_factor).to(vae.dtype)).sample
    with torch.autocast('cuda',enabled=False):
        return penalty(((decoded.float()+1)*127.5).clamp(0,255),profiles[key],mode)

if __name__=='__main__':
    sys.path.insert(0,str(Path('eval_results_diagnostics/harmonized_pilot').resolve()))
    import trainer
    trainer.structural_loss=loss
    trainer.main()
