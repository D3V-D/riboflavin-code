from pathlib import Path
import json,torch,pandas as pd,numpy as np
from structural import clean_latents,match_key
from eval_results_diagnostics.surrogate_v2.structural_v2 import (ORDER_A,_extract_shared_11,
    _soft_skeleton_oct,_soft_dist_oct,_component_eccentricity,rgb_to_luminance,extract_model_b,ORDER_B)
P=Path(__file__).resolve().parent
V=P.parent/'surrogate_v2'
ORDER={'A':list(ORDER_A),'B':list(ORDER_A)+['mean_eccentricity','skeleton_length','max_thickness']}
COHORTS=[('ds1','1_type_1'),('ds1','12.5_type_0'),('ds1','50_type_0'),('ds2','1'),('ds2','12.5'),('ds2','50')]
def features(gray,mode):
    assert gray.shape==(1,1,512,512)
    m=torch.sigmoid((99.5-gray)*.5)
    d=_soft_dist_oct(m,72)
    f=_extract_shared_11(gray,m,d,gray.device)
    if mode=='B':
        f.update(mean_eccentricity=_component_eccentricity(torch.sigmoid((49.5-gray)*.5)),
                 skeleton_length=_soft_skeleton_oct(m,32).sum(),max_thickness=d.max())
    return torch.stack([f[k] for k in ORDER[mode]])
def decoded_gray(vae,sched,noisy,pred,t):
    alpha=sched.alphas_cumprod.to(t.device)[t].float().view(-1,1,1,1)
    z=clean_latents(noisy.float(),pred.float(),alpha,sched.config.prediction_type)
    rgb=vae.decode((z/vae.config.scaling_factor).to(vae.dtype)).sample.float()
    return rgb_to_luminance(((rgb+1)*127.5).clamp(0,255))
def terms(v,profile,mode):
    mu,sd=v.new_tensor([[profile[k]['mean'],profile[k]['std']] for k in ORDER[mode]]).T
    z=torch.relu(((v-mu)/sd).abs()-1).square()
    return torch.where(z<=16,z,16+torch.sqrt((z-16).clamp_min(0)+1e-6))
def loss(vae,sched,noisy,pred,t,captions,profiles,maximum,*,hinge,mode):
    assert hinge and len(t)==1 and maximum==200
    k=match_key(captions[0],profiles)
    if t.item()>=maximum:return pred.new_zeros((),dtype=torch.float32)
    g=decoded_gray(vae,sched,noisy,pred,t)
    return terms(features(g,mode),profiles[k],mode).mean()
@torch.no_grad()
def calibrate():
    from features import prepare
    for ds,n in [('ds1',3108),('ds2',5154)]:
        a=pd.read_csv(V/f'{ds}_paired_v2.csv',dtype={'key':str})
        members=pd.read_csv(f'cohorts_{ds}.csv',dtype={'key':str})
        assert a.path.nunique()==len(a)==n and set(zip(a.path,a.key))==set(zip(members.path,members.key))
        ref=json.loads((V/f'baselines_modelB_{ds}.json').read_text())
        for mode,names in ORDER.items():
            prof={}
            for k,g in a.groupby('key'):
                prof[k]={}
                for f in names:
                    x=g['softB_'+f]
                    v=dict(mean=x.mean(),std=x.std())
                    assert v['std']>=1e-5 and all(np.isclose(v[j],ref[k][f][j]) for j in v)
                    prof[k][f]=v
                for r in g.sample(2,random_state=42).itertuples():
                    rgb=torch.tensor(np.asarray(prepare(r.path)),device='cuda',dtype=torch.float32)
                    gray=rgb_to_luminance(rgb.permute(2,0,1)[None])
                    got=features(gray,mode).cpu().numpy()
                    np.testing.assert_allclose(got,[getattr(r,'softB_'+f) for f in names],rtol=1e-4,atol=1e-5)
            (P/f'{ds}_{mode}.json').write_text(json.dumps(prof,indent=2,allow_nan=False))
            print('calibrated',ds,mode,n,len(names))
if __name__=='__main__':calibrate()
