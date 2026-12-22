from reconstruct import *
import json,torch,hashlib; from diffusers import AutoencoderKL
out=O/'visuals';out.mkdir(exist_ok=True)
d=pd.read_csv(O/'reconstructed.csv')
real=pd.read_csv(P/'real.csv').set_index('path')
a=pd.read_csv(P/'generation.csv').query("status=='saved' and slot==seed")
keys=['needle_0.1','needle_5','with_impurity','without_impurity']
arms=['unconstrained_0','dynamic_0','unconstrained_005','dynamic_005']
seed=min(set.intersection(*(set(a.loc[(a.key==k)&(a.group==g),'seed']) for k in keys for g in arms)))
model=AutoencoderKL.from_pretrained('/root/sd15',subfolder='vae',local_files_only=True).eval().requires_grad_(False).cuda()
results=[]
with torch.inference_mode():
 for k in keys:
    sub=real.loc[d[d.key==k].path]
    p=(sub.area_fraction-sub.area_fraction.median()).abs().idxmin()
    i=d.index[d.path==p][0];j=i//4*4
    x=torch.from_numpy(np.stack([load(row) for row in real.loc[d.iloc[j:j+4].path].reset_index().itertuples()])).cuda().permute(0,3,1,2).float()/127.5-1
    y=model.decode(model.encode(x).latent_dist.mode()).sample
    im=Image.fromarray(((y[i-j]+1)*127.5).round().clamp(0,255).byte().permute(1,2,0).cpu().numpy())
    f=out/(k+'.png');im.save(f)
    err=abs(desc(im)['brightness']-d.iloc[i].brightness)
    paths=[p,str(f)]+[str(P/'Data/generated'/g/k/f'{seed}.png') for g in arms]
    assert all(Path(x).exists() for x in paths)
    print(k,seed,err,real.loc[p].frame)
    results.append(paths)
(out/'pairs.json').write_text(json.dumps(results))

