import json
import numpy as np
import torch
from standard_methods.pilot.objective_v3 import names,measurements,penalty,match_key
from standard_methods.pilot.run import P,COHORTS,cmd
from standard_methods.selection.measure import read,D
from standard_methods.calibrate import load_batch
from run_all_24_loras import caption
from standard_methods.guidance import ORDER

v=read(D.parent/'comparison/values.csv')
soft=read(D/'soft.csv')
s=soft[soft.arm=='real'].reset_index(drop=True)
assert len(s)==8262 and s.path.equals(v.path) and s.key.equals(v.key)
v['soft_edge_density']=v.edge_density__linked
v['soft_mean_eccentricity']=v.mean_eccentricity__covariance
for f in ORDER:
    s.loc[:,f]=v['soft_'+f].where(v['valid_'+f])
P.mkdir(exist_ok=True)
for ds in ['ds1','ds2']:
    profiles={a:{} for a in 'BCDEFG'}
    for d,key in COHORTS:
        if ds!=d:continue
        sub=s[(s.ds==ds)&(s.key==key)]
        test=sub.dropna().sample(2,random_state=12)
        for a in profiles:
            p={k:[float(sub[k].mean()),float(sub[k].std())] for k in names(a)}
            assert all(sd>1e-5 and np.isfinite([m,sd]).all() for m,sd in p.values())
            profiles[a][key]=p
        for i in test.index:
            x=load_batch([s.path[i]]).cuda().float().requires_grad_()
            vals,ok=measurements(x)
            for k,y in vals.items():
                assert abs(y.item()-s.at[i,k]) < 0.002*sub[k].std()+1e-5,(key,k,y.item(),s.at[i,k])
            for a in profiles:
                q=penalty(x,profiles[a][key],a)
                assert torch.isfinite(q) and torch.isfinite(torch.autograd.grad(q,x)[0]).all()
        print('passed',ds,key,len(sub))
    for a,p in profiles.items():
        for k in p:
            assert match_key(caption(k),p)==k
            assert '--balanced_v2' in cmd(ds+'_'+a,k)
        (P/f'{ds}_{a}.json').write_text(json.dumps(p,indent=2,allow_nan=False))
print('validated 24 primary + 12 optional jobs')
