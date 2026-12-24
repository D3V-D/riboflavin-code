from standard_methods.replicate_f.plan import *
from concurrent.futures import ThreadPoolExecutor
from standard_methods.pilot.run import cmd
import numpy as np

def check_old():
    a=existing()
    a.training_seed=a.training_seed.astype(int)
    saved=[]
    for (ds,k,arm,seed),b in a.groupby(['ds','key','arm','training_seed']):
        assert (ds,k) in ALL and sorted(b.slot)==o.SEEDS
        g=ds+'_'+arm
        if arm=='F':
            assert seed==42 and (ds,k) in COHORTS
            folder=P/'adapters'/g/k
            m=json.loads((folder/'done.json').read_text())
            assert m['manifest']['command']==cmd(g,k)
            assert all(sha(f)==h for f,h in m['manifest']['inputs'].items())
            t=read(folder/'steps.csv')
            o.finite(t)
            assert len(t)==1500 and t.applied_ratio.max()<=.10001 and (t.applied_ratio>0).any()
        else:
            folder=(Path('lora_models_offset005') if seed==42 else Path('eval_results_replication')/str(seed)/'models')/g/k
            c=o.command(g,k,folder)
            c[c.index('--seed')+1]=str(seed)
            assert json.loads((folder/'command.json').read_text())==c,(folder,c)
        assert o.adapter(folder)
        digest=sha(folder/o.W)
        if arm=='F':assert digest==m['sha']
        saved.append(dict(ds=ds,key=k,arm=arm,seed=seed,path=str(folder),sha=digest))
    assert len(saved)==60 and len(set(d['sha'] for d in saved))==60
    print('Verified 54 control commands, 6 pilot manifests and 60 distinct weight files')
    with ThreadPoolExecutor(10) as pool:
        assert all(pool.map(o.valid,a.path))
    print('Validated 6000 existing images. Retry slots:',len(a[a.seed!=a.slot]))
    pd.DataFrame(saved).to_csv(R/'reused.csv',index=False)

def profiles():
    import torch
    from standard_methods.pilot.objective_v3 import names,measurements,penalty,match_key,ORDER
    from standard_methods.calibrate import load_batch
    v=read(D.parent/'comparison/values.csv')
    soft=read(D/'soft.csv')
    s=soft[soft.arm=='real'].reset_index(drop=True)
    assert len(s)==8262 and s.path.equals(v.path) and s.key.equals(v.key)
    v['soft_edge_density']=v.edge_density__linked
    v['soft_mean_eccentricity']=v.mean_eccentricity__covariance
    for f in ORDER:s[f]=v['soft_'+f].where(v['valid_'+f])
    for ds in ('ds1','ds2'):
        old=json.loads((P/f'{ds}_F.json').read_text())
        prof={}
        m=read(f'cohorts_{ds}.csv')
        ref=s[s.ds==ds]
        assert sorted(zip(m.path,m.key))==sorted(zip(ref.path,ref.key))
        for key,b in ref.groupby('key'):
            assert (ds,key) in ALL
            p={k:[float(b[k].mean()),float(b[k].std())] for k in names('F')}
            assert len(p)==16 and all(sd>1e-5 and np.isfinite([mu,sd]).all() for mu,sd in p.values())
            if key in old:assert old[key]==p
            prof[key]=p
            for i in b.dropna().sample(2,random_state=12).index:
                x=load_batch([s.path[i]]).cuda().float().requires_grad_()
                vals,ok=measurements(x)
                for k in p:
                    assert abs(vals[k].item()-s.at[i,k])<.002*p[k][1]+1e-5,(key,k)
                q=penalty(x,p,'F')
                assert torch.isfinite(q) and torch.isfinite(torch.autograd.grad(q,x)[0]).all()
        assert len(prof)==(12 if ds=='ds1' else 6)
        assert all(match_key(o.caption(k),prof)==k for k in prof)
        (R/f'{ds}_F.json').write_text(json.dumps(prof,indent=2,allow_nan=False))
        print('passed',ds,len(prof),'cohorts, pilot calibrations identical')
if __name__=='__main__':
    R.mkdir(exist_ok=True)
    check_old()
    profiles()
    (R/'verified.json').write_text(json.dumps(dict(inputs=hashes(),jobs=[command(*j)[1] for j in JOBS]),indent=2))
    print('Ready',len(JOBS),'jobs. First two:',JOBS[:2])
