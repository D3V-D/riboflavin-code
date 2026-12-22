from pathlib import Path
import json,os,subprocess,sys,fcntl
import pandas as pd,numpy as np
from run_overnight_phase2 import Job,ST,TRAINER,MODELS,adapter
P=Path('eval_results_physics_pilot')
cohorts=[('ds1','6.25_type_0'),('ds1','12.5_type_0'),('ds2','50')]
arms=['physics','hybrid','unconstrained','dynamic']
F=Path('eval_results_physics_feasibility')
def setup():
    src=(F/'spatial.py').read_text().split('def gray(f)')[0].replace('torch.set_num_threads(1)','').replace('torch.zeros(8)','gray.new_zeros(8)')
    (P/'spatial_gpu.py').write_text(src)
    from spatial_gpu import names
    d=pd.read_csv(F/'measurements.csv',dtype={'key':str})
    targets={}
    for ds,k in cohorts:
        x=d[(d.arm=='real')&(d.ds==ds)&(d.key==k)][names]
        assert len(x)>100 and (x.std()>0).all()
        targets[k]=[x.mean().tolist(),x.std().tolist()]
    (P/'targets.json').write_text(json.dumps(targets))
    src=Path('structural.py').read_text().replace('return prediction.new_zeros((), dtype=torch.float32)','return prediction.new_zeros(2, dtype=torch.float32)')
    start=src.index('    gray = ((decoded')
    src=src[:start]+"""
    with torch.autocast('cuda',enabled=False):
        rgb=((decoded.float()+1)*127.5).clamp(0,255)
        lum=(rgb*rgb.new_tensor([.299,.587,.114])[None,:,None,None]).sum(1)
        lum=lum+(lum.round()-lum).detach()
        penalties=[]
        for im,i in zip(lum,idx.tolist()):
            values=sp.calc(im)
            mu,sd=values.new_tensor(targets_ph[keys[i]])
            z=(values-mu)/sd.clamp_min(1e-8)
            terms=(1+z.square()).sqrt()-1
            penalties.append(torch.stack([terms[ids].mean() for ids in families]).mean())
        phys=torch.stack(penalties).mean()
    if os.environ['PILOT_ARM']=='physics':
        return torch.stack([phys,phys.new_zeros(())])
"""+src[start:]
    src=src.replace('return ((terms * valid).sum(1) / valid.sum(1).clamp_min(1)).mean()', 'feat=((terms * valid).sum(1) / valid.sum(1).clamp_min(1)).mean()\n    return torch.stack([phys,feat])')
    src+="""
import os,json,spatial_gpu as sp
from pathlib import Path
targets_ph=json.loads(Path(__file__).with_name('targets.json').read_text())
families=[[sp.names.index(v) for v in sp.groups[g]] for g in ['direction','spectrum','curvature']]
for attr in ['iy','ix','overlap','wt','bins']:
    setattr(sp,attr,getattr(sp,attr).cuda())
"""
    (P/'physics_aux.py').write_text(src)
    src=TRAINER.read_text().replace('from structural import structural_loss','from physics_aux import structural_loss')
    i=src.index('                    weight = args.structural_loss_weight')
    j=src.index('                    loss = loss + penalty',i)
    src=src[:i]+"""                    shares=raw.new_tensor([1.,0.] if os.environ['PILOT_ARM']=='physics' else [.5,.5])
                    weights=shares*(args.structural_loss_weight*pixel/(raw.detach()+1e-5)).clamp(max=.01)
                    penalty=(weights*raw).sum()
                    weight=weights.sum()
                    raw=(shares*raw).sum()
                    if penalty.detach().item()>0 and not hasattr(args,'active_verified'):
                        print('ACTIVE',os.environ['PILOT_ARM'],float(penalty.detach()),flush=True)
                        args.active_verified=True
"""+src[j:]
    compile(src,'pilot','exec')
    (P/'trainer.py').write_text(src)
def job(ds,k,arm):
    return Job(1 if ds=='ds1' else 3,ds,'unconstrained' if arm=='unconstrained' else 'dynamic',k,42)
def reused(ds,k,arm):return arm=='dynamic' or (ds=='ds2' and arm=='unconstrained')
def folder(ds,k,arm):return P/'adapters'/f'{ds}_{k}_{arm}'
def train(ds,k,arm,smoke=False):
    j=job(ds,k,arm)
    cmd=j.cmd()
    if reused(ds,k,arm):
        assert adapter(j.folder) and json.loads((j.folder/'command.json').read_text())==cmd
        print('REUSE',j.folder)
        return
    out=P/'smoke'/arm if smoke else folder(ds,k,arm)
    if adapter(out):return
    out.mkdir(parents=True,exist_ok=True)
    if arm!='unconstrained':cmd[2]=str(P/'trainer.py')
    cmd[cmd.index('--output_dir')+1]=str(out)
    if smoke:cmd[cmd.index('--max_train_steps')+1]='20'
    (out/'command.json').write_text(json.dumps(cmd,indent=2))
    print('TRAIN',out)
    with (out/'train.log').open('w') as f:
        subprocess.run(cmd,env=dict(os.environ,PILOT_ARM=arm),stdout=f,stderr=subprocess.STDOUT,check=True)
    assert adapter(out)
    if arm!='unconstrained':
        assert 'ACTIVE '+arm in (out/'train.log').read_text(errors='replace')
    print('SAVED',out)
if __name__=='__main__':
    lock=(MODELS/'train.lock').open()
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if '--smoke' in sys.argv:
        setup()
        for ds,k in cohorts:
            for a in arms:
                if reused(ds,k,a):train(ds,k,a)
        for a in arms[:2]:train(*cohorts[0],a,True)
    else:
        for ds,k in cohorts:
            for a in arms:train(ds,k,a)
        for script in ['generate.py','evaluate.py']:
            subprocess.run([sys.executable,'-B','-u',str(P/script)],check=True)
        print('DONE')
