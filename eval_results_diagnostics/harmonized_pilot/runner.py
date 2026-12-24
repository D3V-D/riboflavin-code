"""Run inside ribo_training from /workspace with PYTHONPATH=. and OMP_NUM_THREADS=4."""
import sys,os,subprocess,fcntl,json,time,hashlib
from pathlib import Path
import pandas as pd,numpy as np
import run_and_eval_offset005 as o
from objective import COHORTS,ORDER,P
import score
Q=[(ds+'_'+m,k) for ds,k in COHORTS for m in ORDER]
o.M=P/'adapters';o.I=P/'images'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def hashes():
    paths=[P/x for x in ['objective.py','guard.py','trainer.py','runner.py','score.py','ds1_A.json','ds1_B.json','ds2_A.json','ds2_B.json']]
    paths += [P.parent/'surrogate_v2/structural_v2.py',Path('structural.py'),Path('features.py'),Path('run_and_eval_offset005.py'),Path('cohorts_ds1.csv'),Path('cohorts_ds2.csv')]
    return {str(p):sha(p) for p in paths}
def command(g,k,folder,steps):
    ds,m=g.split('_')
    cmd=o.command(ds+'_dynamic',k,folder)
    cmd[2]=str(P/'trainer.py')
    cmd[cmd.index('--baselines_path')+1]=str(P/f'{ds}_{m}.json')
    cmd[cmd.index('--max_train_steps')+1]=str(steps)
    return cmd
def train(g,k,steps=1500):
    folder=(P/'smoke' if steps!=1500 else o.M)/g/k
    folder.mkdir(parents=True,exist_ok=True)
    cmd=command(g,k,folder,steps)
    manifest=dict(cmd=cmd,mode=g[-1],hashes=hashes())
    done=folder/'done.json'
    if done.exists():
        rec=json.loads(done.read_text())
        assert rec['manifest']==manifest and o.adapter(folder) and sha(folder/o.W)==rec['sha256']
        return rec['stats']
    (folder/'command.json').write_text(json.dumps(manifest,indent=2))
    log=folder/'training.log'
    print('START',g,k,steps,log,flush=True)
    with log.open('w') as f:
        proc=subprocess.Popen(cmd,env={**os.environ,'HARMONIZED_MODE':g[-1],'PYTHONDONTWRITEBYTECODE':'1'},stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        audit=[]
        for line in proc.stdout:
            f.write(line);f.flush()
            if '{"step":' not in line:continue
            row=json.loads(line[line.index('{"step":'):])
            audit.append(row)
            if row['step']==1 or row['step']%100==0 or row['step']==steps:print(g,k,line.strip(),flush=True)
        if proc.wait():raise RuntimeError(log.read_text()[-2400:])
    assert [v['step'] for v in audit]==list(range(1,steps+1)) and o.adapter(folder)
    a=pd.DataFrame(audit);a.t=a.t.str[0];o.finite(a)
    a.to_csv(folder/'steps.csv',index=False)
    assert (a.applied_ratio<=.10001).all() and (a.applied_ratio>0).any() and a.peak_reserved.max()<16*1024**3
    assert (a[a.t>=200].applied_ratio==0).all() and (a.structural<=.05*a.pixel+1e-6).all()
    stats=dict(peak_GiB=a.peak_reserved.max()/1024**3,max_ratio=a.applied_ratio.max(),seconds=a.seconds.max(),active=int((a.t<200).sum()))
    done.write_text(json.dumps(dict(manifest=manifest,stats=stats,sha256=sha(folder/o.W)),indent=2))
    print('VERIFIED',g,k,stats,flush=True)
    return stats
def validate():
    assert len(set(Q))==12
    for g,k in Q:
        ds,m=g.split('_')
        profile=json.loads((P/f'{ds}_{m}.json').read_text())[k]
        assert list(profile)==ORDER[m] and all(v['std']>=1e-5 for v in profile.values())
        print(g,k,command(g,k,o.M/g/k,1500)[2])
    score.report(score.controls(Q),[f for f in o.RED if f not in ORDER['B']],False)
    print('12 archived controls reproduced')
def gate():
    g=pd.read_csv(P/'gradients.csv',dtype={'key':str})
    x=pd.read_csv(P/'components.csv',dtype={'key':str})
    o.finite(g);o.finite(x)
    assert len(g)==600 and len(x)==4200 and g.t.between(0,199).all()
    assert (g.groupby(['ds','key','mode']).size()==50).all()
    assert (g.groupby(['ds','key','batch','t','path','op']).size()==2).all()
    assert (g.groupby(['ds','key','mode']).ratio.max()>0).all() and g.capped_ratio.max()<=.10001
    z=g.assign(capped=g.ratio>.1).groupby(['ds','key','mode']).agg(median=('ratio','median'),p90=('ratio',lambda a:a.quantile(.9)),maximum=('ratio','max'),fraction_capped=('capped','mean'),cosine=('cos','mean'))
    print(z.round(4));z.to_csv(P/'gradient_summary.csv')
    x['share']=x.image_grad/x.groupby(['ds','key','batch']).image_grad.transform('sum').clip(lower=1e-20)
    f=x.assign(nonzero=x.image_grad>0,dominant=x.share>.5).groupby('feature').agg(hinge_active=('active','sum'),nonzero=('nonzero','sum'),mean_norm_share=('share','mean'),dominant=('dominant','sum'))
    print(f);f.to_csv(P/'component_summary.csv')
    assert (f.nonzero>0).all()
if __name__=='__main__':
    if '--validate' in sys.argv:validate();sys.exit()
    lock=(o.MODELS/'train.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    gate()
    if '--smoke' in sys.argv:
        for g,k in Q[:2]:train(g,k,20)
        (P/'verified.json').write_text(json.dumps(hashes(),indent=2))
        sys.exit()
    assert '--launch' in sys.argv and hashes()==json.loads((P/'verified.json').read_text())
    for i,(g,k) in enumerate(Q,1):
        print(time.ctime(),'TRAIN',i,'/12',g,k,flush=True)
        train(g,k)
    print('GENERATING 1200',flush=True)
    o.generate(Q)
    print('EVALUATING',flush=True)
    score.evaluate(Q,[f for f in o.RED if f not in ORDER['B']])
    print('DONE',time.ctime(),flush=True)

