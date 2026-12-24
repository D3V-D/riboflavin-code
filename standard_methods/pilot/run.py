"""Sequential, single-GPU descriptor study. Requires a successful check.py."""
from pathlib import Path
import sys,os,json,time,hashlib,fcntl,subprocess
import pandas as pd
import run_and_eval_offset005 as o
P=Path('eval_results_diagnostics/descriptor_pilot_v3').resolve()
COHORTS=[('ds1','12.5_type_0'),('ds1','1_type_1'),('ds1','50_type_0'),
         ('ds2','1'),('ds2','12.5'),('ds2','50')]
o.M=P/'adapters'
o.I=P/'images'
def queue(arms):
    return [(d+'_'+a,k) for d,k in COHORTS for a in arms]
def cmd(g,k):
    ds,a=g.split('_')
    c=o.command(ds+'_dynamic',k,o.M/g/k)
    c[c.index('--baselines_path')+1]=str(P/f'{g}.json')
    return c[:2]+['-m','standard_methods.pilot.objective_v3']+c[3:]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def note(msg):
    print(time.ctime(),msg,flush=True)
    fifo=os.environ.pop('PILOT_READY',None)
    if fifo:
        try:
            fd=os.open(fifo,os.O_WRONLY|os.O_NONBLOCK)
            os.write(fd,(msg+'\n').encode())
            os.close(fd)
        except OSError:pass
def train(g,k):
    dest=o.M/g/k
    dest.mkdir(parents=True,exist_ok=True)
    c=cmd(g,k)
    done=dest/'done.json'
    files=[Path(__file__).with_name('objective_v3.py'),P/f'{g}.json',Path('cohorts_'+g[:3]+'.csv')]
    files.extend(Path(x) for x in ['standard_methods/guidance.py','standard_methods/compare.py',
        'standard_methods/selection/soft.py','eval_results_diagnostics/harmonized_pilot/trainer.py',
        'eval_results_diagnostics/harmonized_pilot/guard.py','structural.py'])
    manifest=dict(command=c,arm=g[-1],inputs={str(p):sha(p) for p in files})
    if done.exists():
        old=json.loads(done.read_text())
        assert old['manifest']==manifest and o.adapter(dest) and old['sha']==sha(dest/o.W)
        return
    (dest/'command.json').write_text(json.dumps(manifest,indent=2))
    log=dest/'training.log'
    audit=[]
    with log.open('w') as f:
        proc=subprocess.Popen(c,env={**os.environ,'HARMONIZED_MODE':g[-1]},stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT,text=True)
        try:
            for line in proc.stdout:
                f.write(line);f.flush()
                if '{"step":' not in line:continue
                r=json.loads(line[line.index('{"step":'):])
                r['t']=r['t'][0]
                audit.append(r)
                assert r['applied_ratio']<=.10001 and r['structural']<=.05*r['pixel']+1e-6
                if r['step']==1 or r['step']%100==0:print(g,k,r,flush=True)
                if r['applied_ratio']>0 and 'PILOT_READY' in os.environ:
                    o.finite(pd.DataFrame(audit))
                    note('FIRST ACTIVE STEP '+str((g,k,r)))
            if proc.wait():raise RuntimeError(log.read_text()[-2500:])
        except BaseException:
            if proc.returncode is None:proc.terminate();proc.wait()
            raise
    t=pd.DataFrame(audit)
    o.finite(t)
    assert t.step.tolist()==list(range(1,1501)) and o.adapter(dest)
    assert t.applied_ratio.max()>0 and (t[t.t>=200].applied_ratio==0).all()
    t.to_csv(dest/'steps.csv',index=False)
    if g[-1]!='B':
        assert pd.read_csv(o.M/(g[:3]+'_B')/k/'steps.csv').t.equals(t.t)
    done.write_text(json.dumps(dict(manifest=manifest,sha=sha(dest/o.W),seconds=t.seconds.max()),indent=2))
def run():
    lock=(o.MODELS/'train.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    started=time.time()
    print('START',time.ctime(),P,flush=True)
    arms=''
    for block in ['BCDE','F','G']:
        if arms:
            need=max(3600,(time.time()-started)*1.25/len(arms))
            if time.time()-started+need>8*3600:
                print('Skipping remaining optional arms for time budget');break
        for i,(g,k) in enumerate(queue(block),1):
            print(time.ctime(),'TRAIN',i,'/',len(queue(block)),g,k,flush=True)
            train(g,k)
        print('GENERATING',block,flush=True)
        subprocess.run([sys.executable,'-u','-m','standard_methods.pilot.run','generate',block],check=True)
        arms+=block
        print('EVALUATING',arms,flush=True)
        subprocess.run([sys.executable,'-u','-m','standard_methods.pilot.score',arms],check=True)
        print('COMPLETE',arms,time.ctime(),flush=True)
    print('DONE',arms,time.ctime())
if __name__=='__main__':
    if sys.argv[1]=='generate':
        tasks=queue(sys.argv[2])
        o.generate(tasks)
        if any(not o.valid(o.I/g/k/f'{s}.png') for g,k in tasks for s in o.SEEDS):o.generate(tasks)
    elif sys.argv[1]=='launch':
        try:run()
        except BaseException as e:
            note('FAILED '+repr(e)[-1500:]);raise
