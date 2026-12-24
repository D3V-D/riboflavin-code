"""Detached sequential Model F replication. Run verify before launch."""
from standard_methods.replicate_f.plan import *
from standard_methods.pilot.run import note
import time,fcntl,subprocess

def train(d,k,s,inputs):
    g=d+'_F'
    dest,c=command(d,k,s)
    dest.mkdir(parents=True,exist_ok=True)
    done=dest/'done.json'
    manifest=dict(command=c,arm='F',inputs=inputs)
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
    done.write_text(json.dumps(dict(manifest=manifest,sha=sha(dest/o.W),seconds=t.seconds.max()),indent=2))

def generate(seed):
    tasks=[(ds+'_F',k) for ds,k,s in JOBS if seed==s]
    o.M=R/str(seed)/'adapters'
    o.I=R/str(seed)/'images'
    o.generate(tasks)
    if any(not o.valid(o.I/g/k/f'{slot}.png') for g,k in tasks for slot in o.SEEDS):
        o.generate(tasks)
    assert all(o.valid(o.I/g/k/f'{slot}.png') for g,k in tasks for slot in o.SEEDS)

def launch():
    lock=(o.MODELS/'train.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    inputs=hashes()
    assert json.loads((R/'verified.json').read_text())==dict(inputs=inputs,jobs=[command(*j)[1] for j in JOBS])
    print('START',time.ctime(),R,flush=True)
    for i,(ds,k,s) in enumerate(JOBS,1):
        print(time.ctime(),'TRAIN',i,'/48',ds,k,s,flush=True)
        train(ds,k,s,inputs)
    for s in SEEDS:
        print(time.ctime(),'GENERATE seed',s,flush=True)
        subprocess.run([sys.executable,'-Bu','-m','standard_methods.replicate_f.run','generate',str(s)],check=True)
    print(time.ctime(),'EVALUATE',flush=True)
    subprocess.run([sys.executable,'-Bu','-m','standard_methods.replicate_f.score'],check=True)
    print('DONE',time.ctime(),flush=True)

if __name__=='__main__':
    if sys.argv[1]=='generate':generate(int(sys.argv[2]))
    elif sys.argv[1]=='launch':
        try:launch()
        except BaseException as e:
            note('FAILED '+repr(e)[-1500:]);raise
