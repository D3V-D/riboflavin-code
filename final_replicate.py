import run_and_eval_offset005 as o
from pathlib import Path
import sys,json,subprocess,fcntl
R=Path('eval_results_replication')
def call(*a):subprocess.run([sys.executable,'-Bu',*map(str,a)],check=True)
def main():
    R.mkdir(exist_ok=True)
    q=[(ds+'_'+a,k) for g,k in o.jobs() if g.endswith('_constrained') for ds in [g[:3]] for a in ['unconstrained','dynamic']]
    assert len(set(q))==len(q)==36
    if sys.argv[1:] and sys.argv[1]=='gen':
        root=R/sys.argv[2]
        o.M=root/'models';o.I=root/'images'
        o.generate(q)
        return
    lock=(o.MODELS/'train.lock').open()
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    jobs=[]
    for g,k in q:
        p=o.M/g/k
        assert o.adapter(p)
        if (p/'command.json').exists():cmd=json.loads((p/'command.json').read_text())
        else:
            s=o.P/(g[:3]+'_'+k)
            cmd=json.loads((s/'run.json').read_text())['cmd']
            assert (s/'adapter'/o.W).read_bytes()==(p/o.W).read_bytes()
            p=(s/'adapter').resolve()
        assert cmd==o.command(g,k,p),(g,k,cmd)
        for seed in (123,456):
            out=R/str(seed)/'models'/g/k
            cmd=o.command(g,k,out)
            cmd[cmd.index('--seed')+1]=str(seed)
            jobs.append((out,cmd))
    assert len(jobs)==72
    print('Verified 36 original adapters and command records, 72 new jobs')
    (R/'jobs.json').write_text(json.dumps([c for _,c in jobs],indent=2))
    if '--validate' in sys.argv:return
    for i,(out,c) in enumerate(jobs,1):
        meta=out/'command.json'
        if meta.exists():assert json.loads(meta.read_text())==c
        if o.adapter(out) and meta.exists():continue
        out.mkdir(parents=True,exist_ok=True)
        meta.write_text(json.dumps(c,indent=2))
        print('TRAIN',i,'/72',out,flush=True)
        subprocess.run(c,check=True)
        assert o.adapter(out)
        print('FINISHED',i,out)
    for seed in (123,456):
        call(__file__,'gen',seed)
    print('TRAINING AND GENERATION COMPLETE')
    call('final_metrics.py','full')
    print('REPLICATION COMPLETE')
if __name__=='__main__':main()
