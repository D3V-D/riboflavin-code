"""From /workspace, PYTHONPATH=/workspace:/workspace/external_phase2."""
from config_external import *
from run_all_24_loras import training_command,BASE
from run_and_eval_offset005 import adapter,valid,SEEDS
from evaluate_synthetic import screened_sample
import subprocess,json,csv,fcntl,sys,pandas as pd,hashlib
from fields import GRAY,desc
from concurrent.futures import ProcessPoolExecutor
from scipy.stats import wasserstein_distance
from scipy.spatial.distance import pdist
M=D/'models';I=D/'generated'
def command(key,dyn,offset,out,smoke=False):
    c=training_command('ds2_constrained' if dyn else 'ds2_unconstrained',key,out,balanced=dyn,smoke=smoke)
    c[c.index('train_text_to_image_lora.py')]='external_phase2/train.py'
    for flag,value in [('--train_data_dir',P/'manifest.csv'),('--baselines_path',P/'baselines.json')]:c[c.index(flag)+1]=str(value)
    if '--audit_steps' not in c:c.append('--audit_steps')
    return c+['--noise_offset',str(offset)]
def schedule():
    a=pd.read_csv(P/'manifest.csv')
    keys=json.loads((P/'baselines.json').read_text())
    assert set(a.key)==set(keys) and len(keys)==8 and len(a)==3335
    jobs=[]
    for key in sorted(keys):
        for offset in (0.,.05):
            for dyn in (True,False):
                arm=('dynamic' if dyn else 'unconstrained')+('_005' if offset else '_0')
                out=M/arm/key
                cmd=command(key,dyn,offset,out)
                assert cmd[cmd.index('--max_train_steps')+1]=='1500'
                assert cmd[cmd.index('--structural_loss_weight')+1]==('0.05' if dyn else '0.0')
                jobs.append((key,arm,out,cmd))
    assert len({j[2] for j in jobs})==32
    return jobs
def train(out,c,steps):
    out.mkdir(parents=True,exist_ok=True)
    (out/'command.json').write_text(json.dumps(c))
    with (out/'training.log').open('w',buffering=1) as log, subprocess.Popen(c,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True) as proc:
        for line in proc.stdout:
            log.write(line)
            if '{"step":' in line:
                j=json.loads(line[line.index('{"step":'):])
                if j['step']==1 or j['step']%100==0:print(out.name,'step',j['step'],'loss',j['loss'],flush=True)
        if proc.wait():raise RuntimeError(f'See {out}/training.log')
    stats=[]
    for line in (out/'training.log').read_text(errors='replace').splitlines():
        if '{"step":' in line:stats.append(json.loads(line[line.index('{"step":'):]))
    s=pd.DataFrame(stats)
    assert adapter(out) and list(s.step)==list(range(1,steps+1)) and np.isfinite(s.select_dtypes('number')).all().all()
    if '--balanced_v2' in c:
        assert s.structural.max()>0 and s.weight.max()<=.010001
        assert all(v==0 for v,t in zip(s.structural,s.t) if t[0]>=200)
    s.to_csv(out/'audit.csv',index=False)
    print('PASS',out,'steps',len(s),'active',int((s.structural>0).sum()),'peak GiB',s.peak_reserved.max()/2**30,'loss',s.loss.mean(),'grad max',s.grad.max(),flush=True)
    (out/'complete').touch()
def generate(jobs):
    import torch
    from diffusers import StableDiffusionPipeline
    pipe=None
    with (P/'generation.csv').open('a',buffering=1) as log:
        writer=csv.writer(log)
        if not log.tell():writer.writerow(['group','key','slot','seed','attempt','status'])
        for k,arm,out,_ in jobs:
            dest=I/arm/k;dest.mkdir(parents=True,exist_ok=True)
            missing=[s for s in SEEDS if not valid(dest/f'{s}.png')]
            if not missing:continue
            if pipe is None:
                pipe=StableDiffusionPipeline.from_pretrained(BASE,torch_dtype=torch.float16).to('cuda')
                pipe.set_progress_bar_config(disable=True)
            pipe.load_lora_weights(str(out))
            def draw(seed):
                return pipe(caption(k),height=512,width=512,num_inference_steps=30,guidance_scale=7.5,generator=torch.Generator('cuda').manual_seed(seed))
            for slot in missing:
                im=screened_sample(draw,arm,k,slot,writer)
                if im is not None:
                    tmp=dest/'pending.png';im.save(tmp);assert valid(tmp);tmp.replace(dest/f'{slot}.png')
            pipe.unload_lora_weights()
            print('GENERATED',arm,k,len(list(dest.glob('*.png'))))
def measure(task):
    k,arm,s,seed=task
    with Image.open(I/arm/k/f'{s}.png') as im:return dict(key=k,arm=arm,slot=s,seed=seed,**desc(im))
def evaluate(jobs):
    a=pd.read_csv(P/'generation.csv');a=a[a.status=='saved'].drop_duplicates(['group','key','slot'],keep='last')
    tasks=[(r.key,r.group,r.slot,r.seed) for r in a.itertuples() if valid(I/r.group/r.key/f'{r.slot}.png')]
    with ProcessPoolExecutor(8,mp_context=__import__('multiprocessing').get_context('spawn')) as pool:g=pd.DataFrame(pool.map(measure,tasks,chunksize=4))
    assert np.isfinite(g.select_dtypes('number')).all().all()
    g.to_csv(P/'synthetic.csv',index=False)
    real=pd.read_csv(P/'real.csv');rows=[]
    for (k,arm),h in g.groupby(['key','arm']):
        r=real[real.key==k];sd=r[GRAY].std();cols=sd[sd>1e-8].index
        def diversity(x):return np.median(pdist(x[cols]/sd[cols]))
        rows.append(dict(key=k,arm=arm,n=len(h),matched=int((h.slot==h.seed).sum()),features=len(cols),
            W=np.mean([wasserstein_distance(h[j],r[j])/sd[j] for j in cols]),MAZ=((h[cols].mean()-r[cols].mean()).abs()/sd[cols]).mean(),
            area_sd=h.area_fraction.std()/r.area_fraction.std(),diversity=diversity(h)/diversity(r)))
    scores=pd.DataFrame(rows);assert np.isfinite(scores.select_dtypes('number')).all().all()
    scores.to_csv(P/'screening_summary.csv',index=False)
    print('SAVED',len(g),'of 3200, matched',sum(g.slot==g.seed))
if __name__=='__main__':
    lock=(D/'run.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    jobs=schedule()
    if '--smoke' in sys.argv:
        for k in ['needle_5','with_impurity']:
            out=D/'smoke'/k
            train(out,command(k,True,.05,out,True),20)
    elif '--evaluate' in sys.argv:evaluate(jobs)
    elif '--dry' in sys.argv:
        for k,arm,out,c in jobs:print(arm,k)
    else:
        assert all((D/'smoke'/k/'complete').exists() for k in ('needle_5','with_impurity'))
        for i,(k,arm,out,c) in enumerate(jobs,1):
            if adapter(out) and (out/'complete').exists():continue
            print(f'TRAIN {i}/32',arm,k,flush=True)
            train(out,c,1500)
        generate(jobs)
        evaluate(jobs)
