"""Sequential SD1.5 offset experiment. Run from /workspace with python -B -u."""
import csv, fcntl, json, os, shutil, subprocess, sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from PIL import Image
from scipy import stats
from scipy.spatial.distance import pdist
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score
from safetensors import safe_open
from features import NAMES, HELDOUT_10, prepare, extract
from structural import ORDER
from run_ml_benchmarks import fit
from run_all_24_loras import BASE, MODELS, jobs, training_command, caption
from evaluate_synthetic import screened_sample

M, I, E = map(Path, ('lora_models_offset005','generated_images_offset005','eval_results_offset005'))
D = Path('eval_results_diagnostics')
P = D/'noise_offset_005_pilot'
PILOTS = {'ds1_50_type_0','ds1_50_type_1','ds2_1','ds2_50'}
W = 'pytorch_lora_weights.safetensors'
SEEDS = list(range(42,142))
ALL = NAMES + ['brightness']
RED = [c for c in NAMES if not (c.startswith('gabor_') and c.endswith('_mean'))]
SPECS = {'71':NAMES,'64':RED+['brightness'],'63':RED}
FAMILIES = [NAMES[:5]+NAMES[12:14]+['fractal_dim','solidity','aspect_ratio','lcc_fraction','lacunarity','orientation_coherence'],
            NAMES[9:12]+['euler_number','branch_density'], NAMES[5:9], ['lab_b_mean'],
            [c for c in RED if c.startswith('gabor_')],
            NAMES[14:19]+['fft_energy','laplacian_variance','high_freq_fft_ratio']]
assert sorted(sum(FAMILIES,[])) == sorted(RED) and len(RED)==63
SETS = dict(all_71=NAMES,reduced_63=RED,explicit_64=SPECS['64'],heldout_10=HELDOUT_10,loss_related_16=ORDER)

def command(g,k,out):
    dynamic = g.endswith('_dynamic')
    cmd = training_command(g[:3]+('_constrained' if dynamic else '_unconstrained'), k,out,balanced=dynamic)
    if not dynamic:
        cmd[cmd.index('--structural_loss_weight')+1]='0.0'
    assert cmd[cmd.index('--structural_loss_weight')+1]==('0.05' if dynamic else '0.0')
    assert ('--balanced_v2' in cmd)==dynamic
    return cmd+['--noise_offset','0.05']

def adapter(folder):
    if not (folder/W).is_file():
        return False
    with safe_open(folder/W,framework='pt',device='cpu') as f:
        return bool(f.keys())

def valid(path):
    try:
        with Image.open(path) as im:
            return im.format=='PNG' and im.size==(512,512) and im.mode=='RGB' and any(a<b for a,b in im.getextrema())
    except (OSError,ValueError):
        return False

def copy(src,dst):
    dst.parent.mkdir(parents=True,exist_ok=True)
    tmp=dst.with_suffix('.tmp')
    shutil.copyfile(src,tmp)
    tmp.replace(dst)

def plan(dry):
    cohorts=[(g[:3],k) for g,k in jobs() if g.endswith('_constrained')]
    queue=[]
    reused=train=0
    for arm in ('dynamic','unconstrained'):
        for ds,k in cohorts:
            g=ds+'_'+arm
            out,images=M/g/k,I/g/k
            queue.append((g,k))
            src=P/(ds+'_'+k)
            if arm=='dynamic' and src.name in PILOTS:
                assert adapter(src/'adapter')
                assert json.loads((src/'run.json').read_text())['cmd']==command(g,k,(src/'adapter').resolve())
                log=pd.read_csv(src/'generation.csv')
                assert list(log.loc[log.status=='saved','seed'])==SEEDS
                if not dry and not adapter(out):
                    copy(src/'adapter'/W,out/W)
                for s in SEEDS:
                    file=src/'images'/f'{s}.png'
                    assert valid(file),file
                    if not dry and not valid(images/file.name):
                        copy(file,images/file.name)
                reused+=1
                action='reuse pilot'
            elif adapter(out):
                action='resume' if not all(valid(images/f'{s}.png') for s in SEEDS) else 'complete'
            else:
                command(g,k,out)
                train+=1
                action='train'
            print(action,g,k)
    assert len(set(queue))==36 and reused==4
    print('Pilots:',reused,'training jobs:',train,'paths:',M,I,E)
    return queue

def train_all(queue):
    todo=[(g,k) for g,k in queue if not adapter(M/g/k)]
    for i,(g,k) in enumerate(todo,1):
        out=M/g/k
        out.mkdir(parents=True,exist_ok=True)
        cmd=command(g,k,out)
        (out/'command.json').write_text(json.dumps(cmd,indent=2))
        print(f'TRAIN {i}/{len(todo)}',g,k,flush=True)
        subprocess.run(cmd,check=True)
        assert adapter(out)
        print('TRAINED',g,k)

def generate(queue):
    import torch
    from diffusers import StableDiffusionPipeline
    pipe=None
    I.mkdir(exist_ok=True)
    log=I/'generation_log.csv'
    with log.open('a',buffering=1) as f:
        writer=csv.writer(f)
        if not f.tell():
            writer.writerow(['group','key','slot','seed','attempt','status'])
        for g,k in queue:
            dest=I/g/k
            dest.mkdir(parents=True,exist_ok=True)
            missing=[s for s in SEEDS if not valid(dest/f'{s}.png')]
            if not missing:
                print('COMPLETE',g,k)
                continue
            if pipe is None:
                pipe=StableDiffusionPipeline.from_pretrained(BASE,torch_dtype=torch.float16).to('cuda')
                pipe.set_progress_bar_config(disable=True)
            pipe.load_lora_weights(str(M/g/k))
            def draw(seed):
                return pipe(caption(k),height=512,width=512,num_inference_steps=30,guidance_scale=7.5,
                            generator=torch.Generator('cuda').manual_seed(seed))
            for s in missing:
                im=screened_sample(draw,g,k,s,writer)
                if im is not None:
                    tmp=dest/'pending.png'
                    im.save(tmp)
                    assert valid(tmp)
                    tmp.replace(dest/f'{s}.png')
                if (s-41)%10==0:
                    print('GENERATE',g,k,s-41,'/100')
            pipe.unload_lora_weights()

def row(task):
    g,k,s,seed=task
    p=I/g/k/f'{s}.png'
    if not valid(p):
        raise RuntimeError(f'Missing screened image {p}, resume to retry')
    return dict(group=g,key=k,label=float(k.split('_')[0]),slot=s,seed=seed,filename=str(p),
                brightness=np.asarray(prepare(p).convert('L')).mean(),**extract(p))

def finite(df):
    if df.isna().any().any() or not np.isfinite(df.select_dtypes('number')).all().all():
        raise ValueError('Nonfinite data: '+str(df.columns[df.isna().any()]))

def save(name,df):
    finite(df)
    tmp=E/(name+'.tmp')
    df.to_csv(tmp,index=False)
    finite(pd.read_csv(tmp))
    tmp.replace(E/(name+'.csv'))

def inputs():
    old=pd.read_csv('eval_results_full/synthetic_features.csv',dtype={'key':str})
    cached=pd.read_csv(D/'synthetic.csv',dtype={'key':str})
    old=old.merge(cached[['filename','brightness']],on='filename',how='left',validate='one_to_one')
    finite(old)
    real={ds:pd.read_csv(D/(ds+'_real.csv'),dtype={'key':str}) for ds in ('ds1','ds2')}
    for ds,d in real.items():
        finite(d[ALL])
        assert (d.groupby('key')[ALL].std()>0).all().all()
        assert len(d)==(3108 if ds=='ds1' else 5154)
    return old,real

def analyze(old,new,real,check=False):
    tests,sets,div,coh,rf,per=[],[],[],[],[],[]
    for ds,r in real.items():
        models={spec:fit(r,names=cols) for spec,cols in SPECS.items()}
        for offset,frame in [(0.,old),(.05,new)]:
            for g,b in frame[frame.group.str.startswith(ds)].groupby('group'):
                tag=dict(group=g,noise_offset=offset)
                assert set(b.key)==set(r.key)
                for spec,cols in SPECS.items():
                    scaler,clf,reg=models[spec]
                    x=scaler.transform(b[cols].to_numpy())
                    y=b.label.to_numpy()
                    pred=clf.predict(x).astype(float)
                    est=reg.predict(x)
                    rf.append(dict(**tag,spec=spec,n=len(b),accuracy=accuracy_score(y.astype(str),pred.astype(str)),
                                   macro_f1=f1_score(y.astype(str),pred.astype(str),average='macro'),
                                   mae=mean_absolute_error(y,est),r2=r2_score(y,est)))
                    for k in b.key.unique():
                        mask=b.key.to_numpy()==k
                        per.append(dict(**tag,key=k,spec=spec,n=int(mask.sum()),accuracy=(y[mask]==pred[mask]).mean()))
                for k,t in b.groupby('key'):
                    a=r[r.key==k]
                    ids=dict(**tag,key=k,real_n=len(a),synthetic_n=len(t))
                    mu,sd=a[ALL].mean(),a[ALL].std()
                    z=(t[ALL].mean()-mu)/sd
                    for name,cols in SETS.items():
                        sets.append(dict(**ids,feature_set=name,maz=z[cols].abs().mean(),rmsz=np.sqrt((z[cols]**2).mean())))
                    balanced=np.mean([z[c].abs().mean() for c in FAMILIES])
                    sets.append(dict(**ids,feature_set='family_balanced',maz=balanced,
                                     rmsz=np.sqrt(np.mean([(z[c]**2).mean() for c in FAMILIES]))))
                    coh.append(dict(**ids,maz=z[NAMES].abs().mean(),rmsz=np.sqrt((z[NAMES]**2).mean()),
                                    maz63=z[RED].abs().mean(),family_maz=balanced,brightness=t.brightness.mean(),
                                    brightness_z=z.brightness,area_fraction=t.area_fraction.mean(),area_z=z.area_fraction))
                    def distance(d):
                        return np.median(pdist((d[RED]-mu[RED])/sd[RED]))/np.sqrt(63)
                    div.append(dict(**ids,real_distance=distance(a),synthetic_distance=distance(t),
                                    real_area_sd=a.area_fraction.std(),synthetic_area_sd=t.area_fraction.std()))
                    if offset:
                        x,y=a[ALL].to_numpy(),t[ALL].to_numpy()
                        welch=stats.ttest_ind(x,y,equal_var=False)
                        mw=stats.mannwhitneyu(x,y,alternative='two-sided')
                        tests.append(pd.DataFrame(dict(**ids,feature=ALL,real_mean=mu.values,real_sd=sd.values,
                            synthetic_mean=y.mean(0),synthetic_sd=y.std(0,ddof=1),z=z.values,
                            welch_t=welch.statistic,welch_p=welch.pvalue,mw_u=mw.statistic,mw_p=mw.pvalue,
                            wasserstein=[stats.wasserstein_distance(v,w) for v,w in zip(x.T,y.T)])))
    tt=pd.concat(tests,ignore_index=True)
    for method in ('welch','mw'):
        tt[method+'_q']=stats.false_discovery_control(tt[method+'_p'].to_numpy(),method='bh')
    tables=dict(two_sample=tt,feature_set_summary=pd.DataFrame(sets),cohort_summary=pd.DataFrame(coh),
                diversity_summary=pd.DataFrame(div),rf_transfer=pd.DataFrame(rf),rf_per_cohort=pd.DataFrame(per))
    for name,df in tables.items():
        finite(df)
        if not check:
            save(name,df)
    lines=['# Offset experiment','',
           'Fixed weight is a historical reference at zero offset only. MAZ is averaged equally over cohorts. '
           'RF scores use all synthetic images per dataset and arm. BH correction is across all new feature tests per method. '
           'Diversity is median pairwise Euclidean distance scaled by real cohort SD and divided by sqrt(63).','',
           '|Dataset and arm|Offset|MAZ71|MAZ63|Family MAZ|Acc71|Acc64|Acc63|F1 63|MAE 63|R2 63|',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    means=tables['cohort_summary'].groupby(['group','noise_offset'])[['maz','maz63','family_maz']].mean()
    scores=tables['rf_transfer'].set_index(['group','noise_offset','spec'])
    for (g,o),v in means.iterrows():
        s=scores.loc[(g,o,'63')]
        vals=[*v,*[scores.loc[(g,o,c),'accuracy'] for c in SPECS],s.macro_f1,s.mae,s.r2]
        lines.append(f'|{g}|{o:.2f}|'+ '|'.join(f'{n:.4f}' for n in vals)+'|')
    if not check:
        lines.extend(['',f'Retry substitutions at offset 0.05: {int((new.slot!=new.seed).sum())} of {len(new)}. See generation_log.csv for actual seeds.'])
        (E/'summary_2x2.md').write_text('\n'.join(lines)+'\n')
    print('Verified finite tables', {k:len(v) for k,v in tables.items()})

def main():
    dry=sys.argv[1:]==['--dry-run']
    if not dry and len(sys.argv)>1:
        raise SystemExit('Use --dry-run or no arguments')
    lock=(MODELS/'train.lock').open()
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    old,real=inputs()
    queue=plan(dry)
    if dry:
        mock=old[~old.group.str.endswith('_fixed')]
        assert len(mock)==3600
        analyze(old,mock,real,check=True)
        return
    train_all(queue)
    generate(queue)
    log=pd.read_csv(I/'generation_log.csv',dtype={'key':str})
    finite(log)
    saved={(v.group,v.key,v.slot):v.seed for v in log.itertuples() if v.status=='saved'}
    tasks=[(g,k,s,saved.get((g,k,s),s)) for g,k in queue for s in SEEDS]
    print('EXTRACT',len(tasks))
    import multiprocessing as mp
    with ProcessPoolExecutor(6,mp_context=mp.get_context('spawn')) as pool:
        new=pd.DataFrame(pool.map(row,tasks,chunksize=10))
    assert len(new)==3600
    E.mkdir(exist_ok=True)
    save('synthetic_features',new)
    analyze(old,new,real)
    for file in E.glob('*.csv'):
        finite(pd.read_csv(file))
    print('DONE',E)

if __name__=='__main__':
    main()
