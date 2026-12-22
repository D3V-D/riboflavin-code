"""Run in /workspace with python -B -u. Use --dry-run for historical validation."""
import argparse,csv,fcntl,json,subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from run_and_eval_offset005 import (BASE,MODELS,D,E,SEEDS,command,adapter,valid,caption,
    extract,prepare,finite,inputs,fit,NAMES,RED,ALL,FAMILIES)

P=D/'offset0025_pilot'
M=P/'adapters'
I=P/'images'
FAIL=[('ds1',k) for k in ('12.5_type_0','1_type_1','25_type_0','6.25_type_0')]
GUARD=[('ds1','50_type_0'),('ds2','1'),('ds2','50')]
QUEUE=[(ds+'_'+arm,k) for arm in ('dynamic','unconstrained') for ds,k in FAIL+GUARD]

def cmd(g,k):
    c=command(g,k,M/g/k)
    assert c[-2:]==['--noise_offset','0.05']
    assert c[c.index('--max_train_steps')+1]=='1500' and c[c.index('--seed')+1]=='42'
    return c[:-1]+['0.025']

def selected(df):
    blocks=[]
    for g,k in QUEUE:
        x=df[(df.group==g)&(df.key==k)].sort_values('seed')
        assert x.seed.tolist()==SEEDS and (x.label==float(k.split('_')[0])).all(),(g,k)
        finite(x[ALL])
        blocks.append(x[['group','key','label','seed','filename']+ALL])
    return pd.concat(blocks,ignore_index=True)

def train():
    for i,(g,k) in enumerate(QUEUE,1):
        out=M/g/k
        if adapter(out):
            continue
        out.mkdir(parents=True,exist_ok=True)
        c=cmd(g,k)
        (out/'command.json').write_text(json.dumps(c,indent=2))
        print('TRAIN',i,'/14',g,k,flush=True)
        subprocess.run(c,check=True)
        assert adapter(out)
        print('TRAINED',g,k)

def generate():
    import torch
    from diffusers import StableDiffusionPipeline
    pipe=None
    with (P/'generation.csv').open('a',buffering=1) as f:
        log=csv.writer(f)
        if not f.tell():
            log.writerow(['group','key','seed','status'])
        for g,k in QUEUE:
            dest=I/g/k
            dest.mkdir(parents=True,exist_ok=True)
            missing=[s for s in SEEDS if not valid(dest/f'{s}.png')]
            if not missing:
                continue
            if pipe is None:
                pipe=StableDiffusionPipeline.from_pretrained(BASE,torch_dtype=torch.float16).to('cuda')
                pipe.set_progress_bar_config(disable=True)
            pipe.load_lora_weights(str(M/g/k))
            for s in missing:
                result=pipe(caption(k),height=512,width=512,num_inference_steps=30,guidance_scale=7.5,
                            generator=torch.Generator('cuda').manual_seed(s))
                assert result.nsfw_content_detected is not None
                if result.nsfw_content_detected[0]:
                    log.writerow([g,k,s,'flagged'])
                    print('FLAGGED',g,k,s)
                    continue
                tmp=dest/'pending.png'
                result.images[0].save(tmp)
                assert valid(tmp)
                tmp.replace(dest/f'{s}.png')
                log.writerow([g,k,s,'saved'])
                if (s-41)%10==0:
                    print('GENERATE',g,k,s-41,'/100')
            pipe.unload_lora_weights()

def row(task):
    g,k,s=task
    p=I/g/k/f'{s}.png'
    if not valid(p):
        raise RuntimeError(f'Incomplete matched seeds: {p}. No substitution allowed.')
    return dict(group=g,key=k,seed=s,label=float(k.split('_')[0]),filename=str(p),
                brightness=np.asarray(prepare(p).convert('L')).mean(),**extract(p))

def save(df,name):
    finite(df)
    tmp=P/(name+'.tmp')
    df.to_csv(tmp,index=False)
    finite(pd.read_csv(tmp))
    tmp.replace(P/(name+'.csv'))

def distance(x,sd):
    return np.median(pdist(x[RED].to_numpy()/sd[RED].to_numpy()))/np.sqrt(63)

def evaluate(frames,real,dry):
    data=pd.concat([x.assign(offset=o) for o,x in frames.items()],ignore_index=True)
    rows=[]
    for ds,r in real.items():
        d=data[data.group.str.startswith(ds)].copy()
        for cols in (RED,NAMES):
            sc,clf,_=fit(r,names=cols)
            d['rf'+str(len(cols))]=clf.predict(sc.transform(d[cols].to_numpy())).astype(float)
        for (g,k,o),t in d.groupby(['group','key','offset']):
            ref=r[r.key==k]
            sd=ref[NAMES].std()
            z=((t[NAMES].mean()-ref[NAMES].mean())/sd).abs()
            assert np.isfinite(z).all()
            rows.append(dict(ds=ds,key=k,arm=g[4:],offset=o,subset='failure' if (ds,k) in FAIL else 'guardrail',
                rf63=100*(t.rf63==t.label).mean(),rf71=100*(t.rf71==t.label).mean(),
                balanced=np.mean([z[c].mean() for c in FAMILIES]),texture=z[FAMILIES[4]+FAMILIES[5]].mean(),
                maz71=z.mean(),maz63=z[RED].mean(),area_sd=t.area_fraction.std()/sd.area_fraction,
                diversity=distance(t,sd)/distance(ref,sd)))
    per=pd.DataFrame(rows)
    assert len(per)==14*len(frames)
    def avg(keys):
        return per.groupby(keys+['offset']).mean(numeric_only=True).reset_index()
    tables={'per_cohort':per,'pooled_cohorts':avg(['ds','key']),'by_arm':avg(['subset','arm']),'summary':avg(['subset'])}
    for name,t in tables.items():
        finite(t)
        if not dry:save(t,name)
    if dry:
        check=pd.read_csv(E/'rf_per_cohort.csv',dtype={'key':str})
        for v in per.itertuples():
            for spec in [63,71]:
                x=check[(check.group==v.ds+'_'+v.arm)&(check.key==v.key)&(check.noise_offset==v.offset)&(check.spec==spec)]
                assert np.isclose(x.accuracy.item()*100,getattr(v,'rf'+str(spec)))
        print('Validated 56 historical RF scores, 2800 matched records, 14 jobs and finite evaluation tables')
        return
    lines=['# DS1 and DS2 noise offset pilot','','100 matched seeds (42-141), guidance 7.5, 30 steps. Accuracy in percent. Lower MAZ is better. Both diversity ratios target 1.','',
           'Equal cohort weights. Texture combines Gabor features excluding means with local texture and frequency features. Distance uses 63 real-standardized descriptors.','']
    for name in ['summary','by_arm']:
        t=tables[name]
        lines+=['## '+name.replace('_',' ').title(),'','|'+'|'.join(t.columns)+'|','|'+ '---|'*len(t.columns)]
        for vals in t.itertuples(index=False,name=None):
            lines.append('|'+'|'.join(v if isinstance(v,str) else f'{v:.3f}' for v in vals)+'|')
        lines.append('')
    (P/'summary.md').write_text('\n'.join(lines))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--dry-run',action='store_true')
    dry=parser.parse_args().dry_run
    lock=(MODELS/'train.lock').open()
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert len(set(QUEUE))==14 and SEEDS==list(range(42,142))
    for g,k in QUEUE:
        cmd(g,k)
        print(g,k,M/g/k,I/g/k)
    old,real=inputs()
    frames={0.:selected(old),.05:selected(pd.read_csv(E/'synthetic_features.csv',dtype={'key':str}))}
    if not dry:
        P.mkdir(parents=True,exist_ok=True)
        train()
        generate()
        print('EXTRACT 1400')
        import multiprocessing as mp
        with ProcessPoolExecutor(6,mp_context=mp.get_context('spawn')) as pool:
            pilot=pd.DataFrame(pool.map(row,[(g,k,s) for g,k in QUEUE for s in SEEDS],chunksize=10))
        frames[.025]=selected(pilot)
        save(frames[.025],'synthetic_features')
    evaluate(frames,real,dry)
    print('DONE',P)
