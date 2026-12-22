"""Run from /workspace with python -B -u run_overnight_phase2.py [--dry-run]."""
import argparse, csv, fcntl, json, os, subprocess, sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from typing import NamedTuple
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from sklearn.metrics import mean_absolute_error, r2_score
from run_and_eval_offset005 import (MODELS, BASE, D, E, command, adapter, valid, caption,
    extract, prepare, fit, RED, NAMES, ALL, FAMILIES, ORDER, HELDOUT_10, finite)
from structural import match_key

ROOT=D/'overnight_phase2'
ST={i:ROOT/n for i,n in enumerate(['stage1_cosine','stage2_shared_lora','stage3_multiseed'],1)}
TRAINER=ROOT/'train_phase2.py'
KEYS={ds:list(json.loads(Path(f'concentration_baselines_{ds}.json').read_text())) for ds in ('ds1','ds2')}
PILOT=[('ds1','12.5_type_0',42),('ds1','12.5_type_0',123),('ds1','6.25_type_0',42),
       ('ds1','50_type_0',42),('ds2','1',42)]
ARMS=['unconstrained','dynamic']

class Job(NamedTuple):
    stage:int
    ds:str
    arm:str
    key:str
    seed:int

    @property
    def source(self):
        return 1 if self==Job(3,'ds2','dynamic','1',42) else self.stage

    @property
    def folder(self):
        return ST[self.source]/'adapters'/f'{self.ds}_{self.arm}_{self.key}_{self.seed}'

    @property
    def steps(self):
        return 2500 if self.stage==2 else 1000

    def cmd(self):
        c=command(self.ds+'_'+self.arm,self.key,self.folder)
        c[2]=str(TRAINER)
        for flag,val in dict(lr_scheduler='cosine',lr_warmup_steps=200 if self.stage==2 else 100,
                             learning_rate='1e-4',max_train_steps=self.steps,seed=self.seed).items():
            c[c.index('--'+flag)+1]=str(val)
        c+=['--gradient_accumulation_steps','2','--always_sample_offset_noise']
        assert '--scale_lr' not in c and c[c.index('--noise_offset')+1]=='0.05'
        return c

    def grid(self):
        if self.stage==1:
            return [(500,1.,25),(750,1.,25),(1000,1.,100),(1000,.8,100)]
        if self.stage==2:
            return [(1500,1.,25),(2500,1.,100),(2500,.8,25)]
        return [(1000,1.,100)]

JOBS={1:[Job(1,d,'dynamic',k,s) for d,k,s in PILOT],
      2:[Job(2,d,a,'shared',42) for d in KEYS for a in ARMS],
      3:[Job(3,'ds2',a,k,s) for k in ('1','6.25','50') for s in (42,123,456) for a in ARMS]}

def shared(manifest):
    from datasets import Dataset
    with open(manifest) as f:
        rows=list(csv.DictReader(f))
    return Dataset.from_dict(dict(image=[v['path'] for v in rows]*8,
             text=[caption(v['key']) for v in rows]*8,transform=[i for i in range(8) for _ in rows]))

def trainer():
    src=Path('train_text_to_image_lora.py').read_text()
    for old,new in [
        ('parser.add_argument("--cohort_key")','parser.add_argument("--cohort_key")\n    parser.add_argument("--always_sample_offset_noise", action="store_true")'),
        ('if args.noise_offset:', 'if args.always_sample_offset_noise or args.noise_offset:'),
        ('from run_all_24_loras import cohort_dataset','from run_all_24_loras import cohort_dataset\n        from run_overnight_phase2 import shared'),
        ('"train": cohort_dataset(args.train_data_dir, args.cohort_key)','"train": shared(args.train_data_dir) if args.cohort_key == "shared" else cohort_dataset(args.train_data_dir, args.cohort_key)'),
        ('if global_step % args.checkpointing_steps == 0:', 'if global_step in ((1500, 2500) if args.cohort_key == "shared" else ((500, 750, 1000) if "stage1_cosine" in args.output_dir else (1000,))):'),
        ('unet_lora_layers_to_save = get_peft_model_state_dict(model)','unet_lora_layers_to_save = convert_state_dict_to_diffusers(get_peft_model_state_dict(model))')]:
        assert src.count(old)==1,old
        src=src.replace(old,new)
    compile(src,str(TRAINER),'exec')
    return src

def train(stage):
    for i,j in enumerate(JOBS[stage],1):
        out=j.folder
        if adapter(out) and all(adapter(out/f'checkpoint-{s}') for s,_,_ in j.grid()):
            print('REUSE',out)
            continue
        assert j.source==stage
        out.mkdir(parents=True,exist_ok=True)
        c=j.cmd()
        (out/'command.json').write_text(json.dumps(c,indent=2))
        print('TRAIN',stage,i,j,flush=True)
        subprocess.run(c,check=True)
        assert adapter(out) and all(adapter(out/f'checkpoint-{s}') for s,_,_ in j.grid())
        print('TRAINED',j)

def grid(stage):
    for j in JOBS[stage]:
        for s,c,n in j.grid():
            for key in KEYS[j.ds] if j.key=='shared' else [j.key]:
                dest=ST[j.source]/'images'/j.folder.name/f'{s}_{c:.2f}'/key
                yield j,s,c,n,key,dest

def generate(stage):
    import torch
    from diffusers import StableDiffusionPipeline
    pipe=loaded=None
    log=ST[stage]/'generation.csv'
    with log.open('a',buffering=1) as f:
        writer=csv.writer(f)
        if not f.tell():
            writer.writerow(['adapter','step','scale','key','seed','status'])
        for j,s,c,n,key,dest in grid(stage):
            if stage!=j.source:continue
            dest.mkdir(parents=True,exist_ok=True)
            missing=[v for v in range(42,42+n) if not valid(dest/f'{v}.png')]
            if not missing:continue
            if pipe is None:
                pipe=StableDiffusionPipeline.from_pretrained(BASE,torch_dtype=torch.float16).to('cuda')
                pipe.set_progress_bar_config(disable=True)
            folder=j.folder/f'checkpoint-{s}'
            if loaded!=folder:
                if loaded:pipe.unload_lora_weights()
                pipe.load_lora_weights(str(folder),adapter_name='phase2')
                loaded=folder
            pipe.set_adapters(['phase2'],adapter_weights=[c])
            applied=[m.scaling['phase2'] for m in pipe.unet.modules() if isinstance(getattr(m,'scaling',None),dict) and 'phase2' in m.scaling]
            assert applied and all(abs(x-c)<1e-6 for x in applied)
            for seed in missing:
                for attempt in range(2):
                    result=pipe(caption(key),height=512,width=512,num_inference_steps=30,guidance_scale=7.5,
                                generator=torch.Generator('cuda').manual_seed(seed))
                    if result.nsfw_content_detected is None:raise RuntimeError('Screening unavailable')
                    flagged=result.nsfw_content_detected[0]
                    if not flagged:
                        tmp=dest/'pending.png'
                        result.images[0].save(tmp)
                        assert valid(tmp)
                        tmp.replace(dest/f'{seed}.png')
                    writer.writerow([j.folder.name,s,c,key,seed,'flagged' if flagged else 'saved'])
                    if not flagged:break
                    print('FLAGGED',j,s,c,key,seed,attempt)
                if (seed-41)%10==0:print('GENERATE',stage,j.folder.name,s,c,key,seed-41,'/',n)
            print('GENERATED',dest)

def row(path):
    return dict(filename=path,brightness=np.asarray(prepare(path).convert('L')).mean(),**extract(path))

def save(df,path):
    finite(df)
    tmp=path.with_suffix('.tmp')
    df.to_csv(tmp,index=False)
    finite(pd.read_csv(tmp))
    tmp.replace(path)

def read(path):
    return pd.read_csv(path,dtype={'key':str})

def features(stage):
    cache=ST[stage]/'features.csv'
    by_path={}
    for f in [cache]+([ST[1]/'features.csv'] if stage==3 else []):
        if f.exists():
            by_path.update({v['filename']:v for v in read(f)[['filename']+ALL].to_dict('records')})
    meta=[]
    for j,s,c,n,key,dest in grid(stage):
        for seed in range(42,42+n):
            path=dest/f'{seed}.png'
            if valid(path):
                meta.append(dict(ds=j.ds,arm=j.arm,key=key,train_seed=j.seed,step=s,scale=c,
                     seed=seed,filename=str(path),label=float(key.split('_')[0])))
            else:print('EXCLUDED',path)
    pending=[v['filename'] for v in meta if v['filename'] not in by_path]
    if pending:
        print('EXTRACT',len(pending))
        with ProcessPoolExecutor(6) as pool:
            for v in pool.map(row,pending,chunksize=10):by_path[v['filename']]=v
    d=pd.DataFrame([{**v,**by_path[v['filename']]} for v in meta])
    save(d,cache)
    return d


METRICS=['rf63','rf71','mae63','r2_63','mae71','r2_71','balanced','texture','maz71','maz63',
         'heldout10','loss16','brightness_z','area_sd','diversity']
ID=['ds','arm','train_seed','step','scale']
def distance(t,sd):
    return np.median(pdist(t[RED].to_numpy()/sd[RED].to_numpy()))/np.sqrt(63)

def scores(t,reference):
    z=(t[ALL].mean()-reference[0])/reference[1]
    assert np.isfinite(z).all()
    return dict(balanced=np.mean([z[c].abs().mean() for c in FAMILIES]),
                texture=z[FAMILIES[4]+FAMILIES[5]].abs().mean(),maz71=z[NAMES].abs().mean(),
                maz63=z[RED].abs().mean(),heldout10=z[HELDOUT_10].abs().mean(),loss16=z[ORDER].abs().mean(),
                brightness_z=z.brightness,area_sd=t.area_fraction.std()/reference[1].area_fraction,
                diversity=distance(t,reference[1])/reference[2])

def rf(t,full=False):
    result={}
    for q in ('63','71'):
        result['rf'+q]=100*(t['pred'+q]==t.label).mean()
        result['mae'+q]=mean_absolute_error(t.label,t['reg'+q])
        if full:result['r2_'+q]=r2_score(t.label,t['reg'+q])
    return result

def evaluate(stage,new,base,dry=False):
    tables={}
    rows=[];whole=[];preds=[]
    for ds in new.ds.unique():
        real=read(D/(ds+'_real.csv'))
        refs={}
        for key,r in real.groupby('key'):
            sd=r[ALL].std()
            assert (sd>0).all()
            refs[key]=(r[ALL].mean(),sd,distance(r,sd))
        a=new[new.ds==ds].copy()
        b=base[base.group.str.startswith(ds+'_')].copy()
        for cols in [RED,NAMES]:
            sc,clf,reg=fit(real,names=cols)
            for t in [a,b]:
                x=sc.transform(t[cols].to_numpy())
                t['pred'+str(len(cols))]=clf.predict(x).astype(float)
                t['reg'+str(len(cols))]=reg.predict(x)
        preds.append(a[ID+['key','seed','label','pred63','pred71','reg63','reg71']])
        for vals,t in a.groupby(ID):
            info=dict(zip(ID,vals))
            if stage==2:assert set(t.key)==set(KEYS[ds])
            if stage==3:assert set(t.key)=={'1','6.25','50'}
            old=b[b.group==ds+'_'+info['arm']].merge(t[['key','seed']],on=['key','seed'],validate='one_to_one')
            assert len(old)==len(t)
            for name,data in [('phase2',t),('constant1500',old)]:
                part=[]
                for key,sub in data.groupby('key'):
                    assert len(sub)>=2
                    part.append(dict(**info,source=name,key=key,n=len(sub),**rf(sub),**scores(sub,refs[key])))
                rows.extend(part)
                if stage==2:
                    avg=pd.DataFrame(part)[METRICS[6:]].mean().to_dict()
                    whole.append(dict(**info,source=name,n=len(data),**rf(data,True),**avg))
    per=pd.DataFrame(rows)
    tables['per_cohort']=per
    tables['predictions']=pd.concat(preds)
    if stage==1:
        tables['summary']=per.groupby(['source','step','scale'])[METRICS[:2]+METRICS[6:]].mean().reset_index()
    elif stage==2:tables['summary']=pd.DataFrame(whole)
    else:
        x=per[per.source=='phase2']
        assert len(x)==18
        cols=['balanced','heldout10','loss16','rf63','rf71','diversity']
        stats=x.groupby(['key','arm'])[cols].agg(['mean','std'])
        stats.columns=['_'.join(v) for v in stats.columns]
        tables['summary']=stats.reset_index()
    for name,df in tables.items():
        finite(df)
        if not dry:save(df,ST[stage]/(name+'.csv'))
    return tables

def markdown(df):
    lines=['|'+'|'.join(df.columns)+'|','|'+'---|'*len(df.columns)]
    for row in df.itertuples(index=False,name=None):
        lines.append('|'+'|'.join(f'{x:.3f}' if isinstance(x,float) else str(x) for x in row)+'|')
    return lines

def report(last):
    lines=['# Phase 2 overnight results','',
      'Accuracy is in percent. Lower MAZ and MAE are better. Area SD and diversity ratios target 1. '
      'Brightness z is signed. Constant1500 uses the original offset 0.05 per-cohort model at scale 1 on the same generation seeds. '
      'Step, scale and training seed label the Phase 2 comparison. Stage 1 averages the five runs equally. '
      'Stage 2 pools RF predictions and averages descriptors over cohorts. Stage 3 reports sample SD over three training seeds.','',
      'Shared training uses the full augmented manifests and 5000 examples per run. Individual image coverage is not guaranteed. '
      'Safety flags are retried with the original seed. Unresolved seeds are omitted and logged.','']
    for stage in range(1,last+1):
        folder=ST[stage]
        for path in folder.glob('*.csv'):finite(read(path))
        data=read(folder/'features.csv')
        lines+=['## '+folder.name.replace('_',' '),'',f'{len(data)} of {[0,1250,5400,1800][stage]} planned evaluations included.','']
        s=read(folder/'summary.csv')
        if stage==3:
            compact=s[['key','arm']].copy()
            for col in ['balanced','heldout10','loss16','rf63','rf71','diversity']:
                compact[col]=[f'{m:.3f} +/- {sd:.3f}' for m,sd in zip(s[col+'_mean'],s[col+'_std'])]
            s=compact
        lines+=markdown(s)+['']
    tmp=ROOT/'summary.tmp'
    tmp.write_text('\n'.join(lines))
    tmp.replace(ROOT/'overnight_summary.md')

def validate(base):
    from transformers import CLIPTokenizer
    tokenizer=CLIPTokenizer.from_pretrained(BASE,subfolder='tokenizer')
    for ds,n in [('ds1',3108),('ds2',5154)]:
        dataset=shared(f'cohorts_{ds}.csv')
        profiles=json.loads(Path(f'concentration_baselines_{ds}.json').read_text())
        with open(f'cohorts_{ds}.csv') as f:rows=list(csv.DictReader(f))
        assert len(dataset)==8*n and len(set(r['path'] for r in rows))==n
        assert set(r['key'] for r in rows)==set(profiles)
        text=dataset[:n]['text']
        ids=tokenizer(text,padding='max_length',max_length=tokenizer.model_max_length,truncation=True,return_tensors='pt').input_ids
        decoded=tokenizer.batch_decode(ids,skip_special_tokens=True)
        assert all(match_key(t,profiles)==r['key'] for r,t in zip(rows,decoded,strict=True))
        assert dataset[:n]['image']==[r['path'] for r in rows]
        print('CLIP caption and baseline matches',ds,n,len(profiles))
    for stage in ST:
        frames=[]
        for j in JOBS[stage]:
            print('TRAIN' if j.source==stage else 'REUSE',j,j.steps)
            j.cmd()
        for j,s,c,n,k,_ in grid(stage):
            x=base[(base.group==j.ds+'_'+j.arm)&(base.key==k)&(base.seed<42+n)]
            assert sorted(x.seed)==list(range(42,42+n))
            frames.append(x.assign(ds=j.ds,arm=j.arm,step=s,scale=c,train_seed=j.seed))
        data=pd.concat(frames,ignore_index=True)
        assert len(data)==[0,1250,5400,1800][stage]
        test=evaluate(stage,data,base,True)
        print('Historical evaluation test',stage,len(data),len(test['per_cohort']))
    assert len({j.folder for jobs in JOBS.values() for j in jobs})==26
    print('PASS 26 new jobs, 8350 new images, 100 reused images')

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--dry-run',action='store_true')
    parser.add_argument('--generate',type=int,choices=ST)
    args=parser.parse_args()
    if args.generate:
        generate(args.generate)
        return
    lock=(MODELS/'train.lock').open()
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    src=trainer()
    base=read(E/'synthetic_features.csv')
    finite(base)
    if args.dry_run:
        validate(base)
        return
    ROOT.mkdir(parents=True,exist_ok=True)
    if TRAINER.exists():assert TRAINER.read_text()==src
    else:TRAINER.write_text(src)
    for stage in ST:
        ST[stage].mkdir(exist_ok=True)
        print('STAGE',stage)
        train(stage)
        subprocess.run([sys.executable,'-B','-u',__file__,'--generate',str(stage)],check=True)
        evaluate(stage,features(stage),base)
        report(stage)
        print('COMPLETE',stage)
    print('DONE',ROOT)

if __name__=='__main__':
    main()
