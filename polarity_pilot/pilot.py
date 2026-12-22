from pathlib import Path
import json,sys,csv,fcntl,subprocess
import numpy as np,pandas as pd
from PIL import Image,ImageOps
from external_phase2 import run as base
from fields import desc,GRAY
from config_external import caption
from evaluate_synthetic import screened_sample
P=Path('polarity_pilot'); D=P/'Data'; E=Path('external_phase2')
keys=['needle_0.5','with_impurity','without_impurity']
arms=['inverted_005','original_0','inverted_0']
def control(k):return E/'Data/models/unconstrained_005'/k
def cmd(k,arm,out,smoke=False):
    c=base.command(k,False,.05 if arm.endswith('005') else 0.,out,smoke=smoke)
    c[2]=str(P/'trainer.py')
    if arm.startswith('inverted'):c.append('--invert')
    return c
def check_t(out,k,n):
    a=pd.read_csv(out/'audit.csv');b=pd.read_csv(control(k)/'audit.csv')
    assert len(a)==n and a.t.tolist()==b.t.tolist()[:n],(out,'timesteps differ')
    print('matched timesteps',n,k,out,flush=True)
def plan():
    jobs=[]
    for k in keys:
        assert base.adapter(control(k))
        assert json.loads((control(k)/'command.json').read_text())==base.command(k,False,.05,control(k))
        for arm in arms:
            out=D/'models'/arm/k
            jobs.append((k,arm,out,cmd(k,arm,out)))
    assert len(jobs)==9
    return jobs
def generate(jobs,smoke=False):
    import torch
    from diffusers import StableDiffusionPipeline
    pipe=StableDiffusionPipeline.from_pretrained(base.BASE,torch_dtype=torch.float16).to('cuda')
    pipe.set_progress_bar_config(disable=True)
    assert pipe.safety_checker is not None
    name='smoke' if smoke else 'generated'
    with (P/(name+'.csv')).open('a',buffering=1) as f:
        log=csv.writer(f)
        if not f.tell():log.writerow(['arm','key','slot','seed','attempt','status'])
        for k,arm,out,_ in jobs:
            dest=D/name/arm/k;dest.mkdir(exist_ok=True,parents=True)
            pipe.load_lora_weights(str(out))
            def draw(seed):
                result=pipe(caption(k),height=512,width=512,num_inference_steps=30,guidance_scale=7.5,generator=torch.Generator('cuda').manual_seed(seed))
                if arm.startswith('inverted') and not result.nsfw_content_detected[0]:
                    im=ImageOps.invert(result.images[0])
                    with torch.inference_mode():
                        _,flags=pipe.run_safety_checker(np.asarray(im,dtype=np.float32)[None]/255.,'cuda',torch.float16)
                    result.nsfw_content_detected=flags
                    result.images[0]=im
                return result
            for slot in ([42] if smoke else base.SEEDS):
                file=dest/f'{slot}.png'
                if base.valid(file):continue
                im=screened_sample(draw,arm,k,slot,log)
                if im is not None:
                    tmp=dest/'pending.png';im.save(tmp);assert base.valid(tmp);tmp.replace(file)
                if smoke:assert im is not None and np.isfinite(list(desc(im).values())).all()
            pipe.unload_lora_weights()
            print('generated',arm,k,len(list(dest.glob('*.png'))),flush=True)
if __name__=='__main__':
    D.mkdir(exist_ok=True)
    lock=(D/'pilot.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    jobs=plan()
    if '--smoke' in sys.argv:
        k,arm=keys[0],arms[0];out=D/'test'
        base.train(out,cmd(k,arm,out,True),20);check_t(out,k,20)
        generate([(k,arm,out,None)],True)
        (D/'passed').touch()
    else:
        assert (D/'passed').exists()
        for j,(k,arm,out,c) in enumerate(jobs,1):
            print('TRAIN',j,'of 9',k,arm,flush=True)
            if not (base.adapter(out) and (out/'complete').exists()):base.train(out,c,1500)
            check_t(out,k,1500)
        generate(jobs)
        subprocess.run([sys.executable,'-B','-u',str(P/'evaluate.py')],check=True)
