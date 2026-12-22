from pathlib import Path
import os,json,sys,subprocess,re,fcntl,shutil
import pandas as pd,numpy as np
from run_overnight_phase2 import Job,MODELS,adapter
P=Path('eval_results_physics_pilot/grad_balanced')
F=Path('eval_results_physics_feasibility')
cohorts=[('ds1','12.5_type_0'),('ds1','6.25_type_0'),('ds2','50')]
arms=['gb_physics','gb_hybrid','gb_dynamic']
def folder(ds,k,a):return P/'adapters'/f'{ds}_{k}_{a}'
def setup():
    for f in ['targets.json','spatial_gpu.py']:
        shutil.copyfile(P.parent/f,P/f)
    s=(P.parent/'physics_aux.py').read_text()
    s=s.replace('penalties.append(torch.stack([terms[ids].mean() for ids in families]).mean())','penalties.append(torch.stack([terms[ids].mean() for ids in families]))')
    s=s.replace('phys=torch.stack(penalties).mean()','phys=list(torch.stack(penalties).mean(0).unbind())')
    s=s.replace('return torch.stack([phys,phys.new_zeros(())])','return phys').replace('return torch.stack([phys,feat])','return phys+[feat]')
    (P/'components.py').write_text(s)
    t=(P.parent/'trainer.py').read_text().replace('from physics_aux import structural_loss','from balance import Balance')
    t=t.replace('    audit_start = time.perf_counter()', '    balance=Balance(lora_layers,args,accelerator)\n    audit_start = time.perf_counter()')
    i=t.index('                pixel = loss.detach()')
    j=t.index('                if not torch.isfinite(loss):',i)
    t=t[:i]+"""                pixel=loss.detach()
                captions=tokenizer.batch_decode(batch['input_ids'],skip_special_tokens=True)
                inputs=(vae,noise_scheduler,noisy_latents,model_pred,timesteps,captions,profiles,200)
                raw,weight,penalty=balance(loss,inputs,global_step+1,accelerator.sync_gradients)
                loss=pixel+penalty
"""+t[j:]
    t=t.replace('                accelerator.backward(loss)','                # Gradients already accumulated by Balance.')
    t=t.replace('            if global_step >= args.max_train_steps:',"""            if os.getenv('GB_SMOKE')=='1' and global_step>=50:
                accelerator.end_training()
                return
            if global_step >= args.max_train_steps:""")
    assert 'GB_SMOKE' in t and 'accelerator.backward(loss)' not in t
    (P/'trainer.py').write_text(t)
def verify(out,n,arm):
    a=pd.read_csv(out/'ratios.csv')
    assert len(a)==n*2 and a.sync.sum()==n and a.step.max()==n and np.isfinite(a).all().all()
    b=a[a.active==1]
    assert len(b)>0 and (a.active==(a.t<200)).all()
    assert a.ratio.max()<=.105 and a.accum_ratio.max()<=.105
    if arm!='dynamic':
        assert np.allclose(b[['direction','spectrum','curvature']],1/3,atol=.002) and b.ratio.max()>0
    logs=pd.DataFrame([json.loads(x) for x in re.findall(r'\{"step": .*?\}',(out/'train.log').read_text(errors='replace'))])
    logs.t=logs.t.str[0]
    assert len(logs)==n and np.isfinite(logs).all().all()
    report=dict(steps=n,active=len(b),max_ratio=a.ratio.max(),accum_max=a.accum_ratio.max(),median=b.ratio.median(),
                shares=b[['direction','spectrum','curvature']].mean().tolist(),peak_GB=logs.peak_reserved.max()/1e9)
    print('VERIFIED',out,report)
    (out/'verified.json').write_text(json.dumps(report,indent=2))
def train(ds,k,a,smoke=False):
    arm=a[3:]
    out=P/'smoke' if smoke else folder(ds,k,a)
    if not smoke and adapter(out) and (out/'verified.json').exists():return
    out.mkdir(parents=True,exist_ok=True)
    c=Job(1 if ds=='ds1' else 3,ds,'dynamic',k,42).cmd()
    c[2]=str(P/'trainer.py')
    c[c.index('--output_dir')+1]=str(out)
    (out/'command.json').write_text(json.dumps(c,indent=2))
    print('TRAIN',out)
    with (out/'train.log').open('w') as f:
        proc=subprocess.Popen(c,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,env=dict(os.environ,PILOT_ARM=arm,GB_SMOKE=str(int(smoke))))
        for ln in proc.stdout:
            txt=ln.decode(errors='replace')
            f.write(txt);f.flush()
            if b'{"step":' in ln:print(out.name,txt.split('{"step":')[-1].strip())
        if proc.wait():raise RuntimeError((out/'train.log').read_text(errors='replace')[-1800:])
    verify(out,50 if smoke else 1000,arm)
    if not smoke:assert adapter(out)
if __name__=='__main__':
    lock=(MODELS/'train.lock').open()
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if '--smoke' in sys.argv:
        setup()
        train(*cohorts[0],arms[0],True)
    else:
        verify(P/'smoke',50,'physics')
        for ds,k in cohorts:
            for a in arms:train(ds,k,a)
        for f in ['generate.py','evaluate.py']:subprocess.run([sys.executable,'-B','-u',str(P/f)],check=True)
        print('DONE')
