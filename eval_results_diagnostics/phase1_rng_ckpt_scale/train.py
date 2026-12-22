from pathlib import Path
from run_and_eval_offset005 import command,MODELS,adapter
import subprocess,json,re,fcntl
import pandas as pd,numpy as np
P=Path(__file__).resolve().parent
keys=['12.5_type_0','6.25_type_0','50_type_0']
runs=[('matched0',k) for k in keys]+[('repeat005',keys[0])]
steps=list(range(250,1501,250))
def parse(s):
    records=[json.loads(x) for x in re.findall(r'\{"step": .*?\}',s)][:1500]
    d=pd.DataFrame(records)
    d.t=d.t.str[0]
    assert list(d.step)==list(range(1,1501)) and np.isfinite(d).all().all()
    return d
def main():
    lock=(MODELS/'train.lock').open()
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    src=Path('train_text_to_image_lora.py').read_text()
    for old,new in [('if args.noise_offset:', 'if args.noise_offset is not None:  # Phase 1: consume the same RNG draw at zero'),
                    ('unet_lora_layers_to_save = get_peft_model_state_dict(model)','unet_lora_layers_to_save = convert_state_dict_to_diffusers(get_peft_model_state_dict(model))')]:
        assert src.count(old)==1
        src=src.replace(old,new)
    script=P/'train_matched.py'
    script.write_text(src)
    history=Path('offset005_pipeline.log').read_text(errors='replace')
    ts={}
    for tag,k in runs:
        out=P/'models'/tag/k
        out.mkdir(parents=True,exist_ok=True)
        cmd=command('ds1_dynamic',k,out)
        cmd[2]=str(script)
        cmd[cmd.index('--checkpointing_steps')+1]='250'
        cmd[-1]='0.0' if tag=='matched0' else '0.05'
        if not adapter(out):
            (out/'command.json').write_text(json.dumps(cmd,indent=2))
            print('TRAIN',tag,k)
            with (out/'train.log').open('w') as f:
                subprocess.run(cmd,check=True,stdout=f,stderr=subprocess.STDOUT)
        assert all(adapter(out/f'checkpoint-{s}') for s in steps)
        d=parse((out/'train.log').read_text(errors='replace'))
        d.to_csv(out/'audit.csv',index=False)
        ts[tag,k]=d.t
        prev=Path('eval_results_diagnostics/noise_offset_005_pilot/ds1_50_type_0/training.log').read_text(errors='replace') if k=='50_type_0' else re.split(r'TRAIN \d+/32 ds1_dynamic '+re.escape(k)+r'\s',history)[1]
        ts['historical005',k]=parse(prev).t
        print('Matches vs historical 0.05',tag,k,int((d.t==ts['historical005',k]).sum()))
    frame=pd.DataFrame({a+'_'+b:v for (a,b),v in ts.items()})
    frame.index+=1
    frame.to_csv(P/'timesteps.csv',index_label='step')
    print('All sequences match',int((frame.nunique(axis=1)==1).sum()))
    assert (frame.nunique(axis=1)==1).all()
if __name__=='__main__':main()
