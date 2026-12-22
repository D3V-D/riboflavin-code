from run_and_eval_offset005 import M,E,BASE,caption,adapter,valid,MODELS
from pathlib import Path
import pandas as pd
P=Path(__file__).resolve().parent
seeds=list(range(42,67))
scales=[2.,3.5,5.,6.]
targets=[('ds1',k) for k in ['12.5_type_0','1_type_1','25_type_0','6.25_type_0','50_type_0']]+[('ds2','1'),('ds2','50')]
jobs=[(ds+'_'+arm,k) for ds,k in targets for arm in ('dynamic','unconstrained')]
def baseline():
    data=pd.read_csv(E/'synthetic_features.csv',dtype={'key':str})
    blocks=[]
    for g,k in jobs:
        assert adapter(M/g/k)
        t=data[(data.group==g)&(data.key==k)&data.seed.isin(seeds)].sort_values('seed')
        assert list(t.seed)==list(t.slot)==seeds and all(valid(Path(x)) for x in t.filename)
        blocks.append(t)
    return pd.concat(blocks).assign(cfg=7.5)
def path(g,k,c,s):
    return P/'images'/g/k/str(c)/f'{s}.png'
if __name__=='__main__':
    import fcntl,torch,csv
    from diffusers import StableDiffusionPipeline
    lock=(MODELS/'train.lock').open()
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    print('verified',len(jobs),'adapters and',len(baseline()),'baseline records')
    pipe=StableDiffusionPipeline.from_pretrained(BASE,torch_dtype=torch.float16).to('cuda')
    pipe.set_progress_bar_config(disable=True)
    with (P/'generation.csv').open('a',buffering=1) as f:
        log=csv.writer(f)
        if not f.tell():log.writerow(['group','key','cfg','seed','status'])
        for i,(g,k) in enumerate(jobs,1):
            pipe.load_lora_weights(str(M/g/k))
            for c in scales:
                for s in seeds:
                    dst=path(g,k,c,s)
                    if valid(dst):continue
                    dst.parent.mkdir(exist_ok=True,parents=True)
                    result=pipe(caption(k),height=512,width=512,num_inference_steps=30,guidance_scale=c,generator=torch.Generator('cuda').manual_seed(s))
                    assert result.nsfw_content_detected is not None
                    if result.nsfw_content_detected[0]:
                        log.writerow([g,k,c,s,'flagged'])
                        continue
                    result.images[0].save(dst)
                    assert valid(dst)
                    log.writerow([g,k,c,s,'saved'])
                print(i,g,k,c)
            pipe.unload_lora_weights()
    print('DONE')
