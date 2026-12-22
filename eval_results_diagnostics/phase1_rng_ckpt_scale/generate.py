from train import P,keys,runs,steps
from run_and_eval_offset005 import BASE,caption,M,valid,MODELS,W
import csv,fcntl
cohorts=[('ds1',k) for k in keys]+[('ds2','1'),('ds2','50')]
scales=[.5,.65,.8,.9]
def grid():
    for tag,k in runs:
        for s in steps:
            yield tag,'ds1',k,s,1.,P/'models'/tag/k/f'checkpoint-{s}',range(42,142 if s==1500 else 67)
    for ds,k in cohorts:
        for c in scales:
            yield 'scale',ds,k,1500,c,M/(ds+'_dynamic')/k,range(42,67)
def path(tag,ds,k,s,c,i):
    return P/'images'/tag/(ds+'_'+k)/f'{s}_{c:.2f}'/f'{i}.png'
def main():
    import torch
    from diffusers import StableDiffusionPipeline
    from safetensors.torch import load_file
    lock=(MODELS/'train.lock').open()
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for tag,k in runs:
        folder=P/'models'/tag/k
        a,b=load_file(folder/W),load_file(folder/'checkpoint-1500'/W)
        assert a.keys()==b.keys() and all(torch.equal(a[x],b[x]) for x in a)
        if tag=='repeat005':
            h=load_file(M/'ds1_dynamic'/k/W)
            print('Historical repeat equal tensors',sum(torch.equal(h[x],a[x]) for x in a),'of',len(a))
    pipe=StableDiffusionPipeline.from_pretrained(BASE,torch_dtype=torch.float16).to('cuda')
    pipe.set_progress_bar_config(disable=True)
    loaded=None
    with (P/'generation.csv').open('a',buffering=1) as f:
        log=csv.writer(f)
        if not f.tell():log.writerow(['tag','ds','key','step','scale','seed','status'])
        for tag,ds,k,s,c,folder,seeds in grid():
            missing=[i for i in seeds if not valid(path(tag,ds,k,s,c,i))]
            if not missing:continue
            if loaded!=folder:
                if loaded:pipe.unload_lora_weights()
                pipe.load_lora_weights(str(folder),adapter_name='pilot')
                loaded=folder
            pipe.set_adapters(['pilot'],adapter_weights=[c])
            applied=[m.scaling['pilot'] for m in pipe.unet.modules() if hasattr(m,'scaling') and isinstance(m.scaling,dict) and 'pilot' in m.scaling]
            assert applied and all(abs(x-c)<1e-6 for x in applied),applied[:2]
            for i in missing:
                dst=path(tag,ds,k,s,c,i)
                dst.parent.mkdir(parents=True,exist_ok=True)
                result=pipe(caption(k),height=512,width=512,num_inference_steps=30,guidance_scale=7.5,generator=torch.Generator('cuda').manual_seed(i))
                assert result.nsfw_content_detected is not None
                if result.nsfw_content_detected[0]:
                    log.writerow([tag,ds,k,s,c,i,'flagged'])
                    continue
                result.images[0].save(dst)
                assert valid(dst)
                log.writerow([tag,ds,k,s,c,i,'saved'])
            print('FINISHED',tag,ds,k,s,c,len(seeds))
if __name__=='__main__':main()
