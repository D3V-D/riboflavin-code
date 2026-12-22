from run import *
from run_and_eval_offset005 import valid,caption,BASE
import torch,csv
from diffusers import StableDiffusionPipeline
pipe=StableDiffusionPipeline.from_pretrained(BASE,torch_dtype=torch.float16).to('cuda')
pipe.set_progress_bar_config(disable=True)
with (P/'generation.csv').open('a',buffering=1) as f:
    log=csv.writer(f)
    if not f.tell():log.writerow(['ds','key','arm','seed','status'])
    for ds,k in cohorts:
        for arm in arms:

            dest=P/'images'/ds/k/arm
            dest.mkdir(exist_ok=True,parents=True)
            pipe.load_lora_weights(str(folder(ds,k,arm)))
            for s in range(42,142):
                path=dest/f'{s}.png'
                if valid(path):continue
                for attempt in range(2):
                    res=pipe(caption(k),height=512,width=512,num_inference_steps=30,guidance_scale=7.5,generator=torch.Generator('cuda').manual_seed(s))
                    assert res.nsfw_content_detected is not None
                    if not res.nsfw_content_detected[0]:break
                    log.writerow([ds,k,arm,s,"flagged"])
                if res.nsfw_content_detected[0]:
                    print('EXCLUDED',ds,k,arm,s)
                    continue
                res.images[0].save(path)
                assert valid(path)
                log.writerow([ds,k,arm,s,'saved'])
                if (s-41)%10==0:print('GENERATE',ds,k,arm,s-41,'/100')
            pipe.unload_lora_weights()
