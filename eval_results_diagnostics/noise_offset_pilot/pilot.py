from pathlib import Path
import fcntl,sys,csv,subprocess,json,os
from run_all_24_loras import MODELS,training_command,BASE,caption
P=Path(__file__).resolve().parent
key="50_type_0"
lock=(MODELS/'train.lock').open()
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
seeds=[int(r['seed']) for r in csv.DictReader(open('eval_results_v2/generation_log.csv')) if r['group']=='ds1_dynamic' and r['key']==key and r['status']=='saved']
assert seeds==list(range(42,142))
cmd=training_command('ds1_constrained',key,P/'adapter',balanced=True)+['--noise_offset','0.1']
with (P/'run.json').open('x') as f:json.dump(dict(cmd=cmd,seeds=seeds),f,indent=2)
with (P/'training.log').open('x') as f:
    subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)
import torch
from diffusers import StableDiffusionPipeline
pipe=StableDiffusionPipeline.from_pretrained(BASE,torch_dtype=torch.float16).to('cuda')
pipe.set_progress_bar_config(disable=True)
pipe.load_lora_weights(str(P/'adapter'))
(P/'images').mkdir()
with (P/'generation.csv').open('x',buffering=1) as f:
    print('seed,status',file=f)
    for seed in seeds:
        result=pipe(caption(key),height=512,width=512,num_inference_steps=30,guidance_scale=7.5,generator=torch.Generator('cuda').manual_seed(seed))
        if result.nsfw_content_detected[0]:
            print(seed,'flagged',sep=',',file=f)
            continue
        result.images[0].save(P/'images'/f'{seed}.png')
        print(seed,'saved',sep=',',file=f)
print('Generation complete')
