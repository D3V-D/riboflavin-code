from pathlib import Path
import fcntl,csv,subprocess,json
from run_all_24_loras import MODELS,training_command,BASE,caption
P=Path(__file__).resolve().parent
lock=(MODELS/'train.lock').open()
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
queue=[('ds1','50_type_0'),('ds1','50_type_1'),('ds2','1'),('ds2','50')]
seeds=list(range(42,142))
for ds,key in queue:
    with open('eval_results_v2/generation_log.csv') as f:
        saved=[int(r['seed']) for r in csv.DictReader(f) if r['group']==ds+'_dynamic' and r['key']==key and r['status']=='saved']
    assert saved==seeds,(ds,key,saved)
    print('Verified seeds',ds,key)
for ds,key in queue:
    out=P/(ds+'_'+key)
    out.mkdir()
    cmd=training_command(ds+'_constrained',key,out/'adapter',balanced=True)+['--noise_offset','0.05']
    with (out/'run.json').open('x') as f:json.dump(dict(cmd=cmd,seeds=seeds),f,indent=2)
    print('Training',ds,key)
    with (out/'training.log').open('x') as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)
import torch
from diffusers import StableDiffusionPipeline
pipe=StableDiffusionPipeline.from_pretrained(BASE,torch_dtype=torch.float16).to('cuda')
pipe.set_progress_bar_config(disable=True)
for ds,key in queue:
    out=P/(ds+'_'+key)
    pipe.load_lora_weights(str(out/'adapter'))
    (out/'images').mkdir()
    print('Generating',ds,key)
    with (out/'generation.csv').open('x',buffering=1) as f:
        print('seed,status',file=f)
        for seed in seeds:
            result=pipe(caption(key),height=512,width=512,num_inference_steps=30,guidance_scale=7.5,generator=torch.Generator('cuda').manual_seed(seed))
            if result.nsfw_content_detected[0]:
                print(seed,'flagged',sep=',',file=f)
                continue
            result.images[0].save(out/'images'/f'{seed}.png')
            print(seed,'saved',sep=',',file=f)
    pipe.unload_lora_weights()
print('Generation complete')
