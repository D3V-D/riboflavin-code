import torch,os,json,sys,fcntl
from pathlib import Path
import pandas as pd,numpy as np
from PIL import Image
from torchvision.transforms.functional import to_tensor
from diffusers import AutoencoderKL,DDPMScheduler,UNet2DConditionModel
from diffusers.utils import convert_unet_state_dict_to_peft
from transformers import CLIPTextModel,CLIPTokenizer
from peft import LoraConfig
from peft.utils import get_peft_model_state_dict,set_peft_model_state_dict
from safetensors.torch import load_file
from features import prepare
from run_all_24_loras import caption,BASE,MODELS
from objective import *
import time
P=Path(__file__).resolve().parent
lock=(MODELS/'train.lock').open()
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
torch.manual_seed(42)
device='cuda'
def load(cls,name):
    return cls.from_pretrained(BASE,subfolder=name).requires_grad_(False).to(device,dtype=torch.bfloat16).eval()
vae=load(AutoencoderKL,'vae')
text=load(CLIPTextModel,'text_encoder')
tok=CLIPTokenizer.from_pretrained(BASE,subfolder='tokenizer')
sched=DDPMScheduler.from_pretrained(BASE,subfolder='scheduler')
unet=load(UNet2DConditionModel,'unet')
unet.add_adapter(LoraConfig(r=64,lora_alpha=64,init_lora_weights='gaussian',target_modules=['to_k','to_q','to_v','to_out.0']))
unet.train()
unet.enable_gradient_checkpointing()
params=[p for p in unet.parameters() if p.requires_grad]
assert len(params)==256
print('LoRA',len(params),params[0].dtype,flush=True)

def restore(ds,k):
    root=Path('lora_models_offset005')/(ds+'_dynamic')/k
    state=convert_unet_state_dict_to_peft({n[5:]:v for n,v in load_file(root/'pytorch_lora_weights.safetensors').items()})
    assert set(state)==set(get_peft_model_state_dict(unet))
    set_peft_model_state_dict(unet,state)
    assert all(torch.equal(v,state[n].to(v)) for n,v in get_peft_model_state_dict(unet).items())
    print('verified',root)
def grad(loss,last=False):
    return torch.cat([g.flatten().float() for g in torch.autograd.grad(loss,params,retain_graph=not last)])
def cosine(a,b):
    return torch.dot(a,b)/(a.norm()*b.norm()).clamp_min(1e-30)
def samples(ds,k):
    files=pd.read_csv('cohorts_'+ds+'.csv',dtype={'key':str})
    files=files[files.key==k].path
    rng=np.random.default_rng(2026)
    ids=tok([caption(k)],max_length=tok.model_max_length,padding='max_length',truncation=True,return_tensors='pt').input_ids.to(device)
    cond=text(ids,return_dict=False)[0]
    captions=tok.batch_decode(ids,skip_special_tokens=True)
    torch.cuda.manual_seed(2026)
    batches=[]
    for i in rng.choice(len(files)*8,50,replace=False):
        op,j=divmod(int(i),len(files))
        im=prepare(files.iloc[j])
        if op:im=im.transpose(Image.Transpose(op-1))
        pixels=to_tensor(im).sub(.5).div(.5).unsqueeze(0).to(device,dtype=vae.dtype)
        x=vae.encode(pixels).latent_dist.sample()*vae.config.scaling_factor
        noise=torch.randn_like(x)
        noise+=.05*torch.randn((1,x.shape[1],1,1),device=device)
        t=torch.randint(0,200,(1,),device=device)
        noisy=sched.add_noise(x,noise,t)
        target=noise if sched.config.prediction_type=='epsilon' else sched.get_velocity(x,noise,t)
        batches.append((files.iloc[j],op,noisy,t,cond,captions,target))
    return batches

rows=[];parts=[]
for ds,k in COHORTS:
    restore(ds,k)
    profile=json.loads((P/f'{ds}_B.json').read_text())
    with torch.no_grad():batches=samples(ds,k)
    for i,(path,op,noisy,t,cond,captions,target) in enumerate(batches):
        assert match_key(captions[0],profile)==k
        with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
            pred=unet(noisy,t,cond,return_dict=False)[0].float()
        pixel=torch.nn.functional.mse_loss(pred,target.float())
        gd=grad(pixel);dn=gd.norm()
        assert dn>0 and torch.isfinite(dn)
        gray=decoded_gray(vae,sched,noisy,pred,t)
        v=features(gray,'B')
        vals=terms(v,profile[k],'B')
        assert torch.isfinite(v).all() and torch.isfinite(vals).all()
        info=dict(ds=ds,key=k,batch=i,path=path,op=op,t=int(t))
        for j,f in enumerate(ORDER['B']):
            active=bool(vals[j]>0)
            norm=float(torch.autograd.grad(vals[j],gray,retain_graph=True)[0].norm()) if active else 0.
            parts.append(dict(**info,feature=f,active=int(active),image_grad=norm,value=float(v[j].detach())))
        for mode in ['A','B']:
            raw=vals[:len(ORDER[mode])].mean()
            w=(.05*pixel.detach()/(raw.detach()+1e-5)).clamp(max=.01)
            ga=grad(raw,mode=='B')
            ratio=w*ga.norm()/dn
            rows.append(dict(**info,mode=mode,pixel=float(pixel.detach()),raw=float(raw.detach()),weight=float(w),ratio=float(ratio),cos=float(cosine(gd,ga)),capped_ratio=float(ratio.clamp(max=.1))))
        del gd,ga,vals,raw,gray,pred,pixel,v
    for name,data in [('gradients',rows),('components',parts)]:
        frame=pd.DataFrame(data)
        assert np.isfinite(frame.select_dtypes('number')).all().all()
        frame.to_csv(P/(name+'.csv'),index=False)
    print(ds,k,pd.DataFrame(rows[-100:]).groupby('mode').ratio.agg(['median','max']),torch.cuda.max_memory_allocated()/1e9)
print('COMPLETE')

