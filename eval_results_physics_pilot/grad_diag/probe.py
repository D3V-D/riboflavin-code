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
import structural, physics_aux as aux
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
def restore(ds,k,arm):
    if arm=='dynamic':
        stage='stage1_cosine' if ds=='ds1' else 'stage3_multiseed'
        root=Path('eval_results_diagnostics/overnight_phase2')/stage/'adapters'/f'{ds}_dynamic_{k}_42'
    else:root=P.parent/'adapters'/f'{ds}_{k}_{arm}'
    state=convert_unet_state_dict_to_peft({n[5:]:v for n,v in load_file(root/'pytorch_lora_weights.safetensors').items()})
    assert set(state)==set(get_peft_model_state_dict(unet))
    set_peft_model_state_dict(unet,state)
    assert all(torch.equal(v,state[n].to(v)) for n,v in get_peft_model_state_dict(unet).items())
    print('verified',root)
# Expose the three loss components without modifying the saved loss module.
orig=aux.sp.calc
holder=[]
def capture(x):
    v=orig(x)
    holder.append(v)
    return v
aux.sp.calc=capture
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
def probe(batch,i,ds,k,arm,profiles):
    path,op,noisy,t,cond,captions,target=batch
    with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
        pred=unet(noisy,t,cond,return_dict=False)[0].float()
    pixel=torch.nn.functional.mse_loss(pred,target.float())
    args=(vae,sched,noisy,pred,t,captions,profiles,200)
    parts={}
    if arm=='dynamic':
        raw=structural.structural_loss(*args,hinge=True)
        w=(.05*pixel.detach()/(raw.detach()+1e-5)).clamp(max=.01)
        applied=w*raw
        wp=0.;wf=w
    else:
        os.environ['PILOT_ARM']=arm
        vals=aux.structural_loss(*args,hinge=True)
        shares=vals.new_tensor([1.,0.] if arm=='physics' else [.5,.5])
        weights=shares*(.05*pixel.detach()/(vals.detach()+1e-5)).clamp(max=.01)
        wp,wf=weights
        raw=(vals*shares).sum()
        applied=(vals*weights).sum()
        v=holder.pop()
        mu,sd=v.new_tensor(aux.targets_ph[k])
        terms=(1+((v-mu)/sd.clamp_min(1e-8)).square()).sqrt()-1
        components=[terms[idx].mean() for idx in aux.families]
        assert torch.allclose(torch.stack(components).mean(),vals[0])
        for name,loss in zip(['direction','spectrum','curvature'],components):
            parts[name]=(loss,wp/3)
        if arm=='hybrid':parts['features']=(vals[1],wf)
    gd=grad(pixel);dn=gd.norm()
    assert dn>0 and torch.isfinite(dn)
    rows=[]
    def record(name,g,h):
        record_data=dict(ds=ds,key=k,arm=arm,batch=i,file=path,op=op,t=int(t),term=name,ddpm_norm=float(dn),
            raw_ratio=float(g.norm()/(dn+1e-12)),applied_ratio=float(h.norm()/(dn+1e-12)),
            cos=float(cosine(g,gd)),applied_cos=float(cosine(h,gd)),nonzero=int(g.norm()>0),
            lambda_physics=float(wp),lambda_features=float(wf),scalar_ratio=float(applied.detach()/pixel.detach()))
        rows.append(record_data)
    for name,(loss,w) in parts.items():
        g=grad(loss)
        record(name,g,g*w)
    g=grad(raw)
    h=grad(applied,True)
    record('total',g,h)
    assert np.isfinite(pd.DataFrame(rows).select_dtypes('number')).all().all()
    return rows
for ds,k in [('ds1','12.5_type_0'),('ds1','6.25_type_0'),('ds2','50')]:
    profiles=json.loads(Path('concentration_baselines_'+ds+'.json').read_text())
    with torch.no_grad():batches=samples(ds,k)
    for arm in ['physics','hybrid','dynamic']:
        f=P/f'{ds}_{k}_{arm}.csv'
        if f.exists() and pd.read_csv(f).batch.nunique()==50:continue
        restore(ds,k,arm)
        rows=[]
        for i,b in enumerate(batches):
            rows.extend(probe(b,i,ds,k,arm,profiles))
            if i in [0,24,49]:print(arm,k,i+1,'peak GB',round(torch.cuda.max_memory_allocated()/1e9,2))
        pd.DataFrame(rows).to_csv(f,index=False)
print('DONE')
