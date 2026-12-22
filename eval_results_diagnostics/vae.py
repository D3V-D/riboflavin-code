from pathlib import Path
import pandas as pd,numpy as np,torch
from features import prepare,extract,NAMES
from diffusers import AutoencoderKL
from torch.utils.data import DataLoader
from PIL import Image
import io,csv
from concurrent.futures import ThreadPoolExecutor
D=Path('eval_results_diagnostics')
def load(batch):
    return torch.from_numpy(np.stack([np.asarray(prepare(p)) for p in batch]))
def measure(a):
    im=Image.fromarray(a)
    b=io.BytesIO()
    im.save(b,"BMP")
    b.seek(0)
    return [np.asarray(im.convert("L")).mean(),*extract(b).values()]
@torch.inference_mode()
def main():
    model=AutoencoderKL.from_pretrained('/root/sd15',subfolder='vae',local_files_only=True).eval().requires_grad_(False).to("cuda")
    rng=np.random.default_rng(42)
    items=[]
    for ds in ['ds1','ds2']:
        for key,g in pd.read_csv(f'cohorts_{ds}.csv',dtype={'key':str}).groupby('key'):
            items.extend((ds,key,p) for p in rng.choice(g.path,min(100,len(g)),replace=False))
    assert len(items)==1800
    pd.DataFrame(items,columns=['ds','key','path']).to_csv(D/'sample.csv',index=False)
    dl=DataLoader([p for _,_,p in items],batch_size=4,num_workers=3,collate_fn=load)
    a=np.lib.format.open_memmap(D/'decoded.npy',mode='w+',shape=(len(items),512,512,3),dtype=np.uint8)
    for i,x in enumerate(dl):
        x=x.cuda().permute(0,3,1,2).float()/127.5-1
        z=model.encode(x).latent_dist.mode()
        y=model.decode(z).sample
        assert torch.isfinite(y).all()
        a[i*4:i*4+len(x)]=((y+1)*127.5).round().clamp(0,255).byte().permute(0,2,3,1).cpu().numpy()
        if i%25==0:print('decoded',i*4,flush=True)
    a.flush()
    del model
    torch.cuda.empty_cache()
    with ThreadPoolExecutor(4) as pool,(D/'reconstruction.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['ds','key','path','brightness',*NAMES])
        for i,result in enumerate(pool.map(measure,a)):
            w.writerow([*items[i],*result])
            if i%100==0: print('extracted',i,flush=True)
    print("complete")
if __name__=='__main__':main()
