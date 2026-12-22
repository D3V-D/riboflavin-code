from pathlib import Path
import pandas as pd,numpy as np
from fields import desc
from PIL import Image
from concurrent.futures import ProcessPoolExecutor
import multiprocessing,hashlib
P=Path('external_phase2'); O=P/'anchors'
def measure(y):return desc(Image.fromarray(y))
def load(row):
    with Image.open(row.path) as im:
        assert im.size==(512,512) and hashlib.sha256(im.convert('L').tobytes()).hexdigest()==row.pixelhash
        return np.asarray(im.convert('RGB'))
if __name__=='__main__':
    import torch
    from diffusers import AutoencoderKL
    d=pd.read_csv(P/'real.csv').groupby('key').sample(n=100,random_state=42).sort_values(['key','series','frame']).reset_index(drop=True)
    assert len(d)==800 and d.pixelhash.is_unique
    model=AutoencoderKL.from_pretrained('/root/sd15',subfolder='vae',local_files_only=True).eval().requires_grad_(False).cuda()
    jobs=[]
    with torch.inference_mode(), ProcessPoolExecutor(8,mp_context=multiprocessing.get_context('spawn')) as pool:
        for i in range(0,len(d),4):
            a=np.stack([load(row) for row in d.iloc[i:i+4].itertuples()])
            x=torch.from_numpy(a).cuda().permute(0,3,1,2).float()/127.5-1
            y=model.decode(model.encode(x).latent_dist.mode()).sample
            assert torch.isfinite(y).all()
            for im in ((y+1)*127.5).round().clamp(0,255).byte().permute(0,2,3,1).cpu().numpy():
                jobs.append(pool.submit(measure,im))
            if i%100==0:print(i,'decoded')
        v=pd.DataFrame([j.result() for j in jobs])
    assert len(v)==800 and np.isfinite(v).all().all()
    pd.concat([d[['key','path','series','frame']],v],axis=1).to_csv(O/'reconstructed.csv',index=False)
    print('done',len(v))
