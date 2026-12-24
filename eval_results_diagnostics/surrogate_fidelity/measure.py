"""Run with PYTHONPATH=. from the project root in ribo_training."""
from pathlib import Path
import numpy as np, pandas as pd, torch, time
from torch.utils.data import DataLoader
from features import prepare, NAMES, CSV
from structural import extract_differentiable_features as soft, ORDER
O=Path(__file__).resolve().parent

def collate(paths):
    return torch.from_numpy(np.stack([np.asarray(prepare(p)) for p in paths]))

@torch.no_grad()
def main():
    start=time.time()
    for ds,n in [('ds1',3108),('ds2',5154)]:
        dest=O/(ds+'_paired.csv')
        assert not dest.exists()
        real=pd.read_csv('eval_results_diagnostics/'+ds+'_real.csv',dtype={'key':str})
        members=pd.read_csv('cohorts_'+ds+'.csv',dtype={'key':str})
        assert len(real)==len(members)==n and real.path.is_unique and members.path.is_unique
        assert set(zip(real.path,real.key))==set(zip(members.path,members.key))
        src=pd.read_csv(CSV[ds])
        check=real.merge(src,on=['filename','label','capture_num'],validate='1:1',suffixes=('','_orig'))
        assert len(check)==n and np.allclose(check[NAMES],check[[f+'_orig' for f in NAMES]],rtol=1e-9,atol=1e-10)
        out=[]
        for i,b in enumerate(DataLoader(real.path.tolist(),batch_size=16,num_workers=6,collate_fn=collate)):
            g=b.cuda().float().mean(-1)
            out.append(torch.stack([soft(im[None,None]) for im in g]).cpu().numpy())
            if i%40==0:print(ds,i*16+len(b),round(time.time()-start,1),flush=True)
        x=np.vstack(out)
        assert np.isfinite(x).all() and x.shape==(n,16)
        tab=real[['path','key','label','capture_num']+ORDER].copy()
        tab.insert(0,'ds',ds)
        for j,k in enumerate(ORDER):tab['soft_'+k]=x[:,j].astype(float)
        tab.to_csv(dest,index=False)
        print(ds,'complete',len(tab),round(time.time()-start,1),flush=True)
if __name__=='__main__': main()
