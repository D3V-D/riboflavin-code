from config_external import *
import torch,pandas as pd,json,hashlib,sys
from transformers import CLIPTokenizer
from detail_loss import ORDER,local_detail,extract_differentiable_features
from run_all_24_loras import BASE
from torch.utils.data import DataLoader
def read(f):
    with Image.open(f) as im:
        a=np.asarray(im)
        assert a.shape==(512,512)
        return torch.from_numpy(a.copy())
def run():
    a=pd.read_csv(P/'real.csv')
    assert len(a)==3335 and a.path.is_unique and a.pixelhash.is_unique
    tok=CLIPTokenizer.from_pretrained(BASE,subfolder='tokenizer')
    keys=set(a.key)
    assert keys=={'needle_0.1','needle_0.3','needle_0.5','needle_1','needle_3.5','needle_5','with_impurity','without_impurity'}
    for k in keys:
        assert match_key(tok.decode(tok(caption(k)).input_ids,skip_special_tokens=True),keys)==k
    try: match_key('unknown',keys)
    except ValueError:pass
    else:raise RuntimeError()
    torch.backends.cudnn.allow_tf32=False
    rows=[]
    for batch in DataLoader(a.path.to_list(),batch_size=16,num_workers=4,collate_fn=collate):
        for x in batch:
            i=len(rows)
            assert hashlib.sha256(x.numpy().tobytes()).hexdigest()==a.pixelhash.iloc[i]
            im=x[None,None].cuda().float()
            if i%50==0:
                err=np.max(abs(local_detail(im).cpu().numpy().squeeze()-residual(x.numpy())))
                assert err<.002,err
            rows.append(extract_differentiable_features(im).detach())
        if len(rows)%400==0:print('calibrated',len(rows),flush=True)
    v=torch.stack(rows).cpu().numpy()
    assert np.isfinite(v).all()
    tab=pd.DataFrame(v.astype(float),columns=ORDER);tab.insert(0,'key',a.key)
    tab.to_csv(P/'calibration.csv',index=False)
    profiles={}
    for k,g in tab.groupby('key'):
        profiles[k]={n:dict(mean=float(g[n].mean()),std=float(g[n].std())) for n in ORDER}
        print(k,len(g),'inactive',[n for n in ORDER if profiles[k][n]['std']<1e-5])
    (P/'baselines.json').write_text(json.dumps(profiles,indent=2,allow_nan=False))
def collate(paths):return torch.stack([read(f) for f in paths])
if __name__=='__main__':run()
