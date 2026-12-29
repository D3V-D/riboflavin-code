"""Detached CPU controls. Run in ribo_training from /workspace."""
import sys,os,json
from pathlib import Path
import numpy as np,pandas as pd,cv2
from PIL import Image,ImageDraw
from skimage.metrics import structural_similarity
from scipy.stats import spearmanr
from features import prepare
from run_ml_benchmarks import splits,fit
from run_and_eval_offset005 import RED,D,finite
from external_phase2.config_external import masks
from sklearn.metrics import r2_score,f1_score
O=Path('eval_results_replication/controls')
O.mkdir(parents=True,exist_ok=True)
cv2.setNumThreads(1)
def read(f):return pd.read_csv(f,dtype={'key':str})
def save(n,x,out=O):
    x=pd.DataFrame(x);finite(x);x.to_csv(out/(n+'.csv'),index=False)
    print(n,len(x))
def blocked():
    from run_ml_benchmarks import corrected
    from standard_methods.pilot.score import red
    out=Path('standard_methods/controls')
    out.mkdir(parents=True,exist_ok=True)
    assert len(red)==63 and {'junctions_per_1000px','high_freq_power_fraction','mean_log_fft_magnitude'} <= set(red)
    rows=[];pred=[]
    for ds in ['ds1','ds2']:
        r,_=corrected(ds)
        for fold,(a,b) in enumerate(splits(r,'blocked')):
            for gap in (0,5,10,20):
                keep=np.ones(len(r),bool)
                for _,g in r.groupby('label'):
                    ids=g.sort_values('capture_num').index.to_numpy()
                    ix=np.flatnonzero(np.isin(ids,b))
                    keep[ids[max(0,ix.min()-gap):ix.max()+gap+1]]=False
                assert not keep[b].any()
                if gap==0:assert np.array_equal(np.where(keep)[0],a)
                sc,c,m=fit(r[keep],names=red)
                x=sc.transform(r.iloc[b][red].values)
                y=r.label.values[b];p=c.predict(x).astype(float);z=m.predict(x)
                info=dict(ds=ds,fold=fold,buffer=gap)
                rows.append(dict(**info,train=keep.sum(),test=len(b),accuracy=(y==p).mean(),macro_f1=f1_score(y.astype(str),p.astype(str),average='macro'),mae=abs(y-z).mean(),r2=r2_score(y,z)))
                pred.append(r.iloc[b][['path','label']].assign(**info,pred=p,estimate=z))
                print(info)
    summary=pd.DataFrame(rows).groupby(['ds','buffer'])[['accuracy','macro_f1','mae','r2']].agg(['mean','std']).pipe(flat)
    ref=read('coauthor_review/tables/rf_comparison.csv').query("spec == 63 and split == 'blocked'").set_index('dataset')
    zero=summary.query('buffer == 0').set_index('ds')
    for metric in ['accuracy','macro_f1','mae','r2']:
        np.testing.assert_allclose(zero[metric+'_mean'],ref.loc[zero.index,metric+'_corrected_mean'],atol=1e-10,rtol=0)
    save('buffered_folds',rows,out);save('buffered_predictions',pd.concat(pred),out)
    save('buffered_summary',summary,out)
def flat(t):
    t.columns=['_'.join(i) for i in t.columns];return t.reset_index()
def external(d):
    import torch
    from diffusers import AutoencoderKL
    torch.set_num_threads(4)
    model=AutoencoderKL.from_pretrained('/root/sd15',subfolder='vae',local_files_only=True).eval().requires_grad_(False)
    with torch.inference_mode():
        for i in range(0,len(d),4):
            x=np.stack([np.asarray(Image.open(p).convert('RGB')) for p in d.path.iloc[i:i+4]])
            z=torch.from_numpy(x).permute(0,3,1,2).float()/127.5-1
            y=model.decode(model.encode(z).latent_dist.mode()).sample
            assert torch.isfinite(y).all()
            yield from ((y+1)*127.5).round().clamp(0,255).byte().permute(0,2,3,1).numpy()
def vae(ext):
    base=Path('external_phase2')
    tag='external' if ext else 'ribo'
    if ext:
        d=read(base/'anchors/reconstructed.csv');d['ds']=np.where(d.key.str.startswith('needle'),'needles','cephalexin')
        r=read(base/'real.csv');cols=[c for c in RED if c!='lab_b_mean']
        images=external(d)
    else:
        d=read(D/'reconstruction.csv')
        assert d.path.equals(read(D/'sample.csv').path)
        images=np.load(D/'decoded.npy',mmap_mode='r')
        r=pd.concat([read(D/(ds+'_real.csv')) for ds in ('ds1','ds2')])
        cols=RED
    ref=r.set_index('path').loc[d.path,cols].reset_index(drop=True)
    sd=r.groupby('key')[cols].std().loc[d.key].reset_index(drop=True).clip(lower=1e-8)
    delta=d[cols]-ref
    save(tag+'_descriptor_deltas',pd.concat([d[['ds','key','path']],delta],axis=1))
    err=(delta/sd).abs().mean(axis=1)
    rows=[]
    for i,y in enumerate(images):
        row=d.iloc[i]
        x=np.asarray(prepare(row.path).convert('L'))
        y=np.asarray(Image.fromarray(y).convert('L'))
        m,n=(masks(x)[0],masks(y)[0]) if ext else (x<100,y<100)
        e=x.astype(float)-y
        z=np.logical_or(m,n).sum()
        rec=dict(ds=row.ds,key=row.key,path=row.path,ssim=structural_similarity(x,y,data_range=255),
            psnr=10*np.log10(255**2/max(1e-12,(e**2).mean())),pixel_mae=abs(e).mean(),
            iou=(m&n).sum()/z if z else 1.,paired_abs_z=err[i],cached_brightness_difference=abs(y.mean()-row.brightness))
        for c in ['area_fraction','skeleton_length','skeleton_branches','skeleton_endpoints','high_freq_fft_ratio','fft_energy']:
            rec[c+'_delta']=delta[c].iloc[i];rec[c+'_abs']=abs(delta[c].iloc[i])
        rows.append(rec)
        if i%100==0:print(tag,i)
    assert len(rows)==len(d)
    a=pd.DataFrame(rows);save(tag+'_pairs',a)
    save(tag+'_cohorts',a.groupby(['ds','key']).mean(numeric_only=True).reset_index())
    cor=[]
    for ds,g in a.groupby('ds'):
        for c in ['ssim','psnr','pixel_mae']:
            for t in ['paired_abs_z','area_fraction_abs','skeleton_length_abs','high_freq_fft_ratio_abs']:
                cor.append(dict(ds=ds,x=c,y=t,spearman=spearmanr(g[c],g[t]).statistic))
    save(tag+'_agreement',cor)
def grids():
    pairs=json.loads(Path('external_phase2/anchors/visuals/pairs.json').read_text())
    labels=['Real','Frozen VAE','Unconstrained 0','Dynamic 0','Unconstrained 0.05','Dynamic 0.05']
    out=Image.new('L',(6*512,540*len(pairs)),255);draw=ImageDraw.Draw(out)
    for i,paths in enumerate(pairs):
        for j,p in enumerate(paths):
            draw.text((512*j+5,i*540+4),Path(paths[1]).stem+' | '+labels[j],fill=0)
            out.paste(Image.open(p).convert('L'),(512*j,i*540+28))
    out.save(O/'external_grayscale.png')
    (O/'grid_sources.json').write_text(json.dumps(pairs,indent=2))
if __name__=='__main__':
    if sys.argv[1:]==['blocked']:
        blocked()
        sys.exit()
    import traceback
    failures=[]
    for fn in [grids,lambda:vae(False),blocked,lambda:vae(True)]:
        try:fn()
        except Exception:traceback.print_exc();failures.append(str(fn))
    if failures:raise RuntimeError(failures)
    print('CONTROLS COMPLETE')
