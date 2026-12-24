"""Read-only comparison of existing images. Run from repository root."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from skimage.morphology import skeletonize
from features import prepare
from standard_methods.evaluation import orientation_coherence, box_features

D=Path(__file__).resolve().parent
cv2.setNumThreads(1)
freq=np.fft.fftfreq(512)
R=np.hypot(freq[:,None],freq[None,:])
HI=R>.25
SPEC=['mean_log_fft_magnitude','spectral_entropy','spectral_centroid','high_freq_power_fraction','high_ac_fraction']
SPATIAL=['orientation_coherence','lacunarity','lab_b_mean']
BR=['junction_pixel_fraction','junctions_per_1000px']
C=SPEC+SPATIAL+BR
def read(p):return pd.read_csv(p,dtype={'key':str})
def save(t,name):
    if t.isna().any().any() or not np.isfinite(t.select_dtypes(include='number')).all().all():
        raise ValueError(name)
    t.to_csv(D/(name+'.csv'),index=False)

def indices():
    tables=[]
    for ds in ['ds1','ds2']:
        t=read(D.parent/'results'/f'{ds}_real.csv')
        t=t.assign(ds=ds,arm='real',training_seed=0,slot=t.capture_num,seed=0)
        tables.append(t)
    for file in ['eval_results_diagnostics/harmonized_pilot','eval_results_replication/three_seed']:
        t=read(file+'/synthetic_features.csv')
        if 'training_seed' not in t:t['training_seed']=42
        t=t.assign(ds=t.group.str[:3],arm=t.group.str[4:],path=t.filename)
        tables.append(t)
    cols='ds key label arm training_seed slot seed path fft_energy branch_density skeleton_length'.split()
    t=pd.concat([f[cols] for f in tables],ignore_index=True)
    assert len(t)==20262 and t.path.is_unique
    return t

def hard(rgb,g):
    a=np.abs(np.fft.fft2(g))
    power=a*a
    high=power[HI].sum()
    all_power=power.sum()
    power[0,0]=0
    ac=power.sum()
    p=power/max(ac,1e-20)
    mask=g<100
    sk=skeletonize(mask).astype('uint8')
    degree=cv2.filter2D(sk,-1,np.ones((3,3),np.uint8),borderType=cv2.BORDER_CONSTANT)-sk
    j=(sk & (degree>=3)).astype('uint8')
    n=cv2.connectedComponents(j,connectivity=8)[0]-1
    length=int(sk.sum())
    lab=cv2.cvtColor(rgb.astype('float32')/255,cv2.COLOR_RGB2LAB)[:,:,2]
    return [np.log1p(a).mean(),-(p*np.log(p.clip(1e-30))).sum()/np.log(p.size-1),
            (p*R).sum(),high/max(all_power,1e-20),high/max(ac,1e-20),
            orientation_coherence(g),box_features(mask)[1],
            (lab[mask] if mask.any() else lab).mean(dtype=float),
            j.sum()/max(length,1),1000*n/max(length,1),n,length,int(j.sum()),int(mask.sum())]

def one(path):
    im=prepare(path)
    return hard(np.asarray(im),np.asarray(im.convert('L')))

def perturb(item):
    i,path=item
    rgb=np.asarray(prepare(path))
    rng=np.random.default_rng(31415+i)
    out=[]
    for k,x in [('minus10',rgb*.9),('plus10',rgb*1.1),
                ('blur1',cv2.GaussianBlur(rgb,(0,0),1.)),
                ('noise3',rgb+rng.normal(0,3,(*rgb.shape[:2],1)))]:
        x=np.clip(np.rint(x),0,255).astype('uint8')
        from PIL import Image
        out.append([i,k,*hard(x,np.asarray(Image.fromarray(x).convert('L')))[:len(C)]])
    return out

if __name__=='__main__':
    t=indices()
    print('index',len(t))
    with ProcessPoolExecutor(14) as pool:
        rows=[]
        for v in pool.map(one,t.path,chunksize=12):
            rows.append(v)
            if len(rows)%3000==0:print(len(rows))
        data=pd.DataFrame(rows,columns=C+['junction_count','length','junction_pixels','area'])
        print('max errors',[(name,(data[name]-t[f]).abs().max()) for name,f in zip([C[0],BR[0],'length'],['fft_energy','branch_density','skeleton_length'])])
        save(pd.concat([t,data],axis=1),'images')
        sub=t[t.arm=='real'].groupby(['ds','key']).sample(12,random_state=42)
        out=[row for block in pool.map(perturb,sub.path.items()) for row in block]
        save(pd.DataFrame(out,columns=['id','change']+C),'perturbations')
        print('complete')
