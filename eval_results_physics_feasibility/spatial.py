from pathlib import Path
import numpy as np,pandas as pd,torch,torch.nn.functional as F
from features import prepare
from concurrent.futures import ProcessPoolExecutor
import time,sys,os
P=Path(__file__).resolve().parent
torch.set_num_threads(1)
radii=[2,4,8,16,32,64,128]
bands=[0,4,8,16,32,64,128,256,512]
groups={'radial':[f's2_{r}' for r in radii],'direction':[f'direction_{r}' for r in radii],
        'spectrum':[f'power_{r}' for r in bands[1:]],'length':['integral_length'],
        'energy':['gradient_energy','well_energy'],'curvature':['curv_abs','curv_rms','curv_low','curv_high'],
        'anisotropy':['order2','order4'],'interface':['tv1','tv2','tv4','tv8']}
names=sum(groups.values(),[])
theta=torch.arange(32)*np.pi/16
lags=torch.arange(1,129)[:,None]
ix=(lags*theta.cos()).round().long()
iy=(lags*theta.sin()).round().long()
overlap=(512-ix.abs())*(512-iy.abs())
u=torch.fft.fftfreq(512)*512
v=torch.fft.rfftfreq(512)*512
rr=torch.sqrt(u[:,None]**2+v[None,:]**2)
bins=torch.bucketize(rr,torch.tensor(bands[1:-1]),right=True).flatten()
wt=torch.ones_like(rr)*2;wt[:,[0,-1]]=1;wt[0,0]=0
def mag(x,y):return (x*x+y*y+1e-10).sqrt()
def calc(gray):
    # Pixel units. Smooth mask centered on the existing 100/255 threshold.
    phi=torch.sigmoid((100-gray)/4)
    field=phi-phi.mean()
    ft=torch.fft.rfft2(field,s=(1024,1024))
    power=ft.real.square()+ft.imag.square()
    ac=torch.fft.irfft2(power,s=(1024,1024))[iy,ix]/overlap
    rho=ac/(field.square().mean()+1e-8)
    radial=rho.mean(1)
    vals=[radial[np.array(radii)-1],rho.std(1,correction=0)[np.array(radii)-1]]
    spec=power[::2,::2]*wt
    mass=torch.zeros(8).scatter_add(0,bins,spec.flatten())
    vals.extend([mass/(mass.sum()+1e-7),radial.relu().sum().view(1)])
    y,x=torch.gradient(phi)
    m=mag(x,y)
    a,b=x/m,y/m
    vals.append(torch.stack([.5*(x*x+y*y).mean(),(phi*(1-phi)).square().mean()]))
    # Use regularized normals for stable curvature in flat fields.
    den=(m*m+.01**2).sqrt()
    k=torch.gradient(x/den,dim=1)[0]+torch.gradient(y/den,dim=0)[0]
    weights=(m-1e-5).clamp_min(0)
    weights=weights/(weights.sum()+1e-6)
    def avg(q):return (weights*q).sum()
    ab=(k*k+1e-8).sqrt()
    vals.append(torch.stack([avg(ab),(avg(k*k)+1e-10).sqrt(),avg(torch.sigmoid((.1-ab)*30)),avg(torch.sigmoid((ab-.5)*30))]))
    cc=a*a-b*b;ss=2*a*b
    vals.append(torch.stack([mag(avg(cc),avg(ss)),mag(avg(cc*cc-ss*ss),avg(2*cc*ss))]))
    tv=[(m-1e-5).mean()]
    for scale in (2,4,8):
        down=F.avg_pool2d(phi[None,None],scale)[0,0]
        tv.append((mag(*torch.gradient(down))-1e-5).mean()/scale)
    return torch.cat(vals+[torch.stack(tv)])
def gray(f):return torch.tensor(np.array(prepare(f).convert('L')),dtype=torch.float32)
def measure(f):return calc(gray(f)).numpy()
def read(f):return pd.read_csv(f,dtype={'key':str})
def inputs():
    frames=[]
    for ds in ('ds1','ds2'):
        a=read('eval_results_diagnostics/'+ds+'_real.csv')
        frames.append(a.assign(ds=ds,arm='real',file=a.path))
    for src,suffix in [('eval_results_full','_0'),('eval_results_offset005','_005')]:
        a=read(src+'/synthetic_features.csv')
        frames.append(a.assign(ds=a.group.str[:3],arm=a.group.str[4:]+suffix,file=a.filename))
    return pd.concat(frames,ignore_index=True)
if __name__=='__main__':
    data=inputs()
    assert len(data)==17262 and data.file.is_unique
    assert all(Path(f).is_file() for f in data.file)
    start=time.monotonic()
    with ProcessPoolExecutor(10) as pool:
        results=[]
        for i,x in enumerate(pool.map(measure,data.file,chunksize=8),1):
            results.append(x)
            if i%500==0:print(i,round(time.monotonic()-start,1),flush=True)
    assert np.isfinite(results).all()
    pd.concat([data[['file','ds','arm','key','label']],pd.DataFrame(results,columns=names)],axis=1).to_csv(P/'measurements.csv',index=False)

