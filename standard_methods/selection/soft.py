"""Compare differentiable candidates against hard measurements and the revised B objective."""
import time
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from kornia.color import rgb_to_grayscale,rgb_to_lab
from kornia.filters import gaussian_blur2d
from standard_methods.selection.measure import D,SPEC,SPATIAL,read,save,indices,pd,np
from standard_methods.calibrate import load_batch
from standard_methods.guidance import ORDER,features
from standard_methods.compare import ecc,edge

N=SPEC+SPATIAL
f=torch.fft.fftfreq(512,device='cuda')
r=torch.hypot(f[:,None],f[None,:])
sobel=torch.tensor([[-1,0,1],[-2,0,2],[-1,0,1]],dtype=torch.float32,device='cuda')
kernel=torch.stack((sobel,sobel.T))[:,None]

def candidates(x):
    g=rgb_to_grayscale(x)
    m=torch.sigmoid((99.5-g)*.5)
    amp=torch.fft.fft2(g).abs()
    power=amp.square()
    ac=power*(r>0)
    p=ac/ac.sum((2,3),keepdim=True).clamp_min(1e-12)
    mean=lambda a:a.mean((1,2,3))
    total=lambda a:a.sum((1,2,3))
    gx,gy=F.conv2d(F.pad(g,(1,1,1,1),mode='reflect'),kernel).chunk(2,1)
    xx,yy,xy=gaussian_blur2d(torch.cat([gx*gx,gy*gy,gx*gy],1),(13,13),(1.5,1.5)).chunk(3,1)
    coh=torch.linalg.vector_norm(torch.cat([xx-yy,2*xy],1),dim=1,keepdim=True)/(xx+yy+1e-8)
    b=rgb_to_lab(x/255)[:,2:3]
    mass=total(m)
    lac=sum(mean(F.avg_pool2d(m,k).square()) for k in (8,16,32))/3/mean(m).clamp_min(1/512**2).square()
    return torch.stack([mean(amp.log1p()),-total(p*p.clamp_min(1e-30).log())/np.log(512**2-1),
            total(p*r),total(power*(r>.25))/total(power).clamp_min(1e-12),total(p*(r>.25)),
            mean(coh),torch.where(mass>=1,lac,0.),torch.where(mass>=1,total(m*b)/mass.clamp_min(1),mean(b))],1)

def reference():
    t=indices()
    loader=DataLoader(t.path.tolist(),batch_size=16,collate_fn=load_batch,num_workers=4)
    rows=[]
    with torch.no_grad():
        for i,b in enumerate(loader):
            rows.append(candidates(b.cuda().float()).cpu().numpy())
            if i%250==0:print('soft',16*i)
    out=t[['ds','key','arm','path']].copy()
    out[N]=np.concatenate(rows)
    save(out,'soft')

def hinge(x):
    a=F.relu(x.abs()-1).square()
    return torch.where(a<=16,a,16+((a-16).clamp_min(0)+1e-6).sqrt())

def gradient():
    t=read(D/'soft.csv')
    v=read(D.parent/'comparison/values.csv')
    for a,b in [('edge_density','linked'),('mean_eccentricity','covariance')]:
        v['soft_'+a]=v[a+'__'+b]
    v.loc[~v.valid_mean_eccentricity,'soft_mean_eccentricity']=np.nan
    B=['soft_'+f for f in ORDER if f!='fft_energy']
    key=['ds','key']
    def stats(df,cols):
        g=df.groupby(key)[cols]
        return {k:torch.tensor(np.stack([a.mean(),a.std()]),device='cuda',dtype=torch.float32) for k,a in g}
    bs=stats(v,B)
    cs=stats(t[t.arm=='real'],N)
    cases=t.groupby(key+['arm']).sample(4,random_state=72)
    rows=[]
    def cosine(a,b):
        return float(F.cosine_similarity(a.flatten(),b.flatten(),dim=0))
    for i,q in enumerate(cases.itertuples()):
        x=load_batch([q.path]).cuda().float().requires_grad_()
        g=rgb_to_grayscale(x)
        raw,ok=features(x)
        values=[]
        for j,name in enumerate(ORDER):
            if name=='fft_energy':continue
            if name=='edge_density':val=edge(g,'linked')[0]
            elif name=='mean_eccentricity':val=ecc(g,'covariance')[0]
            else:val=raw[j]
            values.append(val*ok[j])
        mu,sd=bs[q.ds,q.key]
        use=ok[[j for j,f in enumerate(ORDER) if f!='fft_energy']]
        L=hinge((torch.stack(values)-mu)/sd)[use].sum()
        base=torch.autograd.grad(L,x)[0]
        mu,sd=cs[q.ds,q.key]
        if i==0:candidates(x)
        torch.cuda.synchronize()
        start=time.perf_counter()
        z=(candidates(x)[0]-mu)/sd
        torch.cuda.synchronize()
        elapsed=(time.perf_counter()-start)*1000
        grads=[]
        for j in range(len(N)):
            start=time.perf_counter()
            grad=torch.autograd.grad(z[j],x,retain_graph=True)[0]
            torch.cuda.synchronize()
            ms=(time.perf_counter()-start)*1000
            a=z[j].detach().abs()-1
            factor=torch.where(a>4,a/(a.square()-16).clamp_min(1e-6).sqrt(),2*a.clamp_min(0))
            grads.append((grad,z[j].detach().sign()*factor*grad,ms))
        for j,(dz,dl,ms) in enumerate(grads):
            other=base if j<len(SPEC) else base+grads[0][1]
            active=bool(dl.norm()>0 and other.norm()>0)
            rows.append(dict(ds=q.ds,key=q.key,arm=q.arm,path=q.path,feature=N[j],z=z[j].item(),
                dz_norm=dz.norm().item(),active=active,loss_grad=dl.norm().item(),base_grad=other.norm().item(),
                cosine=cosine(dl,other) if active else 0.,joint_forward_ms=elapsed,backward_ms=ms))
        if i%60==0:print('grad',i)
    a=pd.DataFrame(rows)
    save(a,'gradients')
    print('finished',len(cases),a.groupby('feature').dz_norm.max())
    for l in [0,49,99,100,128,255]:
        x=torch.full((1,3,512,512),float(l),device='cuda',requires_grad=True)
        y=candidates(x)
        assert torch.isfinite(y).all() and torch.isfinite(torch.autograd.grad(y.sum(),x)[0]).all()
    print('flat controls finite')

if __name__=='__main__':
    reference()
    gradient()
