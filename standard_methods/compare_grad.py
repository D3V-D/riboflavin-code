"""Image-space gradients and synchronized, single-field CUDA timings. No optimizer."""
import time
import cv2
import numpy as np
import pandas as pd
import torch
from standard_methods.compare import DEST, METHODS, OUT, load_batch, rgb_to_grayscale

def independent(x):
    # Independent float64 covariance eigensolver, per fixed component.
    w = torch.sigmoid((49.5-x)*.5)[0,0].detach().cpu().numpy().astype(float)
    n,labels,stats,_ = cv2.connectedComponentsWithStats((w>.5).astype("uint8"))
    e=[]
    for i,(a,b,h,k,area) in enumerate(stats[1:],1):
        if area==1:
            e.append(0.)
            continue
        y,z = np.nonzero(labels[b:b+k,a:a+h]==i)
        cov=np.cov(np.stack([y,z]),aweights=w[y+b,z+a],ddof=0)
        lo,hi=np.linalg.eigvalsh(cov)
        e.append(np.sqrt(np.clip(1-lo/hi,0,1)))
    return np.mean(e) if e else 0.

def run():
    t=pd.read_csv(DEST/"values.csv",dtype={"key":str})
    rng=np.random.default_rng(42)
    fields=t.groupby(["ds","key"]).sample(5,random_state=42)
    assert len(fields)==90
    rows=[]
    controls=sorted((OUT.parents[1]/"eval_results_diagnostics/surrogate_fidelity/controls").glob("*.png"))
    assert len(controls)==34
    sources=[("real",r.ds,r.key,r.path) for r in fields.itertuples()]+[
             ("control","shape",p.stem,str(p)) for p in controls]+[
             ("flat","uniform",str(l),str(l)) for l in [0,49,50,99,100,150,255]]
    for i,(setname,ds,key,path) in enumerate([sources[0]]+sources):
        if setname=="flat":
            x=torch.full((1,1,512,512),float(path),device="cuda")
        else:
            x=rgb_to_grayscale(load_batch([path]).cuda().float())
        x.requires_grad_()
        expected=independent(x)
        for j in rng.permutation(len(METHODS)):
            f,k,names=METHODS[j]
            for idx,name in enumerate(names):
                torch.cuda.synchronize()
                start=time.perf_counter()
                v=f(x,k)[idx]
                g=torch.autograd.grad(v,x)[0] if v.requires_grad else torch.zeros_like(x)
                torch.cuda.synchronize()
                ms=1000*(time.perf_counter()-start)
                ok=bool(torch.isfinite(g).all() and torch.isfinite(v))
                norm=float(g.double().norm()) if ok else -1.
                if i:
                    rows.append(dict(sample=setname,ds=ds,key=key,path=path,feature=name,method=k,
                                     finite=ok,norm=norm,ms=ms,active=norm>0,connected=v.requires_grad,
                                     eig_error=abs(float(v.detach())-expected) if k in ("component","covariance") else 0.))
        if i%30==0:print(i)
    a=pd.DataFrame(rows)
    real=a[a["sample"]=="real"].copy()
    for (ds,key,feat,method),g in real.groupby(["ds","key","feature","method"]):
        ref=t[(t.ds==ds)&(t.key==key)&t["valid_"+feat]]
        scale=ref[feat+"__"+method].std()
        real.loc[g.index,"z_norm"]=g.norm/scale
    z=real.groupby(["feature","method"]).z_norm.agg(["median","max"])
    z.to_csv(DEST/"normalized_gradients.csv")
    a.to_csv(DEST/"gradients.csv",index=False)
    b=a.groupby(["sample","feature","method"]).agg(n=("active","size"),finite=("finite","sum"),
        active=("active","sum"),median_ms=("ms","median"),norm_median=("norm","median"),
        norm_max=("norm","max"),max_eig_error=("eig_error","max"))
    b.to_csv(DEST/"gradient_summary.csv")
    print(b.loc["real"].round(6).to_string())
    print("nonfinite", (~a.finite).sum(),"max covariance error",a.eig_error.max())
if __name__=="__main__":
    run()
