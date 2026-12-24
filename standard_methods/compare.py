"""No training. Compare differentiable measurements to the frozen references."""
import time
import cv2
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from kornia.filters import canny, spatial_gradient
from kornia.contrib import distance_transform
from kornia.color import rgb_to_grayscale
from torch.utils.data import DataLoader
from standard_methods.calibrate import load_batch, OUT
from standard_methods.guidance import eccentricity, octagonal_distance, soft_box_slope

DEST = OUT.parent / "comparison"
DEST.mkdir(exist_ok=True)
def mask(x):
    return torch.sigmoid((99.5-x)*.5)

def depth(x, kind):
    m = mask(x)
    if kind == "erosion":
        d = octagonal_distance(m)
    else:
        # Evaluate the complement directly to avoid float32 cancellation to zero.
        background = torch.sigmoid((x-99.5)*.5)
        d = distance_transform(background, kernel_size=3 if kind=="cdt3" else 7)
    return (m*d).sum()/m.sum().clamp_min(1), d.max()

def edge(x, kind):
    if kind.startswith("sobel"):
        g = spatial_gradient(x, normalized=False)
        if kind=="sobel30":
            return (torch.sigmoid((torch.linalg.vector_norm(g,dim=2)-30)*.2).mean(),)
        return (torch.sigmoid((g.abs().sum(2)-100)*.2).mean(),)
    # Match the OpenCV input by skipping extra Gaussian smoothing, except default_blur.
    k = 5 if kind=="default_blur" else 1
    mag,_ = canny(x/255, low_threshold=50/255, high_threshold=150/255,
                  kernel_size=(k,k), hysteresis=False)
    mag = mag*255
    if kind=="magnitude":
        return (mag.mean(),)
    if kind!="linked":
        return (torch.sigmoid((mag-100)*.2).mean(),)
    weak = torch.sigmoid((mag-50)*.2)
    strong = torch.sigmoid((mag-150)*.2)
    for _ in range(8):
        strong = torch.minimum(weak, F.max_pool2d(strong,3,1,1))
    return (strong.mean(),)

def ecc(x,kind):
    w = torch.sigmoid((49.5-x)*.5)
    if kind=="component":
        return (eccentricity(w)[0],)
    if kind=="covariance":
        n,labels=cv2.connectedComponents((w[0,0].detach().cpu().numpy()>.5).astype("uint8"),connectivity=8)
        if n==1:
            return (w.sum()*0,)
        y,x=np.nonzero(labels)
        idx=torch.as_tensor(labels[y,x]-1,device=w.device,dtype=torch.long)
        y,x=torch.as_tensor(y,device=w.device),torch.as_tensor(x,device=w.device)
        weights=w[0,0,y,x].double()
        def sums(v):
            return weights.new_zeros(n-1).scatter_add_(0,idx,v)
        masses=sums(weights)
        dx=x-(sums(weights*x)/masses)[idx]
        dy=y-(sums(weights*y)/masses)[idx]
        xx,xy,yy=[sums(weights*v)/masses for v in (dx*dx,dx*dy,dy*dy)]
        cov=torch.stack([xx,xy,xy,yy],1).reshape(-1,2,2)
        lo,hi=torch.linalg.eigvalsh(cov).unbind(1)
        ratio=1-lo/hi.clamp_min(1e-12)
        e=torch.where((hi>1e-12)&(ratio>1e-12),ratio.clamp(1e-12,1).sqrt(),0.)
        return (e.mean().float(),)
    y,a = torch.meshgrid(torch.arange(512,device=x.device,dtype=x.dtype),
                         torch.arange(512,device=x.device,dtype=x.dtype),indexing="ij")
    w = w/w.sum().clamp_min(1e-20)
    a,y = a-(w*a).sum(), y-(w*y).sum()
    xx,yy,xy = (w*a*a).sum(), (w*y*y).sum(), (w*a*y).sum()
    delta = torch.linalg.vector_norm(torch.stack([xx-yy,2*xy]))
    return ((2*delta/(xx+yy+delta).clamp_min(1e-12)).clamp(1e-12,1).sqrt(),)

def boxes(x, kind):
    if kind=="max_pool":
        return (soft_box_slope(mask(x)),)
    # Probability of any occupied pixel under independent Bernoulli occupancy.
    log_empty = F.logsigmoid((x-99.5)*.5)
    sizes = (2,4,8,16,32)
    counts = torch.stack([-torch.expm1(F.avg_pool2d(log_empty,k,divisor_override=1)).sum() for k in sizes])
    s = x.new_tensor(sizes).log()
    s = s-s.mean()
    return (-(s*counts.clamp_min(1e-8).log()).sum()/s.square().sum(),)

METHODS = [(fn,kind,targets) for fn,kinds,targets in [
    (depth,["erosion","cdt3","cdt7"],["mean_thickness","max_thickness"]),
    (edge,["sobel30","sobel_l1","magnitude","default_blur","nms100","linked"],["edge_density"]),
    (ecc,["component","whole_field","covariance"],["mean_eccentricity"]),
    (boxes,["max_pool","prob_any"],["fractal_dim"])
] for kind in kinds]

def run():
    cv = []
    for ds in ("ds1","ds2"):
        t=pd.read_csv(OUT/f"{ds}_measurements.csv",dtype={"key":str})
        ref=pd.read_csv(OUT/f"{ds}_real.csv",dtype={"key":str})
        assert t.path.equals(ref.path) and t.key.equals(ref.key)
        for _,_,names in METHODS:
            assert np.allclose(t[names],ref[names],rtol=0,atol=1e-6)
        t["ds"]=ds
        cv.append(t)
    t=pd.concat(cv,ignore_index=True)
    assert len(t)==8262
    cols=[name+"__"+k for _,k,names in METHODS for name in names]
    out=[]
    with torch.no_grad():
        for i,b in enumerate(DataLoader(t.path.tolist(),batch_size=16,num_workers=4,collate_fn=load_batch)):
            for x in rgb_to_grayscale(b.cuda().float()).split(1):
                out.append(torch.stack([v for f,k,_ in METHODS for v in f(x,k)]))
            if i%50==0:
                print(len(out),time.strftime("%H:%M:%S"))
    a=torch.stack(out).cpu().numpy()
    assert np.isfinite(a).all()
    t[cols]=a
    t.to_csv(DEST/"values.csv",index=False)
    print("complete",len(t))

if __name__=="__main__":
    run()
