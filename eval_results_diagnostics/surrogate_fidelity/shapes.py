"""Binary controls, always 512x512. Foreground 20, background 220."""
import numpy as np, pandas as pd, torch
from pathlib import Path
from features import extract,prepare
from structural import extract_differentiable_features as soft, ORDER
from PIL import Image
O=Path(__file__).resolve().parent
D=O/'controls'
D.mkdir(exist_ok=True)
y,x=np.mgrid[-256:256,-256:256]
masks={'empty':x>999}
for w in [1,3,5,7,9,13,15,17,25,41]:
    line=(abs(x)<=100)&(abs(y)<=w//2)
    masks[f'bar_{w:02}']=line
    masks[f'cross_{w:02}']=line|((abs(y)<=100)&(abs(x)<=w//2))
for r in [40,30,20,10,5]:
    masks[f'ellipse_40_{r}']=(x/40)**2+(y/r)**2<=1
for d in [30,60,120,180]:
    masks[f'disks_line_{d}']=np.logical_or.reduce([(x-i)**2+y*y<=100 for i in (-d,0,d)])
    masks[f'disks_triangle_{d}']=np.logical_or.reduce([(x-i)**2+(y-j)**2<=100 for i,j in [(-d,0),(d,0),(0,round(3**.5*d))]]) if d<120 else np.logical_or.reduce([(x-i)**2+(y-j)**2<=100 for i,j in [(-d,-150),(d,-150),(0,round(3**.5*d)-150)]])
rows=[]
with torch.no_grad():
    for key,m in masks.items():
        p=D/(key+'.png')
        Image.fromarray(np.where(m,20,220).astype('uint8')).convert('RGB').save(p)
        a=extract(p)
        rgb=torch.tensor(np.asarray(prepare(p)),device='cuda',dtype=torch.float32)
        b=soft(rgb.mean(-1)[None,None]).cpu().numpy()
        rows.append(dict(shape=key,foreground=int(m.sum()),**{f:a[f] for f in ORDER},**dict(zip(['soft_'+f for f in ORDER],b))))
df=pd.DataFrame(rows)
assert np.isfinite(df.iloc[:,1:]).all().all()
df.to_csv(O/'shape_tests.csv',index=False)
print(df[['shape','mean_eccentricity','soft_mean_eccentricity','skeleton_length','soft_skeleton_length','skeleton_branches','soft_skeleton_branches','skeleton_endpoints','soft_skeleton_endpoints','max_thickness','soft_max_thickness']].round(3).to_string(index=False))
