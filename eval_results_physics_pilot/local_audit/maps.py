import json,numpy as np,pandas as pd
from pathlib import Path
P=Path(__file__).resolve().parent
d=pd.read_csv(P/'index.csv',dtype={'key':str});g=json.loads((P/'gallery.json').read_text())
c=pd.read_csv(P/'thresholds.csv',dtype={'key':str}).query('t==100 and q==99')
(P/'maps').mkdir(exist_ok=True)
rows=[]
for i,row in d.iterrows():
 h=g[str(i)];meta=c[(c.key==row.key)&(c.fold==h['fold'])]
 with np.load(P/'cache'/f'{i}.npz') as f:
  z=[f[f't100_{j}'] for j in range(6)]
 flags=[]
 for j,(m,col) in enumerate([(m,j) for m,n in enumerate([3,3,2,1]) for j in range(2,n+2)]):
  if j>=len(meta) or not h['flags'][j]:continue
  a=z[m];n=h['flags'][j]
  for ix in np.argsort(-a[:,col])[:n]:
   x,y=map(int,a[ix,:2]);v=float(a[ix,col])
   if j==8 and len(z[4]):x,y=map(int,z[4][0])
   flags.append([j,x,y,round(v,4),round(float(meta.iloc[j].cut),4)])
 # packed xy coordinates for overlays
 def pack(a):return (a[:,1].astype(int)*512+a[:,0].astype(int)).tolist()
 out=[flags,pack(z[5]),pack(z[0]),pack(z[4])]
 (P/'maps'/f'{i}.js').write_text('show('+str(i)+','+json.dumps(out,separators=(',',':'))+')')
 rows.append([i,row.key,row.arm,row.seed,row.filename,round(h['score'],3),h['high']])
(P/'data.js').write_text('const data='+json.dumps(rows))
