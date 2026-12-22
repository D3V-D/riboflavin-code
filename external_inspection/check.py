from download import *
import pandas as pd,numpy as np,cv2
d=pd.read_csv(P.parent/'fields1.csv');print(d.groupby(['batch','gray','opaque','channels','depth']).size());print(d[d.pixelhash.duplicated(False)][['path','brightness','area_fraction']].to_string(index=False))
for k in [1,2]:
 z=zipfile.ZipFile(P/(ds[k]+'.zip'))
 for n in [s for s in z.namelist() if ('with_impurity' in s if k==1 else 'Validation Needle' in s)][:3]:
  a=cv2.imdecode(np.frombuffer(z.read(n),'uint8'),-1);print(n,a.shape,np.percentile(a,[0,10,50,90,100],axis=(0,1)).tolist())
