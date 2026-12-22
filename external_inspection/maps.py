from audit import *
import base64
R=P.parent
records=[]
from collections import defaultdict
for i,d in enumerate(ds):
 z=zipfile.ZipFile(P/(d+'.zip'));groups=defaultdict(list)
 for n in z.namelist():
  if n.endswith('.png') and not n.startswith('cropped'):
   mat,batch,label,num=split(i,n);groups[(mat,batch,label)].append((num,n))
 for key,items in groups.items():
  for rank in [.1,.5,.9]:
   num,n=sorted(items)[int(len(items)*rank)]
   b=z.read(n);img=prep(cv2.imdecode(np.frombuffer(b,'uint8'),-1));v,s=masks(img)
   name='Data/field'+str(len(records))+'.png';(R/name).write_bytes(b)
   mask=base64.b64encode(np.packbits(v>s).tobytes()).decode()
   records.append(dict(name=' · '.join(key),frame=num,path=n,file=name,coverage=round(100*(v>s).mean(),3),mask=mask))
(R/'Data/maps.json').write_text(json.dumps(records))
(R/'Data/maps.js').write_text('const records='+json.dumps(records))
