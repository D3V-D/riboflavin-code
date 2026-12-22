from download import *
from collections import defaultdict
from PIL import Image
import io,numpy as np
for i,d in enumerate(ds):
 if not (P/(d+'.zip')).exists():continue
 z=zipfile.ZipFile(P/(d+'.zip'));g=defaultdict(list)
 for n in z.namelist():
  if n.endswith('.png'):g[n.rsplit('/',1)[0]].append(n)
 for j,(k,v) in enumerate(g.items()):
  b=z.read(v[len(v)//2]);im=Image.open(io.BytesIO(b));print(i,j,k.split('/')[-1],im.size,im.mode,np.percentile(im.convert('L'),[5,50,95]));(P/f'{i}_{j}.png').write_bytes(b)
