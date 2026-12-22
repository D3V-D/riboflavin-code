from download import *
import cv2,numpy as np,hashlib,re,csv
from PIL import Image
from field_features import extract
cv2.setNumThreads(1)
archives={}
def split(i,n):
 parts=n.split('/');folder=parts[-2];num=int(re.findall(r'\d+',parts[-1])[-1])
 if i==0:return parts[-3],parts[-4],folder.split()[0],num
 if i==1:return ('particle_crop' if n.startswith('cropped') else 'Cephalexin'),parts[-1].split()[0],folder,num
 return 'Agrochemical',folder.split()[0],folder.split('(')[1].split('wt')[0],num
def prep(a):
 x=a if a.ndim==2 else cv2.cvtColor(a,cv2.COLOR_BGR2GRAY)
 h,w=x.shape;b=min(h,w);x=x[(h-b)//2:(h+b)//2,(w-b)//2:(w+b)//2]
 if x.dtype==np.uint16:x=np.rint(x/257).astype('uint8')
 return np.asarray(Image.fromarray(x).resize((512,512),Image.Resampling.BICUBIC))
def masks(x):
 residual=x.astype('f')-cv2.GaussianBlur(x.astype('f'),(0,0),8)
 med=np.median(residual);scale=max(10.,2.5*1.4826*np.median(abs(residual-med)))
 return residual-med,scale
def work(item):
 i,n=item
 if i not in archives:archives[i]=zipfile.ZipFile(P/(ds[i]+'.zip'))
 mat,batch,label,num=split(i,n)
 row=dict(material=mat,batch=batch,label=label,frame=num,path=n)
 b=archives[i].read(n);a=cv2.imdecode(np.frombuffer(b,np.uint8),-1)
 h,w=a.shape[:2];ch=1 if a.ndim==2 else a.shape[2]
 gray=ch==1 or (cv2.norm(a[:,:,0],a[:,:,1],cv2.NORM_INF)==0 and cv2.norm(a[:,:,0],a[:,:,2],cv2.NORM_INF)==0)
 row.update(width=w,height=h,channels=ch,depth=a.dtype.itemsize*8,gray=int(gray),opaque=int(ch!=4 or a[:,:,3].min()==255),sha256=hashlib.sha256(b).hexdigest(),blank=int(a.min()==a.max() or (ch>1 and a[:,:,:3].min()==a[:,:,:3].max())))
 if mat=='particle_crop':
  row.update(pixelhash=hashlib.sha256(a.tobytes()).hexdigest());return row
 x=prep(a);v,s=masks(x);mask=v>s
 row.update(pixelhash=hashlib.sha256(x.tobytes()).hexdigest(),brightness=x.mean(),contrast_sd=x.std(),threshold=s,loose=(v>.8*s).mean(),strict=(v>1.2*s).mean(),old_dark=(x<100).mean())
 row.update(extract(Image.fromarray(x).convert('RGB'),mask,v>1.6*s))
 return row
if __name__=='__main__':
 with cf.ProcessPoolExecutor(12) as pool:
  for i,d in enumerate(ds):
   while not (P/(d+'.zip')).exists():time.sleep(3)
   z=zipfile.ZipFile(P/(d+'.zip'))
   for n in z.namelist():
    if n.endswith('.xlsx'):(P/Path(n).name).write_bytes(z.read(n))
   for cat in ([1,0] if i==1 else [0]):
    out=P.parent/('crops.csv' if cat else f'fields{i}.csv')
    if out.exists():continue
    files=[(i,n) for n in z.namelist() if n.endswith('.png') and n.startswith('cropped')==bool(cat)]
    with out.with_suffix('.tmp').open('w',newline='') as f:
     for j,row in enumerate(pool.map(work,files,chunksize=6)):
      if not j:writer=csv.DictWriter(f,fieldnames=list(row));writer.writeheader()
      writer.writerow(row)
      if j%500==0:print(d,cat,j,flush=True)
    out.with_suffix('.tmp').replace(out)
