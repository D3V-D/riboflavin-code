from pathlib import Path
import numpy as np, cv2
from features import prepare
from skimage.morphology import skeletonize
from concurrent.futures import ProcessPoolExecutor
P=Path(__file__).resolve().parent
cv2.setNumThreads(1)
def extract(im,t):
 m=(im<t).astype('uint8')
 n,L,S,C=cv2.connectedComponentsWithStats(m)
 x,y,w,h,a=S.T
 small=(a>=5)&(a<=40)&(x>5)&(y>5)&(x+w<507)&(y+h<507)
 frag=np.array([[256,256,1000*small.sum()/max(1,m.sum())]])
 cs=cv2.findContours(m,cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)[0]
 cs=[c[:,0] for c in cs if len(c)>=40]
 boundary=np.empty((0,5))
 if cs:
  z=np.vstack(cs).astype(float);lens=np.array(list(map(len,cs)))
  b=np.repeat(lens.cumsum()-lens,lens);l=np.repeat(lens,lens);i=np.arange(len(z))-b
  def shift(v,k):return v[b+(i+k)%l]
  def angle(u,v):return np.arctan2(u[:,0]*v[:,1]-u[:,1]*v[:,0],(u*v).sum(1))
  u=z-shift(z,-5);v=shift(z,5)-z
  turn=angle(u,v)
  ok=(i%5==0)&(z.min(1)>11)&(z.max(1)<500)&((u*u).sum(1)>3)&((v*v).sum(1)>3)
  boundary=np.c_[z,abs(turn)/5,abs(turn-shift(turn,-5))/5,abs(angle(z-shift(z,-10),shift(z,10)-z))][ok]
 sk=skeletonize(m>0)
 D=cv2.distanceTransform(m,cv2.DIST_L2,5)
 deg=cv2.filter2D(sk.astype('uint8'),-1,np.ones((3,3),np.uint8),borderType=cv2.BORDER_CONSTANT)-1
 yy,xx=np.where(sk&(deg>=3))
 ok=(xx>9)&(yy>9)&(xx<502)&(yy<502)
 yy,xx=yy[ok],xx[ok]
 # One candidate per junction cluster, choose nearest skeleton point to centroid
 mask=np.zeros_like(m);mask[yy,xx]=1
 _,lab,_,cen=cv2.connectedComponentsWithStats(mask)
 ids=lab[yy,xx];dist=((cen[ids]-np.c_[xx,yy])**2).sum(1)
 sel=np.lexsort((dist,ids));sel=sel[np.r_[True,np.diff(ids[sel])!=0]] if len(sel) else sel
 xx,yy=xx[sel],yy[sel]
 ang=np.arange(48)*np.pi/24
 X=xx[:,None]+np.rint(7*np.cos(ang)).astype(int);Y=yy[:,None]+np.rint(7*np.sin(ang)).astype(int)
 ring=m[Y,X]>0;start=ring&~np.roll(ring,1,1);count=start.sum(1)
 r,j=np.where(start);ends=ring&~np.roll(ring,-1,1)
 width=np.argmax(ends[r[:,None],(j[:,None]+np.arange(48))%48],1)+1
 mid=np.mod(j+(width-1)/2,48)
 A=np.full(len(xx),48.);B=np.zeros(len(xx));F=A.copy()
 np.minimum.at(A,r,width);np.maximum.at(B,r,width)
 gap=(np.roll(mid,-1)-mid)%48
 last=np.where(np.diff(r,append=-1)!=0)[0];gap[last]=(mid[np.flatnonzero(count[count>0].cumsum()>=0)*0+np.cumsum(count[count>0])-count[count>0]]-mid[last])%48
 np.minimum.at(F,r,gap)
 junction=np.c_[xx,yy,180-7.5*F,count,B/np.maximum(A,1)][count>=3]
 # Trace unbranched 10-edge segments in both directions from degree-two centers.
 y,x=np.where(sk&(deg==2));ok=(x>7)&(x<504)&(y>7)&(y<504)&((x+2*y)%3==0)
 p=y[ok]*512+x[ok];off=np.array([-513,-512,-511,-1,1,511,512,513])
 def neighbours(q):
  nbr=q[:,None]+off;return nbr[sk.ravel()[nbr]].reshape(-1,2)
 cur=neighbours(p);prev=np.repeat(p[:,None],2,axis=1)
 length=np.zeros_like(cur,float)
 for step in range(5):
  length+=np.where(abs(cur-prev)%512==0,1,np.where(abs(cur-prev)==1,1,2**.5))
  if step==4:break
  ok=(deg.ravel()[cur]==2).all(1)
  p,cur,prev,length=p[ok],cur[ok],prev[ok],length[ok]
  prev,cur=cur,neighbours(cur.ravel()).sum(1).reshape(-1,2)-prev
 chord=np.hypot(np.diff(cur%512).ravel(),np.diff(cur//512).ravel())
 widths=D.ravel()[cur]
 branch=np.c_[p%512,p//512,length.sum(1)/np.maximum(chord,1),abs(np.diff(widths).ravel())/length.sum(1)][chord>=2]
 return [a.astype('f') for a in [boundary,junction,branch,frag,np.c_[C[small]],np.c_[*np.where(sk)[::-1]]]]
def worker(item):
 i,path=item;f=P/'cache'/f'{i}.npz'
 if f.exists():return
 im=np.asarray(prepare(path).convert('L'))
 data={f't{t}_{k}':v for t in [100,90,110] for k,v in enumerate(extract(im,t)) if k<4 or t==100}
 np.savez_compressed(f.with_suffix('.tmp.npz'),**data);f.with_suffix('.tmp.npz').replace(f)
if __name__=='__main__':
 import pandas as pd
 d=pd.read_csv(P.parent/'grad_balanced/measurements.csv',dtype={'key':str})[['ds','key','arm','seed','filename']]
 rows=[d]
 for ds,g in d.groupby('ds'):
  r=pd.read_csv('eval_results_diagnostics/'+ds+'_real.csv',dtype={'key':str})
  for k in g.key.unique():
   h=r[r.key==k].sort_values('capture_num')
   rows.append(pd.DataFrame(dict(ds=ds,key=k,arm='real',seed=h.capture_num,filename=h.path)))
 d=pd.concat(rows,ignore_index=True);assert len(d)==3541
 d.to_csv(P/'index.csv',index=False);(P/'cache').mkdir(exist_ok=True)
 with ProcessPoolExecutor(12) as pool:
  for i,_ in enumerate(pool.map(worker,enumerate(d.filename),chunksize=3)):
   if i%300==0:print(i,flush=True)
