from config_external import *
from external_inspection.field_features import extract,NAMES
import pandas as pd,hashlib,zipfile,concurrent.futures as cf,sys
cv2.setNumThreads(1)
Z={}
GRAY=[n for n in NAMES if n!='lab_b_mean' and not(n.startswith('gabor_') and n.endswith('_mean'))]
def desc(im):
    x=np.asarray(im.convert('L'));v=residual(x)
    y=extract(Image.fromarray(x).convert('RGB'),v>12,v>24)
    return {n:y[n] for n in GRAY}|dict(brightness=x.mean(),area10=(v>10).mean(),area14=(v>14).mean())
def row(r):
    from types import SimpleNamespace
    r=SimpleNamespace(**r);k=key(r)
    if r.material not in Z:
        prefix='agcrystal' if k.startswith('needle') else 'cephalexin'
        Z[r.material]=zipfile.ZipFile(next(Path('external_inspection/Data').glob(prefix+'*.zip')))
    b=Z[r.material].read(r.path);assert hashlib.sha256(b).hexdigest()==r.sha256
    a=cv2.imdecode(np.frombuffer(b,np.uint8),cv2.IMREAD_UNCHANGED)
    assert a.shape==(1504,1504,4)
    im=Image.fromarray(cv2.cvtColor(a,cv2.COLOR_BGR2GRAY)).resize((512,512),Image.Resampling.BICUBIC)
    assert hashlib.sha256(im.tobytes()).hexdigest()==r.pixelhash
    f=D/'fields'/k/(r.sha256+'.png');f.parent.mkdir(parents=True,exist_ok=True);im.save(f,compress_level=1)
    return dict(key=k,path=f.as_posix(),series=r.batch,frame=r.frame,source=r.path,sha256=r.sha256,pixelhash=r.pixelhash,old_area=r.area_fraction,**desc(im))
if __name__=='__main__':
    a=pd.read_csv('external_inspection/screened/eligible.csv')
    a=a[(a.batch=='Validation')|(a.material=='Cephalexin')]
    assert len(a)==3335 and a.pixelhash.is_unique and len(GRAY)==62
    with cf.ProcessPoolExecutor(12) as pool:
        rows=[]
        for i,r in enumerate(pool.map(row,a.to_dict('records'),chunksize=5)):
            rows.append(r)
            if i%250==0:print(i,flush=True)
    a=pd.DataFrame(rows);assert np.isfinite(a.select_dtypes('number')).all().all() and a.area_fraction.between(.001,.6).all()
    a.to_csv(P/'real.csv',index=False)
    a[['key','path']].to_csv(P/'manifest.csv',index=False)
    a.groupby('key').agg(n=('path','size'),old=('old_area','mean'),new=('area_fraction','mean'),sd=('area_fraction','std'),loose=('area10','mean'),strict=('area14','mean')).to_csv(P/'mask_check.csv')
