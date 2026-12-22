from pathlib import Path
import urllib.request as u,concurrent.futures as cf,json,time,zipfile
P=Path(__file__).resolve().parent/'Data';P.mkdir(exist_ok=True)
ds=['easyviewer-based-image-characterization','cephalexin-reactive-crystallization','agcrystal-images']
base='https://www.kaggle.com/api/v1/datasets/'
def get(d):
 f=P/(d+'.zip')
 if f.exists():return
 meta=json.load(u.urlopen(base+'view/opencrystaldata/'+d))
 (P/(d+'.json')).write_text(json.dumps(meta))
 url=base+'download/opencrystaldata/'+d
 h=u.urlopen(u.Request(url,headers={'Range':'bytes=0-0'}));size=int(h.headers['Content-Range'].split('/')[-1]);url=h.url
 chunk=32*1024**2
 def part(i):
  end=min(i+chunk,size)
  path=P/f'{d}.{i}'
  if path.exists() and path.stat().st_size==end-i:return path
  for retry in range(6):
   try:
    with u.urlopen(u.Request(url,headers={'Range':f'bytes={i}-{end-1}'}),timeout=90) as r:
     assert r.headers['Content-Range']==f'bytes {i}-{end-1}/{size}'
     b=r.read();assert len(b)==end-i;path.write_bytes(b);return path
   except Exception as e:print(d,i,str(e)[:80],flush=True);time.sleep(retry+1)
  raise RuntimeError(i)
 with cf.ThreadPoolExecutor(6) as pool, f.with_suffix('.tmp').open('wb') as out:
  for j,a in enumerate(pool.map(part,range(0,size,chunk))):
   out.write(a.read_bytes())
   if j%10==0:print(d,j,flush=True)
 assert f.with_suffix('.tmp').stat().st_size==size
 f.with_suffix('.tmp').rename(f)
 for i in range(0,size,chunk):(P/f'{d}.{i}').unlink()
 print(d,len(zipfile.ZipFile(f).namelist()),flush=True)
if __name__=='__main__':
 for d in ds:get(d)

