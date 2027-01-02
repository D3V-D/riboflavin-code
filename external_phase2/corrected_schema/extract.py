"""Read-only inputs, CPU-only corrected 62-column extraction. Run from repository root."""
from pathlib import Path
import hashlib
import json
import os
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pandas as pd
from PIL import Image

OUT = Path(__file__).resolve().parent
P = OUT.parent
ROOT = P.parent
sys.path.insert(0, str(ROOT))
from external_phase2.config_external import masks
from standard_methods.evaluation import extract_prepared
from standard_methods.pilot.score import red, families, RENAME

cv2.setNumThreads(1)
GRAY = [f for f in red if f != 'lab_b_mean']
OLD = json.loads((P/'freeze.json').read_text())['gray62']
assert [RENAME.get(f,f) for f in OLD] == GRAY and len(set(GRAY)) == 62
FAMILIES = dict(zip(['geometry','topology','intensity','gabor','texture'],
                    [g for g in families if g != ['lab_b_mean']],strict=True))
assert sorted(sum(FAMILIES.values(),[])) == sorted(GRAY)
CACHE = Path(os.environ.get('VAE_CACHE','/tmp/ocd_vae_f_verified.npy'))
archives = {}
vae = None

def read(path):
    return pd.read_csv(path,dtype={'key':str})

def save(df,name):
    assert len(df) and not df.isna().any().any() and df.columns.is_unique, name
    assert np.isfinite(df.select_dtypes('number')).all().all(), name
    path=OUT/(name+'.csv')
    path.parent.mkdir(exist_ok=True,parents=True)
    df.to_csv(path,index=False)
    return df

def digest(data):
    return hashlib.sha256(data).hexdigest()

def real_image(r):
    prefix='agcrystal' if r['key'].startswith('needle') else 'cephalexin'
    if prefix not in archives:
        archives[prefix]=zipfile.ZipFile(next((ROOT/'external_inspection/Data').glob(prefix+'*.zip')))
    raw=archives[prefix].read(r['source'])
    assert digest(raw)==r['sha256']
    img=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_UNCHANGED)
    assert img.shape==(1504,1504,4)
    gray=Image.fromarray(cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)).resize((512,512),Image.Resampling.BICUBIC)
    assert digest(gray.tobytes())==r['pixelhash']
    with Image.open(ROOT/r['path']) as saved:
        assert saved.size==gray.size and saved.convert('L').tobytes()==gray.tobytes()
    return gray

def measure(task):
    global vae
    kind,i,r=task
    if kind=='real':
        im=real_image(r)
    elif kind=='vae':
        if vae is None:
            vae=np.load(CACHE,mmap_mode='r')
            assert vae.shape==(800,512,512,3) and vae.dtype==np.uint8
        im=Image.fromarray(vae[i]).convert('L')
    else:
        with Image.open(ROOT/r['path']) as image:
            im=image.convert('L')
    assert im.size==(512,512)
    x=np.asarray(im)
    np.testing.assert_allclose(x.mean(),r['brightness'],atol=1e-8,rtol=0)
    low,core=masks(x)
    result=extract_prepared(im.convert('RGB'),(low,core),final_schema=True)
    assert result['area_fraction']==low.mean()
    return {**{c:result[c] for c in GRAY},'brightness':x.mean(),'gray_sha256':digest(im.tobytes())}

def inventory():
    real=read(P/'real.csv')
    decoded=read(P/'anchors/reconstructed.csv')
    assert len(real)==3335 and real.pixelhash.is_unique and real.path.is_unique
    expected=real.groupby('key').sample(n=100,random_state=42).sort_values(['key','series','frame'])
    assert len(decoded)==800 and decoded.path.tolist()==expected.path.tolist()
    syn=read(P/'synthetic.csv')
    log=read(P/'generation.csv').rename(columns={'group':'arm'})
    ids=['key','arm','slot']
    final=log.drop_duplicates(ids,keep='last')
    assert len(final)==3200 and set(final.status)<={'saved','exhausted'}
    assert set(map(tuple,final[final.status=='saved'][ids+['seed']].values))==set(map(tuple,syn[ids+['seed']].values))
    def path(r):
        return f'external_phase2/Data/generated/{r.arm}/{r.key}/{r.slot}.png'
    final=final.copy()
    final['path']=[path(r) for r in final.itertuples()]
    final['exists']=final.path.map(lambda p:(ROOT/p).is_file())
    final['missing']=(final.status=='saved') & ~final.exists
    final['exhausted']=final.status=='exhausted'
    assert not (final.exhausted & final.exists).any()
    assert set(final.loc[final.exists,'path'])=={p.relative_to(ROOT).as_posix() for p in (P/'Data/generated').glob('*/*/*.png')}
    save(final,'slots')
    available=save(final.groupby(['key','arm']).agg(planned=('slot','size'),present=('exists','sum'),
        missing=('missing','sum'),exhausted=('exhausted','sum')).reset_index(),'availability')
    print(available.sum(numeric_only=True).to_dict(),flush=True)
    syn['path']=[path(r) for r in syn.itertuples()]
    syn=syn[syn.path.isin(final.loc[final.exists,'path'])].reset_index(drop=True)
    return [('real',real,['key','path','series','frame','source','sha256','pixelhash']),
            ('vae',decoded,['key','path','series','frame']),
            ('synthetic',syn,['key','arm','slot','seed','path'])]

def done_hashes():
    return {str(p.relative_to(ROOT)):digest(p.read_bytes()) for p in ROOT.rglob('done.json')}

def run():
    hashes=done_hashes()
    assert len(hashes)==98
    snap=OUT/'done_before.json'
    if snap.exists():
        assert hashes==json.loads(snap.read_text())
    else:
        snap.write_text(json.dumps(hashes,sort_keys=True,indent=2))
    queue=inventory()
    with ProcessPoolExecutor(int(os.environ.get('WORKERS',16))) as pool:
        for kind,df,keys in queue:
            tasks=((kind,i,r) for i,r in enumerate(df[keys+['brightness']].to_dict('records')))
            rows=[]
            for i,row in enumerate(pool.map(measure,tasks,chunksize=4),1):
                rows.append(row)
                if i%500==0:print(kind,i,flush=True)
            x=pd.concat([df[keys],pd.DataFrame(rows)],axis=1)
            assert len(x)==len(df)
            np.testing.assert_allclose(x.area_fraction,df.area_fraction,rtol=0,atol=1e-12)
            save(x,kind)
            print('complete',kind,len(x),flush=True)

if __name__=='__main__':
    run()
