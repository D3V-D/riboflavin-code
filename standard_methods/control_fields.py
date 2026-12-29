"""CPU extraction for VAE controls. Cache derived arrays outside the repository."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import hashlib

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from features import prepare
from external_phase2.config_external import masks
from standard_methods.cache_external_vae import CACHE
from standard_methods.evaluation import extract_prepared

cv2.setNumThreads(1)
TEMP = Path('/tmp/jcim_control_fields')
RIBO = Path('eval_results_diagnostics')
EXT = Path('external_phase2')
arrays = {}

def measure(job):
    dataset, i, path, check = job
    if dataset == 'external_real':
        rgb = prepare(path)
        assert hashlib.sha256(rgb.convert('L').tobytes()).hexdigest() == check
    else:
        if dataset not in arrays:
            arrays[dataset] = np.load(CACHE if dataset=='external' else RIBO/'decoded.npy', mmap_mode='r')
        rgb = Image.fromarray(arrays[dataset][i])
        np.testing.assert_allclose(np.asarray(rgb.convert('L')).mean(), check, atol=1e-8, rtol=0)
    mask = masks(np.asarray(rgb.convert('L'))) if dataset.startswith('external') else None
    return extract_prepared(rgb, mask, final_schema=True)

def extract_tables():
    TEMP.mkdir(exist_ok=True)
    with ProcessPoolExecutor(14) as pool:
        for tag, path in [('ribo', RIBO/'reconstruction.csv'), ('external_real', EXT/'real.csv'),
                          ('external', EXT/'anchors/reconstructed.csv')]:
            t = pd.read_csv(path, dtype={'key':str})
            if tag == 'ribo':
                assert t.path.equals(pd.read_csv(RIBO/'sample.csv').path)
            check = t.pixelhash if tag=='external_real' else t.brightness
            jobs = [(tag,i,p,v) for i,(p,v) in enumerate(zip(t.path,check))]
            x = pd.DataFrame(pool.map(measure, jobs, chunksize=5))
            assert np.isfinite(x).all().all() and len(x)==len(t)
            if tag=='ribo':
                ds=t.ds
            else:
                ds=np.where(t.key.str.startswith('needle'),'agrochemical','cephalexin')
            pd.concat([t[['key','path']].assign(ds=ds), x],axis=1).to_csv(TEMP/(tag+'.csv'),index=False)
            print(tag,len(x))

if __name__=='__main__':
    extract_tables()
