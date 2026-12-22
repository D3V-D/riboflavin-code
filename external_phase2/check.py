from run import *
from fields import GRAY
jobs=schedule()
a=pd.read_csv(P/'real.csv');b=pd.read_csv(P/'calibration.csv')
assert len(a)==len(b)==3335 and (a.key==b.key).all()
for df in (a,b,pd.read_csv(P/'mask_check.csv')):
    assert np.isfinite(df.select_dtypes('number')).all().all() and not df.isna().any().any()
for f in ['features_ds1_naoh_512.csv','features_ds2_water_512.csv']:
    assert np.isfinite(pd.read_csv(f)[GRAY]).all().all()
for k,g in a.groupby('key'):
    for j in [0,len(g)//2,-1]:
        r=g.iloc[j]
        with Image.open(r.path) as im:y=desc(im)
        assert all(np.isfinite(list(y.values())))
        assert abs(y['area_fraction']-r.area_fraction)<.0001
for k,arm,out,c in jobs:
    assert c[c.index('--noise_offset')+1]==('0.05' if arm.endswith('005') else '0.0')
    assert (out/'complete').exists()==False
print('32 jobs verified, 24 needle, 8 cephalexin')
(P/'plan.json').write_text(json.dumps([dict(key=k,caption=caption(k),arm=arm,cmd=c) for k,arm,out,c in jobs],indent=2))
files=[*P.glob('*.py'),P/'manifest.csv',P/'baselines.json',P/'real.csv',P/'plan.json',Path('train_text_to_image_lora.py'),Path('external_inspection/field_features.py'),Path('run_all_24_loras.py')]
(P/'freeze.json').write_text(json.dumps(dict(gray62=GRAY,sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}),indent=2))
