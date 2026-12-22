from common import *
from features import extract,prepare
from concurrent.futures import ProcessPoolExecutor
import hashlib,json,re
from scipy.spatial.distance import pdist
P=Path(__file__).resolve().parent
key='50_type_0'

def row(path):
    rgb=prepare(path)
    x=np.asarray(rgb.convert("L"))
    return dict(seed=int(path.stem),filename=str(path.relative_to(Path.cwd())),key=key,label=50.,
        brightness=x.mean(),pixel_sd=x.std(),sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),**extract(path))

def main():
    steps=pd.DataFrame([json.loads(v) for v in re.findall(r'\{"step": .*?\}',(P/'training.log').read_text(encoding='utf8'))])
    steps.t=steps.t.str[0]
    assert len(steps)==1500 and np.isfinite(steps).all().all()
    steps.to_csv(P/'steps.csv',index=False)
    print(steps[['loss','grad','structural']].agg(['min','mean','max']))
    train=read('ds1_real')
    real=train[train.key==key].copy()
    syn=read('synthetic')
    base=syn[(syn.group=='ds1_dynamic')&(syn.key==key)].sort_values('seed')
    with ProcessPoolExecutor(8) as pool:
        test=pd.DataFrame(pool.map(row,(P/'images').glob('*.png'))).sort_values('seed')
    assert list(base.seed)==list(test.seed)==list(range(42,142))
    assert np.isfinite(test[ALL]).all().all()
    test.to_csv(P/'features.csv',index=False)
    print('Unique',test.sha256.nunique(), 'Min pixel SD',test.pixel_sd.min())
    stats=[]; preds=[]; rfrows=[]; feat=[]
    data={'real':real,'v2':base,'pilot':test}
    for name,d in data.items():
        z=(d[ALL].mean()-real[ALL].mean())/real[ALL].std()
        feat.append(pd.DataFrame(dict(group=name,mean=d[ALL].mean(),sd=d[ALL].std(),z=z)).rename_axis("feature").reset_index())
        pair=pdist((d[RED]-real[RED].mean())/real[RED].std())/np.sqrt(len(RED))
        stats.append(dict(group=name,n=len(d),brightness_sd=d.brightness.std(),area_sd=d.area_fraction.std(),
            median_pair_distance=np.median(pair),minimum_pair_distance=pair.min(),**distances(real,d)))
    pd.DataFrame(stats).to_csv(P/'metrics.csv',index=False)
    pd.concat(feat).to_csv(P/'feature_summary.csv',index=False)
    blocked=read('ds1_blocked_predictions')
    for spec,cols in SPECS.items():
        rf=fit(train,names=cols)
        for name,d in data.items():
            if name=='real':
                p=blocked[(blocked.spec==int(spec))&(blocked.condition=='0')&(blocked.key==key)].copy()
                assert len(p)==len(real)
            else:
                p=predict(rf,d,cols)
                p['seed']=d.seed.to_numpy()
            preds.append(p.assign(group=name,spec=spec))
            rfrows.append(dict(group=name,spec=spec,accuracy=(p.pred==50).mean(),**{str(c):sum(p.pred==c) for c in [1,6.25,12.5,25,50,100]}))
    pd.concat(preds).to_csv(P/'predictions.csv',index=False)
    pd.DataFrame(rfrows).to_csv(P/'rf.csv',index=False)
    print(pd.DataFrame(rfrows).to_string(index=False))
    print(pd.DataFrame(stats)[['group','brightness_test','brightness_sd','area_fraction_test','area_sd','maz_71','maz_63','maz_balanced','median_pair_distance']].to_string(index=False))
    print(pd.concat(feat).query("feature in ['skeleton_branches','num_clusters','mean_local_std','gabor_ang0_f0.1_mean','area_fraction','brightness']").round(5).to_string(index=False))
if __name__=='__main__': main()
