from common import *
from features import extract,prepare
from concurrent.futures import ProcessPoolExecutor
import hashlib,json,re
from scipy.spatial.distance import pdist
P=Path(__file__).resolve().parent
def row(path):
    rgb=prepare(path)
    x=np.asarray(rgb.convert("L"))
    return dict(seed=int(path.stem),filename=path.relative_to(Path.cwd()).as_posix(),
        brightness=x.mean(),pixel_sd=x.std(),sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),**extract(path))

def main():
    syn=read('synthetic')
    stats=[];preds=[];feat=[];rfrows=[];gallery=[]
    for ds,keys in [('ds1',['50_type_0','50_type_1']),('ds2',['1','50'])]:
        train=read(ds+'_real')
        blocked=read(ds+'_blocked_predictions')
        models={spec:fit(train,names=cols) for spec,cols in SPECS.items()}
        for key in keys:
            out=P/(ds+'_'+key)
            steps=pd.DataFrame([json.loads(v) for v in re.findall(r'\{"step": .*?\}',(out/'training.log').read_text(encoding='utf8'))])
            steps.t=steps.t.str[0]
            assert list(steps.step)==list(range(1,1501)) and np.isfinite(steps).all().all()
            steps.to_csv(out/'steps.csv',index=False)
            real=train[train.key==key].copy()
            base=syn[(syn.group==ds+'_dynamic')&(syn.key==key)].sort_values('seed')
            with ProcessPoolExecutor(10) as pool:
                test=pd.DataFrame(pool.map(row,(out/'images').glob('*.png'))).sort_values('seed')
            assert list(base.seed)==list(test.seed)==list(range(42,142))
            assert np.isfinite(test[ALL]).all().all()
            test['key']=key
            test['label']=float(key.split('_')[0])
            test.to_csv(out/'features.csv',index=False)
            print(ds,key,'unique',test.sha256.nunique(),'min pixel std',test.pixel_sd.min())
            data={'real':real,'0.0':base,'0.05':test}
            if key=='50_type_0':
                data['0.1']=pd.read_csv(P.parent/'noise_offset_pilot/features.csv').sort_values('seed')
                assert list(data['0.1'].seed)==list(test.seed)
            for name,d in data.items():
                tag=dict(ds=ds,key=key,setting=name)
                z=(d[ALL].mean()-real[ALL].mean())/real[ALL].std()
                feat.append(pd.DataFrame(dict(**tag,mean=d[ALL].mean(),sd=d[ALL].std(),z=z)).rename_axis("feature").reset_index())
                pair=pdist((d[RED]-real[RED].mean())/real[RED].std())/np.sqrt(len(RED))
                summary=dict(**tag,n=len(d),brightness=d.brightness.mean(),brightness_sd=d.brightness.std(),bz=z.brightness,
                    area=100*d.area_fraction.mean(),area_sd=100*d.area_fraction.std(),az=z.area_fraction,branches=d.skeleton_branches.mean(),
                    local_std=d.mean_local_std.mean(),median_pair_distance=np.median(pair),**distances(real,d))
                for spec,cols in SPECS.items():
                    if name=='real':
                        q=blocked[(blocked.spec==int(spec))&(blocked.condition=='0')&(blocked.key==key)].copy()
                        assert len(q)==len(real)
                    else:
                        q=predict(models[spec],d,cols)
                        q['seed']=d.seed.to_numpy()
                    preds.append(q.assign(ds=ds,setting=name,spec=spec))
                    summary['acc'+spec]=100*(q.pred==q.label).mean()
                    rfrows.append(dict(**tag,spec=spec,accuracy=summary['acc'+spec],**{str(c):sum(q.pred==c) for c in [1,6.25,12.5,25,50,100]}))
                stats.append(summary)
            for j,seed in enumerate([42,43,44]):
                realrow=real.sort_values('area_fraction').iloc[int(len(real)*(j+1)/4)]
                prepare(realrow.path).save(out/f'real_{seed}.png')
                gallery.append(dict(ds=ds,key=key,seed=seed,real=realrow.path,base=base[base.seed==seed].filename.iloc[0]))
    df=pd.DataFrame(stats)
    df.to_csv(P/'metrics.csv',index=False)
    pd.concat(feat).to_csv(P/'feature_summary.csv',index=False)
    pd.concat(preds).to_csv(P/'predictions.csv',index=False)
    pd.DataFrame(rfrows).to_csv(P/'rf.csv',index=False)
    pd.DataFrame(gallery).to_csv(P/'gallery.csv',index=False)
    print(df[['ds','key','setting','brightness','brightness_sd','bz','area','area_sd','az','branches','local_std','maz_71','maz_63','maz_balanced','acc71','acc64','acc63','median_pair_distance']].round(3).to_string(index=False))
if __name__=='__main__':main()
