"""Post hoc real-field reference for the corrected descriptor schema. CPU only."""
from pathlib import Path
import pandas as pd
import numpy as np
from standard_methods.pilot.score import red,all71,D,C,read
from run_ml_benchmarks import splits,fit,score

if __name__=='__main__':
    out=Path(__file__).parent/'tables'
    out.mkdir(exist_ok=True)
    meta=read(D/'images.csv')
    folds=[];pred=[]
    for ds in ['ds1','ds2']:
        a=read(D.parent/'results'/f'{ds}_real.csv')
        t=meta[(meta.ds==ds)&(meta.arm=='real')].reset_index(drop=True)
        assert a.path.equals(t.path)
        a[C]=t[C]
        for names in [red,all71]:
            for method in ['blocked','stratified']:
                for i,(tr,te) in enumerate(splits(a,method),1):
                    train=a.iloc[tr];test=a.iloc[te]
                    model=fit(train,names=names)
                    tags=dict(dataset=ds,spec=len(names),split=method,fold=i)
                    folds.append(dict(**tags,n=len(test),**score(model,test,names)))
                    x=model[0].transform(test[names].to_numpy())
                    pred.append(test[['path','label','key','capture_num']].assign(**tags,
                        predicted=model[1].predict(x).astype(float),estimate=model[2].predict(x)))
                print(ds,len(names),method,flush=True)
    b=pd.concat(pred)
    assert len(b)==8262*4 and not b.duplicated(['path','spec','split']).any()
    assert np.isfinite(b[['predicted','estimate']]).all().all()
    pd.DataFrame(folds).to_csv(out/'real_folds.csv',index=False)
    b.to_csv(out/'real_predictions.csv',index=False)
