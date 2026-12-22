from run_ml_benchmarks import *
from pathlib import Path
P=Path('pi_figures/data')
syn=pd.read_csv('eval_results_offset005/synthetic_features.csv')
old=pd.read_csv('eval_results_full/synthetic_features.csv')
for ds in ['ds1','ds2']:
    r=pd.read_csv(CSV[ds])
    frames=[]
    def add(test,model,tag,fold):
        scaler,clf,reg=model
        x=scaler.transform(test[NAMES].to_numpy())
        frames.append(pd.DataFrame(dict(y=test.label.to_numpy(),pred=clf.predict(x).astype(float),reg=reg.predict(x),view=tag,fold=fold)))
    for scheme in ['blocked','stratified']:
        for fold,(a,b) in enumerate(splits(r,scheme)):
            add(r.iloc[b],fit(r.iloc[a]),scheme,fold)
    model=fit(r)
    for off,src in [('0',old),('005',syn)]:
        for arm in ['unconstrained','dynamic']:
            add(src[src.group==ds+'_'+arm],model,arm+'_'+off,-1)
    p=pd.concat(frames,ignore_index=True)
    assert p.notna().all().all()
    p.to_csv(P/(ds+'.csv'),index=False)
    print(ds,p.groupby('view').size(),flush=True)
