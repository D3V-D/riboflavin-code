from common import *
import json
import csv
import hashlib
from pathlib import Path
json.dump({**SPECS,**FAMILIES},open(D/'descriptor_sets.json','w'),indent=2)
overall=[];keys=[];folds=[];appearance=[];z=[]
for ds in CSV:
    r=read(ds+'_real')
    blocks=read(ds+'_blocked_predictions')
    assert not blocks.duplicated(['path','condition','spec']).any()
    assert len(blocks)==3*(7*len(r)+2*100*r.key.nunique())
    for data,name in [(overall,'overall'),(keys,'by_key'),(folds,'folds')]:
        data.append(read(ds+'_blocked_'+name))
    dev=read(ds+'_light_z_cohorts')
    for group,h in dev.groupby("group"):
        z.append(dict(ds=ds,shift=int(group.split('_')[-1]),**h.filter(regex='^(maz|rmsz)_').mean().to_dict()))
    for k in (['50_type_0','50_type_1'] if ds=='ds1' else ['1','6.25']):
        for _,row in dev[dev.key==k].iterrows():
            appearance.append(dict(ds=ds,key=k,condition=row.group.split('_')[1],brightness=row.brightness_test,area_percent=100*row.area_fraction_test))
        sel=r[r.key==k]
        appearance.append(dict(ds=ds,key=k,condition='0',brightness=sel.brightness.mean(),area_percent=100*sel.area_fraction.mean()))
        for n in ['synthetic','vae']:
            t=read(n+'_z_cohorts')
            for _,row in t[(t.key==k)&t.group.str.startswith(ds)].iterrows():
                appearance.append(dict(ds=ds,key=k,condition=row.group,brightness=row.brightness_test,area_percent=100*row.area_fraction_test))
pd.DataFrame(appearance).to_csv(D/'target_appearance.csv',index=False)
pd.DataFrame(z).to_csv(D/'illumination_z.csv',index=False)
p=pd.concat(overall)
k=pd.concat(keys)
f=pd.concat(folds)
metrics=['accuracy','macro_f1','mae','r2']
for df in [p,k,f]:
    assert np.isfinite(df[['accuracy','mae']]).all().all()
    assert df.duplicated().sum()==0
f.groupby(['ds','condition','spec'])[metrics].agg(['mean','std']).to_csv(D/'cv_fold_summary.csv')
p.to_csv(D/'blocked_pooled.csv',index=False)
target=k[((k.ds=='ds1')&k.key.isin(['label_50.0','50_type_0','50_type_1']))|((k.ds=='ds2')&k.key.isin(['1','6.25']))]
target.to_csv(D/'target_metrics.csv',index=False)
sub=p[p.condition=='0'].copy()
sub['group']=sub.ds+'_real'
joined=pd.concat([sub,read('synthetic_rf'),read('vae_rf')])[['group','spec','n',*metrics]]
zs=pd.concat([read(n+'_z_summary') for n in ('synthetic','vae','real')]).set_index('group')
for m in ('maz','rmsz'):
    joined[m]=[zs.loc[r.group,f'{m}_{r.spec}'] for r in joined.itertuples()]
    joined[m+'_balanced']=joined.group.map(zs[m+'_balanced'])
joined.sort_values(['group','spec'],ascending=[True,False]).to_csv(D/'combined.csv',index=False)
assert np.isfinite(joined.select_dtypes('number')).all().all()
orig=pd.read_csv('eval_results_full/rf_transfer.csv').set_index('group').sort_index()
np.testing.assert_allclose(read('synthetic_rf').query('spec==71').set_index('group').sort_index()[metrics],orig[metrics],atol=1e-8)
print('Checks passed')
