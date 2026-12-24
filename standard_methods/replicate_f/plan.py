from pathlib import Path
import sys,os,json
import pandas as pd
from standard_methods.pilot.run import P,COHORTS,sha,o
from standard_methods.selection.measure import D,read

R=Path('eval_results_replication_F').resolve()
SEEDS=(42,123,456)
ALL=[(g[:3],k) for g,k in o.jobs() if g.endswith('_constrained')]
ORDERED=[('ds2','12.5')]+[q for q in COHORTS if q!=('ds2','12.5')]+[q for q in ALL if q not in COHORTS]
JOBS=[(d,k,s) for d,k in ORDERED for s in SEEDS if s!=42 or (d,k) not in COHORTS]
assert len(set(ALL))==18 and len(set(JOBS))==len(JOBS)==48
def command(d,k,s):
    dest=R/str(s)/'adapters'/(d+'_F')/k
    c=o.command(d+'_dynamic',k,dest)
    c[c.index('--seed')+1]=str(s)
    c[c.index('--baselines_path')+1]=str(R/(d+'_F.json'))
    return dest,c[:2]+['-m','standard_methods.pilot.objective_v3']+c[3:]
def existing():
    t=read(D/'images.csv')
    a=pd.concat([t[t.arm=='unconstrained'],read(P/'F_features.csv').assign(training_seed=42)],ignore_index=True)
    assert len(a)==a.path.nunique()==6000
    return a[['ds','key','label','arm','training_seed','slot','seed','path']]
def hashes():
    files=[Path(x) for x in ['standard_methods/pilot/objective_v3.py','standard_methods/guidance.py','standard_methods/compare.py','standard_methods/selection/soft.py','standard_methods/evaluation.py','standard_methods/selection/measure.py','features.py','structural.py','run_all_24_loras.py','run_and_eval_offset005.py','evaluate_synthetic.py','eval_results_diagnostics/harmonized_pilot/trainer.py','eval_results_diagnostics/harmonized_pilot/guard.py','cohorts_ds1.csv','cohorts_ds2.csv']]
    files+=[R/(d+'_F.json') for d in ('ds1','ds2')]
    return {str(x):sha(x) for x in files}
