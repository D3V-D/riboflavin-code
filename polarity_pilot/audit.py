from evaluate import *
g=pd.read_csv(P/'synthetic.csv');old=pd.read_csv(E/'synthetic.csv')
old=old[(old.arm=='unconstrained_0')&old.key.isin(keys)].assign(arm='legacy')
both=pd.concat([g,old],ignore_index=True)
s=evaluate(both).query("view=='paired'")
assert np.allclose(s[s.arm!='legacy'].W,pd.read_csv(P/'results.csv').query("view=='paired'").W)
s.to_csv(P/'audit_comparison.csv',index=False)
print(s.groupby('arm')[['W','held','RF','diversity']].mean().round(3));print(s[s.arm=='legacy'].round(3).to_string(index=False))
real=pd.read_csv(E/'real.csv')
rows=[];byfam=[]
for k,h in both.groupby('key'):
 r=real[real.key==k];sd=r[GRAY].std().values
 shared=sorted(set.intersection(*(set(t.seed)&set(range(42,142)) for _,t in h.groupby('arm'))))
 n=len(shared);m=len(r)
 print(k,n,'real brightness',r.brightness.mean())
 ref=pd.read_csv(E/'Data/models/unconstrained_005'/k/'audit.csv')
 print('legacy t match',(ref.t==pd.read_csv(E/'Data/models/unconstrained_0'/k/'audit.csv').t).sum())
 for f in (P/'Data/models').glob('*/'+k+'/audit.csv'):
  assert (pd.read_csv(f).t==ref.t).all()
 rng=np.random.default_rng(42);idx=np.vstack([np.arange(n),rng.integers(n,size=(1000,n))])
 q=np.unique(np.r_[np.linspace(0,1,n+1),np.linspace(0,1,m+1)])
 mid=(q[1:]+q[:-1])/2;real_sorted=np.sort(r[GRAY].values,axis=0)[(mid*m).astype(int)]
 fw=np.array([[1/len(f) if c in f else 0 for f in F] for c in GRAY])
 vals={}
 for arm,t in h.groupby('arm'):
  x=t.set_index('seed').loc[shared,GRAY].values
  ws=[]
  for batch in np.array_split(idx,51):
   a=np.sort(x[batch],axis=1)[:,(mid*n).astype(int)]
   ws.append((np.diff(q)@np.abs(a-real_sorted))/sd)
  fam=np.vstack(ws)@fw;vals[arm]=fam.mean(1)
  assert np.isclose(vals[arm][0],s[(s.key==k)&(s.arm==arm)].W.iloc[0])
  byfam.append([k,arm,*fam[0]])
 for a,b in [('inverted_0','original_0'),('inverted_005','original_005'),('inverted_005','inverted_0'),('inverted_0','legacy')]:
  d=vals[a]-vals[b];rows.append([k,a,b,d[0],*np.percentile(d[1:],[2.5,97.5])])
a=pd.DataFrame(rows,columns=['key','a','b','difference','low','high']);a.to_csv(P/'seed_intervals.csv',index=False);print(a.round(3).to_string(index=False))
b=pd.DataFrame(byfam,columns=['key','arm','geometry','topology','intensity','gabor','texture']);b.to_csv(P/'families.csv',index=False);print(b.groupby('arm').mean(numeric_only=True).round(2))
