import pandas as pd,numpy as np
from pathlib import Path
p=Path(__file__).resolve().parent
d=pd.read_csv(p.parent/'local_audit/index.csv',dtype={'key':str})
rng=np.random.default_rng(6157)
seeds=rng.choice(np.arange(42,142),10,replace=False)
z=[]
for k,h in d.groupby('key'):
 z.extend([h[h.arm.eq('real')].sample(10,random_state=rng),h[h.arm.ne('real')&h.seed.isin(seeds)]])
s=pd.concat(z).sample(frac=1,random_state=rng).reset_index(drop=True)
assert len(s)==240 and s.filename.is_unique
s.index+=1;s.to_csv(p/'key.csv',index_label='id')
