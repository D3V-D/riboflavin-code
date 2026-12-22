from pathlib import Path
from features import CSV,prepare
import numpy as np,pandas as pd
from concurrent.futures import ProcessPoolExecutor
D=Path("eval_results_diagnostics")
def brightness(p):return np.asarray(prepare(p).convert("L")).mean()
if __name__=="__main__":
    with ProcessPoolExecutor(4) as pool:
        for ds,file in CSV.items():
            m=pd.read_csv(f"cohorts_{ds}.csv",dtype={"key":str})
            m["filename"]=m.path.str.split("/").str[-1]
            m["label"]=m.key.str.split("_").str[0].astype(float)
            r=pd.read_csv(file).merge(m,on=["filename","label"],validate="one_to_one")
            assert len(r)==len(m)
            r["brightness"]=list(pool.map(brightness,r.path,chunksize=16))
            r.to_csv(D/f"{ds}_real.csv",index=False)
            print(ds)
        s=pd.read_csv("eval_results_full/synthetic_features.csv",dtype={"key":str})
        s["brightness"]=list(pool.map(brightness,s.filename,chunksize=16))
        s.to_csv(D/"synthetic.csv",index=False)
        print('done')
