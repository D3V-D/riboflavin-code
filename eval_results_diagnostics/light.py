from features import prepare,extract,CSV,NAMES
from PIL import Image
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import io,numpy as np,pandas as pd,csv
D=Path("eval_results_diagnostics")
shifts=[-20,-10,-5,5,10,20]
tables={s:np.rint(np.arange(256)*(1+s/100)).clip(0,255).astype('uint8').tolist()*3 for s in shifts}
def work(path):
    rgb=prepare(path)
    result=[]
    for s in shifts:
        im=rgb.point(tables[s])
        buf=io.BytesIO()
        im.save(buf,"BMP")
        buf.seek(0)
        result.append([path,s,np.asarray(im.convert('L')).mean(),*extract(buf).values()])
    return result
if __name__=="__main__":
    with ProcessPoolExecutor(16) as pool:
        for ds in CSV:
            paths=pd.read_csv(f'cohorts_{ds}.csv').path.tolist()
            with (D/f'{ds}_shifted.csv').open('w',newline='') as f:
                w=csv.writer(f);w.writerow(['path','shift','brightness',*NAMES])
                for i,rows in enumerate(pool.map(work,paths),1):
                    w.writerows(rows)
                    if i%100==0:print(ds,i,flush=True)
            print(ds,'done')
