from download import *
from collections import Counter
import zlib,csv
def check(d):
 z=zipfile.ZipFile(P/(d+'.zip'));rows=[]
 for name in z.namelist():
  b=z.read(name)
  if not name.endswith('.png'):continue
  k=8;err=[]
  while k<len(b):
   l=int.from_bytes(b[k:k+4],'big');key=b[k+4:k+8]
   if zlib.crc32(b[k+4:k+8+l])!=int.from_bytes(b[k+8+l:k+12+l],'big'):err.append(key.decode())
   k+=12+l
  if err:rows.append([name,','.join(err)])
 print(d,Counter(row[1] for row in rows));return rows
if __name__=='__main__':
 with (P.parent/'crc_issues.csv').open('w',newline='') as f,cf.ThreadPoolExecutor(3) as pool:
  w=csv.writer(f);w.writerow(['file','bad_chunks'])
  for rr in pool.map(check,ds):w.writerows(rr)
