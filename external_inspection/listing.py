from download import *
from collections import Counter
import re
for i,d in enumerate(ds):
 if not (P/(d+'.zip')).exists():continue
 z=zipfile.ZipFile(P/(d+'.zip'))
 print(Counter(re.sub(r'[0-9]+','N',n) for n in z.namelist()).most_common(10))
