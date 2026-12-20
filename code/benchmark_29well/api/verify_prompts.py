from prepare import *
# Independent replay of donor exclusion on every nested interval, checking the actual transmitted prior.
import sqlite3
from collections import defaultdict
d=pd.read_pickle('selected.pkl')
links=pd.read_csv('api/links.csv.gz')
c=sqlite3.connect('api/calls.sqlite')
msg={k:json.loads(j)['messages'][-1]['content'].splitlines()[1:] for k,j in c.execute("select key,request_json from calls where run='main'")}
bank=defaultdict(dict)
for (i,f),h in d.groupby(['id','FORMATION']):
 bank[f][i]=np.r_[np.bincount(h.label.astype(int),minlength=6),h.RHOB.sum(),h.DTC.sum()]
def offset(i,k,f):
 vec=sum((v for j,v in bank[f].items() if j!=i and j!=k),np.zeros(8))
 n=vec[:6].sum()
 if n==0:return ' No formation offsets.'
 return ' Offset lithology % (0-5): '+','.join(map(str,np.rint(vec[:6]*100/n).astype(int)))+f'. Offset mean density {vec[6]/n:.2f} g/cm3, slowness {vec[7]/n:.0f} us/m.'
counts=Counter();checks=0
for i,h in d.groupby('id'):
 h=h.reset_index(drop=True)
 safe={}
 for x in links[links.id==i].itertuples():
  if x.start not in safe:
   b=h.iloc[x.start:x.end]
   assert len(b)<=128 and b.FORMATION.nunique()==1 and b.GROUP.nunique()==1
   gr,cal,sp,np_,rm,rd=b[['GR','CALI','SP','NPHI','RMED','RDEP']].mean()
   safe[x.start]=(f'MD {b.DEPTH_MD.mean():.1f} m, GR {gr:.1f} API, caliper {cal:.1f} in, median-centered SP {sp:.1f} mV, NPHI {np_:.3f}, log10 RMED {rm:.2f}, log10 RDEP {rd:.2f}.',f' {b.GROUP.iloc[0]} / {b.FORMATION.iloc[0]}.',b.FORMATION.iloc[0])
  text,names,f=safe[x.start]
  if x.variant in ['named','full','direct']:text+=names
  if x.variant in ['offset','full','direct']:text+=offset(i,x.fold,f)
  actual=msg[x.key][x.pos].split('. ',1)[1]
  assert actual==text,(x,actual,text)
  counts[x.variant]+=1;checks+=1
print(counts,checks)
(D/'donor_audit.json').write_text(json.dumps(dict(matches=checks,variants=counts,comparison='Independent per-formation donor sums and input whitelist vs transmitted messages'),indent=2))
