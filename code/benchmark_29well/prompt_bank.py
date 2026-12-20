from protocol import *
import gzip
instruction='Norwegian North Sea well. Select dominant lithofacies. 0 shale/claystone, 1 clean sandstone, 2 mixed sand-shale/siltstone, 3 carbonate/chalk/dolomite, 4 marl, 5 tuff/evaporites/coal. Return one digit only.'
direct='Norwegian North Sea well. Estimate interval mean density (g/cm3) and acoustic slowness (us/m) from measured logs. Return only the two numeric values as D.DD,AAA.'
def build():
 d=pd.read_pickle('selected.pkl');cols=['FORMATION','GROUP','DEPTH_MD']+aux
 d['f']=pd.factorize(d.FORMATION,sort=True)[0]
 bank={i:stats(g,d.f.nunique()) for i,g in d.groupby('id')}
 prompts={};links=[]
 for i,g in d.groupby('id'):
  g=g.reset_index(drop=True)
  # offsets are strictly nested by outer and recipient well
  offsets={k:sum(s for j,s in bank.items() if j not in {k,i}) for k in bank}
  h=g[cols];bound=np.r_[0,np.where((h.FORMATION.values[1:]!=h.FORMATION.values[:-1])|(h.GROUP.values[1:]!=h.GROUP.values[:-1]))[0]+1,len(h)]
  def emit(mode,fold,text):
   key=hashlib.sha256(text.encode()).hexdigest()
   prompts[key]=text;links.append([i,start,end,mode,fold,key])
  for left,right in zip(bound[:-1],bound[1:]):
   for start in range(left,right,128):
    end=min(right,start+128);b=h.iloc[start:end]
    gr,cal,sp,np_,rm,rd=b[aux].mean()
    logs=f'MD {b.DEPTH_MD.mean():.1f} m, GR {gr:.1f} API, caliper {cal:.1f} in, median-centered SP {sp:.1f} mV, NPHI {np_:.3f}, log10 RMED {rm:.2f}, log10 RDEP {rd:.2f}.'
    names=f' {b.GROUP.iloc[0]} / {b.FORMATION.iloc[0]}.'
    emit('logs',-1,instruction+' '+logs)
    emit('named',-1,instruction+' '+logs+names)
    for k,S in offsets.items():
     a=S[g.f.iloc[start]];n=a[:,0].sum()
     prior=' No formation offsets.' if not n else ' Offset lithology % (0-5): '+','.join(map(str,np.rint(a[:,0]*100/n).astype(int)))+f'. Offset mean density {a[:,1].sum()/n:.2f} g/cm3, slowness {a[:,2].sum()/n:.0f} us/m.'
     emit('full',k,instruction+' '+logs+names+prior)
     if k==i:
      emit('offset',k,instruction+' '+logs+prior)
      emit('direct',k,direct+' '+logs+names+prior)
 links=pd.DataFrame(links,columns=['id','start','end','variant','fold','hash'])
 links.to_csv('links.csv.gz',index=False)
 with gzip.open('prompts.json.gz','wt') as fp:json.dump(prompts,fp)
 print(links.groupby('variant').size(),len(prompts))
if __name__=='__main__':build()
