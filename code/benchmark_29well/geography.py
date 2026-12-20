from protocol import *
s=pd.read_csv('selection.csv')
a=pd.read_csv('inventory.csv')
orig=['15/9-13','16/10-1','16/2-11 A','16/2-16','16/2-6','16/4-1','16/7-4','16/7-5']
origtest=['15/9-15','15/9-17']
a[a.well.isin(orig+origtest)].assign(role=lambda t:np.where(t.well.isin(orig),'train','test')).to_csv('original_selection.csv',index=False)
d=pd.read_pickle('selected.pkl')
rows=[]
for k in range(len(s)):
 t=s.iloc[k];others=s.drop(k)
 dist=np.hypot(others.x-t.x,others.y-t.y)
 ix=dist.idxmin();h=d[d.id==k];r=d[d.id!=k]
 rows.append(dict(well=t.well,block=t.block,nearest_by_median_xy=others.loc[ix,'well'],xy_distance_native=dist.loc[ix],seen_fm_fraction=h.FORMATION.isin(r.FORMATION).mean(),seen_group_fraction=h.GROUP.isin(r.GROUP).mean(),n_unique_unseen_formations=len(set(h.FORMATION)-set(r.FORMATION))))
pd.DataFrame(rows).to_csv('geography.csv',index=False)
print(pd.DataFrame(rows).describe().round(3).to_string())
