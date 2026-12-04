"""Track zero-training joint coordinates rather than treating them as universal impossibilities."""
from r3 import *
rows=[]
for source in SRC:
 for fold in [0,1,'chron']:
  if fold=='chron':
   d=pd.read_csv(DATA/f'{source}.csv');dc=next(c for c in ['date','solar_day','date_utc'] if c in d);X=d.sort_values(dc).select_dtypes('number').to_numpy(float);n=int(.7*len(X));A,B=X[:n],X[n:]
  else:_,_,A,B,_,_=train_test(source,fold)
  M,N,J,L,names=joint_events(A,B,active_only=False)
  for i,name in enumerate(names):rows.append(dict(source=source,fold=fold,event=name,train_rate=J[:,i].mean(),test_rate=L[:,i].mean(),active=bool(J[:,i].any())))
df=pd.DataFrame(rows);df.to_csv(OUT/'r3_joint_all_coordinates.csv',index=False)
print(df.groupby(['source','fold']).active.agg(['sum','count']));print('emergent',df[~df.active & (df.test_rate>0)].to_string(index=False))
