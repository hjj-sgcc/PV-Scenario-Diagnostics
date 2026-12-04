"""Verify saved S4 supports, matched partitions and metrics from frozen inputs."""
from r4 import *
from r2_experiments import components
import json

def main():
 df=pd.read_csv(DATA/'Yulara.csv'); idx={d:i for i,d in enumerate(df.date)}; X=df.select_dtypes('number').to_numpy(float); dates=pd.to_datetime(df.date); block=((dates-dates.min()).dt.days//7).to_numpy()%4; month=dates.dt.strftime('%Y-%m').to_numpy()
 a=pd.read_csv(DATA/'yulara_day_schema_audit.csv');ok=df.date.map(a.groupby('date').min_samples_per_hour.min().eq(12)).to_numpy()
 sp=pd.read_csv(OUT/'segan_s4_quality_splits.csv');w=pd.read_csv(OUT/'segan_s4_quality_weights.csv');x=pd.read_csv(OUT/'segan_s4_quality.csv');maxdiff=0.;cnt=0
 for (g,rep,f),s in sp.groupby(['group','rep','fold']):
  tr=np.array([idx[d] for d in s[s.role=='train'].date]);te=np.array([idx[d] for d in s[s.role=='test'].date]); assert len(set(tr))==len(tr) and len(set(te))==len(te) and not set(tr)&set(te) and (block[tr]!=f).all() and (block[te]==f).all()
  if g=='Complete':assert set(tr)==set(np.flatnonzero((block!=f)&ok)) and set(te)==set(np.flatnonzero((block==f)&ok))
  if g=='Matched':
   for m in set(month):
    assert (month[tr]==m).sum()==np.sum((month==m)&(block!=f)&ok) and (month[te]==m).sum()==np.sum((month==m)&(block==f)&ok)
  A,B=X[tr],X[te];E,F=fixed_events(A,B);_,FF=fixed_events(A,X[block==f]);b=E.mean(0);D,G,kt,tt,Ker=matrices(A,B);M,N,J,L,_=events6(A,B);lookup={df.date.iloc[i]:j for j,i in enumerate(tr)};lo=1/len(A)
  for row in x[(x.group==g)&(x.rep==rep)&(x.fold==f)].itertuples():
   ws=w[(w.group==g)&(w.rep==rep)&(w.fold==f)&(w.K==row.K)&(w.method==row.method)];R=np.array([lookup[d] for d in ws.date]);assert len(set(R))==row.K
   pf,pe,pl=[ws[c].to_numpy() for c in ['p_free','p_lp','p_lex']];assert all(abs(p.sum()-1)<1e-9 and p.min()>=lo-1e-9 for p in [pf,pe,pl]);S=E[R];parts,d,_=components(S,b,lo); assert np.abs(pl@S-b).mean()<=d+ETA+1e-9 and abs(np.abs(pe@S-b).mean()-d)<1e-9
   dm,_=floor4(M[R],M.mean(0),lo);dj,_=floor4(J[R],J.mean(0),lo);jc,_=joint4(M[R],J[R],M.mean(0),J.mean(0),lo,dm+ETA)
   Q=G[np.ix_(R,R)];values=np.r_[parts,d,pf@Q@pf,pe@Q@pe,pl@Q@pl,jc-dj,np.abs(pl@S-F.mean(0)).mean(),np.abs(pl@S-FF.mean(0)).mean(),testmmd(Ker,kt,tt,R,pl)];expected=np.array([row.D1,row.D2,row.D3,row.D4,row.floor,row.free,row.lp,row.lex,row.extra,row.test_event,row.full_test_event,row.test_mmd]);maxdiff=max(maxdiff,float(np.max(abs(values-expected))));cnt+=1
 assert cnt==96 and maxdiff<1e-8
 qa={'supports':cnt,'maximum_absolute_difference':maxdiff,'checked':['training/test membership','month-matching','weight simplex','event floor and decomposition','training and test MMD','joint conditional floor','test event errors']};(OUT/'segan_s4_QA.json').write_text(json.dumps(qa,indent=2));print(qa)
if __name__=='__main__':main()
