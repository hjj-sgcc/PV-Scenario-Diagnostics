"""Re-read serialized selected dates and weights; recompute all reported new metrics."""
from segan_s2 import *
import json
count=0; worst=0.; resid=0.; excess=0.; tabs={}
def check(name,weightname,case_mode):
 global count,worst,resid,excess
 a=pd.read_csv(OUT/f'segan_s2_{name}.csv',dtype={'fold':str});w=pd.read_csv(OUT/f'segan_s2_{weightname}.csv',dtype={'fold':str});n=0
 if name=='repair':a=a[a.exists].copy();a['weight']='repaired';w['weight']='repaired'
 for (source,fold),part in a.groupby(['source','fold']):
  date,X,*_=train_test(source,0)
  if fold=='chron':tr=np.arange(int(.7*len(X)));te=np.arange(len(tr),len(X));A=X[tr];B=X[te]
  else:date,X,A,B,tr,te=train_test(source,int(fold))
  D,G,kt,tt,Kern=matrices(A,B);E,_=fixed_events(A,B);b=E.mean(0);lo=1/len(A);lookup={str(date.iloc[i].date()):j for j,i in enumerate(tr)}
  for case,group in part.groupby('case' if case_mode else 'rho'):
   with np.load(DATA/f'daily_{source}_{case if case_mode else "boundary_fold"+fold}.npz') as z: daily=dict(z)
   assert np.all(pd.to_datetime(daily['dates'])==date);V=daily['v'][:,:,1:];rp=abs(np.diff(daily['slack'],axis=1)).max(1);rv=abs(np.diff(V,axis=1)).max((1,2));F,M=signature(daily,np.quantile(rp[tr],.9),np.quantile(rv[tr],.9));gb=F[tr].mean(0);bt=F[te].mean(0)
   for row in group.itertuples(index=False):
    ww=w[(w.source==source)&(w.fold==fold)&(w.K==row.K)&(w.method==row.method)&(w.weight==row.weight)];ww=ww[ww.case==case] if case_mode else ww[abs(ww.rho-case)<1e-12];R=np.array([lookup[x] for x in ww.date]);p=ww.p.to_numpy();assert len(R)==row.K and len(set(R))==row.K;resid=max(resid,abs(p.sum()-1),max(0,lo-p.min()));pred=p@F[tr[R]];err=abs(pred-bt);z=dict(test_event=err.mean(),over_error=err[0],over_pred=pred[0],over_ref=bt[0],over_train=gb[0],reverse_error=err[2],test_critical=err[CRIT].max(),train_event=abs(pred-gb).mean(),train_critical=abs(pred-gb)[CRIT].max(),loss_mae=abs(p@M[tr[R],0]-M[te,0].mean()),ramp95_mae=abs(quant(rp[tr[R]],p)-quant(rp[te],np.ones(len(te)))),test_mmd=testmmd(Kern,kt,tt,R,p),coverage=D[:,R].min(1).mean());pre='after_' if name=='repair' else ''
    for key,val in z.items():
     if hasattr(row,pre+key):worst=max(worst,abs(getattr(row,pre+key)-val))
    if name=='repair':excess=max(excess,z['train_event']-row.tau,z['train_critical']-TOL)
    elif row.weight=='PV Lexicographic':excess=max(excess,abs(p@E[R]-b).mean()-floor4(E[R],b,lo)[0]-ETA)
    elif row.weight=='Grid Lexicographic':excess=max(excess,z['train_event']-floor4(F[tr[R]],gb,lo)[0]-ETA)
    n+=1
 count+=n;tabs[name]=n
check('grid','weights',True);check('boundary','boundary_weights',False);check('repair','repair_weights',True)
assert worst<1e-10 and resid<1e-8 and excess<1e-8,(worst,resid,excess)
a=dict(checked_calibrations=count,by_table=tabs,max_metric_difference=worst,max_probability_residual=resid,max_event_tolerance_excess=excess);(OUT/'segan_s2_QA.json').write_text(json.dumps(a,indent=2));print(a)
