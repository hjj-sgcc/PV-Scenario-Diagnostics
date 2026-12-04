"""Independent checks of serialized R3 results and date/weight records."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np,pandas as pd,json
from pathlib import Path
from r3 import SRC,matrices,joint_events
from r2_experiments import DATA,OUT,train_test,fixed_events
from fidelity import lp_floor
r=pd.read_csv(OUT/'r3_decomposition.csv');w=pd.read_csv(OUT/'r3_weights.csv');j=pd.read_csv(OUT/'r3_joint.csv');e=pd.read_csv(OUT/'r3_grid_sensitivity.csv');a=pd.read_csv(OUT/'r3_interpolation_comparison.csv');t=pd.read_csv(OUT/'r3_repair_frontier.csv');rep=pd.read_csv(OUT/'r3_representatives.csv');jr=pd.read_csv(OUT/'r3_joint_representatives.csv');gr=pd.read_csv(OUT/'r3_grid_representatives.csv');rr=pd.read_csv(OUT/'r3_repair_witnesses.csv');s=pd.read_csv(OUT/'r3_search.csv')
assert len(r)==90 and len(w)==360 and len(j)==270 and len(e)==336 and len(a)==72 and len(t)==240
assert r.valid.all() and w.valid.all() and e.valid.all() and a.valid.all()
assert (r.coverage_ratio<=1.05+1e-8).all()
assert (r.intrinsic>=-1e-7).all() and (r.choice>=-1e-7).all()
assert (j.extra>=-1e-7).all()
assert (a.optimal_train_mmd<=a.interp_train_mmd+3e-6).all()
maxerr=0.;maxp=0.;maxj=0.;checked=0
for source in SRC:
 for fold in ['0','1','chron']:
  if fold=='chron':
   df=pd.read_csv(DATA/f'{source}.csv');dc=next(c for c in ['date','solar_day','date_utc'] if c in df);df=df.sort_values(dc).reset_index(drop=True);dates=pd.to_datetime(df[dc]);X=df.select_dtypes('number').to_numpy(float);n=int(.7*len(X));A,B=X[:n],X[n:];tr=np.arange(n)
  else:dates,X,A,B,tr,_=train_test(source,int(fold))
  n=len(A);E,F=fixed_events(A,B);b=E.mean(0);M,N,J,L,_=joint_events(A,B);lookup={str(dates.iloc[i].date()):z for z,i in enumerate(tr)}
  # No test dates can occur in any serialized fitted weights.
  for df0,keys in [(rep,['K','method','weight']),(jr,['K','method','eta']),(gr,['K','method','weight','delta','lam']),(rr,['K','method','tau'])]:
   sub=df0[(df0.source==source)&(df0.fold.astype(str)==fold)]
   for key,df1 in sub.groupby(keys,dropna=False):
    ix=[lookup[d] for d in df1.date];p=df1.p.to_numpy();assert len(set(ix))==len(p)==int(key[0]);assert p.min()>=1/n-1e-7;maxp=max(maxp,abs(p.sum()-1));checked+=1
  for key,x in rep[(rep.source==source)&(rep.fold.astype(str)==fold)].groupby(['K','method','weight']):
   ids=[lookup[d] for d in x.date];p=x.p.to_numpy();v=w[(w.source==source)&(w.fold.astype(str)==fold)&(w.K==key[0])&(w.method==key[1])&(w.weight==key[2])].iloc[0];maxerr=max(maxerr,abs(np.abs(p@E[ids]-b).mean()-v.train_event),abs(np.abs(p@E[ids]-F.mean(0)).mean()-v.test_event))
  for key,x in jr[(jr.source==source)&(jr.fold.astype(str)==fold)].groupby(['K','method','eta']):
   ids=[lookup[d] for d in x.date];p=x.p.to_numpy();v=j[(j.source==source)&(j.fold.astype(str)==fold)&(j.K==key[0])&(j.method==key[1])&(j.eta==key[2])].iloc[0];assert np.abs(p@M[ids]-M.mean(0)).mean()<=v.marginal_floor+v.eta+1e-7;maxj=max(maxj,abs(np.abs(p@J[ids]-J.mean(0)).mean()-v.joint_cond_floor))
assert maxerr<1e-7 and maxj<1e-7 and maxp<1e-7
for (source,k),q in s.groupby(['source','K']):
 v=q[q.method=='M9Nested'].evals.iloc[0];assert (q[q.method.str.startswith('Random')].evals==v).all()
q=r[r.fold!='chron'];report={'supports':len(r),'pv_weight_evaluations':len(w),'joint_lp_evaluations':len(j),'grid_calibrations':len(e),'matched_interpolation_comparisons':len(a),'repair_decisions':len(t),'verified_saved_weight_groups':checked,'max_weight_sum_error':maxp,'max_pv_mae_reconstruction_error':maxerr,'max_joint_mae_reconstruction_error':maxj,'max_lex_qp_gap':float(r.lex_gap.max()),'max_grid_qp_gap':float(e.gap.max()),'choice_share_frozen':float(q.choice.sum()/(q.choice+q.intrinsic).sum()),'joint_extra_positive_frozen':int(((j.fold!='chron')&(j.eta==1e-8)&(j.extra>1e-6)).sum())}
(OUT/'r3_QA.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
