"""Exact one-swap repair frontier in the finite training archive (not global K-set optimization)."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import numpy as np,pandas as pd,time
from r3 import SRC,matrices,qp
from r2_experiments import DATA,OUT,train_test,baseline_supports,fixed_events
from fidelity import lp_floor,coverage,frequency

def run():
 rows=[];witness=[]
 for source in SRC:
  for fold in [0,1]:
   date,X,A,B,tr,te=train_test(source,fold);D,G,*_=matrices(A,B);E,F=fixed_events(A,B);b=E.mean(0);lo=1/len(A);patterns=(E@(2**np.arange(E.shape[1]))).astype(int);cache={}
   def fl(R):
    key=tuple(sorted(patterns[R]));
    if key not in cache:cache[key]=lp_floor(E[R],b,lo)[0]
    return cache[key]
   for k in [6,10]:
    sup=baseline_supports(source,fold,k,date,tr,D,E);sup.pop('Severity strata');base=coverage(D,sup['PAM'])
    for method,R in sup.items():
     floor=fl(R);actual=np.abs(frequency(D,R)@E[R]-b).mean();C=coverage(D,R);cands=[];start=time.perf_counter()
     for j in range(k):
      c=np.minimum(np.delete(D[:,R],j,1).min(1)[:,None],D).mean(0);c[R]=np.inf
      for pat in np.unique(patterns):
       ids=np.flatnonzero((patterns==pat)&np.isfinite(c));
       if not len(ids):continue
       i=ids[np.argmin(c[ids])];r=R.copy();r[j]=i;cands.append((fl(r),float(c[i]),j,int(i)))
     for tau in [.005,.01,.02,.04,.05]:
      decision='keep' if actual<=tau else 'reweight' if floor<=tau else 'change_support_or_tolerance'
      feasible=[z for z in cands if z[0]<=tau+1e-10];best=min(feasible,key=lambda z:z[1]) if feasible else None
      cap_ok=bool(best and best[1]<=1.05*base+1e-10)
      rows.append(dict(source=source,fold=fold,K=k,method=method,tau=tau,floor=floor,actual=actual,decision=decision,coverage_ratio=C/base,one_swap_exists=bool(best),one_swap_cap_ok=cap_ok,one_swap_ratio=best[1]/base if best else np.nan,one_swap_floor=best[0] if best else np.nan,candidate_signature_evals=len(cands),seconds=time.perf_counter()-start))
      if best:
       r=R.copy();r[best[2]]=best[3];val,p,_=lp_floor(E[r],b,lo);assert abs(val-best[0])<1e-8 and abs(coverage(D,r)-best[1])<1e-10
       for i,w in zip(r,p):witness.append(dict(source=source,fold=fold,K=k,method=method,tau=tau,date=str(date.iloc[tr[i]].date()),p=w))
    print(source,fold,k,'done',flush=True)
 pd.DataFrame(rows).to_csv(OUT/'r3_repair_frontier.csv',index=False);pd.DataFrame(witness).to_csv(OUT/'r3_repair_witnesses.csv',index=False)
if __name__=='__main__':run()
