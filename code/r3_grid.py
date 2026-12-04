"""Sensitivity and independent electrical metrics using existing stress-feeder cache."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import numpy as np,pandas as pd
from r3 import SRC,ETA,qp,matrices,testmmd
from r2_experiments import DATA,OUT,train_test,baseline_supports,fixed_events
from fidelity import lp_floor
from electrical_joint_calibration import signature,weighted_quantile

def run():
 rows=[];path=[];reps=[];pathreps=[]
 for source in SRC:
  with np.load(DATA/f'daily_{source}_stress.npz') as d:daily={k:d[k] for k in d.files}
  V=daily['v'][:,:,1:];SL=daily['slack'];rp=np.abs(np.diff(SL,axis=1)).max(1);rv=np.abs(np.diff(V,axis=1)).max((1,2));duration=(V>1.05).sum((1,2))/V.shape[2] # node-averaged hours per day
  uv=(V<.95).sum((1,2))/V.shape[2];voltage=V.reshape(len(V),-1)
  for fold in [0,1]:
   date,X,A,B,tr,te=train_test(source,fold);assert np.all(pd.to_datetime(daily['dates'])==date)
   D,G,kt,tt,Kern=matrices(A,B);E,_=fixed_events(A,B);lo=1/len(A)
   F,M=signature(daily,np.quantile(rp[tr],.9),np.quantile(rv[tr],.9));Ft=F[tr];b=Ft.mean(0);Z=(M[tr]-M[tr].mean(0))/np.maximum(M[tr].std(0),1e-8)
   for k in [6,10]:
    sup=baseline_supports(source,fold,k,date,tr,D,E)
    for method in ['PAM','CCS-multi']:
     R=sup[method];g=G[np.ix_(R,R)];S=Ft[R];d,pLP,_=lp_floor(S,b,lo);den=max(1e-4,pLP@g@pLP);H=Z[R]@Z[R].T/Z.shape[1];
     def record(label,p,delta,lam,pr,gap,ok):
      # Independent voltage severity: mean over nodes/time and node-wise exceedance duration; neither included in joint objective.
      vv=voltage[tr[R]];q=np.ones(len(te))/len(te)
      ref_v=np.quantile(voltage[te],.95);v95=weighted_quantile(vv.ravel(),np.repeat(p/vv.shape[1],vv.shape[1]),.95)
      for i,w in zip(R,p):reps.append(dict(source=source,fold=fold,K=k,method=method,weight=label,delta=delta,lam=lam,date=str(date.iloc[tr[i]].date()),p=w))
      rows.append(dict(source=source,fold=fold,K=k,method=method,weight=label,delta=delta,lam=lam,valid=ok,primal=pr,gap=gap,train_event=np.abs(p@S-b).mean(),test_event=np.abs(p@S-F[te].mean(0)).mean(),loss_mae=abs(p@M[tr[R],0]-M[te,0].mean()),ramp95_mae=abs(weighted_quantile(M[tr[R],1],p,.95)-np.quantile(M[te,1],.95)),test_mmd=testmmd(Kern,kt,tt,R,p),v95_mae=abs(v95-ref_v),overvoltage_duration_mae=abs(p@duration[tr[R]]-duration[te].mean()),undervoltage_duration_mae=abs(p@uv[tr[R]]-uv[te].mean())))
     pM,pr,gap,ok=qp(g,lo);record('MMD',pM,np.nan,np.nan,pr,gap,ok);record('eventLP',pLP,0,0,0,0,True)
     for delta in [ETA,.01,.02,.04]:
      for lam in [0,.25,1.]:
       p,pr,gap,ok=qp(g/den+lam*H,lo,S,b,d+delta,pLP);record('joint',p,delta,lam,pr,gap,ok)
     # Compare interpolation to constrained MMD at exactly the same event tolerance on PV events.
     b0=E.mean(0);se=E[R];d0,lp,_=lp_floor(se,b0,lo);freq=np.bincount(D[:,R].argmin(1),minlength=k)/len(D)
     for alpha in [.25,.5,.75]:
      pi=(1-alpha)*freq+alpha*lp;tau=np.abs(pi@se-b0).mean();p,pr,gap,ok=qp(g,lo,se,b0,tau+ETA,lp)
      for i,wi,wo in zip(R,pi,p):pathreps.append(dict(source=source,fold=fold,K=k,method=method,alpha=alpha,date=str(date.iloc[tr[i]].date()),p_interp=wi,p_constrained=wo))
      path.append(dict(source=source,fold=fold,K=k,method=method,alpha=alpha,tau=tau,interp_train_mmd=pi@g@pi,optimal_train_mmd=p@g@p,interp_test_mmd=testmmd(Kern,kt,tt,R,pi),optimal_test_mmd=testmmd(Kern,kt,tt,R,p),valid=ok,gap=gap,primal=pr))
   print(source,fold,'done',flush=True)
 pd.DataFrame(rows).to_csv(OUT/'r3_grid_sensitivity.csv',index=False);pd.DataFrame(path).to_csv(OUT/'r3_interpolation_comparison.csv',index=False);pd.DataFrame(reps).to_csv(OUT/'r3_grid_representatives.csv',index=False);pd.DataFrame(pathreps).to_csv(OUT/'r3_interpolation_representatives.csv',index=False)
if __name__=='__main__':run()
