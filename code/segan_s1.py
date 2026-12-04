"""Frozen support comparison using five cached AC cases; all fits training-only."""
from r4 import *
from r2_experiments import support_frequency
CASES=['base','stress','mapping_only','load_only','sensitivity']; BETAS=np.arange(1,20)/20; CRIT=[0,2]; TOL=.02; DELTA=.02

def critical(G,S,b,lo,tau):
 k,L=S.shape;A,r=epigraph(S,b,tau);C=S[:,CRIT].T;bc=b[CRIT];A=np.vstack([A,np.c_[C,np.zeros((len(C),L))],np.c_[-C,np.zeros((len(C),L))]]);r=np.r_[r,bc+TOL,-bc+TOL];eq=np.r_[np.ones(k),np.zeros(L)];bounds=[(lo,1)]*k+[(0,None)]*L
 f=linprog(np.zeros(k+L),A_ub=A,b_ub=r,A_eq=eq[None],b_eq=[1],bounds=bounds,method='highs',options=OPT)
 if f.status==2:return None,None,None,f.status
 assert f.success,f.message
 H=G/max(np.linalg.norm(G,2),1e-4);cons=[{'type':'eq','fun':lambda x:eq@x-1,'jac':lambda x:eq},{'type':'ineq','fun':lambda x:r-A@x,'jac':lambda x:-A}]
 sol=minimize(lambda x:x[:k]@H@x[:k],f.x,jac=lambda x:np.r_[2*H@x[:k],np.zeros(L)],method='SLSQP',constraints=cons,bounds=bounds,options={'ftol':1e-14,'maxiter':1500});p=sol.x[:k];x=np.r_[p,np.abs(p@S-b)];res=max(abs(p.sum()-1),max(0,lo-p.min()),max(0,(A@x-r).max()));grad=np.r_[2*G@p,np.zeros(L)];oracle=linprog(grad,A_ub=A,b_ub=r,A_eq=eq[None],b_eq=[1],bounds=bounds,method='highs',options=OPT);assert oracle.success
 gap=max(0.,grad@x-oracle.fun);assert res<1e-8 and gap<3e-6,(res,gap,sol.message);return p,res,gap,0

def main():
 rows=[];weights=[];checks=[];thresholds=[]
 for source in SRC:
  for case in CASES:
   with np.load(DATA/f'daily_{source}_{case}.npz') as zz:daily={k:zz[k] for k in zz.files}
   V=daily['v'][:,:,1:];SL=daily['slack'];rp=np.abs(np.diff(SL,axis=1)).max(1);rv=np.abs(np.diff(V,axis=1)).max((1,2));dur=(V>1.05).sum((1,2))/V.shape[2];vv=V.reshape(len(V),-1)
   for fold in [0,1]:
    date,X,A,B,tr,te=train_test(source,fold);assert np.all(pd.to_datetime(daily['dates'])==date)
    D,G,kt,tt,Kern=matrices(A,B);E,_=fixed_events(A,B);b=E.mean(0);lo=1/len(A);F,M=signature(daily,np.quantile(rp[tr],.9),np.quantile(rv[tr],.9));gb=F[tr].mean(0);bt=F[te].mean(0);refv=quant(vv[te],np.ones(vv[te].size));refr=quant(rp[te],np.ones(len(te)))
    for k in [6,10]:
     sup=baseline_supports(source,fold,k,date,tr,D,E)
     for method in ['PAM','CCS-multi']:
      R=sup[method];g=G[np.ix_(R,R)];S=F[tr[R]];d,pg=floor4(S,gb,lo);dp,pv=floor4(E[R],b,lo);pm,_,_=q4(g,lo);pl,_,_=q4(g,lo,E[R],b,dp+ETA,pv);pgl,_,_=q4(g,lo,S,gb,d+ETA,pg);pa,_,_=q4(g,lo,S,gb,d+DELTA,pg);pc,res,gap,status=critical(g,S,gb,lo,d+DELTA)
      key=dict(source=source,case=case,fold=fold,K=k,method=method);checks.append(dict(**key,critical_feasible=status==0,lp_status=status,train_floor=d,train_critical_max_avg=np.abs(pa@S-gb)[CRIT].max(),train_critical_max_protected=None if pc is None else np.abs(pc@S-gb)[CRIT].max(),res=res,gap=gap))
      allp=[('Frequency',support_frequency(D,R)),('Free MMD',pm),('PV Event-LP',pv),('PV Lexicographic',pl),('Grid Event-LP',pg),('Grid Lexicographic',pgl),('Grid average tolerance',pa)]
      if pc is not None:allp.append(('Grid critical tolerance',pc))
      for label,p in allp:
       assert abs(p.sum()-1)<1e-8 and p.min()>=lo-1e-8,(label,p.min(),lo)
       pred=p@S;err=np.abs(pred-bt);fp=((pred[0]<=BETAS+1e-12)&(bt[0]>BETAS+1e-12));fa=((pred[0]>BETAS+1e-12)&(bt[0]<=BETAS+1e-12))
       rows.append(dict(**key,weight=label,train_grid_mae=np.abs(pred-gb).mean(),test_event=err.mean(),critical_mae=err[CRIT].mean(),critical_max=err[CRIT].max(),train_mmd=p@g@p,test_mmd=testmmd(Kern,kt,tt,R,p),loss_mae=abs(p@M[tr[R],0]-M[te,0].mean()),ramp95_mae=abs(quant(rp[tr[R]],p)-refr),v95_mae=abs(quant(vv[tr[R]],np.repeat(p/vv.shape[1],vv.shape[1]))-refv),duration_mae=abs(p@dur[tr[R]]-dur[te].mean()),overvoltage_ref=bt[0],overvoltage_pred=pred[0],reverse_ref=bt[2],reverse_pred=pred[2],false_pass=fp.sum(),false_alarm=fa.sum(),unsafe=(bt[0]>BETAS+1e-12).sum(),safe=(bt[0]<=BETAS+1e-12).sum(),critical_feasible=status==0,**{f'event_{i}':x for i,x in enumerate(err)}))
       for i,w in zip(R,p):weights.append(dict(**key,weight=label,date=str(date.iloc[tr[i]].date()),p=w))
       for beta,x,y in zip(BETAS,fp,fa):thresholds.append(dict(**key,weight=label,beta=beta,reference=bt[0],estimated=pred[0],false_pass=int(x),false_alarm=int(y)))
   print(source,case,'done',flush=True)
 for name,data in [('grid',rows),('weights',weights),('critical',checks),('risk_scan',thresholds)]:pd.DataFrame(data).to_csv(OUT/f'segan_s1_{name}.csv',index=False)
 a=pd.DataFrame(rows);metrics=['test_event','critical_mae','critical_max','loss_mae','ramp95_mae','v95_mae','duration_mae','test_mmd','train_mmd','false_pass','false_alarm','unsafe','safe'];a.groupby('weight')[metrics].mean().to_csv(OUT/'segan_s1_summary.csv');a.groupby(['method','weight'])[metrics].mean().to_csv(OUT/'segan_s1_by_method.csv');a.groupby(['case','weight'])[metrics].mean().to_csv(OUT/'segan_s1_by_case.csv');a[a.critical_feasible].groupby('weight')[metrics].mean().to_csv(OUT/'segan_s1_matched_critical.csv');print(a.groupby('weight')[metrics].mean().to_string());print(pd.DataFrame(checks).critical_feasible.value_counts());print(a[a.critical_feasible].groupby('weight')[metrics].mean().to_string())
if __name__=='__main__':main()
