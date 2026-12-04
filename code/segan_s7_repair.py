from segan_s3 import *
def feasible_tol(S,b,lo,tau,eps):
 k,L=S.shape;A,r=epigraph(S,b,tau);C=S[:,CRIT].T;bc=b[CRIT];A=np.vstack([A,np.c_[C,np.zeros((len(C),L))],np.c_[-C,np.zeros((len(C),L))]]);r=np.r_[r,bc+eps,-bc+eps];z=linprog(np.zeros(k+L),A_ub=A,b_ub=r,A_eq=np.r_[np.ones(k),np.zeros(L)][None],b_eq=[1],bounds=[(lo,1)]*k+[(0,None)]*L,method='highs',options=OPT);assert z.status in [0,2];return z.status==0
reps=pd.read_csv(OUT/'segan_s2_repair.csv');ws=pd.read_csv(OUT/'segan_s3_repair_control_weights.csv');rows=[];neww=[];epsrows=[]
for row in reps.itertuples(index=False):
 key={k:getattr(row,k) for k in KEY};c=context(row.source,row.fold,row.case);D,G,F,gb,bt,lo,lookup,tr,te,M,rp,Kern,kt,tt,date,A,B=[c[n] for n in ['D','G','F','gb','bt','lo','lookup','tr','te','M','rp','Kern','kt','tt','date','A','B']];g=ws
 for k,v in key.items():g=g[g[k]==v]
 def evaluate(label,R,p):
  z=abs(p@F[tr[R]]-bt);a=abs(p@F[tr[R]]-gb);cov=D[:,R].min(1).mean();tc=cdist(B,A[R],'sqeuclidean').min(1).mean()/A.shape[1];rows.append(dict(**key,within_cap=row.within_cap,strategy=label,train_critical=a[CRIT].max(),test_critical=z[CRIT].max(),test_event=z.mean(),train_mean=a.mean(),test_coverage=tc,train_coverage=cov,ratio=cov/(row.before_coverage/row.old_ratio),loss_mae=abs(p@M[tr[R],0]-M[te,0].mean()),ramp_mae=abs(quant(rp[tr[R]],p)-quant(rp[te],np.ones(len(te)))),test_mmd=testmmd(Kern,kt,tt,R,p),ramp_pred=quant(rp[tr[R]],p),ramp_ref=quant(rp[te],np.ones(len(te)))))
 for label,v in g.groupby('weight'):
  R=np.array([lookup[i] for i in v.date]);evaluate(label,R,v.p.to_numpy())
 v=g[g.weight=='Original / mean'];R=np.array([lookup[i] for i in v.date]);S=F[tr[R]];pats=(F[tr]@(2**np.arange(5))).astype(int);cov=np.minimum(D[:,R].min(1)[:,None],D).mean(0);cov[R]=np.inf;best=None
 for pat in np.unique(pats):
  ids=np.flatnonzero((pats==pat)&np.isfinite(cov));
  if not len(ids):continue
  i=ids[np.argmin(cov[ids])];Q=np.r_[R,i]
  if feasible(F[tr[Q]],gb,lo,row.tau) and (best is None or (cov[i],i)<best):best=(cov[i],i)
 if best is not None:
  Q=np.r_[R,best[1]];p,res,gap,status=critical(G[np.ix_(Q,Q)],F[tr[Q]],gb,lo,row.tau);assert status==0;evaluate('Add one / critical',Q,p);neww.extend(dict(**key,date=str(date.iloc[tr[i]].date()),p=v,gap=gap) for i,v in zip(Q,p))
 for ep in [.01,.02,.03,.04]:epsrows.append(dict(**key,epsilon=ep,original_feasible=feasible_tol(S,gb,lo,row.tau,ep)))
 print('repair done',key,'add',best is not None,flush=True)
for name,r in [('repair',rows),('addition_weights',neww),('critical_tol',epsrows)]:pd.DataFrame(r).to_csv(OUT/f'segan_s7_{name}.csv',index=False)
