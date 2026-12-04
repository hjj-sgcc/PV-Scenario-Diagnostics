"""R3 train-only experiment. Retain every configuration and solver certificate."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import time,itertools
import numpy as np,pandas as pd
from scipy.spatial.distance import cdist
from scipy.optimize import linprog,minimize
from fidelity import pam,coverage,frequency,lp_floor
from r2_experiments import DATA,OUT,train_test,fixed_events,baseline_supports
from m8 import features,run_swap
SRC=['GEFCom2014','Romania','Yulara']; ETA=1e-8

def epigraph(E,b,tau):
 k,l=E.shape;I=np.eye(l)
 return np.vstack([np.block([[E.T,-I],[-E.T,-I]]),np.r_[np.zeros(k),np.ones(l)][None]]),np.r_[b,-b,l*tau]

def qp(G,lo,E=None,b=None,tau=None,lp=None):
 k=len(G);l=0 if E is None else len(b);G=(G+G.T)/2
 if E is None:A=np.empty((0,k));rhs=np.empty(0);x=np.ones(k)/k
 else:A,rhs=epigraph(E,b,tau);x=np.r_[lp,np.abs(lp@E-b)]
 eq=np.r_[np.ones(k),np.zeros(l)];bounds=[(lo,1)]*k+[(0,None)]*l
 fun=lambda x:float(x[:k]@G@x[:k]);jac=lambda x:np.r_[2*G@x[:k],np.zeros(l)]
 cons=[{'type':'eq','fun':lambda x:eq@x-1,'jac':lambda x:eq}]
 if len(rhs):cons+=[{'type':'ineq','fun':lambda x:rhs-A@x,'jac':lambda x:-A}]
 sol=minimize(fun,x,jac=jac,method='SLSQP',bounds=bounds,constraints=cons,options={'maxiter':600,'ftol':1e-12})
 p=sol.x[:k];x=np.r_[p,np.abs(p@E-b)] if E is not None else p
 primal=max(abs(p.sum()-1),max(0,lo-p.min()),max(0,(A@x-rhs).max()) if len(rhs) else 0)
 orc=linprog(jac(x),A_ub=A if len(rhs) else None,b_ub=rhs if len(rhs) else None,A_eq=eq[None],b_eq=[1],bounds=bounds,method='highs')
 gap=max(0.,float(jac(x)@x-orc.fun)) if orc.success else np.inf
 return p,primal,gap,primal<1e-7 and gap<3e-6

def matrices(A,B):
 d=cdist(A,A,'sqeuclidean');z=d[np.triu_indices(len(A),1)];h=max(np.median(z[z>1e-12]),1e-12);K=np.exp(-d/h);mu=K.mean(0);G=K-mu[:,None]-mu[None,:]+K.mean();kt=np.exp(-cdist(B,A,'sqeuclidean')/h).mean(0);tt=np.exp(-cdist(B,B,'sqeuclidean')/h).mean();return d/A.shape[1],G,kt,tt,K

def testmmd(K,kt,tt,R,p):return float(tt-2*kt[R]@p+p@K[np.ix_(R,R)]@p)

def joint_events(A,B,active_only=True):
 a=A.reshape(len(A),-1,24);b=B.reshape(len(B),-1,24);V=a.shape[1]
 def raw(v):
  en=v.mean(2);r=np.diff(v,axis=2);return -en,en,r.max(2),(-r).max(2),r
 x=raw(a);y=raw(b);q=[np.quantile(z,.90,axis=0) for z in x[:4]]
 def calc(z):
  m=[v>t for v,t in zip(z[:4],q)];r=z[4];J=[];names=[]
  for i,j in itertools.combinations(range(V),2):
   J.extend([m[0][:,i]&m[0][:,j],m[0][:,i]&m[1][:,j],m[1][:,i]&m[0][:,j],((r[:,i,:]>q[2][i])&(r[:,j,:]>q[2][j])).any(1),((-r[:,i,:]>q[3][i])&(-r[:,j,:]>q[3][j])).any(1)])
   names.extend([f'{i}-{j}:{s}' for s in ['low-low','low-high','high-low','simultaneous-up','simultaneous-down']])
  return np.column_stack(m).astype(float),np.column_stack(J).astype(float),names
 M,J,names=calc(x);N,L,_=calc(y);good=(J.mean(0)>0) if active_only else np.ones(J.shape[1],dtype=bool)
 return M,N,J[:,good],L[:,good],np.array(names)[good]

def joint_floor(M,J,b,c,lo,tau):
 k,l=M.shape;j=J.shape[1];I=np.eye(l);Q=np.eye(j)
 mat=np.vstack([np.c_[M.T,-I,np.zeros((l,j))],np.c_[-M.T,-I,np.zeros((l,j))],np.r_[np.zeros(k),np.ones(l),np.zeros(j)][None],np.c_[J.T,np.zeros((j,l)),-Q],np.c_[-J.T,np.zeros((j,l)),-Q]])
 rhs=np.r_[b,-b,tau*l,c,-c];res=linprog(np.r_[np.zeros(k+l),np.ones(j)/j],A_ub=mat,b_ub=rhs,A_eq=np.r_[np.ones(k),np.zeros(l+j)][None],b_eq=[1],bounds=[(lo,1)]*k+[(0,None)]*(l+j),method='highs')
 if not res.success:raise RuntimeError(res.message)
 p=res.x[:k];assert np.abs(p@M-b).mean()<=tau+1e-7 and abs(np.abs(p@J-c).mean()-res.fun)<1e-7
 return float(res.fun),p

def candidates(D,R,cap):
 for j in range(len(R)):
  c=np.minimum(np.delete(D[:,R],j,1).min(1)[:,None],D).mean(0);c[R]=np.inf
  yield j,c,np.flatnonzero(c<=cap+1e-12)

def search(D,E,R0,cap,mode,seed,ref_budget=None):
 n=len(D);b=E.mean(0);lo=1/n;R=R0.copy();rng=np.random.default_rng(seed);patterns=(E@(2**np.arange(E.shape[1]))).astype(int);cache={};calls=0;evals=[];t=time.perf_counter()
 shell=np.c_[E[:,:5],E[:,5:]-E[:,:5]];active=shell.mean(0)>0
 def score(r):
  nonlocal calls
  if mode=='LexShell':return int((active&(~shell[r].any(0))).sum())
  key=tuple(sorted(patterns[r]))
  if key not in cache:cache[key]=lp_floor(E[r],b,lo)[0];calls+=1
  return cache[key]
 cur=score(R)
 for it in range(12 if ref_budget is None else len(ref_budget)):
  pool=[]
  for j,c,ix in candidates(D,R,cap):
   if mode=='Random best-of-B':pool.extend((j,int(i),float(c[i])) for i in ix)
   else:
    for pat in np.unique(patterns[ix]):
     z=ix[patterns[ix]==pat];i=int(z[np.argmin(c[z])]);pool.append((j,i,float(c[i])))
  if mode=='Random best-of-B':
   if not pool:evals.append(0);break
   inds=rng.choice(len(pool),size=ref_budget[it],replace=len(pool)<ref_budget[it]);pool=[pool[z] for z in inds]
  evals.append(len(pool));best=None;key=(round(cur,12),np.inf)
  for j,i,c in pool:
   r=R.copy();r[j]=i;v=score(r);ck=(round(v,12),c)
   if v<cur-1e-10 and ck<key:best=(r,v);key=ck
  if best is None:
   if mode=='Random best-of-B':continue
   break
  R,cur=best
 return R,dict(evals=sum(evals),sweep_counts=evals,lp_calls=calls,seconds=time.perf_counter()-t)

def run():
 rows=[];weights=[];jrows=[];jointdef=[];searchlog=[];tols=[];allreps=[];jointreps=[]
 for source in SRC:
  for fold in [0,1,'chron']:
   if fold=='chron':
    df=pd.read_csv(DATA/f'{source}.csv');dc=next(c for c in ['date','solar_day','date_utc'] if c in df);df=df.sort_values(dc).reset_index(drop=True);date=pd.to_datetime(df[dc]);X=df.select_dtypes('number').to_numpy(float);n=int(.7*len(X));A,B=X[:n],X[n:];tr=np.arange(n);te=np.arange(n,len(X))
   else:date,X,A,B,tr,te=train_test(source,fold)
   n=len(A);lo=1/n;E,F=fixed_events(A,B);b=E.mean(0);bt=F.mean(0);D,G,kt,tt,Kern=matrices(A,B);M,N,J,L,names=joint_events(A,B);m=M.mean(0);c=J.mean(0)
   for name,trp,tep in zip(names,J.mean(0),L.mean(0)):jointdef.append(dict(source=source,fold=fold,event=name,train=trp,test=tep))
   for k in [6,10]:
    if fold=='chron':
     R0=pam(D,A,k,49);freq=frequency(D,R0);base=coverage(D,R0);cap=1.05*base
     blocks,*_=features(A,B);kernels=[G]+[x@x.T/max(x.shape[1],1) for x,_ in blocks.values()];H=sum(g/max(float(freq@g[np.ix_(R0,R0)]@freq),.002) for g in kernels)/len(kernels)
     t=time.perf_counter();Rc,_,trace,stop=run_swap(D,H,R0,freq,cap);searchlog.append(dict(source=source,fold=fold,K=k,method='CCS-multi',seconds=time.perf_counter()-t,accepted=len(trace)-1,stop=stop))
     Rs,si=search(D,E,R0,cap,'LexShell',0);Rn,ni=search(D,E,R0,cap,'M9Nested',0)
     supports={'PAM':R0,'CCS-multi':Rc,'LexShell':Rs,'M9Nested':Rn}
     for method,info in [('LexShell',si),('M9Nested',ni)]:searchlog.append(dict(source=source,fold=fold,K=k,method=method,**info))
     for rep in range(3):
      rr,ri=search(D,E,R0,cap,'Random best-of-B',20261201+rep,ni['sweep_counts']);supports[f'Random best-of-B {rep}']=rr;searchlog.append(dict(source=source,fold=fold,K=k,method=f'Random best-of-B {rep}',**ri))
    else:
     supports=baseline_supports(source,fold,k,date,tr,D,E);supports.pop('Severity strata');base=coverage(D,supports['PAM']);cap=1.05*base
    for method,R in supports.items():
     assert len(set(R))==k and coverage(D,R)<=cap+1e-8
     S=E[R];d,pLP,_=lp_floor(S,b,lo);g=G[np.ix_(R,R)];pM,pr,gap,ok=qp(g,lo);pL,pr2,gap2,ok2=qp(g,lo,S,b,d+ETA,pLP)
     if not ok or not ok2:print('QP FLAG',source,fold,k,method,pr,gap,pr2,gap2,flush=True)
     p0=frequency(D,R);fm=float(pM@g@pM);fl=float(pL@g@pL);fp=float(pLP@g@pLP)
     rows.append(dict(source=source,fold=fold,K=k,method=method,n_train=n,n_test=len(B),floor=d,coverage=coverage(D,R),coverage_ratio=coverage(D,R)/base,test_coverage=cdist(B,A[R],'sqeuclidean').min(1).mean()/A.shape[1],mmd_free=fm,mmd_lex=fl,mmd_lp=fp,intrinsic=fl-fm,choice=fp-fl,free_gap=gap,lex_gap=gap2,free_primal=pr,lex_primal=pr2,valid=bool(ok and ok2)))
     for lab,p,valid in [('freq',p0,True),('LP',pLP,True),('MMD',pM,ok),('lex',pL,ok2)]:
      weights.append(dict(source=source,fold=fold,K=k,method=method,weight=lab,valid=valid,train_event=np.abs(p@S-b).mean(),test_event=np.abs(p@S-bt).mean(),train_mmd=float(p@g@p),test_mmd=testmmd(Kern,kt,tt,R,p),effective_K=1/(p@p),test_site_marginal=np.abs(p@M[R]-N.mean(0)).mean(),test_joint=np.abs(p@J[R]-L.mean(0)).mean()))
      for idx,w in zip(R,p):allreps.append(dict(source=source,fold=fold,K=k,method=method,weight=lab,date=str(date.iloc[tr[idx]].date()),p=w))
     dm,pm,_=lp_floor(M[R],m,lo);dj,pj,_=lp_floor(J[R],c,lo)
     for eta in [ETA,.005,.02]:
      jf,pj2=joint_floor(M[R],J[R],m,c,lo,dm+eta)
      for idx,ww in zip(R,pj2):jointreps.append(dict(source=source,fold=fold,K=k,method=method,eta=eta,date=str(date.iloc[tr[idx]].date()),p=ww))
      jrows.append(dict(source=source,fold=fold,K=k,method=method,site_marginal_dim=len(m),joint_dim=len(c),marginal_floor=dm,joint_free_floor=dj,eta=eta,joint_cond_floor=jf,extra=jf-dj,train_joint=np.abs(pj2@J[R]-c).mean(),test_joint=np.abs(pj2@J[R]-L.mean(0)).mean()))
     if fold!='chron' and method in ['PAM','CCS-multi']:
      for tau in [.005,.01,.02,.05]:
       a=np.abs(p0@S-b).mean();tols.append(dict(source=source,fold=fold,K=k,method=method,tau=tau,floor=d,actual=a,decision='keep' if a<=tau else 'reweight' if d<=tau else 'change_support_or_tolerance'))
    print(source,fold,k,'done',flush=True)
    for name,data in [('decomposition',rows),('weights',weights),('joint',jrows),('joint_definitions',jointdef),('search',searchlog),('tolerance',tols),('representatives',allreps),('joint_representatives',jointreps)]:pd.DataFrame(data).to_csv(OUT/f'r3_{name}.csv',index=False)
if __name__=='__main__':run()
