from segan_s1 import *
from ac33 import LOAD,BASE,PROFILE,solve,independent
PANEL=pd.read_csv(OUT/'r3_representatives.csv',dtype={'fold':str}); FAIL=pd.read_csv(OUT/'segan_s1_critical.csv');FAIL=FAIL[~FAIL.critical_feasible]
NEW=[f'rho_{x:.1f}' for x in [.8,1.,1.2,1.4,1.6]]+['rho_1.2_variable']; rows=[];weights=[];rep=[];rw=[];structure=[];assoc=[];checks=[];threshold=[]
def cache(source,date,X,case):
 path=DATA/f'daily_{source}_{case}.npz'
 if case not in NEW:
  with np.load(path) as z:return dict(z)
 n=len(X);v=X.shape[1]//24;rho=float(case.split('_')[1]);buses={2:[18,33],3:[14,25,33],5:[6,14,18,25,33]}[v]; mult=np.where(date.dt.dayofweek.to_numpy()<5,1.04,.90)*(1+.08*np.cos(2*np.pi*(date.dt.dayofyear.to_numpy()-15)/365.25)) if case.endswith('variable') else np.ones(n)
 S=mult[:,None,None]*PROFILE[None,:,None]*((LOAD[:,0]+1j*LOAD[:,1])/BASE)[None,None,:]
 for j,b in enumerate(buses):S[:,:,b-1]-=X.reshape(n,v,24)[:,j]*LOAD[:,0].sum()*rho/(v*BASE)
 flat=S.reshape(-1,33);V,l,s,ok,mm=solve(flat);assert ok.all();ind=max(independent(flat[i],V[i]) for i in np.random.default_rng(4101).choice(len(flat),8,replace=False));assert ind<1e-7
 d=dict(v=abs(V).reshape(n,24,33),loss=l.reshape(n,24),slack=s.reshape(n,24),dates=date.astype(str).to_numpy(dtype=str));np.savez_compressed(path,**d);checks.append(dict(source=source,case=case,solves=len(flat),failed=int((~ok).sum()),max_mismatch=mm.max(),independent_delta=ind));return d
def feasible(S,b,lo,tau):
 k,L=S.shape;A,r=epigraph(S,b,tau);C=S[:,CRIT].T;bc=b[CRIT];A=np.vstack([A,np.c_[C,np.zeros((len(C),L))],np.c_[-C,np.zeros((len(C),L))]]);r=np.r_[r,bc+TOL,-bc+TOL];z=linprog(np.zeros(k+L),A_ub=A,b_ub=r,A_eq=np.r_[np.ones(k),np.zeros(L)][None],b_eq=[1],bounds=[(lo,1)]*k+[(0,None)]*L,method='highs',options=OPT);assert z.status in [0,2];return z.status==0
def main():
 for source in SRC:
  date,X,*_=train_test(source,0);ds={c:cache(source,date,X,c) for c in CASES+NEW}
  for fold in ['0','1','chron']:
   if fold=='chron':tr=np.arange(int(.7*len(X)));te=np.arange(len(tr),len(X));A=X[tr];B=X[te];assert date.is_monotonic_increasing
   else:date,X,A,B,tr,te=train_test(source,int(fold))
   D,G,kt,tt,Kern=matrices(A,B);E,_=fixed_events(A,B);b=E.mean(0);lo=1/len(A);M0,N0,J,L,names=events6(A,B);hi=np.array(['high-high' in x for x in names]);rj=np.array(['simultaneous' in x for x in names]);lookup={str(date.iloc[i].date()):j for j,i in enumerate(tr)}
   for k in [6,10]:
    if fold=='chron':
     s=PANEL[(PANEL.source==source)&(PANEL.fold==fold)&(PANEL.K==k)&(PANEL.weight=='freq')];sup={m:np.array([lookup[x] for x in s[s.method==m].date]) for m in ['PAM','CCS-multi']}
    else:sup=baseline_supports(source,int(fold),k,date,tr,D,E)
    base=D[:,sup['PAM']].min(1).mean()
    for method in ['PAM','CCS-multi','LexShell','M9Nested'] if fold!='chron' else ['PAM','CCS-multi']:
     R=sup[method];assert len(R)==k and len(set(R))==k
     if fold!='chron':
      rank=np.linalg.matrix_rank(np.vstack([np.ones(k),E[R].T]));structure.append(dict(source=source,fold=fold,K=k,method=method,duplicate_days=k-len(np.unique(E[R],axis=0)),rank=rank,nullity=k-rank))
     if method not in ['PAM','CCS-multi']:continue
     g=G[np.ix_(R,R)];dp,pv=floor4(E[R],b,lo);pm,_,_=q4(g,lo);pl,_,_=q4(g,lo,E[R],b,dp+ETA,pv);dm,_=floor4(M0[R],M0.mean(0),lo);dj,_=floor4(J[R],J.mean(0),lo);jj,_=joint4(M0[R],J[R],M0.mean(0),J.mean(0),lo,dm+ETA)
     for case,daily in ds.items():
      if fold=='chron' and case in NEW:continue
      assert np.all(pd.to_datetime(daily['dates'])==date);V=daily['v'][:,:,1:];rp=np.abs(np.diff(daily['slack'],axis=1)).max(1);rv=np.abs(np.diff(V,axis=1)).max((1,2));F,M=signature(daily,np.quantile(rp[tr],.9),np.quantile(rv[tr],.9));gb=F[tr].mean(0);bt=F[te].mean(0);S=F[tr[R]];dg,pg=floor4(S,gb,lo);pgl,_,_=q4(g,lo,S,gb,dg+ETA,pg);key=dict(source=source,fold=fold,K=k,method=method,case=case)
      def met(rr,p):
       pred=p@F[tr[rr]];err=abs(pred-bt);return dict(train_event=abs(pred-gb).mean(),train_critical=abs(pred-gb)[CRIT].max(),test_event=err.mean(),test_critical=err[CRIT].max(),over_error=err[0],reverse_error=err[2],over_ref=bt[0],over_pred=pred[0],over_train=gb[0],loss_mae=abs(p@M[tr[rr],0]-M[te,0].mean()),ramp95_mae=abs(quant(rp[tr[rr]],p)-quant(rp[te],np.ones(len(te)))),test_mmd=testmmd(Kern,kt,tt,rr,p),coverage=D[:,rr].min(1).mean())
      for label,p in [('Free MMD',pm),('PV Lexicographic',pl),('Grid Lexicographic',pgl)]:
       assert abs(p.sum()-1)<1e-8 and p.min()>=lo-1e-8;z=met(R,p);rows.append(dict(**key,weight=label,**z));weights.extend(dict(**key,weight=label,date=str(date.iloc[tr[i]].date()),p=w) for i,w in zip(R,p))
       for beta in [.01,.05,.10]:threshold.append(dict(**key,weight=label,beta=beta,train_near=abs(z['over_train']-beta)<=.05,reference=z['over_ref'],estimated=z['over_pred'],false_pass=int(z['over_pred']<=beta+1e-12<z['over_ref']),false_alarm=int(z['over_ref']<=beta+1e-12<z['over_pred'])))
       if label=='PV Lexicographic' and fold!='chron' and case in CASES:
        je=abs(p@J[R]-L.mean(0));assoc.append(dict(**key,joint_extra=jj-dj,high_high=je[hi].mean(),sync_ramp=je[rj].mean(),**{n:z[n] for n in ['test_event','over_error','reverse_error','ramp95_mae']}))
      if fold=='chron' or case not in CASES:continue
      failed=FAIL[(FAIL.source==source)&(FAIL.fold==int(fold))&(FAIL.K==k)&(FAIL.method==method)&(FAIL.case==case)]
      if failed.empty:continue
      tau=dg+DELTA;assert abs(dg-failed.iloc[0].train_floor)<1e-9 and not feasible(S,gb,lo,tau);pa,_,_=q4(g,lo,S,gb,tau,pg);old=met(R,pa);pats=(F[tr]@(2**np.arange(5))).astype(int);cand=[];mem={}
      for j in range(k):
       cv=np.minimum(D[:,np.delete(R,j)].min(1)[:,None],D).mean(0);cv[R]=np.inf
       for pat in np.unique(pats):
        ids=np.flatnonzero((pats==pat)&np.isfinite(cv));
        if not len(ids):continue
        i=ids[np.argmin(cv[ids])];rr=R.copy();rr[j]=i;sk=tuple(sorted(pats[rr]));
        if sk not in mem:mem[sk]=feasible(F[tr[rr]],gb,lo,tau)
        if mem[sk]:cand.append((float(cv[i]),j,i))
      row=dict(**key,tau=tau,old_floor=dg,old_ratio=old['coverage']/base,missing_critical=int(np.sum((S[:,CRIT].sum(0)==0)&(gb[CRIT]>TOL))),critical_alone_feasible=feasible(S,gb,lo,1.),exists=bool(cand),within_cap=False,signature_lps=len(mem),**{'before_'+n:v for n,v in old.items()})
      if cand:
       cost,j,i=min(cand);rr=R.copy();rr[j]=i;pp,res,gap,status=critical(G[np.ix_(rr,rr)],F[tr[rr]],gb,lo,tau);assert status==0 and abs(D[:,rr].min(1).mean()-cost)<1e-9;new=met(rr,pp);row.update(within_cap=cost<=1.05*base+1e-12,new_ratio=cost/base,res=res,gap=gap,removed=str(date.iloc[tr[R[j]]].date()),added=str(date.iloc[tr[i]].date()),**{'after_'+n:v for n,v in new.items()});rw.extend(dict(**key,date=str(date.iloc[tr[ii]].date()),p=w) for ii,w in zip(rr,pp))
      rep.append(row)
   print(source,fold,'done',flush=True)
  for name,x in [('grid',rows),('weights',weights),('repair',rep),('repair_weights',rw),('structure',structure),('association',assoc),('flow_checks',checks),('thresholds',threshold)]:pd.DataFrame(x).to_csv(OUT/f'segan_s2_{name}.csv',index=False)
 assert len(rep)==15 and len(structure)==48;print('DONE',len(rows),len(rep),len(checks),flush=True)
if __name__=='__main__':main()
