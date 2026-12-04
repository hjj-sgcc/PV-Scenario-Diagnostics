"""R4: fixed support, multi-strategy and conditional joint LP experiments.
Uses archived R3 selected dates and stress-feeder flow cache; no held-out fitting.
"""
from r3 import *
from electrical_joint_calibration import signature
from fidelity import physical
OPT={'primal_feasibility_tolerance':1e-10,'dual_feasibility_tolerance':1e-10}
ETA=1e-8; SEED=20261202; ND=32

def lp(c,E,b,tau,lo):
 k=len(c); L=0 if E is None else len(b); A,r=(None,None) if E is None else epigraph(E,b,tau)
 z=linprog(np.r_[c,np.zeros(L)],A_ub=A,b_ub=r,A_eq=np.r_[np.ones(k),np.zeros(L)][None],b_eq=[1],bounds=[(lo,1)]*k+[(0,None)]*L,method='highs',options=OPT);assert z.success,z.message
 return z.x[:k],z.fun

def floor4(E,b,lo):
 k,L=E.shape; I=np.eye(L);z=linprog(np.r_[np.zeros(k),np.ones(L)/L],A_ub=np.block([[E.T,-I],[-E.T,-I]]),b_ub=np.r_[b,-b],A_eq=np.r_[np.ones(k),np.zeros(L)][None],b_eq=[1],bounds=[(lo,1)]*k+[(0,None)]*L,method='highs',options=OPT);assert z.success,z.message
 return float(z.fun),z.x[:k]

def q4(G,lo,E=None,b=None,tau=None,p0=None):
 k=len(G); L=0 if E is None else len(b); G=(G+G.T)/2; H=G/max(np.linalg.norm(G,2),1e-4)
 if E is None:A=np.empty((0,k));r=np.empty(0);x=np.ones(k)/k
 else:A,r=epigraph(E,b,tau);x=np.r_[p0,np.abs(p0@E-b)]
 eq=np.r_[np.ones(k),np.zeros(L)];cons=[{'type':'eq','fun':lambda x:eq@x-1,'jac':lambda x:eq}]
 if L:cons.append({'type':'ineq','fun':lambda x:r-A@x,'jac':lambda x:-A})
 sol=minimize(lambda x:float(x[:k]@H@x[:k]),x,jac=lambda x:np.r_[2*H@x[:k],np.zeros(L)],method='SLSQP',constraints=cons,bounds=[(lo,1)]*k+[(0,None)]*L,options={'maxiter':1500,'ftol':1e-14});p=sol.x[:k]
 # Polish the active face of the weight polytope with equality-constrained QP.
 # For L <= 10 the full sign representation has at most 1024 rows.
 if L:
  signs=np.array(list(itertools.product([-1.,1.],repeat=L))); C=np.vstack([-np.eye(k), signs@E.T]);rhs=np.r_[-np.full(k,lo),signs@b+L*tau]
 else:C=-np.eye(k);rhs=-np.full(k,lo)
 for tol in [1e-9,1e-8,1e-7]:
  ids=np.flatnonzero(rhs-C@p<=tol); Aeq=np.vstack([np.ones(k),C[ids]]); beq=np.r_[1.,rhs[ids]]
  # eliminate redundant equalities via a nullspace and correct the affine offset
  from scipy.linalg import null_space
  base=np.linalg.lstsq(Aeq,beq,rcond=1e-11)[0]; U=null_space(Aeq,rcond=1e-11)
  q=base if U.shape[1]==0 else base-U@np.linalg.lstsq(U.T@H@U,U.T@H@base,rcond=1e-13)[0]
  if np.max(C@q-rhs)<=1e-10 and abs(q.sum()-1)<1e-10 and q@G@q<=p@G@p+1e-10:p=q
 exc=0 if not L else max(0.,np.abs(p@E-b).mean()-tau);res=max(abs(p.sum()-1),max(0,lo-p.min()),exc);_,oracle=lp(2*G@p,E,b,tau,lo);gap=max(0.,float(2*p@G@p-oracle));assert res<1e-9 and gap<3e-6,(res,gap)
 return p,res,gap

def events6(A,B):
 M,N,J,L,names=joint_events(A,B,active_only=False); V=A.shape[1]//24; J=np.column_stack([J]+[M[:,V+i]*M[:,V+j] for i,j in itertools.combinations(range(V),2)]);L=np.column_stack([L]+[N[:,V+i]*N[:,V+j] for i,j in itertools.combinations(range(V),2)]);return M,N,J,L,list(names)+[f'{i}-{j}:high-high' for i,j in itertools.combinations(range(V),2)]

def joint4(M,J,b,c,lo,tau):
 k,l=M.shape;j=J.shape[1];I=np.eye(l);Q=np.eye(j);A=np.vstack([np.c_[M.T,-I,np.zeros((l,j))],np.c_[-M.T,-I,np.zeros((l,j))],np.r_[np.zeros(k),np.ones(l),np.zeros(j)][None],np.c_[J.T,np.zeros((j,l)),-Q],np.c_[-J.T,np.zeros((j,l)),-Q]])
 z=linprog(np.r_[np.zeros(k+l),np.ones(j)/j],A_ub=A,b_ub=np.r_[b,-b,tau*l,c,-c],A_eq=np.r_[np.ones(k),np.zeros(l+j)][None],b_eq=[1],bounds=[(lo,1)]*k+[(0,None)]*(l+j),method='highs',options=OPT);assert z.success,z.message;return z.fun,z.x[:k]

def quant(a,p,q=.95):
 a=np.asarray(a).ravel();p=np.asarray(p).ravel();i=np.argsort(a);return float(a[i[min(len(a)-1,np.searchsorted(np.cumsum(p[i])/p.sum(),q,side='left'))]])

def main():
 reps=pd.read_csv(OUT/'r3_representatives.csv',dtype={'fold':str}); oldgrid=pd.read_csv(OUT/'r3_grid_representatives.csv',dtype={'fold':str}); tables={x:[] for x in ['strategies','ranges','weights','joint','joint_metrics','definitions','thresholds','splits','months','season','grid','grid_weights','critical']};rng=np.random.default_rng(SEED)
 def add(name,**kw):tables[name].append(kw)
 for source in SRC:
  with np.load(DATA/f'daily_{source}_stress.npz') as z:daily={k:z[k] for k in z.files}
  V=daily['v'][:,:,1:];SL=daily['slack'];rp=np.abs(np.diff(SL,axis=1)).max(1);rv=np.abs(np.diff(V,axis=1)).max((1,2));dur=(V>1.05).sum((1,2))/V.shape[2]; vv=V.reshape(len(V),-1)
  for fold in ['0','1','chron']:
   if fold=='chron':
    df=pd.read_csv(DATA/f'{source}.csv');dc=next(c for c in ['date','solar_day','date_utc'] if c in df);df=df.sort_values(dc).reset_index(drop=True);date=pd.to_datetime(df[dc]);X=df.select_dtypes('number').to_numpy(float);n=int(.7*len(X));tr=np.arange(n);te=np.arange(n,len(X));A,B=X[tr],X[te]
   else:date,X,A,B,tr,te=train_test(source,int(fold))
   lo=1/len(A);E,F=fixed_events(A,B);b=E.mean(0);bt=F.mean(0);D,G,kt,tt,Kern=matrices(A,B);M,N,J,L,names=events6(A,B);m=M.mean(0);c=J.mean(0);ct=L.mean(0);active=c>0
   for part,ix in [('train',tr),('test',te)]:
    for i in ix:add('splits',source=source,fold=fold,partition=part,date=str(date.iloc[i].date()))
    for mo in range(1,13):add('months',source=source,fold=fold,partition=part,month=mo,days=int((date.iloc[ix].dt.month==mo).sum()))
    add('season',source=source,fold=fold,partition=part,days=len(ix),mean_power=X[ix].mean(),**{f'event_{i}':v for i,v in enumerate((E if part=='train' else F).mean(0))})
   for i,nm in enumerate(names):add('definitions',source=source,fold=fold,event=nm,train=c[i],test=ct[i],active=bool(active[i]))
   for f,qs in enumerate(np.quantile(physical(A),[.95,.90],axis=0)):
    for j,v in enumerate(qs):add('thresholds',source=source,fold=fold,event=f'feature{j}_q{[95,90][f]}',threshold=v)
   a=A.reshape(len(A),-1,24);r=np.diff(a,axis=2);q=np.quantile(np.array([-a.mean(2),a.mean(2),r.max(2),(-r).max(2)]),.9,axis=1)
   for f in range(4):
    for j,v in enumerate(q[f]):add('thresholds',source=source,fold=fold,event=f'site{j}_type{f}_q90',threshold=v)
   lookup={str(date.iloc[i].date()):j for j,i in enumerate(tr)};panel=reps[(reps.source==source)&(reps.fold==fold)]
   if fold!='chron':
    assert np.all(pd.to_datetime(daily['dates'])==date);GF,GM=signature(daily,np.quantile(rp[tr],.9),np.quantile(rv[tr],.9));gb=GF[tr].mean(0);gbt=GF[te].mean(0);Z=(GM[tr]-GM[tr].mean(0))/np.maximum(GM[tr].std(0),1e-8);refv=quant(vv[te],np.ones(vv[te].size));refr=quant(rp[te],np.ones(len(te)))
    for name,value in [("grid_up_voltage",1.05),("grid_low_voltage",.95),("grid_reverse_power",0.),("grid_ramp_q90",np.quantile(rp[tr],.9)),("grid_vramp_q90",np.quantile(rv[tr],.9))]:add("thresholds",source=source,fold=fold,event=name,threshold=value)
   for (k,method),group in panel.groupby(['K','method']):
    gf=group[group.weight=='freq'];R=np.array([lookup[i] for i in gf.date]);k=int(k);assert len(R)==k;g=G[np.ix_(R,R)];S=E[R];d,p0=floor4(S,b,lo);tau=d+ETA;pf=gf.p.to_numpy();orig=group[group.weight=='LP'].set_index('date').loc[gf.date].p.to_numpy();key=dict(source=source,fold=fold,K=k,method=method)
    for label,gg in group.groupby('weight'):
     p=gg.set_index('date').loc[gf.date].p.to_numpy();e=np.abs(p@J[R]-ct);add('joint_metrics',**key,weight=label,joint_plus=e[active].mean(),joint_all=e.mean(),emergent_count=int((~active&(ct>0)).sum()),emergent_error=float(e[~active].sum()/len(e)),joint_high_high=e[np.array(['high-high' in z for z in names])].mean())
    dm,pm=floor4(M[R],m,lo);dj,pj=floor4(J[R],c,lo)
    for eta in [ETA,.005,.02]:
     jf,p=joint4(M[R],J[R],m,c,lo,dm+eta);err=np.abs(p@M[R]-m).mean();assert err<=dm+eta+1e-9;add('joint',**key,eta=eta,LM=len(m),LJ=len(c),LJ_plus=int(active.sum()),dM=dm,dJ=dj,j=jf,extra=jf-dj,marginal_excess=max(0,err-dm-eta),joint_residual=abs(np.abs(p@J[R]-c).mean()-jf));
     for i,w in zip(R,p):add('weights',**key,strategy=f'joint_{eta}',rep=-1,date=str(date.iloc[tr[i]].date()),p=w)
    if fold=='chron':continue
    widths=[];exact=[]
    for i in range(k):
     u=np.eye(k)[i];pmin,_=lp(u,S,b,tau,lo);pmax,_=lp(-u,S,b,tau,lo);a,_=lp(u,S,b,d,lo);z,_=lp(-u,S,b,d,lo);widths.append(pmax[i]-pmin[i]);exact.append(z[i]-a[i]);add('ranges',**key,date=gf.date.iloc[i],pmin=pmin[i],pmax=pmax[i],pmin_exact=a[i],pmax_exact=z[i],W_coord=widths[-1],W_exact_coord=exact[-1])
    free,fr,fg=q4(g,lo);lex,lr,lg=q4(g,lo,S,b,tau,p0);ffree=free@g@free;flex=lex@g@lex
    def record(name,p,rep=-1,gap=np.nan):
     ev=np.abs(p@S-b).mean();mmd=p@g@p;assert abs(p.sum()-1)<1e-8 and p.min()>=lo-1e-8 and (name=='free' or ev<=tau+1e-9),(key,name,ev,tau)
     add('strategies',**key,strategy=name,rep=rep,floor=d,train_event=ev,event_excess=ev-d,tau_excess=max(0,ev-tau) if name!='free' else np.nan,train_mmd=mmd,test_mmd=testmmd(Kern,kt,tt,R,p),test_event=np.abs(p@S-bt).mean(),keff=1/(p@p),free=ffree,lex=flex,constraint=flex-ffree,selection=mmd-flex,W=np.mean(widths),W_exact=np.mean(exact),gap=gap)
     for i,w in zip(R,p):add('weights',**key,strategy=name,rep=rep,date=str(date.iloc[tr[i]].date()),p=w)
    record('free',free,gap=fg);record('Event-LP',orig);record('lex',lex,gap=lg);p,res,gap=q4(np.eye(k),lo,S,b,tau,p0);record('minimum-norm',p,gap=gap);T=np.eye(k)-pf[:,None]@np.ones((1,k));p,res,gap=q4(T.T@T,lo,S,b,tau,p0);record('frequency-nearest',p,gap=gap)
    for r in range(ND):p,_=lp(rng.normal(size=k),S,b,tau,lo);record('random-direction',p,r)
    for j in np.flatnonzero((S.sum(0)==0)&(b>0)):add('critical',**key,event=j,target=b[j],mean_floor=d,frequency_mae=np.abs(pf@S-b).mean())
    if method not in ['PAM','CCS-multi']:continue
    Sg=GF[tr[R]];dg,pg=floor4(Sg,gb,lo);H=Z[R]@Z[R].T/Z.shape[1];den=max(ffree,1e-4)
    def gr(label,p,delta,lam,gap):
     ev=np.abs(p@Sg-gb).mean();assert abs(p.sum()-1)<1e-9 and p.min()>=lo-1e-9 and (label=='MMD' or ev<=dg+delta+1e-9);ee=np.abs(p@Sg-gbt);add('grid',**key,weight=label,delta=delta,lam=lam,den=den,floor=dg,train_event=ev,tau_excess=max(0,ev-dg-delta) if label!='MMD' else np.nan,gap=gap,test_event=ee.mean(),loss_mae=abs(p@GM[tr[R],0]-GM[te,0].mean()),ramp95_mae=abs(quant(rp[tr[R]],p)-refr),test_mmd=testmmd(Kern,kt,tt,R,p),v95_mae=abs(quant(vv[tr[R]],np.repeat(p/vv.shape[1],vv.shape[1]))-refv),overvoltage_duration_mae=abs(p@dur[tr[R]]-dur[te].mean()),**{f'event_{i}':x for i,x in enumerate(ee)})
     for i,w in zip(R,p):add('grid_weights',**key,weight=label,delta=delta,lam=lam,date=str(date.iloc[tr[i]].date()),p=w)
    old=oldgrid[(oldgrid.source==source)&(oldgrid.fold==fold)&(oldgrid.K==k)&(oldgrid.method==method)&(oldgrid.weight=='eventLP')];po=old.set_index('date').loc[gf.date].p.to_numpy();gr('MMD',free,np.nan,np.nan,fg);gr('eventLP',po,0,0,0)
    for delta in [ETA,.01,.02,.04]:
     for lam in [0,.25,1]:
      pp,res,gap=q4(g/den+lam*H,lo,Sg,gb,dg+delta,pg);gr('joint',pp,delta,lam,gap)
   print(source,fold,'finished',flush=True)
   for name,tab in tables.items():pd.DataFrame(tab).to_csv(OUT/f'r4_{name}.csv',index=False)
if __name__=='__main__':main()
