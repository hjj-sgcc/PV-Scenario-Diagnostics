"""Train-only bracket search for a hypothetical 5% daily overvoltage risk boundary.
The six source/fold scales are selected using training flow labels; test flow labels are computed only after freezing each scale.
"""
from segan_s2 import *
TARGET=.05; trials=[]; settings=[]; rows=[]; weights=[]
def flow(X,rho):
 n=len(X);v=X.shape[1]//24;buses={2:[18,33],3:[14,25,33],5:[6,14,18,25,33]}[v];S=np.broadcast_to(PROFILE[None,:,None]*((LOAD[:,0]+1j*LOAD[:,1])/BASE)[None,None,:],(n,24,33)).copy()
 for j,b in enumerate(buses):S[:,:,b-1]-=X.reshape(n,v,24)[:,j]*LOAD[:,0].sum()*rho/(v*BASE)
 V,l,s,ok,mm=solve(S.reshape(-1,33));assert ok.all();return dict(v=abs(V).reshape(n,24,33),loss=l.reshape(n,24),slack=s.reshape(n,24)),float(mm.max())
def main():
 for source in SRC:
  for fold in [0,1]:
   date,X,A,B,tr,te=train_test(source,fold);D,G,kt,tt,Kern=matrices(A,B);E,_=fixed_events(A,B);b=E.mean(0);lo=1/len(A)
   cand=[];left=.6;right=1.8
   for step in range(9):
    rho=left if step==0 else right if step==1 else (left+right)/2; a,mm=flow(A,rho);r=(a['v'][:,:,1:]>1.05).any((1,2)).mean();cand.append((abs(r-TARGET),rho,r));trials.append(dict(source=source,fold=fold,step=step,rho=rho,train_over=r,solves=len(A)*24,max_mismatch=mm))
    if step>1:
     if r<TARGET:left=rho
     else:right=rho
   _,rho,train_rate=min(cand);daily,mm=flow(X,rho);daily['dates']=date.astype(str).to_numpy(dtype=str);np.savez_compressed(DATA/f'daily_{source}_boundary_fold{fold}.npz',**daily);V=daily['v'][:,:,1:];rp=abs(np.diff(daily['slack'],axis=1)).max(1);rv=abs(np.diff(V,axis=1)).max((1,2));F,M=signature(daily,np.quantile(rp[tr],.9),np.quantile(rv[tr],.9));gb=F[tr].mean(0);bt=F[te].mean(0);assert abs(gb[0]-train_rate)<1e-12;settings.append(dict(source=source,fold=fold,rho=rho,train_rate=gb[0],test_rate=bt[0],solves=len(X)*24,max_mismatch=mm));
   for k in [6,10]:
    sup=baseline_supports(source,fold,k,date,tr,D,E)
    for method in ['PAM','CCS-multi']:
     R=sup[method];g=G[np.ix_(R,R)];d,pv=floor4(E[R],b,lo);p0,_,_=q4(g,lo);p1,_,_=q4(g,lo,E[R],b,d+ETA,pv);S=F[tr[R]];dg,pg=floor4(S,gb,lo);p2,_,_=q4(g,lo,S,gb,dg+ETA,pg)
     for label,p in [('Free MMD',p0),('PV Lexicographic',p1),('Grid Lexicographic',p2)]:
      r=p@S;err=abs(r-bt);key=dict(source=source,fold=fold,K=k,method=method,rho=rho,weight=label);rows.append(dict(**key,over_train=gb[0],over_ref=bt[0],over_pred=r[0],over_error=err[0],test_event=err.mean(),loss_mae=abs(p@M[tr[R],0]-M[te,0].mean()),test_mmd=testmmd(Kern,kt,tt,R,p),**{f'fp_{int(beta*100)}':int(r[0]<=beta+1e-12<bt[0]) for beta in [.01,.05,.10]},**{f'fa_{int(beta*100)}':int(bt[0]<=beta+1e-12<r[0]) for beta in [.01,.05,.10]}));weights.extend(dict(**key,date=str(date.iloc[tr[i]].date()),p=w) for i,w in zip(R,p))
   print(source,fold,rho,train_rate,bt[0],flush=True)
 for name,x in [('boundary_trials',trials),('boundary_settings',settings),('boundary',rows),('boundary_weights',weights)]:pd.DataFrame(x).to_csv(OUT/f'segan_s2_{name}.csv',index=False)
if __name__=='__main__':main()
