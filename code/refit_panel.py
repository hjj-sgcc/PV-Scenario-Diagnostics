"""Data-only entry point: re-fit the principal diagnostic algorithms on a prepared CSV.
No frozen representative dates, measured-data files or archived results are required.
This is a new fit, not a guarantee of bitwise reproduction of historical supports.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from fidelity import pam, coverage, frequency
from r3 import matrices, search, testmmd
from r4 import floor4, q4, lp, events6, joint4, ETA
from m8 import features, run_swap
from r2_experiments import fixed_events, components
from ac33 import LOAD, BASE, PROFILE, solve
from electrical_joint_calibration import signature
from segan_s1 import critical, CRIT, DELTA, TOL
from scipy.optimize import linprog

def grid_flow(X):
    n,d=X.shape; V=d//24
    buses={2:[18,33],3:[14,25,33],5:[6,14,18,25,33]}[V]
    S=np.broadcast_to(PROFILE[None,:,None]*((LOAD[:,0]+1j*LOAD[:,1])/BASE)[None,None,:],(n,24,33)).copy()
    for j,b in enumerate(buses): S[:,:,b-1]-=X.reshape(n,V,24)[:,j]*LOAD[:,0].sum()*1.8/(V*BASE)
    U,l,s,ok,mm=solve(S.reshape(-1,33))
    if not ok.all(): raise RuntimeError('AC flow did not converge')
    return {'v':abs(U).reshape(n,24,33),'loss':l.reshape(n,24),'slack':s.reshape(n,24)}

def run(X, dates, k=6, fold='0', grid=False):
    if fold=='chron': tr=np.arange(int(.7*len(X))); te=np.arange(len(tr),len(X))
    else:
        mask=((dates-dates.min()).dt.days//7).to_numpy()%4==int(fold)
        tr=np.flatnonzero(~mask);te=np.flatnonzero(mask)
    if len(tr)<=k or len(te)<2: raise ValueError('Insufficient dates for selected split and K')
    A,B=X[tr],X[te];lo=1/len(A);D,G,kt,tt,Kern=matrices(A,B)
    E,F=fixed_events(A,B); b=E.mean(0); bt=F.mean(0)
    M,N,J,L,_=events6(A,B);bm=M.mean(0);bj=J.mean(0)
    R0=pam(D,A,k,49);freq=frequency(D,R0);base=coverage(D,R0);cap=1.05*base
    blocks,*_=features(A,B); kernels=[G]+[v@v.T/max(v.shape[1],1) for v,_ in blocks.values()]
    H=sum(g/max(float(freq@g[np.ix_(R0,R0)]@freq),.002) for g in kernels)/len(kernels)
    Rc,*_=run_swap(D,H,R0,freq,cap)
    Rs,_=search(D,E,R0,cap,'LexShell',0);Rn,ni=search(D,E,R0,cap,'M9Nested',0)
    supports={'PAM':R0,'CCS-multi':Rc,'LexShell':Rs,'M9Nested':Rn}
    for i in range(3): supports[f'Random best-of-B {i}']=search(D,E,R0,cap,'Random best-of-B',20261201+i,ni['sweep_counts'])[0]
    if grid:
        daily=grid_flow(X); V=daily['v'][:,:,1:];rp=np.abs(np.diff(daily['slack'],axis=1)).max(1);rv=np.abs(np.diff(V,axis=1)).max((1,2))
        EG,GM=signature(daily,np.quantile(rp[tr],.9),np.quantile(rv[tr],.9)); gb=EG[tr].mean(0);gbt=EG[te].mean(0)
    metrics=[];weights=[];supports_out=[];gridrows=[];rng=np.random.default_rng(20261202)
    for name,R in supports.items():
        R=np.asarray(R,int); S=E[R];g=G[np.ix_(R,R)];parts,d,pLP=components(S,b,lo);pf=frequency(D,R)
        p0,_,_=q4(g,lo);pL,_,_=q4(g,lo,S,b,d+ETA,pLP);pn,_,_=q4(np.eye(k),lo,S,b,d+ETA,pLP)
        T=np.eye(k)-pf[:,None]@np.ones((1,k));pN,_,_=q4(T.T@T,lo,S,b,d+ETA,pLP)
        dm,_=floor4(M[R],bm,lo);dj,_=floor4(J[R],bj,lo);jj,_=joint4(M[R],J[R],bm,bj,lo,dm+ETA)
        widths=[]
        for u in np.eye(k):
            a,_=lp(u,S,b,d,lo);z,_=lp(-u,S,b,d,lo);widths.append(u@(z-a))
        supports_out.append(dict(method=name,K=k,fold=fold,floor=d,D1=parts[0],D2=parts[1],D3=parts[2],D4=parts[3],W=np.mean(widths),joint_floor=dj,conditional_joint_floor=jj,coverage=coverage(D,R)))
        strategies={'Frequency':pf,'Free MMD':p0,'Event-LP':pLP,'Lexicographic':pL,'Minimum norm':pn,'Frequency-nearest':pN}
        for j in range(32): strategies[f'Random-direction {j:02}']=lp(rng.normal(size=k),S,b,d+ETA,lo)[0]
        for label,p in strategies.items():
            metrics.append(dict(method=name,strategy=label,K=k,fold=fold,train_event=abs(p@S-b).mean(),test_event=abs(p@S-bt).mean(),train_mmd=p@g@p,test_mmd=testmmd(Kern,kt,tt,R,p),joint_test=abs(p@J[R]-L.mean(0)).mean(),keff=1/(p@p)))
            weights.extend(dict(method=name,strategy=label,K=k,fold=fold,date=str(dates.iloc[tr[i]].date()),p=w) for i,w in zip(R,p))
        if grid:
            Sg=EG[tr[R]];dg,pg=floor4(Sg,gb,lo);pgl,_,_=q4(g,lo,Sg,gb,dg+ETA,pg)
            pc,_,_,status=critical(g,Sg,gb,lo,dg+DELTA)
            for label,p in [('Free MMD',p0),('PV Lexicographic',pL),('Grid Event-LP',pg),('Grid Lexicographic',pgl)]+([('Grid critical tolerance',pc)] if status==0 else []):
                er=abs(p@Sg-gbt);gridrows.append(dict(method=name,strategy=label,K=k,fold=fold,train_floor=dg,critical_feasible=status==0,test_event=er.mean(),test_critical=er[CRIT].max(),loss_mae=abs(p@GM[tr[R],0]-GM[te,0].mean())))
    return dict(supports=pd.DataFrame(supports_out),metrics=pd.DataFrame(metrics),weights=pd.DataFrame(weights),grid=pd.DataFrame(gridrows))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('csv',type=Path);p.add_argument('--out',type=Path,default=Path('results/refit'));p.add_argument('--k',type=int,default=6);p.add_argument('--fold',choices=['0','1','chron'],default='0');p.add_argument('--grid',action='store_true');a=p.parse_args()
    df=pd.read_csv(a.csv);dc=next((c for c in ['date','solar_day','date_utc'] if c in df),None)
    if dc is None: p.error('Date field must be date, solar_day or date_utc')
    df=df.sort_values(dc).reset_index(drop=True);dates=pd.to_datetime(df[dc]);X=df.select_dtypes('number').to_numpy(float)
    if dates.duplicated().any() or not np.isfinite(X).all() or X.shape[1]%24 or X.shape[1]<48: p.error('Expected unique dates and finite numeric site-major 24-hour columns, >=2 sites')
    a.out.mkdir(parents=True,exist_ok=True)
    for name,table in run(X,dates,a.k,a.fold,a.grid).items():
        if not table.empty:table.to_csv(a.out/f'{name}.csv',index=False)
    print('New-fit outputs:',a.out)
if __name__=='__main__':main()
