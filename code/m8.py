"""Exploratory coverage-constrained representative-day experiment."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import numpy as np,pandas as pd
from scipy.spatial.distance import cdist
from scipy.optimize import minimize
OUT=Path(__file__).resolve().parent
DATA=Path(os.environ.get('PV_DATA',OUT.parent/'m8_inputs/data'))
M7=Path(os.environ.get('M7_DIR',OUT.parent/'m8_inputs/m7'))
EPS=1e-12

def loss(G,R,p):return float(p@G[np.ix_(R,R)]@p)
def qp(G,R,p,n):
 A=G[np.ix_(R,R)];k=len(R);lo=1/n
 p=np.maximum(p,lo);p=lo+(1-k*lo)*(p-lo)/max((p-lo).sum(),EPS) if (p-lo).sum()>EPS else np.ones(k)/k
 res=minimize(lambda q:q@A@q,p,jac=lambda q:2*A@q,method='SLSQP',bounds=[(lo,1)]*k,constraints=[{'type':'eq','fun':lambda q:q.sum()-1,'jac':lambda q:np.ones(k)}],options={'ftol':1e-10,'maxiter':100})
 if not res.success:raise RuntimeError(res.message)
 assert abs(res.x.sum()-1)<1e-7 and min(res.x)>=lo-1e-8
 return res.x

def covloss(D,R):return D[:,R].min(1).mean()
def features(A,B):
 def base(X):
  x=X.reshape(len(X),-1,24);e=x.mean(2);agg=x.mean(1);r=np.abs(np.diff(x,axis=2)).max((1,2));ar=np.abs(np.diff(agg,axis=1)).max(1);sp=np.std(e,axis=1);return e,r,ar,sp
 e,r,ar,sp=base(A);f,rr,aar,ssp=base(B)
 m=e.mean(0);j,k=np.triu_indices(e.shape[1]);g1=(e-m)[:,j]*(e-m)[:,k];g2=(f-m)[:,j]*(f-m)[:,k]
 qs=[.5,.75,.9,.95,.99];rthr=np.quantile(r,qs);athr=np.quantile(ar,qs)
 c1=np.c_[r[:,None]>rthr,ar[:,None]>athr];c2=np.c_[rr[:,None]>rthr,aar[:,None]>athr]
 lo,hi=np.quantile(e.mean(1),[.05,.95]);hr=np.quantile(r,.95);ha=np.quantile(ar,.95);hs=np.quantile(sp,.95)
 t1=np.c_[e.mean(1)<lo,e.mean(1)>hi,r>hr,ar>ha,sp>hs];t2=np.c_[f.mean(1)<lo,f.mean(1)>hi,rr>hr,aar>ha,ssp>hs]
 blocks={}
 for name,x,y in [('energy',e,f),('spatial',g1,g2),('ramp',c1,c2),('tail',t1,t2)]:
  x=x.astype(float);y=y.astype(float);mu=x.mean(0);s=x.std(0);good=s>1e-8
  blocks[name]=((x[:,good]-mu[good])/s[good],(y[:,good]-mu[good])/s[good])
 return blocks,t1,t2,dict(low_energy=lo,high_energy=hi,high_site_ramp=hr,high_aggregate_ramp=ha,high_spatial_dispersion=hs)

def run_swap(D,G,R,p,cap,maxit=15):
 R=R.copy();n=len(D);p=qp(G,R,p,n);trace=[(covloss(D,R),loss(G,R,p))];stop='limit'
 for it in range(maxit):
  d=D[:,R];gd=G[:,R]@p;diag=G.diagonal();best=[]
  for j in range(len(R)):
   cov=np.minimum(np.delete(d,j,axis=1).min(1)[:,None],D).mean(0)
   scr=2*p[j]*(gd-p[j]*G[:,R[j]])+p[j]**2*diag
   delta=scr-scr[R[j]];delta[cov>cap+1e-12]=np.inf;delta[R]=np.inf
   for b in np.argsort(delta)[:2]:
    if np.isfinite(delta[b]):best.append((float(delta[b]),j,int(b)))
  best.sort();bestval=trace[-1][1];chosen=None
  for _,j,b in best[:4]:
   r=R.copy();r[j]=b;q=qp(G,r,p,n);val=loss(G,r,q)
   if val<bestval-1e-10:bestval=val;chosen=(r,q)
  if chosen is None:stop='shortlist_no_improvement';break
  R,p=chosen;trace.append((covloss(D,R),bestval))
  assert trace[-1][0]<=cap+1e-10 and trace[-1][1]<=trace[-2][1]+1e-10
 return R,p,trace,stop

def evaluate(A,B,R,p,bw,blocks,ta,tb):
 Z=A[R];d=cdist(B,Z,'sqeuclidean')/A.shape[1];v=B.reshape(len(B),-1,24);z=Z.reshape(len(Z),-1,24)
 Kyy=np.exp(-cdist(B,B,'sqeuclidean')/bw).mean();Kyz=np.exp(-cdist(B,Z,'sqeuclidean')/bw).mean(0);Kzz=np.exp(-cdist(Z,Z,'sqeuclidean')/bw)
 def q95(x,w):i=np.argsort(x);return x[i[min(np.searchsorted(np.cumsum(w[i]),.95),len(x)-1)]]
 def cov(a,w):x=a.mean(2);dd=x-w@x;return (dd*w[:,None]).T@dd
 q=np.ones(len(B))/len(B);cb=cov(v,q);cz=cov(z,p);r=lambda a:np.abs(np.diff(a,axis=2)).max((1,2));tr=ta.mean(0);te=tb.mean(0);est=p@ta[R]
 result=dict(coverage=d.min(1).mean(),mmd=max(0,Kyy-2*Kyz@p+p@Kzz@p),energy_mae=np.abs(v.mean((0,2))-p@z.mean(2)).mean(),ramp95_error=abs(q95(r(v),q)-q95(r(z),p)),energy_cov_rel=np.linalg.norm(cb-cz)/max(np.linalg.norm(cb),EPS),tail_mae=np.abs(te-est).mean(),tail_missed_train=int(np.sum((tr>0)&(~ta[R].any(0)))),tail_missed_test=int(np.sum((te>0)&(~ta[R].any(0)))),effective_K=1/(p@p),min_prob=p.min())
 for name,(x,y) in blocks.items():result['test_'+name]=np.mean((p@x[R]-y.mean(0))**2) if x.shape[1] else 0.
 return result,d

def main():
 import sys
 old=pd.read_csv(M7/'representatives.csv');rows=[];reps=[];traces=[];events=[];difficult=[]
 for source in sys.argv[1:] or ['GEFCom2014','Romania','Yulara','Yulara_paper295']:
  data=pd.read_csv(DATA/f'{source}.csv');dates=pd.to_datetime(data[next(c for c in ['date','solar_day','date_utc'] if c in data)]).dt.floor('D');X=data.select_dtypes('number').to_numpy(float)
  for fold in ([0] if source.endswith('295') else [0,1]):
   test=((dates-dates.min()).dt.days//7).to_numpy()%4==fold;tr=np.where(~test)[0];A,B=X[~test],X[test];n=len(A);D=cdist(A,A,'sqeuclidean')/A.shape[1]
   z=D[np.triu_indices(n,1)];bw=max(np.median(z[z>EPS])*A.shape[1],EPS);K=np.exp(-D*A.shape[1]/bw);mu=K.mean(0);G=K-mu[:,None]-mu[None,:]+K.mean()
   blocks,ta,tb,thresholds=features(A,B);idx={str(dates.iloc[i].date()):j for j,i in enumerate(tr)}
   for k in ([13] if source.endswith('295') else [6,10]):
    key=old[(old.source==source)&(old.fold==fold)&(old.K==k)];get=lambda method:(np.array([idx[x] for x in key[key.method==method].date]),key[key.method==method].p.to_numpy())
    R,p=get('PAM_freq');assert len(R)==k;cap0=covloss(D,R)
    kernels={'full':G}
    for name,(x,_) in blocks.items():kernels[name]=x@x.T/max(x.shape[1],1)
    scales={name:max(loss(g,R,p),.002) for name,g in kernels.items()};H=sum(g/scales[name] for name,g in kernels.items())/len(kernels)
    def save(method,r,q,h=None,stop='',cap=np.nan):
     assert len(set(r))==k and np.isclose(q.sum(),1) and q.min()>0
     ev,dd=evaluate(A,B,r,q,bw,blocks,ta,tb);row=dict(source=source,fold=fold,K=k,method=method,train_coverage=covloss(D,r),train_cov_ratio=covloss(D,r)/cap0,cap=cap,train_multi=loss(H,r,q),train_mmd=loss(G,r,q),swaps=len(h)-1 if h else 0,stop=stop,**ev)
     for nm,g in kernels.items():row['scale_'+nm]=scales[nm];row['train_'+nm]=loss(g,r,q)
     rows.append(row)
     for j,i in enumerate(r):reps.append(dict(source=source,fold=fold,K=k,method=method,date=str(dates.iloc[tr[i]].date()),p=q[j]))
     for j,nm in enumerate(thresholds):events.append(dict(source=source,fold=fold,K=k,method=method,event=nm,threshold=thresholds[nm],train_rate=ta[:,j].mean(),test_rate=tb[:,j].mean(),estimate=q@ta[r,j],support_count=int(ta[r,j].sum())))
     if h:
      for i,(c,l) in enumerate(h):traces.append(dict(source=source,fold=fold,K=k,method=method,iteration=i,coverage=c,objective=l))
     ii=dd.argmin(1);errors=dd.min(1)
     for j,t in enumerate(np.where(test)[0]):difficult.append(dict(source=source,fold=fold,K=k,method=method,date=str(dates.iloc[t].date()),error=errors[j],closest=str(dates.iloc[tr[r[ii[j]]]].date()),rare_event=bool(tb[j].any())))
    for method in ['KM_freq','PAM_freq','PAM_optp','MMD','HardJoint_0.25','HardJoint_1']:
     r,q=get(method);save(method,r,q)
    q=qp(H,R,p,n);save('PAM_multi_p',R,q)
    for eps in [.02,.05,.10]:
     cap=cap0*(1+eps);r,q,h,stop=run_swap(D,H,R,p,cap);save(f'M8_multi_{eps:.2f}',r,q,h,stop,cap)
     r,q,h,stop=run_swap(D,G,R,p,cap);save(f'M8_full_{eps:.2f}',r,q,h,stop,cap)
    print(source,fold,k,'done',flush=True)
  for name,rrr in [('configs',rows),('representatives',reps),('trace',traces),('events',events),('sample_errors',difficult)]:pd.DataFrame(rrr).to_csv(OUT/f'{name}_{source}.csv',index=False)
  rows=[];reps=[];traces=[];events=[];difficult=[]
if __name__=='__main__':main()
