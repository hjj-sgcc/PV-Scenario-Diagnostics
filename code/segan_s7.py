from segan_s3 import *
from r2_experiments import components
w=pd.read_csv(OUT/'r4_weights.csv',dtype={'fold':str}); w=w[w.strategy.isin(['free','Event-LP','minimum-norm','frequency-nearest','lex']) & w.fold.isin(['0','1'])]
rows=[];dec=[];lw=[];weights=[]
for (src,fold),g in w.groupby(['source','fold']):
 date,X,A,B,tr,te=train_test(src,int(fold)); E,F=fixed_events(A,B); b=E.mean(0);bt=F.mean(0);lo=1/len(A);lookup={str(date.iloc[i].date()):j for j,i in enumerate(tr)}
 AA=cdist(A,A,'sqeuclidean');BA=cdist(B,A,'sqeuclidean');BB=cdist(B,B,'sqeuclidean');h=np.median(AA[AA>1e-12]);scale=np.sqrt(AA).mean();DA=np.sqrt(AA)/scale;DB=np.sqrt(BA)/scale;DT=np.sqrt(BB)/scale
 for (k,method),gg in g.groupby(['K','method']):
  key=dict(source=src,fold=int(fold),K=k,method=method);ref=gg[gg.strategy=='Event-LP'];R=np.array([lookup[i] for i in ref.date]);S=E[R];d,p0=floor4(S,b,lo);ws={m:v.set_index('date').loc[ref.date].p.to_numpy() for m,v in gg.groupby('strategy')};a,df,_=components(S,b,lo);dec.append(dict(**key,floor=df,**dict(zip(['D1','D2','D3','D4'],a))))
  for mult in [0,.5,1,2]:
   dl,_=floor4(S,b,mult*lo);lw.append(dict(**key,multiplier=mult,floor=dl))
  for m in [.25,.5,1,2,4]:
   K0=np.exp(-AA/(h*m));mu=K0.mean(0);G=(K0-mu[:,None]-mu[None,:]+K0.mean())[np.ix_(R,R)];kt=np.exp(-BA/(h*m)).mean(0);tt=np.exp(-BB/(h*m)).mean();KR=K0[np.ix_(R,R)];pL,res,gap=q4(G,lo,S,b,d+ETA,p0);pF,_,fg=q4(G,lo)
   for strategy,p in {**ws,'refit-lex':pL,'refit-free':pF}.items():
    rows.append(dict(**key,bandwidth=m,strategy=strategy,train_mmd=p@G@p,test_mmd=tt-2*kt[R]@p+p@KR@p,train_energy=2*DA[:,R].mean(0)@p-DA.mean()-p@DA[np.ix_(R,R)]@p,test_energy=2*DB[:,R].mean(0)@p-DT.mean()-p@DA[np.ix_(R,R)]@p,train_event=abs(p@S-b).mean(),test_event=abs(p@S-bt).mean(),gap=gap if strategy=='refit-lex' else fg if strategy=='refit-free' else np.nan))
    if strategy.startswith('refit'):weights.extend(dict(**key,bandwidth=m,strategy=strategy,date=dt,p=v) for dt,v in zip(ref.date,p))
 print('PV done',src,fold,flush=True)
for name,r in [('pv',rows),('balanced',dec),('lower',lw),('bandwidth_weights',weights)]:pd.DataFrame(r).to_csv(OUT/f'segan_s7_{name}.csv',index=False)
