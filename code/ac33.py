import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import numpy as np,pandas as pd
from scipy.optimize import root
import zipfile,argparse
OUT=Path(__file__).resolve().parent
# Baran-Wu MATPOWER case33bw: kW/kvar, ohms; closed branches only.
LOAD=np.array([[0,0],[100,60],[90,40],[120,80],[60,30],[60,20],[200,100],[200,100],[60,20],[60,20],[45,30],[60,35],[60,35],[120,80],[60,10],[60,20],[60,20],[90,40],[90,40],[90,40],[90,40],[90,40],[90,50],[420,200],[420,200],[60,25],[60,25],[60,20],[120,70],[200,600],[150,70],[210,100],[60,40]],float)/1000
BR=np.array([[1,2,.0922,.047],[2,3,.493,.2511],[3,4,.366,.1864],[4,5,.3811,.1941],[5,6,.819,.707],[6,7,.1872,.6188],[7,8,.7114,.2351],[8,9,1.03,.74],[9,10,1.044,.74],[10,11,.1966,.065],[11,12,.3744,.1238],[12,13,1.468,1.155],[13,14,.5416,.7129],[14,15,.591,.526],[15,16,.7463,.545],[16,17,1.289,1.721],[17,18,.732,.574],[2,19,.164,.1565],[19,20,1.5042,1.3554],[20,21,.4095,.4784],[21,22,.7089,.9373],[3,23,.4512,.3083],[23,24,.898,.7091],[24,25,.896,.7011],[6,26,.203,.1034],[26,27,.2842,.1447],[27,28,1.059,.9337],[28,29,.8042,.7006],[29,30,.5075,.2585],[30,31,.9744,.963],[31,32,.3105,.3619],[32,33,.341,.5302]])
BASE=10.; KV=12.66; F=BR[:,0].astype(int)-1; T=BR[:,1].astype(int)-1; Z=(BR[:,2]+1j*BR[:,3])*BASE/KV**2
PROFILE=np.array([.46,.44,.43,.42,.42,.44,.47,.50,.53,.54,.54,.53,.52,.51,.51,.52,.54,.56,.58,.60,.59,.56,.52,.48])
Y=np.zeros((33,33),complex)
for f,t,z in zip(F,T,Z):
 Y[f,f]+=1/z;Y[t,t]+=1/z;Y[f,t]-=1/z;Y[t,f]-=1/z

def solve(S):
 V=np.ones_like(S,complex); I=np.empty((len(S),32),complex)
 for it in range(150):
  J=np.conj(S/V)
  for j in range(31,-1,-1):I[:,j]=J[:,T[j]]; J[:,F[j]]+=I[:,j]
  W=np.ones_like(V)
  for j in range(32):W[:,T[j]]=W[:,F[j]]-Z[j]*I[:,j]
  delta=np.max(np.abs(W-V));V=W
  if delta<1e-10:break
 mismatch=np.max(np.abs(V*np.conj(V@Y.T)+S)[:,1:],axis=1);ok=mismatch<1e-8
 I=(V[:,F]-V[:,T])/Z;loss=(np.abs(I)**2@Z.real)*BASE;slack=(V[:,0]*np.conj((V@Y.T)[:,0])).real*BASE
 assert np.max(np.abs(slack-S.real.sum(1)*BASE-loss))<1e-6
 return V,loss,slack,ok,mismatch

def independent(S,V):
 def fun(x):
  v=np.r_[1+0j,x[:32]+1j*x[32:]];r=(v*np.conj(Y@v)+S)[1:];return np.r_[r.real,r.imag]
 res=root(fun,np.r_[np.ones(32),np.zeros(32)],tol=1e-10)
 assert np.max(np.abs(fun(res.x)))<1e-9
 return np.max(np.abs(np.r_[1+0j,res.x[:32]+1j*res.x[32:]]-V))

def quant(a,w,q):
 a=np.asarray(a);ww=np.broadcast_to(w.reshape((-1,)+(1,)*(a.ndim-1)),a.shape).ravel()/np.prod(a.shape[1:]);a=a.ravel();i=np.argsort(a);return a[i[min(np.searchsorted(np.cumsum(ww[i]),q),len(i)-1)]]

def stats(v,l,s,w):
 mu=np.einsum('n,ntb->b',w,v)/24;sd=np.sqrt(np.maximum(np.einsum('n,ntb->b',w,v*v)/24-mu*mu,0));hi=(v>1.05).any(2);low=(v<.95).any(2)
 return dict(mean=mu,sd=sd,q95=np.array([quant(v[:,:,b],w,.95) for b in range(33)]),q05=np.array([quant(v[:,:,b],w,.05) for b in range(33)]),high_bus=w@(v>1.05).any(1),low_bus=w@(v<.95).any(1),day_high=float(w@hi.any(1)),day_low=float(w@low.any(1)),day_any=float(w@(hi|low).any(1)),hour_high=float(w@hi.mean(1)),hour_low=float(w@low.mean(1)),hour_any=float(w@(hi|low).mean(1)),reverse_day=float(w@(s<0).any(1)),loss_mwh=float(w@l.sum(1)),vmax95=quant(v.max((1,2)),w,.95),vmin05=quant(v.min((1,2)),w,.05),vramp95=quant(np.abs(np.diff(v,axis=1)).max((1,2)),w,.95),pramp95=quant(np.abs(np.diff(s,axis=1)).max(1),w,.95),slack_mean=float(w@s.mean(1)))

def main(args):
 dz=zipfile.ZipFile(args.data_zip);m8=zipfile.ZipFile(args.m8_zip);m9=zipfile.ZipFile(args.m9_zip)
 def read(z,n):return pd.read_csv(z.open(n))
 a=read(m9,'PV_M9_20261130/nested_representatives.csv');b=read(m9,'PV_M9_20261130/shell_representatives.csv');b=b[b.method=='LexShell']
 rows=[];nodes=[];refs=[];checks=[];cases=[]
 S0=(LOAD[:,0]+1j*LOAD[:,1])/BASE;vv,ll,ss,ok,mm=solve(S0[None,:]);print('Nominal no PV',abs(vv).min(),ll[0],mm[0],flush=True)
 assert abs(abs(vv).min()-.91309)<2e-5 and abs(ll[0]-.20267)<2e-5
 checks.append(dict(source='nominal_noPV',case='benchmark',max_mismatch=mm[0],max_independent_delta=independent(S0,vv[0]),failed=0,solves=1,min_v=abs(vv).min(),loss_mw=ll[0]))
 for source in ['GEFCom2014','Romania','Yulara','Yulara_paper295']:
  df=read(dz,f'data/{source}.csv');dates=pd.to_datetime(df[next(c for c in ['date','solar_day','date_utc'] if c in df)]).dt.floor('D');X=df.select_dtypes('number').to_numpy(float).reshape(len(df),-1,24);n,V,_=X.shape;lookup={str(x.date()):i for i,x in enumerate(dates)};assert len(lookup)==n
  rep=read(m8,f'PV_M8_20261130/representatives_{source}.csv');rep=rep[rep.method.isin(['KM_freq','PAM_freq','PAM_optp','MMD','M8_multi_0.02','M8_multi_0.05','M8_multi_0.10'])];rep=pd.concat([rep,a[a.source==source],b[b.source==source]],ignore_index=True)
  mapping={2:[18,33],3:[14,25,33],5:[6,14,18,25,33]}[V]
  for case,penetration,buses,profile in [('base',.6,mapping,PROFILE),('stress',1.8,mapping,PROFILE),('sensitivity',1.8,mapping[::-1],np.roll(PROFILE,3))]:
   scale=LOAD[:,0].sum()*penetration/V;S=np.broadcast_to(profile[None,:,None]*S0[None,None,:],(n,24,33)).copy()
   for i,bus in enumerate(buses):S[:,:,bus-1]-=X[:,i,:]*scale/BASE
   flat=S.reshape(-1,33);v,l,s,ok,mm=solve(flat);assert ok.all()
   rid=np.random.default_rng(4101).choice(len(flat),8,replace=False);delta=max(independent(flat[i],v[i]) for i in rid);assert delta<1e-7
   checks.append(dict(source=source,case=case,max_mismatch=mm.max(),max_independent_delta=delta,failed=(~ok).sum(),solves=len(flat),min_v=abs(v).min(),loss_mw=l.mean()))
   v=abs(v).reshape(n,24,33);l=l.reshape(n,24);s=s.reshape(n,24);cases.append(dict(source=source,case=case,buses=';'.join(map(str,buses)),penetration=penetration,mw_per_prepared_unit=scale,load_profile=';'.join(map(str,profile))))
   for fold in sorted(rep.fold.unique()):
    te=((dates-dates.min()).dt.days//7).to_numpy()%4==fold;test=np.flatnonzero(te);train=np.flatnonzero(~te);ref=stats(v[test],l[test],s[test],np.ones(len(test))/len(test));tr=stats(v[train],l[train],s[train],np.ones(len(train))/len(train))
    refs.append(dict(source=source,case=case,fold=fold,n_test=len(test),n_train=len(train),**{k:x for k,x in ref.items() if np.ndim(x)==0},train_day_high=tr['day_high'],train_day_low=tr['day_low']))
    for (k,method),g in rep[rep.fold==fold].groupby(['K','method']):
     ix=np.array([lookup[x] for x in g.date]);w=g.p.to_numpy();assert len(ix)==k and len(set(ix))==k and not te[ix].any() and abs(w.sum()-1)<1e-7 and min(w)>=0
     est=stats(v[ix],l[ix],s[ix],w/w.sum());row=dict(source=source,case=case,fold=fold,K=k,method=method,n_test=len(test))
     for name,val in est.items():
      diff=np.abs(val-ref[name]);row[name+'_error']=diff[1:].mean() if np.ndim(diff)>0 else diff
      if np.ndim(val)==0:row[name+'_est']=val;row[name+'_ref']=ref[name]
      else:
       for bus in range(33):nodes.append(dict(source=source,case=case,fold=fold,K=k,method=method,metric=name,bus=bus+1,estimate=val[bus],reference=ref[name][bus]))
     rows.append(row)
   print(source,case,len(flat),'failed',(~ok).sum(),'voltage range',v.min(),v.max(),flush=True)
 for name,records in [('config_metrics',rows),('bus_metrics',nodes),('reference_metrics',refs),('solver_checks',checks),('case_settings',cases)]:pd.DataFrame(records).to_csv(OUT/f'{name}.csv',index=False)
 pd.DataFrame(LOAD,columns=['P_MW','Q_MVAr']).assign(bus=np.arange(1,34)).to_csv(OUT/'loads.csv',index=False);pd.DataFrame(BR,columns=['from','to','r_ohm','x_ohm']).to_csv(OUT/'branches.csv',index=False)
 df=pd.DataFrame(rows);d=df[df.source!='Yulara_paper295'];metrics=[c for c in df if c.endswith('_error')];d.groupby(['case','method'])[metrics].mean().reset_index().to_csv(OUT/'summary.csv',index=False);d.groupby(['source','case','method'])[metrics].mean().reset_index().to_csv(OUT/'source_summary.csv',index=False)
 print('rows',len(rows),'solves',sum(c['solves'] for c in checks),'max independent delta',max(c['max_independent_delta'] for c in checks),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--data-zip',required=True);p.add_argument('--m8-zip',required=True);p.add_argument('--m9-zip',required=True);main(p.parse_args())
