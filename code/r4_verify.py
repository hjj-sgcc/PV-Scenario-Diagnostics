"""Verify serialized R4 weights against the frozen inputs; no fitting or result selection."""
from r4 import *
import json
from pathlib import Path

def main():
 w=pd.read_csv(OUT/'r4_weights.csv',dtype={'fold':str});s=pd.read_csv(OUT/'r4_strategies.csv',dtype={'fold':str});j=pd.read_csv(OUT/'r4_joint.csv',dtype={'fold':str});gg=pd.read_csv(OUT/'r4_grid.csv',dtype={'fold':str});gw=pd.read_csv(OUT/'r4_grid_weights.csv',dtype={'fold':str});cg=pd.read_csv(OUT/'r4_feeder_cases.csv',dtype={'fold':str});cw=pd.read_csv(OUT/'r4_feeder_case_weights.csv',dtype={'fold':str});key=['source','fold','K','method']; stats={'pv_strategies':0,'joint':0,'grid':0,'feeder_cases':0,'max_weight_sum_residual':0.,'max_floor_violation':0.,'max_metric_difference':0.}
 def check(p,lo,k):
  assert len(p)==k and p.min()>=lo-1e-9;z=abs(p.sum()-1);assert z<1e-9;stats['max_weight_sum_residual']=max(stats['max_weight_sum_residual'],z)
 def diff(*pairs):
  z=max(abs(float(a)-float(b)) for a,b in pairs);assert z<1e-8,z;stats['max_metric_difference']=max(stats['max_metric_difference'],z)
 def bound(e,t):
  z=max(0.,e-t);assert z<1e-9;stats['max_floor_violation']=max(stats['max_floor_violation'],z)
 for source in SRC:
  for fold in ['0','1','chron']:
   if fold=='chron':
    df=pd.read_csv(DATA/f'{source}.csv');dc=next(c for c in ['date','solar_day','date_utc'] if c in df);df=df.sort_values(dc).reset_index(drop=True);date=pd.to_datetime(df[dc]);X=df.select_dtypes('number').to_numpy(float);tr=np.arange(int(.7*len(X)));te=np.arange(len(tr),len(X));A,B=X[tr],X[te]
   else:date,X,A,B,tr,te=train_test(source,int(fold))
   lo=1/len(A);lookup={str(date.iloc[i].date()):z for z,i in enumerate(tr)};E,F=fixed_events(A,B);b=E.mean(0);bt=F.mean(0);D,G,kt,tt,Kern=matrices(A,B);M,N,J,L,names=events6(A,B);m=M.mean(0);c=J.mean(0)
   def local(df):return df[(df.source==source)&(df.fold==fold)]
   for (k,method,strategy,rep),a in local(w).groupby(['K','method','strategy','rep']):
    R=np.array([lookup[x] for x in a.date]);p=a.p.to_numpy();assert len(set(R))==k;check(p,lo,k)
    if strategy.startswith('joint_'):
     eta=float(strategy[6:]);row=local(j).query('K==@k and method==@method and eta==@eta').iloc[0];bound(np.abs(p@M[R]-m).mean(),row.dM+eta);diff((np.abs(p@J[R]-c).mean(),row.j));stats['joint']+=1
    else:
     row=local(s).query('K==@k and method==@method and strategy==@strategy and rep==@rep').iloc[0];ev=np.abs(p@E[R]-b).mean();diff((ev,row.train_event),(np.abs(p@E[R]-bt).mean(),row.test_event),(p@G[np.ix_(R,R)]@p,row.train_mmd),(testmmd(Kern,kt,tt,R,p),row.test_mmd));
     if strategy!='free':bound(ev,row.floor+ETA)
     stats['pv_strategies']+=1
   if fold=='chron':continue
   for case in ['base','stress','mapping_only','load_only','sensitivity']:
    with np.load(DATA/f'daily_{source}_{case}.npz') as z: daily={k:z[k] for k in z.files}
    V=daily['v'][:,:,1:];SL=daily['slack'];rp=np.abs(np.diff(SL,axis=1)).max(1);rv=np.abs(np.diff(V,axis=1)).max((1,2));dur=(V>1.05).sum((1,2))/V.shape[2];vv=V.reshape(len(V),-1);GF,GM=signature(daily,np.quantile(rp[tr],.9),np.quantile(rv[tr],.9));gb=GF[tr].mean(0);gbt=GF[te].mean(0);refv=quant(vv[te],np.ones(vv[te].size));refr=quant(rp[te],np.ones(len(te)))
    for (k,method,weight),a in local(cw).query('case==@case').groupby(['K','method','weight']):
     R=np.array([lookup[x] for x in a.date]);p=a.p.to_numpy();assert len(set(R))==k;check(p,lo,k);row=local(cg).query('case==@case and K==@k and method==@method and weight==@weight').iloc[0];ev=np.abs(p@GF[tr[R]]-gb).mean();ee=np.abs(p@GF[tr[R]]-gbt);diff((ev,row.train_event),(ee.mean(),row.test_event),(abs(p@GM[tr[R],0]-GM[te,0].mean()),row.loss_mae),(abs(quant(rp[tr[R]],p)-refr),row.ramp95_mae),(abs(quant(vv[tr[R]],np.repeat(p/vv.shape[1],vv.shape[1]))-refv),row.v95_mae),(abs(p@dur[tr[R]]-dur[te].mean()),row.duration_mae),(testmmd(Kern,kt,tt,R,p),row.test_mmd));
     if weight!='MMD':bound(ev,row.train_floor+({'Event-LP':0,'Lexicographic':ETA,'Joint':.02}[weight]))
     stats['feeder_cases']+=1
    if case!='stress':continue
    for (k,method,weight,delta,lam),a in local(gw).groupby(['K','method','weight','delta','lam'],dropna=False):
     R=np.array([lookup[x] for x in a.date]);p=a.p.to_numpy();assert len(set(R))==k;check(p,lo,k);rows=local(gg).query('K==@k and method==@method and weight==@weight');row=rows.iloc[0] if weight=='MMD' else rows.query('delta==@delta and lam==@lam').iloc[0];ev=np.abs(p@GF[tr[R]]-gb).mean();ee=np.abs(p@GF[tr[R]]-gbt);diff((ev,row.train_event),(ee.mean(),row.test_event),(abs(p@GM[tr[R],0]-GM[te,0].mean()),row.loss_mae),(abs(quant(rp[tr[R]],p)-refr),row.ramp95_mae),(abs(quant(vv[tr[R]],np.repeat(p/vv.shape[1],vv.shape[1]))-refv),row.v95_mae),(abs(p@dur[tr[R]]-dur[te].mean()),row.overvoltage_duration_mae));
     if weight!='MMD':bound(ev,row.floor+delta)
     stats['grid']+=1
 assert stats['pv_strategies']==1776 and stats['joint']==270 and stats['grid']==336 and stats['feeder_cases']==480,stats
 (OUT/'r4_QA.json').write_text(json.dumps(stats,indent=2));print(stats)
if __name__=='__main__':main()
