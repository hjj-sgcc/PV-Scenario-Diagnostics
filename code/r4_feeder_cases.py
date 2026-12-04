"""Compare five existing feeder cases using unified empirical quantiles; no new AC solves."""
from r4 import *
from fidelity import lp_floor

def main():
 rows=[];wr=[]
 for source in SRC:
  for case in ['base','stress','mapping_only','load_only','sensitivity']:
   with np.load(DATA/f'daily_{source}_{case}.npz') as z: daily={k:z[k] for k in z.files}
   V=daily['v'][:,:,1:];SL=daily['slack'];rp=np.abs(np.diff(SL,axis=1)).max(1);rv=np.abs(np.diff(V,axis=1)).max((1,2));dur=(V>1.05).sum((1,2))/V.shape[2];vv=V.reshape(len(V),-1)
   for fold in [0,1]:
    date,X,A,B,tr,te=train_test(source,fold);assert np.all(pd.to_datetime(daily['dates'])==date)
    D,G,kt,tt,Kern=matrices(A,B);E,_=fixed_events(A,B);lo=1/len(A);GF,GM=signature(daily,np.quantile(rp[tr],.9),np.quantile(rv[tr],.9));gb=GF[tr].mean(0);gbt=GF[te].mean(0);refv=quant(vv[te],np.ones(vv[te].size));refr=quant(rp[te],np.ones(len(te)))
    Z=(GM[tr]-GM[tr].mean(0))/np.maximum(GM[tr].std(0),1e-8)
    for k in [6,10]:
     supp=baseline_supports(source,fold,k,date,tr,D,E)
     for method in ['PAM','CCS-multi']:
      R=supp[method];g=G[np.ix_(R,R)];S=GF[tr[R]];d,pg,_=lp_floor(S,gb,lo);m,pr,mg=q4(g,lo);p,pr,lg=q4(g,lo,S,gb,d+ETA,pg);den=max(m@g@m,1e-4);H=Z[R]@Z[R].T/Z.shape[1];pj,pr,jg=q4(g/den+.25*H,lo,S,gb,d+.02,pg)
      for label,ww,gap,delta in [('MMD',m,mg,None),('Event-LP',pg,0,0),('Lexicographic',p,lg,ETA),('Joint',pj,jg,.02)]:
       ev=np.abs(ww@S-gb).mean();err=np.abs(ww@S-gbt);assert abs(ww.sum()-1)<1e-9 and ww.min()>=lo-1e-9 and (delta is None or ev<=d+delta+1e-9)
       key=dict(source=source,case=case,fold=fold,K=k,method=method,weight=label)
       rows.append(dict(**key,train_event=ev,train_floor=d,gap=gap,test_event=err.mean(),loss_mae=abs(ww@GM[tr[R],0]-GM[te,0].mean()),ramp95_mae=abs(quant(rp[tr[R]],ww)-refr),v95_mae=abs(quant(vv[tr[R]],np.repeat(ww/vv.shape[1],vv.shape[1]))-refv),duration_mae=abs(ww@dur[tr[R]]-dur[te].mean()),test_mmd=testmmd(Kern,kt,tt,R,ww),**{f'event_{i}':x for i,x in enumerate(err)}))
       for i,w in zip(R,ww):wr.append(dict(**key,date=str(date.iloc[tr[i]].date()),p=w))
   print(source,case,'done',flush=True)
 pd.DataFrame(rows).to_csv(OUT/'r4_feeder_cases.csv',index=False);pd.DataFrame(wr).to_csv(OUT/'r4_feeder_case_weights.csv',index=False)
if __name__=='__main__':main()
