"""Strict completeness screen and month/fold-matched sample-size controls.
Audit counts are historical provenance records, not independently reprocessed raw data.
"""
from r4 import *
from r2_experiments import components

def main():
 df=pd.read_csv(DATA/'Yulara.csv'); dates=pd.to_datetime(df.date); X=df.select_dtypes('number').to_numpy(float)
 aud=pd.read_csv(DATA/'yulara_day_schema_audit.csv'); assert len(aud)==len(df)*5 and aud.matched.all() and not aud.duplicated(['date','site']).any() and (aud.groupby('date').site.nunique()==5).all() and set(aud.date)==set(df.date)
 ok=df.date.map(aud.groupby('date').min_samples_per_hour.min().eq(12)).to_numpy(); assert ok.sum()==390
 month=dates.dt.strftime('%Y-%m').to_numpy(); blocks=((dates-dates.min()).dt.days//7).to_numpy()%4
 rows=[]; reps=[]; splits=[]; rng=np.random.default_rng(20261204)
 for fold in [0,1]:
  train=blocks!=fold; test=~train
  def matched(mask):
   idx=[]
   for m in sorted(set(month[mask])):
    pool=np.flatnonzero(mask&(month==m)); idx.extend(rng.choice(pool,int(np.sum(ok[pool])),replace=False))
   return np.array(sorted(idx),int)
  plans=[('Full',-1,np.flatnonzero(train),np.flatnonzero(test)),('Complete',-1,np.flatnonzero(train&ok),np.flatnonzero(test&ok))]+[('Matched',i,matched(train),matched(test)) for i in range(10)]
  for group,rep,tr,te in plans:
   A,B=X[tr],X[te]; n=len(A);lo=1/n
   E,F=fixed_events(A,B); _,FF=fixed_events(A,X[test]); b=E.mean(0);bt=F.mean(0); D,G,kt,tt,Ker=matrices(A,B); M,N,J,L,names=events6(A,B); c=J.mean(0);m=M.mean(0)
   for role,idx in [('train',tr),('test',te)]:
    for i in idx:splits.append(dict(fold=fold,group=group,rep=rep,date=df.date.iloc[i],role=role,complete=bool(ok[i])))
   for k in [6,10]:
    R0=pam(D,A,k,49); RS,_=search(D,E,R0,1.05*coverage(D,R0),'LexShell',0)
    for method,R in [('PAM',R0),('LexShell',RS)]:
     S=E[R]; d,pLP=floor4(S,b,lo); parts,dc,_=components(S,b,lo); assert abs(dc-d)<1e-8
     p0,res0,gap0=q4(G[np.ix_(R,R)],lo);pL,resL,gapL=q4(G[np.ix_(R,R)],lo,S,b,d+ETA,pLP)
     widths=[]
     for j in range(k):
      u=np.eye(k)[j];_,vmin=lp(u,S,b,d,lo);_,vmax=lp(-u,S,b,d,lo);widths.append(max(0,-vmax-vmin))
     W=np.mean(widths);dm,_=floor4(M[R],m,lo);dj,_=floor4(J[R],c,lo);jc,_=joint4(M[R],J[R],m,c,lo,dm+ETA)
     obj=G[np.ix_(R,R)]; f0=float(p0@obj@p0);fl=float(pL@obj@pL);fp=float(pLP@obj@pLP)
     rows.append(dict(group=group,rep=rep,fold=fold,K=k,method=method,n_train=n,n_test=len(B),floor=d,D1=parts[0],D2=parts[1],D3=parts[2],D4=parts[3],W=W,nonunique=W>1e-7,free=f0,lex=fl,lp=fp,intrinsic=fl-f0,selection=fp-fl,joint=dj,conditional=jc,extra=jc-dj,test_event=np.abs(pL@S-bt).mean(),full_test_event=np.abs(pL@S-FF.mean(0)).mean(),test_mmd=testmmd(Ker,kt,tt,R,pL),coverage=coverage(D,R),coverage_ratio=coverage(D,R)/coverage(D,R0),res=max(res0,resL),gap=max(gap0,gapL)))
     for i,pf,pe,pl in zip(R,p0,pLP,pL):reps.append(dict(group=group,rep=rep,fold=fold,K=k,method=method,date=df.date.iloc[tr[i]],p_free=pf,p_lp=pe,p_lex=pl))
   print(fold,group,rep,len(A),len(B),flush=True)
 x=pd.DataFrame(rows);x.to_csv(OUT/'segan_s4_quality.csv',index=False);pd.DataFrame(reps).to_csv(OUT/'segan_s4_quality_weights.csv',index=False);pd.DataFrame(splits).to_csv(OUT/'segan_s4_quality_splits.csv',index=False)
 means=x.groupby('group').mean(numeric_only=True);means['omission_share']=means.D1/means.floor;means['avoidable_share']=means.selection/(means.lp-means.free);means.to_csv(OUT/'segan_s4_quality_summary.csv')
 repeat=x.groupby(['group','rep']).mean(numeric_only=True);repeat['omission_share']=repeat.D1/repeat.floor;repeat['avoidable_share']=repeat.selection/(repeat.lp-repeat.free);repeat.to_csv(OUT/'segan_s4_quality_replicates.csv')
 repair=pd.read_csv(OUT/'segan_s2_repair.csv');check=pd.read_csv(OUT/'segan_s3_repair_search_verify.csv');key=['source','fold','K','method','case']; rr=repair.merge(check,on=key,validate='one_to_one');assert np.allclose(rr.new_ratio,rr.minimum_coverage/(rr.before_coverage/rr.old_ratio),atol=1e-10)
 budgets=pd.DataFrame([dict(allowance=a,count=int((rr.new_ratio<=1+a+1e-10).sum()),total=len(rr)) for a in [0,.01,.02,.03,.04,.05,.06,.10]]);budgets.to_csv(OUT/'segan_s4_budget.csv',index=False)
 print(means[['floor','omission_share','W','nonunique','free','lp','lex','avoidable_share','extra','test_event','full_test_event','test_mmd']].to_string());print(budgets.to_string(index=False));print('max residual',x.res.max(),'max gap',x.gap.max())
if __name__=='__main__':main()
