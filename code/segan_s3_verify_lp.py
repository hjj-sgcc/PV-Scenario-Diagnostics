"""Re-solve exact LP widths, joint minima, and critical feasibility from archived dates."""
from segan_s2 import *
import json
ranges=pd.read_csv(OUT/'r4_ranges.csv',dtype={'fold':str});joint=pd.read_csv(OUT/'r4_joint.csv',dtype={'fold':str});reps=pd.read_csv(OUT/'r3_representatives.csv',dtype={'fold':str});critical_rows=pd.read_csv(OUT/'segan_s1_critical.csv');n=0;nonunique=0;wmax=0.;jmax=0.;positive=0;inter=0;critical_count=0;failed=0
for source in SRC:
 for fold in ['0','1','chron']:
  date,X,*_=train_test(source,0)
  if fold=='chron':tr=np.arange(int(.7*len(X)));te=np.arange(len(tr),len(X));A=X[tr];B=X[te]
  else:date,X,A,B,tr,te=train_test(source,int(fold))
  E,_=fixed_events(A,B);M,N,J,L,_=events6(A,B);b=E.mean(0);m=M.mean(0);c=J.mean(0);lo=1/len(A);lookup={str(date.iloc[i].date()):i0 for i0,i in enumerate(tr)}
  for (k,method),a in ranges[(ranges.source==source)&(ranges.fold==fold)].groupby(['K','method']):
   R=np.array([lookup[x] for x in a.date]);assert len(R)==k;S=E[R];d,_=floor4(S,b,lo);widths=[]
   for i,row in enumerate(a.itertuples()):
    u=np.eye(k)[i];p1,_=lp(u,S,b,d,lo);p2,_=lp(-u,S,b,d,lo);p3,_=lp(u,S,b,d+ETA,lo);p4,_=lp(-u,S,b,d+ETA,lo);wmax=max(wmax,abs(p1[i]-row.pmin_exact),abs(p2[i]-row.pmax_exact),abs(p3[i]-row.pmin),abs(p4[i]-row.pmax));widths.append(p2[i]-p1[i]);n+=4
   if fold!='chron':inter+=1;nonunique+=int(np.mean(widths)>1e-7)
   dm,_=floor4(M[R],m,lo);dj,_=floor4(J[R],c,lo)
   for row in joint[(joint.source==source)&(joint.fold==fold)&(joint.K==k)&(joint.method==method)].itertuples():
    j,_=joint4(M[R],J[R],m,c,lo,dm+row.eta);jmax=max(jmax,abs(dm-row.dM),abs(dj-row.dJ),abs(j-row.j));positive+=int(fold!='chron' and row.eta<1e-7 and j-dj>1e-6)
  if fold=='chron':continue
  for case in CASES:
   with np.load(DATA/f'daily_{source}_{case}.npz') as z:daily=dict(z)
   V=daily['v'][:,:,1:];rp=abs(np.diff(daily['slack'],axis=1)).max(1);rv=abs(np.diff(V,axis=1)).max((1,2));F,_=signature(daily,np.quantile(rp[tr],.9),np.quantile(rv[tr],.9));gb=F[tr].mean(0)
   for row in critical_rows[(critical_rows.source==source)&(critical_rows.fold==int(fold))&(critical_rows.case==case)].itertuples():
    a=reps[(reps.source==source)&(reps.fold==fold)&(reps.K==row.K)&(reps.method==row.method)&(reps.weight=='freq')];R=np.array([lookup[x] for x in a.date]);S=F[tr[R]];d,_=floor4(S,gb,lo);assert abs(d-row.train_floor)<1e-10;f=feasible(S,gb,lo,d+DELTA);assert f==row.critical_feasible;failed+=int(not f);critical_count+=1
assert inter==48 and nonunique==46 and positive==44 and failed==15 and critical_count==120 and wmax<1e-7 and jmax<1e-8
out=dict(coordinate_LP_solves=n,interleaved_nonunique=nonunique,interleaved_supports=inter,positive_joint_gaps=positive,critical_tests=critical_count,critical_failures=failed,max_coordinate_difference=wmax,max_joint_difference=jmax)
(OUT/'segan_s3_LP_QA.json').write_text(json.dumps(out,indent=2));print(out)
