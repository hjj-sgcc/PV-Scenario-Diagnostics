from segan_s3 import *
rows=[]
for row in pd.read_csv(OUT/'segan_s2_repair.csv').itertuples(index=False):
 c=context(row.source,row.fold,row.case); w=pd.read_csv(OUT/'segan_s3_repair_control_weights.csv');w=w[w.weight=='Original / mean'];key={k:getattr(row,k) for k in KEY}
 for k,v in key.items():w=w[w[k]==v]
 R=np.array([c['lookup'][x] for x in w.date]); S=c['F'][c['tr'][R]][:,CRIT]; b=c['gb'][CRIT]; lo=c['lo']; K=len(R); lower=lo*S.sum(0)+(1-K*lo)*S.min(0);upper=lo*S.sum(0)+(1-K*lo)*S.max(0); eps=.02
 individually=(lower<=b+eps+1e-10)&(upper>=b-eps-1e-10)
 A=S.T;res=linprog(np.zeros(K),A_ub=np.r_[A,-A],b_ub=np.r_[b+eps,-b+eps],A_eq=np.ones((1,K)),b_eq=[1],bounds=[(lo,1)]*K,method='highs'); omit=((S.sum(0)==0)&(b>eps+1e-10)).any()
 rows.append(dict(**key,omit=omit,individually=bool(individually.all()),joint_feasible=res.success,b_over=b[0],b_reverse=b[1],over_min=lower[0],over_max=upper[0],reverse_min=lower[1],reverse_max=upper[1],signature_counts=';'.join(f'{x[0]}{x[1]}:{sum((S==x).all(1))}' for x in np.unique(S,axis=0).astype(int))))
q=pd.DataFrame(rows);q.to_csv(OUT/'s8_final_critical_diagnosis.csv',index=False);print(q.to_string(index=False));print(q.groupby(['omit','individually','joint_feasible']).size())
