"""S3 audit and paired controls. Frozen S2 supports, input data and AC caches only."""
from segan_s2 import *
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
KEY=['source','fold','K','method','case']
def context(source,fold,case):
 date,X,A,B,tr,te=train_test(source,int(fold)); D,G,kt,tt,Kern=matrices(A,B); E,_=fixed_events(A,B)
 with np.load(DATA/f'daily_{source}_{case}.npz') as z: daily=dict(z)
 assert np.all(pd.to_datetime(daily['dates'])==date)
 V=daily['v'][:,:,1:];rp=abs(np.diff(daily['slack'],axis=1)).max(1);rv=abs(np.diff(V,axis=1)).max((1,2));F,M=signature(daily,np.quantile(rp[tr],.9),np.quantile(rv[tr],.9));gb=F[tr].mean(0);bt=F[te].mean(0);lo=1/len(A);lookup={str(date.iloc[i].date()):j for j,i in enumerate(tr)}
 return locals()
def minmax(G,S,b,lo,tau):
 k,L=S.shape;A,r=epigraph(S,b,tau);C=S[:,CRIT].T;bc=b[CRIT];m=len(C)
 a=np.vstack([np.c_[A,np.zeros(len(A))],np.c_[C,np.zeros((m,L)),-np.ones(m)],np.c_[-C,np.zeros((m,L)),-np.ones(m)]]);r=np.r_[r,bc,-bc];eq=np.r_[np.ones(k),np.zeros(L+1)];z=linprog(np.r_[np.zeros(k+L),1],A_ub=a,b_ub=r,A_eq=eq[None],b_eq=[1],bounds=[(lo,1)]*k+[(0,None)]*(L+1),method='highs',options=OPT);assert z.success
 # Minimize MMD on the near-minimax face, without changing frozen mean tolerance.
 t=z.fun+ETA; a2=np.vstack([A,np.c_[C,np.zeros((m,L))],np.c_[-C,np.zeros((m,L))]]); r2=np.r_[r[:len(A)],bc+t,-bc+t];eq=eq[:-1];bounds=[(lo,1)]*k+[(0,None)]*L;H=G/max(np.linalg.norm(G,2),1e-4);cons=[{'type':'eq','fun':lambda x:eq@x-1,'jac':lambda x:eq},{'type':'ineq','fun':lambda x:r2-a2@x,'jac':lambda x:-a2}];sol=minimize(lambda x:x[:k]@H@x[:k],z.x[:-1],jac=lambda x:np.r_[2*H@x[:k],np.zeros(L)],method='SLSQP',constraints=cons,bounds=bounds,options={'ftol':1e-14,'maxiter':1500});p=sol.x[:k];x=np.r_[p,abs(p@S-b)];res=max(abs(p.sum()-1),max(0,lo-p.min()),max(0,(a2@x-r2).max()));grad=np.r_[2*G@p,np.zeros(L)];o=linprog(grad,A_ub=a2,b_ub=r2,A_eq=eq[None],b_eq=[1],bounds=bounds,method='highs',options=OPT);assert o.success;gap=max(0,grad@x-o.fun);assert res<1e-8 and gap<3e-6,(res,gap,sol.message);return p,float(z.fun),res,gap

def main():
 reps=pd.read_csv(OUT/'segan_s2_repair.csv');rw=pd.read_csv(OUT/'segan_s2_repair_weights.csv');orig=pd.read_csv(OUT/'segan_s1_weights.csv');bd=pd.read_csv(OUT/'segan_s2_boundary.csv');bw=pd.read_csv(OUT/'segan_s2_boundary_weights.csv');trials=pd.read_csv(OUT/'segan_s2_boundary_trials.csv');settings=pd.read_csv(OUT/'segan_s2_boundary_settings.csv');rows=[];ws=[];bounds=[];witness=[]
 for row in reps.itertuples(index=False):
  key={k:getattr(row,k) for k in KEY};c=context(row.source,row.fold,row.case);D,G,F,gb,bt,lo,lookup,tr,te,M,rp,Kern,kt,tt,date=[c[n] for n in ['D','G','F','gb','bt','lo','lookup','tr','te','M','rp','Kern','kt','tt','date']]
  def filt(d):
   for k,v in key.items():d=d[d[k]==v]
   return d
  a=filt(orig);a=a[a.weight=='Grid average tolerance'];b=filt(rw);R=np.array([lookup[x] for x in a.date]);Q=np.array([lookup[x] for x in b.date]);p=a.p.to_numpy();q=b.p.to_numpy();assert len(R)==len(Q)==row.K and len(set(R)^set(Q))==2
  S=F[tr[R]];T=F[tr[Q]];assert not feasible(S,gb,lo,row.tau) and feasible(T,gb,lo,row.tau)
  # Independently check the exact minimum-coverage exchange over all candidates, grouping identical signatures.
  pats=(F[tr]@(2**np.arange(5))).astype(int);best=np.inf;mem={}
  for j in range(row.K):
   cov=np.minimum(D[:,np.delete(R,j)].min(1)[:,None],D).mean(0);cov[R]=np.inf
   for pat in np.unique(pats):
    ids=np.flatnonzero((pats==pat)&np.isfinite(cov));
    if not len(ids):continue
    i=ids[np.argmin(cov[ids])];rr=R.copy();rr[j]=i;sk=tuple(sorted(pats[rr]));
    if sk not in mem:mem[sk]=feasible(F[tr[rr]],gb,lo,row.tau)
    if mem[sk]:best=min(best,cov[i])
  assert abs(best-row.after_coverage)<1e-10
  witness.append(dict(**key,minimum_coverage=best,stored_coverage=row.after_coverage,signature_lps=len(mem),within_cap=row.within_cap))
  pp,mn,res,gap=minmax(G[np.ix_(R,R)],S,gb,lo,row.tau);dg,pg=floor4(T,gb,lo);qa,res2,gap2=q4(G[np.ix_(Q,Q)],lo,T,gb,row.tau,pg)
  for label,rr,v,cert in [('Original / mean',R,p,None),('Original / minimax',R,pp,mn),('Repaired / mean',Q,qa,None),('Repaired / critical',Q,q,None)]:
   pred=v@F[tr[rr]];aerr=abs(pred-gb);err=abs(pred-bt);z=dict(**key,within_cap=row.within_cap,weight=label,train_max=aerr[CRIT].max(),train_mean=aerr.mean(),test_max=err[CRIT].max(),test_event=err.mean(),over_error=err[0],reverse_error=err[2],loss_mae=abs(v@M[tr[rr],0]-M[te,0].mean()),ramp95_mae=abs(quant(rp[tr[rr]],v)-quant(rp[te],np.ones(len(te)))),test_mmd=testmmd(Kern,kt,tt,rr,v),minimax_floor=cert,coverage=D[:,rr].min(1).mean());assert z['train_mean']<=row.tau+1e-8
   if label=='Original / mean':assert abs(z['test_max']-row.before_test_critical)<1e-10
   if label=='Repaired / critical':assert abs(z['test_max']-row.after_test_critical)<1e-10
   rows.append(z);ws.extend(dict(**key,weight=label,date=str(date.iloc[tr[i]].date()),p=w) for i,w in zip(rr,v))
 for (source,fold),group in bd.groupby(['source','fold']):
  c=context(source,fold,'boundary_fold'+str(fold));date,tr,te,F,lo,lookup=[c[n] for n in ['date','tr','te','F','lo','lookup']];gb=F[tr,0].mean();bt=F[te,0].mean();s=settings[(settings.source==source)&(settings.fold==fold)].iloc[0];tt=trials[(trials.source==source)&(trials.fold==fold)];best=min((abs(x.train_over-.05),x.rho,x.train_over) for x in tt.itertuples());assert abs(s.rho-best[1])<1e-12 and abs(gb-best[2])<1e-12 and abs(bt-s.test_rate)<1e-12
  for row in group.itertuples(index=False):
   w=bw[(bw.source==source)&(bw.fold==fold)&(bw.K==row.K)&(bw.method==row.method)&(bw.weight==row.weight)];R=np.array([lookup[x] for x in w.date]);e=F[tr[R],0];p=w.p.to_numpy();r=p@e;assert abs(r-row.over_pred)<1e-10;mi=lo*e.sum()+(1-len(e)*lo)*e.min();ma=lo*e.sum()+(1-len(e)*lo)*e.max()
   for beta in [.01,.05,.10]:
    fp=bool(r<=beta+1e-12<bt);kind=('Omitted' if e.sum()==0 else 'Upper bound' if ma<=beta+1e-12 else 'Weight allocation') if fp else 'Not false pass';bounds.append(dict(source=source,fold=fold,K=row.K,method=row.method,weight=row.weight,beta=beta,train_rate=gb,test_rate=bt,pred=r,rmin=mi,rmax=ma,selected_positive=int(e.sum()),false_pass=fp,kind=kind,train_below_test_above=bool(gb<=beta+1e-12<bt)))
 a=pd.DataFrame(rows);a.to_csv(OUT/'segan_s3_repair_controls.csv',index=False);pd.DataFrame(ws).to_csv(OUT/'segan_s3_repair_control_weights.csv',index=False);pd.DataFrame(witness).to_csv(OUT/'segan_s3_repair_search_verify.csv',index=False);d=pd.DataFrame(bounds);d.to_csv(OUT/'segan_s3_boundary_attribution.csv',index=False);s=a[a.within_cap].groupby('weight')[['train_max','test_max','test_event','over_error','reverse_error','loss_mae','ramp95_mae','test_mmd']].mean();s.to_csv(OUT/'segan_s3_repair_summary.csv');print(s.to_string());print(d[d.false_pass & (d.beta==.05)].groupby(['weight','kind']).size());print(d[d.false_pass & (d.beta==.05)].groupby('weight').train_below_test_above.sum());z=reps[reps.within_cap].copy();z['difference']=z.after_test_critical-z.before_test_critical;print(z[KEY+['before_test_critical','after_test_critical','difference']].to_string(index=False));print('improved',sum(z.difference<-1e-10),'median/min/max',z.difference.median(),z.difference.min(),z.difference.max());print('outside',reps[~reps.within_cap][KEY+['new_ratio']].to_string(index=False));print('train shift unique',d[(d.beta==.05)&(d.weight=='Grid Lexicographic')].train_below_test_above.sum())
 # paired plot, all 12 actual settings, sorted by source/fold/K/method/case, identity line
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False});fig,ax=plt.subplots(figsize=(4.6,3.05),layout='constrained');colors={'GEFCom2014':'#236589','Romania':'#bb6a35','Yulara':'#427b6b'};mx=100*max(z.before_test_critical.max(),z.after_test_critical.max())*1.06;ax.plot([0,mx],[0,mx],ls='--',color='#888888',lw=.9); 
 for src,g in z.groupby('source'):
  ax.scatter(100*g.before_test_critical,100*g.after_test_critical,s=40,facecolors=colors[src],edgecolors='white',linewidths=.5,label=src,alpha=.9)
  for (x,y),n in g.assign(x=g.before_test_critical.round(4),y=g.after_test_critical.round(4)).groupby(['x','y']).size().items():
   if n>1:ax.annotate(f'×{n}',(100*x,100*y),xytext=(4,4),textcoords='offset points',fontsize=8,color=colors[src])
 ax.set(xlim=(0,mx),ylim=(-.6,mx),xlabel='Before repair (percentage points)',ylabel='After repair (percentage points)');ax.set_aspect('equal');ax.grid(alpha=.18);ax.legend(frameon=False,loc='upper left');fig.savefig(ROOT_FIG/'repair_paired.pdf');plt.close(fig)
if __name__=='__main__':
 from pathlib import Path
 ROOT_FIG=Path(__file__).resolve().parents[1]/'figures_s3';ROOT_FIG.mkdir(exist_ok=True);main()
