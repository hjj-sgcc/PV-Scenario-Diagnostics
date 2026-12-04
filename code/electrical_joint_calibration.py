"""Train-only joint electrical-event constrained MMD + continuous moments calibration.
Stress feeder only, using existing AC-flow cache. Same supports, same information budget.
No test-set choice of parameters and no PV-event budget in these comparisons.
"""
from pathlib import Path
import numpy as np,pandas as pd
from scipy.spatial.distance import cdist
from scipy.optimize import linprog,minimize
from r2_experiments import DATA,OUT,train_test,floor,mmd_test,support_frequency
L=5;DELTA=.02;LAMBDA_M=.25

def signature(data,training_ramp_cut=None,training_volt_ramp_cut=None):
    V=data['v'];SL=data['slack'];LOS=data['loss'];
    vmin=V[:,:,1:].min(axis=(1,2));vmax=V[:,:,1:].max(axis=(1,2));dailypr=np.abs(np.diff(SL,axis=1)).max(axis=1)
    vr=np.abs(np.diff(V[:,:,1:],axis=1)).max(axis=(1,2))
    f=np.c_[vmax>1.05,vmin<.95, SL.min(axis=1)<0, dailypr>training_ramp_cut,vr>training_volt_ramp_cut].astype(float)
    moments=np.c_[LOS.sum(axis=1),dailypr]
    return f,moments

def weighted_quantile(a,w,q):
    ids=np.argsort(a);return float(a[ids[np.searchsorted(np.cumsum(w[ids]),q,side='left')]])

def solve_joint(Es,b,G,Feat,lo,delta=DELTA):
    k=len(Es);L=len(b);f0,pLP=floor(Es,b,lo)
    # Feasible start: exact event LP minimizing L1, z=|error|+tiny
    z=np.abs(Es.T@pLP-b)
    x0=np.r_[pLP,z]
    # Gram already centred so squared MMD = pGp; same training kernel as previous panels
    K=G; K=(K+K.T)/2
    denom=max(1e-4,float(pLP@K@pLP))
    # Feat is normalized continuous variables in training std units; full training mean = 0
    H=Feat@Feat.T/Feat.shape[1]
    def fun(x):
        p=x[:k];return float(p@K@p/denom +LAMBDA_M*p@H@p)
    def jac(x):
        p=x[:k];return np.r_[2*K@p/denom+2*LAMBDA_M*H@p,np.zeros(L)]
    A=[];bub=[]
    # E.T p - b <= z ; -E.T p + b <=z ; mean z <= floor+DELTA
    A.extend([np.c_[Es.T,-np.eye(L)],np.c_[-Es.T,-np.eye(L)],np.c_[np.zeros((1,k)),np.ones((1,L))/L]])
    bub.extend([b,-b,[f0+delta]])
    mat=np.vstack(A);right=np.concatenate(bub)
    cons=[{'type':'eq','fun':lambda x:np.sum(x[:k])-1,'jac':lambda x:np.r_[np.ones(k),np.zeros(L)]},
          {'type':'ineq','fun':lambda x:right-mat@x,'jac':lambda x:-mat}]
    r=minimize(fun,x0,jac=jac,method='SLSQP',bounds=[(lo,1)]*k+[(0,None)]*L,
               constraints=cons, options={'maxiter':1300,'ftol':1e-11,'disp':False})
    if not r.success:
        r=minimize(fun,r.x,jac=jac,method='SLSQP',bounds=[(lo,1)]*k+[(0,None)]*L,
                   constraints=cons, options={'maxiter':1800,'ftol':1e-9,'disp':False})
    x=r.x;p=x[:k]
    resid=float(max(abs(p.sum()-1),max(0,lo-p.min()),max(0,np.abs(Es.T@p-b).mean()-(f0+delta))))
    # first order gap certificate on EXACT feasible p-polytope using epigraph z
    orc=linprog(np.r_[jac(x)[:k],np.zeros(L)],A_ub=mat,b_ub=right,
                A_eq=np.r_[np.ones(k),np.zeros(L)][None,:],b_eq=[1.],bounds=[(lo,1.)]*k+[(0,None)]*L,method='highs')
    gap=np.nan if not orc.success else max(0.,float(jac(x)[:k]@(p-orc.x[:k])))
    return p,f0,r.success,resid,gap

def main():
    panel=pd.read_csv(DATA/'calibration_panel_representatives.csv')
    rows=[]
    for source in ['GEFCom2014','Romania','Yulara']:
      with np.load(DATA/f'daily_{source}_stress.npz') as d:
        daily={key:d[key] for key in d.files}
      dates=pd.Series(pd.to_datetime(daily['dates']));V=daily['v'];SL=daily['slack'];
      p_ramp=np.abs(np.diff(SL,axis=1)).max(axis=1)
      v_ramp=np.abs(np.diff(V[:,:,1:],axis=1)).max(axis=(1,2))
      for fold in [0,1]:
        original,X,A,B,tr,te=train_test(source,fold)
        assert all(dates.iloc[i].date()==original.iloc[i].date() for i in range(len(dates)))
        tr_ramp_cut=float(np.quantile(p_ramp[tr],.90));tr_vr_cut=float(np.quantile(v_ramp[tr],.90))
        F,M=signature(daily,tr_ramp_cut,tr_vr_cut)
        Ft,Fb=F[tr],F[te];Mt,Mb=M[tr],M[te]
        b=Ft.mean(axis=0)
        sd=Mt.std(axis=0);sd=np.maximum(sd,1e-8)
        Z=(Mt-Mt.mean(axis=0))/sd
        dataX=A;d=cdist(A,A,'sqeuclidean');h=max(np.median(d[np.triu_indices(len(A),1)]),1e-12)
        kernel=np.exp(-d/h);mu=kernel.mean(axis=0);Kc=kernel-mu[:,None]-mu[None,:]+kernel.mean()
        Db=d/A.shape[1]
        # comparison support dates & original weights from frozen common MMD panel
        lookup={str(original.iloc[i].date()):j for j,i in enumerate(tr)}
        for k in [6,10]:
          for method,pname in [('PAM','PAM_freq'),('CCS-multi','M8_multi_0.05')]:
            sel=panel[(panel.source==source)&(panel.fold==fold)&(panel.K==k)&(panel.method==pname)&(panel.protocol=='common_MMD')]
            assert len(sel)==k, (source,fold,k,method,len(sel))
            R=np.array([lookup[x] for x in sel.date.astype(str)],int)
            p_mmd=sel.p.to_numpy(float)
            p_freq=support_frequency(Db,R)
            es=Ft[R]
            f0,p_event=floor(es,b,1/len(A))
            p_joint,fl,ok,resid,gap=solve_joint(es,b,Kc[np.ix_(R,R)],Z[R],1/len(A))
            for label,p in [('freq',p_freq),('MMD',p_mmd),('eventLP',p_event),('joint',p_joint)]:
                rows.append(dict(source=source,fold=fold,K=k,support=method,weight=label,
                          train_event_floor=f0,train_event_error=np.abs(es.T@p-b).mean(),
                          test_event_error=np.abs(es.T@p-Fb.mean(axis=0)).mean(),
                          test_loss_mean_abs=abs(p@Mt[R,0]-Mb[:,0].mean()),
                          test_feeder_ramp_p95_abs=abs(weighted_quantile(Mt[R,1],p,.95)-np.quantile(Mb[:,1],.95)),
                          test_loss_mean= float(p@Mt[R,0]), test_loss_reference=float(Mb[:,0].mean()),
                          test_mmd=mmd_test(A,B,R,p,h),effective_K=1/np.sum(p*p),
                          qp_success=ok if label=='joint' else None,
                          qp_constraint_residual=resid if label=='joint' else None,
                          qp_first_order_gap=gap if label=='joint' else None))
        print(source,fold,'done',flush=True)
    df=pd.DataFrame(rows);df.to_csv(OUT/'electrical_joint_stress_96.csv',index=False)
    print(df.groupby(['support','weight'])[['train_event_error','test_event_error','test_loss_mean_abs','test_feeder_ramp_p95_abs','test_mmd']].mean().round(5).to_string())
    print('joint',df[df.weight=='joint'][['qp_constraint_residual','qp_first_order_gap']].agg(['max','mean']).to_string())

if __name__=='__main__':main()
