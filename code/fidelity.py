"""Coverage/event constrained real-day reduction; all inputs are training arrays.

Standard LP duality and convex calibration are used, without an originality claim.
The exchange search uses a declared fixed-weight short list, not full local optimality.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
from dataclasses import dataclass,field
from itertools import combinations
import time
import numpy as np
from scipy.optimize import linprog,minimize
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from scipy.optimize import linear_sum_assignment

TOL=1e-8

def physical(X):
    v=X.reshape(len(X),-1,24);e=v.mean(2)
    return np.c_[-e.mean(1),e.mean(1),np.abs(np.diff(v,axis=2)).max((1,2)),np.abs(np.diff(v.mean(1),axis=1)).max(1),e.std(1)]

def events(A,B):
    x,y=physical(A),physical(B);q=np.quantile(x,[.95,.90],axis=0)
    return np.column_stack([x>t for t in q]).astype(float),np.column_stack([y>t for t in q]).astype(float),q

def lp_floor(E,b,lo):
    k,l=E.shape;I=np.eye(l)
    ans=linprog(np.r_[np.zeros(k),np.ones(l)/l],A_ub=np.block([[E.T,-I],[-E.T,-I]]),b_ub=np.r_[b,-b],A_eq=np.r_[np.ones(k),np.zeros(l)][None],b_eq=[1.],bounds=[(lo,1)]*k+[(0,None)]*l,method='highs')
    if not ans.success:raise RuntimeError('LP failed: '+ans.message)
    p=ans.x[:k];w=-ans.ineqlin.marginals[:l]+ans.ineqlin.marginals[l:]
    assert np.max(np.abs(w))<=1/l+1e-8
    cert=dual_bound(E,b,lo,w)
    assert abs(cert-ans.fun)<1e-7 and abs(np.abs(p@E-b).mean()-ans.fun)<1e-7
    return float(ans.fun),p,w

def dual_bound(E,b,lo,w):
    dot=E@w
    return float(lo*dot.sum()+(1-len(E)*lo)*dot.min()-b@w)

def calibrate(G,R,lo,E=None,b=None,tau=None,p0=None):
    """Convex QP via sign cuts; every result includes primal and KKT residuals.

    Cutting planes impose the exact L1 epigraph without degenerate slack faces.
    If the solver fails, return failure rather than reporting an LP vertex as a QP.
    """
    k=len(R);A=G[np.ix_(R,R)];A=(A+A.T)/2
    p=np.ones(k)/k if p0 is None else p0.copy();cuts=[];rhs=[]
    if E is not None:
        floor,p,w=lp_floor(E,b,lo)
        if floor>tau+1e-9:return None,dict(status='event_infeasible',floor=floor)
        # Constraints use unit-norm signs; b and tau refer only to training.
        for s in [np.sign(p@E-b),np.ones(len(b)),-np.ones(len(b))]:
            cuts.append(E@s);rhs.append(float(b@s+len(b)*tau))
    scale=max(float(np.linalg.norm(A,2)),1e-4)
    solver_success=False;message='';steps=0
    for steps in range(1,35):
        M=np.array(cuts).reshape(-1,k);r=np.array(rhs)
        constraints=[{'type':'eq','fun':lambda q:q.sum()-1,'jac':lambda q:np.ones(k)}]
        if len(cuts):constraints.append({'type':'ineq','fun':lambda q:r-M@q,'jac':lambda q:-M})
        sol=minimize(lambda q:float(q@A@q)/scale,p,jac=lambda q:2*A@q/scale,method='SLSQP',bounds=[(lo,1)]*k,constraints=constraints,options={'ftol':1e-11,'maxiter':500})
        p=sol.x;message=sol.message;solver_success=bool(sol.success)
        residual=0. if E is None else float(np.abs(p@E-b).mean()-tau)
        if not solver_success:
            # Retry at a milder termination tolerance, preserving all constraints.
            sol=minimize(lambda q:float(q@A@q)/scale,p,jac=lambda q:2*A@q/scale,method='SLSQP',bounds=[(lo,1)]*k,constraints=constraints,options={'ftol':1e-9,'maxiter':1000})
            p=sol.x;message=sol.message;solver_success=bool(sol.success)
            residual=0. if E is None else float(np.abs(p@E-b).mean()-tau)
        if not solver_success:return None,dict(status='qp_failed',message=message,cut_steps=steps)
        if residual<=1e-9:break
        sign=np.sign(p@E-b);cut=E@sign;rr=float(b@sign+len(b)*tau)
        if any(np.array_equal(cut,c) and abs(rr-v)<1e-14 for c,v in zip(cuts,rhs)):
            return None,dict(status='qp_stalled',message=message,residual=residual)
        cuts.append(cut);rhs.append(rr)
    else:return None,dict(status='qp_cut_limit',residual=residual)
    primal=max(abs(p.sum()-1),max(0.,lo-p.min()),max(0.,residual))
    if primal>1e-7:return None,dict(status='qp_primal_failed',residual=primal)
    # Independent exact linear oracle over the full event polytope certifies QP.
    calls=0
    if E is not None:
        l=len(b);I=np.eye(l)
        MM=np.vstack([np.block([[E.T,-I],[-E.T,-I]]),np.r_[np.zeros(k),np.ones(l)][None]])
        rr=np.r_[b,-b,l*tau];eq=np.r_[np.ones(k),np.zeros(l)][None]
    for fw in range(1001):
        grad=2*A@p
        if E is None:
            cert=linprog(grad,A_eq=np.ones((1,k)),b_eq=[1],bounds=[(lo,1)]*k,method='highs')
        else:
            cert=linprog(np.r_[grad,np.zeros(l)],A_ub=MM,b_ub=rr,A_eq=eq,b_eq=[1],bounds=[(lo,1)]*k+[(0,None)]*l,method='highs')
        calls+=1
        if not cert.success:return None,dict(status='qp_kkt_lp_failed',message=cert.message)
        gap=float(grad@p-cert.fun)
        if gap<=2e-6:break
        direction=cert.x[:k]-p;curvature=float(direction@A@direction)
        alpha=min(1.,max(0.,gap/max(2*curvature,1e-30)))
        p+=alpha*direction
    else:return None,dict(status='qp_kkt_failed',gap=gap)
    assert abs(p.sum()-1)<1e-7 and p.min()>=lo-1e-8
    if E is not None:assert np.abs(p@E-b).mean()<=tau+1e-7
    return p,dict(status='ok',primal_residual=primal,kkt_gap=gap,cut_steps=steps,fw_refinements=fw,auxiliary_lp_calls=calls+int(E is not None),objective=float(p@A@p),message=message)

def coverage(D,R):return float(D[:,R].min(1).mean())
def frequency(D,R):return np.bincount(D[:,R].argmin(1),minlength=len(R))/len(D)

def pam(D,X,k,seed):
    km=KMeans(n_clusters=k,n_init=5,random_state=seed).fit(X)
    _,R=linear_sum_assignment(cdist(km.cluster_centers_,X,'sqeuclidean'))
    for it in range(25):
        current=coverage(D,R);best=(current,-1,-1)
        d=D[:,R]
        for j in range(k):
            c=np.minimum(np.delete(d,j,1).min(1)[:,None],D).mean(0);c[R]=np.inf;i=int(c.argmin())
            if c[i]<best[0]-1e-10:best=(float(c[i]),j,i)
        if best[1]<0:break
        R[best[1]]=best[2]
    return R

@dataclass
class FloorCache:
    E:np.ndarray
    lo:float
    b:np.ndarray=field(init=False)
    cache:dict=field(default_factory=dict)
    duals:list=field(default_factory=list)
    lp_calls:int=0
    screened:int=0
    def __post_init__(self):self.b=self.E.mean(0)
    def key(self,R):return tuple(sorted(tuple(x) for x in self.E[R].astype(int)))
    def get(self,R,tau=None,screen=False):
        key=self.key(R);e=np.array(key,float)
        if key in self.cache:return self.cache[key]
        if screen and self.duals:
            W=np.array(self.duals);dot=e@W.T
            bound=self.lo*dot.sum(0)+(1-len(R)*self.lo)*dot.min(0)-W@self.b
            if bound.max()>tau+1e-8:self.screened+=1;return None
        value,p,w=lp_floor(e,self.b,self.lo);self.lp_calls+=1
        self.cache[key]=value
        if not any(np.max(np.abs(w-z))<1e-10 for z in self.duals):self.duals.append(w)
        return value

def floor_start(D,E,R0,cap,maxit=12):
    fc=FloorCache(E,1/len(D));R=R0.copy();cur=fc.get(R)
    signatures=np.unique(E,axis=0)
    for it in range(maxit):
        best=None;bestkey=(round(cur,12),np.inf);d=D[:,R]
        for j in range(len(R)):
            c=np.minimum(np.delete(d,j,1).min(1)[:,None],D).mean(0);c[R]=np.inf
            for sig in signatures:
                ids=np.flatnonzero((E==sig).all(1)&(c<=cap+1e-12))
                if not len(ids):continue
                i=int(ids[np.argmin(c[ids])]);r=R.copy();r[j]=i;v=fc.get(r)
                key=(round(v,12),float(c[i]),j,i)
                if v<cur-1e-10 and key[:2]<bestkey:bestkey=key[:2];best=(r,v)
        if best is None:break
        R,cur=best
    return R,cur,fc.lp_calls

def constrained_search(D,G,E,Rstart,cap,tau,screen,shortlist=12,maxit=15):
    start=time.perf_counter();n=len(D);lo=1/n;R=Rstart.copy();fc=FloorCache(E,lo);qp_calls=0;aux_lp_calls=0
    floor=fc.get(R)
    if floor>tau+1e-9:return dict(status='unresolved',floor=floor,R=R,p=None,runtime_s=time.perf_counter()-start,lp_calls=fc.lp_calls,qp_calls=0,screened=0,path=[])
    p,info=calibrate(G,R,lo,E[R],fc.b,tau);qp_calls+=1;aux_lp_calls+=info.get('auxiliary_lp_calls',1)
    if p is None:return dict(status=info['status'],R=R,p=None,runtime_s=time.perf_counter()-start,lp_calls=fc.lp_calls,qp_calls=qp_calls,screened=0,path=[],failure_reason=str(info))
    value=info['objective'];path=[];stop='iteration_limit';candidate_count=0;failed_qps=[]
    for it in range(maxit):
        candidates=[];d=D[:,R];gd=G[:,R]@p
        for j in range(len(R)):
            cov=np.minimum(np.delete(d,j,1).min(1)[:,None],D).mean(0)
            score=2*p[j]*(gd-p[j]*G[:,R[j]])+p[j]**2*G.diagonal()
            delta=score-score[R[j]];delta[R]=np.inf;delta[cov>cap+1e-12]=np.inf
            for i in np.flatnonzero(np.isfinite(delta)):candidates.append((float(delta[i]),j,int(i)))
        candidates.sort(key=lambda x:(x[0],x[1],x[2]));candidates=candidates[:shortlist]
        best=None;bestval=value
        for delta,j,i in candidates:
            candidate_count+=1;r=R.copy();r[j]=i
            f=fc.get(r,tau,screen)
            if f is None or f>tau+1e-9:continue
            q,qi=calibrate(G,r,lo,E[r],fc.b,tau,p);qp_calls+=1;aux_lp_calls+=qi.get('auxiliary_lp_calls',1)
            if q is None:failed_qps.append(dict(iteration=it,j=j,i=i,reason=str(qi)));continue
            if qi['objective']<bestval-1e-9:bestval=qi['objective'];best=(r,q,j,i,qi)
        if best is None:stop='shortlist_no_improvement';break
        R,p,j,i,info=best;path.append((j,i));value=bestval
        assert coverage(D,R)<=cap+1e-9 and np.abs(p@E[R]-fc.b).mean()<=tau+1e-7
    return dict(status='ok',R=R,p=p,runtime_s=time.perf_counter()-start,event_lp_calls=fc.lp_calls,lp_calls=fc.lp_calls+aux_lp_calls,qp_calls=qp_calls,auxiliary_lp_calls=aux_lp_calls,screened=fc.screened,path=path,objective=value,event_floor=fc.get(R),candidate_count=candidate_count,stop=stop,kkt_gap=info['kkt_gap'],candidate_qp_failures=len(failed_qps),failed_qps=failed_qps)

def forward_reduce(D,k):
    """Fast forward selection for equal-mass Kantorovich cost, original distances."""
    cost=np.sqrt(np.maximum(D,0));R=[];best=np.full(len(D),np.inf)
    for _ in range(k):
        val=np.minimum(best[:,None],cost).mean(0);val[R]=np.inf;j=int(np.argmin(val));R.append(j);best=np.minimum(best,cost[:,j])
    return np.array(R)

def stratified_shell(D,E,k):
    severity=E[:,:5].sum(1)*2+(E[:,5:]-E[:,:5]).sum(1)
    # Fixed equal-count severity strata, medoid in each; all strata nonempty.
    order=np.argsort(severity,kind='stable');R=[]
    for ids in np.array_split(order,k):R.append(int(ids[np.argmin(D[np.ix_(ids,ids)].mean(1))]))
    return np.array(R)
