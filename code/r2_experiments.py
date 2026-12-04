"""Independent, train-only diagnostic follow-up; no post-hoc test selection.
Inputs: three frozen, prepared real-day matrices and published selected-day lists.
Each run is reproducible and writes all configurations, including unfavorable results.
"""
from pathlib import Path
import time
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
from fidelity import physical, stratified_shell

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data'; OUT=ROOT/'results';OUT.mkdir(exist_ok=True)
RANDOM_SEED=20261201
RANDOM_REPS=24

def fixed_events(A,B,levels=(.95,.90),signed=False):
    def f(X):
        if not signed:return physical(X)
        v=X.reshape(len(X),-1,24);e=v.mean(axis=2); dv=np.diff(v,axis=2);dvg=dv.mean(axis=1)
        return np.c_[-e.mean(axis=1),e.mean(axis=1),dv.max(axis=(1,2)),(-dv).max(axis=(1,2)),dvg.max(axis=1),(-dvg).max(axis=1),e.std(axis=1)]
    F=f(A);G=f(B);q=np.quantile(F,levels,axis=0)
    return np.column_stack([F>t for t in q]).astype(float),np.column_stack([G>t for t in q]).astype(float)

def floor(E,b,lo=0.):
    k,L=E.shape
    Q=np.eye(L)
    res=linprog(np.r_[np.zeros(k),np.ones(L)/L],A_ub=np.block([[E.T,-Q],[-E.T,-Q]]),b_ub=np.r_[b,-b],A_eq=np.r_[np.ones(k),np.zeros(L)][None,:],b_eq=[1.],bounds=[(lo,1.)]*k+[(0,None)]*L,method='highs')
    if not res.success:raise RuntimeError(res.message)
    return float(res.fun),res.x[:k]

def components(Es,b,lo):
    L=len(b);miss=float(b[(Es.sum(axis=0)==0)&(b>0)].sum()/L)
    groups=L//2
    fam=sum(floor(Es[:,[i,i+groups]],b[[i,i+groups]])[0] * 2/L for i in range(groups))
    d0,_=floor(Es,b,0.);dl,p= floor(Es,b,lo)
    arr=np.array([miss,fam-miss,d0-fam,dl-d0],float)
    if np.min(arr)<-1e-8:raise AssertionError((arr,miss,fam,d0,dl))
    if abs(sum(arr)-dl)>1e-7:raise AssertionError('bad decomposition')
    return arr,dl,p

def train_test(source,fold):
    df=pd.read_csv(DATA/f'{source}.csv');date=pd.to_datetime(df[next(c for c in ['date','solar_day','date_utc'] if c in df)]);X=df.select_dtypes('number').to_numpy(float)
    mask=((date-date.min()).dt.days//7).to_numpy()%4==fold
    return date,X,X[~mask],X[mask],np.flatnonzero(~mask),np.flatnonzero(mask)

def baseline_supports(source,fold,K,date,tr,D,E):
    out={}
    raw=pd.read_csv(DATA/'main_representatives.csv')
    mapping={'PAM':'PAM_freq','CCS-multi':'M8_multi_0.05','LexShell':'LexShell_validatedcal','M9Nested':'M9Nested_validatedcal'}
    lookup={str(date.iloc[i].date()):j for j,i in enumerate(tr)}
    panel=pd.read_csv(DATA/'calibration_panel_representatives.csv')
    panelmap={'PAM':'PAM_freq','CCS-multi':'M8_multi_0.05','LexShell':'LexShell','M9Nested':'M9Nested'}
    for name,method in mapping.items():
        tab=panel[(panel.source==source)&(panel.fold==fold)&(panel.K==K)&(panel.method==panelmap[name])&(panel.protocol=='common_MMD')]
        if len(tab)!=K:
            tab=raw[(raw.source==source)&(raw.fold==fold)&(raw.K==K)&(raw.method==method)]
        if len(tab)==K:
            R=np.array([lookup[day] for day in tab.date.astype(str)],int)
            if len(set(R))==K:out[name]=R
    out['Severity strata']=stratified_shell(D,E,K)
    return out

def support_frequency(D,R):
    nearest=np.argmin(D[:,R],axis=1)
    return np.bincount(nearest,minlength=len(R))/len(D)

def mmd_test(A,B,R,p,h):
    dyy=cdist(B,B,'sqeuclidean'); dyx=cdist(B,A[R],'sqeuclidean'); dxx=cdist(A[R],A[R],'sqeuclidean')
    return float(np.exp(-dyy/h).mean()-2*np.exp(-dyx/h).mean(axis=0)@p +p@np.exp(-dxx/h)@p)

def main():
    support_rows=[];shrink_rows=[];strata=[];sensitivity=[];rand_raw=[];timings=[]
    rng=np.random.default_rng(RANDOM_SEED)
    main_rs=pd.read_csv(DATA/'four_mechanisms_492.csv')
    # Descriptive stratification of the already audited 492 supports, no refitting.
    for (source,K),grp in main_rs.groupby(['source','K']):
        c=grp[['missing','within_family','cross_family','minimum_weight']].mean()
        tot=float(c.sum())
        strata.append({'source':source,'K':int(K),'supports':len(grp),'mean_floor':tot,**{f'share_{k}':float(c[k]/tot) if tot else np.nan for k in c.index}})
    for source in ['GEFCom2014','Romania','Yulara']:
      for fold in [0,1]:
        date,X,A,B,tr,te=train_test(source,fold)
        N=len(A);E,F=fixed_events(A,B);b=E.mean(axis=0);bt=F.mean(axis=0)
        shift=np.abs(b-bt).mean();D=cdist(A,A,'sqeuclidean')/A.shape[1]
        h=np.median(cdist(A,A,'sqeuclidean')[np.triu_indices(N,1)]);h=max(h,1e-12)
        for K in [6,10]:
          baselines=baseline_supports(source,fold,K,date,tr,D,E)
          for repetition in range(RANDOM_REPS):
            baselines[f'Random_{repetition:02d}']=rng.choice(N,size=K,replace=False)
          pam_cap=float(D[:,baselines['PAM']].min(axis=1).mean())*1.05
          for name,R in baselines.items():
            t0=time.perf_counter()
            Es=E[R];parts,d,lp=components(Es,b,1/N)
            freq=support_frequency(D,R)
            # Numerical safety: frequency >=1/N because every selected day is its own nearest representative.
            assert np.min(freq)>=1/N-1e-12
            cover=float(D[:,R].min(axis=1).mean())
            label='Random' if name.startswith('Random_') else name
            info=dict(source=source,fold=fold,K=K,method=label,rep=int(name.split('_')[1]) if label=='Random' else -1,n_train=N,n_test=len(B),
                    cover=cover,pam_5pct_cap=pam_cap,within_PAM_5pct_cap=bool(cover<=pam_cap+1e-10),event_shift=shift,train_floor=d,
                    D1=parts[0],D2=parts[1],D3=parts[2],D4=parts[3],missing_events=int(np.sum((Es.sum(axis=0)==0)&(b>0))))
            support_rows.append(info)
            # Train-only, predetermined regularization path. No selection using held-out error.
            for alpha in [0.,.25,.5,.75,1.]:
                p=(1-alpha)*freq+alpha*lp
                er=float(np.abs(p@Es-b).mean());test=float(np.abs(p@Es-bt).mean())
                shrink_rows.append({**{a:info[a] for a in ['source','fold','K','method','rep','event_shift','train_floor','cover']},
                                  'alpha':alpha,'train_mae':er,'test_mae':test,
                                  'effective_K':float(1/np.sum(p*p)),
                                  'mmd_test':mmd_test(A,B,R,p,h) if label!='Random' else np.nan})
            timings.append({'source':source,'fold':fold,'K':K,'method':label,'rep':info['rep'],'LP_seconds':time.perf_counter()-t0})
          # Threshold and directional-ramp sensitivity: ONLY frozen historical supports.
          for name,R in baselines.items():
            if name.startswith('Random'):continue
            for tag,levels,signed in [('p95_p90',(.95,.90),False),('p95_p80',(.95,.80),False),('p975_p90',(.975,.90),False),('signed_p95_p90',(.95,.90),True)]:
              Ev,Fv=fixed_events(A,B,levels=levels,signed=signed)
              arr,d,p=components(Ev[R],Ev.mean(axis=0),1/N)
              sensitivity.append({'source':source,'fold':fold,'K':K,'method':name,'event_protocol':tag,'L':Ev.shape[1],
                                  'floor':d,'D1':arr[0],'D2':arr[1],'D3':arr[2],'D4':arr[3],
                                  'test_mae_eventLP':np.abs(Ev[R].T@p-Fv.mean(axis=0)).mean(),
                                  'missing_count':int(np.sum(Ev[R].sum(0)==0))})
        print('completed',source,'fold',fold,flush=True)
    for name,rows in [('budget_source_stratification.csv',strata),('support_diagnostics_new.csv',support_rows),('weight_shrinkage_full.csv',shrink_rows),('event_definition_sensitivity.csv',sensitivity),('lp_runtime.csv',timings)]:pd.DataFrame(rows).to_csv(OUT/name,index=False)
    df=pd.DataFrame(support_rows);w=pd.DataFrame(shrink_rows)
    report={
        'sources':df.source.nunique(),'n_support_records':len(df),'new_random_supports':len(df[df.method=='Random']),
        'support_summary':df.groupby('method')[['train_floor','D1','D2','D3','D4','cover','within_PAM_5pct_cap','event_shift']].mean().round(7).to_dict('index'),
        'shrinkage_mae':w[w.method!='Random'].groupby(['method','alpha'])[['train_mae','test_mae','effective_K','mmd_test']].mean().round(7).reset_index().to_dict('records'),
        'sensitivity':pd.DataFrame(sensitivity).groupby(['event_protocol','method'])[['floor','D1','D2','D3','D4','test_mae_eventLP']].mean().round(7).reset_index().to_dict('records'),
    }
    import json
    (OUT/'SUMMARY.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))
    print('DONE',len(df),len(w),len(sensitivity),flush=True)

if __name__=='__main__':main()
