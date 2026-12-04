"""Independent re-evaluation of serialized S1 weights against frozen inputs and AC cache."""
from r4 import *
from r2_experiments import support_frequency
import json
from segan_s1 import CASES,BETAS,CRIT,DELTA,TOL

def main():
 rows=pd.read_csv(OUT/'segan_s1_grid.csv'); ws=pd.read_csv(OUT/'segan_s1_weights.csv'); chk=pd.read_csv(OUT/'segan_s1_critical.csv'); scan=pd.read_csv(OUT/'segan_s1_risk_scan.csv'); key=['source','case','fold','K','method','weight']; assert not rows.duplicated(key).any(); assert len(rows)==945 and len(chk)==120 and int(chk.critical_feasible.sum())==105; assert len(scan)==len(rows)*19
 rdict={tuple(r[k] for k in key):r for _,r in rows.iterrows()}; groups=ws.groupby(key,sort=False); checks=chk.set_index(key[:-1]); maxerr=0.; maxweight=0.; verified=0; maxexcess=0.; scanerr=0
 for source in SRC:
  for case in CASES:
   with np.load(DATA/f'daily_{source}_{case}.npz') as zz:daily={k:zz[k] for k in zz.files}
   V=daily['v'][:,:,1:];SL=daily['slack'];rp=np.abs(np.diff(SL,axis=1)).max(1);rv=np.abs(np.diff(V,axis=1)).max((1,2));dur=(V>1.05).sum((1,2))/V.shape[2];vv=V.reshape(len(V),-1)
   for fold in [0,1]:
    date,X,A,B,tr,te=train_test(source,fold); assert np.all(pd.to_datetime(daily['dates'])==date); lookup={str(date.iloc[i].date()):j for j,i in enumerate(tr)}
    D,G,kt,tt,Kern=matrices(A,B); E,_=fixed_events(A,B); b=E.mean(0); lo=1/len(A);F,M=signature(daily,np.quantile(rp[tr],.9),np.quantile(rv[tr],.9));gb=F[tr].mean(0);bt=F[te].mean(0);refv=quant(vv[te],np.ones(vv[te].size));refr=quant(rp[te],np.ones(len(te)))
    for k in [6,10]:
     supp=baseline_supports(source,fold,k,date,tr,D,E)
     for method in ['PAM','CCS-multi']:
      R0=supp[method]; S0=F[tr[R0]]; d,_=floor4(S0,gb,lo); dp,_=floor4(E[R0],b,lo); assert abs(checks.loc[(source,case,fold,k,method),'train_floor']-d)<1e-9
      for lab in ['Frequency','Free MMD','PV Event-LP','PV Lexicographic','Grid Event-LP','Grid Lexicographic','Grid average tolerance','Grid critical tolerance']:
       kk=(source,case,fold,k,method,lab)
       if kk not in rdict:
        assert lab=='Grid critical tolerance' and not bool(checks.loc[kk[:-1],'critical_feasible']);continue
       r=rdict[kk];g=groups.get_group(kk); R=np.array([lookup[day] for day in g.date],int);p=g.p.to_numpy();assert len(R)==k and len(set(R))==k and set(R)==set(R0);maxweight=max(maxweight,abs(p.sum()-1),max(0.,lo-p.min()));S=F[tr[R]];pr=p@S;er=np.abs(pr-bt);tv=np.abs(p@S-gb).mean();fp=((pr[0]<=BETAS+1e-12)&(bt[0]>BETAS+1e-12));fa=((pr[0]>BETAS+1e-12)&(bt[0]<=BETAS+1e-12));v95=quant(vv[tr[R]],np.repeat(p/vv.shape[1],vv.shape[1]));
       vals={'train_grid_mae':tv,'test_event':er.mean(),'critical_mae':er[CRIT].mean(),'critical_max':er[CRIT].max(),'train_mmd':p@G[np.ix_(R,R)]@p,'test_mmd':testmmd(Kern,kt,tt,R,p),'loss_mae':abs(p@M[tr[R],0]-M[te,0].mean()),'ramp95_mae':abs(quant(rp[tr[R]],p)-refr),'v95_mae':abs(v95-refv),'duration_mae':abs(p@dur[tr[R]]-dur[te].mean()),'overvoltage_ref':bt[0],'overvoltage_pred':pr[0],'reverse_ref':bt[2],'reverse_pred':pr[2],'false_pass':fp.sum(),'false_alarm':fa.sum(),'unsafe':(bt[0]>BETAS+1e-12).sum(),'safe':(bt[0]<=BETAS+1e-12).sum(),**{f'event_{i}':x for i,x in enumerate(er)}}
       maxerr=max(maxerr,max(abs(r[x]-y) for x,y in vals.items()));
       if lab in ['Grid Lexicographic','Grid Event-LP','Grid average tolerance','Grid critical tolerance']:
        al={'Grid Lexicographic':ETA,'Grid Event-LP':0.,'Grid average tolerance':DELTA,'Grid critical tolerance':DELTA}[lab];maxexcess=max(maxexcess,max(0.,tv-d-al))
       if lab in ['PV Event-LP','PV Lexicographic']:maxexcess=max(maxexcess,max(0.,np.abs(p@E[R]-b).mean()-dp-(ETA if lab=='PV Lexicographic' else 0)))
       if lab=='Grid critical tolerance':maxexcess=max(maxexcess,max(0.,np.abs(pr-gb)[CRIT].max()-TOL))
       verified+=1
 assert maxweight<1e-8 and maxerr<1e-8 and maxexcess<1e-8 and verified==len(rows)
 # Recompute all 19 binary outcomes from the serialized scan rows, and compare each aggregate.
 fp=(scan.estimated<=scan.beta+1e-12)&(scan.reference>scan.beta+1e-12);fa=(scan.estimated>scan.beta+1e-12)&(scan.reference<=scan.beta+1e-12);assert np.array_equal(fp.astype(int),scan.false_pass) and np.array_equal(fa.astype(int),scan.false_alarm); totals=scan.groupby(key)[['false_pass','false_alarm']].sum().sort_index(); assert np.array_equal(totals.to_numpy(),rows.set_index(key)[['false_pass','false_alarm']].sort_index().to_numpy())
 result={'support_case_settings':120,'calibration_records':verified,'risk_threshold_records':len(scan),'critical_feasible':105,'critical_infeasible':15,'max_absolute_metric_difference':maxerr,'max_weight_residual':maxweight,'max_training_constraint_excess':maxexcess,'critical_max_first_order_gap':float(chk.gap.max()),'note':'Re-evaluation from serialized weights and cached flows; not a new AC solve or independent data validation.'};(OUT/'segan_s1_QA.json').write_text(json.dumps(result,indent=2));print(result)
if __name__=='__main__':main()
