"""R5: verify archived support manifest, reproduce probability floors, summarize W and redraw figures.
Run from any directory: python code/r5_check_and_figures.py [--figures /path/to/figures]
Frozen data only; no model selection or new external validation.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'; os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import argparse, json
import numpy as np
import pandas as pd
from r2_experiments import train_test, fixed_events, components
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'results'; DATA=ROOT/'data'

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--figures',type=Path,default=ROOT/'figures'); a=parser.parse_args(); a.figures.mkdir(parents=True,exist_ok=True)
    x=pd.read_csv(DATA/'four_mechanisms_492.csv'); records=pd.read_csv(DATA/'cooccurrence_records_991.csv'); key=['source','fold','date_support']; unique=records.drop_duplicates(key).reset_index(drop=True)
    assert len(records)==991 and len(unique)==len(x)==492
    assert unique[key].equals(x[key].reset_index(drop=True)); assert not x.duplicated(key).any()
    assert all(d==';'.join(sorted(d.split(';'))) for d in x.date_support)
    maxdiff=0.; count=0
    for (source,fold),sub in x.groupby(['source','fold']):
        date,_,A,B,tr,te=train_test(source,int(fold)); E,_=fixed_events(A,B); b=E.mean(0); lookup={str(date.iloc[i].date()):j for j,i in enumerate(tr)}
        for row in sub.itertuples():
            R=[lookup[t] for t in row.date_support.split(';')]; assert len(R)==row.K and len(set(R))==row.K
            v,dl,_=components(E[R],b,1/len(A)); expected=np.array([row.missing,row.within_family,row.cross_family,row.minimum_weight]); maxdiff=max(maxdiff,float(np.max(np.abs(v-expected))),abs(dl-row.d_ell));count+=1
    assert maxdiff<1e-7,maxdiff
    x.groupby(['source','fold','origin','method','K']).size().rename('supports').reset_index().to_csv(OUT/'r5_support_origin_counts.csv',index=False)
    w=pd.read_csv(OUT/'r4_strategies.csv'); el=w[w.strategy=='Event-LP'].copy(); assert len(el)==48
    correlations=[{'source':'All','n':len(el),'spearman':spearmanr(el.W_exact,el.selection).statistic}]+[{'source':k,'n':len(g),'spearman':spearmanr(g.W_exact,g.selection).statistic} for k,g in el.groupby('source')]
    pd.DataFrame(correlations).to_csv(OUT/'r5_width_correlation.csv',index=False)
    el[['source','fold','K','method','W_exact','selection']].to_csv(OUT/'r5_width_selection_pairs.csv',index=False)
    qa={'archived_records':len(records),'unique_supports':len(x),'recomputed_supports':count,'max_floor_component_difference':maxdiff,'width_correlation':correlations};(OUT/'r5_QA.json').write_text(json.dumps(qa,indent=2));print(json.dumps(qa,indent=2))
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9.5,'axes.labelsize':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'axes.linewidth':0.8})
    fig,ax=plt.subplots(figsize=(6.1,2.85),layout='constrained'); keys=['Event-LP','random-direction','minimum-norm','frequency-nearest']; names=['Event LP','Random direction\n(per-support median)','Minimum norm','Frequency-nearest']; vals=[]
    for k in keys:
        sub=w[w.strategy==k]; v=sub.groupby(['source','fold','K','method']).selection.median() if k=='random-direction' else sub.selection; vals.append(v.to_numpy())
    boxes=ax.boxplot(vals,tick_labels=names,whis=(0,100),widths=.50,patch_artist=True,showfliers=False,medianprops={'color':'#1b2635','linewidth':1.7},boxprops={'linewidth':1},whiskerprops={'linewidth':1},capprops={'linewidth':1})
    for patch,color in zip(boxes['boxes'],['#E3B99C','#E3B99C','#B2CFDB','#B2CFDB']):patch.set_facecolor(color);patch.set_edgecolor('#34465A')
    ax.set_ylabel('Additional training MMD²');ax.set_ylim(-.014,.56);ax.grid(axis='y',color='#dce2e7',linewidth=.6);ax.set_axisbelow(True);fig.savefig(a.figures/'r4_weight_selection.pdf');plt.close(fig)
    joint=pd.read_csv(OUT/'r4_summary_joint.csv'); fig,ax=plt.subplots(figsize=(6.1,2.85),layout='constrained');
    for (src,g),color,marker in zip(joint.groupby('source'),['#176D8C','#BE632F','#526B42'],['o','s','^']):
        g=g.sort_values('eta'); ax.plot(100*g.eta,100*g.extra,label=src,color=color,marker=marker,linewidth=1.7,markersize=5)
    ax.set_xlabel('Allowance above minimum marginal MAE (percentage points)');ax.set_ylabel('Additional joint MAE\n(percentage points)');ax.set_xticks([0,.5,2],['≈0','0.5','2.0']);ax.set_xlim(-.04,2.06);ax.set_ylim(bottom=0);ax.grid(axis='y',color='#dce2e7',linewidth=.6);ax.set_axisbelow(True);ax.legend(frameon=False,loc='upper right');fig.savefig(a.figures/'r4_joint_tolerance.pdf');plt.close(fig)
if __name__=='__main__':main()
