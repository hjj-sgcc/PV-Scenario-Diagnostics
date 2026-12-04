from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd,numpy as np
root=Path(__file__).resolve().parents[1];figdir=next((root/'manuscript').glob('*/figures'));res=root/'results'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
r=pd.read_csv(res/'r3_decomposition.csv');r=r[r.fold!='chron'];methods=['PAM','CCS-multi','LexShell','M9Nested'];d=r.groupby('method').mean(numeric_only=True).loc[methods]
fig,ax=plt.subplots(figsize=(6.8,3.0));x=np.arange(4)
ax.bar(x,d.intrinsic,label='Event-constraint cost',width=.58,color='#4F789D');ax.bar(x,d.choice,bottom=d.intrinsic,label='Weight-selection cost',width=.58,color='#D9A15C');ax.set_xticks(x,methods);ax.set_ylabel('Additional training MMD²');ax.set_ylim(0,.35);ax.grid(axis='y',alpha=.23);ax.set_axisbelow(True);ax.legend(loc='upper right',frameon=False);fig.tight_layout();fig.savefig(figdir/'r3_weight_decomposition.pdf');plt.close(fig)
j=pd.read_csv(res/'r3_joint.csv');j=j[j.fold!='chron'];z=j.groupby(['source','eta']).extra.mean();fig,ax=plt.subplots(figsize=(6.8,3.1));labels=['GEFCom2014','Romania','Yulara'];colors=['#4F789D','#D58D51','#4C937D'];etas=[1e-8,.005,.02]
for source,c in zip(labels,colors):ax.plot([0,.5,2],100*z.loc[source].reindex(etas).to_numpy(),marker='o',linewidth=1.8,label=source,color=c)
ax.set_xticks([0,.5,2],['≈ 0','0.5','2.0']);ax.set_xlabel('Allowance above minimum marginal MAE (percentage points)');ax.set_ylabel('Additional joint MAE (percentage points)');ax.grid(alpha=.23);ax.legend(frameon=False);fig.tight_layout();fig.savefig(figdir/'r3_joint_tolerance.pdf');plt.close(fig)
