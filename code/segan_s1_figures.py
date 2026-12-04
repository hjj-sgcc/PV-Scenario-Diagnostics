from pathlib import Path
import re, pandas as pd, numpy as np
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
P=Path(__file__).resolve().parents[1]; paper=P/'segan_figures'; (paper/'figures').mkdir(parents=True,exist_ok=True); res=P/'results'; a=pd.read_csv(res/'segan_s1_grid.csv'); c=pd.read_csv(res/'segan_s1_critical.csv'); summ=a.groupby('weight').mean(numeric_only=True); paired=a[a.critical_feasible].groupby('weight').mean(numeric_only=True)
# Vector figure; consistent mathematical labels, no fictitious empirical traces.
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42})
fig,ax=plt.subplots(figsize=(7.3,4.35)); ax.set_xlim(0,12);ax.set_ylim(0,7);ax.axis('off')
def box(x,y,w,h,head,sub,color='#345978',fc='#F3F7FA'):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.07,rounding_size=0.11',lw=1.2,ec=color,fc=fc));ax.text(x+w/2,y+h*.68,head,ha='center',va='center',weight='bold',fontsize=8.5,color='#203447');ax.text(x+w/2,y+h*.29,sub,ha='center',va='center',fontsize=8.2,color='#364751',linespacing=1.2)
def arr(x,y,xx,yy):ax.add_patch(FancyArrowPatch((x,y),(xx,yy),arrowstyle='-|>',mutation_scale=10,lw=1.05,color='#667784',shrinkA=1,shrinkB=1))
box(3.25,5.95,5.5,.85,'Synchronized PV measurements','Training events and profile distribution');arr(6,5.93,6,5.62)
box(3.25,4.70,5.5,.85,'Representative-day support  $R$','Selection method and coverage budget');
for x in [2,6,10]:arr(6,4.67,x,4.22)
box(.15,2.95,3.7,1.24,'I. Support attainability','LP error floor; missing events\nand incompatible signatures');box(4.15,2.95,3.7,1.24,'II. Distribution loss','Constraint cost versus\nweight-selection cost');box(8.15,2.95,3.7,1.24,'III. Joint probabilities','Conditional joint-event floor\nunder marginal constraints');
for x in [2,6,10]:arr(x,2.92,6,2.53)
box(2.0,1.52,8,.94,'Tolerance-driven action','Retain dates   |   Recalibrate weights   |   Repair support','#36786B','#F1F8F5');arr(6,1.49,6,1.15)
box(.55,.1,10.9,1.0,'Distribution network risk assessment','PV-only vs grid-informed weights  •  Risk screening  •  Critical-event constraints','#9A7137','#FCF7ED')
fig.savefig(paper/'figures/framework.pdf',bbox_inches='tight',pad_inches=.08);plt.close(fig)
# Additional panel: actual reference versus estimated overvoltage probability for two strategies.
fig,axs=plt.subplots(1,2,figsize=(7.1,3.0),sharex=True,sharey=True,layout='constrained'); markers={'base':'o','stress':'s','mapping_only':'^','load_only':'D','sensitivity':'v'}
for ax,lab in zip(axs,['PV Lexicographic','Grid Lexicographic']):
 z=a[a.weight==lab];ax.plot([0,1],[0,1],ls='--',lw=.8,color='.55');
 for ca,m in markers.items():
  t=z[z.case==ca];ax.scatter(t.overvoltage_ref,t.overvoltage_pred,s=20,marker=m,alpha=.65,label=ca.replace('_',' '),edgecolors='none')
 ax.set(xlim=(-.035,1.035),ylim=(-.035,1.035),title=lab,xlabel='Held-out reference probability');ax.grid(alpha=.15);ax.set_aspect('equal')
axs[0].set_ylabel('Reduced-distribution probability');axs[1].legend(fontsize=6.7,loc='upper left',frameon=False);fig.savefig(paper/'figures/risk_transfer.pdf');plt.close(fig)
