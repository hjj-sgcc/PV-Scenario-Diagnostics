"""Regenerate the principal numerical summaries used in the R4 manuscript."""
from pathlib import Path
import pandas as pd
out=Path(__file__).resolve().parents[1]/'results'
def write(name,x):x.to_csv(out/f'r4_summary_{name}.csv')
w=pd.read_csv(out/'r4_strategies.csv');write('strategies',w.groupby('strategy')[['train_event','train_mmd','test_event','test_mmd','keff','constraint','selection']].mean());write('decomposition',w[w.strategy=='Event-LP'].groupby('method')[['free','lex','train_mmd','constraint','selection','W_exact']].mean())
j=pd.read_csv(out/'r4_joint.csv');write('joint',j[j.fold!='chron'].groupby(['source','eta'])[['LM','LJ','dM','dJ','j','extra']].mean())
d=pd.read_csv(out/'r3_decomposition.csv');a=pd.read_csv(out/'r3_weights.csv');b=pd.read_csv(out/'r4_joint_metrics.csv');q=d.merge(a.query('weight=="MMD"'),on=['source','fold','K','method']).merge(b.query('weight=="MMD"'),on=['source','fold','K','method']);q=q[q.fold=='chron'].copy();q['method_group']=q.method.str.replace(r'Random best-of-B \d','Random best-of-B',regex=True);q.to_csv(out/'r4_chron_configurations.csv',index=False);cols=['floor','coverage_ratio','test_coverage','test_event','test_mmd','joint_plus','joint_all','joint_high_high'];write('chron',q.groupby('method_group')[cols].mean());write('chron_config',q.groupby(['source','K','method_group'])[cols].mean())
g=pd.read_csv(out/'r4_grid.csv');write('grid',g.groupby(['method','weight','delta','lam'],dropna=False)[['test_event','loss_mae','ramp95_mae','v95_mae','overvoltage_duration_mae','test_mmd']].mean());c=pd.read_csv(out/'r4_feeder_cases.csv');write('feeder_cases',c.groupby(['method','case','weight'])[['test_event','loss_mae','ramp95_mae','v95_mae','duration_mae','test_mmd']].mean())
