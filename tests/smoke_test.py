"""Synthetic-only test; no file of real observations is needed or produced."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code'))
import numpy as np
import pandas as pd
from fidelity import lp_floor
from r4 import floor4,q4,joint4
from refit_panel import run
from ac33 import LOAD,BASE,solve
# Two marginal probabilities differ but identical signatures force equality.
E=np.array([[0.,0.],[1.,1.]])
b=np.array([.2,.6]);v,p,_=lp_floor(E,b,0)
assert abs(v-.2)<1e-9 and abs(p.sum()-1)<1e-9
# Duplicate event signatures permit an MMD-improving weight choice.
E=np.array([[0.],[0.],[1.]])
b=np.array([.3]);lo=.01;v,p=floor4(E,b,lo);Q=np.eye(3)
z,_,gap=q4(Q,lo,E,b,v+1e-8,p)
assert abs(z@E-b).max()<1e-7 and z@Q@z<=p@Q@p+1e-8 and gap<3e-6
# IEEE benchmark numerical check.
U,l,s,ok,res=solve(((LOAD[:,0]+1j*LOAD[:,1])/BASE)[None,:]);assert ok.all() and abs(abs(U).min()-.91309)<2e-5 and abs(l[0]-.202677)<2e-5
# Deterministic artificial input, exercises the actual selection and calibration code.
rng=np.random.default_rng(812);n=84;t=np.arange(24);day=np.maximum(0,np.sin(np.pi*(t-6)/12));X=(day[None,None,:]*rng.uniform(.25,1,(n,2,1))*rng.uniform(.85,1.15,(n,2,24))).reshape(n,-1)
res=run(X,pd.Series(pd.date_range('2000-01-01',periods=n)),k=6,fold='0',grid=True)
assert len(res['supports'])==7 and len(res['metrics'])==7*38 and not res['grid'].empty
assert np.allclose(res['weights'].groupby(['method','strategy']).p.sum(),1,atol=1e-8)
print('PASS: LP, QP, AC benchmark, new-fit panel, probability sums. Synthetic input only.')
