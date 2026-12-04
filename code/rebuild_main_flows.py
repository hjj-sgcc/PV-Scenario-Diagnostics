"""Generate the five principal AC-flow caches from authorized prepared PV CSVs."""
from pathlib import Path
import numpy as np
from ac33 import LOAD, BASE, PROFILE, solve
from r2_experiments import train_test, DATA

def main():
    for source in ['GEFCom2014','Romania','Yulara']:
        dates,X,*_ = train_test(source,0)
        n,d=X.shape; V=d//24
        buses={2:[18,33],3:[14,25,33],5:[6,14,18,25,33]}[V]
        for case,rho,bb,profile in [('base',.6,buses,PROFILE),('stress',1.8,buses,PROFILE),('mapping_only',1.8,buses[::-1],PROFILE),('load_only',1.8,buses,np.roll(PROFILE,3)),('sensitivity',1.8,buses[::-1],np.roll(PROFILE,3))]:
            S=np.broadcast_to(profile[None,:,None]*((LOAD[:,0]+1j*LOAD[:,1])/BASE)[None,None,:],(n,24,33)).copy()
            for j,b in enumerate(bb):
                S[:,:,b-1]-=X.reshape(n,V,24)[:,j]*LOAD[:,0].sum()*rho/(V*BASE)
            U,loss,slack,ok,res=solve(S.reshape(-1,33))
            if not ok.all(): raise RuntimeError(f'Unconverged AC flow: {source} {case}')
            np.savez_compressed(DATA/f'daily_{source}_{case}.npz',dates=dates.astype(str).to_numpy(dtype=str),v=abs(U).reshape(n,24,33),loss=loss.reshape(n,24),slack=slack.reshape(n,24))
            print(source,case,'max mismatch',res.max(),flush=True)
if __name__=='__main__':main()
