"""Regenerate per-support avoidable shares from the S7 bandwidth panel."""
from pathlib import Path
import numpy as np
import pandas as pd
OUT = Path(__file__).resolve().parents[1] / 'results'
x = pd.read_csv(OUT / 'segan_s7_pv.csv')
z = x[np.isclose(x.bandwidth, 1)].pivot(index=['source','fold','K','method'],columns='strategy',values='train_mmd').reset_index()
den = z['Event-LP'] - z['free']
z['avoidable_share'] = np.divide(z['Event-LP'] - z['lex'], den, out=np.full(len(z), np.nan), where=den>1e-12)
z.columns.name = None
z.to_csv(OUT / 'segan_s7_paired_shares.csv',index=False)
print(z.avoidable_share.describe().to_string())
