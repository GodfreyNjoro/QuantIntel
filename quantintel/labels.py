import numpy as np
import pandas as pd


def triple_barrier(frame, atr, horizon=8, multiple=2.0, minutes=15):
    """Symmetric directional labels; ambiguous touches and gaps are excluded."""
    if not isinstance(horizon,int) or horizon<1 or multiple<=0 or minutes<=0:
        raise ValueError('Invalid barrier parameters')
    f = frame.reset_index(drop=True)
    if not f.timestamp.is_monotonic_increasing or f.timestamp.duplicated().any():
        raise ValueError('Candles must be sorted and unique')
    a = np.asarray(atr,dtype=float)
    if len(a)!=len(f):
        raise ValueError('ATR length mismatch')
    labels = np.full(len(f),np.nan)
    ends = [pd.NaT]*len(f)
    step = pd.Timedelta(minutes=minutes)
    for i in range(len(f)-horizon):
        if not np.isfinite(a[i]) or a[i]<=0:
            continue
        upper, lower = f.close.iloc[i]+multiple*a[i], f.close.iloc[i]-multiple*a[i]
        for j in range(i+1,i+horizon+1):
            if f.timestamp.iloc[j]-f.timestamp.iloc[j-1]!=step:
                break
            up, down = f.high.iloc[j]>=upper, f.low.iloc[j]<=lower
            if up and down:
                break
            if up or down or j==i+horizon:
                labels[i] = 1 if up else -1 if down else 0
                ends[i] = f.timestamp.iloc[j]+step
                break
    return pd.DataFrame({'target':labels,'label_end':pd.to_datetime(ends,utc=True)})
