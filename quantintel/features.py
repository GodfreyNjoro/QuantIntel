import numpy as np
import pandas as pd


def indicators(frame):
    f = frame.sort_values('timestamp').reset_index(drop=True)
    c, h, l, o = (f[k].astype(float) for k in ('close','high','low','open'))
    x = pd.DataFrame(index=f.index)
    def smooth(s):
        return s.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    for n in (9,21,50,200):
        x[f'ema_{n}'] = c.ewm(span=n, adjust=False, min_periods=n).mean()
        x[f'sma_{n}'] = c.rolling(n).mean()
    x['log_return'] = np.log(c).diff()
    x['roc_10'] = c.pct_change(10)
    x['volatility_20'] = x.log_return.rolling(20).std()
    delta = c.diff()
    gain, loss = smooth(delta.clip(lower=0)), smooth(-delta.clip(upper=0))
    x['rsi'] = (100 * gain / (gain+loss)).mask((gain+loss)==0,50)
    tr = pd.concat([h-l,(h-c.shift()).abs(),(l-c.shift()).abs()],axis=1).max(axis=1)
    x['atr'] = smooth(tr)
    up, down = h.diff(), -l.diff()
    plus = smooth(up.where((up>down)&(up>0),0)) / x.atr.replace(0,np.nan)
    minus = smooth(down.where((down>up)&(down>0),0)) / x.atr.replace(0,np.nan)
    x['adx'] = smooth((100*(plus-minus).abs()/(plus+minus)).mask((plus+minus)==0,0))
    x['macd'] = c.ewm(span=12,adjust=False,min_periods=12).mean()-c.ewm(span=26,adjust=False,min_periods=26).mean()
    x['macd_signal'] = x.macd.ewm(span=9,adjust=False,min_periods=9).mean()
    mean, std = c.rolling(20).mean(), c.rolling(20).std(ddof=0)
    x['bb_upper'], x['bb_lower'] = mean+2*std, mean-2*std
    x['bb_width'] = 4*std/mean
    x['zscore'] = (c-mean)/std.replace(0,np.nan)
    x['resistance'] = h.rolling(20).max()
    x['support'] = l.rolling(20).min()
    x['range_width'] = (x.resistance-x.support)/c
    lo, hi = l.rolling(14).min(), h.rolling(14).max()
    x['stochastic'] = 100*(c-lo)/(hi-lo).replace(0,np.nan)
    x['body_ratio'] = (c-o).abs()/(h-l).replace(0,np.nan)
    x['upper_wick'] = (h-np.maximum(c,o))/(h-l).replace(0,np.nan)
    x['lower_wick'] = (np.minimum(c,o)-l)/(h-l).replace(0,np.nan)
    if 'tick_volume' in f:
        v = pd.to_numeric(f.tick_volume,errors='raise')
        x['relative_volume'] = v/v.shift().rolling(20).mean().replace(0,np.nan)
    threshold = x.bb_width.shift().rolling(100).quantile(.2)
    ready = threshold.notna() & x.adx.notna() & x.rsi.notna()
    x['consolidating'] = ((x.bb_width<=threshold)&(x.adx<20)&x.rsi.between(40,60)).astype(float).where(ready)
    return x.replace([np.inf,-np.inf],np.nan)


def build_features(frame):
    from quantintel.research import validate, aggregate
    f = validate(frame,15)
    out = pd.concat([f[['timestamp']],indicators(f)],axis=1)
    out['available_at'] = out.timestamp + pd.Timedelta(minutes=15)
    for minutes in (60,240):
        higher = aggregate(f,minutes)
        if higher.empty:
            for key in ('ema_21','rsi','adx','atr','bb_width'):
                out[f'm{minutes}_{key}'] = np.nan
            continue
        keys = ['ema_21','rsi','adx','atr','bb_width']
        values = indicators(higher)[keys].add_prefix(f'm{minutes}_')
        values['available_at'] = higher.timestamp + pd.Timedelta(minutes=minutes)
        out = pd.merge_asof(out,values,on='available_at',direction='backward',tolerance=pd.Timedelta(minutes=minutes)-pd.Timedelta(nanoseconds=1))
    return out
