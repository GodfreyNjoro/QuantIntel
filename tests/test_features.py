import numpy as np
import pandas as pd
from quantintel.features import indicators, build_features
from quantintel.labels import triple_barrier


def sample(n=1000):
    c=100+np.sin(np.arange(n)/9)+np.arange(n)*.001
    return pd.DataFrame({'timestamp':pd.date_range('2025-01-01',periods=n,freq='15min',tz='UTC'),'open':c,'close':c,'high':c+.2,'low':c-.2})


def test_prefix_invariance():
    f=sample()
    pd.testing.assert_frame_equal(build_features(f).iloc[:701].reset_index(drop=True),build_features(f.iloc[:701]))


def test_future_mutation():
    f=sample()
    changed=f.copy()
    changed.loc[701:,['open','high','low','close']]*=2
    pd.testing.assert_frame_equal(build_features(f).iloc[:701],build_features(changed).iloc[:701])


def test_hour_boundary():
    f=sample()
    x=build_features(f)
    assert pd.isna(x.m60_ema_21.iloc[82])
    assert np.isfinite(x.m60_ema_21.iloc[83])


def test_label_ambiguity_and_tail():
    f=sample(5)
    f.loc[1,['high','low']]=[110,90]
    result=triple_barrier(f,np.ones(5),horizon=2)
    assert pd.isna(result.target.iloc[0])
    assert result.target.iloc[-2:].isna().all()


def test_label_gap():
    f=sample(5).drop(index=1)
    assert pd.isna(triple_barrier(f,np.ones(4),horizon=2).target.iloc[0])


def test_direction():
    f=sample(5)
    f.loc[1,'high']=110
    result=triple_barrier(f,np.ones(5),horizon=2)
    assert result.target.iloc[0]==1
    assert result.label_end.iloc[0]==f.timestamp.iloc[1]+pd.Timedelta(minutes=15)
