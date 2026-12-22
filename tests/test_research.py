import json
import pandas as pd
import pytest
from quantintel.research import validate, aggregate, analyze


def candles():
    return pd.DataFrame({'timestamp':pd.date_range('2025-01-01', periods=8, freq='15min', tz='UTC'), 'open':1.,'high':2.,'low':.5,'close':1.5})


def test_aggregation():
    assert len(aggregate(candles(),60)) == 2
    assert len(aggregate(candles().iloc[1:],60)) == 1


def test_gap():
    report = analyze(candles().drop(index=2))
    assert report['unobserved_grid_slots'] == 1
    assert report['gap_events'] == 1
    json.dumps(report, allow_nan=False)


def test_duplicates():
    with pytest.raises(ValueError):
        validate(pd.concat([candles(),candles()]))
