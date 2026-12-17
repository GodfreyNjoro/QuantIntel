import io
import json
from datetime import datetime, timezone
import pandas as pd
import pytest
from quantintel.research import validate, aggregate, analyze
from quantintel.download import download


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


def test_download(tmp_path):
    def request(req, timeout):
        assert req.get_header('Authorization') == 'Bearer test'
        return io.BytesIO(json.dumps({'candles':[{'time':'2025-01-01T00:00:00Z','complete':True,'mid':{'o':'1','h':'2','l':'.5','c':'1.5'},'volume':10},{'time':'2025-01-01T00:15:00Z','complete':False}]}).encode())
    output = tmp_path / 'prices.csv'
    download('EURUSD',datetime(2025,1,1,tzinfo=timezone.utc),datetime(2025,1,2,tzinfo=timezone.utc),output,'test',request)
    assert len(validate(pd.read_csv(output))) == 1
