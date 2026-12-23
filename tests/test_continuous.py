"""Quota priority, durable repair planning and insert-only collection paths."""
from datetime import datetime,timedelta,timezone
from types import SimpleNamespace

import pytest

from quantintel.continuous import (
    RecoveryAllowance,next_window,MAX_WINDOW,RECOVERY_LAG,INSERT_ONLY,recover_once
)
from quantintel.twelve_data import STEP,Batch,Candle,QuotaExceeded,ProviderError
UTC=timezone.utc
DAY=datetime(2026,12,23,tzinfo=UTC)


def test_repair_reserves_every_future_live_slot_and_retry_headroom():
    policy=RecoveryAllowance()
    cap,end=policy.allowance(DAY+timedelta(seconds=150),800)
    assert cap==800-287-32 and end==DAY+timedelta(days=1)
    cap,_=policy.allowance(DAY+timedelta(hours=23,minutes=57,seconds=30),800)
    assert cap==768
    assert policy.allowance(DAY+timedelta(seconds=150),288)[0]==0


@pytest.mark.parametrize("seconds",[0,15,120,149,211,299])
def test_recovery_yields_outside_inter_poll_window(seconds):
    with pytest.raises(QuotaExceeded) as e:
        RecoveryAllowance().allowance(DAY+timedelta(seconds=seconds),800)
    assert e.value.resume_at>DAY+timedelta(seconds=seconds)


def test_window_subtracts_recent_attempts_and_caps_14_days():
    gap=(DAY,DAY+timedelta(days=30))
    assert next_window([gap],[])==(DAY,DAY+MAX_WINDOW)
    blocked=[(DAY,DAY+timedelta(days=2)),(DAY+timedelta(days=2),DAY+timedelta(days=3))]
    assert next_window([gap],blocked)==(DAY+timedelta(days=3),DAY+timedelta(days=17))
    assert next_window([gap],[gap]) is None
    assert next_window([gap],[(DAY+STEP,DAY+2*STEP)])==(DAY,DAY+STEP)
    assert "DO NOTHING" in INSERT_ONLY and "DO UPDATE" not in INSERT_ONLY


class Store:
    def __init__(self): self.finished=None
    def claim_recovery(self,symbol,end,now):
        assert end==DAY-RECOVERY_LAG
        return (1,DAY-timedelta(days=1),DAY-timedelta(days=1)+STEP)
    def save(self,symbol,batch,kind,report):
        assert symbol=="USD/CAD" and kind=="historical"
        return len(batch.candles)
    def missing_ranges(self,*_): return []
    def finish_recovery(self,id,status,inserted,now): self.finished=(id,status,inserted)


@pytest.mark.parametrize("error,expected",[(None,"complete"),(QuotaExceeded("test"),"deferred"),(ProviderError("test"),"error")])
def test_bounded_recovery_records_status(error,expected):
    store=Store()
    def fetch(symbol,**kwargs):
        if error: raise error
        assert kwargs["outputsize"]==1
        return Batch([Candle(kwargs["start"],1.4,1.41,1.39,1.4)])
    assert recover_once(SimpleNamespace(fetch=fetch),store,"USD/CAD",lambda:DAY+timedelta(seconds=150))
    assert store.finished==(1,expected,int(error is None))


def test_no_recovery_without_safe_slot():
    assert not recover_once(None,None,"USD/CAD",lambda:DAY+timedelta(seconds=20))
