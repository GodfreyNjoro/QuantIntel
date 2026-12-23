"""Phase 7.7: timestamped, independent range forecasts; no early outcome scoring."""
import argparse
import hashlib
import json
import logging
import math
import os
from pathlib import Path

import pandas as pd
import psycopg
from psycopg.rows import dict_row

from quantintel import ranges
from quantintel.adaptive import fingerprint, grid, utc
from quantintel.ftt import now_utc
from quantintel.ftt_features import BASE_STEP
from quantintel.research import validate
from quantintel.twelve_data import market_open, SYMBOLS

LOG=logging.getLogger(__name__)
MAX_AGE=pd.Timedelta(seconds=120)
TASKS=("persistence","breakout","direction")


def lock_hash(lock):
    return hashlib.sha256(json.dumps(lock,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def iso(value):
    return utc(value).isoformat()


def probability(value):
    p=float(value)
    if not math.isfinite(p) or not 0<=p<=1:
        raise ValueError("Invalid probability")
    return p


def sha(value):
    if not isinstance(value,str) or len(value)!=64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError("Invalid checksum")
    return value


def drafts(snapshot, published_at):
    """Validate fresh publication metadata; never reconstruct a missed live forecast."""
    published=utc(published_at)
    if (snapshot.get("research_only") is not True or snapshot.get("source")!="twelvedata"
            or not snapshot.get("run") or snapshot.get("symbol") not in SYMBOLS):
        raise ValueError("Invalid research snapshot")
    if snapshot.get("status")!="RESEARCH" or not snapshot["data"].get("ready"):
        return []
    decision=grid(snapshot["data"]["latest_close"])
    as_of=utc(snapshot["as_of"])
    quality=utc(snapshot["data"]["quality_observed"])
    served=utc(snapshot["served_at"])
    if not (decision<=quality<=as_of<=served<=published<=decision+MAX_AGE
            and decision==published.floor("5min") and market_open(published)):
        return []
    market=snapshot["market"]
    event=market.get("last_event",{})
    if not (market.get("ready") and market.get("eligible") and market.get("sampled")
            and grid(event["decision_at"])==decision and grid(market["decision_at"])==decision):
        return []
    lower,upper,entry=map(float,(event["support"],event["resistance"],market["close"]))
    if not (all(map(math.isfinite,(lower,upper,entry))) and 0<lower<upper and lower<=entry<=upper):
        raise ValueError("Invalid frozen range")
    output=[]
    for task in TASKS:
        t=snapshot["tasks"].get(task,{})
        if t.get("status")!="RESEARCH" or t.get("probability") is None:
            continue
        if not (t.get("history_verified") and t.get("artifact_verified") and grid(t["decision_at"])==decision):
            raise ValueError("Unverified forecast")
        start,end=grid(t["forward_start"]),grid(t["forward_end"])
        horizon=t["minutes"]
        if horizon not in ranges.HORIZONS or not start<=decision or not decision+pd.Timedelta(minutes=60)<end:
            raise ValueError("Outside frozen interval")
        if grid(t["horizon_end"]) != decision+pd.Timedelta(minutes=horizon):
            raise ValueError("Invalid horizon")
        baseline=t["benchmarks"]
        output.append(dict(run_id=snapshot["run"],symbol=snapshot["symbol"],task=task,
            lock_sha256=sha(t["lock_sha256"]),artifact_sha256=sha(t["artifact_sha256"]),
            input_sha256=sha(snapshot["input_sha256"]),forward_start=start.to_pydatetime(),forward_end=end.to_pydatetime(),
            decision_at=decision.to_pydatetime(),snapshot_at=as_of.to_pydatetime(),quality_observed_at=quality.to_pydatetime(),
            published_at=published.to_pydatetime(),horizon_minutes=horizon,support=lower,resistance=upper,entry_price=entry,
            probability=probability(t["probability"]),p_prior=probability(baseline["prior"]),
            p_range_location=probability(baseline["range_location"]),p_geometry_logistic=probability(baseline["geometry_logistic"])))
    pair={r["task"]:r for r in output}
    if "persistence" in pair and "breakout" in pair:
        a,b=pair["persistence"],pair["breakout"]
        if a["horizon_minutes"]==b["horizon_minutes"] and a["probability"]+b["probability"]>1+1e-12:
            raise ValueError("Inconsistent same-horizon probabilities")
    return output


def database_now(conn):
    return conn.execute("SELECT clock_timestamp() AS now").fetchone()["now"]


def record_snapshot(dsn,snapshot):
    """Persist one atomic publication batch using the DB server's current time.

    A repeated identical event is idempotent. Changed inputs/estimates cannot
    overwrite an earlier publication. No outcomes are ever read here.
    """
    run_id,symbol=snapshot["run"],snapshot["symbol"]
    if not run_id or symbol not in SYMBOLS:
        raise ValueError("Explicit run required")
    inserted=0
    accepted=False
    with psycopg.connect(dsn,connect_timeout=5,row_factory=dict_row) as conn:
        conn.execute("SET LOCAL statement_timeout = '10s'")
        conn.execute("SELECT pg_advisory_xact_lock(hashtext(%s))",("twelvedata:"+symbol.replace("/",""),))
        now=database_now(conn)
        rows=drafts(snapshot,now)
        if rows:
            # Confirm latest provenance still matches the snapshot just before publication.
            current=conn.execute("""SELECT candle_time,open,high,low,close FROM candles
                WHERE source='twelvedata' AND symbol=%s AND timeframe_minutes=5
                AND candle_time<%s ORDER BY candle_time DESC LIMIT 1""",
                (symbol.replace("/",""),rows[0]["decision_at"])).fetchone()
            q=conn.execute("""SELECT observed_at,report FROM twelve_data_quality WHERE symbol=%s AND kind='live'
                ORDER BY observed_at DESC,id DESC LIMIT 1""",(symbol,)).fetchone()
            last=snapshot["candles"][-1]
            same=bool(current and utc(current["candle_time"])==grid(last["time"])==utc(rows[0]["decision_at"])-BASE_STEP
                      and all(current[k]==last[k] for k in ("open","high","low","close"))
                      and q and q["observed_at"]==rows[0]["quality_observed_at"]
                      and q["report"].get("fresh") is True and q["report"].get("ready_for_research") is True)
            # A second DB time check after obtaining provenance closes the
            # publication window even if lock wait or query latency intervened.
            now=database_now(conn)
            rows=drafts(snapshot,now) if same else []
        if rows:
            # A late hole repair can shift the recomputed cooldown sequence.
            # Keep the publication sequence itself non-overlapping, and never
            # combine estimates from different input snapshots for one event.
            prior_rows=conn.execute("""SELECT decision_at,task,horizon_minutes,probability,input_sha256
                FROM range_prospective_forecasts WHERE run_id=%s AND symbol=%s
                AND decision_at > %s AND decision_at <= %s
            """,(run_id,symbol,rows[0]["decision_at"]-pd.Timedelta(minutes=60),rows[0]["decision_at"])).fetchall()
            if any(r["decision_at"]!=rows[0]["decision_at"] for r in prior_rows):
                rows=[]
            elif any(r["input_sha256"]!=rows[0]["input_sha256"] for r in prior_rows):
                rows=[]
            else:
                pair={r["task"]:r for r in (*prior_rows,*rows)}
                a,b=pair.get("persistence"),pair.get("breakout")
                if a and b and a["horizon_minutes"]==b["horizon_minutes"] and a["probability"]+b["probability"]>1+1e-12:
                    rows=[]
        if rows:
            rows=drafts(snapshot,database_now(conn))
        for row in rows:
            inserted_id=conn.execute("""
                INSERT INTO range_prospective_forecasts
                  (run_id,symbol,task,lock_sha256,artifact_sha256,input_sha256,forward_start,forward_end,
                   decision_at,snapshot_at,quality_observed_at,published_at,horizon_minutes,support,resistance,
                   entry_price,probability,p_prior,p_range_location,p_geometry_logistic)
                VALUES (%(run_id)s,%(symbol)s,%(task)s,%(lock_sha256)s,%(artifact_sha256)s,%(input_sha256)s,
                        %(forward_start)s,%(forward_end)s,%(decision_at)s,%(snapshot_at)s,%(quality_observed_at)s,
                        %(published_at)s,%(horizon_minutes)s,%(support)s,%(resistance)s,%(entry_price)s,
                        %(probability)s,%(p_prior)s,%(p_range_location)s,%(p_geometry_logistic)s)
                ON CONFLICT(lock_sha256,decision_at) DO NOTHING RETURNING id
            """,row).fetchone()
            if inserted_id:
                inserted+=1
            else:
                prior=conn.execute("""SELECT input_sha256,artifact_sha256,probability,p_prior,p_range_location,
                          p_geometry_logistic,support,resistance,entry_price,horizon_minutes,run_id
                          FROM range_prospective_forecasts WHERE lock_sha256=%s AND decision_at=%s""",
                          (row["lock_sha256"],row["decision_at"])).fetchone()
                if prior is None or any(prior[k]!=row[k] for k in prior):
                    raise ValueError("Original publication already exists with different inputs; cannot replace")
            accepted=True
        if accepted and not drafts(snapshot,database_now(conn)):
            raise ValueError("Publication expired before transaction completion")
        reason="Current publication recorded" if accepted else (
            "Publication window or provenance no longer current" if snapshot.get("status")=="RESEARCH"
            else str(snapshot.get("reason","Waiting for current event"))[:240])
        conn.execute("""INSERT INTO range_capture_state(run_id,symbol,observed_at,status,reason)
            VALUES (%s,%s,clock_timestamp(),%s,%s)
            ON CONFLICT(run_id,symbol) DO UPDATE SET observed_at=EXCLUDED.observed_at,status=EXCLUDED.status,reason=EXCLUDED.reason
        """,(run_id,symbol,"RESEARCH" if accepted else "WAIT",reason))
    return {"accepted":accepted,"inserted":inserted,"reason":reason}


def outcome(row,frame,now):
    """Label only a complete 12-candle path AND only after the declared end."""
    if utc(now)<utc(row["forward_end"]):
        raise ValueError("Forward period not mature")
    decision=grid(row["decision_at"])
    if decision+pd.Timedelta(minutes=60)>=utc(row["forward_end"]):
        raise ValueError("Outside original common path")
    if len(frame)!=12:
        return None
    try:
        f=validate(frame,5)
    except ValueError:
        return None
    expected=pd.date_range(decision,periods=12,freq="5min",tz="UTC")
    if not pd.DatetimeIndex(f.timestamp).equals(expected) or not all(market_open(t) for t in expected):
        return None
    window=f.iloc[:row["horizon_minutes"]//5]
    up=window.close>row["resistance"]
    down=window.close<row["support"]
    breaks=window[up|down]
    if row["task"]=="persistence":
        target=int(not ((window.high>row["resistance"])|(window.low<row["support"])).any())
    elif row["task"]=="breakout":
        target=int(not breaks.empty)
    elif row["task"]=="direction":
        target=None if breaks.empty else int(breaks.close.iloc[0]>row["resistance"])
    else:
        raise ValueError("Unknown task")
    return {"target":target,"status":"not_applicable" if target is None else "resolved",
            "path_sha256":fingerprint(f)}


def settle(dsn,directory,symbol):
    """Explicit post-end settlement. Missing paths stay pending for future repair."""
    from quantintel.dashboard import read_report,lock_specs
    specs,_=lock_specs(directory,read_report(directory,symbol))
    if not specs:
        raise ValueError("No compatible lock")
    locks={lock_hash(lock):lock for lock,_ in specs.values()}
    with psycopg.connect(dsn,connect_timeout=5,row_factory=dict_row) as conn:
        now=database_now(conn)
        if any(utc(now)<utc(l["forward_end_exclusive"]) for l in locks.values()):
            raise ValueError("Forward period not mature; early settlement refused")
        rows=conn.execute("""SELECT f.* FROM range_prospective_forecasts f
            LEFT JOIN range_prospective_outcomes o ON o.forecast_id=f.id
            WHERE f.run_id=%s AND f.symbol=%s AND f.lock_sha256=ANY(%s) AND o.forecast_id IS NULL
            ORDER BY f.decision_at
        """,(directory.name,symbol,list(locks))).fetchall()
        counts={"settled":0,"missing_path":0,"pending_before":len(rows)}
        for row in rows:
            lock=locks[row["lock_sha256"]]
            if (row["artifact_sha256"]!=lock["artifact_sha256"] or row["task"]!=lock["selection"]["task"]
                    or row["horizon_minutes"]!=lock["selection"]["minutes"]
                    or utc(row["forward_start"])!=grid(lock["forward_start"])
                    or utc(row["forward_end"])!=grid(lock["forward_end_exclusive"])):
                raise ValueError("Publication does not match explicit lock")
            candles=conn.execute("""SELECT candle_time AS timestamp,open,high,low,close FROM candles
                WHERE source='twelvedata' AND symbol=%s AND timeframe_minutes=5
                AND candle_time >= %s AND candle_time < %s ORDER BY candle_time
            """,(symbol.replace("/",""),row["decision_at"],row["decision_at"]+pd.Timedelta(minutes=60))).fetchall()
            label=outcome(row,pd.DataFrame(candles),now)
            if label is None:
                counts["missing_path"]+=1
                continue
            counts["settled"]+=conn.execute("""INSERT INTO range_prospective_outcomes
                (forecast_id,resolved_at,path_sha256,status,target)
                VALUES (%s,clock_timestamp(),%s,%s,%s) ON CONFLICT(forecast_id) DO NOTHING
            """,(row["id"],label["path_sha256"],label["status"],label["target"])).rowcount
    return counts


def summary(dsn,run_id,symbol,limit=12):
    """Read-only status, recent publications and post-end descriptive metrics."""
    with psycopg.connect(dsn,connect_timeout=5,row_factory=dict_row) as conn:
        conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
        conn.execute("SET LOCAL statement_timeout = '10s'")
        now=database_now(conn)
        capture=conn.execute("SELECT observed_at,status,reason FROM range_capture_state WHERE run_id=%s AND symbol=%s",(run_id,symbol)).fetchone() if run_id else None
        rec=conn.execute("""SELECT status,start_at,end_at,attempted_at,inserted_rows
            FROM range_recovery_attempts WHERE symbol=%s ORDER BY attempted_at DESC,id DESC LIMIT 1""",(symbol,)).fetchone()
        recovery_today=conn.execute("""SELECT count(*) AS windows,coalesce(sum(inserted_rows),0) AS inserted
            FROM range_recovery_attempts WHERE symbol=%s AND attempted_at>=date_trunc('day',now() AT TIME ZONE 'UTC') AT TIME ZONE 'UTC'""",(symbol,)).fetchone()
        rows=conn.execute("""SELECT f.*,o.status AS outcome_status,o.target FROM range_prospective_forecasts f
            LEFT JOIN range_prospective_outcomes o ON o.forecast_id=f.id AND %s>=f.forward_end
            WHERE f.run_id=%s AND f.symbol=%s ORDER BY decision_at DESC,id DESC
        """,(now,run_id,symbol)).fetchall() if run_id else []
    groups={}
    for r in rows:
        groups.setdefault((r["task"],r["lock_sha256"]),[]).append(r)
    reports=[]
    for (task,lock),group in groups.items():
        mature=all(now>=r["forward_end"] for r in group)
        scored=[r for r in group if r["outcome_status"]=="resolved"]
        out={"task":task,"lock_sha256":lock,"horizon_minutes":group[0]["horizon_minutes"],"published":len(group),
             "mature":mature,"resolved":sum(r["outcome_status"] is not None for r in group) if mature else None,
             "metrics":None}
        if mature and scored:
            # Descriptive, actually published-only estimates; not a replacement
            # for the predeclared full-sample Phase 7.5 evaluation screen.
            frame=pd.DataFrame([{**r,"scored":True,"p_model":r["probability"]} for r in scored])
            out["metrics"]=ranges.summarize(frame,uncertainty=False)
            out["metrics"]["minimum_support_met"]=len(scored)>=100 and min(out["metrics"]["positive"],out["metrics"]["negative"])>=10
        reports.append(out)
    recent=[{"task":r["task"],"decision_at":iso(r["decision_at"]),"published_at":iso(r["published_at"]),
             "minutes":r["horizon_minutes"],"probability":r["probability"]} for r in rows[:limit]]
    return {"research_only":True,"as_of":iso(now),"run":run_id,"capture":({**capture,"observed_at":iso(capture["observed_at"]),
                "active":0<=(now-capture["observed_at"]).total_seconds()<=120} if capture else None),
            "groups":reports,"recent":recent,"published":len(rows),
            "recovery":({**rec,"start_at":iso(rec["start_at"]),"end_at":iso(rec["end_at"]),"attempted_at":iso(rec["attempted_at"])} if rec else None),
            "recovery_today":recovery_today}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("status","settle"))
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--symbol",choices=SYMBOLS,default="USD/CAD")
    args=parser.parse_args()
    try:
        dsn=os.environ["DATABASE_URL"]
        if args.command=="settle":
            print(json.dumps(settle(dsn,args.run,args.symbol),indent=2))
        else:
            print(json.dumps(summary(dsn,args.run.name,args.symbol),indent=2,allow_nan=False))
    except ValueError as exc:
        reason = "Forward period not mature; early settlement refused" if str(exc)=="Forward period not mature; early settlement refused" else "Invalid explicit run, lock or configuration"
        parser.exit(1,"Prospective ledger stopped: "+reason+"\n")
    except Exception as exc:
        parser.exit(1,"Prospective ledger unavailable ("+type(exc).__name__+"); check database and migration\n")


if __name__=="__main__":
    main()
