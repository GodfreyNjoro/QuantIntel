"""Phase 8: scheduled Twelve Data research predictions and exact-expiry tracking."""
import argparse
import hashlib
import io
import json
import logging
import math
import os
import time
from datetime import datetime, timedelta
from pathlib import Path

import joblib
import psycopg
from psycopg.types.json import Jsonb

from quantintel.ftt import atomic_write, read_candles, score, wait_result
from quantintel.ftt_features import CLASSES, FEATURE_COLUMNS, FEATURE_VERSION, HORIZONS
from quantintel.twelve_data import SYMBOLS, STEP, UTC, floor_time, market_open, utc_now

LOG = logging.getLogger(__name__)
DEFAULT_REGISTRY = Path("artifacts/live-models.json")
GAP_GRACE = timedelta(hours=24)
PUBLISH_GRACE = timedelta(seconds=15)
MAX_AGE = timedelta(seconds=120)


def timestamp(value):
    stamp = datetime.fromisoformat(value.replace("Z", "+00:00")) if isinstance(value, str) else value
    if not isinstance(stamp, datetime) or stamp.tzinfo is None:
        raise ValueError("Expected timezone-aware timestamp")
    return stamp.astimezone(UTC)


def verify_bundle(bundle, symbol):
    """Only the locked, holdout-screened Phase 6 database bundle may run."""
    if not isinstance(bundle, dict) or bundle.get("symbol") != symbol:
        raise ValueError("Model symbol mismatch")
    report = bundle.get("report")
    if not isinstance(report, dict):
        raise ValueError("Missing model research report")
    selection = report.get("selection")
    holdout = report.get("holdout")
    if not isinstance(selection, dict) or not isinstance(holdout, dict):
        raise ValueError("Missing locked candidate or holdout report")
    if (bundle.get("source") != "twelvedata" or report.get("source") != "twelvedata"
            or report.get("input") != "postgresql" or bundle.get("research_only") is not True
            or report.get("research_only") is not True or report.get("symbol") != symbol
            or bundle.get("feature_version") != FEATURE_VERSION
            or report.get("feature_version") != FEATURE_VERSION
            or tuple(bundle.get("feature_columns", ())) != FEATURE_COLUMNS
            or report.get("research_screen_passed") is not True
            or selection.get("status") != "validation_screen_passed"):
        raise ValueError("Model must pass database walk-forward and holdout research screens")
    horizon = selection.get("minutes")
    models = bundle.get("models", {})
    if (not isinstance(models, dict) or horizon not in HORIZONS or set(models) != {horizon}
            or bundle.get("algorithm") != selection.get("algorithm")
            or holdout.get("algorithm") != selection.get("algorithm")
            or holdout.get("minutes") != horizon or bundle.get("policy") != report.get("policy")):
        raise ValueError("Bundle must contain the single locked model and policy")
    try:
        through = timestamp(holdout["evaluated_through"])
        actual = timestamp(models[horizon].evaluated_through)
    except (KeyError, AttributeError, TypeError, ValueError):
        raise ValueError("Missing locked evaluation boundary") from None
    if (through != actual or getattr(models[horizon],"minutes",None) != horizon
            or getattr(models[horizon],"algorithm",None) != selection.get("algorithm")):
        raise ValueError("Model evaluation boundary, algorithm or horizon mismatch")
    return horizon


def read_registry(path):
    path = Path(path)
    if not path.exists():
        return {"version": 1, "models": {}}
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("version") != 1 or not isinstance(manifest.get("models"), dict):
        raise ValueError("Invalid model registry")
    return manifest


def under_registry(path, file):
    root = Path(path).resolve().parent
    file = Path(file).resolve()
    if not file.is_relative_to(root) or file.suffix != ".joblib":
        raise ValueError("Trusted bundle must be a .joblib file beneath the registry directory")
    return file.relative_to(root).as_posix()


def register(path, symbol, file):
    """Operator explicitly selects a trusted local bundle; no network model downloads."""
    if symbol not in SYMBOLS:
        raise ValueError("Unsupported pair")
    relative = under_registry(path, file)
    raw = Path(file).read_bytes()
    bundle = joblib.load(io.BytesIO(raw))
    horizon = verify_bundle(bundle, symbol)
    manifest = read_registry(path)
    manifest["models"][symbol] = {"file": relative,
                                  "sha256": hashlib.sha256(raw).hexdigest(),
                                  "horizon_minutes": horizon}
    atomic_write(path, lambda p: p.write_text(json.dumps(manifest, indent=2), encoding="utf-8"))
    return manifest["models"][symbol]


def load_registered(path, symbol):
    row = read_registry(path)["models"].get(symbol)
    if row is None:
        return None, None
    if not isinstance(row, dict):
        raise ValueError("Invalid registry entry")
    root = Path(path).resolve().parent
    file = root / row["file"]
    if under_registry(path, file) != row["file"]:
        raise ValueError("Invalid registry path")
    raw = file.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != row.get("sha256"):
        raise ValueError("Registered model checksum mismatch; review and register again")
    bundle = joblib.load(io.BytesIO(raw))
    if verify_bundle(bundle, symbol) != row.get("horizon_minutes"):
        raise ValueError("Registry horizon mismatch")
    return bundle, digest


def scheduled_tick(now, delay=60):
    if not 15 <= delay <= 110:
        raise ValueError("Publication delay must be 15–110 seconds")
    tick = floor_time(now) + timedelta(seconds=delay)
    return tick if tick > now else tick + STEP


def wait_payload(symbol, reason, as_of):
    return {**wait_result(symbol, reason, as_of), "source": "twelvedata"}


def evaluate_cycle(symbol, registry, clock=utc_now, reader=read_candles, loader=load_registered):
    """Use observed current slot, never replay an earlier slot as a live forecast."""
    started = timestamp(clock())
    slot = floor_time(started)
    digest = None
    try:
        if not market_open(started):
            result = wait_payload(symbol, "Conventional FX session closed", started)
        else:
            bundle, digest = loader(registry, symbol)
            if bundle is None:
                result = wait_payload(symbol, "No eligible registered model", started)
            else:
                frame, quality = reader(symbol, started, require_live=True)
                result = score(bundle, frame, started, quality, require_live=True)
    except Exception as exc:
        # Fail closed even on corrupt local bundles or stale/malformed feed data.
        # No raw exception or connection string is emitted.
        LOG.warning("%s prediction unavailable (%s)", symbol, type(exc).__name__)
        result = wait_payload(symbol, "Model or market data unavailable; inspect local configuration", started)
    published = timestamp(clock())
    if published < slot:
        raise ValueError("Clock moved backwards; refuse to record cycle")
    if published-slot > MAX_AGE:
        result = wait_payload(symbol, "Publication window expired", published)
    elif result.get("decision_at") and timestamp(result["decision_at"]) != slot:
        result = wait_payload(symbol, "Latest close does not match current prediction slot", published)
    return slot, published, digest, result


def forecast_rows(result, slot, published, model_sha):
    """Extract only actual model probabilities, including policy abstentions."""
    rows = []
    if result.get("source") != "twelvedata" or result.get("research_only") is not True:
        raise ValueError("Market source or research mode mismatch")
    if published < slot or published-slot > MAX_AGE:
        if any("probabilities" in h for h in result.get("horizons", [])):
            raise ValueError("Late model output cannot be recorded")
        return rows
    for horizon in result.get("horizons", []):
        probs = horizon.get("probabilities")
        if probs is None:
            continue
        minutes = horizon["minutes"]
        if (not model_sha or minutes not in HORIZONS or set(probs) != set(CLASSES)
                or horizon["decision"] not in ("UP","DOWN","WAIT")):
            raise ValueError("Invalid forecast output")
        values = [float(probs[k]) for k in CLASSES]
        if any(not math.isfinite(v) or not 0 <= v <= 1 for v in values) or not math.isclose(sum(values),1,abs_tol=1e-5):
            raise ValueError("Invalid probability distribution")
        decision = timestamp(result["decision_at"])
        expiry = timestamp(horizon["expiry_at"])
        price = float(result["entry_price_proxy"])
        payout, tie = float(result["policy"]["payout"]), float(result["policy"]["tie_return"])
        if (decision != slot or expiry != slot+timedelta(minutes=minutes)
                or published >= expiry or not math.isfinite(price) or price <= 0
                or not 0 < payout <= 1 or not -1 <= tie <= 0):
            raise ValueError("Invalid forecast time, price or policy")
        rows.append((minutes, decision, expiry, price, *values, horizon["decision"], payout, tie))
    if len({r[0] for r in rows}) != len(rows):
        raise ValueError("Duplicate forecast horizon")
    return rows


def cycle_exists(dsn, symbol, slot):
    with psycopg.connect(dsn) as conn:
        return conn.execute("SELECT 1 FROM live_prediction_cycles WHERE symbol=%s AND slot_at=%s",
                            (symbol, slot)).fetchone() is not None


def record_cycle(dsn, symbol, slot, published, digest, result):
    rows = forecast_rows(result, slot, published, digest)
    if symbol not in SYMBOLS or result.get("symbol") != symbol or result.get("status") not in ("WAIT","RESEARCH"):
        raise ValueError("Malformed prediction cycle")
    with psycopg.connect(dsn) as conn, conn.cursor() as cur:
        cur.execute("SET LOCAL lock_timeout = '5s'")
        cur.execute("SET LOCAL statement_timeout = '10s'")
        cur.execute("""
            INSERT INTO live_prediction_cycles(symbol,slot_at,published_at,status,model_sha,result)
            VALUES (%s,%s,%s,%s,%s,%s) ON CONFLICT (symbol,slot_at) DO NOTHING RETURNING id
        """, (symbol,slot,published,result["status"],digest,Jsonb(result)))
        row = cur.fetchone()
        if not row:
            return False
        if rows:
            cur.executemany("""
            INSERT INTO live_prediction_forecasts
            (cycle_id,horizon_minutes,decision_at,expiry_at,entry_price,p_down,p_tie,p_up,
             paper_decision,payout,tie_return)
            VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
            """, [(row[0],*f) for f in rows])
        return True


def outcome(decision, expiry, entry, paper_decision, payout, tie_return, observed, as_of):
    """Label only fully observed consecutive candles ending at the exact expiry."""
    if as_of < expiry + PUBLISH_GRACE:
        return None
    required = [decision + i*STEP for i in range(int((expiry-decision)/STEP))]
    if [r[0] for r in observed] != required or any(not math.isfinite(r[1]) or r[1] <= 0 for r in observed):
        return ("missing_data",None,None,None) if as_of >= expiry+GAP_GRACE else None
    if not observed:
        return None
    close = float(observed[-1][1])
    actual = "UP" if close > entry else "DOWN" if close < entry else "TIE"
    value = None if paper_decision == "WAIT" else (tie_return if actual == "TIE" else payout if actual == paper_decision else -1.)
    return ("settled",actual,close,value)


def settle_due(dsn, as_of, limit=5000):
    count = {"settled":0,"missing_data":0,"pending_gaps":0}
    with psycopg.connect(dsn) as conn, conn.cursor() as cur:
        cur.execute("""
            SELECT f.cycle_id,f.horizon_minutes,c.symbol,f.decision_at,f.expiry_at,
                   f.entry_price,f.paper_decision,f.payout,f.tie_return
            FROM live_prediction_forecasts f
            JOIN live_prediction_cycles c ON c.id=f.cycle_id
            LEFT JOIN live_prediction_outcomes o ON o.cycle_id=f.cycle_id AND o.horizon_minutes=f.horizon_minutes
            WHERE o.cycle_id IS NULL AND f.expiry_at <= %s
            ORDER BY f.expiry_at LIMIT %s
        """, (as_of-PUBLISH_GRACE,limit))
        due = cur.fetchall()
        for cid,minutes,symbol,decision,expiry,entry,side,payout,tie in due:
            cur.execute("""
                SELECT candle_time,close FROM candles
                WHERE source='twelvedata' AND symbol=%s AND timeframe_minutes=5
                  AND candle_time >= %s AND candle_time < %s ORDER BY candle_time
            """, (symbol.replace("/",""),decision,expiry))
            result = outcome(decision,expiry,entry,side,payout,tie,cur.fetchall(),as_of)
            if result is None:
                count["pending_gaps"] += 1
                continue
            cur.execute("""
                INSERT INTO live_prediction_outcomes
                (cycle_id,horizon_minutes,resolved_at,status,actual,expiry_price,net_stake_units)
                VALUES (%s,%s,%s,%s,%s,%s,%s)
                ON CONFLICT (cycle_id,horizon_minutes) DO NOTHING
            """, (cid,minutes,as_of,*result))
            count[result[0]] += cur.rowcount
    return count


def summary(dsn):
    with psycopg.connect(dsn) as conn, conn.cursor() as cur:
        cur.execute("""
            SELECT symbol,status,count(*) FROM live_prediction_cycles GROUP BY symbol,status ORDER BY symbol,status
        """)
        cycles = [{"symbol":s,"status":status,"count":n} for s,status,n in cur.fetchall()]
        cur.execute("""
            SELECT c.symbol, f.horizon_minutes, c.model_sha, count(*) AS forecasts,
                count(*) FILTER (WHERE o.status='settled') AS settled,
                count(*) FILTER (WHERE o.status='missing_data') AS missing_data,
                count(*) FILTER (WHERE o.cycle_id IS NULL) AS pending,
                avg(CASE WHEN o.status='settled' THEN
                    (o.actual=CASE WHEN f.p_down>=f.p_tie AND f.p_down>=f.p_up THEN 'DOWN'
                                   WHEN f.p_tie>=f.p_up THEN 'TIE' ELSE 'UP' END)::int END)::float8 AS accuracy,
                avg(CASE WHEN o.status='settled' THEN
                  -ln(greatest(1e-15,CASE o.actual WHEN 'DOWN' THEN f.p_down
                    WHEN 'TIE' THEN f.p_tie ELSE f.p_up END)) END)::float8 AS log_loss,
                avg(CASE WHEN o.status='settled' THEN
                  power(f.p_down-(o.actual='DOWN')::int,2)
                  +power(f.p_tie-(o.actual='TIE')::int,2)
                  +power(f.p_up-(o.actual='UP')::int,2) END)::float8 AS brier_multiclass,
                count(o.net_stake_units) AS directional_outcomes,
                count(*) FILTER (WHERE o.status='settled' AND o.net_stake_units IS NOT NULL
                                   AND o.actual=f.paper_decision) AS directional_wins,
                count(*) FILTER (WHERE o.status='settled' AND o.net_stake_units IS NOT NULL
                                   AND o.actual='TIE') AS directional_ties,
                count(*) FILTER (WHERE o.status='settled' AND o.net_stake_units IS NOT NULL
                                   AND o.actual<>'TIE' AND o.actual<>f.paper_decision) AS directional_losses,
                sum(o.net_stake_units) AS hypothetical_net_units
            FROM live_prediction_forecasts f
            JOIN live_prediction_cycles c ON c.id=f.cycle_id
            LEFT JOIN live_prediction_outcomes o ON o.cycle_id=f.cycle_id AND o.horizon_minutes=f.horizon_minutes
            GROUP BY c.symbol,f.horizon_minutes,c.model_sha ORDER BY c.symbol,f.horizon_minutes,c.model_sha
        """)
        keys = [d.name for d in cur.description]
        metrics = [dict(zip(keys,row,strict=True)) for row in cur.fetchall()]
        for row in metrics:
            decided = row["directional_wins"]+row["directional_losses"]
            row["directional_win_rate_excluding_ties"] = row["directional_wins"]/decided if decided else None
    return {"research_only":True,"source":"twelvedata","cycles":cycles,"metrics":metrics,
            "note":"Independent, potentially overlapping feed-close forecasts; not executed trades, portfolio returns or verified broker settlements."}


def latest(dsn, symbols):
    with psycopg.connect(dsn) as conn, conn.cursor() as cur:
        cur.execute("""
            SELECT DISTINCT ON (symbol) symbol,slot_at,published_at,model_sha,result
            FROM live_prediction_cycles WHERE symbol=ANY(%s)
            ORDER BY symbol,slot_at DESC
        """, (list(symbols),))
        rows = cur.fetchall()
    return {"research_only":True,"source":"twelvedata","predictions":[
        {"symbol":symbol,"slot_at":slot.isoformat(),"published_at":published.isoformat(),
         "model_sha":digest,"result":result} for symbol,slot,published,digest,result in rows]}


def run_once(dsn, symbols, registry, clock=utc_now):
    settled = settle_due(dsn, timestamp(clock()))
    for symbol in symbols:
        if cycle_exists(dsn,symbol,floor_time(timestamp(clock()))):
            continue
        slot, published, digest, result = evaluate_cycle(symbol,registry,clock)
        if record_cycle(dsn,symbol,slot,published,digest,result):
            LOG.info("%s %s %s",symbol,slot,result["status"])
    return settled


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command",required=True)
    registration = sub.add_parser("register",help="Explicitly approve a trusted screened local bundle")
    registration.add_argument("--symbol",choices=SYMBOLS,required=True)
    registration.add_argument("--bundle",type=Path,required=True)
    registration.add_argument("--registry",type=Path,default=DEFAULT_REGISTRY)
    run = sub.add_parser("run",help="Research-only scheduled inference and settlement")
    run.add_argument("--symbols",choices=SYMBOLS,nargs="+",default=["USD/CAD"])
    run.add_argument("--registry",type=Path,default=DEFAULT_REGISTRY)
    run.add_argument("--delay-seconds",type=int,default=60)
    run.add_argument("--once",action="store_true")
    sub.add_parser("summary",help="Prediction status and hypothetical outcome counts")
    last = sub.add_parser("latest",help="Latest persisted research cycle per requested pair")
    last.add_argument("--symbols",choices=SYMBOLS,nargs="+",default=["USD/CAD"])
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(message)s")
    try:
        if args.command=="register":
            print(json.dumps(register(args.registry,args.symbol,args.bundle),indent=2))
            return
        dsn = os.environ["DATABASE_URL"]
        if args.command=="summary":
            print(json.dumps(summary(dsn),indent=2,allow_nan=False))
            return
        if args.command=="latest":
            print(json.dumps(latest(dsn,args.symbols),indent=2,allow_nan=False))
            return
        if not 15<=args.delay_seconds<=110:
            parser.error("Publication delay must be 15–110 seconds")
        symbols = list(dict.fromkeys(args.symbols))
        if args.once:
            print(json.dumps(run_once(dsn,symbols,args.registry),indent=2))
            return
        while True:
            tick = scheduled_tick(utc_now(),args.delay_seconds)
            time.sleep(max(0,(tick-utc_now()).total_seconds()))
            try:
                run_once(dsn,symbols,args.registry)
            except Exception as exc:
                LOG.error("Prediction cycle failed (%s); retry next slot",type(exc).__name__)
    except Exception as exc:
        # Avoid printing database DSNs, file contents or third-party/model errors.
        parser.exit(1,f"Prediction command stopped ({type(exc).__name__}); check registry/database configuration\n")


if __name__=="__main__":
    main()
