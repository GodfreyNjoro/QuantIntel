"""Read-only local market intelligence dashboard for frozen range research."""
import argparse
import copy
import hashlib
import io
import json
import logging
import math
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import joblib
import pandas as pd
import psycopg

from quantintel import ranges, prospective
from quantintel.adaptive import fingerprint, forward_coverage, grid, utc
from quantintel.events import MAX_HORIZON, cooldown_indices
from quantintel.ftt import now_utc
from quantintel.ftt_backtest import feature_drift
from quantintel.ftt_features import BASE_STEP
from quantintel.research import validate
from quantintel.twelve_data import SYMBOLS, market_open

LOG = logging.getLogger(__name__)
ASSETS = Path(__file__).with_name("dashboard_assets")
MAX_AGE = pd.Timedelta(seconds=120)
MIN_DRIFT_EVENTS = 100
TASKS = ("persistence", "breakout", "direction")


def stamp(value):
    return utc(value).isoformat()


def read_report(directory, symbol):
    if directory is None:
        return {}
    report = json.loads((directory / "range_report.json").read_text(encoding="utf-8"))
    if report.get("symbol") != symbol or report.get("research_only") is not True or report.get("source") != "twelvedata":
        raise ValueError("Wrong source, symbol or artifact type")
    return report


def lock_specs(directory, report):
    """Require explicit run selection and the original, matching task manifests."""
    specs, failures = {}, {}
    for task in TASKS:
        row = report.get("forward_tests", {}).get(task, {})
        if row.get("status") != "locked":
            failures[task] = "No qualifying frozen model"
            continue
        try:
            folder = directory / "locks" / task
            lock = json.loads((folder / "forward-lock.json").read_text(encoding="utf-8"))
            if lock != {k: v for k, v in row.items() if k != "status"} or lock["symbol"] != report["symbol"]:
                raise ValueError("Manifest mismatch")
            # Validate unchanged Phase 7.5 metadata against its declared end.
            # This invokes no evaluation and is NOT permission to score outcomes.
            start, end = ranges.check_lock(lock, task, grid(lock["forward_end_exclusive"]))
            history, cutoff = grid(lock["history_start"]), grid(lock["development_end_exclusive"])
            if not history < cutoff <= utc(lock["locked_at"]) < start < end:
                raise ValueError("Invalid history boundaries")
            specs[task] = (lock, folder)
        except Exception:
            failures[task] = "Frozen manifest, code or dependency version mismatch"
    # A single run must have identical sampling history and schedule for every task.
    scopes = {tuple(lock[k] for k in ("history_start", "development_end_exclusive",
              "history_sha256", "forward_start", "forward_end_exclusive")) for lock, _ in specs.values()}
    if len(scopes) > 1:
        failures.update({task: "Inconsistent frozen sampling histories" for task in specs})
        specs.clear()
    return specs, failures


def read_database(symbol, start, as_of):
    """One consistent SQL snapshot, no API requests or database mutations."""
    with psycopg.connect(os.environ["DATABASE_URL"], connect_timeout=5) as conn:
        conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
        conn.execute("SET LOCAL statement_timeout = '30s'")
        with conn.cursor() as cur:
            cur.execute("""
                SELECT candle_time,open,high,low,close FROM candles
                WHERE source='twelvedata' AND symbol=%s AND timeframe_minutes=5
                AND candle_time >= %s AND candle_time < %s ORDER BY candle_time
            """, (symbol.replace("/", ""), start.to_pydatetime(), as_of.floor("5min").to_pydatetime()))
            frame = pd.DataFrame(cur.fetchall(), columns=["timestamp", "open", "high", "low", "close"])
            cur.execute("""
                SELECT observed_at,report FROM twelve_data_quality
                WHERE symbol=%s AND kind='live' AND observed_at<=%s
                ORDER BY observed_at DESC,id DESC LIMIT 1
            """, (symbol, as_of.to_pydatetime()))
            quality = cur.fetchone()
            cur.execute("SELECT utc_day,daily_used,blocked FROM twelve_data_budget WHERE id=1")
            budget = cur.fetchone()
            cur.execute("""
                SELECT count(*) FROM twelve_data_rate_events
                WHERE attempted_at>%s AND attempted_at<=%s
            """, ((as_of-pd.Timedelta(seconds=60)).to_pydatetime(), as_of.to_pydatetime()))
            rolling = cur.fetchone()[0]
            cur.execute("SELECT cooldown_until FROM twelve_data_rate_state WHERE id=1")
            state = cur.fetchone()
    same_day = bool(budget and budget[0] == as_of.date())
    limit = int(os.getenv("TWELVE_DATA_DAILY_LIMIT", "800"))
    minute = int(os.getenv("TWELVE_DATA_MINUTE_LIMIT", "8"))
    return frame, quality, {
        "ledger_day": budget[0].isoformat() if budget else None,
        "daily_used": budget[1] if same_day else 0,
        "daily_limit": limit,
        "rolling_used": rolling, "minute_limit": minute,
        "blocked": bool(same_day and budget[2]),
        "cooldown_until": stamp(state[0]) if state and state[0] and utc(state[0]) > as_of else None,
        "reset_at": stamp(as_of.normalize()+pd.Timedelta(days=1)),
        "note": "Local attempt ledger; not the provider account's remaining balance."
    }


def completed(frame, as_of):
    if frame.empty:
        return frame.copy()
    # Do not normalize a timezone-naive source silently.
    if not isinstance(frame.timestamp.dtype, pd.DatetimeTZDtype):
        if not frame.timestamp.astype(str).str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$", regex=True).all():
            raise ValueError("Missing explicit UTC offset")
    f = validate(frame, 5)
    if (f.timestamp > as_of).any():
        raise ValueError("Future candle")
    f = f[f.timestamp+BASE_STEP <= as_of]
    # Identical conventional-session filtering to the frozen Phase 7.5 audit.
    local = f.timestamp.dt.tz_convert("America/New_York")
    open_mask = (local.dt.dayofweek < 4) | ((local.dt.dayofweek == 4) & (local.dt.hour < 17)) | ((local.dt.dayofweek == 6) & (local.dt.hour >= 17))
    return f.loc[open_mask].reset_index(drop=True)


def data_state(candles, quality, as_of):
    latest = candles.timestamp.iloc[-1]+BASE_STEP if len(candles) else None
    age = (as_of-latest).total_seconds() if latest is not None else None
    fresh = bool(latest is not None and latest == as_of.floor("5min") and 0 <= age <= MAX_AGE.total_seconds())
    quality_ok = False
    observed = None
    report = {}
    if quality:
        observed, report = quality
        observed = utc(observed)
        # Report is a recent successful LIVE collection, not historical backfill.
        quality_ok = bool(as_of-MAX_AGE <= observed <= as_of and latest is not None
                          and observed >= as_of.floor("5min") and report.get("ready_for_research") is True
                          and report.get("fresh") is True and report.get("last")
                          and utc(report["last"])+BASE_STEP == latest)
    session = bool(market_open(as_of))
    return {"latest_close": stamp(latest) if latest is not None else None, "age_seconds": age,
            "fresh": fresh, "quality_ready": quality_ok, "quality_observed": stamp(observed) if observed is not None else None,
            "market_open": session, "ready": fresh and quality_ok and session,
            "quality_policy": report.get("quality_policy"),
            "quality_gate_reason": report.get("quality_gate_reason"),
            "prior_revisions": report.get("prior_conflicting_existing_candles"),
            "latest_candle_matches_stored": report.get("latest_candle_matches_stored")}


QUALITY_REASONS = {
    "provider_error": "Provider request failed",
    "no_completed_candle": "No completed candle returned",
    "before_cutoff": "Latest candle predates the recovery cutoff",
    "latest_candle_conflict": "Latest completed candle conflicts with stored observation",
    "missing_slots": "Provider batch has missing open-session slots",
    "outside_session": "Provider batch contained outside-session candles",
    "stale": "Provider candle is stale",
    "provider_quality_failed": "Provider batch quality or last-candle check failed",
}


def wait_reason(data):
    if not data.get("market_open"):
        return "Market closed"
    if not data.get("fresh"):
        return "Waiting for the next fresh completed candle"
    return QUALITY_REASONS.get(data.get("quality_gate_reason"), "Waiting for current live quality confirmation")


def finite(value):
    return float(value) if pd.notna(value) and math.isfinite(float(value)) else None


def chart_rows(candles, limit=120):
    return [{"time": stamp(row.timestamp), **{name: float(getattr(row, name)) for name in ("open","high","low","close")}}
            for row in candles.tail(limit).itertuples(index=False)]


def load_bundle(folder, lock):
    """Verify identity and bytes before deserializing a trusted local artifact."""
    raw = (folder / "frozen-range-research.joblib").read_bytes()
    if hashlib.sha256(raw).hexdigest() != lock["artifact_sha256"]:
        raise ValueError("Frozen artifact checksum mismatch")
    bundle = joblib.load(io.BytesIO(raw))
    if (bundle.get("kind") != "range_research" or bundle.get("range_version") != ranges.VERSION
            or bundle.get("symbol") != lock["symbol"] or bundle.get("selection") != lock["selection"]
            or bundle.get("model", {}).get("columns") != list(ranges.COLUMNS)
            or set(bundle.get("reference", {})) != set((*ranges.COLUMNS, "event_width_atr"))):
        raise ValueError("Frozen bundle schema mismatch")
    return bundle


def task_status(task, lock, folder, candles, sampled, row, data, as_of):
    start, end = grid(lock["forward_start"]), grid(lock["forward_end_exclusive"])
    cutoff, history = grid(lock["development_end_exclusive"]), grid(lock["history_start"])
    minutes = lock["selection"]["minutes"]
    old = candles[(candles.timestamp >= history) & (candles.timestamp < cutoff)]
    period_end = min(end, as_of.floor("5min"))
    coverage = forward_coverage(candles, start, period_end) if period_end > start else {"expected": 0, "observed": 0, "coverage_fraction": None}
    fraction = (min(max(as_of, start), end)-start)/(end-start)
    out = {"task": task, "algorithm": lock["selection"]["algorithm"], "minutes": minutes,
           "status": "WAIT", "reason": "Waiting for a current eligible event", "probability": None,
           "forward_start": stamp(start), "forward_end": stamp(end), "elapsed_fraction": float(fraction),
           "coverage": coverage, "minimum_coverage": lock["minimum_coverage"],
           "forward_state": "awaiting_start" if as_of < start else "collecting" if as_of < end else "mature",
           "history_verified": False, "artifact_verified": False, "drift": None,
           "lock_sha256": prospective.lock_hash(lock), "artifact_sha256": lock["artifact_sha256"]}
    if fingerprint(old) != lock["history_sha256"]:
        out["reason"] = "Locked development history changed or is missing"
        return out
    out["history_verified"] = True
    try:
        bundle = load_bundle(folder, lock)
    except Exception:
        out["reason"] = "Frozen artifact unavailable or checksum/schema mismatch"
        return out
    out["artifact_verified"] = True
    # No labels or outcome performance are calculated. PSI compares sampled
    # decision features, not an evaluation of prediction correctness.
    monitored = sampled[(sampled.decision_at >= start) & (sampled.decision_at < end)]
    out["drift_events"] = len(monitored)
    if len(monitored) >= MIN_DRIFT_EVENTS:
        drift = feature_drift(bundle["reference"], monitored)
        raw = drift["feature_psi"].pop("event_width_atr")
        out["drift"] = {"raw_width_psi": raw, "model_feature_psi": drift["feature_psi"],
                        "flagged_model_features": [k for k in drift["flags"] if k != "event_width_atr"],
                        "max_model_psi": max(drift["feature_psi"].values())}
    # Do not inspect or automatically evaluate even a mature forward interval.
    if (folder / "forward-report.json").exists() and as_of >= end:
        out["forward_state"] = "evaluated"
    if not start <= as_of < end:
        out["reason"] = "Outside locked forward interval"
    elif not data["ready"]:
        out["reason"] = wait_reason(data)
    elif row is None:
        out["reason"] = "No current consolidation event after the 60-minute cooldown"
    elif row.decision_at != as_of.floor("5min") or row.decision_at+pd.Timedelta(minutes=MAX_HORIZON) >= end:
        out["reason"] = "Decision not in the eligible current forward slot"
    else:
        features = row.to_frame().T.astype({c: float for c in ranges.COLUMNS})
        p = float(ranges.predict_binary(bundle["model"], features)[0])
        if not math.isfinite(p) or not 0 <= p <= 1:
            raise ValueError("Invalid calibrated probability")
        out.update(status="RESEARCH", reason="Current sampled event; independent binary estimate",
                   probability=p, decision_at=stamp(row.decision_at),
                   horizon_end=stamp(row.decision_at+pd.Timedelta(minutes=minutes)))
        if "benchmarks" in bundle:
            out["benchmarks"] = {k: prospective.probability(v[0])
                                 for k,v in ranges.benchmark_predictions(bundle["benchmarks"],features).items()}
    return out


def coherence(tasks):
    """Never normalize independently trained outputs or show contradictory pairs."""
    a, b = tasks.get("persistence", {}), tasks.get("breakout", {})
    if (a.get("probability") is not None and b.get("probability") is not None
            and a["minutes"] == b["minutes"] and a["decision_at"] == b["decision_at"]
            and a["probability"]+b["probability"] > 1+1e-12):
        for item in (a, b):
            item.update(status="WAIT", probability=None, reason="Independent estimates violate probability consistency")
        return False
    return True


class FeatureCache:
    """Reuse causal computation only while the entire ordered OHLC frame is identical."""
    def __init__(self):
        self.key = None
        self.value = None

    def read(self, candles):
        key = fingerprint(candles)
        if self.key != key:
            f = ranges.range_features(candles)
            sampled = f.iloc[cooldown_indices(f.decision_at, f.eligible)].copy()
            self.value = (f.iloc[-1].copy(), sampled)
            self.key = key
        return self.value


def snapshot(symbol, directory=None, clock=now_utc, reader=read_database, feature_cache=None):
    as_of = utc(clock())
    result = {"source": "twelvedata", "symbol": symbol, "research_only": True,
              "live_registration_supported": False, "as_of": stamp(as_of), "status": "WAIT",
              "reason": "No currently eligible research forecast", "candles": [], "tasks": {},
              "data": {}, "budget": {}, "market": {}, "development": {}, "coherent": True}
    try:
        report = read_report(directory, symbol)
        specs, failures = lock_specs(directory, report)
    except Exception:
        report, specs = {}, {}
        failures = dict.fromkeys(TASKS, "Explicit run unavailable or invalid")
    result["run"] = directory.name if directory is not None else None
    # When no compatible lock is available, show recent market data only.
    start = grid(next(iter(specs.values()))[0]["history_start"]) if specs else as_of.floor("5min")-pd.Timedelta(days=45)
    frame, quality, budget = reader(symbol, start, as_of)
    candles = completed(frame, as_of)
    data = data_state(candles, quality, as_of)
    result.update(data=data, budget=budget, candles=chart_rows(candles))
    row, sampled = None, pd.DataFrame(columns=["decision_at"])
    if len(candles) >= 25:
        cache = feature_cache if feature_cache is not None else FeatureCache()
        last, sampled = cache.read(candles)
        result["input_sha256"] = cache.key
        row = last if len(sampled) and sampled.decision_at.iloc[-1] == last.decision_at else None
        # Rolling market context is distinct from a locked model event.
        result["market"] = {"regime": str(last.regime) if last.ready else "warming up",
                            "ready": bool(last.ready), "eligible": bool(last.eligible), "sampled": row is not None,
                            "decision_at": stamp(last.decision_at), "close": finite(last.entry_price),
                            "support": finite(last.support) if last.ready else None,
                            "resistance": finite(last.resistance) if last.ready else None,
                            "adx": finite(last.m5_adx), "rsi": finite(last.m5_rsi),
                            "compression": finite(last.compression_ratio)}
        if len(sampled):
            event = sampled.iloc[-1]
            result["market"]["last_event"] = {"decision_at": stamp(event.decision_at),
                "support": finite(event.support), "resistance": finite(event.resistance),
                "next_eligible_at": stamp(event.decision_at+pd.Timedelta(minutes=MAX_HORIZON))}
    for task in TASKS:
        selection = report.get("selections", {}).get(task)
        if selection:
            for candidate in report.get("candidates", []):
                if all(candidate.get(k) == selection.get(k) for k in ("task","algorithm","minutes")):
                    d = candidate["development"]
                    result["development"][task] = {"accuracy": d["model"]["accuracy"], "skill": d["log_loss_skill"],
                                                   "ece": d["calibration"]["ece"], "samples": d["scored_rows"]}
                    break
        if task not in specs:
            result["tasks"][task] = {"task": task, "status": "WAIT", "probability": None, "reason": failures[task]}
            continue
        try:
            result["tasks"][task] = task_status(task, *specs[task], candles, sampled, row, data, as_of)
        except Exception as exc:
            LOG.warning("%s monitoring unavailable (%s)", task, type(exc).__name__)
            result["tasks"][task] = {"task": task, "status": "WAIT", "probability": None, "reason": "Frozen model or feature check failed"}
    result["coherent"] = coherence(result["tasks"])
    if any(t["status"] == "RESEARCH" for t in result["tasks"].values()):
        result.update(status="RESEARCH", reason="Independent current event estimates; not a trading signal")
    elif not data["ready"]:
        result["reason"] = wait_reason(data)
    # Check the actual publication time, not just the pre-query clock.
    return expire(result, utc(clock()))


def expire(result, now):
    """Fail closed when a cached snapshot or its decision slot ages out."""
    result = copy.deepcopy(result)
    now = utc(now)
    result["served_at"] = stamp(now)
    age = now-utc(result["as_of"])
    fresh_snapshot = pd.Timedelta(0) <= age <= MAX_AGE
    if not fresh_snapshot:
        result["data"].update(fresh=False, ready=False)
    latest = result["data"].get("latest_close")
    if latest:
        close_age = now-utc(latest)
        result["data"]["age_seconds"] = close_age.total_seconds()
        if close_age > MAX_AGE or close_age < pd.Timedelta(0) or utc(latest) != now.floor("5min"):
            result["data"].update(fresh=False, ready=False)
    result["data"]["market_open"] = bool(market_open(now))
    if not result["data"]["market_open"]:
        result["data"]["ready"] = False
    if not result["data"].get("ready") or not fresh_snapshot:
        if result["status"] == "RESEARCH" or not fresh_snapshot:
            result.update(status="WAIT", reason="Snapshot or candle is no longer current")
        for task in result["tasks"].values():
            if task.get("probability") is not None:
                task.update(status="WAIT", probability=None, reason="Current decision window expired")
    ledger=result.get("prospective",{})
    capture=ledger.get("capture")
    if capture and capture.get("observed_at"):
        capture["active"]=pd.Timedelta(0)<=now-utc(capture["observed_at"])<=MAX_AGE
    if "alerts" in result:
        result["alerts"]=operational_alerts(result,result.get("record_enabled",False))
    return result


def unavailable(symbol):
    return {"symbol": symbol, "source": "twelvedata", "research_only": True,
            "live_registration_supported": False, "status": "WAIT", "reason": "Waiting for database snapshot",
            "as_of": stamp(now_utc()), "candles": [], "tasks": {}, "data": {}, "budget": {},
            "market": {}, "development": {}, "coherent": True}


def withhold_unrecorded(result, reason):
    result.update(status="WAIT",reason=reason)
    for task in result["tasks"].values():
        if task.get("probability") is not None:
            task.update(status="WAIT",probability=None,reason=reason)


def operational_alerts(result, record_enabled):
    alerts=[]
    data,budget=result.get("data",{}),result.get("budget",{})
    if data.get("market_open") and (data.get("age_seconds") is None or data["age_seconds"]>360):
        alerts.append("Market feed overdue by more than one five-minute slot; inspect collector")
    if data.get("fresh") and not data.get("quality_ready"):
        alerts.append("Current collector quality gate: "+wait_reason(data))
    if budget.get("blocked"):
        alerts.append("Provider quota blocked; await UTC reset")
    elif budget.get("daily_limit") and budget.get("daily_used",0)>=budget["daily_limit"]-32:
        alerts.append("Local daily credit allowance nearly exhausted")
    if budget.get("cooldown_until"):
        alerts.append("Provider minute cooldown active")
    ledger=result.get("prospective",{})
    if record_enabled and ledger.get("error"):
        alerts.append("Prospective ledger unavailable; unrecorded estimates withheld")
    elif record_enabled and not (ledger.get("capture") or {}).get("active"):
        alerts.append("Prospective recorder heartbeat unavailable or stale")
    if ledger.get("recovery",{} ) and ledger["recovery"]["status"] in ("error","partial"):
        alerts.append("Last gap-recovery window incomplete; delayed retry")
    return alerts


class Monitor:
    def __init__(self, symbol, directory, interval, record=False):
        self.symbol, self.directory, self.interval = symbol, directory, interval
        self.record = record
        self.last_alerts = []
        self.latest = unavailable(symbol)
        self.feature_cache = FeatureCache()
        self.stop = threading.Event()

    def run(self):
        while not self.stop.is_set():
            try:
                result = snapshot(self.symbol, self.directory, feature_cache=self.feature_cache)
                capture_error = False
                if self.record:
                    try:
                        publication = prospective.record_snapshot(os.environ["DATABASE_URL"],result)
                        if publication["inserted"]:
                            LOG.info("Recorded %s new independent research estimate(s)",publication["inserted"])
                        if result["status"]=="RESEARCH" and not publication["accepted"]:
                            withhold_unrecorded(result,publication["reason"])
                    except Exception as exc:
                        LOG.warning("Prospective publication unavailable (%s)",type(exc).__name__)
                        withhold_unrecorded(result,"Prospective ledger unavailable; no unrecorded estimates")
                        capture_error=True
                try:
                    result["prospective"] = prospective.summary(os.environ["DATABASE_URL"],result["run"],self.symbol)
                    if capture_error:
                        result["prospective"]["error"] = True
                except Exception:
                    result["prospective"] = {"error":True}
                result["record_enabled"] = self.record
                result["alerts"] = operational_alerts(result,self.record)
                if result["alerts"]!=self.last_alerts:
                    for alert in result["alerts"]:
                        LOG.warning("%s",alert)
                    self.last_alerts=result["alerts"]
                self.latest = expire(result,now_utc())
            except Exception as exc:
                LOG.warning("Dashboard refresh unavailable (%s)", type(exc).__name__)
                self.latest = unavailable(self.symbol)
                self.latest["reason"] = "Database or candle validation failed; check local configuration"
                self.latest["record_enabled"] = self.record
                self.latest["alerts"] = [self.latest["reason"]]
            self.stop.wait(self.interval)

    def read(self):
        return expire(self.latest, now_utc())


def handler(monitor):
    class Handler(BaseHTTPRequestHandler):
        # Read-only, fixed paths; no file browsing, credentials, CORS or external resources.
        def do_GET(self):
            host = self.headers.get("Host", "").lower()
            if host.split(":")[0] not in ("localhost", "127.0.0.1"):
                self.send_error(403)
                return
            files = {"/": ("index.html", "text/html; charset=utf-8"),
                     "/dashboard.css": ("dashboard.css", "text/css; charset=utf-8"),
                     "/dashboard.js": ("dashboard.js", "application/javascript; charset=utf-8")}
            if self.path == "/api/snapshot":
                body = json.dumps(monitor.read(), allow_nan=False).encode()
                content_type = "application/json; charset=utf-8"
            elif self.path in files:
                filename, content_type = files[self.path]
                body = (ASSETS / filename).read_bytes()
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args):
            pass
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbol", choices=SYMBOLS, default="USD/CAD")
    parser.add_argument("--run", type=Path, default=os.getenv("QUANTINTEL_RANGE_RUN") or None, help="Explicit trusted Phase 7.5 run directory")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--bind", choices=("127.0.0.1", "0.0.0.0"), default="127.0.0.1")
    parser.add_argument("--interval", type=int, default=30, help="Seconds between background database snapshots")
    parser.add_argument("--record", action="store_true", default=os.getenv("QUANTINTEL_RECORD_FORECASTS")=="1",
                        help="Opt-in background prospective publication ledger (requires migration and --run)")
    args = parser.parse_args()
    if args.record and args.run is None:
        parser.error("Recording requires the explicit original Phase 7.5 run")
    if not 15 <= args.interval <= 60 or not 1024 <= args.port <= 65535:
        parser.error("Require interval 15–60 seconds and unprivileged port")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    monitor = Monitor(args.symbol, args.run, args.interval, args.record)
    server = ThreadingHTTPServer((args.bind, args.port), handler(monitor))
    worker = threading.Thread(target=monitor.run, daemon=True)
    worker.start()
    LOG.info("Research dashboard: http://127.0.0.1:%s (no order execution)", args.port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        monitor.stop.set()
        server.server_close()


if __name__ == "__main__":
    main()
