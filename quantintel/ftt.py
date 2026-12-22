"""Train and score research-only exact-expiry forex forecasts."""
import argparse
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
import psycopg

from quantintel.ftt_features import (
    CLASSES, FEATURE_COLUMNS, FEATURE_VERSION, HORIZONS, TIMEFRAMES, build_ftt_features, completed_candles,
)
from quantintel.ftt_model import fit_horizon, paper_choice, split_boundaries
from quantintel.twelve_data import SYMBOLS, market_open

UTC = timezone.utc
SOURCE = "twelvedata"


def now_utc():
    return datetime.now(UTC)


def read_candles(symbol, as_of, require_live=False):
    if symbol not in SYMBOLS:
        raise ValueError("Unsupported pair")
    if not os.getenv("DATABASE_URL"):
        raise ValueError("Set DATABASE_URL to the Twelve Data research database")
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
        with conn.cursor() as cur:
            cur.execute("""
                SELECT candle_time, open, high, low, close FROM candles
                WHERE source=%s AND symbol=%s AND timeframe_minutes=5 AND candle_time <= %s
                ORDER BY candle_time
            """, (SOURCE, symbol.replace("/", ""), as_of))
            frame = pd.DataFrame(cur.fetchall(), columns=["timestamp", "open", "high", "low", "close"])
            quality = None
            if require_live:
                cur.execute("""
                    SELECT observed_at, report FROM twelve_data_quality
                    WHERE symbol=%s AND kind='live' AND observed_at <= %s
                    ORDER BY observed_at DESC, id DESC LIMIT 1
                """, (symbol, as_of))
                quality = cur.fetchone()
    return frame, quality


def atomic_write(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    os.close(fd)
    try:
        writer(Path(name))
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def train_models(frame, symbol, algorithm, as_of, *, payout=.8, edge=.03,
                 tie_return=0., threads=2, trees=150):
    if symbol not in SYMBOLS:
        raise ValueError("Unsupported pair")
    # Reject invalid policy before training.
    paper_choice([.4, .2, .4], payout, edge, tie_return)
    candles = completed_candles(frame, as_of)
    if candles.empty:
        raise ValueError("No completed candles")
    features = build_ftt_features(candles)
    boundaries = split_boundaries(features)
    models, reports, unavailable = {}, {}, {}
    for minutes in HORIZONS:
        try:
            model, report = fit_horizon(
                candles, features, minutes, boundaries, algorithm=algorithm,
                payout=payout, edge=edge, tie_return=tie_return, threads=threads, trees=trees)
        except ValueError as exc:
            if "insufficient" not in str(exc):
                raise
            unavailable[str(minutes)] = str(exc)
            continue
        models[minutes], reports[str(minutes)] = model, report
    if not models:
        raise ValueError("No usable horizons: " + "; ".join(unavailable.values()))
    report = {
        "research_only": True, "symbol": symbol, "source": SOURCE, "algorithm": algorithm,
        "feature_version": FEATURE_VERSION, "features": list(FEATURE_COLUMNS),
        "data_start": candles.timestamp.min().isoformat(),
        "data_end": candles.timestamp.max().isoformat(),
        "completed_candles": len(candles), "ready_feature_rows": int(features.ready.sum()),
        "train_calibration_boundary": boundaries[0].isoformat(),
        "calibration_test_boundary": boundaries[1].isoformat(),
        "horizons": reports, "unavailable_horizons": unavailable,
    }
    bundle = {"feature_version": FEATURE_VERSION, "feature_columns": tuple(FEATURE_COLUMNS),
              "symbol": symbol, "source": SOURCE, "algorithm": algorithm,
              "models": models, "policy": {"payout": payout, "edge": edge, "tie_return": tie_return},
              "research_only": True}
    return bundle, report


def wait_result(symbol, reason, as_of):
    return {"symbol": symbol, "as_of": pd.Timestamp(as_of).isoformat(), "research_only": True,
            "status": "WAIT", "reason": reason, "horizons": [
                {"minutes": minutes, "decision": "WAIT"} for minutes in HORIZONS]}


def score(bundle, frame, as_of, quality=None, require_live=True):
    symbol = bundle.get("symbol")
    if (bundle.get("source") != SOURCE or not bundle.get("research_only")
            or bundle.get("feature_version") != FEATURE_VERSION
            or tuple(bundle.get("feature_columns", ())) != FEATURE_COLUMNS):
        raise ValueError("Model/source/feature schema mismatch; retrain")
    as_of = pd.Timestamp(as_of)
    if as_of.tzinfo is None:
        raise ValueError("as_of must include a timezone")
    if frame.empty:
        return wait_result(symbol, "No market data", as_of)
    candles = completed_candles(frame, as_of)
    if candles.empty:
        return wait_result(symbol, "No completed candles", as_of)
    latest = candles.timestamp.iloc[-1]
    decision_at = latest + pd.Timedelta(minutes=5)
    age = (as_of - decision_at).total_seconds()
    if not 0 <= age <= 120:
        return wait_result(symbol, "Stale data: latest completed close exceeds 120 seconds", as_of)
    if require_live:
        if not market_open(as_of.to_pydatetime()):
            return wait_result(symbol, "Conventional FX session closed", as_of)
        if quality is None:
            return wait_result(symbol, "No live collector quality report", as_of)
        observed, report = quality
        observed_age = (as_of - pd.Timestamp(observed)).total_seconds()
        if (not 0 <= observed_age <= 180 or report.get("ready_for_research") is not True
                or not report.get("last") or pd.Timestamp(report["last"]) != latest):
            return wait_result(symbol, "Live collector quality check not current or failed", as_of)
    row = build_ftt_features(candles).iloc[[-1]]
    if not bool(row.ready.iloc[0]):
        return wait_result(symbol, "Insufficient contiguous or higher-timeframe history", as_of)
    result = {"symbol": symbol, "as_of": as_of.isoformat(), "status": "RESEARCH",
              "research_only": True, "source": SOURCE, "decision_at": decision_at.isoformat(),
              "entry_price_proxy": float(row.entry_price.iloc[0]), "regime": str(row.regime.iloc[0]),
              "close_age_seconds": age, "horizons": [], "policy": bundle["policy"],
              "market_context": {str(m): {key: float(row.iloc[0][f"m{m}_{key}"])
                                            for key in ("adx","rsi","bb_width","atr_relative")}
                                 for m in TIMEFRAMES}}
    for minutes in HORIZONS:
        model = bundle["models"].get(minutes)
        if not model or decision_at <= pd.Timestamp(model.evaluated_through):
            result["horizons"].append({"minutes": minutes, "decision": "WAIT",
                                       "reason": "Model unavailable or forecast overlaps evaluation period"})
            continue
        probs = model.probabilities(row)[0]
        result["horizons"].append({
            "minutes": minutes,
            "expiry_at": (decision_at+pd.Timedelta(minutes=minutes)).isoformat(),
            "probabilities": {label: float(p) for label, p in zip(CLASSES, probs, strict=True)},
            "max_class_probability": float(max(probs)),
            **paper_choice(probs, **bundle["policy"]),
        })
    if all(h["decision"] == "WAIT" for h in result["horizons"]):
        result["status"] = "WAIT"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train")
    train.add_argument("--symbol", choices=SYMBOLS, required=True)
    train.add_argument("--algorithm", choices=["xgboost", "lightgbm", "both"], default="both")
    train.add_argument("--output", type=Path, default=Path("artifacts"))
    train.add_argument("--payout", type=float, default=.8, help="Hypothetical net profit per unit stake")
    train.add_argument("--edge", type=float, default=.03)
    train.add_argument("--tie-return", type=float, default=0.)
    train.add_argument("--threads", type=int, default=2)
    predict = sub.add_parser("predict")
    predict.add_argument("--symbol", choices=SYMBOLS, required=True)
    predict.add_argument("--bundle", type=Path, required=True, help="Load only your own trusted model")
    predict.add_argument("--as-of", help="Historical Twelve Data database replay timestamp, with timezone")
    args = parser.parse_args()
    as_of = now_utc()
    if args.command == "predict" and args.as_of:
        as_of = pd.Timestamp(args.as_of)
        if as_of.tzinfo is None or as_of > pd.Timestamp(now_utc()):
            parser.error("--as-of must include a timezone and must not be in the future")
    try:
        frame, quality = read_candles(args.symbol, as_of,
                                      require_live=args.command == "predict" and not args.as_of)
        if args.command == "train":
            if not 1 <= args.threads <= 8:
                parser.error("--threads must be between 1 and 8")
            algorithms = ("xgboost", "lightgbm") if args.algorithm == "both" else (args.algorithm,)
            outputs = []
            for algorithm in algorithms:
                bundle, report = train_models(
                    frame, args.symbol, algorithm, as_of, payout=args.payout, edge=args.edge,
                    tie_return=args.tie_return, threads=args.threads)
                report["input"] = "postgresql"
                directory = args.output / args.symbol.replace("/", "") / algorithm
                # One versioned bundle includes the corresponding report so it cannot become detached.
                bundle["report"] = report
                atomic_write(directory / "model.joblib", lambda p: joblib.dump(bundle, p))
                atomic_write(directory / "report.json",
                             lambda p: p.write_text(json.dumps(report, indent=2, allow_nan=False)))
                outputs.append(str(directory))
            print(json.dumps({"research_only": True, "output": outputs}))
        else:
            bundle = joblib.load(args.bundle)
            if bundle.get("report", {}).get("input") != "postgresql":
                raise ValueError("Model must have Twelve Data database provenance; retrain the bundle")
            if bundle.get("symbol") != args.symbol:
                raise ValueError("Bundle currency pair does not match")
            print(json.dumps(score(bundle, frame, as_of, quality, require_live=not args.as_of),
                             indent=2, allow_nan=False))
    except ValueError as exc:
        parser.exit(1, f"Research command stopped: {exc}\n")


if __name__ == "__main__":
    main()
