"""Phase 7.4: feed integrity, consolidation persistence and first-close breakouts.

Prospective research only. These outcomes are not fixed-expiry settlement
labels; neither a trade simulator nor a live model registration is supported.
"""
import argparse
import hashlib
import io
import json
import logging
from pathlib import Path
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
import psycopg

from quantintel.adaptive import (
    adaptive_features, calibration_report, development_windows, fingerprint, fit_classifier,
    grid, implementation_digest, lock_times, predict_classifier, runtime_versions, utc,
)
from quantintel.backtest import write_json
from quantintel.feed_audit import audit_feed
from quantintel.ftt import atomic_write, now_utc, read_candles
from quantintel.ftt_backtest import InsufficientData, Window, distribution_reference, feature_drift, purged_window
from quantintel.ftt_features import BASE_STEP, HORIZONS
from quantintel.ftt_model import MIN_ROWS, metrics
from quantintel.twelve_data import SYMBOLS

LOG = logging.getLogger(__name__)
VERSION = 1
CLASSES = ("BREAK_DOWN", "STAY_INSIDE", "BREAK_UP")
ALGORITHMS = ("logistic", "xgboost")
BASELINES = ("prior", "range_location")
MAX_HORIZON = max(HORIZONS)
RANGE_BARS = 24
MIN_COVERAGE = .95
MIN_CLASS = 10
MAX_BREAKOUT_ECE = .05
EVENT_COLUMNS = (
    "event_range_location", "event_width_atr", "compression_ratio",
    "directional_efficiency", "utc_hour_sin", "utc_hour_cos",
    *(f"m{m}_{k}" for m in (5, 15, 60) for k in
      ("rsi", "adx", "roc_10", "di_balance", "atr_relative_relative_to_history",
       "bb_width_relative_to_history")),
)


def cooldown_indices(times, eligible, minutes=MAX_HORIZON):
    """Pre-label non-overlapping decision selection; cooldown does not depend on outcome."""
    last = None
    result = []
    for i in np.flatnonzero(np.asarray(eligible)):
        stamp = times.iloc[i]
        if last is None or stamp-last >= pd.Timedelta(minutes=minutes):
            result.append(i)
            last = stamp
    return np.array(result, dtype=int)


def first_close_labels(candles, indices, lower, upper):
    """Freeze range; every horizon shares a fully observed 60-minute path.

    Close crossings are strict. Intrabar wick crossings are recorded separately
    and are NOT treated as directional events. Future gap invalidates all labels,
    even if an earlier close crossed a boundary.
    """
    indices = np.asarray(indices, dtype=int)
    lower, upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    if (len(indices) != len(lower) or len(lower) != len(upper)
            or (indices < 0).any() or (indices >= len(candles)).any()
            or not np.isfinite(lower).all() or not np.isfinite(upper).all()
            or (lower >= upper).any()):
        raise ValueError("Invalid event indices or frozen range")
    timestamps = pd.DatetimeIndex(candles.timestamp).as_unit("ns")
    if not timestamps.is_monotonic_increasing or timestamps.has_duplicates or timestamps.tz is None:
        raise ValueError("Event candles must be ordered, unique, timezone aware")
    if not timestamps.equals(timestamps.floor("5min")):
        raise ValueError("Event candles must align with the five-minute grid")
    close, high, low = (candles[k].to_numpy(dtype=float) for k in ("close","high","low"))
    if not all(np.isfinite(v).all() for v in (close,high,low)):
        raise ValueError("Nonfinite event candle")
    steps = MAX_HORIZON//5
    n = len(candles)
    positions = indices[:, None] + np.arange(1, steps+1)
    in_range = positions[:, -1] < n
    safe = np.minimum(positions, n-1)
    expected = timestamps.asi8[indices, None] + np.arange(1, steps+1)*BASE_STEP.value
    complete = in_range & (timestamps.asi8[safe] == expected).all(axis=1)
    crossings = np.where(close[safe] > upper[:, None], 2, np.where(close[safe] < lower[:, None], 0, 1))
    wicks = (high[safe] > upper[:, None]) | (low[safe] < lower[:, None])
    out = pd.DataFrame({"decision_at": timestamps[indices]+BASE_STEP, "complete_path": complete})
    for minutes in HORIZONS:
        k = minutes//5
        crossed = crossings[:, :k] != 1
        first = crossed.argmax(axis=1)
        values = np.where(crossed.any(axis=1), crossings[np.arange(len(indices)), first], 1)
        event_at = timestamps[safe[np.arange(len(indices)), first]]+BASE_STEP
        out[f"target_{minutes}"] = pd.Series(values, dtype="Int8").where(complete)
        # Always purge the maximal horizon because path eligibility used it.
        out[f"end_{minutes}"] = pd.Series(timestamps[indices]+BASE_STEP+pd.Timedelta(minutes=minutes)).where(complete)
        out[f"break_at_{minutes}"] = pd.Series(event_at).where(complete & crossed.any(axis=1))
        out[f"wick_only_{minutes}"] = pd.Series(wicks[:, :k].any(axis=1) & ~crossed.any(axis=1)).where(complete)
    return out


def event_dataset(candles):
    """Construct a compact causal event sample; sample before looking at labels."""
    f = adaptive_features(candles)
    support = candles.low.rolling(RANGE_BARS).min()
    resistance = candles.high.rolling(RANGE_BARS).max()
    width = resistance-support
    atr = f.m5_atr_relative*f.entry_price
    f["support"], f["resistance"] = support, resistance
    f["event_range_location"] = (f.entry_price-support)/width.where(width>0)
    f["event_width_atr"] = width/atr.where(atr>0)
    for m in (5,15,60):
        f[f"m{m}_di_balance"] = (f[f"m{m}_plus_di"]-f[f"m{m}_minus_di"])/100
    eligible = (f.ready & f.regime.eq("consolidating")
                & f.event_range_location.between(0,1)
                & np.isfinite(f[list(EVENT_COLUMNS)]).all(axis=1))
    indices = cooldown_indices(f.decision_at, eligible)
    if not len(indices):
        raise InsufficientData("No causal consolidation events; extend history")
    sample = f.iloc[indices][["decision_at","support","resistance","entry_price", *EVENT_COLUMNS]].reset_index(drop=True)
    labels = first_close_labels(candles, indices, sample.support, sample.resistance)
    out = sample.merge(labels, on="decision_at", validate="one_to_one")
    complete = out[out.complete_path].reset_index(drop=True)
    counts = {"eligible_candles": int(eligible.sum()), "sampled_events": len(out),
              "incomplete_paths": int((~out.complete_path).sum()), "complete_events": len(complete)}
    return complete, counts


def fit_baselines(train, minutes):
    y = train[f"target_{minutes}"].astype(int).to_numpy()
    counts = np.bincount(y, minlength=3)+1
    prior = counts/counts.sum()
    bucket = np.minimum((train.event_range_location.to_numpy()*4).astype(int),3)
    table = []
    for b in range(4):
        subset = y[bucket==b]
        # Shrink each bin toward the training-only prior; no calibration/test outcomes.
        p = (np.bincount(subset,minlength=3)+10*prior)/(len(subset)+10) if len(subset)>=30 else prior
        table.append(p.tolist())
    return {"prior": prior.tolist(), "location_table": table}


def baseline_probabilities(model, data):
    bucket = np.minimum((data.event_range_location.to_numpy()*4).astype(int),3)
    return {"prior": np.tile(model["prior"], (len(data),1)),
            "range_location": np.asarray(model["location_table"])[bucket]}


def make_ledger(data, minutes, model, baseline, fold):
    y = f"target_{minutes}"
    out = data[["decision_at","support","resistance","entry_price",y,
                f"break_at_{minutes}",f"wick_only_{minutes}","end_60"]].rename(
                    columns={y:"target",f"break_at_{minutes}":"break_at",f"wick_only_{minutes}":"wick_only",
                             "end_60":"purge_end"}).reset_index(drop=True)
    out["target"] = out.target.astype(int)
    out["fold"] = fold
    for name, p in {"model": predict_classifier(model,data), **baseline_probabilities(baseline,data)}.items():
        out[[f"{name}_{c}" for c in ("down","inside","up")]] = p
    out["p_breakout"] = out.model_down+out.model_up
    out["p_stay_inside"] = out.model_inside
    out["p_up_given_break"] = out.model_up/out.p_breakout.where(out.p_breakout>0)
    return out


def probabilities(ledger, name):
    return ledger[[f"{name}_{c}" for c in ("down","inside","up")]].to_numpy(dtype=float)


def binary_stats(y, p):
    if not len(y):
        return None
    p = np.clip(p,1e-12,1-1e-12)
    loss = -np.mean(y*np.log(p)+(1-y)*np.log1p(-p))
    return {"rows": len(y), "positive": int(y.sum()), "log_loss": float(loss),
            "brier": float(np.mean((p-y)**2)), "accuracy": float(np.mean((p>=.5)==y))}


def breakout_ece(y, p):
    bins = np.minimum((p*10).astype(int),9)
    rows = []
    for i in range(10):
        mask = bins==i
        if mask.any():
            rows.append({"lower": i/10,"rows": int(mask.sum()),"probability": float(p[mask].mean()),
                         "observed_rate": float(y[mask].mean())})
    return {"ece": float(sum(v["rows"]*abs(v["probability"]-v["observed_rate"]) for v in rows)/len(y)),
            "bins": rows}


def event_scores(y, p):
    if (len(y)!=len(p) or not np.isfinite(p).all() or (p<0).any()
            or not np.allclose(p.sum(axis=1),1)):
        raise ValueError("Invalid event probabilities")
    hit = y!=1
    breakout = p[:,0]+p[:,2]
    conditional = np.divide(p[:,2], breakout, out=np.full(len(p),.5), where=breakout>0)
    return {"multiclass": metrics(y,p), "breakout": binary_stats(hit.astype(int),breakout),
            "direction_given_break": binary_stats((y[hit]==2).astype(int),conditional[hit]),
            "breakout_calibration": breakout_ece(hit.astype(int),breakout),
            "top_class_calibration": calibration_report(y,p),
            "mean_predicted_breakout": float(breakout.mean())}


def paired_uncertainty(ledger, draws=500):
    """Paired UTC-day bootstrap; worst skill against either predeclared baseline."""
    y = ledger.target.to_numpy(dtype=int)
    order = np.arange(len(y))
    model = -np.log(np.clip(probabilities(ledger,"model")[order,y],1e-12,1))
    losses = {name:-np.log(np.clip(probabilities(ledger,name)[order,y],1e-12,1)) for name in BASELINES}
    rows = pd.DataFrame({"day":ledger.decision_at.dt.floor("D"),"model":model, **losses})
    days = rows.groupby("day").sum()
    if len(days)<10:
        return {"days":len(days),"interval_95":None}
    rng = np.random.default_rng(42)
    sample = rng.integers(0,len(days),size=(draws,len(days)))
    fitted = days.model.to_numpy()[sample].sum(axis=1)
    best = np.minimum(*(days[name].to_numpy()[sample].sum(axis=1) for name in BASELINES))
    skill = 1-fitted/np.maximum(best,1e-12)
    return {"days":len(days),"draws":draws,"interval_95":np.quantile(skill,[.025,.975]).tolist(),
            "quantity":"relative log-loss skill versus strongest baseline","method":"paired UTC-day bootstrap"}


def summarize(ledger, uncertainty=True):
    y = ledger.target.to_numpy(dtype=int)
    if not len(y):
        raise InsufficientData("No event observations")
    fitted = event_scores(y,probabilities(ledger,"model"))
    bench = {name:event_scores(y,probabilities(ledger,name)) for name in BASELINES}
    counts = {name:int((y==i).sum()) for i,name in enumerate(CLASSES)}
    result = {"rows":len(y),"class_counts":counts,"observed_breakout_fraction":float(np.mean(y!=1)),
              "wick_only_inside_events":int(ledger.wick_only.sum()),"model":fitted,"benchmarks":bench,
              "multiclass_skill":1-fitted["multiclass"]["log_loss"]/min(b["multiclass"]["log_loss"] for b in bench.values()),
              "multiclass_brier_improvement":min(b["multiclass"]["brier_multiclass"] for b in bench.values())-fitted["multiclass"]["brier_multiclass"],
              "breakout_skill":1-fitted["breakout"]["log_loss"]/min(b["breakout"]["log_loss"] for b in bench.values()),
              "breakout_brier_improvement":min(b["breakout"]["brier"] for b in bench.values())-fitted["breakout"]["brier"]}
    # Conditional evaluation uses realized breakouts only, not a trade signal.
    if fitted["direction_given_break"] is not None:
        result["conditional_direction_skill"] = 1-fitted["direction_given_break"]["log_loss"]/min(
            b["direction_given_break"]["log_loss"] for b in bench.values())
    else:
        result["conditional_direction_skill"] = None
    if uncertainty:
        result["uncertainty"] = paired_uncertainty(ledger)
    return result


def check_report(summary, minimum):
    interval = summary.get("uncertainty",{}).get("interval_95")
    return {"enough_events":summary["rows"]>=minimum and min(summary["class_counts"].values())>=MIN_CLASS,
            "positive_multiclass_skill":summary["multiclass_skill"]>0,
            "positive_multiclass_brier":summary["multiclass_brier_improvement"]>0,
            "positive_breakout_skill":summary["breakout_skill"]>0,
            "positive_breakout_brier":summary["breakout_brier_improvement"]>0,
            "positive_conditional_direction_skill":(summary["conditional_direction_skill"] or 0)>0,
            "breakout_calibration":summary["model"]["breakout_calibration"]["ece"]<=MAX_BREAKOUT_ECE,
            "positive_lower_skill_ci":interval is not None and interval[0]>0}


def select(candidates, minimum):
    for c in candidates:
        checks = check_report(c["development"],minimum)
        checks["each_fold_supported_and_positive"] = len(c["folds"])>=3 and all(
            f["rows"]>=minimum and min(f["class_counts"].values())>=MIN_CLASS
            and f["multiclass_skill"]>0 and f["breakout_skill"]>0 and (f["conditional_direction_skill"] or 0)>0
            for f in c["folds"])
        c["checks"],c["qualified"] = checks,all(checks.values())
    qualifying = [c for c in candidates if c["qualified"]]
    return max(qualifying,key=lambda c:(c["development"]["uncertainty"]["interval_95"][0],-c["minutes"])) if qualifying else None


def monthly_performance(ledger):
    return [{"month_utc":month,**summarize(rows,uncertainty=False)}
            for month,rows in ledger.groupby(ledger.decision_at.dt.strftime("%Y-%m"))]


def develop(candles, cutoff, *, folds=3, threads=2, trees=100, minimum=100):
    cutoff = grid(cutoff)
    if not 1<=threads<=8 or not 1<=trees<=500 or minimum<100:
        raise ValueError("Invalid event research settings")
    candles = candles[candles.timestamp<cutoff].reset_index(drop=True)
    data,counts = event_dataset(candles)
    data = data[(data.decision_at<cutoff)&(data.end_60<cutoff)]
    if data.empty:
        raise InsufficientData("No complete pre-cutoff events")
    windows,calibration = development_windows(data.decision_at.min(),cutoff,folds)
    parts = {w.name:purged_window(data,w) for w in windows}
    if any(len(chunk)<n for part in parts.values() for chunk,n in zip(part,MIN_ROWS)):
        raise InsufficientData("Insufficient purged event rows; extend history, do not reduce support thresholds")
    candidates,incomplete,ledgers = [],[],{}
    for minutes in HORIZONS:
        for algorithm in ALGORITHMS:
            reports,frames = [],[]
            try:
                for w in windows:
                    LOG.info("%s %dm: %s",algorithm,minutes,w.name)
                    train,cal,test = parts[w.name]
                    model = fit_classifier(train,cal,f"target_{minutes}",EVENT_COLUMNS,algorithm,threads,trees)
                    baseline = fit_baselines(train,minutes)
                    ledger = make_ledger(test,minutes,model,baseline,w.name)
                    reports.append({"fold":w.name,**summarize(ledger),
                                    "train_rows":len(train),"calibration_rows":len(cal),
                                    "last_train_label":train.end_60.max().isoformat(),
                                    "last_calibration_label":cal.end_60.max().isoformat(),
                                    "drift":feature_drift(distribution_reference(train,EVENT_COLUMNS),test)})
                    frames.append(ledger)
            except InsufficientData as exc:
                incomplete.append({"algorithm":algorithm,"minutes":minutes,"reason":str(exc)})
                continue
            pooled = pd.concat(frames,ignore_index=True)
            candidates.append({"algorithm":algorithm,"minutes":minutes,"folds":reports,
                               "development":summarize(pooled),"monthly":monthly_performance(pooled)})
            ledgers[(algorithm,minutes)] = pooled
    winner = select(candidates,minimum)
    result = {"research_only":True,"source":"twelvedata","input":"postgresql","event_version":VERSION,
              "development_end_exclusive":cutoff.isoformat(),"event_counts":counts,
              "pre_cutoff_events":len(data),"range_bars":RANGE_BARS,"cooldown_minutes":MAX_HORIZON,
              "features":list(EVENT_COLUMNS),"classes":list(CLASSES),"minimum_events":minimum,
              "windows":[w.as_dict() for w in windows],"settings":{"trees":trees,"threads":threads,"folds":folds},
              "candidates":candidates,"incomplete_candidates":incomplete,"selection":None,
              "forward_test":{"status":"not_locked"},"live_registration_supported":False,
              "note":"All known historical periods are development only. Event probabilities are not fixed-expiry settlement probabilities."}
    outputs = {"ledgers":ledgers}
    if winner:
        algorithm,minutes = winner["algorithm"],winner["minutes"]
        result["selection"] = {"algorithm":algorithm,"minutes":minutes,"status":"development_screen_passed"}
        final = Window("freeze",cutoff-calibration,cutoff,cutoff+BASE_STEP)
        train,cal,_ = purged_window(data,final)
        try:
            model = fit_classifier(train,cal,f"target_{minutes}",EVENT_COLUMNS,algorithm,threads,trees)
        except InsufficientData as exc:
            result["selection"]["status"] = "freeze_unavailable"
            result["freeze_reason"] = str(exc)
        else:
            outputs.update(model=model,baseline=fit_baselines(train,minutes),
                           reference=distribution_reference(train,EVENT_COLUMNS))
    return result,outputs


def code_digest():
    root = Path(__file__).parent
    content = implementation_digest()+"".join((root/name).read_text(encoding="utf-8") for name in ("events.py","feed_audit.py"))
    return hashlib.sha256(content.encode()).hexdigest()


def write_audit(directory, report):
    write_json(directory/"integrity_report.json",report)
    atomic_write(directory/"monthly_integrity.csv",lambda p:pd.DataFrame(report["monthly"]).to_csv(p,index=False))


def comparison(report):
    return [{"algorithm":c["algorithm"],"minutes":c["minutes"],"qualified":c["qualified"],
             "failed_checks":",".join(k for k,v in c["checks"].items() if not v),
             "rows":c["development"]["rows"],"breakout_fraction":c["development"]["observed_breakout_fraction"],
             "multiclass_accuracy":c["development"]["model"]["multiclass"]["accuracy"],
             **{k:c["development"][k] for k in ("multiclass_skill","multiclass_brier_improvement",
                 "breakout_skill","breakout_brier_improvement","conditional_direction_skill")},
             "breakout_ece":c["development"]["model"]["breakout_calibration"]["ece"],
             "lower_skill_ci":(c["development"]["uncertainty"]["interval_95"] or [None])[0]}
            for c in report["candidates"]]


def save_development(directory,report,outputs,candles,audit,days,clock=now_utc):
    directory.mkdir(parents=True,exist_ok=False)
    write_audit(directory,audit)
    atomic_write(directory/"event_comparison.csv",lambda p:pd.DataFrame(comparison(report)).to_csv(p,index=False))
    for (algorithm,minutes),ledger in outputs["ledgers"].items():
        atomic_write(directory/f"{algorithm}-{minutes}m-events.csv",lambda p:ledger.to_csv(p,index=False))
    month_rows = []
    for c in report["candidates"]:
        for month in c["monthly"]:
            month_rows.append({"algorithm":c["algorithm"],"minutes":c["minutes"],"month_utc":month["month_utc"],
                               "rows":month["rows"],"breakout_fraction":month["observed_breakout_fraction"],
                               "multiclass_skill":month["multiclass_skill"],"breakout_skill":month["breakout_skill"],
                               "conditional_direction_skill":month["conditional_direction_skill"]})
    atomic_write(directory/"monthly_performance.csv",lambda p:pd.DataFrame(month_rows).to_csv(p,index=False))
    if "model" in outputs and (audit["coverage_fraction"] or 0)<MIN_COVERAGE:
        report["forward_test"]={"status":"not_locked","reason":"Development coverage below 95%"}
    elif "model" in outputs and not audit["structural_errors"]:
        artifact=directory/"frozen-event-research.joblib"
        bundle={"kind":"event_research","event_version":VERSION,"symbol":report["symbol"],
                "selection":report["selection"],"model":outputs["model"],"baseline":outputs["baseline"],
                "reference":outputs["reference"]}
        atomic_write(artifact,lambda p:joblib.dump(bundle,p))
        locked = utc(clock())
        start,end = lock_times(locked,report["development_end_exclusive"],days)
        lock={"event_version":VERSION,"source":"twelvedata","symbol":report["symbol"],
              "locked_at":locked.isoformat(),"forward_start":start.isoformat(),"forward_end_exclusive":end.isoformat(),
              "development_end_exclusive":report["development_end_exclusive"],"history_start":audit["start"],
              "history_sha256":fingerprint(candles),"artifact_sha256":hashlib.sha256(artifact.read_bytes()).hexdigest(),
              "implementation_sha256":code_digest(),"versions":runtime_versions(),"selection":report["selection"],
              "minimum_events":report["minimum_events"],"minimum_coverage":MIN_COVERAGE}
        write_json(directory/"forward-lock.json",lock)
        report["forward_test"]={"status":"locked",**lock}
    write_json(directory/"event_report.json",report)


def check_lock(lock,now):
    if (lock.get("event_version")!=VERSION or lock.get("source")!="twelvedata"
            or lock.get("symbol") not in SYMBOLS or lock.get("minimum_events",0)<100
            or lock.get("minimum_coverage")!=MIN_COVERAGE or lock.get("versions")!=runtime_versions()
            or lock.get("implementation_sha256")!=code_digest()):
        raise ValueError("Event forward lock/version mismatch")
    start,end=grid(lock["forward_start"]),grid(lock["forward_end_exclusive"])
    actual=lock_times(lock["locked_at"],lock["development_end_exclusive"],(end-start).days)
    if (start,end)!=actual:
        raise ValueError("Inconsistent event forward boundaries")
    if utc(now)<end:
        raise InsufficientData(f"Forward test not mature; wait until {end.isoformat()}")
    return start,end


def evaluate(directory,clock=now_utc,reader=read_candles):
    directory=Path(directory)
    if (directory/"forward-event-report.json").exists():
        raise ValueError("Forward event test already evaluated")
    lock=json.loads((directory/"forward-lock.json").read_text())
    start,end=check_lock(lock,clock())
    frame,_=reader(lock["symbol"],end)
    history,candles=audit_feed(frame,lock["history_start"],end)
    _,old=audit_feed(frame,lock["history_start"],lock["development_end_exclusive"])
    if history["structural_errors"] or fingerprint(old)!=lock["history_sha256"]:
        raise ValueError("Invalid or changed historical input; new prospective experiment required")
    forward,_=audit_feed(frame,start,end)
    if (forward["coverage_fraction"] or 0)<MIN_COVERAGE:
        raise InsufficientData("Forward coverage below 95%; repair Twelve Data history first")
    raw=(directory/"frozen-event-research.joblib").read_bytes()
    if hashlib.sha256(raw).hexdigest()!=lock["artifact_sha256"]:
        raise ValueError("Frozen event artifact checksum mismatch")
    # Trust locally generated files only; serialization is not a safe exchange format.
    bundle=joblib.load(io.BytesIO(raw))
    if (bundle.get("kind")!="event_research" or bundle.get("event_version")!=VERSION
            or bundle.get("symbol")!=lock["symbol"] or bundle.get("selection")!=lock["selection"]):
        raise ValueError("Frozen event model does not match lock")
    data,counts=event_dataset(candles)
    data=data[(data.decision_at>=start)&(data.end_60<end)]
    if len(data)<lock["minimum_events"]:
        raise InsufficientData("Insufficient complete forward events")
    ledger=make_ledger(data,lock["selection"]["minutes"],bundle["model"],bundle["baseline"],"prospective")
    summary=summarize(ledger)
    checks=check_report(summary,lock["minimum_events"])
    result={"research_only":True,"source":"twelvedata","symbol":lock["symbol"],"lock":lock,
            "coverage":forward["coverage_fraction"],"forward":summary,"checks":checks,
            "monthly":monthly_performance(ledger),"drift":feature_drift(bundle["reference"],data),
            "forward_screen_passed":all(checks.values()),"live_registration_supported":False}
    atomic_write(directory/"forward-events.csv",lambda p:ledger.to_csv(p,index=False))
    write_json(directory/"forward-event-report.json",result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    for command in ("audit","develop"):
        p=sub.add_parser(command)
        p.add_argument("--symbol",choices=SYMBOLS,required=True)
        p.add_argument("--start",required=True,help="Inclusive UTC timestamp")
        p.add_argument("--end",required=True,help="Exclusive UTC cutoff; previously examined data for development")
        p.add_argument("--output",type=Path,default=Path("artifacts/events"))
        if command=="develop":
            p.add_argument("--folds",type=int,default=3)
            p.add_argument("--threads",type=int,default=2)
            p.add_argument("--trees",type=int,default=100)
            p.add_argument("--minimum-events",type=int,default=100)
            p.add_argument("--forward-days",type=int,default=60)
    check=sub.add_parser("evaluate")
    check.add_argument("--run",type=Path,required=True)
    args=parser.parse_args()
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(message)s")
    try:
        if args.command=="evaluate":
            result=evaluate(args.run)
            print(json.dumps({"report":str(args.run/"forward-event-report.json"),
                              "forward_screen_passed":result["forward_screen_passed"],"checks":result["checks"]},indent=2))
            return
        start,end=grid(args.start),grid(args.end)
        if not start<end<=utc(now_utc()):
            raise ValueError("Require increasing completed UTC range")
        if args.command=="develop":
            lock_times(now_utc(),end,args.forward_days)
        frame,_=read_candles(args.symbol,end)
        audit,candles=audit_feed(frame,start,end)
        directory=args.output/(now_utc().strftime("%Y%m%dT%H%M%SZ")+"-"+uuid4().hex[:8])
        audit["symbol"]=args.symbol
        if args.command=="audit" or audit["structural_errors"]:
            directory.mkdir(parents=True,exist_ok=False)
            write_audit(directory,audit)
            print(json.dumps({"run_directory":str(directory),"integrity_report":str(directory/"integrity_report.json"),
                              "structural_errors":audit["structural_errors"],"coverage":audit["coverage_fraction"],
                              "flags":len(audit["flags"]),"development_blocked":audit["structural_errors"]},indent=2))
            return
        try:
            report,outputs=develop(candles,end,folds=args.folds,threads=args.threads,trees=args.trees,minimum=args.minimum_events)
        except InsufficientData as exc:
            directory.mkdir(parents=True,exist_ok=False)
            write_audit(directory,audit)
            write_json(directory/"event_report.json",{"research_only":True,"source":"twelvedata","symbol":args.symbol,
                "status":"insufficient_data","reason":str(exc),"forward_test":{"status":"not_locked"}})
            print(json.dumps({"run_directory":str(directory),"status":"insufficient_data","reason":str(exc)},indent=2))
            return
        report["symbol"]=args.symbol
        save_development(directory,report,outputs,candles,audit,args.forward_days)
        print(json.dumps({"run_directory":str(directory),"report":str(directory/"event_report.json"),
                          "integrity_report":str(directory/"integrity_report.json"),"candidates":len(report["candidates"]),
                          "selection":report["selection"],"forward_test":report["forward_test"],
                          "live_registration_supported":False},indent=2,allow_nan=False))
    except psycopg.Error:
        parser.exit(1,"Event research stopped: database operation failed; check connection and schema.\n")
    except (ValueError,OSError) as exc:
        parser.exit(1,f"Event research stopped: {exc}\n")


if __name__=="__main__":
    main()
