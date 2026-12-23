"""Phase 7.5: independent persistence, breakout and conditional direction research.

No fixed-expiry payouts, trade execution, or live registry compatibility.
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
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from quantintel.adaptive import (
    adaptive_features, development_windows, fingerprint, grid, lock_times, runtime_versions, utc,
)
from quantintel.backtest import write_json
from quantintel.events import (
    EVENT_COLUMNS, MAX_HORIZON, MIN_COVERAGE, RANGE_BARS, binary_stats, breakout_ece,
    code_digest as event_code_digest, cooldown_indices, first_close_labels, write_audit,
)
from quantintel.feed_audit import audit_feed
from quantintel.ftt import atomic_write, now_utc, read_candles
from quantintel.ftt_backtest import InsufficientData, Window, distribution_reference, feature_drift, purged_window
from quantintel.ftt_features import BASE_STEP, HORIZONS
from quantintel.twelve_data import SYMBOLS

LOG = logging.getLogger(__name__)
VERSION = 1
TASKS = ("persistence", "breakout", "direction")
ALGORITHMS = ("logistic", "xgboost")
BASELINES = ("prior", "range_location", "geometry_logistic")
GEOMETRY = ("event_range_location", "edge_distance", "normalized_width_atr", "normalized_price_width")
COLUMNS = tuple(c for c in EVENT_COLUMNS if c != "event_width_atr") + GEOMETRY[1:]
MIN_TRAIN = 500
MIN_CALIBRATION = 150
MIN_TRAIN_CLASS = 10
MIN_CAL_CLASS = 5
MIN_EVAL_CLASS = 10
MAX_ECE = .05
MAX_FOLD_ECE = .08


def prior_relative(values, lookback=288):
    """Current known measure divided by a strictly prior observed-bar median."""
    prior = values.shift(1).rolling(lookback, min_periods=lookback//2).median()
    return np.log(values.where(values>0)/prior.where(prior>0))


def range_features(candles):
    f = adaptive_features(candles)
    f["support"] = candles.low.rolling(RANGE_BARS).min()
    f["resistance"] = candles.high.rolling(RANGE_BARS).max()
    width = f.resistance-f.support
    atr = f.m5_atr_relative*f.entry_price
    f["event_range_location"] = (f.entry_price-f.support)/width.where(width>0)
    f["edge_distance"] = np.minimum(f.event_range_location,1-f.event_range_location)
    f["event_width_atr"] = width/atr.where(atr>0)
    f["normalized_width_atr"] = prior_relative(f.event_width_atr)
    f["normalized_price_width"] = prior_relative(width/f.entry_price)
    for m in (5,15,60):
        f[f"m{m}_di_balance"] = (f[f"m{m}_plus_di"]-f[f"m{m}_minus_di"])/100
    f["eligible"] = (f.ready & f.regime.eq("consolidating") & f.event_range_location.between(0,1)
                     & np.isfinite(f[list(COLUMNS)]).all(axis=1) & np.isfinite(f.event_width_atr))
    return f


def range_dataset(candles):
    """No eligibility or cooldown decision uses a future observation."""
    f = range_features(candles)
    idx = cooldown_indices(f.decision_at,f.eligible)
    if not len(idx):
        raise InsufficientData("No eligible consolidation events")
    sample = f.iloc[idx][["decision_at","support","resistance","entry_price","event_width_atr",*COLUMNS]].reset_index(drop=True)
    labels = first_close_labels(candles,idx,sample.support,sample.resistance)
    out = sample.merge(labels,on="decision_at",validate="one_to_one")
    data = out[out.complete_path].reset_index(drop=True)
    return data,{"eligible_candles":int(f.eligible.sum()),"sampled_events":len(out),
                 "incomplete_paths":int((~out.complete_path).sum()),"complete_events":len(data)}


def task_target(data,task,minutes):
    """Direction labels are missing for non-breaks, never treated as DOWN."""
    if task not in TASKS or minutes not in HORIZONS:
        raise ValueError("Unsupported target or horizon")
    y = data[f"target_{minutes}"]
    if y.isna().any() or not y.isin([0,1,2]).all():
        raise ValueError("Require complete valid event paths")
    if task == "persistence":
        return (y.eq(1)&~data[f"wick_only_{minutes}"].astype(bool)).astype("Int8")
    if task == "breakout":
        return y.ne(1).astype("Int8")
    return y.eq(2).astype("Int8").where(y.ne(1))


def labeled(data,task,minutes):
    # For direction this filters only training/calibration/evaluation outcomes;
    # model prediction itself is generated for *every* eligible decision.
    target = task_target(data,task,minutes)
    out = data.loc[target.notna()].copy()
    out["binary_target"] = target.dropna().astype(int)
    return out


def support(data,minimum,minimum_class):
    if len(data)<minimum or min(data.binary_target.value_counts().get(i,0) for i in (0,1))<minimum_class:
        raise InsufficientData(f"Need {minimum} labeled rows and {minimum_class} per binary class; "
                               f"got {len(data)} rows ({int(data.binary_target.eq(0).sum())}/{int(data.binary_target.eq(1).sum())})")


def logits(p):
    p = np.clip(p,1e-8,1-1e-8)
    return np.log(p/(1-p)).reshape(-1,1)


def fit_binary(train,cal,columns,algorithm,threads,trees):
    support(train,MIN_TRAIN,MIN_TRAIN_CLASS)
    support(cal,MIN_CALIBRATION,MIN_CAL_CLASS)
    if algorithm == "logistic":
        estimator = make_pipeline(StandardScaler(),LogisticRegression(max_iter=500,random_state=42))
    elif algorithm == "xgboost":
        from xgboost import XGBClassifier
        estimator = XGBClassifier(objective="binary:logistic",eval_metric="logloss",tree_method="hist",
                                  n_estimators=trees,max_depth=4,learning_rate=.05,subsample=.85,
                                  colsample_bytree=.85,random_state=42,n_jobs=threads)
    else:
        raise ValueError("Unknown binary algorithm")
    estimator.fit(train[list(columns)],train.binary_target)
    if tuple(estimator.classes_)!=(0,1):
        raise ValueError("Unexpected binary class order")
    raw=estimator.predict_proba(cal[list(columns)])[:,1]
    # Platt/sigmoid calibration, completely separate from estimator fitting.
    calibrator=LogisticRegression(max_iter=500,random_state=42)
    calibrator.fit(logits(raw),cal.binary_target)
    # A negative calibration slope indicates a reversed score in calibration;
    # use calibration prior instead of silently reversing the estimator.
    fallback=float((cal.binary_target.sum()+1)/(len(cal)+2)) if calibrator.coef_[0,0]<0 else None
    return {"columns":list(columns),"estimator":estimator,"calibrator":calibrator,"fallback":fallback}


def predict_binary(model,data):
    raw=model["estimator"].predict_proba(data[model["columns"]])[:,1]
    if model["fallback"] is not None:
        return np.full(len(data),model["fallback"])
    return model["calibrator"].predict_proba(logits(raw))[:,1]


def fit_benchmarks(train,cal,threads,trees):
    y=train.binary_target.to_numpy(dtype=int)
    prior=float((y.sum()+1)/(len(y)+2))
    bucket=np.minimum((train.event_range_location.to_numpy()*4).astype(int),3)
    location=[]
    for i in range(4):
        values=y[bucket==i]
        location.append(float((values.sum()+10*prior)/(len(values)+10)) if len(values)>=30 else prior)
    return {"prior":prior,"location":location,"geometry":fit_binary(train,cal,GEOMETRY,"logistic",threads,trees)}


def benchmark_predictions(models,data):
    bucket=np.minimum((data.event_range_location.to_numpy()*4).astype(int),3)
    return {"prior":np.full(len(data),models["prior"]),
            "range_location":np.asarray(models["location"])[bucket],
            "geometry_logistic":predict_binary(models["geometry"],data)}


def ledger_for(data,task,minutes,model,benchmarks,fold):
    out=data[["decision_at","support","resistance","entry_price","end_60",
              f"target_{minutes}",f"wick_only_{minutes}"]].rename(
                  columns={"end_60":"purge_end",f"target_{minutes}":"observed_close_event",
                           f"wick_only_{minutes}":"wick_only"}).reset_index(drop=True)
    out["task"]=task
    out["minutes"]=minutes
    out["fold"]=fold
    out["target"]=task_target(data,task,minutes).reset_index(drop=True)
    out["scored"]=out.target.notna()
    out["p_model"]=predict_binary(model,data)
    for name,p in benchmark_predictions(benchmarks,data).items():
        out[f"p_{name}"]=p
    return out


def losses(y,p):
    p=np.clip(np.asarray(p,dtype=float),1e-12,1-1e-12)
    return -(y*np.log(p)+(1-y)*np.log1p(-p))


def paired_skill(ledger,draws=500):
    """Relative log-loss skill against the best benchmark in every day resample."""
    y=ledger.target.to_numpy(dtype=int)
    rows=pd.DataFrame({"day":ledger.decision_at.dt.floor("D"),"model":losses(y,ledger.p_model),
                       **{name:losses(y,ledger[f"p_{name}"]) for name in BASELINES}})
    days=rows.groupby("day").sum()
    if len(days)<10:
        return {"days":len(days),"interval_95":None}
    idx=np.random.default_rng(42).integers(0,len(days),size=(draws,len(days)))
    fitted=days.model.to_numpy()[idx].sum(axis=1)
    best=np.minimum.reduce([days[name].to_numpy()[idx].sum(axis=1) for name in BASELINES])
    skill=1-fitted/np.maximum(best,1e-12)
    return {"days":len(days),"draws":draws,"interval_95":np.quantile(skill,[.025,.975]).tolist(),
            "quantity":"relative binary log-loss skill versus strongest benchmark",
            "method":"paired UTC-day bootstrap"}


def summarize(ledger,uncertainty=True):
    observed=ledger[ledger.scored]
    if observed.empty:
        return {"opportunities":len(ledger),"scored_rows":0,"positive":0,"negative":0,
                "status":"no_realized_breaks"}
    y=observed.target.to_numpy(dtype=int)
    p=observed.p_model.to_numpy(dtype=float)
    for name in ("model",*BASELINES):
        vals=observed[f"p_{name}"].to_numpy(dtype=float)
        if not np.isfinite(vals).all() or (vals<0).any() or (vals>1).any():
            raise ValueError("Invalid binary probabilities")
    model=binary_stats(y,p)
    bench={name:binary_stats(y,observed[f"p_{name}"].to_numpy()) for name in BASELINES}
    result={"opportunities":len(ledger),"scored_rows":len(y),"positive":int(y.sum()),"negative":int(len(y)-y.sum()),
            "positive_rate":float(y.mean()),"mean_probability":float(p.mean()),"model":model,
            "benchmarks":bench,"log_loss_skill":1-model["log_loss"]/min(b["log_loss"] for b in bench.values()),
            "brier_improvement":min(b["brier"] for b in bench.values())-model["brier"],
            "calibration":breakout_ece(y,p)}
    if uncertainty:
        result["uncertainty"]=paired_skill(observed)
    return result


def acceptance(summary,minimum):
    if not summary.get("scored_rows"):
        return {name:False for name in ("support","log_loss","brier","calibration","positive_lower_ci")}
    ci=summary["uncertainty"]["interval_95"]
    return {"support":summary["scored_rows"]>=minimum and min(summary["positive"],summary["negative"])>=MIN_EVAL_CLASS,
            "log_loss":summary["log_loss_skill"]>0,"brier":summary["brier_improvement"]>0,
            "calibration":summary["calibration"]["ece"]<=MAX_ECE,
            "positive_lower_ci":ci is not None and ci[0]>0}


def fold_pass(f,minimum):
    return (f.get("scored_rows",0)>=minimum and min(f["positive"],f["negative"])>=MIN_EVAL_CLASS
            and f["log_loss_skill"]>0 and f["brier_improvement"]>0 and f["calibration"]["ece"]<=MAX_FOLD_ECE)


def select(candidates,minimum):
    for c in candidates:
        checks=acceptance(c["development"],minimum)
        checks["each_fold_supported_and_positive"]=len(c["folds"])>=3 and all(fold_pass(f,minimum) for f in c["folds"])
        c["checks"],c["qualified"]=checks,all(checks.values())
    chosen={}
    for task in TASKS:
        qualified=[c for c in candidates if c["task"]==task and c["qualified"]]
        if qualified:
            chosen[task]=max(qualified,key=lambda c:(c["development"]["uncertainty"]["interval_95"][0],-c["minutes"]))
    return chosen


def monthly(ledger):
    return [{"month_utc":month,**summarize(rows,uncertainty=False)}
            for month,rows in ledger.groupby(ledger.decision_at.dt.strftime("%Y-%m"))]


def drift_report(train,test):
    """Raw versus adaptive width drift on the actual conditional training sample."""
    features=(*COLUMNS,"event_width_atr")
    report=feature_drift(distribution_reference(train,features),test)
    return {"drift":report,"width_atr_raw_psi":report["feature_psi"]["event_width_atr"],
            "width_atr_normalized_psi":report["feature_psi"]["normalized_width_atr"]}


def coherence(ledgers):
    """Independent binary models need not form a coherent joint distribution."""
    results=[]
    for algorithm in ALGORITHMS:
        for minutes in HORIZONS:
            a=ledgers.get(("persistence",algorithm,minutes))
            b=ledgers.get(("breakout",algorithm,minutes))
            if a is None or b is None:
                continue
            joined=a[["decision_at","p_model"]].merge(b[["decision_at","p_model"]],on="decision_at",
                                                       validate="one_to_one",suffixes=("_persist","_break"))
            excess=joined.p_model_persist+joined.p_model_break-1
            results.append({"algorithm":algorithm,"minutes":minutes,"common_rows":len(joined),
                            "incoherent_rows":int((excess>1e-12).sum()),
                            "incoherent_fraction":float((excess>1e-12).mean()),
                            "max_excess":float(max(excess.max(),0))})
    return results


def develop(candles,cutoff,*,folds=3,threads=2,trees=100,minimum=100):
    cutoff=grid(cutoff)
    if not 1<=threads<=8 or not 1<=trees<=500 or minimum<100:
        raise ValueError("Invalid binary research settings")
    # Direct callers may provide later candles. Exclude them before feature/label construction.
    candles=candles[candles.timestamp<cutoff].reset_index(drop=True)
    data,counts=range_dataset(candles)
    data=data[(data.decision_at<cutoff)&(data.end_60<cutoff)]
    if data.empty:
        raise InsufficientData("No complete pre-cutoff range events")
    windows,calibration=development_windows(data.decision_at.min(),cutoff,folds)
    partitions={w.name:purged_window(data,w) for w in windows}
    candidates,incomplete,ledgers=[],[],{}
    for task in TASKS:
        for minutes in HORIZONS:
            splits={}
            try:
                for w in windows:
                    train,cal,test=partitions[w.name]
                    tr,ca=labeled(train,task,minutes),labeled(cal,task,minutes)
                    ev=labeled(test,task,minutes)
                    support(tr,MIN_TRAIN,MIN_TRAIN_CLASS)
                    support(ca,MIN_CALIBRATION,MIN_CAL_CLASS)
                    support(ev,minimum,MIN_EVAL_CLASS)
                    splits[w.name]=(tr,ca,test,ev,fit_benchmarks(tr,ca,threads,trees))
            except InsufficientData as exc:
                incomplete.extend({"task":task,"algorithm":algorithm,"minutes":minutes,"fold":w.name,
                                   "reason":str(exc)} for algorithm in ALGORITHMS)
                continue
            for algorithm in ALGORITHMS:
                reports,frames=[],[]
                for w in windows:
                    LOG.info("%s %s %dm: %s",task,algorithm,minutes,w.name)
                    tr,ca,test,ev,baselines=splits[w.name]
                    model=fit_binary(tr,ca,COLUMNS,algorithm,threads,trees)
                    ledger=ledger_for(test,task,minutes,model,baselines,w.name)
                    reports.append({"fold":w.name,**summarize(ledger),"train_rows":len(tr),"calibration_rows":len(ca),
                                    "last_train_label":tr.end_60.max().isoformat(),
                                    "last_calibration_label":ca.end_60.max().isoformat(),
                                    "calibration_fallback":model["fallback"] is not None,
                                    **drift_report(tr,ev)})
                    frames.append(ledger)
                pooled=pd.concat(frames,ignore_index=True)
                candidates.append({"task":task,"algorithm":algorithm,"minutes":minutes,"folds":reports,
                                   "development":summarize(pooled),"monthly":monthly(pooled)})
                ledgers[(task,algorithm,minutes)]=pooled
    winners=select(candidates,minimum)
    report={"research_only":True,"source":"twelvedata","input":"postgresql","range_version":VERSION,
            "development_end_exclusive":cutoff.isoformat(),"event_counts":counts,"pre_cutoff_events":len(data),
            "tasks":list(TASKS),"minimum_events":minimum,"features":list(COLUMNS),"windows":[w.as_dict() for w in windows],
            "settings":{"threads":threads,"trees":trees,"folds":folds,"max_ece":MAX_ECE,"max_fold_ece":MAX_FOLD_ECE,
                        "min_train":MIN_TRAIN,"min_calibration":MIN_CALIBRATION,"min_eval_class":MIN_EVAL_CLASS},
            "candidates":candidates,"incomplete_candidates":incomplete,"selections":{},
            "coherence_diagnostics":coherence(ledgers),"forward_tests":{},"live_registration_supported":False,
            "note":"Three separate binary research targets. Direction scored only on realized breaks; no joint probability or settlement claim. All known periods are development."}
    outputs={"ledgers":ledgers,"models":{}}
    final=Window("freeze",cutoff-calibration,cutoff,cutoff+BASE_STEP)
    train,cal,_=purged_window(data,final)
    for task in TASKS:
        if task not in winners:
            report["forward_tests"][task]={"status":"not_locked","reason":"No qualifying development candidate"}
            continue
        winner=winners[task]
        algorithm,minutes=winner["algorithm"],winner["minutes"]
        selection={"task":task,"algorithm":algorithm,"minutes":minutes,"status":"development_screen_passed"}
        report["selections"][task]=selection
        tr,ca=labeled(train,task,minutes),labeled(cal,task,minutes)
        try:
            model=fit_binary(tr,ca,COLUMNS,algorithm,threads,trees)
            bench=fit_benchmarks(tr,ca,threads,trees)
        except InsufficientData as exc:
            selection["status"]="freeze_unavailable"
            report["forward_tests"][task]={"status":"not_locked","reason":str(exc)}
        else:
            outputs["models"][task]={"model":model,"benchmarks":bench,
                                     "reference":distribution_reference(tr,(*COLUMNS,"event_width_atr"))}
    return report,outputs


def code_digest():
    return hashlib.sha256((event_code_digest()+Path(__file__).read_text(encoding="utf-8")).encode()).hexdigest()


def comparison(report):
    return [{"task":c["task"],"algorithm":c["algorithm"],"minutes":c["minutes"],"qualified":c["qualified"],
             "failed_checks":",".join(k for k,v in c["checks"].items() if not v),
             "opportunities":c["development"]["opportunities"],"scored_rows":c["development"]["scored_rows"],
             "positive_rate":c["development"]["positive_rate"],"accuracy":c["development"]["model"]["accuracy"],
             "log_loss_skill":c["development"]["log_loss_skill"],"brier_improvement":c["development"]["brier_improvement"],
             "ece":c["development"]["calibration"]["ece"],"lower_skill_ci":(c["development"]["uncertainty"]["interval_95"] or [None])[0]}
            for c in report["candidates"]]


def save(directory,report,outputs,candles,audit,days,clock=now_utc):
    directory.mkdir(parents=True,exist_ok=False)
    write_audit(directory,audit)
    atomic_write(directory/"range_comparison.csv",lambda p:pd.DataFrame(comparison(report)).to_csv(p,index=False))
    month_rows=[]
    for c in report["candidates"]:
        for m in c["monthly"]:
            month_rows.append({"task":c["task"],"algorithm":c["algorithm"],"minutes":c["minutes"],
                               "month_utc":m["month_utc"],"scored_rows":m["scored_rows"],
                               "log_loss_skill":m.get("log_loss_skill"),"brier_improvement":m.get("brier_improvement"),
                               "ece":m.get("calibration",{}).get("ece")})
    atomic_write(directory/"monthly_performance.csv",lambda p:pd.DataFrame(month_rows).to_csv(p,index=False))
    for (task,algorithm,minutes),ledger in outputs["ledgers"].items():
        atomic_write(directory/f"{task}-{algorithm}-{minutes}m.csv",lambda p:ledger.to_csv(p,index=False))
    artifacts={}
    for task,bundle in outputs["models"].items():
        if audit["structural_errors"] or (audit["coverage_fraction"] or 0)<MIN_COVERAGE:
            report["forward_tests"][task]={"status":"not_locked","reason":"Development integrity/coverage gate"}
            continue
        folder=directory/"locks"/task
        folder.mkdir(parents=True,exist_ok=False)
        file=folder/"frozen-range-research.joblib"
        payload={"kind":"range_research","range_version":VERSION,"symbol":report["symbol"],
                 "selection":report["selections"][task],**bundle}
        atomic_write(file,lambda p:joblib.dump(payload,p))
        artifacts[task]=(folder,hashlib.sha256(file.read_bytes()).hexdigest())
    if artifacts:
        locked=utc(clock())
        start,end=lock_times(locked,report["development_end_exclusive"],days)
        common={"range_version":VERSION,"source":"twelvedata","symbol":report["symbol"],
                "locked_at":locked.isoformat(),"forward_start":start.isoformat(),"forward_end_exclusive":end.isoformat(),
                "development_end_exclusive":report["development_end_exclusive"],"history_start":audit["start"],
                "history_sha256":fingerprint(candles),"implementation_sha256":code_digest(),"versions":runtime_versions(),
                "minimum_events":report["minimum_events"],"minimum_coverage":MIN_COVERAGE}
        for task,(folder,digest) in artifacts.items():
            lock={**common,"selection":report["selections"][task],"artifact_sha256":digest}
            write_json(folder/"forward-lock.json",lock)
            report["forward_tests"][task]={"status":"locked",**lock}
    write_json(directory/"range_report.json",report)


def check_lock(lock,task,now):
    selection=lock.get("selection",{})
    if (lock.get("range_version")!=VERSION or lock.get("source")!="twelvedata" or lock.get("symbol") not in SYMBOLS
            or selection.get("task")!=task or selection.get("algorithm") not in ALGORITHMS
            or selection.get("minutes") not in HORIZONS or selection.get("status")!="development_screen_passed"
            or lock.get("minimum_events",0)<100 or lock.get("minimum_coverage")!=MIN_COVERAGE
            or lock.get("versions")!=runtime_versions() or lock.get("implementation_sha256")!=code_digest()):
        raise ValueError("Range forward lock/version mismatch")
    start,end=grid(lock["forward_start"]),grid(lock["forward_end_exclusive"])
    if (start,end)!=lock_times(lock["locked_at"],lock["development_end_exclusive"],(end-start).days):
        raise ValueError("Inconsistent prospective range boundaries")
    if utc(now)<end:
        raise InsufficientData(f"Forward test not mature; wait until {end.isoformat()}")
    return start,end


def evaluate(directory,task,clock=now_utc,reader=read_candles):
    if task not in TASKS:
        raise ValueError("Unknown range task")
    folder=Path(directory)/"locks"/task
    if (folder/"forward-report.json").exists():
        raise ValueError("Forward task already evaluated")
    lock=json.loads((folder/"forward-lock.json").read_text())
    start,end=check_lock(lock,task,clock())
    frame,_=reader(lock["symbol"],end)
    audit,candles=audit_feed(frame,lock["history_start"],end)
    old_audit,old=audit_feed(frame,lock["history_start"],lock["development_end_exclusive"])
    if audit["structural_errors"] or old_audit["structural_errors"] or fingerprint(old)!=lock["history_sha256"]:
        raise ValueError("Invalid or changed historical input; new prospective experiment required")
    forward,_=audit_feed(frame,start,end)
    if (forward["coverage_fraction"] or 0)<MIN_COVERAGE:
        raise InsufficientData("Forward coverage below 95%; repair Twelve Data history first")
    raw=(folder/"frozen-range-research.joblib").read_bytes()
    if hashlib.sha256(raw).hexdigest()!=lock["artifact_sha256"]:
        raise ValueError("Frozen range artifact checksum mismatch")
    bundle=joblib.load(io.BytesIO(raw))  # locally generated trusted files only
    if (bundle.get("kind")!="range_research" or bundle.get("range_version")!=VERSION
            or bundle.get("symbol")!=lock["symbol"] or bundle.get("selection")!=lock["selection"]):
        raise ValueError("Frozen range artifact does not match lock")
    data,_=range_dataset(candles)
    data=data[(data.decision_at>=start)&(data.end_60<end)]
    minutes=lock["selection"]["minutes"]
    observed=labeled(data,task,minutes)
    if len(observed)<lock["minimum_events"]:
        raise InsufficientData("Insufficient labeled prospective events")
    ledger=ledger_for(data,task,minutes,bundle["model"],bundle["benchmarks"],"prospective")
    summary=summarize(ledger)
    checks=acceptance(summary,lock["minimum_events"])
    result={"research_only":True,"source":"twelvedata","symbol":lock["symbol"],"lock":lock,"coverage":forward["coverage_fraction"],
            "forward":summary,"checks":checks,"monthly":monthly(ledger),
            "drift":feature_drift(bundle["reference"],observed),"forward_screen_passed":all(checks.values()),
            "live_registration_supported":False}
    atomic_write(folder/"forward-events.csv",lambda p:ledger.to_csv(p,index=False))
    write_json(folder/"forward-report.json",result)
    return result


def status(directory,clock=now_utc):
    report=json.loads((Path(directory)/"range_report.json").read_text())
    result={}
    for task in TASKS:
        row=report.get("forward_tests",{}).get(task,{"status":"not_locked"})
        if row["status"]=="locked":
            row={**row,"status":("evaluated" if (Path(directory)/"locks"/task/"forward-report.json").exists()
                                 else "mature" if utc(clock())>=utc(row["forward_end_exclusive"]) else "awaiting_data")}
        result[task]=row
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    run=sub.add_parser("develop")
    run.add_argument("--symbol",choices=SYMBOLS,required=True)
    run.add_argument("--start",required=True)
    run.add_argument("--end",required=True,help="Exclusive previously examined development cutoff, UTC")
    run.add_argument("--folds",type=int,default=3)
    run.add_argument("--threads",type=int,default=2)
    run.add_argument("--trees",type=int,default=100)
    run.add_argument("--minimum-events",type=int,default=100)
    run.add_argument("--forward-days",type=int,default=60)
    run.add_argument("--output",type=Path,default=Path("artifacts/ranges"))
    test=sub.add_parser("evaluate")
    test.add_argument("--run",type=Path,required=True)
    test.add_argument("--task",choices=TASKS,required=True)
    check=sub.add_parser("status")
    check.add_argument("--run",type=Path,required=True)
    args=parser.parse_args()
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(message)s")
    try:
        if args.command=="evaluate":
            r=evaluate(args.run,args.task)
            print(json.dumps({"task":args.task,"report":str(args.run/"locks"/args.task/"forward-report.json"),
                              "forward_screen_passed":r["forward_screen_passed"],"checks":r["checks"]},indent=2))
            return
        if args.command=="status":
            print(json.dumps(status(args.run),indent=2))
            return
        start,end=grid(args.start),grid(args.end)
        if not start<end<=utc(now_utc()):
            raise ValueError("Require increasing completed UTC interval")
        lock_times(now_utc(),end,args.forward_days)
        frame,_=read_candles(args.symbol,end)
        audit,candles=audit_feed(frame,start,end)
        audit["symbol"]=args.symbol
        directory=args.output/(now_utc().strftime("%Y%m%dT%H%M%SZ")+"-"+uuid4().hex[:8])
        try:
            if audit["structural_errors"]:
                raise InsufficientData("Structural defects block range research")
            report,outputs=develop(candles,end,folds=args.folds,threads=args.threads,trees=args.trees,minimum=args.minimum_events)
        except InsufficientData as exc:
            directory.mkdir(parents=True,exist_ok=False)
            write_audit(directory,audit)
            write_json(directory/"range_report.json",{"research_only":True,"source":"twelvedata","symbol":args.symbol,
                                                      "status":"insufficient_data","reason":str(exc),"forward_tests":{}})
            print(json.dumps({"run_directory":str(directory),"status":"insufficient_data","reason":str(exc)},indent=2))
            return
        report["symbol"]=args.symbol
        save(directory,report,outputs,candles,audit,args.forward_days)
        print(json.dumps({"run_directory":str(directory),"report":str(directory/"range_report.json"),
                          "candidates":len(report["candidates"]),"incomplete_candidates":len(report["incomplete_candidates"]),
                          "selections":report["selections"],"forward_tests":report["forward_tests"],
                          "live_registration_supported":False},indent=2,allow_nan=False))
    except psycopg.Error:
        parser.exit(1,"Range research stopped: database operation failed; check connection and schema.\n")
    except (ValueError,OSError) as exc:
        parser.exit(1,f"Range research stopped: {exc}\n")


if __name__=="__main__":
    main()
