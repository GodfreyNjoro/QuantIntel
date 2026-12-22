"""Command-line walk-forward research and forward feature-drift diagnostics."""
import argparse
import json
import logging
from pathlib import Path
from uuid import uuid4

import joblib
import pandas as pd

from quantintel.ftt import atomic_write, now_utc, read_candles
from quantintel.ftt_backtest import ALGORITHMS, InsufficientData, feature_drift, run_backtest
from quantintel.ftt_features import FEATURE_COLUMNS, FEATURE_VERSION, build_ftt_features, completed_candles
from quantintel.twelve_data import SYMBOLS


def write_json(path, obj):
    atomic_write(path, lambda p: p.write_text(json.dumps(obj, indent=2, allow_nan=False)))


def save_results(directory, report, outputs):
    directory.mkdir(parents=True, exist_ok=False)
    candidates = []
    for c in report["candidates"]:
        prediction, paper = c["validation"]["prediction"],c["validation"]["paper"]
        candidates.append({"algorithm":c["algorithm"],"minutes":c["minutes"],
                           "log_loss":prediction["model"]["log_loss"],
                           "baseline_log_loss":prediction["train_prior_baseline"]["log_loss"],
                           "log_loss_skill":prediction["log_loss_skill"],
                           "net_per_opportunity_vs_prior":c["validation"]["net_per_opportunity_vs_prior"],**paper})
    atomic_write(directory/"candidate_comparison.csv",lambda p: pd.DataFrame(candidates).to_csv(p,index=False))
    for name in ("validation_predictions","validation_trades","holdout_predictions","holdout_trades"):
        if name in outputs:
            atomic_write(directory/(name+".csv"),lambda p: outputs[name].to_csv(p,index=False))
    if "drift_reference" in outputs:
        write_json(directory/"drift_reference.json", {
            "research_only":True,"symbol":report["symbol"],"feature_version":FEATURE_VERSION,
            "source":report["source"],"evaluated_through":report["holdout"]["evaluated_through"],
            "reference":outputs["drift_reference"]})
    if "bundle" in outputs:
        # Same versioned research bundle as Phase 5, but only for the locked
        # horizon and only if both descriptive screens were passed.
        outputs["bundle"]["report"] = report
        atomic_write(directory/"selected-model.joblib",lambda p: joblib.dump(outputs["bundle"],p))
    write_json(directory/"report.json",report)


def forward_drift(reference, frame, symbol, as_of, since, minimum_rows=150, threshold=.2):
    if (reference.get("symbol") != symbol or reference.get("source") != "twelvedata"
            or reference.get("feature_version") != FEATURE_VERSION
            or set(reference.get("reference",{})) != set(FEATURE_COLUMNS)):
        raise ValueError("Reference symbol, source or feature schema mismatch")
    since = pd.Timestamp(since)
    if since.tzinfo is None or since <= pd.Timestamp(reference["evaluated_through"]):
        raise ValueError("Drift sample must begin strictly after the evaluated-through time, with timezone")
    if minimum_rows < 1 or not 0 < threshold <= 10:
        raise ValueError("Invalid drift diagnostic settings")
    candles = completed_candles(frame,as_of)
    features = build_ftt_features(candles)
    sample = features[features.ready & (features.decision_at >= since)]
    if len(sample) < minimum_rows:
        raise InsufficientData("Insufficient ready forward observations")
    return {"research_only":True,"symbol":symbol,"source":"twelvedata","rows":len(sample),
            "first":sample.decision_at.min().isoformat(),"last":sample.decision_at.max().isoformat(),
            "drift":feature_drift(reference["reference"],sample,threshold),
            "note":"Feature distribution shift only; not evidence of outcome or profitability degradation."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command",required=True)
    run = sub.add_parser("run",help="Walk-forward validation then locked final evaluation")
    run.add_argument("--symbols",nargs="+",choices=SYMBOLS,required=True)
    run.add_argument("--csv",type=Path,help="Trusted single-pair UTC OHLC CSV; otherwise PostgreSQL")
    run.add_argument("--algorithm",choices=[*ALGORITHMS,"both"],default="both")
    run.add_argument("--folds",type=int,default=3)
    run.add_argument("--holdout-start",help="Optional explicit ISO timestamp with timezone")
    run.add_argument("--payout",type=float,default=.8)
    run.add_argument("--edge",type=float,default=.03)
    run.add_argument("--tie-return",type=float,default=0.)
    run.add_argument("--minimum-trades",type=int,default=100)
    run.add_argument("--threads",type=int,default=2)
    run.add_argument("--trees",type=int,default=150)
    run.add_argument("--output",type=Path,default=Path("artifacts/backtests"))
    drift = sub.add_parser("drift",help="Compare a forward feature sample with a training reference")
    drift.add_argument("--symbol",choices=SYMBOLS,required=True)
    drift.add_argument("--reference",type=Path,required=True)
    drift.add_argument("--since",required=True,help="ISO timestamp with timezone, after final holdout")
    drift.add_argument("--csv",type=Path)
    drift.add_argument("--minimum-rows",type=int,default=150)
    drift.add_argument("--threshold",type=float,default=.2)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    as_of = now_utc()
    try:
        if args.command=="drift":
            f,_ = read_candles(args.symbol,as_of,args.csv)
            ref = json.loads(args.reference.read_text())
            print(json.dumps(forward_drift(ref,f,args.symbol,as_of,args.since,args.minimum_rows,args.threshold),
                             indent=2,allow_nan=False))
            return
        if args.csv and len(args.symbols)!=1:
            parser.error("CSV input supports exactly one pair")
        if len(set(args.symbols))!=len(args.symbols):
            parser.error("Duplicate symbols")
        if not 2 <= args.folds <= 12 or not 1 <= args.threads <= 8 or not 1 <= args.trees <= 500 or args.minimum_trades < 1:
            parser.error("Invalid folds, threads, trees or minimum-trades")
        algorithms = ALGORITHMS if args.algorithm=="both" else (args.algorithm,)
        run_id = as_of.strftime("%Y%m%dT%H%M%SZ")+"-"+uuid4().hex[:8]
        root = args.output/run_id
        root.mkdir(parents=True,exist_ok=False)
        summary = []
        for symbol in args.symbols:
            try:
                f,_ = read_candles(symbol,as_of,args.csv)
                report,outputs = run_backtest(f,symbol,as_of,algorithms=algorithms,folds=args.folds,
                                               holdout_start=args.holdout_start,payout=args.payout,edge=args.edge,
                                               tie_return=args.tie_return,minimum_trades=args.minimum_trades,
                                               threads=args.threads,trees=args.trees)
            except InsufficientData as exc:
                summary.append({"symbol":symbol,"status":"insufficient_data","reason":str(exc)})
                continue
            report["input"] = "user_supplied_csv" if args.csv else "postgresql"
            directory = root/symbol.replace("/","")
            save_results(directory,report,outputs)
            summary.append({"symbol":symbol,"status":"evaluated" if report["holdout"] else "unavailable",
                            "selection":report["selection"],"research_screen_passed":report.get("research_screen_passed",False),
                            "report":str(directory/"report.json"),"selected_model_saved":"bundle" in outputs})
        write_json(root/"summary.json",{"research_only":True,"pairs":summary,
                   "note":"Pair-level tests are independent; not a pooled or jointly capital-constrained portfolio."})
        print(json.dumps({"research_only":True,"run_directory":str(root),"pairs":summary},indent=2,allow_nan=False))
    except ValueError as exc:
        parser.exit(1,f"Backtest stopped: {exc}\n")


if __name__=="__main__":
    main()
