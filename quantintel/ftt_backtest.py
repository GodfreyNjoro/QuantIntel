"""Walk-forward comparison for research-only fixed-expiry classifiers."""
from dataclasses import dataclass
import logging

import numpy as np
import pandas as pd

from quantintel.ftt_features import (
    BASE_STEP, CLASSES, FEATURE_COLUMNS, FEATURE_VERSION, HORIZONS,
    build_ftt_features, completed_candles, exact_expiry_labels,
)
from quantintel.ftt_model import (
    MIN_CLASS_ROWS, MIN_ROWS, HorizonModel, build_estimator, calibrate,
    metrics, paper_choice, temperature_scale,
)

ALGORITHMS = ("xgboost", "lightgbm")
PAYOUTS = (.6, .7, .75, .8, .85, .9, .95)
PROB_COLS = ("p_down", "p_tie", "p_up")
PRIOR_COLS = ("prior_down", "prior_tie", "prior_up")
LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class Window:
    name: str
    calibration_start: pd.Timestamp
    evaluation_start: pd.Timestamp
    evaluation_end: pd.Timestamp

    def as_dict(self):
        return {"name": self.name, "calibration_start": self.calibration_start.isoformat(),
                "evaluation_start": self.evaluation_start.isoformat(),
                "evaluation_end_exclusive": self.evaluation_end.isoformat()}


def plan_windows(start, end, folds=3, holdout_start=None):
    """Use timestamp boundaries without inspecting outcomes or model scores."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if start.tzinfo is None or end.tzinfo is None or not start < end or not 2 <= folds <= 12:
        raise ValueError("Invalid UTC range or fold count")
    start, end = start.tz_convert("UTC"), end.tz_convert("UTC")
    if holdout_start is None:
        holdout = (start + (end-start)*.8).floor("5min")
    else:
        holdout = pd.Timestamp(holdout_start)
        if holdout.tzinfo is None:
            raise ValueError("Holdout boundary must include a timezone")
        holdout = holdout.tz_convert("UTC")
        if holdout != holdout.floor("5min"):
            raise ValueError("Holdout timestamp must align with the five-minute grid")
    if not start < holdout < end:
        raise ValueError("Holdout boundary must be inside the data range")
    development = holdout-start
    cal_span = (development*.15).floor("5min")
    first = (start+development*.65).floor("5min")
    boundaries = pd.date_range(first, holdout, periods=folds+1).floor("5min")
    if cal_span < BASE_STEP or boundaries.has_duplicates:
        raise ValueError("Insufficient calendar span for requested folds")
    windows = [Window(f"validation_{i+1}", left-cal_span, left, right)
               for i, (left,right) in enumerate(zip(boundaries[:-1], boundaries[1:]))]
    return windows, Window("final_holdout", holdout-cal_span, holdout, end)


def common_opportunities(candles, features):
    """Use precisely the same fully observed decision rows for all durations.

    A common 60-minute label-end is used to purge every candidate, rather than
    letting shorter horizons benefit from boundary rows that longer ones lack.
    """
    result = features.loc[features.ready].copy()
    for minutes in HORIZONS:
        labels = exact_expiry_labels(candles, minutes)
        labels = labels[["decision_at", "target", "label_end"]].rename(
            columns={"target": f"target_{minutes}", "label_end": f"end_{minutes}"})
        result = result.merge(labels, on="decision_at", validate="one_to_one")
    required = [f"target_{h}" for h in HORIZONS] + [f"end_{h}" for h in HORIZONS]
    return result.dropna(subset=required).sort_values("decision_at").reset_index(drop=True)


def purged_window(dataset, window):
    """All labels must finish strictly before the subsequent boundary."""
    t, last = dataset.decision_at, dataset.end_60
    first, second, end = window.calibration_start, window.evaluation_start, window.evaluation_end
    return (
        dataset[(t < first) & (last < first)],
        dataset[(t >= first) & (t < second) & (last < second)],
        dataset[(t >= second) & (t < end) & (last < end)],
    )


def distribution_reference(features, columns=FEATURE_COLUMNS):
    """Training-only quantile bins and frequencies for PSI diagnostics."""
    reference = {}
    for col in columns:
        values = features[col].to_numpy(dtype=float)
        if not len(values) or not np.isfinite(values).all():
            raise ValueError("Invalid drift reference feature values")
        edges = np.unique(np.quantile(values, np.arange(.1, 1., .1)))
        if np.min(values) == np.max(values):
            # Separate below, equal to, and above a constant training value.
            # For right-sided search, boundaries at v and nextafter(v,+inf).
            v = values[0]
            edges = np.array([v, np.nextafter(v, np.inf)])
        bins = np.searchsorted(edges, values, side="right")
        counts = np.bincount(bins, minlength=len(edges)+1)
        reference[col] = {"edges": edges.tolist(), "frequency": (counts/len(values)).tolist()}
    return reference


def feature_drift(reference, features, threshold=.2):
    """Population stability index: descriptive shift, not proof of degradation."""
    scores = {}
    for col, ref in reference.items():
        values = features[col].to_numpy(dtype=float)
        if not len(values) or not np.isfinite(values).all():
            raise ValueError("Invalid drift comparison feature values")
        bins = np.searchsorted(ref["edges"], values, side="right")
        observed = np.bincount(bins, minlength=len(ref["edges"])+1)/len(values)
        expected = np.asarray(ref["frequency"], dtype=float)
        p, q = np.clip(expected, 1e-6, None), np.clip(observed, 1e-6, None)
        p, q = p/p.sum(), q/q.sum()
        scores[col] = float(np.sum((q-p)*np.log(q/p)))
    flagged = sorted([col for col, psi in scores.items() if psi >= threshold],
                     key=lambda col: scores[col], reverse=True)
    return {"threshold": threshold, "flags": flagged, "flag_count": len(flagged),
            "feature_psi": scores, "max_psi": max(scores.values(), default=0.)}


class InsufficientData(ValueError):
    """A candidate cannot be evaluated on the required common sample."""


def fit_window(parts, algorithm, minutes, window, *, threads=2, trees=150):
    train, cal, test = parts
    target = f"target_{minutes}"
    if any(len(part) < needed for part, needed in zip(parts, MIN_ROWS)):
        raise InsufficientData("Insufficient rows after purging")
    for part, needed in zip(parts[:2], MIN_CLASS_ROWS):
        if any(part[target].value_counts().get(i, 0) < needed for i in range(3)):
            raise InsufficientData("Insufficient examples of one or more outcome classes")
    columns = list(FEATURE_COLUMNS)
    estimator = build_estimator(algorithm, threads=threads, trees=trees)
    estimator.fit(train[columns], train[target].astype(int))
    if tuple(estimator.classes_) != (0, 1, 2):
        raise RuntimeError("Unexpected model class order")
    temperature = calibrate(estimator.predict_proba(cal[columns]), cal[target].astype(int))
    probs = temperature_scale(estimator.predict_proba(test[columns]), temperature)
    prior = np.array([train[target].eq(i).mean() for i in range(3)])
    ledger = test[["decision_at", "regime", target, f"end_{minutes}"]].rename(
        columns={target: "target", f"end_{minutes}": "expiry_at"}).reset_index(drop=True)
    ledger["target"] = ledger.target.astype(int)
    ledger[list(PROB_COLS)] = probs
    ledger[list(PRIOR_COLS)] = np.tile(prior, (len(ledger), 1))
    ledger["fold"] = window.name
    model = HorizonModel(estimator, temperature, minutes, algorithm,
                         ledger.expiry_at.max().isoformat())
    return model, ledger, temperature


def predictive_stats(ledger):
    if ledger.empty:
        raise ValueError("No evaluation opportunities")
    y = ledger.target.astype(int)
    p = ledger[list(PROB_COLS)].to_numpy()
    prior = ledger[list(PRIOR_COLS)].to_numpy()
    base = metrics(y, prior)
    fitted = metrics(y, p)
    return {"rows": len(ledger), "model": fitted, "train_prior_baseline": base,
            "log_loss_skill": 1.-fitted["log_loss"]/base["log_loss"] if base["log_loss"] > 0 else None,
            "mean_max_probability": float(p.max(axis=1).mean()),
            "observed_class_frequency": {name: float(y.eq(i).mean()) for i,name in enumerate(CLASSES)}}


def paper_ledger(ledger, payout=.8, edge=.03, tie_return=0.):
    """Apply fixed policy, allowing one active hypothetical trade at a time."""
    paper_choice([.4,.2,.4], payout, edge, tie_return)
    order = ledger.sort_values("decision_at").reset_index(drop=True)
    if order.decision_at.duplicated().any():
        raise ValueError("Duplicate evaluation opportunities")
    if (order.expiry_at <= order.decision_at).any():
        raise ValueError("Invalid expiry")
    if not order.target.isin([0, 1, 2]).all():
        raise ValueError("Invalid evaluation outcome")
    probs = order[list(PROB_COLS)].to_numpy()
    if not np.isfinite(probs).all() or (probs < 0).any() or not np.allclose(probs.sum(axis=1), 1):
        raise ValueError("Invalid prediction probabilities")
    down, tie, up = probs.T
    ev_up = payout*up - down + tie_return*tie
    ev_down = payout*down - up + tie_return*tie
    choices = np.where((np.maximum(ev_up,ev_down) > edge) & (abs(ev_up-ev_down) > 1e-12),
                       np.where(ev_up > ev_down, "UP", "DOWN"), "WAIT")
    chosen, next_available = [], None
    for index, (decision_at, expiry_at, choice) in enumerate(
        zip(order.decision_at, order.expiry_at, choices, strict=True)
    ):
        if choice == "WAIT" or (next_available is not None and decision_at < next_available):
            continue
        chosen.append(index)
        next_available = expiry_at
    trades = order.iloc[chosen].copy()
    trades["direction"] = choices[chosen]
    trades["expected_net"] = np.maximum(ev_up,ev_down)[chosen]
    target = trades.target.to_numpy(dtype=int)
    direction = trades.direction.to_numpy()
    outcomes = np.where(target == 1, "TIE", np.where(
        ((target == 2) & (direction == "UP")) | ((target == 0) & (direction == "DOWN")), "WIN", "LOSS"))
    trades["outcome"] = outcomes
    trades["net"] = np.where(outcomes == "WIN", payout, np.where(outcomes == "TIE", tie_return, -1.))
    return trades.reset_index(drop=True)


def trade_stats(trades, opportunities):
    """Fixed-unit hypothetical P&L, drawdown and economic streaks."""
    if opportunities <= 0:
        raise ValueError("No evaluation opportunities")
    net = trades.net.to_numpy(dtype=float)
    equity = np.r_[0., np.cumsum(net)]
    wins, losses, ties = (int(trades.outcome.eq(name).sum()) for name in ("WIN","LOSS","TIE"))
    losing = winning = longest_loss = longest_win = 0
    for n in net:
        losing = losing+1 if n < 0 else 0
        winning = winning+1 if n > 0 else 0
        longest_loss, longest_win = max(longest_loss,losing), max(longest_win,winning)
    return {"opportunities": opportunities, "trades": len(trades), "wins": wins,
            "losses": losses, "ties": ties,
            "win_rate_excluding_ties": wins/(wins+losses) if wins+losses else None,
            "participation": len(trades)/opportunities,
            "net_stake_units": float(equity[-1]),
            "net_per_opportunity": float(equity[-1]/opportunities),
            "net_per_trade": float(net.mean()) if len(net) else None,
            "max_drawdown_stake_units": float((np.maximum.accumulate(equity)-equity).max()),
            "longest_losing_streak": longest_loss, "longest_winning_streak": longest_win}


def daily_bootstrap(ledger, trades, draws=500, seed=42):
    """Resample UTC decision days, including days without a trade."""
    counts = ledger.groupby(ledger.decision_at.dt.floor("D")).size()
    if len(counts) < 10:
        return {"days": len(counts), "interval_95": None, "reason": "Fewer than 10 decision days"}
    daily_net = trades.groupby(trades.decision_at.dt.floor("D")).net.sum().reindex(counts.index, fill_value=0.)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(counts), size=(draws,len(counts)))
    ratios = daily_net.to_numpy()[idx].sum(axis=1)/counts.to_numpy()[idx].sum(axis=1)
    return {"days": len(counts), "draws": draws, "interval_95": np.quantile(ratios,[.025,.975]).tolist(),
            "quantity": "net_stake_units_per_opportunity", "method": "UTC-day-block bootstrap"}


def evaluation_report(ledger, payout, edge, tie_return, sensitivity=True):
    pred = predictive_stats(ledger)
    trades = paper_ledger(ledger, payout, edge, tie_return)
    stats = trade_stats(trades, len(ledger))
    baseline_rows = ledger.copy()
    baseline_rows[list(PROB_COLS)] = ledger[list(PRIOR_COLS)].to_numpy()
    baseline_stats = trade_stats(paper_ledger(baseline_rows,payout,edge,tie_return),len(ledger))
    by_regime = {}
    for regime, rows in ledger.groupby("regime"):
        attributed = trades[trades.regime == regime]
        by_regime[str(regime)] = {"prediction": predictive_stats(rows),
                                  "paper": trade_stats(attributed,len(rows))}
    report = {"prediction": pred, "paper": stats, "prior_paper": baseline_stats,
              "net_per_opportunity_vs_prior": stats["net_per_opportunity"]-baseline_stats["net_per_opportunity"],
              "by_regime": by_regime,
              "uncertainty": daily_bootstrap(ledger,trades)}
    if sensitivity:
        report["payout_sensitivity"] = [
            {"payout": value, **trade_stats(paper_ledger(ledger,value,edge,tie_return),len(ledger))}
            for value in sorted(set(PAYOUTS+(payout,)))
        ]
    return report, trades


def choose_candidate(candidates, minimum_trades=100):
    """Rank only development validation rows; never consult holdout metrics."""
    if not candidates:
        return None
    def key(c):
        p, model = c["validation"]["paper"], c["validation"]["prediction"]
        skill = model["log_loss_skill"]
        return (p["net_per_opportunity"], skill if skill is not None else -np.inf,
                p["trades"], -c["minutes"])
    qualified = [c for c in candidates if c["validation"]["paper"]["trades"] >= minimum_trades
                 and c["validation"]["paper"]["net_per_opportunity"] > 0
                 and (c["validation"]["prediction"]["log_loss_skill"] or 0) > 0]
    # A locked benchmark can still be tested even if all candidates fail the
    # research screening rule. It is not an approved strategy.
    selected = max(qualified or candidates, key=key)
    return {"algorithm": selected["algorithm"], "minutes": selected["minutes"],
            "status": "validation_screen_passed" if qualified else "benchmark_only",
            "minimum_validation_trades": minimum_trades,
            "rule": "Highest validation net per common opportunity among candidates with enough trades, positive net and positive log-loss skill; otherwise highest benchmark net."}


def run_backtest(frame, symbol, as_of, *, algorithms=ALGORITHMS, folds=3, holdout_start=None,
                 payout=.8, edge=.03, tie_return=0., minimum_trades=100, threads=2, trees=150):
    from quantintel.twelve_data import SYMBOLS
    if symbol not in SYMBOLS or not algorithms or any(a not in ALGORITHMS for a in algorithms):
        raise ValueError("Invalid currency or algorithm")
    if len(set(algorithms)) != len(algorithms) or not 1 <= threads <= 8 or not 1 <= trees <= 500 or minimum_trades < 1:
        raise ValueError("Invalid research configuration")
    paper_choice([.4,.2,.4], payout, edge, tie_return)
    if frame.empty:
        raise InsufficientData("No candle history for this pair")
    candles = completed_candles(frame, as_of)
    if candles.empty:
        raise InsufficientData("No completed candle history for this pair")
    features = build_ftt_features(candles)
    ready = features.loc[features.ready,"decision_at"]
    if ready.empty:
        raise InsufficientData("Insufficient feature warm-up")
    windows, holdout = plan_windows(ready.min(), features.decision_at.max()+BASE_STEP, folds, holdout_start)
    common = common_opportunities(candles, features)
    # Isolate holdout before any development model fits or scores.
    dev = common[(common.decision_at < holdout.evaluation_start) & (common.end_60 < holdout.evaluation_start)]
    # Reuse chronological split slices and feature reference distributions across candidates.
    splits, diagnostics = {}, {}
    for w in windows:
        parts = purged_window(dev,w)
        if any(len(part) < needed for part,needed in zip(parts, MIN_ROWS)):
            raise InsufficientData(f"{w.name}: insufficient common purged rows; extend the dataset")
        splits[w.name] = parts
        diagnostics[w.name] = {"window": w.as_dict(),
            "rows": {name: len(part) for name,part in zip(("train","calibration","validation"),parts)},
            "last_train_label": parts[0].end_60.max().isoformat(),
            "last_calibration_label": parts[1].end_60.max().isoformat(),
            "last_validation_label": parts[2].end_60.max().isoformat(),
            "drift": feature_drift(distribution_reference(parts[0]),parts[2])}
    candidates, incomplete, ledgers = [], [], {}
    for algorithm in algorithms:
        for minutes in HORIZONS:
            predictions, per_fold = [], []
            for window in windows:
                LOG.info("%s %s %dm: %s", symbol,algorithm,minutes,window.name)
                try:
                    _, ledger, temperature = fit_window(splits[window.name],algorithm,minutes,window,threads=threads,trees=trees)
                except InsufficientData as exc:
                    LOG.warning("%s %s %dm: %s",symbol,algorithm,minutes,exc)
                    incomplete.append({"algorithm":algorithm,"minutes":minutes,"fold":window.name,"reason":str(exc)})
                    break
                fold_report, _ = evaluation_report(ledger,payout,edge,tie_return,sensitivity=False)
                per_fold.append({"fold":window.name,"temperature":temperature,**fold_report})
                predictions.append(ledger)
            else:
                pooled = pd.concat(predictions,ignore_index=True).sort_values("decision_at").reset_index(drop=True)
                report, _ = evaluation_report(pooled,payout,edge,tie_return)
                # Every completed candidate covers the same set of decision times.
                candidates.append({"algorithm":algorithm,"minutes":minutes,"folds":per_fold,"validation":report})
                ledgers[(algorithm,minutes)] = pooled
    selection = choose_candidate(candidates,minimum_trades)
    report = {"research_only":True,"symbol":symbol,"source":"twelvedata","feature_version":FEATURE_VERSION,
              "completed_candles":len(candles),"common_opportunities":len(common),
              "data_start":candles.timestamp.min().isoformat(),"data_end":candles.timestamp.max().isoformat(),
              "policy":{"payout":payout,"edge":edge,"tie_return":tie_return},
              "settings":{"algorithms":list(algorithms),"folds":folds,"trees":trees,"minimum_trades":minimum_trades},
              "validation_windows":diagnostics,"candidates":candidates,"incomplete_candidates":incomplete,
              "selection":selection,"holdout_window":holdout.as_dict(),"holdout":None}
    if selection is None:
        report["holdout_status"] = "No candidate completed every development fold; holdout not evaluated."
        return report, {}
    key = (selection["algorithm"],selection["minutes"])
    selected_validation = ledgers[key]
    selected_trades = paper_ledger(selected_validation,payout,edge,tie_return)
    outputs = {"validation_predictions":selected_validation,"validation_trades":selected_trades}
    # Only now expose holdout rows to the previously locked candidate.
    parts = purged_window(common,holdout)
    LOG.info("%s: locked %s %dm (%s); final holdout",symbol,*key,selection["status"])
    try:
        model, final, temp = fit_window(parts,*key,holdout,threads=threads,trees=trees)
    except InsufficientData as exc:
        report["holdout_status"] = f"Locked candidate could not be evaluated: {exc}; no fallback selection."
        return report, outputs
    reference = distribution_reference(parts[0])
    final_report, final_trades = evaluation_report(final,payout,edge,tie_return)
    report["holdout"] = {"algorithm":key[0],"minutes":key[1],"temperature":temp,
                         "rows":{name:len(part) for name,part in zip(("train","calibration","test"),parts)},
                         "last_train_label":parts[0].end_60.max().isoformat(),
                         "last_calibration_label":parts[1].end_60.max().isoformat(),
                         "last_test_label":parts[2].end_60.max().isoformat(),
                         "drift":feature_drift(reference,parts[2]),**final_report}
    report["holdout_status"] = "Evaluated locked candidate only; no retuning."
    # Forward scoring/reference monitoring must begin after the entire supplied range.
    model.evaluated_through = (holdout.evaluation_end-BASE_STEP).isoformat()
    report["holdout"]["evaluated_through"] = model.evaluated_through
    p, skill = final_report["paper"], final_report["prediction"]["log_loss_skill"]
    passed = selection["status"]=="validation_screen_passed" and p["trades"]>=minimum_trades and p["net_per_opportunity"]>0 and (skill or 0)>0
    report["research_screen_passed"] = passed
    outputs.update(holdout_predictions=final,holdout_trades=final_trades,drift_reference=reference)
    # A research model is available for forward paper scoring only if both
    # screens hold. This rule is not a claim of statistical reliability.
    if passed:
        outputs["bundle"] = {"symbol":symbol,"source":"twelvedata","algorithm":key[0],
            "feature_version":FEATURE_VERSION,"feature_columns":FEATURE_COLUMNS,"models":{key[1]:model},
            "policy":report["policy"],"research_only":True,"report":report}
    return report,outputs
