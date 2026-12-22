"""Chronological training, calibration and paper-only evaluation."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, log_loss

from quantintel.ftt_features import CLASSES, FEATURE_COLUMNS, HORIZONS, exact_expiry_labels

MIN_ROWS = (500, 150, 150)
MIN_CLASS_ROWS = (10, 5)


def partitions(dataset, boundaries):
    """Purge labels overlapping either following partition, including equality."""
    first, second = boundaries
    d = dataset.sort_values("decision_at")
    train = d[(d.decision_at < first) & (d.label_end < first)]
    calibration = d[(d.decision_at >= first) & (d.decision_at < second) & (d.label_end < second)]
    test = d[d.decision_at >= second]
    return train, calibration, test


def split_boundaries(features):
    times = features.loc[features.ready, "decision_at"].sort_values().reset_index(drop=True)
    if len(times) < sum(MIN_ROWS):
        raise ValueError("Insufficient ready candles; extend historical coverage")
    return times.iloc[int(len(times)*.6)], times.iloc[int(len(times)*.8)]


def build_estimator(algorithm, seed=42, threads=2, trees=150):
    common = dict(n_estimators=trees, max_depth=5, learning_rate=.05,
                  random_state=seed, n_jobs=threads)
    if algorithm == "xgboost":
        from xgboost import XGBClassifier
        return XGBClassifier(**common, objective="multi:softprob", num_class=3,
                             tree_method="hist", eval_metric="mlogloss",
                             subsample=.85, colsample_bytree=.85)
    if algorithm == "lightgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(**common, objective="multiclass", num_class=3,
                              num_leaves=24, verbosity=-1, deterministic=True,
                              force_col_wise=True)
    raise ValueError("Unknown model")


def temperature_scale(probabilities, temperature):
    values = np.asarray(probabilities, dtype=float)
    if values.ndim != 2 or values.shape[1] != 3 or not np.isfinite(values).all():
        raise ValueError("Expected three finite class probabilities")
    if temperature <= 0 or (values < 0).any() or not np.allclose(values.sum(axis=1), 1):
        raise ValueError("Invalid probability distribution or temperature")
    logits = np.log(np.clip(values, 1e-12, 1)) / temperature
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)


def calibrate(probabilities, targets):
    # Fixed grid, selected only on the calibration partition by log loss.
    grid = np.unique(np.r_[np.geomspace(.35, 5., 50), 1.])
    return float(min(grid, key=lambda t: log_loss(
        targets, temperature_scale(probabilities, t), labels=[0, 1, 2])))


def paper_choice(probabilities, payout, edge=.03, tie_return=0.):
    """Hypothetical net return per stake; tie defaults to refund."""
    if not 0 < payout <= 1 or not 0 <= edge <= 1 or not -1 <= tie_return <= 0:
        raise ValueError("Invalid paper policy parameters")
    p = np.asarray(probabilities, dtype=float)
    if p.shape != (3,) or not np.isfinite(p).all() or (p < 0).any() or not np.isclose(p.sum(), 1):
        raise ValueError("Invalid class probabilities")
    down, tie, up = p
    ev_up = float(payout*up - down + tie_return*tie)
    ev_down = float(payout*down - up + tie_return*tie)
    choice = "WAIT"
    if max(ev_up, ev_down) > edge and abs(ev_up-ev_down) > 1e-12:
        choice = "UP" if ev_up > ev_down else "DOWN"
    return {"decision": choice, "ev_up": ev_up, "ev_down": ev_down}


def paper_evaluate(test, probabilities, payout, edge, tie_return):
    """Single non-overlapping hypothetical position per pair/horizon."""
    trades = []
    next_available = None
    for row, probabilities_row in zip(test.itertuples(index=False), probabilities, strict=True):
        if next_available is not None and row.decision_at < next_available:
            continue
        choice = paper_choice(probabilities_row, payout, edge, tie_return)["decision"]
        if choice == "WAIT":
            continue
        actual = CLASSES[int(row.target)]
        outcome = "TIE" if actual == "TIE" else "WIN" if actual == choice else "LOSS"
        trades.append((outcome, payout if outcome == "WIN" else tie_return if outcome == "TIE" else -1.))
        next_available = row.label_end
    wins = sum(outcome == "WIN" for outcome, _ in trades)
    losses = sum(outcome == "LOSS" for outcome, _ in trades)
    ties = len(trades) - wins - losses
    returns = [value for _, value in trades]
    equity = np.r_[0., np.cumsum(returns)]
    drawdown = np.maximum.accumulate(equity) - equity
    return {
        "trades": len(trades), "wins": wins, "losses": losses, "ties": ties,
        "win_rate_excluding_ties": wins/(wins+losses) if wins+losses else None,
        "net_stake_units": float(equity[-1]),
        "max_drawdown_stake_units": float(drawdown.max()),
        "average_net_return": float(np.mean(returns)) if returns else None,
        "trade_fraction": len(trades)/len(test),
    }


def metrics(y, probabilities):
    one_hot = np.eye(3)[np.asarray(y, dtype=int)]
    return {"accuracy": float(accuracy_score(y, probabilities.argmax(axis=1))),
            "log_loss": float(log_loss(y, probabilities, labels=[0, 1, 2])),
            "brier_multiclass": float(np.mean(np.sum((probabilities-one_hot)**2, axis=1)))}


@dataclass
class HorizonModel:
    estimator: object
    temperature: float
    minutes: int
    algorithm: str
    evaluated_through: str

    def probabilities(self, features):
        return temperature_scale(self.estimator.predict_proba(features[list(FEATURE_COLUMNS)]), self.temperature)


def fit_horizon(candles, features, minutes, boundaries, algorithm="xgboost",
                payout=.8, edge=.03, tie_return=0., threads=2, trees=150):
    if minutes not in HORIZONS:
        raise ValueError("Unsupported expiry")
    training = features.loc[features.ready].merge(
        exact_expiry_labels(candles, minutes), on="decision_at", validate="one_to_one")
    training = training.dropna(subset=["target", "label_end"])
    train, cal, test = partitions(training, boundaries)
    splits = (train, cal, test)
    if any(len(part) < needed for part, needed in zip(splits, MIN_ROWS)):
        raise ValueError(f"{minutes}m: insufficient purged split rows")
    for part, needed in zip(splits[:2], MIN_CLASS_ROWS):
        if any(part.target.value_counts().get(i, 0) < needed for i in range(3)):
            raise ValueError(f"{minutes}m: insufficient DOWN/TIE/UP examples in training or calibration")
    model = build_estimator(algorithm, threads=threads, trees=trees)
    columns = list(FEATURE_COLUMNS)
    model.fit(train[columns], train.target.astype(int))
    if tuple(model.classes_) != (0, 1, 2):
        raise RuntimeError("Unexpected classifier class order")
    cal_raw = model.predict_proba(cal[columns])
    temp = calibrate(cal_raw, cal.target.astype(int))
    raw = model.predict_proba(test[columns])
    probs = temperature_scale(raw, temp)
    y = test.target.astype(int)
    prior = np.array([train.target.eq(i).mean() for i in range(3)])
    baseline = np.tile(prior, (len(test), 1))
    artifact = HorizonModel(model, temp, minutes, algorithm, test.label_end.max().isoformat())
    report = {
        "minutes": minutes, "algorithm": algorithm, "temperature": temp,
        "splits": {
            name: {"rows": len(part), "first_decision": part.decision_at.min().isoformat(),
                   "last_decision": part.decision_at.max().isoformat(),
                   "last_label": part.label_end.max().isoformat(),
                   "classes": {key: int(part.target.eq(i).sum()) for i, key in enumerate(CLASSES)}}
            for name, part in zip(("train", "calibration", "test"), splits)
        },
        "calibration_raw": metrics(cal.target.astype(int), cal_raw),
        "calibration_scaled": metrics(cal.target.astype(int), temperature_scale(cal_raw, temp)),
        "test_raw": metrics(y, raw),
        "test_calibrated": metrics(y, probs),
        "test_train_prior": metrics(y, baseline),
        "paper_assumptions": {"payout": payout, "minimum_edge": edge, "tie_return": tie_return},
        "paper_test": paper_evaluate(test, probs, payout, edge, tie_return),
        "by_regime": {str(name): {"rows": int(mask.sum()), **metrics(y[mask], probs[mask])}
                      for name in test.regime.unique() if (mask := test.regime.eq(name).to_numpy()).any()},
    }
    return artifact, report
