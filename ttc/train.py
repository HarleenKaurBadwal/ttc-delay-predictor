"""Train and compare classifiers that predict whether a subway delay will exceed 10 minutes.

* Reads the dbt mart ``marts.fct_delay_incidents`` from DuckDB.
* Holds out the most recent 20% of incidents (time-based split) as the final test set.
* Runs stratified 5-fold cross-validation on the rest for four models.
* Picks the model with the best mean CV ROC AUC, tunes its decision threshold for F1
  on out-of-fold predictions, refits, and scores it on the hold-out set.
* Writes ``artifacts/model.joblib``, ``metrics.json`` and ``model_comparison.md``.
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone

import duckdb
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline

from ttc import config
from ttc.features import build_features, build_preprocessor

log = logging.getLogger(__name__)

try:  # On macOS XGBoost needs the OpenMP runtime (libomp); train without it rather than crash.
    from xgboost import XGBClassifier
except Exception as exc:  # ImportError, or XGBoostError when libomp.dylib is missing
    XGBClassifier = None
    log.warning("XGBoost unavailable, skipping it (%s). On macOS: `brew install libomp`.", str(exc).splitlines()[0])

SCORING = {"f1": "f1", "roc_auc": "roc_auc", "pr_auc": "average_precision",
           "precision": "precision", "recall": "recall"}


def load_training_data(db_path=config.WAREHOUSE_PATH) -> pd.DataFrame:
    with duckdb.connect(str(db_path), read_only=True) as con:
        df = con.sql("select * from marts.fct_delay_incidents order by incident_ts").df()
    if df.empty:
        raise RuntimeError("marts.fct_delay_incidents is empty - run ingestion and `dbt build` first")
    return df


def candidate_models(pos_weight: float, fast: bool = False) -> dict:
    n = 100 if fast else 300
    models = {
        "logistic_regression": LogisticRegression(max_iter=2000, class_weight="balanced", C=0.5),
        "random_forest": RandomForestClassifier(n_estimators=n, min_samples_leaf=5, class_weight="balanced_subsample",
                                                n_jobs=-1, random_state=config.RANDOM_STATE),
        "hist_gradient_boosting": HistGradientBoostingClassifier(max_iter=n, learning_rate=0.06, class_weight="balanced",
                                                                 random_state=config.RANDOM_STATE),
    }
    if XGBClassifier is not None:
        models["xgboost"] = XGBClassifier(n_estimators=n, max_depth=5, learning_rate=0.06, subsample=0.9,
                                          colsample_bytree=0.8, scale_pos_weight=pos_weight, eval_metric="logloss",
                                          n_jobs=-1, random_state=config.RANDOM_STATE)
    return models


def _md_table(rows: list[dict]) -> str:
    head = "| Model | F1 | ROC AUC | PR AUC | Precision | Recall | Fit time (s) |\n|---|---|---|---|---|---|---|\n"
    body = "".join(
        f"| {r['model']} | {r['f1_mean']:.3f} ± {r['f1_std']:.3f} | {r['roc_auc_mean']:.3f} ± {r['roc_auc_std']:.3f} "
        f"| {r['pr_auc_mean']:.3f} | {r['precision_mean']:.3f} | {r['recall_mean']:.3f} | {r['fit_time']:.1f} |\n"
        for r in rows
    )
    return head + body


def train(fast: bool = False, folds: int = 5) -> dict:
    df = load_training_data()
    X_all, y_all = build_features(df), df["is_long_delay"].astype(int).to_numpy()

    split = int(len(df) * 0.8)  # rows are ordered by time
    X_train, X_test, y_train, y_test = X_all.iloc[:split], X_all.iloc[split:], y_all[:split], y_all[split:]
    pos_weight = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=config.RANDOM_STATE)

    rows, pipes = [], {}
    for name, model in candidate_models(pos_weight, fast).items():
        pipe = Pipeline([("prep", build_preprocessor()), ("model", model)])
        res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=SCORING, n_jobs=1)
        row = {"model": name, "fit_time": float(res["fit_time"].mean())}
        for key in SCORING:
            row[f"{key}_mean"] = float(res[f"test_{key}"].mean())
            row[f"{key}_std"] = float(res[f"test_{key}"].std())
        rows.append(row)
        pipes[name] = pipe
        log.info("CV %s ...", name)
        print(f"{name:24s} F1={row['f1_mean']:.3f}  AUC={row['roc_auc_mean']:.3f}")

    rows.sort(key=lambda r: r["roc_auc_mean"], reverse=True)
    best_name = rows[0]["model"]
    best = pipes[best_name]

    # Tune the threshold for F1 on out-of-fold probabilities (never on the test set).
    oof = cross_val_predict(clone(best), X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    prec, rec, thr = precision_recall_curve(y_train, oof)
    f1s = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-9, None)
    threshold = float(thr[int(np.argmax(f1s))])

    best.fit(X_train, y_train)
    proba = best.predict_proba(X_test)[:, 1]
    pred = (proba >= threshold).astype(int)
    holdout = {
        "f1": float(f1_score(y_test, pred)), "roc_auc": float(roc_auc_score(y_test, proba)),
        "pr_auc": float(average_precision_score(y_test, proba)),
        "precision": float(precision_score(y_test, pred, zero_division=0)),
        "recall": float(recall_score(y_test, pred)), "n": int(len(y_test)),
        "positive_rate": float(y_test.mean()),
    }

    # Refit on all data for serving.
    final = clone(best).fit(X_all, y_all)
    config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": final, "threshold": threshold, "model_name": best_name}, config.MODEL_PATH)

    metrics = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_rows": int(len(df)), "n_train": int(split), "n_test": int(len(df) - split),
        "data_start": str(df["incident_ts"].min()), "data_end": str(df["incident_ts"].max()),
        "long_delay_rate": float(y_all.mean()), "cv_folds": folds,
        "best_model": best_name, "threshold": threshold,
        "cv_results": rows, "holdout": holdout,
        "categories": {c: sorted(X_all[c].unique().tolist()) for c in ["line", "bound", "delay_code", "incident_category"]},
        "stations_by_line": {ln: sorted(df.loc[df.line == ln, "station"].unique().tolist()) for ln in df.line.unique()},
    }
    config.METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    config.COMPARISON_MD_PATH.write_text(
        f"# Model comparison ({folds}-fold stratified CV, {split:,} training incidents)\n\n"
        + _md_table(rows)
        + f"\n**Selected:** `{best_name}` (best mean ROC AUC), F1-optimal threshold {threshold:.3f}.\n\n"
        f"**Time-based hold-out** (latest {len(df) - split:,} incidents): F1 {holdout['f1']:.3f}, "
        f"ROC AUC {holdout['roc_auc']:.3f}, PR AUC {holdout['pr_auc']:.3f}, "
        f"precision {holdout['precision']:.3f}, recall {holdout['recall']:.3f}.\n"
    )
    print(config.COMPARISON_MD_PATH.read_text())
    return metrics


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--fast", action="store_true", help="fewer trees and 3 folds (CI)")
    args = p.parse_args()
    train(fast=args.fast, folds=3 if args.fast else 5)


if __name__ == "__main__":
    main()
