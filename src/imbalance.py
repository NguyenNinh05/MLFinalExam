"""Imbalanced-data handling, shared CV splitter, and OOF threshold tuning (Dương Anh Đức)."""

from typing import Any, Dict

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import clone
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

from src.preprocess import RANDOM_STATE


def get_cv(n_splits: int = 5, random_state: int = RANDOM_STATE) -> StratifiedKFold:
    """Return the shared StratifiedKFold splitter used across GridSearchCV and OOF prediction."""
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)


def compute_scale_pos_weight(y: pd.Series | np.ndarray) -> float:
    """Compute negative-to-positive class ratio for XGBoost scale_pos_weight."""
    y_arr = np.asarray(y)
    n_pos = int((y_arr == 1).sum())
    n_neg = int((y_arr == 0).sum())
    if n_pos == 0:
        raise ValueError("Cannot compute scale_pos_weight when positive class count is 0.")
    return float(n_neg / n_pos)


def build_model_pipeline(
    estimator: Any,
    preprocessor: Any,
    use_smote: bool = False,
    random_state: int = RANDOM_STATE,
) -> Pipeline | ImbPipeline:
    """Assemble preprocessing, optional in-fold SMOTE, and estimator into one Pipeline."""
    prep_clone = clone(preprocessor)
    if use_smote:
        return ImbPipeline(
            steps=[
                ("preprocess", prep_clone),
                ("smote", SMOTE(random_state=random_state)),
                ("model", estimator),
            ]
        )
    return Pipeline(
        steps=[
            ("preprocess", prep_clone),
            ("model", estimator),
        ]
    )


def find_best_threshold(
    estimator: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series | np.ndarray,
    cv: StratifiedKFold | None = None,
    thresholds: np.ndarray | None = None,
) -> Dict[str, Any]:
    """Tune classification threshold strictly on Train out-of-fold probabilities to maximize F1."""
    splitter = cv if cv is not None else get_cv()
    grid = thresholds if thresholds is not None else np.linspace(0.10, 0.85, 151)

    if hasattr(estimator, "predict_proba"):
        oof_scores = cross_val_predict(
            estimator,
            X_train,
            y_train,
            cv=splitter,
            method="predict_proba",
            n_jobs=-1,
        )[:, 1]
    else:
        raw_scores = cross_val_predict(
            estimator,
            X_train,
            y_train,
            cv=splitter,
            method="decision_function",
            n_jobs=-1,
        )
        oof_scores = 1.0 / (1.0 + np.exp(-raw_scores))

    records = []
    y_true = np.asarray(y_train)
    for thr in grid:
        preds = (oof_scores >= thr).astype(int)
        records.append(
            {
                "threshold": float(round(thr, 4)),
                "f1": float(f1_score(y_true, preds, zero_division=0)),
                "precision": float(precision_score(y_true, preds, zero_division=0)),
                "recall": float(recall_score(y_true, preds, zero_division=0)),
            }
        )

    curve_df = pd.DataFrame(records)
    best_row = curve_df.loc[curve_df["f1"].idxmax()]

    return {
        "best_threshold": float(best_row["threshold"]),
        "best_oof_f1": float(best_row["f1"]),
        "oof_precision": float(best_row["precision"]),
        "oof_recall": float(best_row["recall"]),
        "threshold_curve": curve_df,
        "oof_scores": oof_scores,
    }


def find_cost_optimal_threshold(
    estimator: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series | np.ndarray,
    offer_cost: float = 20.0,
    retained_ltv: float = 500.0,
    save_rate: float = 0.50,
    cv: StratifiedKFold | None = None,
    thresholds: np.ndarray | None = None,
    oof_scores: np.ndarray | None = None,
) -> Dict[str, Any]:
    """Tune classification threshold strictly on Train OOF scores to maximize net business benefit."""
    splitter = cv if cv is not None else get_cv()
    grid = thresholds if thresholds is not None else np.linspace(0.02, 0.85, 167)

    if oof_scores is None:
        if hasattr(estimator, "predict_proba"):
            oof_scores = cross_val_predict(
                estimator,
                X_train,
                y_train,
                cv=splitter,
                method="predict_proba",
                n_jobs=-1,
            )[:, 1]
        else:
            raw_scores = cross_val_predict(
                estimator,
                X_train,
                y_train,
                cv=splitter,
                method="decision_function",
                n_jobs=-1,
            )
            oof_scores = 1.0 / (1.0 + np.exp(-raw_scores))

    y_true = np.asarray(y_train).astype(int)
    records = []
    for thr in grid:
        preds = (oof_scores >= thr).astype(int)
        tp = int(((preds == 1) & (y_true == 1)).sum())
        fp = int(((preds == 1) & (y_true == 0)).sum())
        targeted = tp + fp
        net_benefit = tp * save_rate * retained_ltv - targeted * offer_cost
        records.append(
            {
                "threshold": float(round(thr, 4)),
                "oof_tp": tp,
                "oof_fp": fp,
                "targeted": targeted,
                "best_oof_net_benefit": float(net_benefit),
            }
        )

    curve_df = pd.DataFrame(records)
    best_row = curve_df.loc[curve_df["best_oof_net_benefit"].idxmax()]
    breakeven = offer_cost / (save_rate * retained_ltv)

    return {
        "best_threshold": float(best_row["threshold"]),
        "theoretical_breakeven": float(round(breakeven, 4)),
        "best_oof_net_benefit": float(best_row["best_oof_net_benefit"]),
        "oof_tp": int(best_row["oof_tp"]),
        "oof_fp": int(best_row["oof_fp"]),
        "threshold_curve": curve_df,
        "oof_scores": oof_scores,
    }


def select_strategy_1se(
    cv_scores_map: Dict[str, np.ndarray | list[float]],
    baseline_key: str = "Original",
) -> Dict[str, Any]:
    """Select an imbalanced strategy only when its CV score beats baseline by > 1 SE (ddof=1)."""
    orig_arr = np.asarray(cv_scores_map[baseline_key], dtype=float)
    orig_mean = float(orig_arr.mean())
    orig_std = float(orig_arr.std(ddof=1))
    orig_se = float(orig_std / np.sqrt(len(orig_arr)))

    stats: Dict[str, Dict[str, float]] = {}
    for key, vals in cv_scores_map.items():
        arr = np.asarray(vals, dtype=float)
        stats[key] = {
            "mean": round(float(arr.mean()), 6),
            "std": round(float(arr.std(ddof=1)), 6),
        }

    alt_keys = [k for k in cv_scores_map.keys() if k != baseline_key]
    best_alt = max(alt_keys, key=lambda k: stats[k]["mean"]) if alt_keys else baseline_key
    alt_gain = float(stats[best_alt]["mean"] - orig_mean) if alt_keys else 0.0
    selected = best_alt if alt_gain > orig_se else baseline_key

    return {
        "selected_strategy": selected,
        "baseline_key": baseline_key,
        "orig_mean": round(orig_mean, 6),
        "orig_std": round(orig_std, 6),
        "orig_se": round(orig_se, 6),
        "best_alt": best_alt,
        "alt_gain": round(alt_gain, 6),
        "stats": stats,
    }
