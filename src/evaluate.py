"""Unified model evaluation, plotting, JSON logging, and comparison aggregation (Nguyễn Văn Ninh)."""

import json
from pathlib import Path
from typing import Any, Dict, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate


def apply_plot_style() -> None:
    """Apply clean publication-grade matplotlib/seaborn styling."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 150,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
        }
    )


def get_positive_scores(model: Any, X: pd.DataFrame | np.ndarray) -> tuple[np.ndarray, bool]:
    """Extract continuous positive-class scores, preferring predict_proba over decision_function."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1], True
    if hasattr(model, "decision_function"):
        raw = model.decision_function(X)
        return 1.0 / (1.0 + np.exp(-raw)), False
    raise AttributeError("Model must implement predict_proba or decision_function.")


def _serialize_params(params: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Convert parameter values into JSON-serializable Python primitives."""
    if params is None:
        return None
    clean: Dict[str, Any] = {}
    for k, v in params.items():
        if isinstance(v, (np.integer,)):
            clean[k] = int(v)
        elif isinstance(v, (np.floating,)):
            clean[k] = float(v)
        elif isinstance(v, (np.bool_,)):
            clean[k] = bool(v)
        elif isinstance(v, (str, int, float, bool)) or v is None:
            clean[k] = v
        else:
            clean[k] = str(v)
    return clean


def evaluate_model(
    model: Any,
    X_test: pd.DataFrame | np.ndarray,
    y_test: pd.Series | np.ndarray,
    model_name: str,
    author: str,
    stage: str,
    strategy: str,
    train_time_sec: float,
    threshold: float = 0.5,
    tuning_time_sec: Optional[float] = None,
    best_params: Optional[Dict[str, Any]] = None,
    save_dir: str | Path = "results",
    fig_subdir: Optional[str] = None,
    exp_id: Optional[str] = None,
    show_plots: bool = True,
) -> Dict[str, Any]:
    """Compute all 6 metrics on X_test, plot CM and ROC/PR curves, and save JSON summary."""
    apply_plot_style()
    y_true = np.asarray(y_test).astype(int)
    scores, has_proba = get_positive_scores(model, X_test)
    y_pred = (scores >= threshold).astype(int)

    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = (int(v) for v in cm.ravel())

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "pr_auc": float(average_precision_score(y_true, scores)),
    }

    slug = exp_id or f"{model_name}_{stage}_{strategy}".lower().replace(" ", "_")
    base_dir = Path(save_dir)
    metrics_dir = base_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = base_dir / "figures" / (fig_subdir or "misc")
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Confusion Matrix (absolute counts + row percentages)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_pct = np.divide(cm, row_sums, where=row_sums != 0) * 100.0
    annot = np.empty_like(cm, dtype=object)
    for i in range(2):
        for j in range(2):
            annot[i, j] = f"{cm[i, j]}\n({cm_pct[i, j]:.1f}%)"

    fig_cm, ax_cm = plt.subplots(figsize=(5.2, 4.3))
    sns.heatmap(
        cm,
        annot=annot,
        fmt="",
        cmap="Blues",
        cbar=False,
        xticklabels=["No Churn (0)", "Churn (1)"],
        yticklabels=["No Churn (0)", "Churn (1)"],
        ax=ax_cm,
        annot_kws={"size": 11, "weight": "bold"},
    )
    ax_cm.set_xlabel("Predicted Label")
    ax_cm.set_ylabel("True Label")
    ax_cm.set_title(f"{model_name} — {stage} ({strategy})\nThreshold = {threshold:.3f}")
    cm_path = fig_dir / f"{slug}_cm.png"
    fig_cm.savefig(cm_path, dpi=150, bbox_inches="tight")
    if show_plots:
        plt.show()
    plt.close(fig_cm)

    # 2. ROC & Precision-Recall Curves side-by-side
    fpr, tpr, _ = roc_curve(y_true, scores)
    prec_curve, rec_curve, _ = precision_recall_curve(y_true, scores)
    baseline_prevalence = float(y_true.mean())

    fig_curves, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(10.5, 4.3))
    ax_roc.plot(fpr, tpr, color="#1f77b4", lw=2, label=f"ROC-AUC = {metrics['roc_auc']:.4f}")
    ax_roc.plot([0, 1], [0, 1], color="gray", lw=1.2, linestyle="--", label="Random (0.5000)")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate (Recall)")
    ax_roc.set_title("ROC Curve")
    ax_roc.legend(loc="lower right")

    ax_pr.plot(rec_curve, prec_curve, color="#d62728", lw=2, label=f"PR-AUC = {metrics['pr_auc']:.4f}")
    ax_pr.axhline(
        baseline_prevalence,
        color="gray",
        lw=1.2,
        linestyle="--",
        label=f"Baseline ({baseline_prevalence:.4f})",
    )
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.set_title("Precision-Recall Curve")
    ax_pr.legend(loc="upper right")

    fig_curves.suptitle(f"{model_name} — {stage}", fontsize=12, fontweight="bold", y=1.02)
    fig_curves.tight_layout()
    curves_path = fig_dir / f"{slug}_roc_pr.png"
    fig_curves.savefig(curves_path, dpi=150, bbox_inches="tight")
    if show_plots:
        plt.show()
    plt.close(fig_curves)

    def _rel_fig_path(p: Path) -> str:
        try:
            rel = p.resolve().relative_to(Path.cwd().resolve()).as_posix()
            if rel.startswith("results/"):
                return rel
        except ValueError:
            pass
        return f"results/figures/{fig_subdir or 'misc'}/{p.name}"

    payload = {
        "exp_id": slug,
        "model_name": model_name,
        "author": author,
        "stage": stage,
        "strategy": strategy,
        "threshold": float(round(threshold, 4)),
        "used_predict_proba": has_proba,
        "train_time_sec": float(round(train_time_sec, 4)),
        "tuning_time_sec": float(round(tuning_time_sec, 4)) if tuning_time_sec is not None else None,
        "metrics": {k: round(v, 6) for k, v in metrics.items()},
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "best_params": _serialize_params(best_params),
        "figures": {
            "confusion_matrix": _rel_fig_path(cm_path),
            "roc_pr_curves": _rel_fig_path(curves_path),
        },
    }

    json_path = metrics_dir / f"{slug}.json"
    with open(json_path, "w", encoding="utf-8") as fp_out:
        json.dump(payload, fp_out, indent=2, ensure_ascii=False)

    return payload


def aggregate_results(
    metrics_dir: str | Path = "results/metrics",
    output_csv: str | Path = "results/metrics/summary_comparison.csv",
) -> pd.DataFrame:
    """Aggregate all experiment JSON files into a sorted comparison CSV table."""
    m_dir = Path(metrics_dir)
    rows = []
    for json_file in sorted(m_dir.glob("*.json")):
        with open(json_file, "r", encoding="utf-8") as fp_in:
            data = json.load(fp_in)
        if "metrics" not in data or "model_name" not in data:
            continue
        m = data["metrics"]
        cm = data.get("confusion_matrix", {})
        rows.append(
            {
                "exp_id": data.get("exp_id", json_file.stem),
                "model_name": data["model_name"],
                "author": data["author"],
                "stage": data["stage"],
                "strategy": data["strategy"],
                "threshold": data["threshold"],
                "accuracy": m["accuracy"],
                "precision": m["precision"],
                "recall": m["recall"],
                "f1": m["f1"],
                "roc_auc": m["roc_auc"],
                "pr_auc": m["pr_auc"],
                "train_time_sec": data["train_time_sec"],
                "tuning_time_sec": data.get("tuning_time_sec"),
                "tn": cm.get("tn"),
                "fp": cm.get("fp"),
                "fn": cm.get("fn"),
                "tp": cm.get("tp"),
            }
        )

    df = pd.DataFrame(rows)
    if not df.empty:
        stage_order = {
            "Level 1 - Baseline": 1,
            "Level 2 - Imbalanced": 2,
            "Level 3 - Tuned + Threshold": 3,
        }
        df["_stage_rank"] = df["stage"].map(stage_order).fillna(99)
        df = df.sort_values(["model_name", "_stage_rank", "exp_id"]).drop(columns=["_stage_rank"]).reset_index(drop=True)

    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False, encoding="utf-8")
    return df


def plot_comparison_charts(
    best_results_df: pd.DataFrame,
    models_dict: Dict[str, Any],
    X_test: pd.DataFrame,
    y_test: pd.Series | np.ndarray,
    out_dir: str | Path = "results/figures/comparison",
    show_plots: bool = True,
) -> None:
    """Plot grouped metric bar chart and ROC/PR overlay curves for the 4 tuned best models."""
    apply_plot_style()
    comp_dir = Path(out_dir)
    comp_dir.mkdir(parents=True, exist_ok=True)
    y_true = np.asarray(y_test).astype(int)

    # 1. Grouped Bar Chart of 6 Metrics
    metric_cols = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "PR-AUC"]
    melted = best_results_df.melt(
        id_vars=["model_name"],
        value_vars=metric_cols,
        var_name="Metric",
        value_name="Score",
    )
    melted["Metric"] = melted["Metric"].map(dict(zip(metric_cols, metric_labels)))

    fig_bar, ax_bar = plt.subplots(figsize=(11, 5.5))
    sns.barplot(data=melted, x="Metric", y="Score", hue="model_name", palette="Set2", ax=ax_bar)
    ax_bar.set_ylim(0, 1.09)
    ax_bar.set_title("Comparison of Final Tuned Models Across 6 Evaluation Metrics (Test Set, n = 1,409)", pad=32)
    ax_bar.set_ylabel("Score")
    ax_bar.set_xlabel("")
    ax_bar.legend(title="", loc="upper center", bbox_to_anchor=(0.5, 1.11), ncol=4, frameon=True)
    for container in ax_bar.containers:
        ax_bar.bar_label(container, fmt="%.3f", fontsize=7.5, padding=2, rotation=90)
    fig_bar.tight_layout()
    fig_bar.savefig(comp_dir / "model_metrics_comparison.png", dpi=150, bbox_inches="tight")
    if show_plots:
        plt.show()
    plt.close(fig_bar)

    palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

    # 2. ROC Overlay
    fig_roc, ax_roc = plt.subplots(figsize=(6.8, 5.4))
    for (name, pipe), color in zip(models_dict.items(), palette):
        scores, _ = get_positive_scores(pipe, X_test)
        fpr, tpr, _ = roc_curve(y_true, scores)
        auc_val = roc_auc_score(y_true, scores)
        ax_roc.plot(fpr, tpr, lw=2, color=color, label=f"{name} (AUC = {auc_val:.4f})")
    ax_roc.plot([0, 1], [0, 1], linestyle="--", color="gray", lw=1.2, label="Random (0.5000)")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate (Recall)")
    ax_roc.set_title("ROC Curve Overlay — 4 Best Tuned Models")
    ax_roc.legend(loc="lower right")
    fig_roc.tight_layout()
    fig_roc.savefig(comp_dir / "roc_overlay.png", dpi=150, bbox_inches="tight")
    if show_plots:
        plt.show()
    plt.close(fig_roc)

    # 3. PR Overlay
    fig_pr, ax_pr = plt.subplots(figsize=(6.8, 5.4))
    prevalence = float(y_true.mean())
    for (name, pipe), color in zip(models_dict.items(), palette):
        scores, _ = get_positive_scores(pipe, X_test)
        prec_c, rec_c, _ = precision_recall_curve(y_true, scores)
        ap_val = average_precision_score(y_true, scores)
        ax_pr.plot(rec_c, prec_c, lw=2, color=color, label=f"{name} (PR-AUC = {ap_val:.4f})")
    ax_pr.axhline(prevalence, linestyle="--", color="gray", lw=1.2, label=f"No-Skill ({prevalence:.4f})")
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.set_title("Precision-Recall Curve Overlay — 4 Best Tuned Models")
    ax_pr.legend(loc="upper right")
    fig_pr.tight_layout()
    fig_pr.savefig(comp_dir / "pr_overlay.png", dpi=150, bbox_inches="tight")
    if show_plots:
        plt.show()
    plt.close(fig_pr)

    # 4. Calibration / Reliability Diagram (10 uniform bins)
    fig_cal, ax_cal = plt.subplots(figsize=(6.8, 5.2))
    ax_cal.axvspan(0.0, 0.20, color="#fff3cd", alpha=0.55, label="Cost break-even zone [0.00, 0.20]")
    ax_cal.plot([0, 1], [0, 1], linestyle="--", color="gray", lw=1.2, label="Perfect calibration")
    for (name, pipe), color in zip(models_dict.items(), palette):
        scores, _ = get_positive_scores(pipe, X_test)
        probs_clip = np.clip(scores, 1e-7, 1.0 - 1e-7)
        frac_pos, mean_pred = calibration_curve(y_true, probs_clip, n_bins=10, strategy="uniform")
        ece_val = _compute_ece(y_true, probs_clip, n_bins=10)
        ax_cal.plot(mean_pred, frac_pos, marker="o", lw=2, markersize=5, color=color, label=f"{name} (ECE = {ece_val:.4f})")
    ax_cal.set_xlabel("Mean Predicted Churn Probability")
    ax_cal.set_ylabel("Empirical Churn Fraction")
    ax_cal.set_title("Reliability Diagram (Calibration Curve) — 4 Tuned Models")
    ax_cal.legend(loc="upper left", fontsize=8.3)
    fig_cal.tight_layout()
    fig_cal.savefig(comp_dir / "calibration_curve.png", dpi=150, bbox_inches="tight")
    if show_plots:
        plt.show()
    plt.close(fig_cal)


def _compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error with equal-width probability bins."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for b0, b1 in zip(bins[:-1], bins[1:]):
        mask = (y_prob >= b0) & (y_prob <= b1 if b1 == 1.0 else y_prob < b1)
        if mask.sum() > 0:
            ece += (mask.sum() / n) * abs(float(y_true[mask].mean()) - float(y_prob[mask].mean()))
    return float(ece)


def compute_model_diagnostics(
    models_dict: Dict[str, Any],
    thresholds_dict: Dict[str, float],
    X_train: pd.DataFrame,
    y_train: pd.Series | np.ndarray,
    X_test: pd.DataFrame,
    y_test: pd.Series | np.ndarray,
    cv: StratifiedKFold,
    n_boot: int = 2000,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Compute 5-fold CV mean±std, Test calibration metrics, and paired bootstrap CIs/p-values."""
    y_tr = np.asarray(y_train).astype(int)
    y_te = np.asarray(y_test).astype(int)
    rng = np.random.default_rng(random_state)

    model_names = list(models_dict.keys())
    scores_map: Dict[str, np.ndarray] = {}
    summary: Dict[str, Any] = {}

    for name, pipe in models_dict.items():
        cv_out = cross_validate(
            pipe,
            X_train,
            y_tr,
            cv=cv,
            scoring={"roc_auc": "roc_auc", "pr_auc": "average_precision"},
            n_jobs=-1,
        )
        probs, _ = get_positive_scores(pipe, X_test)
        probs_clip = np.clip(probs, 1e-7, 1.0 - 1e-7)
        scores_map[name] = probs

        summary[name] = {
            "cv_pr_auc_mean": round(float(cv_out["test_pr_auc"].mean()), 6),
            "cv_pr_auc_std": round(float(cv_out["test_pr_auc"].std(ddof=1)), 6),
            "cv_roc_auc_mean": round(float(cv_out["test_roc_auc"].mean()), 6),
            "cv_roc_auc_std": round(float(cv_out["test_roc_auc"].std(ddof=1)), 6),
            "test_prevalence": round(float(y_te.mean()), 6),
            "mean_pred_prob": round(float(probs.mean()), 6),
            "brier_score": round(float(brier_score_loss(y_te, probs_clip)), 6),
            "log_loss": round(float(log_loss(y_te, probs_clip)), 6),
            "ece_10bin": round(_compute_ece(y_te, probs_clip, n_bins=10), 6),
        }

    # Paired bootstrap on Test set
    n_te = len(y_te)
    boot_stats: Dict[str, Dict[str, list[float]]] = {
        name: {"roc_auc": [], "pr_auc": [], "f1": []} for name in model_names
    }
    for _ in range(n_boot):
        idx = rng.integers(0, n_te, size=n_te)
        y_b = y_te[idx]
        if y_b.min() == y_b.max():
            continue
        for name in model_names:
            s_b = scores_map[name][idx]
            p_b = (s_b >= thresholds_dict[name]).astype(int)
            boot_stats[name]["roc_auc"].append(float(roc_auc_score(y_b, s_b)))
            boot_stats[name]["pr_auc"].append(float(average_precision_score(y_b, s_b)))
            boot_stats[name]["f1"].append(float(f1_score(y_b, p_b, zero_division=0)))

    for name in model_names:
        summary[name]["bootstrap_95ci"] = {}
        for mkey in ("roc_auc", "pr_auc", "f1"):
            arr = np.asarray(boot_stats[name][mkey])
            summary[name]["bootstrap_95ci"][mkey] = {
                "low": round(float(np.percentile(arr, 2.5)), 4),
                "high": round(float(np.percentile(arr, 97.5)), 4),
            }

    pairwise_pvalues: Dict[str, Dict[str, float]] = {}
    for i in range(len(model_names)):
        for j in range(i + 1, len(model_names)):
            m1, m2 = model_names[i], model_names[j]
            pair_key = f"{m1} vs {m2}"
            pairwise_pvalues[pair_key] = {}
            for mkey in ("roc_auc", "pr_auc", "f1"):
                diff = np.asarray(boot_stats[m1][mkey]) - np.asarray(boot_stats[m2][mkey])
                # Phipson & Smyth (2010) finite-sample Monte Carlo p-value correction
                k_min = min(int((diff <= 0).sum()), int((diff >= 0).sum()))
                p_val = 2.0 * (k_min + 1) / (len(diff) + 1)
                pairwise_pvalues[pair_key][mkey] = round(min(1.0, p_val), 4)

    return {
        "n_bootstrap": n_boot,
        "random_state": random_state,
        "models": summary,
        "pairwise_bootstrap_pvalues": pairwise_pvalues,
    }
