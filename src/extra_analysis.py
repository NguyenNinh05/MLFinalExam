"""Post-hoc diagnostics on the frozen Level-3 models (Group 7).

Reads only saved artifacts (results/models/*_best.joblib, the Level-3 JSON
thresholds and data/processed/test.csv); no model is refitted. Writes
results/metrics/extra_analysis.json with:

1. Recall and lift when every model may contact the same top-k% of test customers.
2. Error overlap: how many models flag each test customer at its own OOF F1 threshold.
3. Subgroup audit (SeniorCitizen, gender, Contract) at each model's threshold.

Run from the project root:  python -m src.extra_analysis
"""

import json
from pathlib import Path

import joblib
import numpy as np

from src.preprocess import load_processed_data

MODELS = {
    "lr": "Logistic Regression",
    "rf": "Random Forest",
    "svm": "SVM",
    "xgb": "XGBoost",
}
TOP_FRACTIONS = (0.05, 0.10, 0.20, 0.30)
SUBGROUP_COLS = ("SeniorCitizen", "gender", "Contract")


def _rate(num: int, den: int) -> float | None:
    return round(num / den, 4) if den else None


def topk_recall_lift(y: np.ndarray, p: np.ndarray) -> list[dict]:
    """Rank by descending score (ties: ascending row index) and score the top k%."""
    n, n_pos, prevalence = len(y), int(y.sum()), y.mean()
    order = np.lexsort((np.arange(n), -p))
    rows = []
    for frac in TOP_FRACTIONS:
        k = int(np.ceil(frac * n))
        tp = int(y[order[:k]].sum())
        rows.append(
            {
                "top_fraction": frac,
                "n_contacted": k,
                "tp": tp,
                "recall": round(tp / n_pos, 4),
                "precision": round(tp / k, 4),
                "lift": round(tp / k / prevalence, 2),
            }
        )
    return rows


def subgroup_audit(X, y: np.ndarray, flags: np.ndarray) -> dict:
    out = {}
    for col in SUBGROUP_COLS:
        out[col] = {}
        for g in sorted(X[col].unique()):
            m = (X[col] == g).to_numpy()
            pos, neg = m & (y == 1), m & (y == 0)
            out[col][str(g)] = {
                "n": int(m.sum()),
                "n_churners": int(pos.sum()),
                "churn_rate": _rate(int(pos.sum()), int(m.sum())),
                "flagged_fraction": _rate(int(flags[m].sum()), int(m.sum())),
                "recall": _rate(int(flags[pos].sum()), int(pos.sum())),
                "false_positive_rate": _rate(int(flags[neg].sum()), int(neg.sum())),
            }
    return out


def main(root: str | Path = ".") -> dict:
    root = Path(root)
    _, X_test, _, y_test = load_processed_data(root / "data/processed")
    y = y_test.to_numpy()

    probs, flags, thresholds = {}, {}, {}
    for key in MODELS:
        meta = json.loads((root / f"results/metrics/{key}_level3_tuned.json").read_text(encoding="utf-8"))
        thresholds[key] = float(meta["threshold"])
        model = joblib.load(root / f"results/models/{key}_best.joblib")
        probs[key] = model.predict_proba(X_test)[:, 1]
        flags[key] = probs[key] >= thresholds[key]

    n_flagging = sum(flags[k].astype(int) for k in MODELS)
    overlap = {
        label: {str(c): int(((y == cls) & (n_flagging == c)).sum()) for c in range(len(MODELS) + 1)}
        for label, cls in (("non_churners", 0), ("churners", 1))
    }

    result = {
        "description": "Post-hoc diagnostics on frozen Level-3 models; test set n=1,409. No refitting.",
        "n_test": int(len(y)),
        "n_churners": int(y.sum()),
        "prevalence": round(float(y.mean()), 4),
        "thresholds": thresholds,
        "topk_recall_lift": {MODELS[k]: topk_recall_lift(y, probs[k]) for k in MODELS},
        "error_overlap_n_models_flagging": overlap,
        "subgroup_audit": {MODELS[k]: subgroup_audit(X_test, y, flags[k]) for k in MODELS},
    }
    # XGBoost again at its cost-optimal OOF threshold (@50% save rate), read from the cost-benefit log.
    cb = json.loads((root / "results/metrics/cost_benefit_summary.json").read_text(encoding="utf-8"))
    cost_opt = [m for m in cb["models"] if m["model_name"] == "XGBoost" and "50" in m["label"] and "Cost" in m["label"]]
    if cost_opt:
        tau = float(cost_opt[0]["threshold"])
        result["subgroup_audit_xgb_cost_optimal"] = {
            "threshold": tau,
            "label": cost_opt[0]["label"],
            "audit": subgroup_audit(X_test, y, probs["xgb"] >= tau),
        }

    out_path = root / "results/metrics/extra_analysis.json"
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {out_path}")
    return result


if __name__ == "__main__":
    main()
