"""Shared pipeline modules for Group 7 Telco Customer Churn Prediction."""

from src.evaluate import aggregate_results, apply_plot_style, evaluate_model, plot_comparison_charts
from src.imbalance import build_model_pipeline, compute_scale_pos_weight, find_best_threshold, get_cv
from src.preprocess import (
    RANDOM_STATE,
    build_preprocessor,
    clean_data,
    load_processed_data,
    load_raw_data,
    split_and_save_data,
)

__all__ = [
    "RANDOM_STATE",
    "load_raw_data",
    "clean_data",
    "split_and_save_data",
    "load_processed_data",
    "build_preprocessor",
    "get_cv",
    "compute_scale_pos_weight",
    "build_model_pipeline",
    "find_best_threshold",
    "apply_plot_style",
    "evaluate_model",
    "aggregate_results",
    "plot_comparison_charts",
]
