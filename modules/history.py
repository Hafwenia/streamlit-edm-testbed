"""Experiment history: flatten each run into comparable rows (one per model)."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import pandas as pd


CONFIG_COLUMNS = [
    "Run",
    "Time",
    "Imbalance handling",
    "Scaler",
    "Test size",
    "CV folds",
    "Random state",
    "Features",
    "Remove duplicates",
]
METRIC_COLUMNS = ["Accuracy", "Precision Macro", "Recall Macro", "F1 Macro", "CV Mean", "CV Std"]


def build_history_rows(
    run_id: int,
    results: dict[str, Any],
    configuration: dict[str, Any],
    timestamp: datetime | None = None,
) -> list[dict[str, Any]]:
    """One row per model in a run, with configuration, metrics, and per-class recall."""
    timestamp = timestamp or datetime.now()
    features = list(configuration.get("features", []))
    base = {
        "Run": int(run_id),
        "Time": timestamp.strftime("%H:%M:%S"),
        "Imbalance handling": configuration.get("imbalance_strategy", "None"),
        "Scaler": configuration.get("scaler_name"),
        "Test size": float(configuration.get("test_size", 0.0)),
        "CV folds": int(results.get("cv_folds_used", configuration.get("cv_folds", 0))),
        "Random state": int(configuration.get("random_state", 0)),
        "Features": len(features),
        "Feature list": ", ".join(features),
        "Remove duplicates": bool(configuration.get("remove_duplicates", True)),
    }

    rows: list[dict[str, Any]] = []
    for _, metric_row in results["metrics"].iterrows():
        model_name = str(metric_row["Model"])
        row = dict(base)
        row["Model"] = model_name
        row["Best in run"] = model_name == results["best_model"]
        row["Applied handling"] = metric_row.get("Imbalance handling", base["Imbalance handling"])
        for column in METRIC_COLUMNS:
            row[column] = float(metric_row[column])
        report = results["models"][model_name]["classification_report"]
        for label in results["models"][model_name]["labels"]:
            short = str(label).replace(" level", "")
            row[f"Recall {short}"] = float(report.loc[label, "recall"]) if label in report.index else None
        rows.append(row)
    return rows


def best_per_run(history: pd.DataFrame) -> pd.DataFrame:
    """Summary table: the best model of each run, newest first."""
    if history.empty:
        return history
    best = history.loc[history["Best in run"]].copy()
    recall_columns = [column for column in best.columns if column.startswith("Recall ") and column != "Recall Macro"]
    columns = (
        CONFIG_COLUMNS
        + ["Model", "Accuracy", "F1 Macro", "CV Mean", "CV Std"]
        + recall_columns
    )
    return best[columns].sort_values("Run", ascending=False).reset_index(drop=True)
