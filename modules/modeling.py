"""Leakage-safe model training and evaluation utilities."""

from __future__ import annotations

from collections.abc import Callable
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, RobustScaler, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.pipeline import Pipeline as ImbPipeline


MODEL_NAMES = [
    "Logistic Regression",
    "Decision Tree",
    "Random Forest",
    "K-Nearest Neighbors",
    "Gradient Boosting",
]

IMBALANCE_STRATEGIES = ["None", "Class weight", "SMOTE", "Random oversampling"]
# Models whose scikit-learn estimator accepts class_weight.
CLASS_WEIGHT_MODELS = {"Logistic Regression", "Decision Tree", "Random Forest"}


def effective_imbalance_strategy(model_name: str, strategy: str) -> str:
    """Strategy actually applied to a model (class weight is unsupported for some)."""
    if strategy == "Class weight" and model_name not in CLASS_WEIGHT_MODELS:
        return "None (class weight tidak didukung)"
    return strategy


def build_model_pipeline(
    preprocessor: ColumnTransformer, model_name: str, random_state: int, strategy: str
) -> Pipeline | ImbPipeline:
    """Preprocessing → optional resampler → classifier.

    Resamplers live inside an imbalanced-learn Pipeline, so synthetic or duplicated rows
    are generated only from the training portion of each fit (holdout and CV folds).
    """
    class_weight = "balanced" if strategy == "Class weight" else None
    estimator = build_estimator(model_name, random_state, class_weight)
    if strategy == "SMOTE":
        resampler = SMOTE(random_state=random_state, k_neighbors=5)
    elif strategy == "Random oversampling":
        resampler = RandomOverSampler(random_state=random_state)
    else:
        return Pipeline(steps=[("preprocessor", preprocessor), ("model", estimator)])
    return ImbPipeline(
        steps=[("preprocessor", preprocessor), ("resampler", resampler), ("model", estimator)]
    )


def infer_feature_types(data: pd.DataFrame, features: list[str]) -> tuple[list[str], list[str]]:
    """Separate selected predictors into numeric and categorical lists."""
    missing = [feature for feature in features if feature not in data.columns]
    if missing:
        raise ValueError(f"Fitur tidak ditemukan: {', '.join(missing)}")
    numerical = [feature for feature in features if pd.api.types.is_numeric_dtype(data[feature])]
    categorical = [feature for feature in features if feature not in numerical]
    return numerical, categorical


def _make_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:  # Compatibility with scikit-learn < 1.2.
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def build_preprocessor(
    numerical_features: list[str],
    categorical_features: list[str],
    scaler_name: str,
) -> ColumnTransformer:
    """Create the fitted-only-on-training preprocessing graph."""
    scaler_lookup: dict[str, Any] = {
        "StandardScaler": StandardScaler(),
        "MinMaxScaler": MinMaxScaler(),
        "RobustScaler": RobustScaler(),
        "None": "passthrough",
    }
    if scaler_name not in scaler_lookup:
        raise ValueError(f"Scaler tidak dikenal: {scaler_name}")

    transformers: list[tuple[str, Pipeline, list[str]]] = []
    if numerical_features:
        numerical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", scaler_lookup[scaler_name]),
            ]
        )
        transformers.append(("numeric", numerical_pipeline, numerical_features))

    if categorical_features:
        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", _make_encoder()),
            ]
        )
        transformers.append(("categorical", categorical_pipeline, categorical_features))

    if not transformers:
        raise ValueError("Pilih minimal satu fitur untuk preprocessing.")

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=0.0,
        verbose_feature_names_out=True,
    )


def build_estimator(
    model_name: str, random_state: int, class_weight: str | None = None
) -> Any:
    """Return a reproducible classifier for the requested display name.

    ``class_weight="balanced"`` is applied to models that support it (Logistic
    Regression, Decision Tree, Random Forest). KNN and Gradient Boosting ignore it.
    """
    estimators = {
        "Logistic Regression": LogisticRegression(
            max_iter=2_000,
            random_state=random_state,
            class_weight=class_weight,
        ),
        "Decision Tree": DecisionTreeClassifier(
            random_state=random_state,
            min_samples_leaf=2,
            class_weight=class_weight,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            random_state=random_state,
            n_jobs=-1,
            min_samples_leaf=1,
            class_weight=class_weight,
        ),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=7),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.08,
            random_state=random_state,
        ),
    }
    if model_name not in estimators:
        raise ValueError(f"Model tidak dikenal: {model_name}")
    return estimators[model_name]


def _friendly_feature_name(name: str) -> str:
    name = name.replace("numeric__", "").replace("categorical__", "")
    if "_" in name:
        prefix, value = name.split("_", 1)
        if prefix in {"Organization", "content", "Modules/Courses", "Schedule", "Instructor"}:
            return f"{prefix}: {value}"
    return name


def extract_feature_importance(fitted_pipeline: Pipeline) -> pd.DataFrame | None:
    """Extract native tree importance or mean absolute multiclass coefficients."""
    preprocessor = fitted_pipeline.named_steps["preprocessor"]
    estimator = fitted_pipeline.named_steps["model"]
    feature_names = preprocessor.get_feature_names_out()

    if hasattr(estimator, "feature_importances_"):
        values = np.asarray(estimator.feature_importances_)
        method = "Native feature importance"
    elif hasattr(estimator, "coef_"):
        coefficients = np.asarray(estimator.coef_)
        values = np.abs(coefficients).mean(axis=0) if coefficients.ndim == 2 else np.abs(coefficients)
        method = "Mean absolute coefficient"
    else:
        return None

    if len(feature_names) != len(values):
        return None
    importance = pd.DataFrame(
        {
            "Feature": [_friendly_feature_name(str(name)) for name in feature_names],
            "Importance": values.astype(float),
            "Method": method,
        }
    )
    return importance.sort_values("Importance", ascending=False).reset_index(drop=True)


def _safe_cv_folds(y_train: pd.Series, requested_folds: int) -> int:
    smallest_class = int(y_train.value_counts().min())
    folds = min(int(requested_folds), smallest_class)
    if folds < 2:
        raise ValueError("Setiap kelas pada data training harus memiliki minimal 2 baris untuk cross-validation.")
    return folds


def run_experiments(
    data: pd.DataFrame,
    target_column: str,
    features: list[str],
    model_names: list[str],
    scaler_name: str = "StandardScaler",
    test_size: float = 0.2,
    cv_folds: int = 5,
    random_state: int = 42,
    progress_callback: Callable[[int, int, str], None] | None = None,
    imbalance_strategy: str = "None",
) -> dict[str, Any]:
    """Fit and compare multiple multiclass classifiers using a holdout test set."""
    if target_column not in data.columns:
        raise ValueError(f"Kolom target '{target_column}' tidak tersedia.")
    if not features:
        raise ValueError("Pilih minimal satu fitur predictor.")
    if not model_names:
        raise ValueError("Pilih minimal satu model.")
    if not 0.0 < float(test_size) < 1.0:
        raise ValueError("Test size harus berada di antara 0 dan 1.")
    if imbalance_strategy not in IMBALANCE_STRATEGIES:
        raise ValueError(f"Imbalance strategy tidak dikenal: {imbalance_strategy}")

    experiment_data = data.loc[data[target_column].notna(), features + [target_column]].copy()
    X = experiment_data[features].copy()
    y = experiment_data[target_column].astype(str)
    if y.nunique() < 2:
        raise ValueError("Target membutuhkan minimal dua kelas.")

    numerical_features, categorical_features = infer_feature_types(experiment_data, features)
    # sklearn imputers expect NumPy-style missing markers in object columns.
    # This conversion is deterministic and occurs before splitting; no statistic is learned here.
    for feature in categorical_features:
        X[feature] = X[feature].astype(object).where(X[feature].notna(), np.nan)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=float(test_size),
        random_state=int(random_state),
        stratify=y,
    )
    folds_used = _safe_cv_folds(y_train, int(cv_folds))
    cv = StratifiedKFold(
        n_splits=folds_used,
        shuffle=True,
        random_state=int(random_state),
    )
    base_preprocessor = build_preprocessor(
        numerical_features, categorical_features, scaler_name
    )

    metrics_rows: list[dict[str, Any]] = []
    model_results: dict[str, dict[str, Any]] = {}
    errors: dict[str, str] = {}

    for index, model_name in enumerate(model_names, start=1):
        if progress_callback:
            progress_callback(index - 1, len(model_names), model_name)
        try:
            pipeline = build_model_pipeline(
                clone(base_preprocessor), model_name, int(random_state), imbalance_strategy
            )
            started = perf_counter()
            pipeline.fit(X_train, y_train)
            predictions = pipeline.predict(X_test)
            cv_scores = cross_val_score(
                pipeline,
                X_train,
                y_train,
                cv=cv,
                scoring="f1_macro",
                n_jobs=1,
                error_score="raise",
            )
            elapsed = perf_counter() - started

            estimator_classes = list(pipeline.named_steps["model"].classes_)
            report = pd.DataFrame(
                classification_report(
                    y_test,
                    predictions,
                    labels=estimator_classes,
                    output_dict=True,
                    zero_division=0,
                )
            ).T
            report.index.name = "Class / aggregate"

            metrics = {
                "Model": model_name,
                "Imbalance handling": effective_imbalance_strategy(model_name, imbalance_strategy),
                "Accuracy": accuracy_score(y_test, predictions),
                "Precision Macro": precision_score(
                    y_test, predictions, average="macro", zero_division=0
                ),
                "Recall Macro": recall_score(
                    y_test, predictions, average="macro", zero_division=0
                ),
                "F1 Macro": f1_score(
                    y_test, predictions, average="macro", zero_division=0
                ),
                "CV Mean": float(np.mean(cv_scores)),
                "CV Std": float(np.std(cv_scores)),
                "Fit + CV (seconds)": elapsed,
            }
            metrics_rows.append(metrics)
            model_results[model_name] = {
                "pipeline": pipeline,
                "predictions": predictions,
                "y_test": y_test.copy(),
                "labels": estimator_classes,
                "confusion_matrix": confusion_matrix(
                    y_test, predictions, labels=estimator_classes
                ),
                "classification_report": report,
                "feature_importance": extract_feature_importance(pipeline),
                "cv_scores": cv_scores,
            }
        except Exception as exc:  # Preserve successful model results in the UI.
            errors[model_name] = f"{type(exc).__name__}: {exc}"

    if progress_callback:
        progress_callback(len(model_names), len(model_names), "Selesai")
    if not metrics_rows:
        detail = "; ".join(f"{name}: {message}" for name, message in errors.items())
        raise RuntimeError(f"Semua model gagal dijalankan. {detail}")

    metrics_frame = (
        pd.DataFrame(metrics_rows)
        .sort_values(["F1 Macro", "CV Mean"], ascending=False)
        .reset_index(drop=True)
    )
    best_model_name = str(metrics_frame.loc[0, "Model"])
    return {
        "metrics": metrics_frame,
        "models": model_results,
        "errors": errors,
        "best_model": best_model_name,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "cv_folds_used": folds_used,
        "numerical_features": numerical_features,
        "categorical_features": categorical_features,
        "class_counts_train": y_train.value_counts().to_dict(),
        "configuration": {
            "features": features,
            "model_names": model_names,
            "scaler_name": scaler_name,
            "test_size": float(test_size),
            "cv_folds": int(cv_folds),
            "random_state": int(random_state),
            "imbalance_strategy": imbalance_strategy,
        },
    }
