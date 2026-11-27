"""Leakage-safe classification and regression experiment utilities."""

from __future__ import annotations

from collections.abc import Callable
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import (
    KFold,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, RobustScaler, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor


CLASSIFICATION_MODEL_NAMES = [
    "Logistic Regression",
    "Decision Tree",
    "Random Forest",
    "K-Nearest Neighbors",
    "Gradient Boosting",
]

REGRESSION_MODEL_NAMES = [
    "Linear Regression",
    "Decision Tree Regressor",
    "Random Forest Regressor",
    "K-Nearest Neighbors Regressor",
    "Gradient Boosting Regressor",
]

# Backward compatibility for imports created by the original Coursera-only app.
MODEL_NAMES = CLASSIFICATION_MODEL_NAMES


def get_model_names(problem_type: str) -> list[str]:
    if problem_type == "Classification":
        return CLASSIFICATION_MODEL_NAMES
    if problem_type == "Regression":
        return REGRESSION_MODEL_NAMES
    raise ValueError(f"Problem type tidak dikenal: {problem_type}")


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
    """Create preprocessing fitted only inside the model Pipeline."""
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
        transformers.append(
            (
                "numeric",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", scaler_lookup[scaler_name]),
                    ]
                ),
                numerical_features,
            )
        )
    if categorical_features:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", _make_encoder()),
                    ]
                ),
                categorical_features,
            )
        )
    if not transformers:
        raise ValueError("Pilih minimal satu fitur untuk preprocessing.")

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=0.0,
        verbose_feature_names_out=True,
    )


def build_estimator(model_name: str, random_state: int, problem_type: str) -> Any:
    """Return the requested classifier or regressor."""
    classification_estimators = {
        "Logistic Regression": LogisticRegression(
            max_iter=2_000,
            random_state=random_state,
        ),
        "Decision Tree": DecisionTreeClassifier(
            random_state=random_state,
            min_samples_leaf=2,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            random_state=random_state,
            n_jobs=-1,
        ),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=7),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.08,
            random_state=random_state,
        ),
    }
    regression_estimators = {
        "Linear Regression": LinearRegression(),
        "Decision Tree Regressor": DecisionTreeRegressor(
            random_state=random_state,
            min_samples_leaf=2,
        ),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=200,
            random_state=random_state,
            n_jobs=-1,
        ),
        "K-Nearest Neighbors Regressor": KNeighborsRegressor(n_neighbors=7),
        "Gradient Boosting Regressor": GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.08,
            random_state=random_state,
        ),
    }
    estimators = (
        classification_estimators if problem_type == "Classification" else regression_estimators
    )
    if model_name not in estimators:
        raise ValueError(f"Model '{model_name}' tidak sesuai untuk {problem_type}.")
    return estimators[model_name]


def extract_feature_importance(fitted_pipeline: Pipeline) -> pd.DataFrame | None:
    """Extract native importance or mean absolute linear coefficients."""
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
            "Feature": [
                str(name).replace("numeric__", "").replace("categorical__", "")
                for name in feature_names
            ],
            "Importance": values.astype(float),
            "Method": method,
        }
    )
    return importance.sort_values("Importance", ascending=False).reset_index(drop=True)


def _safe_classification_folds(y_train: pd.Series, requested_folds: int) -> int:
    smallest_class = int(y_train.value_counts().min())
    folds = min(int(requested_folds), smallest_class)
    if folds < 2:
        raise ValueError(
            "Setiap kelas pada data training harus memiliki minimal 2 baris untuk cross-validation."
        )
    return folds


def _safe_regression_folds(y_train: pd.Series, requested_folds: int) -> int:
    folds = min(int(requested_folds), int(len(y_train)))
    if folds < 2:
        raise ValueError("Data training membutuhkan minimal 2 baris untuk cross-validation.")
    return folds


def _prepare_experiment_data(
    data: pd.DataFrame,
    target_column: str,
    features: list[str],
    problem_type: str,
) -> tuple[pd.DataFrame, pd.Series, list[str], list[str]]:
    experiment_data = data[features + [target_column]].copy()
    if problem_type == "Regression":
        numeric_target = pd.to_numeric(experiment_data[target_column], errors="coerce")
        valid_target = numeric_target.notna() & np.isfinite(numeric_target)
        experiment_data = experiment_data.loc[valid_target].copy()
        experiment_data[target_column] = numeric_target.loc[valid_target].astype(float)
    else:
        experiment_data = experiment_data.loc[experiment_data[target_column].notna()].copy()

    if experiment_data.empty:
        raise ValueError("Tidak ada row dengan target valid untuk modeling.")
    numerical_features, categorical_features = infer_feature_types(experiment_data, features)
    X = experiment_data[features].copy()
    for feature in categorical_features:
        X[feature] = X[feature].astype(object).where(X[feature].notna(), np.nan)

    if problem_type == "Classification":
        y = experiment_data[target_column].astype(str)
        if y.nunique() < 2:
            raise ValueError("Classification membutuhkan minimal dua kelas target.")
    else:
        y = experiment_data[target_column].astype(float)
        if len(y) < 3:
            raise ValueError("Regression membutuhkan minimal tiga row dengan target numerik.")
    return X, y, numerical_features, categorical_features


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
    problem_type: str = "Classification",
) -> dict[str, Any]:
    """Fit and compare classification or regression pipelines on a holdout split."""
    if problem_type not in {"Classification", "Regression"}:
        raise ValueError("Problem type harus Classification atau Regression.")
    if target_column not in data.columns:
        raise ValueError(f"Kolom target '{target_column}' tidak tersedia.")
    if not features:
        raise ValueError("Pilih minimal satu fitur predictor.")
    if target_column in features:
        raise ValueError("Target column tidak boleh digunakan sebagai predictor.")
    if not model_names:
        raise ValueError("Pilih minimal satu model.")
    if not 0.0 < float(test_size) < 1.0:
        raise ValueError("Test size harus berada di antara 0 dan 1.")

    X, y, numerical_features, categorical_features = _prepare_experiment_data(
        data, target_column, features, problem_type
    )

    if problem_type == "Classification":
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=float(test_size),
            random_state=int(random_state),
            stratify=y,
        )
        folds_used = _safe_classification_folds(y_train, int(cv_folds))
        cv = StratifiedKFold(
            n_splits=folds_used,
            shuffle=True,
            random_state=int(random_state),
        )
        scoring = "f1_macro"
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=float(test_size),
            random_state=int(random_state),
        )
        folds_used = _safe_regression_folds(y_train, int(cv_folds))
        cv = KFold(
            n_splits=folds_used,
            shuffle=True,
            random_state=int(random_state),
        )
        scoring = "neg_root_mean_squared_error"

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
            pipeline = Pipeline(
                steps=[
                    ("preprocessor", clone(base_preprocessor)),
                    ("model", build_estimator(model_name, int(random_state), problem_type)),
                ]
            )
            started = perf_counter()
            pipeline.fit(X_train, y_train)
            predictions = pipeline.predict(X_test)
            raw_cv_scores = cross_val_score(
                pipeline,
                X_train,
                y_train,
                cv=cv,
                scoring=scoring,
                n_jobs=1,
                error_score="raise",
            )
            elapsed = perf_counter() - started

            common_result: dict[str, Any] = {
                "pipeline": pipeline,
                "predictions": predictions,
                "y_test": y_test.copy(),
                "feature_importance": extract_feature_importance(pipeline),
            }
            if problem_type == "Classification":
                cv_scores = raw_cv_scores
                labels = list(pipeline.named_steps["model"].classes_)
                report = pd.DataFrame(
                    classification_report(
                        y_test,
                        predictions,
                        labels=labels,
                        output_dict=True,
                        zero_division=0,
                    )
                ).T
                report.index.name = "Class / aggregate"
                metrics = {
                    "Model": model_name,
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
                common_result.update(
                    {
                        "labels": labels,
                        "confusion_matrix": confusion_matrix(
                            y_test, predictions, labels=labels
                        ),
                        "classification_report": report,
                        "cv_scores": cv_scores,
                    }
                )
            else:
                cv_scores = -raw_cv_scores
                rmse = float(np.sqrt(mean_squared_error(y_test, predictions)))
                metrics = {
                    "Model": model_name,
                    "MAE": mean_absolute_error(y_test, predictions),
                    "RMSE": rmse,
                    "R²": r2_score(y_test, predictions),
                    "CV Mean": float(np.mean(cv_scores)),
                    "CV Std": float(np.std(cv_scores)),
                    "Fit + CV (seconds)": elapsed,
                }
                common_result.update(
                    {
                        "cv_scores": cv_scores,
                        "prediction_frame": pd.DataFrame(
                            {
                                "Actual": np.asarray(y_test),
                                "Predicted": predictions,
                                "Residual": np.asarray(y_test) - predictions,
                            }
                        ),
                    }
                )

            metrics_rows.append(metrics)
            model_results[model_name] = common_result
        except Exception as exc:  # Preserve other successful models in the UI.
            errors[model_name] = f"{type(exc).__name__}: {exc}"

    if progress_callback:
        progress_callback(len(model_names), len(model_names), "Selesai")
    if not metrics_rows:
        detail = "; ".join(f"{name}: {message}" for name, message in errors.items())
        raise RuntimeError(f"Semua model gagal dijalankan. {detail}")

    metrics_frame = pd.DataFrame(metrics_rows)
    if problem_type == "Classification":
        metrics_frame = metrics_frame.sort_values(
            ["F1 Macro", "CV Mean"], ascending=False
        )
        primary_metric = "F1 Macro"
    else:
        metrics_frame = metrics_frame.sort_values(["RMSE", "R²"], ascending=[True, False])
        primary_metric = "RMSE"
    metrics_frame = metrics_frame.reset_index(drop=True)

    return {
        "metrics": metrics_frame,
        "models": model_results,
        "errors": errors,
        "best_model": str(metrics_frame.loc[0, "Model"]),
        "problem_type": problem_type,
        "primary_metric": primary_metric,
        "cv_metric": "F1 Macro" if problem_type == "Classification" else "RMSE",
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "cv_folds_used": folds_used,
        "numerical_features": numerical_features,
        "categorical_features": categorical_features,
        "class_counts_train": (
            y_train.value_counts().to_dict() if problem_type == "Classification" else None
        ),
        "configuration": {
            "target_column": target_column,
            "features": features,
            "model_names": model_names,
            "problem_type": problem_type,
            "scaler_name": scaler_name,
            "test_size": float(test_size),
            "cv_folds": int(cv_folds),
            "random_state": int(random_state),
        },
    }
