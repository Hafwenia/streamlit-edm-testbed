"""Supplementary experiments for the article (run outside the dashboard).

Usage (from the project root):
    python -m experiments.supplementary_experiments

Outputs (results/):
    baseline.csv                 DummyClassifier on the default split
    tfidf_comparison.csv         tabular vs tabular + TF-IDF text features
    repeated_cv_folds.csv        per-fold F1 Macro, RF x 4 imbalance strategies, 5x5 CV
    repeated_cv_summary.csv      mean/std and corrected paired t-test vs "None"
    ablation_satisfaction.csv    RF with vs without "Satisfaction Rate"
    importance_{none,class_weight,smote}.csv  RF feature importance per strategy
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import (
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline

from modules.data_processing import DEFAULT_FEATURES, TARGET_COLUMN, clean_coursera_data
from modules.modeling import (
    IMBALANCE_STRATEGIES,
    build_model_pipeline,
    build_preprocessor,
    infer_feature_types,
    run_experiments,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SEED = 42
LABELS = ["Advanced level", "Beginner level", "Intermediate level"]
TEXT_COLUMNS = ["Description", "Skills", "title"]


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = pd.read_csv(ROOT / "data" / "coursera_course_2024.csv")
    cleaned, _ = clean_coursera_data(raw, remove_duplicates=True)
    cleaned = cleaned.loc[cleaned[TARGET_COLUMN].notna()].copy()
    return raw, cleaned


def prepare_xy(data: pd.DataFrame, features: list[str]) -> tuple[pd.DataFrame, pd.Series, list[str], list[str]]:
    """Same conversion as run_experiments (object dtype + np.nan for categoricals)."""
    numerical, categorical = infer_feature_types(data, features)
    X = data[features].copy()
    for feature in categorical:
        X[feature] = X[feature].astype(object).where(X[feature].notna(), np.nan)
    return X, data[TARGET_COLUMN].astype(str), numerical, categorical


def split(X, y):
    return train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)


def baseline(cleaned: pd.DataFrame) -> pd.DataFrame:
    X, y, _, _ = prepare_xy(cleaned, DEFAULT_FEATURES)
    X_train, X_test, y_train, y_test = split(X, y)
    rows = []
    for strategy in ["most_frequent", "stratified"]:
        prediction = DummyClassifier(strategy=strategy, random_state=SEED).fit(X_train, y_train).predict(X_test)
        rows.append(
            {
                "Baseline": f"DummyClassifier({strategy})",
                "Accuracy": accuracy_score(y_test, prediction),
                "F1 Macro": f1_score(y_test, prediction, average="macro"),
            }
        )
    return pd.DataFrame(rows)


def tfidf_comparison(raw: pd.DataFrame, cleaned: pd.DataFrame) -> pd.DataFrame:
    data = cleaned.copy()
    for column in TEXT_COLUMNS:
        data[column] = raw.loc[data.index, column].fillna("").astype(str)
    X, y, numerical, categorical = prepare_xy(data, DEFAULT_FEATURES)
    for column in TEXT_COLUMNS:
        X[column] = data[column]
    X_train, X_test, y_train, y_test = split(X, y)

    def preprocessor(text_columns: list[str], max_features: int | None) -> ColumnTransformer:
        transformers = [("tabular", build_preprocessor(numerical, categorical, "StandardScaler"), numerical + categorical)]
        for column in text_columns:
            vectorizer = TfidfVectorizer(
                max_features=max_features,
                ngram_range=(1, 2),
                min_df=5,
                stop_words="english",
                sublinear_tf=True,
            )
            transformers.append((column, vectorizer, column))
        return ColumnTransformer(transformers)

    def logreg():
        return LogisticRegression(max_iter=2000, class_weight="balanced")

    def forest():
        return RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1, class_weight="balanced")

    configurations = [
        ("Logistic Regression", "Tabular", [], None, logreg),
        ("Logistic Regression", "+ Description (3000)", ["Description"], 3000, logreg),
        ("Logistic Regression", "+ Skills (1500)", ["Skills"], 1500, logreg),
        ("Logistic Regression", "+ Description, Skills, title (3000 each)", TEXT_COLUMNS, 3000, logreg),
        ("Random Forest", "Tabular", [], None, forest),
        ("Random Forest", "+ Description, Skills, title (500 each)", TEXT_COLUMNS, 500, forest),
    ]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows = []
    for model, features, text_columns, max_features, make in configurations:
        pipeline = Pipeline([("preprocessor", preprocessor(text_columns, max_features)), ("model", make())])
        prediction = pipeline.fit(X_train, y_train).predict(X_test)
        recall = recall_score(y_test, prediction, average=None, labels=LABELS)
        cv_scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="f1_macro")
        rows.append(
            {
                "Model (class weight)": model,
                "Features": features,
                "Accuracy": accuracy_score(y_test, prediction),
                "F1 Macro": f1_score(y_test, prediction, average="macro"),
                "CV Mean": cv_scores.mean(),
                "CV Std": cv_scores.std(),
                "Recall Advanced": recall[0],
                "Recall Beginner": recall[1],
                "Recall Intermediate": recall[2],
            }
        )
        print("  tfidf:", model, features, flush=True)
    return pd.DataFrame(rows)


def corrected_paired_ttest(diff: np.ndarray, n_train: int, n_test: int) -> tuple[float, float]:
    """Nadeau & Bengio (2003) corrected resampled t-test for repeated k-fold CV."""
    n = len(diff)
    variance = diff.var(ddof=1)
    if variance == 0:
        return float("nan"), float("nan")
    t = diff.mean() / np.sqrt((1 / n + n_test / n_train) * variance)
    p = 2 * stats.t.sf(abs(t), df=n - 1)
    return float(t), float(p)


def repeated_cv(cleaned: pd.DataFrame, n_splits: int = 5, n_repeats: int = 5) -> tuple[pd.DataFrame, pd.DataFrame]:
    X, y, numerical, categorical = prepare_xy(cleaned, DEFAULT_FEATURES)
    splitter = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=SEED)
    folds = list(splitter.split(X, y))
    rows = []
    for strategy in IMBALANCE_STRATEGIES:
        for index, (train_idx, test_idx) in enumerate(folds):
            pipeline = build_model_pipeline(
                build_preprocessor(numerical, categorical, "StandardScaler"), "Random Forest", SEED, strategy
            )
            pipeline.fit(X.iloc[train_idx], y.iloc[train_idx])
            prediction = pipeline.predict(X.iloc[test_idx])
            recall = recall_score(y.iloc[test_idx], prediction, average=None, labels=LABELS)
            rows.append(
                {
                    "Strategy": strategy,
                    "Repeat": index // n_splits + 1,
                    "Fold": index % n_splits + 1,
                    "F1 Macro": f1_score(y.iloc[test_idx], prediction, average="macro"),
                    "Recall Advanced": recall[0],
                }
            )
        print("  repeated cv:", strategy, flush=True)
    per_fold = pd.DataFrame(rows)

    n_test = len(folds[0][1])
    n_train = len(folds[0][0])
    reference = per_fold.loc[per_fold["Strategy"] == "None", "F1 Macro"].to_numpy()
    summary = []
    for strategy in IMBALANCE_STRATEGIES:
        part = per_fold.loc[per_fold["Strategy"] == strategy]
        scores = part["F1 Macro"].to_numpy()
        row = {
            "Strategy": strategy,
            "F1 Macro Mean": scores.mean(),
            "F1 Macro Std": scores.std(ddof=1),
            "Recall Advanced Mean": part["Recall Advanced"].mean(),
            "Diff vs None": scores.mean() - reference.mean(),
            "t (corrected)": np.nan,
            "p (corrected)": np.nan,
            "Folds won vs None": np.nan,
        }
        if strategy != "None":
            t, p = corrected_paired_ttest(scores - reference, n_train, n_test)
            row.update({"t (corrected)": t, "p (corrected)": p, "Folds won vs None": int((scores > reference).sum())})
        summary.append(row)
    return per_fold, pd.DataFrame(summary)


def ablation_satisfaction(cleaned: pd.DataFrame) -> pd.DataFrame:
    without = [feature for feature in DEFAULT_FEATURES if feature != "Satisfaction Rate"]
    rows = []
    for label, features in [("With Satisfaction Rate", DEFAULT_FEATURES), ("Without Satisfaction Rate", without)]:
        for strategy in IMBALANCE_STRATEGIES:
            results = run_experiments(
                data=cleaned,
                target_column=TARGET_COLUMN,
                features=features,
                model_names=["Random Forest"],
                scaler_name="StandardScaler",
                test_size=0.2,
                cv_folds=5,
                random_state=SEED,
                imbalance_strategy=strategy,
            )
            metric = results["metrics"].iloc[0]
            report = results["models"]["Random Forest"]["classification_report"]
            rows.append(
                {
                    "Feature set": label,
                    "Strategy": strategy,
                    "Accuracy": metric["Accuracy"],
                    "F1 Macro": metric["F1 Macro"],
                    "CV Mean": metric["CV Mean"],
                    "CV Std": metric["CV Std"],
                    "Recall Advanced": report.loc["Advanced level", "recall"],
                }
            )
        print("  ablation:", label, flush=True)
    return pd.DataFrame(rows)


def feature_importance(cleaned: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Random Forest impurity importance on the default split, per imbalance strategy."""
    outputs = {}
    for strategy, name in [("None", "none"), ("Class weight", "class_weight"), ("SMOTE", "smote")]:
        results = run_experiments(
            data=cleaned,
            target_column=TARGET_COLUMN,
            features=DEFAULT_FEATURES,
            model_names=["Random Forest"],
            scaler_name="StandardScaler",
            test_size=0.2,
            cv_folds=5,
            random_state=SEED,
            imbalance_strategy=strategy,
        )
        outputs[f"importance_{name}.csv"] = results["models"]["Random Forest"]["feature_importance"]
    return outputs


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    raw, cleaned = load_data()
    print(f"Rows used for modeling: {len(cleaned)}")

    outputs = {
        "baseline.csv": baseline(cleaned),
        "tfidf_comparison.csv": tfidf_comparison(raw, cleaned),
        "ablation_satisfaction.csv": ablation_satisfaction(cleaned),
        **feature_importance(cleaned),
    }
    per_fold, summary = repeated_cv(cleaned)
    outputs["repeated_cv_folds.csv"] = per_fold
    outputs["repeated_cv_summary.csv"] = summary

    for name, frame in outputs.items():
        frame.to_csv(RESULTS / name, index=False)
        if name != "repeated_cv_folds.csv" and not name.startswith("importance_"):
            print(f"\n== {name}\n{frame.round(3).to_string(index=False)}")


if __name__ == "__main__":
    main()
