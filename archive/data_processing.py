"""Dataset validation, cleaning, and feature engineering utilities."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


TARGET_COLUMN = "Level"

DEFAULT_FEATURES = [
    "enrolled",
    "rating",
    "num_reviews",
    "Satisfaction Rate",
    "content_count",
    "schedule_total_hours",
    "schedule_weeks",
    "weekly_effort_hours",
    "Organization",
    "content_type",
]

MISSING_MARKERS = {
    "",
    "nan",
    "none",
    "null",
    "n/a",
    "na",
    "not available",
    "unknown",
}


def _clean_text(series: pd.Series) -> pd.Series:
    """Trim text and convert common placeholder strings to pandas missing values."""
    cleaned = series.astype("string").str.strip()
    return cleaned.mask(cleaned.str.lower().isin(MISSING_MARKERS), pd.NA)


def _parse_numeric(series: pd.Series) -> pd.Series:
    """Parse numbers stored with thousands separators or percent signs."""
    cleaned = _clean_text(series).str.replace(",", "", regex=False)
    cleaned = cleaned.str.replace("%", "", regex=False)
    return pd.to_numeric(cleaned, errors="coerce")


def _parse_schedule(series: pd.Series) -> pd.DataFrame:
    """Convert Coursera schedule text into estimated numeric effort fields."""
    text = _clean_text(series).str.lower()

    direct_hours = pd.to_numeric(
        text.str.extract(r"^(\d+(?:\.\d+)?)\s+hours?\s+to\s+complete", expand=False),
        errors="coerce",
    )
    weeks = pd.to_numeric(
        text.str.extract(r"\((\d+(?:\.\d+)?)\s+weeks?", expand=False),
        errors="coerce",
    )
    months = pd.to_numeric(
        text.str.extract(r"^(\d+(?:\.\d+)?)\s+months?", expand=False),
        errors="coerce",
    )
    weekly_effort = pd.to_numeric(
        text.str.extract(r"at\s+(\d+(?:\.\d+)?)\s+hours?\s+a\s+week", expand=False),
        errors="coerce",
    )

    estimated_weeks = weeks.fillna(months * 4.0)
    estimated_hours = direct_hours.fillna(estimated_weeks * weekly_effort)

    return pd.DataFrame(
        {
            "schedule_total_hours": estimated_hours,
            "schedule_weeks": estimated_weeks,
            "weekly_effort_hours": weekly_effort,
        },
        index=series.index,
    )


def _parse_content_structure(series: pd.Series) -> pd.DataFrame:
    """Extract count and offering type from the Modules/Courses column."""
    text = _clean_text(series).str.lower()
    count = pd.to_numeric(text.str.extract(r"(\d+)", expand=False), errors="coerce")
    content_type = pd.Series(pd.NA, index=series.index, dtype="string")
    content_type = content_type.mask(text.str.contains("module", na=False), "Module")
    content_type = content_type.mask(
        text.str.contains("course series", na=False), "Course series"
    )
    return pd.DataFrame(
        {"content_count": count, "content_type": content_type}, index=series.index
    )


def _duplicate_subset(columns: list[str]) -> list[str]:
    """Ignore exported index columns when identifying semantic duplicates."""
    usable = [column for column in columns if not column.lower().startswith("unnamed:")]
    return usable or columns


def normalize_column_names(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Trim column labels and make duplicates unique without changing row values."""
    data = raw_df.copy()
    normalized: list[str] = []
    seen: dict[str, int] = {}
    for position, column in enumerate(data.columns, start=1):
        base = str(column).strip() or f"column_{position}"
        count = seen.get(base, 0)
        seen[base] = count + 1
        normalized.append(base if count == 0 else f"{base}.{count}")
    data.columns = normalized
    return data


def suggest_target_column(columns: list[str]) -> str:
    """Choose Level, then target, otherwise the conventional final column."""
    if not columns:
        raise ValueError("Dataset tidak memiliki kolom.")
    for preferred in ("level", "target"):
        for column in columns:
            if str(column).strip().lower() == preferred:
                return column
    return columns[-1]


def detect_problem_type(target: pd.Series) -> str:
    """Infer classification for labels/discrete numerics and regression otherwise."""
    non_missing = target.dropna()
    if non_missing.empty:
        return "Classification"
    if (
        pd.api.types.is_bool_dtype(non_missing)
        or isinstance(non_missing.dtype, pd.CategoricalDtype)
        or not pd.api.types.is_numeric_dtype(non_missing)
    ):
        return "Classification"

    unique_count = int(non_missing.nunique())
    sample_count = int(len(non_missing))
    discrete_limit = min(20, max(10, int(np.sqrt(sample_count))))
    if unique_count <= discrete_limit and unique_count / sample_count <= 0.20:
        return "Classification"
    return "Regression"


def _coerce_generic_numeric_columns(
    data: pd.DataFrame, protected_columns: set[str]
) -> tuple[pd.DataFrame, list[str], dict[str, int]]:
    """Convert strongly numeric-looking text columns while leaving labels intact."""
    converted: list[str] = []
    invalid_counts: dict[str, int] = {}
    for column in data.columns:
        if column in protected_columns or pd.api.types.is_numeric_dtype(data[column]):
            continue
        cleaned_text = _clean_text(data[column])
        non_missing = int(cleaned_text.notna().sum())
        if non_missing == 0:
            data[column] = cleaned_text
            continue
        parsed = _parse_numeric(data[column])
        valid = int(parsed.notna().sum())
        if valid >= 3 and valid / non_missing >= 0.90:
            data[column] = parsed
            converted.append(column)
            invalid_counts[column] = non_missing - valid
        else:
            data[column] = cleaned_text
    return data, converted, invalid_counts


def clean_dataset(
    raw_df: pd.DataFrame,
    target_column: str,
    remove_duplicates: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean a generic dataset and apply Coursera rules only when columns exist.

    Deterministic parsing and feature extraction happen here. Imputation, encoding,
    and scaling are intentionally deferred to the scikit-learn Pipeline.
    """
    if not isinstance(raw_df, pd.DataFrame) or raw_df.empty:
        raise ValueError("Dataset kosong atau tidak dapat dibaca.")

    data = normalize_column_names(raw_df)
    if target_column not in data.columns:
        raise ValueError(f"Kolom target '{target_column}' tidak ditemukan pada dataset.")

    duplicate_subset = _duplicate_subset(list(data.columns))
    duplicate_mask = data.duplicated(subset=duplicate_subset, keep="first")
    duplicate_count = int(duplicate_mask.sum())
    if remove_duplicates:
        data = data.loc[~duplicate_mask].copy()

    invalid_counts: dict[str, int] = {}
    numeric_rules = {
        "enrolled": (0.0, None),
        "rating": (0.0, 5.0),
        "num_reviews": (0.0, None),
        "Satisfaction Rate": (0.0, 100.0),
    }

    for column, (minimum, maximum) in numeric_rules.items():
        if column not in data.columns:
            continue
        original_non_missing = _clean_text(data[column]).notna()
        parsed = _parse_numeric(data[column])
        invalid = original_non_missing & parsed.isna()
        if minimum is not None:
            invalid |= parsed.lt(minimum).fillna(False)
        if maximum is not None:
            invalid |= parsed.gt(maximum).fillna(False)
        invalid_counts[column] = int(invalid.sum())
        data[column] = parsed.mask(invalid)

    if "Modules/Courses" in data.columns:
        engineered = _parse_content_structure(data["Modules/Courses"])
        for column in engineered.columns:
            data[column] = engineered[column]

    if "Schedule" in data.columns:
        engineered = _parse_schedule(data["Schedule"])
        for column in engineered.columns:
            data[column] = engineered[column]

    protected_text = {"Modules/Courses", "Schedule"}
    data, converted_columns, generic_invalid = _coerce_generic_numeric_columns(
        data, protected_text
    )
    for column, count in generic_invalid.items():
        invalid_counts.setdefault(column, count)

    for column in data.select_dtypes(include=["number"]).columns:
        data[column] = data[column].replace([np.inf, -np.inf], np.nan)

    if target_column.lower() == "level" and not pd.api.types.is_numeric_dtype(
        data[target_column]
    ):
        target = _clean_text(data[target_column])
        normalized_target = target.str.lower().map(
            {
                "beginner level": "Beginner level",
                "intermediate level": "Intermediate level",
                "advanced level": "Advanced level",
            }
        )
        data[target_column] = normalized_target.fillna(target)

    missing_target_rows = int(data[target_column].isna().sum())
    modeling_data = data.loc[data[target_column].notna()].reset_index(drop=True)

    report: dict[str, Any] = {
        "input_rows": int(len(raw_df)),
        "input_columns": int(raw_df.shape[1]),
        "duplicate_rows": duplicate_count,
        "duplicates_removed": duplicate_count if remove_duplicates else 0,
        "invalid_counts": invalid_counts,
        "missing_target_rows": missing_target_rows,
        "modeling_rows": int(len(modeling_data)),
        "modeling_columns": int(modeling_data.shape[1]),
        "missing_cells_after_cleaning": int(modeling_data.isna().sum().sum()),
        "target_column": target_column,
        "numeric_like_columns_converted": converted_columns,
    }
    return modeling_data, report


def clean_coursera_data(
    raw_df: pd.DataFrame,
    remove_duplicates: bool = True,
    target_column: str = TARGET_COLUMN,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Backward-compatible wrapper around the generic cleaner."""
    return clean_dataset(raw_df, target_column, remove_duplicates)


def get_feature_options(data: pd.DataFrame, target_column: str = TARGET_COLUMN) -> list[str]:
    """Return every available predictor, ordered with curated features first."""
    preferred = [
        *DEFAULT_FEATURES,
        "Modules/Courses",
        "Schedule",
        "Instructor",
    ]
    ordered = preferred + [column for column in data.columns if column not in preferred]
    return list(
        dict.fromkeys(
            column
            for column in ordered
            if column in data.columns and column != target_column
        )
    )


def get_default_features(data: pd.DataFrame, target_column: str) -> list[str]:
    """Preserve Coursera defaults and choose practical tabular defaults elsewhere."""
    options = get_feature_options(data, target_column)
    if target_column.lower() == "level" and "enrolled" in data.columns:
        defaults = [feature for feature in DEFAULT_FEATURES if feature in options]
        if defaults:
            return defaults

    defaults: list[str] = []
    row_count = max(len(data), 1)
    for feature in options:
        series = data[feature]
        unique_count = int(series.nunique(dropna=True))
        lower_name = feature.lower().strip()
        if unique_count <= 1:
            continue
        if lower_name.startswith("unnamed:") or lower_name in {"id", "index"}:
            continue
        if lower_name.endswith("_id") or lower_name.endswith(" id"):
            continue
        if pd.api.types.is_numeric_dtype(series):
            defaults.append(feature)
            continue
        cardinality_ratio = unique_count / row_count
        if unique_count <= 50 and cardinality_ratio <= 0.50:
            defaults.append(feature)

    if not defaults:
        defaults = [feature for feature in options if data[feature].nunique(dropna=True) > 1][:1]
    return defaults


def column_profile(raw_df: pd.DataFrame, cleaned_df: pd.DataFrame) -> pd.DataFrame:
    """Build a compact schema and data-quality profile for original columns."""
    rows: list[dict[str, Any]] = []
    for original_column in raw_df.columns:
        column = str(original_column).strip()
        raw_series = raw_df[original_column]
        cleaned_missing = (
            int(cleaned_df[column].isna().sum()) if column in cleaned_df.columns else None
        )
        non_missing = raw_series.dropna()
        example = str(non_missing.iloc[0])[:80] if not non_missing.empty else "—"
        rows.append(
            {
                "Column": column,
                "Source dtype": str(raw_series.dtype),
                "Missing (source)": int(raw_series.isna().sum()),
                "Missing (cleaned modeling data)": cleaned_missing,
                "Unique": int(raw_series.nunique(dropna=True)),
                "Example": example,
            }
        )
    return pd.DataFrame(rows)


def detect_class_imbalance(target: pd.Series, ratio_threshold: float = 1.5) -> dict[str, Any]:
    """Describe class imbalance using majority/minority count ratio."""
    counts = target.value_counts()
    if len(counts) < 2 or int(counts.min()) == 0:
        ratio = float("inf")
    else:
        ratio = float(counts.max() / counts.min())
    return {
        "is_imbalanced": bool(ratio >= ratio_threshold),
        "ratio": ratio,
        "counts": counts.to_dict(),
        "minority_class": str(counts.idxmin()) if not counts.empty else None,
        "majority_class": str(counts.idxmax()) if not counts.empty else None,
    }
