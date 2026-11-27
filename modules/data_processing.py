"""Dataset validation, cleaning, and feature engineering utilities."""

from __future__ import annotations

from typing import Any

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

NON_PREDICTOR_COLUMNS = {
    "Unnamed: 0",
    "title",
    "Description",
    "Skills",
    "URL",
    TARGET_COLUMN,
}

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


def clean_coursera_data(
    raw_df: pd.DataFrame, remove_duplicates: bool = True
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean the Coursera dataset without fitting any learned preprocessing step.

    Deterministic parsing and feature extraction happen here. Imputation, encoding,
    and scaling are intentionally deferred to the scikit-learn Pipeline.
    """
    if not isinstance(raw_df, pd.DataFrame) or raw_df.empty:
        raise ValueError("Dataset kosong atau tidak dapat dibaca.")

    data = raw_df.copy()
    data.columns = [str(column).strip() for column in data.columns]
    if TARGET_COLUMN not in data.columns:
        raise ValueError("Kolom target 'Level' tidak ditemukan pada dataset.")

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
        data = pd.concat([data, _parse_content_structure(data["Modules/Courses"])], axis=1)

    if "Schedule" in data.columns:
        data = pd.concat([data, _parse_schedule(data["Schedule"])], axis=1)

    for column in ["Organization", "Instructor", "Schedule", "Modules/Courses"]:
        if column in data.columns:
            data[column] = _clean_text(data[column])

    target = _clean_text(data[TARGET_COLUMN])
    normalized_target = target.str.lower().map(
        {
            "beginner level": "Beginner level",
            "intermediate level": "Intermediate level",
            "advanced level": "Advanced level",
        }
    )
    data[TARGET_COLUMN] = normalized_target.fillna(target)
    missing_target_rows = int(data[TARGET_COLUMN].isna().sum())
    modeling_data = data.loc[data[TARGET_COLUMN].notna()].reset_index(drop=True)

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
    }
    return modeling_data, report


def get_feature_options(data: pd.DataFrame) -> list[str]:
    """Return supported tabular predictors in a stable, reader-friendly order."""
    preferred = [
        *DEFAULT_FEATURES,
        "Modules/Courses",
        "Schedule",
        "Instructor",
    ]
    return [
        column
        for column in preferred
        if column in data.columns and column not in NON_PREDICTOR_COLUMNS
    ]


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
