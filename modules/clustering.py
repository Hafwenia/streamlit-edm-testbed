"""K-Means clustering utilities for course segmentation (unsupervised)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


DEFAULT_CLUSTER_FEATURES = [
    "enrolled",
    "rating",
    "num_reviews",
    "content_count",
    "schedule_total_hours",
    "weekly_effort_hours",
]
# Heavy-tailed count/duration features are log-transformed before scaling.
LOG_FEATURES = {"enrolled", "num_reviews", "schedule_total_hours", "schedule_weeks"}
SILHOUETTE_SAMPLE = 4_000


def available_cluster_features(data: pd.DataFrame, exclude: set[str] | None = None) -> list[str]:
    """Numeric columns usable for clustering (excludes index-like and excluded columns)."""
    exclude = exclude or set()
    return [
        column
        for column in data.select_dtypes(include=["number"]).columns
        if not str(column).lower().startswith("unnamed:")
        and column not in exclude
        and data[column].notna().any()
        and data[column].nunique(dropna=True) > 1
    ]


def build_matrix(data: pd.DataFrame, features: list[str]) -> np.ndarray:
    """Log-transform skewed features, impute with the median, then standardize."""
    if not features:
        raise ValueError("Pilih minimal satu fitur untuk clustering.")
    matrix = data[features].astype(float).copy()
    for feature in features:
        if feature in LOG_FEATURES:
            matrix[feature] = np.log1p(matrix[feature].clip(lower=0))
    imputed = SimpleImputer(strategy="median").fit_transform(matrix)
    return StandardScaler().fit_transform(imputed)


def evaluate_k(
    data: pd.DataFrame, features: list[str], k_min: int, k_max: int, random_state: int
) -> pd.DataFrame:
    """Inertia and silhouette score for each candidate number of clusters."""
    matrix = build_matrix(data, features)
    if len(matrix) <= k_max:
        raise ValueError("Jumlah baris harus lebih besar dari jumlah klaster maksimum.")
    rows = []
    for k in range(k_min, k_max + 1):
        model = KMeans(n_clusters=k, n_init=10, random_state=random_state).fit(matrix)
        silhouette = silhouette_score(
            matrix,
            model.labels_,
            sample_size=min(SILHOUETTE_SAMPLE, len(matrix) - 1),
            random_state=random_state,
        )
        rows.append({"k": k, "Inertia": float(model.inertia_), "Silhouette": float(silhouette)})
    return pd.DataFrame(rows)


@dataclass
class ClusterResult:
    labels: np.ndarray
    profile: pd.DataFrame  # median of each feature plus cluster size
    projection: pd.DataFrame  # 2-D PCA coordinates with cluster label
    explained_variance: float
    silhouette: float


def fit_clusters(
    data: pd.DataFrame, features: list[str], k: int, random_state: int
) -> ClusterResult:
    matrix = build_matrix(data, features)
    if len(matrix) <= k:
        raise ValueError("Jumlah baris harus lebih besar dari jumlah klaster.")
    model = KMeans(n_clusters=k, n_init=10, random_state=random_state).fit(matrix)
    labels = model.labels_

    profile = data[features].groupby(labels).median().round(2)
    profile.insert(0, "Courses", pd.Series(labels).value_counts().sort_index())
    profile.index.name = "Cluster"

    pca = PCA(n_components=2, random_state=random_state)
    coordinates = pca.fit_transform(matrix)
    projection = pd.DataFrame(coordinates, columns=["PC1", "PC2"], index=data.index)
    projection["Cluster"] = labels.astype(str)

    silhouette = silhouette_score(
        matrix,
        labels,
        sample_size=min(SILHOUETTE_SAMPLE, len(matrix) - 1),
        random_state=random_state,
    )
    return ClusterResult(
        labels=labels,
        profile=profile,
        projection=projection,
        explained_variance=float(pca.explained_variance_ratio_.sum()),
        silhouette=float(silhouette),
    )
