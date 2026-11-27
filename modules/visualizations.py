"""Plotly chart builders used by the Streamlit interface."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


LEVEL_COLORS = {
    "Beginner level": "#0f766e",
    "Intermediate level": "#2563eb",
    "Advanced level": "#ea580c",
}
ACADEMIC_BLUE = "#1d4ed8"


def _style(figure: go.Figure, height: int = 430) -> go.Figure:
    figure.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=20, r=20, t=55, b=20),
        font=dict(family="Inter, Arial, sans-serif", color="#172033"),
        legend_title_text="",
    )
    return figure


def target_distribution(target: pd.Series) -> go.Figure:
    counts = target.value_counts().rename_axis("Level").reset_index(name="Count")
    figure = px.bar(
        counts,
        x="Level",
        y="Count",
        color="Level",
        color_discrete_map=LEVEL_COLORS,
        text="Count",
        title="Distribusi target Level",
    )
    figure.update_traces(textposition="outside")
    return _style(figure)


def numeric_histogram(data: pd.DataFrame, feature: str, target: str) -> go.Figure:
    figure = px.histogram(
        data,
        x=feature,
        color=target,
        color_discrete_map=LEVEL_COLORS,
        nbins=35,
        opacity=0.72,
        barmode="overlay",
        title=f"Histogram {feature} menurut {target}",
    )
    return _style(figure)


def numeric_boxplot(data: pd.DataFrame, feature: str, target: str) -> go.Figure:
    figure = px.box(
        data,
        x=target,
        y=feature,
        color=target,
        color_discrete_map=LEVEL_COLORS,
        points="outliers",
        title=f"Boxplot {feature} menurut {target}",
    )
    return _style(figure)


def categorical_distribution(
    data: pd.DataFrame, feature: str, target: str, top_n: int = 15
) -> go.Figure:
    working = data[[feature, target]].copy()
    working[feature] = working[feature].astype("string").fillna("Missing")
    top_categories = working[feature].value_counts().head(top_n).index
    grouped = (
        working.loc[working[feature].isin(top_categories)]
        .groupby([feature, target], observed=False)
        .size()
        .reset_index(name="Count")
    )
    figure = px.bar(
        grouped,
        x="Count",
        y=feature,
        color=target,
        color_discrete_map=LEVEL_COLORS,
        orientation="h",
        title=f"Top {top_n} kategori {feature}",
    )
    figure.update_layout(yaxis={"categoryorder": "total ascending"})
    return _style(figure, height=max(430, top_n * 31))


def correlation_heatmap(data: pd.DataFrame, numerical_features: list[str]) -> go.Figure:
    correlation = data[numerical_features].corr(numeric_only=True)
    figure = go.Figure(
        data=go.Heatmap(
            z=correlation.values,
            x=correlation.columns,
            y=correlation.index,
            colorscale="RdBu",
            zmin=-1,
            zmax=1,
            text=correlation.round(2).values,
            texttemplate="%{text}",
            hovertemplate="%{y} × %{x}: %{z:.3f}<extra></extra>",
            colorbar=dict(title="r"),
        )
    )
    figure.update_layout(title="Correlation heatmap (Pearson)")
    return _style(figure, height=520)


def confusion_matrix_figure(matrix, labels: list[str], model_name: str) -> go.Figure:
    figure = go.Figure(
        data=go.Heatmap(
            z=matrix,
            x=labels,
            y=labels,
            colorscale=[[0, "#eff6ff"], [1, ACADEMIC_BLUE]],
            text=matrix,
            texttemplate="%{text}",
            hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>",
            colorbar=dict(title="Count"),
        )
    )
    figure.update_layout(
        title=f"Confusion Matrix — {model_name}",
        xaxis_title="Predicted label",
        yaxis_title="Actual label",
    )
    return _style(figure, height=480)


def feature_importance_figure(importance: pd.DataFrame, top_n: int = 20) -> go.Figure:
    top = importance.head(top_n).sort_values("Importance", ascending=True)
    figure = px.bar(
        top,
        x="Importance",
        y="Feature",
        orientation="h",
        color="Importance",
        color_continuous_scale=["#bfdbfe", ACADEMIC_BLUE],
        title=f"Top {min(top_n, len(top))} feature importance",
    )
    figure.update_layout(coloraxis_showscale=False)
    return _style(figure, height=max(440, len(top) * 28))


def elbow_silhouette_figure(scores: pd.DataFrame) -> go.Figure:
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=scores["k"], y=scores["Inertia"], mode="lines+markers",
            name="Inertia (elbow)", line=dict(color=ACADEMIC_BLUE), yaxis="y",
        )
    )
    figure.add_trace(
        go.Scatter(
            x=scores["k"], y=scores["Silhouette"], mode="lines+markers",
            name="Silhouette", line=dict(color="#ea580c"), yaxis="y2",
        )
    )
    figure.update_layout(
        title="Memilih jumlah klaster (k)",
        xaxis=dict(title="k", dtick=1),
        yaxis=dict(title="Inertia"),
        yaxis2=dict(title="Silhouette", overlaying="y", side="right"),
        legend=dict(orientation="h", y=-0.2),
    )
    return _style(figure)


def cluster_scatter(projection: pd.DataFrame, explained_variance: float) -> go.Figure:
    figure = px.scatter(
        projection,
        x="PC1",
        y="PC2",
        color="Cluster",
        opacity=0.6,
        category_orders={"Cluster": sorted(projection["Cluster"].unique(), key=int)},
        title=f"Proyeksi PCA 2D ({explained_variance:.0%} variansi dijelaskan)",
    )
    figure.update_traces(marker=dict(size=5))
    return _style(figure)


def cluster_level_composition(composition: pd.DataFrame) -> go.Figure:
    """Stacked bars of Level share (%) per cluster; index=cluster, columns=levels."""
    long = composition.reset_index().melt(
        id_vars="Cluster", var_name="Level", value_name="Percent"
    )
    figure = px.bar(
        long,
        x="Cluster",
        y="Percent",
        color="Level",
        color_discrete_map=LEVEL_COLORS,
        text=long["Percent"].round(1).astype(str) + "%",
        title="Komposisi Level di setiap klaster",
    )
    figure.update_layout(barmode="stack", xaxis=dict(type="category"))
    return _style(figure)
