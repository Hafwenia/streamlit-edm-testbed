"""Streamlit Data Mining Testbed for Coursera course-level classification."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split

from modules.data_processing import (
    DEFAULT_FEATURES,
    TARGET_COLUMN,
    clean_coursera_data,
    column_profile,
    detect_class_imbalance,
    get_feature_options,
)
from modules.clustering import (
    DEFAULT_CLUSTER_FEATURES,
    available_cluster_features,
    evaluate_k,
    fit_clusters,
)
from modules.history import best_per_run, build_history_rows
from modules.modeling import (
    IMBALANCE_STRATEGIES,
    MODEL_NAMES,
    infer_feature_types,
    run_experiments,
)
from modules.visualizations import (
    categorical_distribution,
    cluster_level_composition,
    cluster_scatter,
    confusion_matrix_figure,
    elbow_silhouette_figure,
    correlation_heatmap,
    feature_importance_figure,
    numeric_boxplot,
    numeric_histogram,
    target_distribution,
)


APP_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET = APP_DIR / "data" / "coursera_course_2024.csv"
DATASET_SOURCE = {
    "name": "Coursera Course Dataset 2024",
    "repository": "azrai99/coursera-course-dataset",
    "url": "https://huggingface.co/datasets/azrai99/coursera-course-dataset",
    "file": "coursera_course_2024.csv",
    "platform": "Hugging Face Datasets",
}


st.set_page_config(
    page_title="Coursera Level Classification Testbed",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        :root {
            --ink: #172033;
            --muted: #64748b;
            --line: #dbe4ef;
            --panel: #f8fafc;
            --primary: #1d4ed8;
        }
        .block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1480px; }
        [data-testid="stSidebar"] { border-right: 1px solid var(--line); }
        [data-testid="stMetric"] {
            background: white;
            border: 1px solid var(--line);
            border-radius: 10px;
            padding: 0.9rem 1rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
        }
        .eyebrow {
            color: var(--primary);
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.1em;
            text-transform: uppercase;
            margin-bottom: 0.35rem;
        }
        .app-subtitle { color: var(--muted); margin-top: -0.4rem; max-width: 900px; }
        .flow-card {
            background: var(--panel);
            border: 1px solid var(--line);
            border-radius: 10px;
            padding: 1rem;
            min-height: 118px;
        }
        .flow-card strong { color: var(--ink); }
        div[data-baseweb="tab-list"] { gap: 0.35rem; }
        button[data-baseweb="tab"] { font-weight: 650; }
        h1, h2, h3 { color: var(--ink); }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_default_dataset(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_uploaded_dataset(contents: bytes) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(contents))


def dataset_signature(data: pd.DataFrame, configuration: dict) -> str:
    """Create a stable signature so stale experiment output can be identified."""
    selected_columns = configuration["features"] + [TARGET_COLUMN]
    selected = data[selected_columns].astype("string")
    row_hash = pd.util.hash_pandas_object(selected, index=True).values.tobytes()
    config_hash = json.dumps(configuration, sort_keys=True).encode("utf-8")
    return hashlib.sha256(row_hash + config_hash).hexdigest()


def format_count(value: int | float) -> str:
    return f"{int(value):,}".replace(",", ".")


def feature_metadata(data: pd.DataFrame, selected_features: list[str]) -> pd.DataFrame:
    numerical, _ = infer_feature_types(data, selected_features)
    rows = []
    for feature in selected_features:
        rows.append(
            {
                "Feature": feature,
                "Type": "Numerical" if feature in numerical else "Categorical",
                "Missing": int(data[feature].isna().sum()),
                "Missing (%)": 100.0 * float(data[feature].isna().mean()),
                "Unique": int(data[feature].nunique(dropna=True)),
            }
        )
    return pd.DataFrame(rows)


def experiment_summary(results: dict) -> str:
    metrics = results["metrics"]
    best = results["best_model"]
    best_row = metrics.loc[metrics["Model"] == best].iloc[0]
    return (
        f"**{best}** menjadi model terbaik berdasarkan F1 Macro test sebesar "
        f"**{best_row['F1 Macro']:.3f}**. Accuracy-nya {best_row['Accuracy']:.3f}, "
        f"sedangkan F1 Macro cross-validation pada data training adalah "
        f"{best_row['CV Mean']:.3f} ± {best_row['CV Std']:.3f}. "
        f"Eksperimen memakai {format_count(results['train_rows'])} baris training, "
        f"{format_count(results['test_rows'])} baris testing, dan "
        f"{results['cv_folds_used']}-fold stratified cross-validation. "
        "Nilai ini harus dibaca bersama confusion matrix dan metrik per kelas, "
        "terutama karena distribusi target tidak seimbang."
    )


def render_sidebar() -> tuple[pd.DataFrame, bool, list[str], str, float, int, int, bool]:
    with st.sidebar:
        st.markdown("## Experiment configuration")
        uploaded_file = st.file_uploader(
            "Upload CSV",
            type=["csv"],
            help="Jika kosong, aplikasi memakai dataset Coursera yang dibundel.",
        )
        remove_duplicates = st.checkbox("Remove duplicate rows", value=True)

        if uploaded_file is not None:
            raw_data = load_uploaded_dataset(uploaded_file.getvalue())
            st.caption(f"Source: {uploaded_file.name}")
        else:
            if not DEFAULT_DATASET.exists():
                st.error("Dataset default tidak ditemukan. Silakan upload CSV.")
                st.stop()
            raw_data = load_default_dataset(str(DEFAULT_DATASET))
            st.caption("Source: bundled Coursera CSV")
        st.session_state["using_default_dataset"] = uploaded_file is None

        try:
            cleaned_data, _ = clean_coursera_data(raw_data, remove_duplicates)
        except ValueError as exc:
            st.error(str(exc))
            st.stop()

        options = get_feature_options(cleaned_data)
        defaults = [feature for feature in DEFAULT_FEATURES if feature in options]
        selected_features = st.multiselect(
            "Predictor features",
            options=options,
            default=defaults,
            help=(
                "Text bebas, URL, source index, dan title tidak disediakan sebagai predictor. "
                "Instructor tersedia sebagai opsi, tetapi tidak dipilih default karena high-cardinality."
            ),
        )
        scaler = st.selectbox(
            "Numerical scaler",
            options=["StandardScaler", "MinMaxScaler", "RobustScaler", "None"],
            index=0,
        )
        test_size_percent = st.slider(
            "Test size",
            min_value=10,
            max_value=40,
            value=20,
            step=5,
            format="%d%%",
        )
        cv_folds = st.number_input(
            "Cross-validation folds",
            min_value=2,
            max_value=10,
            value=5,
            step=1,
        )
        random_state = st.number_input(
            "Random state",
            min_value=0,
            max_value=1_000_000,
            value=42,
            step=1,
        )
        imbalance_strategy = st.selectbox(
            "Imbalance handling",
            options=IMBALANCE_STRATEGIES,
            index=0,
            help=(
                "None: tanpa penanganan. "
                "Class weight: bobot lebih untuk kelas minoritas (hanya Logistic Regression, "
                "Decision Tree, Random Forest). "
                "SMOTE: membuat sampel sintetis kelas minoritas. "
                "Random oversampling: menduplikasi sampel kelas minoritas. "
                "Resampling hanya diterapkan pada data training (termasuk tiap fold CV); data test tetap asli."
            ),
        )
        st.divider()
        st.caption("Primary metric: **F1 Macro** · Target: **Level**")

    return (
        raw_data,
        remove_duplicates,
        selected_features,
        scaler,
        float(test_size_percent) / 100.0,
        int(cv_folds),
        int(random_state),
        imbalance_strategy,
    )


try:
    (
        raw_df,
        remove_duplicates,
        selected_features,
        scaler_name,
        test_size,
        cv_folds,
        random_state,
        imbalance_strategy,
    ) = render_sidebar()
except (pd.errors.ParserError, UnicodeDecodeError, OSError) as exc:
    st.error(f"CSV tidak dapat dibaca: {exc}")
    st.stop()

cleaned_df, cleaning_report = clean_coursera_data(raw_df, remove_duplicates)
imbalance = detect_class_imbalance(cleaned_df[TARGET_COLUMN])

st.markdown('<div class="eyebrow">Data Mining Testbed</div>', unsafe_allow_html=True)
st.title("Klasifikasi Tingkat Kursus Online pada Platform Coursera")
st.markdown(
    '<p class="app-subtitle">Dashboard eksperimen multiclass classification berbasis data tabular, '
    "dengan preprocessing leakage-safe dan perbandingan lima algoritma machine learning.</p>",
    unsafe_allow_html=True,
)

if imbalance["is_imbalanced"]:
    st.warning(
        "Distribusi kelas tidak seimbang "
        f"(rasio mayoritas : minoritas ≈ {imbalance['ratio']:.1f} : 1). "
        "Pilih metode di sidebar **Imbalance handling** (Class weight, SMOTE, atau Random oversampling); "
        "secara default tidak ada penanganan."
    )

overview_tab, eda_tab, preprocessing_tab, modeling_tab, evaluation_tab, clustering_tab = st.tabs(
    ["Overview", "EDA", "Preprocessing", "Modeling", "Evaluation", "Clustering"]
)

with overview_tab:
    st.subheader("Dataset overview")
    if st.session_state.get("using_default_dataset", True):
        st.info(
            f"**Sumber dataset:** {DATASET_SOURCE['name']}  \n"
            f"Repository: [{DATASET_SOURCE['repository']}]({DATASET_SOURCE['url']}) "
            f"({DATASET_SOURCE['platform']})  \n"
            f"File: `{DATASET_SOURCE['file']}` · {format_count(len(raw_df))} baris, "
            f"{format_count(raw_df.shape[1])} kolom",
            icon="📚",
        )
    else:
        st.info("**Sumber dataset:** file CSV yang di-upload pengguna.", icon="📄")
    metric_columns = st.columns(5)
    metric_columns[0].metric("Source rows", format_count(len(raw_df)))
    metric_columns[1].metric("Source columns", format_count(raw_df.shape[1]))
    metric_columns[2].metric(
        "Missing cells (source)", format_count(raw_df.isna().sum().sum())
    )
    metric_columns[3].metric(
        "Duplicate rows", format_count(cleaning_report["duplicate_rows"])
    )
    metric_columns[4].metric(
        "Rows for modeling", format_count(cleaning_report["modeling_rows"])
    )

    chart_column, quality_column = st.columns([1.45, 1])
    with chart_column:
        st.plotly_chart(
            target_distribution(cleaned_df[TARGET_COLUMN]),
            width="stretch",
            key="overview_target_distribution",
        )
    with quality_column:
        st.markdown("#### Cleaning summary")
        invalid_table = pd.DataFrame(
            [
                {"Column": column, "Invalid → missing": count}
                for column, count in cleaning_report["invalid_counts"].items()
            ]
        )
        st.dataframe(invalid_table, width="stretch", hide_index=True)
        st.caption(
            f"{format_count(cleaning_report['missing_target_rows'])} row dengan target Level "
            "kosong dikeluarkan dari modeling. Missing predictor tetap dipertahankan "
            "dan ditangani oleh imputer di dalam Pipeline."
        )

    st.markdown("#### Raw data sample")
    st.dataframe(raw_df.head(20), width="stretch", hide_index=True)

    st.markdown("#### Column information")
    st.dataframe(
        column_profile(raw_df, cleaned_df),
        width="stretch",
        hide_index=True,
        column_config={
            "Missing (source)": st.column_config.NumberColumn(format="%d"),
            "Missing (cleaned modeling data)": st.column_config.NumberColumn(format="%d"),
            "Unique": st.column_config.NumberColumn(format="%d"),
        },
    )

with eda_tab:
    st.subheader("Exploratory data analysis")
    if not selected_features:
        st.info("Pilih minimal satu predictor feature pada sidebar untuk melihat EDA.")
    else:
        numerical_features, categorical_features = infer_feature_types(
            cleaned_df, selected_features
        )
        st.plotly_chart(
            target_distribution(cleaned_df[TARGET_COLUMN]),
            width="stretch",
            key="eda_target_distribution",
        )

        if numerical_features:
            st.markdown("#### Numerical analysis")
            selected_numeric = st.selectbox(
                "Numerical feature",
                options=numerical_features,
                key="eda_numerical_feature",
            )
            histogram_column, boxplot_column = st.columns(2)
            with histogram_column:
                st.plotly_chart(
                    numeric_histogram(cleaned_df, selected_numeric, TARGET_COLUMN),
                    width="stretch",
                    key="eda_numeric_histogram",
                )
            with boxplot_column:
                st.plotly_chart(
                    numeric_boxplot(cleaned_df, selected_numeric, TARGET_COLUMN),
                    width="stretch",
                    key="eda_numeric_boxplot",
                )

            st.markdown("#### Descriptive statistics")
            descriptive = cleaned_df[numerical_features].describe().T
            descriptive.index.name = "Feature"
            st.dataframe(descriptive, width="stretch")

            if len(numerical_features) >= 2:
                st.plotly_chart(
                    correlation_heatmap(cleaned_df, numerical_features),
                    width="stretch",
                    key="eda_correlation_heatmap",
                )
        else:
            st.info("Tidak ada numerical feature yang dipilih.")

        if categorical_features:
            st.markdown("#### Categorical analysis")
            selected_categorical = st.selectbox(
                "Categorical feature",
                options=categorical_features,
                key="eda_categorical_feature",
            )
            top_n = st.slider(
                "Top categories",
                min_value=5,
                max_value=25,
                value=15,
                step=5,
                key="eda_top_categories",
            )
            st.plotly_chart(
                categorical_distribution(
                    cleaned_df, selected_categorical, TARGET_COLUMN, top_n
                ),
                width="stretch",
                key="eda_categorical_distribution",
            )

with preprocessing_tab:
    st.subheader("Leakage-safe preprocessing")
    if not selected_features:
        st.info("Pilih minimal satu predictor feature pada sidebar.")
    else:
        numerical_features, categorical_features = infer_feature_types(
            cleaned_df, selected_features
        )
        try:
            preview_train, preview_test = train_test_split(
                cleaned_df,
                test_size=test_size,
                random_state=random_state,
                stratify=cleaned_df[TARGET_COLUMN],
            )
            split_columns = st.columns(3)
            split_columns[0].metric("Training rows", format_count(len(preview_train)))
            split_columns[1].metric("Testing rows", format_count(len(preview_test)))
            split_columns[2].metric("Stratified CV", f"{cv_folds}-fold")
        except ValueError as exc:
            st.error(f"Konfigurasi split tidak valid: {exc}")

        flow_columns = st.columns(4)
        flow_content = [
            (
                "1 · Split first",
                "Stratified train/test split dilakukan sebelum imputation, encoding, atau scaling.",
            ),
            (
                "2 · Numerical pipeline",
                f"Median imputation → {scaler_name}. Dipasang hanya pada data training.",
            ),
            (
                "3 · Categorical pipeline",
                "Most-frequent imputation → OneHotEncoder(handle_unknown='ignore').",
            ),
            (
                "4 · Model pipeline",
                "ColumnTransformer, resampler (jika dipilih), dan classifier berada dalam satu Pipeline; CV mengulang seluruh fit.",
            ),
        ]
        for column, (title, description) in zip(flow_columns, flow_content):
            column.markdown(
                f'<div class="flow-card"><strong>{title}</strong><br><span style="color:#64748b">'
                f"{description}</span></div>",
                unsafe_allow_html=True,
            )

        st.markdown("#### Selected feature schema")
        st.dataframe(
            feature_metadata(cleaned_df, selected_features),
            width="stretch",
            hide_index=True,
            column_config={
                "Missing (%)": st.column_config.NumberColumn(format="%.2f%%"),
            },
        )
        st.caption(
            f"Numerical ({len(numerical_features)}): {', '.join(numerical_features) or '—'}  ·  "
            f"Categorical ({len(categorical_features)}): {', '.join(categorical_features) or '—'}"
        )

with modeling_tab:
    st.subheader("Modeling experiment")
    selected_models = st.multiselect(
        "Models to compare",
        options=MODEL_NAMES,
        default=MODEL_NAMES,
        help="Semua model memakai split, preprocessing, dan CV folds yang sama.",
    )

    configuration = {
        "features": selected_features,
        "model_names": selected_models,
        "scaler_name": scaler_name,
        "test_size": test_size,
        "cv_folds": cv_folds,
        "random_state": random_state,
        "imbalance_strategy": imbalance_strategy,
        "remove_duplicates": remove_duplicates,
    }

    config_table = pd.DataFrame(
        {
            "Setting": [
                "Target",
                "Predictors",
                "Scaler",
                "Test size",
                "Cross-validation",
                "Random state",
                "Imbalance handling",
            ],
            "Value": [
                TARGET_COLUMN,
                f"{len(selected_features)} selected",
                scaler_name,
                f"{test_size:.0%}",
                f"{cv_folds}-fold stratified",
                str(random_state),
                imbalance_strategy,
            ],
        }
    )
    st.dataframe(config_table, width="stretch", hide_index=True)

    run_clicked = st.button(
        "Run Experiment",
        type="primary",
        width="stretch",
        disabled=not selected_features or not selected_models,
    )

    if run_clicked:
        progress = st.progress(0, text="Preparing experiment…")

        def update_progress(completed: int, total: int, model_name: str) -> None:
            fraction = completed / total if total else 0.0
            progress.progress(
                min(float(fraction), 1.0),
                text=(
                    "Experiment complete."
                    if completed == total
                    else f"Training and cross-validating {model_name}…"
                ),
            )

        try:
            results = run_experiments(
                data=cleaned_df,
                target_column=TARGET_COLUMN,
                features=selected_features,
                model_names=selected_models,
                scaler_name=scaler_name,
                test_size=test_size,
                cv_folds=cv_folds,
                random_state=random_state,
                progress_callback=update_progress,
                imbalance_strategy=imbalance_strategy,
            )
            st.session_state["experiment_results"] = results
            st.session_state["experiment_signature"] = dataset_signature(
                cleaned_df, configuration
            )
            run_id = st.session_state.get("experiment_run_counter", 0) + 1
            st.session_state["experiment_run_counter"] = run_id
            st.session_state.setdefault("experiment_history", []).extend(
                build_history_rows(run_id, results, configuration)
            )
            st.success(
                f"Experiment selesai. Model terbaik: {results['best_model']} "
                "berdasarkan F1 Macro. Buka tab Evaluation untuk detail."
            )
        except Exception as exc:
            progress.empty()
            st.error(f"Experiment gagal: {type(exc).__name__}: {exc}")

with evaluation_tab:
    st.subheader("Model evaluation")
    results = st.session_state.get("experiment_results")
    if results is None:
        st.info("Belum ada hasil. Pilih model dan klik **Run Experiment** pada tab Modeling.")
    else:
        current_signature = dataset_signature(cleaned_df, configuration)
        if st.session_state.get("experiment_signature") != current_signature:
            st.warning(
                "Konfigurasi atau dataset telah berubah sejak eksperimen terakhir. "
                "Hasil di bawah masih memakai konfigurasi sebelumnya; jalankan ulang eksperimen untuk memperbarui."
            )

        metrics = results["metrics"].copy()
        best_model = results["best_model"]
        best_metrics = metrics.loc[metrics["Model"] == best_model].iloc[0]

        result_columns = st.columns(4)
        result_columns[0].metric("Best model", best_model)
        result_columns[1].metric("F1 Macro", f"{best_metrics['F1 Macro']:.3f}")
        result_columns[2].metric("Accuracy", f"{best_metrics['Accuracy']:.3f}")
        result_columns[3].metric(
            "CV F1 Macro",
            f"{best_metrics['CV Mean']:.3f} ± {best_metrics['CV Std']:.3f}",
        )

        st.markdown("#### Model comparison")
        st.dataframe(
            metrics,
            width="stretch",
            hide_index=True,
            column_config={
                column: st.column_config.NumberColumn(format="%.4f")
                for column in [
                    "Accuracy",
                    "Precision Macro",
                    "Recall Macro",
                    "F1 Macro",
                    "CV Mean",
                    "CV Std",
                ]
            }
            | {"Fit + CV (seconds)": st.column_config.NumberColumn(format="%.2f")},
        )

        if results["errors"]:
            with st.expander("Model errors"):
                for model_name, message in results["errors"].items():
                    st.error(f"{model_name}: {message}")

        best_result = results["models"][best_model]
        confusion_column, report_column = st.columns([1, 1.25])
        with confusion_column:
            st.plotly_chart(
                confusion_matrix_figure(
                    best_result["confusion_matrix"],
                    best_result["labels"],
                    best_model,
                ),
                width="stretch",
                key="evaluation_confusion_matrix",
            )
        with report_column:
            st.markdown("#### Classification report")
            report_frame = best_result["classification_report"].copy()
            st.dataframe(
                report_frame,
                width="stretch",
                column_config={
                    "precision": st.column_config.NumberColumn(format="%.4f"),
                    "recall": st.column_config.NumberColumn(format="%.4f"),
                    "f1-score": st.column_config.NumberColumn(format="%.4f"),
                    "support": st.column_config.NumberColumn(format="%.0f"),
                },
            )

        st.markdown("#### Feature importance")
        importance = best_result["feature_importance"]
        if importance is None or importance.empty:
            st.info(
                "Model terbaik tidak menyediakan native feature importance atau coefficients."
            )
        else:
            st.plotly_chart(
                feature_importance_figure(importance),
                width="stretch",
                key="evaluation_feature_importance",
            )
            st.caption(str(importance.loc[0, "Method"]))

        st.markdown("#### Experiment summary")
        st.success(experiment_summary(results))

    history_rows = st.session_state.get("experiment_history", [])
    if history_rows:
        st.divider()
        st.markdown("#### Experiment history")
        st.caption(
            "Setiap klik **Run Experiment** dicatat di sini agar konfigurasi dapat dibandingkan. "
            "Riwayat hanya tersimpan selama sesi browser ini; refresh halaman atau restart server "
            "akan menghapusnya, jadi download CSV sebelum menutup."
        )
        history = pd.DataFrame(history_rows)
        summary = best_per_run(history)
        percent_columns = {"Test size": st.column_config.NumberColumn(format="percent")}
        score_columns = {
            column: st.column_config.NumberColumn(format="%.3f")
            for column in summary.columns
            if column in {"Accuracy", "F1 Macro", "CV Mean", "CV Std"} or column.startswith("Recall ")
        }
        st.markdown(f"**Model terbaik per run** · {summary['Run'].nunique()} run")
        st.dataframe(
            summary,
            width="stretch",
            hide_index=True,
            column_config=percent_columns | score_columns,
        )

        with st.expander("Semua model di setiap run"):
            detail_columns = [
                column for column in history.columns if column not in {"Feature list"}
            ]
            st.dataframe(
                history[detail_columns].sort_values(["Run", "F1 Macro"], ascending=[False, False]),
                width="stretch",
                hide_index=True,
                column_config=percent_columns
                | {
                    column: st.column_config.NumberColumn(format="%.3f")
                    for column in detail_columns
                    if column in {"Accuracy", "Precision Macro", "Recall Macro", "F1 Macro", "CV Mean", "CV Std"}
                    or column.startswith("Recall ")
                },
            )

        history_actions = st.columns([3, 1])
        history_actions[0].download_button(
            "Download experiment history (CSV)",
            data=history.to_csv(index=False).encode("utf-8"),
            file_name="experiment_history.csv",
            mime="text/csv",
            width="stretch",
        )
        if history_actions[1].button("Clear history", width="stretch"):
            st.session_state["experiment_history"] = []
            st.session_state["experiment_run_counter"] = 0
            st.rerun()


@st.cache_data(show_spinner=False)
def cached_k_scores(
    data: pd.DataFrame, features: tuple[str, ...], k_min: int, k_max: int, seed: int
) -> pd.DataFrame:
    return evaluate_k(data, list(features), k_min, k_max, seed)


@st.cache_data(show_spinner=False)
def cached_clusters(data: pd.DataFrame, features: tuple[str, ...], k: int, seed: int):
    return fit_clusters(data, list(features), k, seed)


with clustering_tab:
    st.subheader("Course clustering (K-Means)")
    st.caption(
        "Analisis unsupervised: mengelompokkan kursus berdasarkan kemiripan metadata. "
        "Target Level tidak dipakai saat clustering, hanya untuk interpretasi setelahnya. "
        "Fitur count/durasi di-log-transform, missing diisi median, lalu distandardisasi."
    )
    cluster_options = available_cluster_features(cleaned_df, exclude={TARGET_COLUMN})
    cluster_features = st.multiselect(
        "Clustering features",
        options=cluster_options,
        default=[feature for feature in DEFAULT_CLUSTER_FEATURES if feature in cluster_options],
        help="Hanya fitur numerik yang tersedia.",
    )
    if not cluster_features:
        st.info("Pilih minimal satu fitur untuk clustering.")
    else:
        features_key = tuple(cluster_features)
        with st.spinner("Menghitung inertia dan silhouette untuk k = 2–8..."):
            k_scores = cached_k_scores(cleaned_df, features_key, 2, 8, int(random_state))
        best_k = int(k_scores.loc[k_scores["Silhouette"].idxmax(), "k"])

        score_columns = st.columns([3, 2])
        score_columns[0].plotly_chart(elbow_silhouette_figure(k_scores), width="stretch")
        score_columns[1].dataframe(
            k_scores.style.format({"Inertia": "{:,.0f}", "Silhouette": "{:.3f}"}),
            hide_index=True,
            width="stretch",
        )
        score_columns[1].caption(
            f"Silhouette tertinggi pada k = {best_k}. Nilai < 0,5 menandakan klaster saling tumpang tindih."
        )

        k = st.slider("Number of clusters (k)", min_value=2, max_value=8, value=best_k)
        result = cached_clusters(cleaned_df, features_key, int(k), int(random_state))

        metric_columns = st.columns(3)
        metric_columns[0].metric("Clusters", k)
        metric_columns[1].metric("Silhouette", f"{result.silhouette:.3f}")
        metric_columns[2].metric("Courses clustered", format_count(len(result.labels)))

        st.markdown("#### Profil klaster (median per fitur)")
        st.dataframe(result.profile, width="stretch")

        composition = (
            pd.crosstab(pd.Series(result.labels, name="Cluster"), cleaned_df[TARGET_COLUMN].values,
                        normalize="index")
            * 100
        )
        composition.columns.name = None
        chart_columns = st.columns(2)
        chart_columns[0].plotly_chart(
            cluster_scatter(result.projection, result.explained_variance), width="stretch"
        )
        chart_columns[1].plotly_chart(cluster_level_composition(composition), width="stretch")
        st.caption(
            "Proyeksi PCA hanya untuk visualisasi; clustering dilakukan pada seluruh fitur terpilih. "
            "Komposisi Level membantu menilai apakah klaster berkaitan dengan tingkat kesulitan."
        )

        export = cleaned_df.assign(Cluster=result.labels)
        id_columns = [column for column in ("title", TARGET_COLUMN) if column in export.columns]
        st.download_button(
            "Download cluster assignments (CSV)",
            data=export[id_columns + cluster_features + ["Cluster"]].to_csv(index=False).encode("utf-8"),
            file_name=f"course_clusters_k{k}.csv",
            mime="text/csv",
        )
