"""Regression tests against the provided Coursera CSV."""

from pathlib import Path
import unittest

import pandas as pd

from modules.data_processing import DEFAULT_FEATURES, TARGET_COLUMN, clean_coursera_data
from modules.clustering import DEFAULT_CLUSTER_FEATURES, evaluate_k, fit_clusters
from modules.history import best_per_run, build_history_rows
from modules.modeling import run_experiments


PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_PATH = PROJECT_ROOT / "data" / "coursera_course_2024.csv"


class CourseraPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw = pd.read_csv(DATASET_PATH)
        cls.cleaned, cls.report = clean_coursera_data(cls.raw, remove_duplicates=True)

    def test_source_audit_and_cleaning(self) -> None:
        self.assertEqual(self.raw.shape, (6645, 14))
        self.assertEqual(self.report["invalid_counts"]["enrolled"], 1758)
        self.assertEqual(self.report["invalid_counts"]["rating"], 1436)
        self.assertEqual(self.report["missing_target_rows"], 778)
        self.assertEqual(len(self.cleaned), 5867)
        self.assertEqual(self.cleaned[TARGET_COLUMN].nunique(), 3)
        self.assertTrue(all(feature in self.cleaned.columns for feature in DEFAULT_FEATURES))

    def test_end_to_end_logistic_pipeline(self) -> None:
        results = run_experiments(
            data=self.cleaned,
            target_column=TARGET_COLUMN,
            features=DEFAULT_FEATURES,
            model_names=["Logistic Regression"],
            scaler_name="StandardScaler",
            test_size=0.2,
            cv_folds=3,
            random_state=42,
        )
        self.assertEqual(len(results["metrics"]), 1)
        self.assertIn("F1 Macro", results["metrics"].columns)
        self.assertGreaterEqual(float(results["metrics"].iloc[0]["F1 Macro"]), 0.0)
        self.assertEqual(results["train_rows"] + results["test_rows"], len(self.cleaned))

    def test_imbalance_strategies(self) -> None:
        expected_f1 = {"None": 0.489, "Class weight": 0.508, "SMOTE": 0.521, "Random oversampling": 0.529}
        for strategy, f1 in expected_f1.items():
            results = run_experiments(
                data=self.cleaned,
                target_column=TARGET_COLUMN,
                features=DEFAULT_FEATURES,
                model_names=["Random Forest", "K-Nearest Neighbors"],
                cv_folds=3,
                random_state=42,
                imbalance_strategy=strategy,
            )
            self.assertFalse(results["errors"], msg=strategy)
            metrics = results["metrics"].set_index("Model")
            self.assertAlmostEqual(float(metrics.loc["Random Forest", "F1 Macro"]), f1, places=3)
            self.assertEqual(results["test_rows"], 1174)
            if strategy == "Class weight":
                self.assertIn("tidak didukung", metrics.loc["K-Nearest Neighbors", "Imbalance handling"])
        with self.assertRaises(ValueError):
            run_experiments(
                data=self.cleaned,
                target_column=TARGET_COLUMN,
                features=DEFAULT_FEATURES,
                model_names=["Random Forest"],
                imbalance_strategy="Undersampling",
            )

    def test_experiment_history(self) -> None:
        rows = []
        for run_id, strategy in enumerate(["None", "SMOTE"], start=1):
            configuration = {
                "features": DEFAULT_FEATURES,
                "scaler_name": "StandardScaler",
                "test_size": 0.2,
                "cv_folds": 3,
                "random_state": 42,
                "imbalance_strategy": strategy,
                "remove_duplicates": True,
            }
            results = run_experiments(
                data=self.cleaned,
                target_column=TARGET_COLUMN,
                features=DEFAULT_FEATURES,
                model_names=["Random Forest", "Logistic Regression"],
                cv_folds=3,
                random_state=42,
                imbalance_strategy=strategy,
            )
            rows.extend(build_history_rows(run_id, results, configuration))

        history = pd.DataFrame(rows)
        self.assertEqual(len(history), 4)  # 2 runs x 2 models
        self.assertEqual(int(history["Best in run"].sum()), 2)
        self.assertIn("Recall Advanced", history.columns)

        summary = best_per_run(history)
        self.assertEqual(list(summary["Run"]), [2, 1])  # newest first
        self.assertEqual(list(summary["Imbalance handling"]), ["SMOTE", "None"])
        self.assertAlmostEqual(float(summary.loc[1, "F1 Macro"]), 0.489, places=3)

    def test_kmeans_clustering(self) -> None:
        scores = evaluate_k(self.cleaned, DEFAULT_CLUSTER_FEATURES, 2, 5, random_state=42)
        self.assertEqual(list(scores["k"]), [2, 3, 4, 5])
        self.assertTrue(scores["Silhouette"].between(-1, 1).all())

        result = fit_clusters(self.cleaned, DEFAULT_CLUSTER_FEATURES, k=4, random_state=42)
        self.assertEqual(len(result.labels), len(self.cleaned))
        self.assertEqual(int(result.profile["Courses"].sum()), len(self.cleaned))
        self.assertAlmostEqual(result.silhouette, 0.293, places=3)


if __name__ == "__main__":
    unittest.main()
