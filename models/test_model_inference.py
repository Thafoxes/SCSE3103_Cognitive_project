import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np

from models.model_inference import LoadedBestModel, load_best_model, predict_sentiment
from models.text_preprocessing import (
    clean_text_for_model,
    prepare_model_text,
    redact_text,
)
from models.train_model import (
    LABEL_TO_INDEX,
    TrainingConfig,
    TrainedCandidate,
    build_baseline_pipeline,
    build_run_directory_name,
    create_run_directory,
    format_labels_for_loss,
    parse_training_config,
    select_best_candidate,
    write_best_model_manifest,
)


class TextPreprocessingTests(unittest.TestCase):
    def test_redaction_preserves_general_urls_and_redacts_sensitive_urls(self):
        ordinary = "Read https://example.com/@someone?redirect=home"
        sensitive = "Open https://example.com/login?access_token=secret"

        self.assertIn("https://example.com/@someone?redirect=home", redact_text(ordinary))
        self.assertIn("[URL REDACTED]", redact_text(sensitive))

    def test_model_text_removes_urls_after_redaction(self):
        self.assertEqual(
            clean_text_for_model("  Visit https://example.com/path   now "),
            "Visit now",
        )
        self.assertEqual(
            prepare_model_text("Name: Alex Smith; email alex@example.com"),
            "Name: [REDACTED]; email [REDACTED]",
        )
        self.assertEqual(
            prepare_model_text("My name is Alex Smith"),
            "My name is [REDACTED]",
        )

    def test_existing_identifier_patterns_remain_redacted(self):
        examples = (
            "NRIC 900101-14-1234",
            "Card 4111 1111 1111 1111",
            "Passport A12345678",
            "Student A12BC1234",
            "Phone +60123456789",
        )
        for value in examples:
            with self.subTest(value=value):
                self.assertIn("[REDACTED]", redact_text(value))


class ModelSelectionTests(unittest.TestCase):
    def test_selection_uses_validation_macro_f1_and_prefers_baseline_on_ties(self):
        baseline = TrainedCandidate(
            "logistic_regression",
            None,
            Path("baseline_logreg.joblib"),
            {"accuracy": 0.8, "macro_f1": 0.75},
        )
        dnn = TrainedCandidate(
            "sequential_dnn",
            None,
            Path("sentiment_dnn.keras"),
            {"accuracy": 0.78, "macro_f1": 0.82},
        )
        self.assertIs(select_best_candidate([baseline, dnn]), dnn)
        tied_dnn = TrainedCandidate(
            "sequential_dnn",
            None,
            Path("sentiment_dnn.keras"),
            {"accuracy": 0.99, "macro_f1": 0.75},
        )
        self.assertIs(select_best_candidate([tied_dnn, baseline]), baseline)

    def test_training_config_keeps_defaults_and_accepts_cli_overrides(self):
        defaults = parse_training_config([])
        self.assertEqual(defaults.learning_rate, 1e-3)
        self.assertEqual(defaults.dropout_rate, 0.3)
        self.assertEqual(defaults.batch_size, 64)
        self.assertEqual(defaults.loss, "sparse_categorical_crossentropy")

        configured = parse_training_config(
            [
                "--learning-rate",
                "0.002",
                "--loss",
                "categorical_crossentropy",
                "--dropout-rate",
                "0.4",
                "--batch-size",
                "32",
                "--max-epochs",
                "5",
                "--baseline-filename",
                "lr_baseline.joblib",
            ]
        )
        self.assertEqual(configured.learning_rate, 0.002)
        self.assertEqual(configured.loss, "categorical_crossentropy")
        self.assertEqual(configured.dropout_rate, 0.4)
        self.assertEqual(configured.batch_size, 32)
        self.assertEqual(configured.max_epochs, 5)
        self.assertEqual(configured.baseline_filename, "lr_baseline.joblib")

    def test_run_directory_names_include_settings_and_avoid_collisions(self):
        timestamp = datetime(2026, 1, 2, tzinfo=timezone.utc)
        config = TrainingConfig(run_name="test run", learning_rate=0.002)
        name = build_run_directory_name(config, timestamp)
        self.assertIn("test-run", name)
        self.assertIn("lr-0p002", name)
        self.assertIn("loss-sparse_categorical_crossentropy", name)
        self.assertIn("batch-64", name)
        self.assertIn("epochs-20", name)

        with tempfile.TemporaryDirectory() as output_dir:
            root = Path(output_dir)
            configured = TrainingConfig(
                runs_dir=root,
                run_name="test",
            )
            first = create_run_directory(configured, timestamp)
            second = create_run_directory(configured, timestamp)
            self.assertNotEqual(first, second)
            self.assertTrue(first.is_dir())
            self.assertTrue(second.is_dir())

    def test_categorical_loss_encodes_integer_labels(self):
        labels = np.array([0, 2, 1])
        one_hot = format_labels_for_loss(labels, "categorical_crossentropy")
        np.testing.assert_array_equal(
            one_hot,
            np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0]], dtype=np.float32),
        )
        np.testing.assert_array_equal(
            format_labels_for_loss(labels, "sparse_categorical_crossentropy"),
            labels,
        )

    def test_dnn_inference_uses_tensorflow_compatible_string_array(self):
        class FakeDnn:
            def predict(self, texts, verbose):
                self.texts = texts
                return np.array([[0.1, 0.2, 0.7]])

        model = FakeDnn()
        selected = LoadedBestModel(
            model_type="sequential_dnn",
            model=model,
            manifest={},
        )
        results = predict_sentiment(selected, "Great flight")

        self.assertEqual(model.texts.dtype, object)
        self.assertEqual(results[0]["label"], "positive")

    def test_manifest_rejects_artifacts_outside_its_directory(self):
        with tempfile.TemporaryDirectory() as output_dir:
            manifest_path = Path(output_dir) / "best_model.json"
            manifest_path.write_text(
                '{"model_type":"logistic_regression",'
                '"artifact_format":"joblib",'
                '"artifact_path":"../untrusted.joblib",'
                '"label_to_index":{"negative":0,"neutral":1,"positive":2}}',
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "must stay beside the manifest"):
                load_best_model(manifest_path)

    def test_manifest_loads_native_pipeline_for_raw_text_prediction(self):
        texts = np.array(
            [
                "awful delay terrible service",
                "bad delay awful service",
                "okay flight average service",
                "average flight okay trip",
                "great flight wonderful service",
                "excellent flight great trip",
            ]
        )
        labels = np.array([0, 0, 1, 1, 2, 2])

        with tempfile.TemporaryDirectory() as output_dir:
            config = TrainingConfig(
                output_dir=Path(output_dir),
                tfidf_min_df=1,
                tfidf_max_features=100,
                logistic_max_iter=500,
            )
            model = build_baseline_pipeline(config)
            model.fit(texts, labels)
            joblib.dump(model, config.baseline_path)
            candidate = TrainedCandidate(
                model_type="logistic_regression",
                model=model,
                artifact_path=config.baseline_path,
                validation_metrics={"accuracy": 1.0, "macro_f1": 1.0},
            )
            manifest_path = write_best_model_manifest(
                candidate,
                {"accuracy": 1.0, "macro_f1": 1.0},
                config,
            )

            selected = load_best_model(manifest_path)
            results = predict_sentiment(
                selected,
                "Great flight! Contact me at alex@example.com",
            )

        self.assertEqual(len(results), 1)
        self.assertIn(results[0]["label"], LABEL_TO_INDEX)
        probabilities = results[0]["class_probabilities"]
        self.assertEqual(set(probabilities), set(LABEL_TO_INDEX))
        self.assertAlmostEqual(sum(probabilities.values()), 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
