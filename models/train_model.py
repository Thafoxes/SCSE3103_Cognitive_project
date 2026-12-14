"""Train reproducible classical and Sequential DNN sentiment models."""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_class_weight

if TYPE_CHECKING:
    import keras


REPO_ROOT = Path(__file__).resolve().parents[1]
LABEL_TO_INDEX = {"negative": 0, "neutral": 1, "positive": 2}
SUPPORTED_LOSSES = (
    "sparse_categorical_crossentropy",
    "categorical_crossentropy",
)
MODEL_ARTIFACT_FORMATS = {
    "logistic_regression": "joblib",
    "sequential_dnn": "keras",
}
CONFIGURABLE_FILENAMES = {
    "baseline_filename": ".joblib",
    "dnn_filename": ".keras",
    "manifest_filename": ".json",
    "run_config_filename": ".json",
    "metrics_filename": ".json",
}


@dataclass(frozen=True)
class TrainingConfig:
    data_path: Path = REPO_ROOT / "data" / "master_training_dataset.csv"
    runs_dir: Path = REPO_ROOT / "runs"
    output_dir: Path | None = None
    run_name: str | None = None
    text_column: str = "text_for_model"
    label_column: str = "airline_sentiment"
    random_state: int = 42
    test_fraction: float = 0.1
    validation_fraction: float = 0.1
    tfidf_max_features: int = 10_000
    tfidf_ngram_range: tuple[int, int] = (1, 2)
    tfidf_min_df: int = 2
    logistic_max_iter: int = 1_000
    vocabulary_size: int = 10_000
    sequence_length: int = 50
    embedding_dimension: int = 64
    hidden_units: int = 64
    dropout_rate: float = 0.3
    learning_rate: float = 1e-3
    loss: str = "sparse_categorical_crossentropy"
    batch_size: int = 64
    max_epochs: int = 20
    early_stopping_patience: int = 3
    baseline_filename: str = "baseline_logreg.joblib"
    dnn_filename: str = "sentiment_dnn.keras"
    manifest_filename: str = "best_model.json"
    run_config_filename: str = "run_config.json"
    metrics_filename: str = "metrics.json"

    @property
    def artifact_directory(self) -> Path:
        return self.output_dir if self.output_dir is not None else self.runs_dir

    @property
    def baseline_path(self) -> Path:
        return self.artifact_directory / self.baseline_filename

    @property
    def dnn_path(self) -> Path:
        return self.artifact_directory / self.dnn_filename

    @property
    def manifest_path(self) -> Path:
        return self.artifact_directory / self.manifest_filename

    @property
    def run_config_path(self) -> Path:
        return self.artifact_directory / self.run_config_filename

    @property
    def metrics_path(self) -> Path:
        return self.artifact_directory / self.metrics_filename


@dataclass(frozen=True)
class DataPartitions:
    x_train: np.ndarray
    x_validation: np.ndarray
    x_test: np.ndarray
    y_train: np.ndarray
    y_validation: np.ndarray
    y_test: np.ndarray


@dataclass(frozen=True)
class TrainedCandidate:
    model_type: str
    model: Any
    artifact_path: Path
    validation_metrics: dict[str, float]


def load_dataset(config: TrainingConfig) -> tuple[np.ndarray, np.ndarray]:
    """Load and validate the prepared text and sentiment columns."""
    data = pd.read_csv(config.data_path)
    required_columns = {config.text_column, config.label_column}
    missing_columns = required_columns.difference(data.columns)
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing_columns)}")
    if data[[config.text_column, config.label_column]].isna().any().any():
        raise ValueError("Text and sentiment columns must not contain missing values.")

    labels = data[config.label_column].astype(str).str.strip().str.lower()
    unknown_labels = sorted(set(labels).difference(LABEL_TO_INDEX))
    if unknown_labels:
        raise ValueError(f"Dataset contains unsupported sentiment labels: {unknown_labels}")

    texts = data[config.text_column].astype(str).to_numpy()
    encoded_labels = labels.map(LABEL_TO_INDEX).to_numpy(dtype=np.int64)
    return texts, encoded_labels


def make_stratified_split(
    texts: np.ndarray,
    labels: np.ndarray,
    config: TrainingConfig,
) -> DataPartitions:
    """Create one deterministic split shared by both model workflows."""
    held_out_fraction = config.test_fraction + config.validation_fraction
    if not 0 < config.test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1.")
    if not 0 < config.validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1.")
    if held_out_fraction >= 1:
        raise ValueError("The combined validation and test fractions must be below 1.")

    indices = np.arange(len(texts))
    train_indices, held_out_indices = train_test_split(
        indices,
        test_size=held_out_fraction,
        random_state=config.random_state,
        stratify=labels,
    )
    relative_test_fraction = config.test_fraction / held_out_fraction
    validation_indices, test_indices = train_test_split(
        held_out_indices,
        test_size=relative_test_fraction,
        random_state=config.random_state,
        stratify=labels[held_out_indices],
    )

    return DataPartitions(
        x_train=texts[train_indices],
        x_validation=texts[validation_indices],
        x_test=texts[test_indices],
        y_train=labels[train_indices],
        y_validation=labels[validation_indices],
        y_test=labels[test_indices],
    )


def build_baseline_pipeline(config: TrainingConfig) -> Pipeline:
    """Construct the TF-IDF and balanced Logistic Regression baseline."""
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=config.tfidf_max_features,
                    ngram_range=config.tfidf_ngram_range,
                    min_df=config.tfidf_min_df,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=config.logistic_max_iter,
                    class_weight="balanced",
                    random_state=config.random_state,
                ),
            ),
        ]
    )


def calculate_metrics(
    y_true: np.ndarray,
    y_predicted: np.ndarray,
    split_name: str,
) -> dict[str, float]:
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_predicted)),
        "macro_f1": float(f1_score(y_true, y_predicted, average="macro")),
    }
    print(
        f"{split_name}: accuracy={metrics['accuracy']:.4f}, "
        f"macro_f1={metrics['macro_f1']:.4f}"
    )
    return metrics


def predict_model_probabilities(
    model_type: str,
    model: Any,
    texts: np.ndarray,
) -> np.ndarray:
    if model_type == "logistic_regression":
        probabilities = model.predict_proba(texts)
        classes = list(model.named_steps["clf"].classes_)
        class_order = [classes.index(index) for index in range(len(LABEL_TO_INDEX))]
        return probabilities[:, class_order]
    if model_type == "sequential_dnn":
        return model.predict(texts, verbose=0)
    raise ValueError(f"Unsupported model type: {model_type}")


def evaluate_model(
    model_type: str,
    model: Any,
    texts: np.ndarray,
    labels: np.ndarray,
    split_name: str,
) -> dict[str, float]:
    probabilities = predict_model_probabilities(model_type, model, texts)
    predictions = np.argmax(probabilities, axis=1)
    return calculate_metrics(labels, predictions, split_name)


def train_baseline(
    partitions: DataPartitions,
    config: TrainingConfig,
) -> TrainedCandidate:
    model = build_baseline_pipeline(config)
    model.fit(partitions.x_train, partitions.y_train)
    validation_metrics = evaluate_model(
        "logistic_regression",
        model,
        partitions.x_validation,
        partitions.y_validation,
        "Logistic Regression validation",
    )
    config.artifact_directory.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, config.baseline_path)
    print(f"Saved Logistic Regression pipeline to {config.baseline_path}")
    return TrainedCandidate(
        model_type="logistic_regression",
        model=model,
        artifact_path=config.baseline_path,
        validation_metrics=validation_metrics,
    )


def build_dnn_model(
    training_text: np.ndarray,
    config: TrainingConfig,
) -> keras.Sequential:
    """Build the DNN and adapt its vocabulary on training text only."""
    keras_package = ensure_tensorflow_backend()
    if config.loss not in SUPPORTED_LOSSES:
        raise ValueError(f"Unsupported DNN loss: {config.loss}")

    vectorizer = keras_package.layers.TextVectorization(
        max_tokens=config.vocabulary_size,
        output_mode="int",
        output_sequence_length=config.sequence_length,
        standardize="lower_and_strip_punctuation",
    )
    vectorizer.adapt(training_text)

    model = keras_package.Sequential(
        [
            keras_package.Input(shape=(), dtype="string"),
            vectorizer,
            keras_package.layers.Embedding(
                input_dim=config.vocabulary_size,
                output_dim=config.embedding_dimension,
                mask_zero=False,
            ),
            keras_package.layers.GlobalAveragePooling1D(),
            keras_package.layers.Dense(config.hidden_units, activation="relu"),
            keras_package.layers.Dropout(config.dropout_rate),
            keras_package.layers.Dense(len(LABEL_TO_INDEX), activation="softmax"),
        ]
    )
    model.compile(
        optimizer=keras_package.optimizers.Adam(learning_rate=config.learning_rate),
        loss=(
            keras_package.losses.SparseCategoricalCrossentropy()
            if config.loss == "sparse_categorical_crossentropy"
            else keras_package.losses.CategoricalCrossentropy()
        ),
        metrics=[
            (
                keras_package.metrics.SparseCategoricalAccuracy(name="accuracy")
                if config.loss == "sparse_categorical_crossentropy"
                else keras_package.metrics.CategoricalAccuracy(name="accuracy")
            )
        ],
    )
    return model


def format_labels_for_loss(labels: np.ndarray, loss: str) -> np.ndarray:
    if loss == "sparse_categorical_crossentropy":
        return labels
    if loss == "categorical_crossentropy":
        return np.eye(len(LABEL_TO_INDEX), dtype=np.float32)[labels]
    raise ValueError(f"Unsupported DNN loss: {loss}")


def build_validation_macro_f1_callback(
    keras_package: Any,
    validation_text: np.ndarray,
    validation_labels: np.ndarray,
    batch_size: int,
) -> Any:
    """Create a Keras callback that reports unweighted validation macro-F1."""
    class ValidationMacroF1(keras_package.callbacks.Callback):
        def __init__(self) -> None:
            super().__init__()
            self.best_macro_f1 = -1.0
            self.best_weights: list[np.ndarray] | None = None

        def on_epoch_end(self, epoch: int, logs: dict | None = None) -> None:
            probabilities = self.model.predict(
                validation_text,
                batch_size=batch_size,
                verbose=0,
            )
            predictions = np.argmax(probabilities, axis=1)
            macro_f1 = float(
                f1_score(validation_labels, predictions, average="macro")
            )
            if macro_f1 > self.best_macro_f1:
                self.best_macro_f1 = macro_f1
                self.best_weights = self.model.get_weights()

            if logs is not None:
                logs["val_macro_f1"] = macro_f1
                validation_loss = logs.get("val_loss")
            else:
                validation_loss = None

            if validation_loss is None:
                print(f"Validation macro_f1: {macro_f1:.4f}")
            else:
                print(
                    f"\nValidation val_loss={validation_loss:.4f}, "
                    f"macro_f1={macro_f1:.4f}"
                )

    return ValidationMacroF1()


def train_dnn(
    partitions: DataPartitions,
    config: TrainingConfig,
) -> TrainedCandidate:
    keras_package = ensure_tensorflow_backend()

    model = build_dnn_model(partitions.x_train, config)
    weights = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(len(LABEL_TO_INDEX)),
        y=partitions.y_train,
    )
    class_weight = {index: float(weight) for index, weight in enumerate(weights)}
    train_targets = format_labels_for_loss(partitions.y_train, config.loss)
    validation_targets = format_labels_for_loss(
        partitions.y_validation,
        config.loss,
    )
    if config.loss == "sparse_categorical_crossentropy":
        sample_weight_options = {"class_weight": class_weight}
    else:
        sample_weights = np.asarray(
            [class_weight[int(label)] for label in partitions.y_train],
            dtype=np.float32,
        )
        sample_weight_options = {"sample_weight": sample_weights}

    macro_f1_callback = build_validation_macro_f1_callback(
        keras_package,
        partitions.x_validation,
        partitions.y_validation,
        config.batch_size,
    )
    callbacks = [
        macro_f1_callback,
        keras_package.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=config.early_stopping_patience,
            restore_best_weights=True,
        ),
    ]

    model.fit(
        partitions.x_train,
        train_targets,
        validation_data=(partitions.x_validation, validation_targets),
        epochs=config.max_epochs,
        batch_size=config.batch_size,
        callbacks=callbacks,
        verbose=1,
        **sample_weight_options,
    )

    if macro_f1_callback.best_weights is None:
        raise RuntimeError("Training completed without a validation macro-F1 checkpoint.")
    model.set_weights(macro_f1_callback.best_weights)

    validation_metrics = evaluate_model(
        "sequential_dnn",
        model,
        partitions.x_validation,
        partitions.y_validation,
        "DNN validation at best macro-F1",
    )
    config.artifact_directory.mkdir(parents=True, exist_ok=True)
    model.save(config.dnn_path)
    print(f"Saved Sequential DNN to {config.dnn_path}")
    return TrainedCandidate(
        model_type="sequential_dnn",
        model=model,
        artifact_path=config.dnn_path,
        validation_metrics=validation_metrics,
    )


def select_best_candidate(candidates: list[TrainedCandidate]) -> TrainedCandidate:
    if not candidates:
        raise ValueError("At least one trained candidate is required.")

    def selection_key(candidate: TrainedCandidate) -> tuple[float, int]:
        if candidate.model_type not in MODEL_ARTIFACT_FORMATS:
            raise ValueError(f"Unsupported candidate model type: {candidate.model_type}")
        score = candidate.validation_metrics["macro_f1"]
        if not np.isfinite(score):
            raise ValueError(
                f"{candidate.model_type} has a non-finite validation macro-F1."
            )
        # Prefer Logistic Regression on exact ties because it is simpler to serve.
        tie_priority = 1 if candidate.model_type == "logistic_regression" else 0
        return score, tie_priority

    return max(candidates, key=selection_key)


def serialize_training_config(config: TrainingConfig) -> dict[str, Any]:
    serialized = asdict(config)
    return {
        key: (
            str(value)
            if isinstance(value, Path)
            else list(value)
            if isinstance(value, tuple)
            else value
        )
        for key, value in serialized.items()
    }


def write_best_model_manifest(
    candidate: TrainedCandidate,
    test_metrics: dict[str, float],
    config: TrainingConfig,
) -> Path:
    if candidate.model_type not in MODEL_ARTIFACT_FORMATS:
        raise ValueError(f"Unsupported candidate model type: {candidate.model_type}")
    if not candidate.artifact_path.is_file():
        raise FileNotFoundError(
            f"Selected model artifact does not exist: {candidate.artifact_path}"
        )

    try:
        relative_artifact_path = candidate.artifact_path.resolve().relative_to(
            config.artifact_directory.resolve()
        )
    except ValueError as exc:
        raise ValueError(
            "Selected model artifact must be inside the model output directory."
        ) from exc

    manifest = {
        "schema_version": 1,
        "model_type": candidate.model_type,
        "artifact_format": MODEL_ARTIFACT_FORMATS[candidate.model_type],
        "artifact_path": relative_artifact_path.as_posix(),
        "selection_metric": "validation_macro_f1",
        "validation_metrics": candidate.validation_metrics,
        "test_metrics": test_metrics,
        "label_to_index": LABEL_TO_INDEX,
        "preprocessing": {
            "module": "models.text_preprocessing",
            "function": "prepare_model_text",
        },
        "training_config": serialize_training_config(config),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    config.artifact_directory.mkdir(parents=True, exist_ok=True)
    temporary_path = config.manifest_path.with_suffix(".json.tmp")
    temporary_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    temporary_path.replace(config.manifest_path)
    print(f"Saved best-model manifest to {config.manifest_path}")
    return config.manifest_path


def validate_training_config(config: TrainingConfig) -> None:
    if config.loss not in SUPPORTED_LOSSES:
        raise ValueError(f"Unsupported DNN loss: {config.loss}")
    if config.learning_rate <= 0:
        raise ValueError("learning_rate must be greater than zero.")
    if not 0 <= config.dropout_rate < 1:
        raise ValueError("dropout_rate must be in the range [0, 1).")
    for name in (
        "batch_size",
        "max_epochs",
        "early_stopping_patience",
        "vocabulary_size",
        "sequence_length",
        "embedding_dimension",
        "hidden_units",
        "tfidf_max_features",
        "tfidf_min_df",
        "logistic_max_iter",
    ):
        if getattr(config, name) <= 0:
            raise ValueError(f"{name} must be greater than zero.")

    if not 0 < config.test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1.")
    if not 0 < config.validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1.")
    if config.test_fraction + config.validation_fraction >= 1:
        raise ValueError("The combined validation and test fractions must be below 1.")

    for field_name, expected_suffix in CONFIGURABLE_FILENAMES.items():
        filename = getattr(config, field_name)
        path = Path(filename)
        if (
            not filename
            or path.name != filename
            or path.suffix.lower() != expected_suffix
        ):
            raise ValueError(
                f"{field_name} must be a filename ending in {expected_suffix}."
            )

    filenames = [getattr(config, field_name) for field_name in CONFIGURABLE_FILENAMES]
    if len({filename.casefold() for filename in filenames}) != len(filenames):
        raise ValueError("Each output filename must be unique.")


def build_argument_parser() -> argparse.ArgumentParser:
    defaults = TrainingConfig()
    parser = argparse.ArgumentParser(
        description="Train and compare the Logistic Regression and Sequential DNN models."
    )
    parser.add_argument("--data-path", type=Path, default=defaults.data_path)
    parser.add_argument("--runs-dir", type=Path, default=defaults.runs_dir)
    parser.add_argument("--run-name", default=defaults.run_name)
    parser.add_argument("--learning-rate", type=float, default=defaults.learning_rate)
    parser.add_argument("--loss", choices=SUPPORTED_LOSSES, default=defaults.loss)
    parser.add_argument("--dropout-rate", type=float, default=defaults.dropout_rate)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--max-epochs", type=int, default=defaults.max_epochs)
    parser.add_argument(
        "--embedding-dimension",
        type=int,
        default=defaults.embedding_dimension,
    )
    parser.add_argument("--hidden-units", type=int, default=defaults.hidden_units)
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=defaults.early_stopping_patience,
    )
    parser.add_argument(
        "--vocabulary-size",
        type=int,
        default=defaults.vocabulary_size,
    )
    parser.add_argument(
        "--sequence-length",
        type=int,
        default=defaults.sequence_length,
    )
    parser.add_argument(
        "--tfidf-max-features",
        type=int,
        default=defaults.tfidf_max_features,
    )
    parser.add_argument("--tfidf-min-df", type=int, default=defaults.tfidf_min_df)
    parser.add_argument(
        "--test-fraction",
        type=float,
        default=defaults.test_fraction,
    )
    parser.add_argument(
        "--validation-fraction",
        type=float,
        default=defaults.validation_fraction,
    )
    parser.add_argument(
        "--logistic-max-iter",
        type=int,
        default=defaults.logistic_max_iter,
    )
    parser.add_argument("--random-state", type=int, default=defaults.random_state)
    parser.add_argument(
        "--baseline-filename",
        default=defaults.baseline_filename,
    )
    parser.add_argument("--dnn-filename", default=defaults.dnn_filename)
    parser.add_argument(
        "--manifest-filename",
        dest="manifest_filename",
        default=defaults.manifest_filename,
    )
    parser.add_argument(
        "--run-config-filename",
        default=defaults.run_config_filename,
    )
    parser.add_argument("--metrics-filename", default=defaults.metrics_filename)
    return parser


def parse_training_config(argv: list[str] | None = None) -> TrainingConfig:
    config = TrainingConfig(**vars(build_argument_parser().parse_args(argv)))
    validate_training_config(config)
    return config


def format_run_value(value: float) -> str:
    return format(value, "g").replace("-", "m").replace(".", "p")


def build_run_directory_name(
    config: TrainingConfig,
    timestamp: datetime | None = None,
) -> str:
    prefix = re.sub(r"[^A-Za-z0-9._-]+", "-", config.run_name or "sentiment")
    prefix = prefix.strip("._-")
    if not prefix:
        raise ValueError("run_name must contain at least one usable character.")

    timestamp = timestamp or datetime.now(timezone.utc)
    timestamp_text = timestamp.strftime("%Y%m%dT%H%M%S%fZ")
    return "_".join(
        (
            prefix,
            f"lr-{format_run_value(config.learning_rate)}",
            f"loss-{config.loss}",
            f"batch-{config.batch_size}",
            f"epochs-{config.max_epochs}",
            f"drop-{format_run_value(config.dropout_rate)}",
            timestamp_text,
        )
    )


def create_run_directory(
    config: TrainingConfig,
    timestamp: datetime | None = None,
) -> Path:
    if config.output_dir is not None:
        run_dir = config.output_dir
        if run_dir.exists() and (
            not run_dir.is_dir() or any(run_dir.iterdir())
        ):
            raise FileExistsError(f"Run output directory is not empty: {run_dir}")
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_dir

    config.runs_dir.mkdir(parents=True, exist_ok=True)
    base_name = build_run_directory_name(config, timestamp)
    run_dir = config.runs_dir / base_name
    collision = 1
    while True:
        try:
            run_dir.mkdir()
            return run_dir
        except FileExistsError:
            run_dir = config.runs_dir / f"{base_name}_{collision:02d}"
            collision += 1


def write_json_file(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    temporary_path.replace(path)


def ensure_tensorflow_backend() -> Any:
    try:
        import keras as keras_package
    except ImportError as exc:
        raise RuntimeError(
            "The Sequential DNN requires TensorFlow-backed Keras. "
            "Install the tensorflow package in the active environment."
        ) from exc

    try:
        backend = keras_package.backend.backend()
    except ImportError as exc:
        raise RuntimeError(
            "The TensorFlow backend is unavailable. "
            "Install the tensorflow package in the active environment."
        ) from exc
    if backend != "tensorflow":
        raise RuntimeError(
            f"Keras backend is {backend!r}; set KERAS_BACKEND=tensorflow "
            "before starting Python to train the DNN."
        )
    return keras_package


def main(config: TrainingConfig | None = None) -> Path:
    config = config or parse_training_config()
    validate_training_config(config)
    ensure_tensorflow_backend()
    run_dir = create_run_directory(config)
    config = replace(config, output_dir=run_dir)
    write_json_file(
        config.run_config_path,
        serialize_training_config(config),
    )

    texts, labels = load_dataset(config)
    partitions = make_stratified_split(texts, labels, config)

    print(
        f"Rows: {len(texts)} | train: {len(partitions.x_train)} | "
        f"validation: {len(partitions.x_validation)} | test: {len(partitions.x_test)}"
    )
    print("Training Logistic Regression baseline")
    baseline = train_baseline(partitions, config)
    print("Training Sequential DNN")
    dnn = train_dnn(partitions, config)

    winner = select_best_candidate([baseline, dnn])
    print(
        f"Selected {winner.model_type} by validation macro-F1="
        f"{winner.validation_metrics['macro_f1']:.4f}"
    )
    test_metrics = evaluate_model(
        winner.model_type,
        winner.model,
        partitions.x_test,
        partitions.y_test,
        "Selected model test",
    )
    write_best_model_manifest(winner, test_metrics, config)
    write_json_file(
        config.metrics_path,
        {
            "selection_metric": "validation_macro_f1",
            "candidate_validation_metrics": {
                candidate.model_type: candidate.validation_metrics
                for candidate in (baseline, dnn)
            },
            "selected_model_type": winner.model_type,
            "selected_validation_metrics": winner.validation_metrics,
            "selected_test_metrics": test_metrics,
        },
    )
    print(f"Run outputs saved to {run_dir}")
    return run_dir


if __name__ == "__main__":
    main()