"""Train reproducible classical and Sequential DNN sentiment models."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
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
MODEL_ARTIFACT_FORMATS = {
    "logistic_regression": "joblib",
    "sequential_dnn": "keras",
}


@dataclass(frozen=True)
class TrainingConfig:
    data_path: Path = REPO_ROOT / "data" / "master_training_dataset.csv"
    output_dir: Path = REPO_ROOT / "models"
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
    batch_size: int = 64
    max_epochs: int = 20
    early_stopping_patience: int = 3

    @property
    def baseline_path(self) -> Path:
        return self.output_dir / "baseline_logreg.joblib"

    @property
    def dnn_path(self) -> Path:
        return self.output_dir / "sentiment_dnn.keras"

    @property
    def manifest_path(self) -> Path:
        return self.output_dir / "best_model.json"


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
    config.output_dir.mkdir(parents=True, exist_ok=True)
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
        loss=keras_package.losses.SparseCategoricalCrossentropy(),
        metrics=[
            keras_package.metrics.SparseCategoricalAccuracy(name="accuracy")
        ],
    )
    return model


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
        partitions.y_train,
        validation_data=(partitions.x_validation, partitions.y_validation),
        epochs=config.max_epochs,
        batch_size=config.batch_size,
        class_weight=class_weight,
        callbacks=callbacks,
        verbose=1,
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
    config.output_dir.mkdir(parents=True, exist_ok=True)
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
            config.output_dir.resolve()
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

    config.output_dir.mkdir(parents=True, exist_ok=True)
    temporary_path = config.manifest_path.with_suffix(".json.tmp")
    temporary_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    temporary_path.replace(config.manifest_path)
    print(f"Saved best-model manifest to {config.manifest_path}")
    return config.manifest_path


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


def main(config: TrainingConfig = TrainingConfig()) -> None:
    ensure_tensorflow_backend()
    config.output_dir.mkdir(parents=True, exist_ok=True)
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


if __name__ == "__main__":
    main()