"""Load the selected sentiment model and predict from raw text."""

import builtins
import json
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

import joblib
import numpy as np

from .text_preprocessing import prepare_model_text


MODEL_DIR = Path(__file__).resolve().parent
LABEL_TO_INDEX = {"negative": 0, "neutral": 1, "positive": 2}
INDEX_TO_LABEL = {index: label for label, index in LABEL_TO_INDEX.items()}
SUPPORTED_MODELS = {
    "logistic_regression": "joblib",
    "sequential_dnn": "keras",
}


@dataclass(frozen=True)
class LoadedBestModel:
    model_type: str
    model: Any
    manifest: dict[str, Any]


def load_best_model(
    manifest_path: Path = MODEL_DIR / "best_model.json",
) -> LoadedBestModel:
    """Load a trusted local artifact using the model type in its manifest."""
    manifest_path = Path(manifest_path)
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid best-model manifest: {manifest_path}") from exc

    if not isinstance(manifest, dict):
        raise ValueError("Best-model manifest must contain a JSON object.")

    model_type = manifest.get("model_type")
    if model_type not in SUPPORTED_MODELS:
        raise ValueError(f"Unsupported model type in manifest: {model_type!r}")
    if manifest.get("artifact_format") != SUPPORTED_MODELS[model_type]:
        raise ValueError("Model type and artifact format in manifest do not match.")
    if manifest.get("label_to_index") != LABEL_TO_INDEX:
        raise ValueError("Manifest label mapping does not match the inference contract.")

    artifact_value = manifest.get("artifact_path")
    if not isinstance(artifact_value, str) or not artifact_value:
        raise ValueError("Manifest must provide a relative artifact_path.")
    relative_artifact_path = Path(artifact_value)
    if relative_artifact_path.is_absolute():
        raise ValueError("Manifest artifact_path must be relative to the manifest.")

    artifact_path = (manifest_path.parent / relative_artifact_path).resolve()
    try:
        artifact_path.relative_to(manifest_path.parent.resolve())
    except ValueError as exc:
        raise ValueError("Manifest artifact_path must stay beside the manifest.") from exc
    if not artifact_path.is_file():
        raise FileNotFoundError(f"Selected model artifact does not exist: {artifact_path}")

    if model_type == "logistic_regression":
        model = joblib.load(artifact_path)
    else:
        model = load_keras_model(artifact_path)
    return LoadedBestModel(model_type=model_type, model=model, manifest=manifest)


@contextmanager
def _utf8_text_open() -> Iterator[None]:
    """Work around Keras IndexLookup.load_assets opening UTF-8 vocabulary.txt without encoding on Windows cp1252."""
    original_open = builtins.open

    def utf8_open(file: Any, mode: str = "r", buffering: int = -1, encoding: str | None = None, *args: Any, **kwargs: Any) -> Any:
        if "b" not in mode and encoding is None:
            encoding = "utf-8"
        return original_open(file, mode, buffering, encoding, *args, **kwargs)

    builtins.open = utf8_open  # type: ignore[assignment]
    try:
        yield
    finally:
        builtins.open = original_open


def load_keras_model(artifact_path: Path) -> Any:
    try:
        import keras
    except ImportError as exc:
        raise RuntimeError(
            "Loading the selected DNN requires TensorFlow-backed Keras. "
            "Install the tensorflow package in the active environment."
        ) from exc
    if keras.backend.backend() != "tensorflow":
        raise RuntimeError("The selected DNN requires the TensorFlow Keras backend.")
    with _utf8_text_open():
        return keras.models.load_model(artifact_path)


def predict_sentiment(
    selected: LoadedBestModel,
    texts: str | Sequence[str],
) -> list[dict[str, Any]]:
    """Return labels and class probabilities for one or more raw text inputs."""
    inputs = [texts] if isinstance(texts, str) else list(texts)
    if not inputs:
        raise ValueError("At least one text input is required.")
    if any(not isinstance(text, str) for text in inputs):
        raise TypeError("Every prediction input must be a string.")

    prepared_texts = np.asarray(
        [prepare_model_text(text) for text in inputs],
        dtype=object,
    )
    if selected.model_type == "logistic_regression":
        probabilities = selected.model.predict_proba(prepared_texts)
        classes = list(selected.model.named_steps["clf"].classes_)
        class_order = [classes.index(index) for index in range(len(LABEL_TO_INDEX))]
        probabilities = probabilities[:, class_order]
    elif selected.model_type == "sequential_dnn":
        probabilities = selected.model.predict(prepared_texts, verbose=0)
    else:
        raise ValueError(f"Unsupported loaded model type: {selected.model_type}")

    probabilities = np.asarray(probabilities)
    expected_shape = (len(inputs), len(LABEL_TO_INDEX))
    if probabilities.shape != expected_shape:
        raise ValueError(
            f"Model returned probability shape {probabilities.shape}; "
            f"expected {expected_shape}."
        )
    if not np.isfinite(probabilities).all():
        raise ValueError("Model returned non-finite class probabilities.")

    results = []
    for row in probabilities:
        predicted_index = int(np.argmax(row))
        results.append(
            {
                "label": INDEX_TO_LABEL[predicted_index],
                "class_probabilities": {
                    label: float(row[index])
                    for label, index in LABEL_TO_INDEX.items()
                },
            }
        )
    return results
