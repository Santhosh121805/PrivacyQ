"""Audio/video inference using local ASR and an existing MHText bundle.

The module never trains or fine-tunes a model. It loads only pickle bundles
from the project's models/ directory.
"""

from __future__ import annotations

import argparse
import json
import pickle
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "models"
AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".flac", ".ogg"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm"}
SUPPORTED_EXTENSIONS = AUDIO_EXTENSIONS | VIDEO_EXTENSIONS
DISCLAIMER = "Research prototype. Not a clinical tool."
WRITTEN_POST_WARNING = (
    "The models were trained on written posts and have not been validated on transcribed speech."
)


def _ffmpeg_missing() -> RuntimeError:
    return RuntimeError("ffmpeg is required but was not found on PATH")


def _extract_video_audio(path: Path) -> Path:
    if shutil.which("ffmpeg") is None:
        raise _ffmpeg_missing()
    fd, temp_name = tempfile.mkstemp(prefix="privacyq_", suffix=".wav")
    import os

    os.close(fd)
    temp = Path(temp_name)
    command = [
        "ffmpeg", "-y", "-v", "error", "-i", str(path),
        "-vn", "-ac", "1", "-ar", "16000", "-f", "wav", str(temp),
    ]
    try:
        subprocess.run(command, check=True, capture_output=True)
    except (OSError, subprocess.SubprocessError):
        temp.unlink(missing_ok=True)
        raise
    return temp


def _load_asr_model() -> Any:
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise RuntimeError(
            "faster-whisper is not installed. Install the pinned project dependencies."
        ) from exc
    return WhisperModel("small", device="cpu", compute_type="int8")


def _duration_from_segments(path: Path, segments: list[Any]) -> float:
    if segments:
        ends = [float(getattr(segment, "end", 0.0) or 0.0) for segment in segments]
        if ends:
            return max(ends)
    try:
        import wave

        with wave.open(str(path), "rb") as handle:
            return float(handle.getnframes()) / float(handle.getframerate())
    except (OSError, EOFError):
        return 0.0


def transcribe(path: str | Path, asr_model: Any | None = None) -> tuple[str, dict[str, Any]]:
    """Transcribe an audio/video file locally with faster-whisper."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Media file not found: {source}")
    suffix = source.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported media type '{suffix or '(none)'}'. "
            f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    temp_audio: Path | None = None
    try:
        audio = _extract_video_audio(source) if suffix in VIDEO_EXTENSIONS else source
        if suffix in VIDEO_EXTENSIONS:
            temp_audio = audio

        model = asr_model if asr_model is not None else _load_asr_model()
        segments, info = model.transcribe(
            str(audio), beam_size=5, vad_filter=True,
        )
        segment_list = list(segments)
        text = " ".join(str(getattr(segment, "text", "")).strip() for segment in segment_list).strip()
        language = str(getattr(info, "language", "") or "unknown")
        duration = float(getattr(info, "duration", 0.0) or 0.0)
        if duration <= 0:
            duration = _duration_from_segments(audio, segment_list)
        return text, {"language": language, "duration": duration}
    finally:
        if temp_audio is not None:
            try:
                temp_audio.unlink(missing_ok=True)
            except OSError:
                pass


def load_mhtext_bundle(task: str, model_name: str) -> dict[str, Any]:
    """Load a project-owned bundle; missing names fail with build instructions."""
    if model_name not in ("logreg", "xgboost"):
        raise ValueError("Unsupported model. Choose 'logreg' or 'xgboost'.")
    if task not in ("4class", "3class", "depression_vs_suicidal"):
        raise ValueError(
            "Unsupported task. Choose '4class', '3class', or 'depression_vs_suicidal'."
        )
    filename = MODELS_DIR / f"mhtext_{task}_{model_name}.pkl"
    if not filename.is_file():
        raise FileNotFoundError(
            f"MHText inference bundle missing: {filename}. "
            "Build it with scripts/build_mhtext_inference_model.py "
            f"--model {model_name} --task {task}."
        )
    resolved = filename.resolve()
    try:
        resolved.relative_to(MODELS_DIR.resolve())
    except ValueError as exc:
        raise PermissionError("Pickles may be loaded only from the project's models/ directory.") from exc
    with resolved.open("rb") as handle:
        bundle = pickle.load(handle)
    if not isinstance(bundle, dict) or "model" not in bundle:
        raise ValueError(f"Invalid MHText inference bundle: {filename}")
    required = (
        "model", "label_order", "task", "feature_list", "config_path",
        "feature_config_path", "seed", "training_split", "training_row_count",
        "training_rows_hash", "scaler",
    )
    missing = [key for key in required if key not in bundle]
    if missing:
        raise ValueError(f"Invalid MHText bundle; missing fields: {', '.join(missing)}")
    if bundle["task"] != task:
        raise ValueError(f"Bundle task mismatch: bundle is {bundle['task']}, CLI task is {task}")
    return bundle


def _class_probabilities(model: Any, features: np.ndarray) -> np.ndarray:
    if hasattr(model, "class_scores"):
        scores = np.asarray(model.class_scores(features))
        if np.ndim(scores) == 1:
            scores = scores[:, None]
        if scores.shape[1] == 1:
            positive = 1.0 / (1.0 + np.exp(-np.clip(scores[:, 0], -50, 50)))
            return np.column_stack([1 - positive, positive])
        return scores
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(features), dtype=float)
    if hasattr(model, "decision_function"):
        scores = np.asarray(model.decision_function(features))
        if scores.ndim == 1:
            scores = scores[:, None]
        if scores.shape[1] == 1:
            positive = 1.0 / (1.0 + np.exp(-np.clip(scores[:, 0], -50, 50)))
            return np.column_stack([1 - positive, positive])
        return scores
    raise TypeError("Loaded model does not expose class_scores, predict_proba, or decision_function")


def _normalise_probabilities(scores: np.ndarray) -> np.ndarray:
    values = np.asarray(scores, dtype=float)
    if values.ndim == 1:
        values = values.reshape(1, -1)
    # Decision values are not probabilities. Softmax provides a bounded output,
    # but it must not be described as calibrated.
    if np.any(~np.isfinite(values)):
        raise ValueError("Model returned invalid class scores")
    if np.all((values >= 0.0) & (values <= 1.0)) and np.allclose(values.sum(axis=1), 1.0):
        return values
    shifted = values - values.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def predict_from_media(
    path: str | Path,
    model: str | Mapping[str, Any],
    featurizer: Any | None = None,
    labels: Sequence[str] | None = None,
    asr_model: Any | None = None,
) -> dict[str, Any]:
    """Transcribe media and run an existing MHText bundle."""
    if isinstance(model, str):
        task = "4class"
        if ":" in model:
            model_name, task = model.rsplit(":", 1)
        else:
            model_name = model
            task = "4class"
        # Public name format is model_name/task. CLI supplies both separately.
        bundle = load_mhtext_bundle(task, model_name)
    elif isinstance(model, Mapping):
        bundle = dict(model)
    else:
        raise TypeError("model must be a project bundle name or loaded bundle")

    task = str(bundle["task"])
    model_name = type(bundle["model"]).__name__
    bundle_labels = list(bundle["label_order"])
    if labels is not None and list(labels) != bundle_labels:
        raise ValueError("Caller labels do not match the bundle label order")

    transcript, metadata = transcribe(path, asr_model=asr_model)
    return _predict_from_transcript(transcript, metadata, bundle, featurizer=featurizer)


def _predict_from_transcript(
    transcript: str,
    metadata: Mapping[str, Any],
    bundle: Mapping[str, Any],
    featurizer: Any | None = None,
) -> dict[str, Any]:
    task = str(bundle["task"])
    model_name = type(bundle["model"]).__name__
    bundle_labels = list(bundle["label_order"])
    word_count = len(transcript.split())
    base = {
        "transcript": transcript,
        "language": metadata["language"],
        "duration": metadata["duration"],
        "transcript_word_count": word_count,
        "disclaimer": DISCLAIMER,
        "warning": WRITTEN_POST_WARNING,
    }
    if word_count < 20:
        base["warning"] = "too little speech"
        base["warning_distribution_shift"] = WRITTEN_POST_WARNING
        base["prediction"] = None
        base["class_probabilities"] = None
        return base

    if featurizer is None:
        from src.m3_features.text import MHTextFeaturizer
        from src.m10_exp.common import load_config

        phase_config = load_config(ROOT / str(bundle["feature_config_path"]))
        featurizer = MHTextFeaturizer({
            "embedding": phase_config.get("embedding", {}),
            "emotion": phase_config.get("emotion", {}),
        })
    # Config key for builder script is mhtext_phase3, which does not contain
    # embedding/emotion sections; fall back to the phase2 config.
    if not hasattr(featurizer, "feature_names"):
        raise TypeError("featurizer must be MHTextFeaturizer")

    features = featurizer.transform(transcript).reshape(1, -1)
    if featurizer.feature_names() != bundle["feature_list"]:
        raise ValueError("Featurizer feature order does not match the saved bundle")
    if features.shape[1] != len(bundle["feature_list"]):
        raise ValueError(
            f"Feature mismatch: featurizer produced {features.shape[1]}, "
            f"bundle expects {len(bundle['feature_list'])}"
        )
    scaled = np.nan_to_num(bundle["scaler"].transform(features))
    if bundle.get("pca") is not None:
        scaled = bundle["pca"].transform(scaled)
    probabilities = _normalise_probabilities(
        _class_probabilities(bundle["model"], scaled)
    )[0]
    predicted_index = int(np.argmax(probabilities))
    base["prediction"] = bundle_labels[predicted_index]
    base["class_probabilities"] = {
        label: float(probability)
        for label, probability in zip(bundle_labels, probabilities)
    }
    base["warning_distribution_shift"] = WRITTEN_POST_WARNING
    base["model"] = model_name
    base["task"] = task
    return base


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("file")
    parser.add_argument("--model", required=True, choices=("logreg", "xgboost"))
    parser.add_argument("--task", required=True, choices=("4class", "3class", "depression_vs_suicidal"))
    parser.add_argument("--save-transcript", metavar="PATH")
    parser.add_argument(
        "--signals",
        action="store_true",
        help="Add local exploratory face and voice measurements; no behavioral classification",
    )
    args = parser.parse_args()

    try:
        bundle = load_mhtext_bundle(args.task, args.model)
        if args.signals:
            from src.inference.behavior_signals import (
                SIGNAL_NOTICE,
                analyze_behavior_signals,
                prepared_audio,
            )

            with prepared_audio(args.file) as audio_path:
                transcript, metadata = transcribe(audio_path)
                result = _predict_from_transcript(transcript, metadata, bundle)
                result["behavior_signals"] = analyze_behavior_signals(
                    args.file,
                    transcript,
                    audio_path=audio_path,
                )
                result["signal_notice"] = SIGNAL_NOTICE
        else:
            result = predict_from_media(args.file, bundle)
        if args.save_transcript:
            save_path = Path(args.save_transcript)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            save_path.write_text(result["transcript"], encoding="utf-8")
        print(json.dumps(result, ensure_ascii=False))
    except (FileNotFoundError, RuntimeError, ValueError, PermissionError, subprocess.SubprocessError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    main()
