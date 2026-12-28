"""Local, exploratory face-landmark and voice measurements.

These are descriptive signal measurements, not indicators of inner state.
Frames and extracted audio are handled in memory or temporary files only.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from src.inference.media_input import (
    AUDIO_EXTENSIONS,
    VIDEO_EXTENSIONS,
    _extract_video_audio,
)

SIGNAL_NOTICE = (
    "Exploratory descriptive signals. No mental-health classification or diagnosis is made. "
    "Facial expression does not reliably indicate inner state."
)
SAMPLE_FPS = 5.0
PAUSE_RMS_THRESHOLD = 0.01


@contextmanager
def prepared_audio(path: str | Path) -> Iterator[Path]:
    """Yield the original audio or one temporary WAV extracted from a video."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Media file not found: {source}")
    suffix = source.suffix.lower()
    if suffix in AUDIO_EXTENSIONS:
        yield source
        return
    if suffix not in VIDEO_EXTENSIONS:
        raise ValueError(f"Unsupported media type for behavioral signals: {suffix or '(none)'}")

    extracted = _extract_video_audio(source)
    try:
        yield extracted
    finally:
        extracted.unlink(missing_ok=True)


def _distance(point_a: Any, point_b: Any) -> float:
    return float(np.hypot(float(point_a.x) - float(point_b.x), float(point_a.y) - float(point_b.y)))


def _eye_aspect_ratio(landmarks: list[Any], indices: tuple[int, int, int, int, int, int]) -> float:
    first, upper_a, upper_b, fourth, lower_b, lower_a = (landmarks[i] for i in indices)
    horizontal = _distance(first, fourth)
    if horizontal <= 1e-8:
        return 0.0
    return (_distance(upper_a, lower_a) + _distance(upper_b, lower_b)) / (2.0 * horizontal)


def _face_mesh_detector():
    try:
        import mediapipe as mp
    except ImportError as exc:
        raise RuntimeError("MediaPipe is required for --signals face measurements") from exc

    return mp.solutions.face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )


def analyze_face_video(
    path: str | Path,
    detector: Any | None = None,
    sample_fps: float = SAMPLE_FPS,
) -> dict[str, float | None]:
    """Measure face landmarks on frames sampled at up to five frames per second."""
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("OpenCV is required by MediaPipe for video frame decoding") from exc
    if sample_fps <= 0:
        raise ValueError("sample_fps must be positive")

    own_detector = detector is None
    face_mesh = detector if detector is not None else _face_mesh_detector()
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        if own_detector:
            face_mesh.close()
        raise ValueError(f"Could not open video for face analysis: {path}")

    sampled_frames = 0
    detected_frames = 0
    frame_index = 0
    timestamps: list[float] = []
    head_positions: list[tuple[float, float, float, float]] = []
    smile_scores: list[float] = []
    neutral_scores: list[float] = []
    frown_scores: list[float] = []
    blink_events = 0
    eye_closed = False
    source_fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    frame_count = float(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
    frame_step = max(1, int(round(source_fps / sample_fps))) if source_fps > 0 else 1
    video_duration = frame_count / source_fps if frame_count > 0 and source_fps > 0 else 0.0

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame_index % frame_step == 0:
                timestamp = frame_index / source_fps if source_fps > 0 else sampled_frames / sample_fps
                sampled_frames += 1
                timestamps.append(timestamp)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = face_mesh.process(rgb)
                faces = getattr(result, "multi_face_landmarks", None) or []
                if faces:
                    landmarks = faces[0].landmark
                    detected_frames += 1
                    left = landmarks[234]
                    right = landmarks[454]
                    face_width = max(_distance(left, right), 1e-8)
                    nose = landmarks[1]
                    head_positions.append((timestamp, float(nose.x), float(nose.y), face_width))

                    eye_ratio = (
                        _eye_aspect_ratio(landmarks, (33, 160, 158, 133, 153, 144))
                        + _eye_aspect_ratio(landmarks, (362, 385, 387, 263, 373, 380))
                    ) / 2.0
                    if eye_ratio < 0.20 and not eye_closed:
                        blink_events += 1
                        eye_closed = True
                    elif eye_ratio > 0.23:
                        eye_closed = False

                    mouth_center_y = (float(landmarks[13].y) + float(landmarks[14].y)) / 2.0
                    mouth_corner_y = (float(landmarks[61].y) + float(landmarks[291].y)) / 2.0
                    lift = (mouth_center_y - mouth_corner_y) / face_width
                    smile = float(np.clip((lift - 0.01) * 25.0, 0.0, 1.0))
                    frown = float(np.clip((-lift - 0.01) * 25.0, 0.0, 1.0))
                    smile_scores.append(smile)
                    frown_scores.append(frown)
                    neutral_scores.append(float(max(0.0, 1.0 - smile - frown)))
            frame_index += 1
    finally:
        capture.release()
        if own_detector:
            face_mesh.close()

    if sampled_frames == 0:
        raise ValueError(f"No video frames could be read for face analysis: {path}")
    if video_duration <= 0 and timestamps:
        video_duration = timestamps[-1] + (1.0 / source_fps if source_fps > 0 else 1.0 / sample_fps)

    motion = []
    for previous, current in zip(head_positions, head_positions[1:]):
        dt = current[0] - previous[0]
        if dt > 0:
            scale = (previous[3] + current[3]) / 2.0
            distance = float(np.hypot(current[1] - previous[1], current[2] - previous[2]))
            motion.append(distance / scale / dt)

    return {
        "face_frame_fraction": detected_frames / sampled_frames,
        "head_motion_magnitude_per_second": float(np.mean(motion)) if motion else None,
        "detectable_blink_rate_per_minute": (
            float(blink_events * 60.0 / video_duration) if video_duration > 0 else None
        ),
        "mean_smile_proxy_score": float(np.mean(smile_scores)) if smile_scores else None,
        "mean_neutral_proxy_score": float(np.mean(neutral_scores)) if neutral_scores else None,
        "mean_frown_proxy_score": float(np.mean(frown_scores)) if frown_scores else None,
    }


def analyze_voice_audio(audio_path: str | Path, transcript: str) -> dict[str, float | None]:
    """Extract waveform-level descriptive voice measurements without saving audio."""
    try:
        import librosa
    except ImportError as exc:
        raise RuntimeError("librosa is required for --signals voice measurements") from exc

    waveform, sample_rate = librosa.load(str(audio_path), sr=16000, mono=True)
    waveform = np.asarray(waveform, dtype=np.float32)
    duration = float(waveform.size / sample_rate) if sample_rate else 0.0
    words = len(str(transcript).split())
    if waveform.size == 0 or duration <= 0:
        return {
            "rms_loudness_mean": None,
            "rms_loudness_max": None,
            "pitch_mean_hz": None,
            "pitch_variability_hz": None,
            "speech_rate_words_per_minute": None,
            "pause_ratio": None,
        }

    rms = librosa.feature.rms(y=waveform, frame_length=1024, hop_length=512)[0]
    if rms.size:
        pause_ratio = float(np.mean(rms <= PAUSE_RMS_THRESHOLD))
        mean_rms = float(np.mean(rms))
        max_rms = float(np.max(rms))
    else:
        pause_ratio, mean_rms, max_rms = None, None, None

    pitch_mean = None
    pitch_variability = None
    if waveform.size >= 2048 and float(np.max(np.abs(waveform))) > 1e-5:
        f0, _, _ = librosa.pyin(
            waveform,
            fmin=65.0,
            fmax=500.0,
            sr=sample_rate,
            frame_length=2048,
            hop_length=512,
        )
        voiced_pitch = np.asarray(f0, dtype=float)
        voiced_pitch = voiced_pitch[np.isfinite(voiced_pitch)]
        if voiced_pitch.size:
            pitch_mean = float(np.mean(voiced_pitch))
            pitch_variability = float(np.std(voiced_pitch))

    return {
        "rms_loudness_mean": mean_rms,
        "rms_loudness_max": max_rms,
        "pitch_mean_hz": pitch_mean,
        "pitch_variability_hz": pitch_variability,
        "speech_rate_words_per_minute": float(words * 60.0 / duration),
        "pause_ratio": pause_ratio,
    }


def analyze_behavior_signals(
    path: str | Path,
    transcript: str,
    audio_path: str | Path | None = None,
    face_detector: Any | None = None,
) -> dict[str, Any]:
    """Return descriptive face and voice signal values for supported media."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Media file not found: {source}")
    suffix = source.suffix.lower()
    if suffix not in AUDIO_EXTENSIONS | VIDEO_EXTENSIONS:
        raise ValueError(f"Unsupported media type for behavioral signals: {suffix or '(none)'}")

    face = analyze_face_video(source, detector=face_detector) if suffix in VIDEO_EXTENSIONS else None
    if audio_path is not None:
        voice = analyze_voice_audio(audio_path, transcript)
    else:
        with prepared_audio(source) as prepared:
            voice = analyze_voice_audio(prepared, transcript)
    return {"face_signals": face, "voice_signals": voice}
