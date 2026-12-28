"""Exploratory behavioral-signal measurements; no mental-health labels."""

from contextlib import contextmanager
from pathlib import Path
import json
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import pytest

from src.inference.behavior_signals import (
    SIGNAL_NOTICE,
    analyze_behavior_signals,
    analyze_face_video,
    analyze_voice_audio,
)


class Landmark:
    def __init__(self, x: float = 0.5, y: float = 0.5):
        self.x = x
        self.y = y


def _landmarks(nose_x: float, eye_open: bool) -> list[Landmark]:
    points = [Landmark() for _ in range(478)]
    points[1] = Landmark(nose_x, 0.5)
    points[234] = Landmark(0.3, 0.5)
    points[454] = Landmark(0.7, 0.5)
    points[13] = Landmark(0.5, 0.5)
    points[14] = Landmark(0.5, 0.5)
    points[61] = Landmark(0.45, 0.45)
    points[291] = Landmark(0.55, 0.45)

    eye_delta = 0.03 if eye_open else 0.005
    for left, right, upper_a, upper_b, lower_b, lower_a in (
        (33, 133, 160, 158, 153, 144),
        (362, 263, 385, 387, 373, 380),
    ):
        base_x = 0.3 if left == 33 else 0.6
        points[left] = Landmark(base_x, 0.5)
        points[right] = Landmark(base_x + 0.1, 0.5)
        points[upper_a] = Landmark(base_x + 0.03, 0.5 - eye_delta)
        points[upper_b] = Landmark(base_x + 0.07, 0.5 - eye_delta)
        points[lower_b] = Landmark(base_x + 0.07, 0.5 + eye_delta)
        points[lower_a] = Landmark(base_x + 0.03, 0.5 + eye_delta)
    return points


class FakeCapture:
    def __init__(self, frames):
        self.frames = frames
        self.index = 0

    def isOpened(self):
        return True

    def get(self, prop):
        import cv2

        if prop == cv2.CAP_PROP_FPS:
            return 5.0
        if prop == cv2.CAP_PROP_FRAME_COUNT:
            return float(len(self.frames))
        return 0.0

    def read(self):
        if self.index >= len(self.frames):
            return False, None
        frame = self.frames[self.index]
        self.index += 1
        return True, frame

    def release(self):
        pass


class FakeFaceMesh:
    def __init__(self):
        self.results = [
            SimpleNamespace(multi_face_landmarks=[SimpleNamespace(landmark=_landmarks(0.50, True))]),
            SimpleNamespace(multi_face_landmarks=[SimpleNamespace(landmark=_landmarks(0.51, False))]),
            SimpleNamespace(multi_face_landmarks=[SimpleNamespace(landmark=_landmarks(0.52, True))]),
        ]
        self.index = 0

    def process(self, _frame):
        result = self.results[self.index]
        self.index += 1
        return result


def test_face_metrics_with_mocked_detector(tmp_path, monkeypatch):
    import cv2

    video = tmp_path / "fake.mp4"
    video.write_bytes(b"test")
    frames = [np.zeros((4, 4, 3), dtype=np.uint8) for _ in range(3)]
    monkeypatch.setattr(cv2, "VideoCapture", lambda _path: FakeCapture(frames))

    result = analyze_face_video(video, detector=FakeFaceMesh())

    assert result["face_frame_fraction"] == 1.0
    assert result["head_motion_magnitude_per_second"] > 0
    assert result["detectable_blink_rate_per_minute"] > 0
    assert result["mean_smile_proxy_score"] > 0
    assert result["mean_neutral_proxy_score"] == 0.0
    assert result["mean_frown_proxy_score"] == 0.0


def test_voice_metrics_use_waveform_and_transcript(tmp_path, monkeypatch):
    import librosa

    audio = tmp_path / "mock.wav"
    audio.write_bytes(b"placeholder")
    monkeypatch.setattr(librosa, "load", lambda *a, **k: (np.ones(32000, dtype=np.float32), 16000))
    monkeypatch.setattr(
        librosa.feature,
        "rms",
        lambda **kwargs: np.asarray([[0.0, 0.2, 0.1]], dtype=np.float32),
    )
    monkeypatch.setattr(
        librosa,
        "pyin",
        lambda *a, **k: (np.asarray([100.0, np.nan, 150.0]), None, None),
    )

    result = analyze_voice_audio(audio, "two words")

    assert result["rms_loudness_mean"] == pytest.approx(0.1)
    assert result["rms_loudness_max"] == pytest.approx(0.2)
    assert result["pitch_mean_hz"] == pytest.approx(125.0)
    assert result["pitch_variability_hz"] == pytest.approx(25.0)
    assert result["speech_rate_words_per_minute"] == pytest.approx(60.0)
    assert result["pause_ratio"] == pytest.approx(1 / 3)


def test_audio_only_has_no_face_measurements(tmp_path, monkeypatch):
    audio = tmp_path / "clip.wav"
    audio.write_bytes(b"placeholder")
    voice = {
        "rms_loudness_mean": 0.1,
        "rms_loudness_max": 0.2,
        "pitch_mean_hz": None,
        "pitch_variability_hz": None,
        "speech_rate_words_per_minute": 0.0,
        "pause_ratio": 1.0,
    }
    monkeypatch.setattr(
        "src.inference.behavior_signals.analyze_voice_audio",
        lambda *_: voice,
    )

    result = analyze_behavior_signals(audio, "", audio_path=audio)

    assert result == {"face_signals": None, "voice_signals": voice}
    assert SIGNAL_NOTICE.endswith("Facial expression does not reliably indicate inner state.")


def test_signals_cli_keeps_short_transcript_guard(monkeypatch, capsys):
    import src.inference.behavior_signals as behavior_signals
    import src.inference.media_input as media_input

    @contextmanager
    def fake_prepared_audio(_path):
        yield Path("unused.wav")

    bundle = {
        "model": object(),
        "label_order": ["Normal", "Anxiety", "Depression", "Suicidal"],
        "task": "4class",
    }
    monkeypatch.setattr(media_input, "load_mhtext_bundle", lambda *_: bundle)
    monkeypatch.setattr(media_input, "transcribe", lambda *_: (
        "one short phrase", {"language": "en", "duration": 2.0}
    ))
    monkeypatch.setattr(behavior_signals, "prepared_audio", fake_prepared_audio)
    monkeypatch.setattr(
        behavior_signals,
        "analyze_behavior_signals",
        lambda *_args, **_kwargs: {"face_signals": None, "voice_signals": {}},
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["media_input", "clip.wav", "--model", "logreg", "--task", "4class", "--signals"],
    )

    media_input.main()
    result = json.loads(capsys.readouterr().out)

    assert result["warning"] == "too little speech"
    assert result["prediction"] is None
    assert result["class_probabilities"] is None
    assert result["behavior_signals"] == {"face_signals": None, "voice_signals": {}}
    assert result["signal_notice"] == SIGNAL_NOTICE


def test_synthetic_silent_video_integration(tmp_path):
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip("ffmpeg is required for the synthetic-video integration test")

    video = tmp_path / "synthetic_silence.mp4"
    subprocess.run(
        [
            ffmpeg, "-y", "-v", "error",
            "-f", "lavfi", "-i", "color=c=black:s=160x120:r=5:d=3",
            "-f", "lavfi", "-i", "anullsrc=channel_layout=mono:sample_rate=16000",
            "-c:v", "mpeg4", "-c:a", "aac", "-t", "3", "-shortest", str(video),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    temp_root = Path(tempfile.gettempdir())
    before = {path.resolve() for path in temp_root.glob("privacyq_*.wav")}

    result = analyze_behavior_signals(video, "")

    after = {path.resolve() for path in temp_root.glob("privacyq_*.wav")}
    assert result["face_signals"]["face_frame_fraction"] == 0.0
    assert result["voice_signals"]["rms_loudness_mean"] == pytest.approx(0.0, abs=1e-4)
    assert result["voice_signals"]["pause_ratio"] == pytest.approx(1.0)
    assert not (after - before)
