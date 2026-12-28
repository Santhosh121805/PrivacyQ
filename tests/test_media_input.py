"""Media input guardrails and synthetic-audio smoke tests."""

from pathlib import Path
import wave

import numpy as np
import pytest

from src.inference.media_input import (
    DISCLAIMER,
    WRITTEN_POST_WARNING,
    predict_from_media,
    transcribe,
)


class FakeSegment:
    def __init__(self, text: str, end: float = 1.0):
        self.text = text
        self.end = end


class FakeInfo:
    language = "en"
    duration = 1.0


class FakeAsr:
    def __init__(self, text: str):
        self.text = text

    def transcribe(self, path, **kwargs):
        assert kwargs["vad_filter"] is True
        return iter([FakeSegment(self.text)]), FakeInfo()


def test_extension_handling(tmp_path):
    bad = tmp_path / "clip.txt"
    bad.write_text("not media", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported media type"):
        transcribe(bad, FakeAsr("hello"))


def test_short_transcript_guard(monkeypatch):
    monkeypatch.setattr(
        "src.inference.media_input.transcribe",
        lambda *a, **k: ("too short", {"language": "en", "duration": 1.0}),
    )
    bundle = {
        "model": object(),
        "label_order": ["Normal", "Anxiety", "Depression", "Suicidal"],
        "task": "4class",
        "feature_list": [],
        "config_path": "configs/mhtext_phase3.yaml",
        "seed": 2026,
        "training_rows_hash": "test",
        "scaler": object(),
        "pca": None,
    }
    result = predict_from_media("unused.wav", bundle)
    assert result["warning"] == "too little speech"
    assert result["class_probabilities"] is None
    assert result["prediction"] is None
    assert result["disclaimer"] == DISCLAIMER
    assert result["warning_distribution_shift"] == WRITTEN_POST_WARNING


def test_video_temp_audio_cleanup(tmp_path, monkeypatch):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"not real video")
    temp = tmp_path / "extracted.wav"
    temp.write_bytes(b"wav")

    monkeypatch.setattr(
        "src.inference.media_input._extract_video_audio",
        lambda path: temp,
    )
    text, meta = transcribe(video, FakeAsr("words " * 20))
    assert text
    assert not temp.exists()
    assert meta["language"] == "en"


def test_synthetic_wav_integration(tmp_path):
    wav = tmp_path / "synthetic.wav"
    with wave.open(str(wav), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(np.zeros(1600, dtype=np.int16).tobytes())

    text, meta = transcribe(wav, FakeAsr(" ".join(["speech"] * 20)))
    assert len(text.split()) == 20
    assert meta["language"] == "en"
    assert meta["duration"] >= 0
