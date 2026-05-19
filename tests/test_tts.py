"""TTS engine smoke tests."""

from __future__ import annotations

from audio.tts import LocalTTS, TTSEngine, TTSConfig


def test_tts_engine_init() -> None:
    engine = TTSEngine(lang="ar")
    assert engine.lang == "ar"


def test_local_tts_backward_compat() -> None:
    tts = LocalTTS(TTSConfig())
    assert tts.config.rate == 185
