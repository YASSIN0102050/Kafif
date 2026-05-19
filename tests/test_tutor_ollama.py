"""Ollama backend unit tests (no live server required)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from ai.tutor import OllamaBackend, SocraticTutor, TutorContext


def test_ollama_unavailable_by_default() -> None:
    backend = OllamaBackend()
    with patch("urllib.request.urlopen", side_effect=OSError("offline")):
        assert backend.is_available() is False


def test_socratic_tutor_has_ollama() -> None:
    tutor = SocraticTutor()
    assert hasattr(tutor, "_ollama")


def test_offline_fallback_when_no_client() -> None:
    tutor = SocraticTutor()
    tutor._client = None
    tutor._ollama = MagicMock()
    tutor._ollama.is_available.return_value = False

    ctx = TutorContext(
        user_text="How do Python loops work?",
        curriculum_hint="loops",
        cognitive_load_index=0.3,
        frustration_probability=0.1,
        recalled_memories=[],
        top_topic="loops",
        session_turn_count=1,
    )
    reply = tutor.generate_reply(ctx)
    assert "loop" in reply.lower()
