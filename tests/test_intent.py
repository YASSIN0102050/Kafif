"""Intent classifier and routing tests."""

from __future__ import annotations

from unittest.mock import MagicMock

from ai.intent import Intent, classify, is_casual_message
from ai.tutor import SocraticTutor, TutorContext


def test_classify_direct_by_default() -> None:
    assert classify("How do Python loops work?") == Intent.DIRECT_REQUEST
    assert classify("Explain lists vs tuples") == Intent.DIRECT_REQUEST
    assert classify("Give me a roadmap to learn Python") == Intent.DIRECT_REQUEST
    assert classify("def broken(:") == Intent.DIRECT_REQUEST


def test_classify_socratic_only_when_explicit() -> None:
    assert classify("Use the Socratic method, don't give me the answer") == Intent.SOCRATIC_MODE
    assert classify("وجهني فقط بدون الحل") == Intent.SOCRATIC_MODE


def test_classify_teaching_mode() -> None:
    assert classify("Teach me about Python loops") == Intent.TEACHING_MODE
    assert classify("علمني عن الدوال") == Intent.TEACHING_MODE


def test_casual_is_direct_not_socratic() -> None:
    assert classify("Hello!") == Intent.DIRECT_REQUEST
    assert is_casual_message("Hello!")


def test_direct_reply_does_not_ask_first_offline() -> None:
    tutor = SocraticTutor()
    tutor._client = None
    tutor._ollama = MagicMock()
    tutor._ollama.is_available.return_value = False

    ctx = TutorContext(
        user_text="How do Python loops work?",
        curriculum_hint="test",
        cognitive_load_index=0.2,
        frustration_probability=0.1,
        recalled_memories=[],
        top_topic="loops",
        session_turn_count=1,
    )
    reply = tutor.generate_reply(ctx)
    first_sentence = reply.split(".")[0]
    assert "?" not in first_sentence
    assert "for loop" in reply.lower() or "repeat" in reply.lower() or "while" in reply.lower()


def test_socratic_offline_allows_question() -> None:
    tutor = SocraticTutor()
    tutor._client = None
    tutor._ollama = MagicMock()
    tutor._ollama.is_available.return_value = False

    ctx = TutorContext(
        user_text="Guide me socratically, don't give me the answer about loops",
        curriculum_hint="test",
        cognitive_load_index=0.2,
        frustration_probability=0.1,
        recalled_memories=[],
        top_topic="loops",
        session_turn_count=1,
        intent="socratic_mode",
    )
    reply = tutor.generate_reply(ctx)
    assert "?" in reply
