"""Domain detection and routing tests."""

from __future__ import annotations

from unittest.mock import MagicMock

from ai.domain import Domain, detect_domain
from ai.routing import analyze_message
from ai.tutor import SocraticTutor, TutorContext


def test_detect_game_design() -> None:
    assert detect_domain("How do I design engaging game mechanics?") == Domain.GAME_DESIGN


def test_detect_psychology() -> None:
    assert detect_domain("Explain motivation in psychology") == Domain.PSYCHOLOGY


def test_detect_programming_with_code() -> None:
    assert detect_domain("def broken(:") == Domain.PROGRAMMING


def test_general_not_forced_to_programming() -> None:
    assert detect_domain("What is photosynthesis?") == Domain.SCIENCE


def test_game_design_fallback_not_coding() -> None:
    tutor = SocraticTutor()
    tutor._client = None
    tutor._ollama = MagicMock()
    tutor._ollama.is_available.return_value = False

    ctx = TutorContext(
        user_text="What makes a good level design for a platformer game?",
        curriculum_hint="placeholder",
        cognitive_load_index=0.2,
        frustration_probability=0.1,
        recalled_memories=[],
        top_topic=None,
        session_turn_count=1,
    )
    reply = tutor.generate_reply(ctx)
    low = reply.lower()
    assert "syntax" not in low
    assert "traceback" not in low
    assert "def " not in low or "game" in low or "player" in low or "mechanic" in low


def test_analyze_message_sets_curriculum() -> None:
    a = analyze_message("Explain cognitive bias in psychology")
    assert a.domain == Domain.PSYCHOLOGY
    assert a.intent_str == "direct_request"
    assert "Psychology" in a.curriculum_hint or "psychology" in a.curriculum_hint.lower()
