"""Speech text preparation tests."""

from __future__ import annotations

from speech_utils import prepare_text_for_speech


def test_code_block_becomes_speakable() -> None:
    raw = "Here:\n```python\nfor i in range(3):\n    print(i)\n```\nDone."
    out = prepare_text_for_speech(raw)
    assert "code block" in out.lower()
    assert "```" not in out


def test_inline_code_stripped() -> None:
    out = prepare_text_for_speech("Use `print()` here.")
    assert "`" not in out
    assert "print" in out
