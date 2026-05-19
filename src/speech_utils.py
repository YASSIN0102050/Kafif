"""
Server-side text cleaning for TTS (mirrors browser logic for consistency).
"""
from __future__ import annotations

import re


def prepare_text_for_speech(raw: str) -> str:
    """Convert markdown/code-heavy tutor replies into speakable plain text."""
    if not raw:
        return ""

    t = raw

    def _code_block(m: re.Match[str]) -> str:
        lang = (m.group(1) or "Python").strip() or "Python"
        code = m.group(2).strip()
        lines = [ln for ln in code.splitlines() if ln.strip()][:4]
        preview = " ".join(lines).replace("\n", " ")
        if len(preview) > 160:
            preview = preview[:160] + "…"
        snippet = preview or "empty"
        return f"{lang} code block starting. {snippet}. Code block ended."

    t = re.sub(r"```(\w*)\n?([\s\S]*?)```", _code_block, t, flags=re.IGNORECASE)
    t = re.sub(r"`([^`]+)`", r" \1 ", t)
    t = re.sub(r"^#{1,6}\s+", "", t, flags=re.MULTILINE)
    t = re.sub(r"\*\*([^*]+)\*\*", r"\1", t)
    t = re.sub(r"\*([^*]+)\*", r"\1", t)
    t = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", t)
    t = re.sub(r"^[\*\-•]\s+", "", t, flags=re.MULTILINE)
    t = re.sub(r"[|_~>#]", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    t = re.sub(r"\s{2,}", " ", t)
    return t.strip()
