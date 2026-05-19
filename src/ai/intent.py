"""
Intent classifier for Smart Basira.

Routes every user message to the correct response style:

  DIRECT_REQUEST  → full direct answer immediately (default for questions)
  TEACHING_MODE   → structured lesson, still answer-first
  SOCRATIC_MODE   → guided questions ONLY when user explicitly opts in

Priority: explicit SOCRATIC opt-in > TEACHING > DIRECT_REQUEST (default).
"""
from __future__ import annotations

import re
from enum import Enum, auto


class Intent(Enum):
    DIRECT_REQUEST = auto()
    TEACHING_MODE = auto()
    SOCRATIC_MODE = auto()


# User explicitly wants hints / discovery — never assume this by default.
_SOCRATIC_PATTERNS = [
    r"\bsocratic\b",
    r"don'?t (give|tell) me the answer",
    r"guide me (to|through) (find|discover|figure)",
    r"help me figure (it )?out",
    r"just (hints?|clues?)\b",
    r"without (telling|giving) (me )?the answer",
    r"وجهني\s+فقط",
    r"لا تعطيني (الإجابة|الحل)",
    r"سقراط",
    r"اكتشف(ها)?\s+بنفسي",
    r"أسئلة?\s+توجيهية?\s+فقط",
]

# Structured learning request — teach clearly, still deliver content first.
_TEACHING_PATTERNS = [
    r"\bteach me\b",
    r"\bhelp me learn\b",
    r"\blesson on\b",
    r"\bwalk me through\b",
    r"\bcourse on\b",
    r"\bcurriculum\b",
    r"علمني\s+عن",
    r"أريد\s+أتعلم",
    r"درس\s+عن",
    r"خطوات?\s+تعلم",
]

# Direct answer signals — explanations, solutions, roadmaps, fixes.
_DIRECT_PATTERNS = [
    r"\?",
    r"\b(explain|describe|show me|tell me|give me|list|outline)\b",
    r"\b(what is|what are|how do i|how to|how can i|why does|why is)\b",
    r"\b(fix|solve|debug|correct|write|create|build|implement)\b",
    r"\b(roadmap|step[s-]?by[s-]?step|solution|answer|example)\b",
    r"\b(difference between|compare|vs\.?)\b",
    r"\b(اشرح|وضح|اعطني|قول لي|ما هو|ما هي|كيف أ|لماذا)\b",
    r"\b(الفرق|مقارنة|حل|إصلاح|خطوات)\b",
    r"```",
    r"\bdef |\bclass |\bimport ",
    r"\berror:|traceback|exception\b",
    r"\bsyntaxerror|\bnameerror|\btypeerror",
]

# Brief social messages — still DIRECT_REQUEST but tutor uses ultra-short reply.
_CASUAL_PATTERNS = [
    r"^(hi|hello|hey|سلام|أهلا|أهلاً|هاي|هلو|مرحبا|مرحباً|صباح|مساء)\b",
    r"^(thanks|thank you|شكرا|شكراً|ممنون|مشكور|تمام|ok|okay|يسلمو)\b",
    r"^(yes|no|نعم|لا|أيوه|لأ|sure|nope|yep|yup)\b",
    r"^(bye|goodbye|see you|وداعا|مع السلامة|باي)\b",
    r"^(how are you|كيفك|عامل إيه|كيف حالك)\b",
]

_INTENT_TO_STR = {
    Intent.DIRECT_REQUEST: "direct_request",
    Intent.TEACHING_MODE: "teaching_mode",
    Intent.SOCRATIC_MODE: "socratic_mode",
}


def intent_to_str(intent: Intent) -> str:
    return _INTENT_TO_STR[intent]


def is_casual_message(text: str) -> bool:
    """True for greetings/thanks — short direct reply, not a lesson."""
    text_clean = text.strip().lower()
    if len(text_clean.split()) > 5:
        return False
    return any(re.match(pat, text_clean, re.IGNORECASE) for pat in _CASUAL_PATTERNS)


def classify(text: str) -> Intent:
    """
    Classify user input intent.

    Default is DIRECT_REQUEST so questions always get answers, not quizzes.
  """
    text_clean = text.strip().lower()
    if not text_clean:
        return Intent.DIRECT_REQUEST

    for pat in _SOCRATIC_PATTERNS:
        if re.search(pat, text_clean, re.IGNORECASE):
            return Intent.SOCRATIC_MODE

    for pat in _TEACHING_PATTERNS:
        if re.search(pat, text_clean, re.IGNORECASE):
            return Intent.TEACHING_MODE

    for pat in _DIRECT_PATTERNS:
        if re.search(pat, text_clean, re.IGNORECASE):
            return Intent.DIRECT_REQUEST

    # Short non-question chatter
    if is_casual_message(text):
        return Intent.DIRECT_REQUEST

    # Ambiguous → direct helpful answer (NOT Socratic)
    return Intent.DIRECT_REQUEST
