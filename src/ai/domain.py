"""
Domain detector for Smart Basira.

Classifies the subject area BEFORE generating a response so the tutor
does not treat every question as programming/debugging.
"""
from __future__ import annotations

import re
from enum import Enum, auto


class Domain(Enum):
    PROGRAMMING = auto()
    GAME_DESIGN = auto()
    PSYCHOLOGY = auto()
    SCIENCE = auto()
    EDUCATION = auto()
    GENERAL = auto()


_DOMAIN_KEYWORDS: dict[Domain, list[str]] = {
    Domain.PROGRAMMING: [
        r"\bpython\b",
        r"\bjavascript\b",
        r"\bcode\b",
        r"\bcoding\b",
        r"\bprogramming\b",
        r"\bdebug\b",
        r"\balgorithm\b",
        r"\bapi\b",
        r"\bdef\b",
        r"\bclass\b",
        r"\bimport\b",
        r"\btraceback\b",
        r"\bsyntax\s*error\b",
        r"\bvariable\b",
        r"\bfunction\b",
        r"\bloop\b",
        r"\barray\b",
        r"\bبرمجة\b",
        r"\bكود\b",
        r"\bبايثون\b",
    ],
    Domain.GAME_DESIGN: [
        r"\bgame\s*design\b",
        r"\bgameplay\b",
        r"\bgame\s+mechanic",
        r"\blevel\s+design\b",
        r"\bplayer\s+experience\b",
        r"\bnpc\b",
        r"\bquest\s+design\b",
        r"\bunity\b",
        r"\bunreal\b",
        r"\bgamedev\b",
        r"\bboard\s+game\b",
        r"\bتصميم\s+ألعاب\b",
        r"\bلعبة\b",
        r"\bميكانيك\b",
        r"\bgame\b",
    ],
    Domain.PSYCHOLOGY: [
        r"\bpsychology\b",
        r"\bpsychological\b",
        r"\bbehavior\b",
        r"\bbehaviour\b",
        r"\bcognitive\b",
        r"\bemotion\b",
        r"\bmental\s+health\b",
        r"\btherapy\b",
        r"\bmotivation\b",
        r"\bpersonality\b",
        r"\bسيكولوجيا\b",
        r"\bنفس\b",
        r"\bسلوك\b",
        r"\bتحفيز\b",
    ],
    Domain.SCIENCE: [
        r"\bphysics\b",
        r"\bchemistry\b",
        r"\bbiology\b",
        r"\bscience\b",
        r"\batom\b",
        r"\bmolecule\b",
        r"\bcell\b",
        r"\bexperiment\b",
        r"\bscientific\b",
        r"\bphotosynthesis\b",
        r"\bفيزياء\b",
        r"\bكيمياء\b",
        r"\bأحياء\b",
        r"\bعلوم\b",
    ],
    Domain.EDUCATION: [
        r"\bpedagogy\b",
        r"\bcurriculum\b",
        r"\bclassroom\b",
        r"\bteaching\s+method\b",
        r"\blearning\s+theory\b",
        r"\bassessment\b",
        r"\bمنهج\b",
        r"\bتعليم\b",
        r"\bتربية\b",
    ],
}

_DOMAIN_TO_STR = {
    Domain.PROGRAMMING: "programming",
    Domain.GAME_DESIGN: "game_design",
    Domain.PSYCHOLOGY: "psychology",
    Domain.SCIENCE: "science",
    Domain.EDUCATION: "education",
    Domain.GENERAL: "general",
}

_DOMAIN_GUIDANCE: dict[str, str] = {
    "programming": (
        "Subject: Programming. Use clear explanations and code examples only when they help. "
        "Debug or syntax advice only for actual code questions."
    ),
    "game_design": (
        "Subject: Game design. Focus on mechanics, player goals, feedback loops, pacing, "
        "level flow, and player psychology. Do NOT answer with programming tutorials unless "
        "the user explicitly asks about game code."
    ),
    "psychology": (
        "Subject: Psychology. Use concepts from human behavior, cognition, emotion, and learning. "
        "Do NOT mention code, debugging, or syntax."
    ),
    "science": (
        "Subject: Science. Use accurate scientific reasoning, definitions, and cause-effect. "
        "Do NOT default to programming or debugging."
    ),
    "education": (
        "Subject: Education and pedagogy. Focus on teaching methods, learning strategies, "
        "and curriculum design — not coding unless explicitly requested."
    ),
    "general": (
        "Subject: General knowledge. Answer in the most relevant field for the question. "
        "Do NOT assume programming. Do NOT mention code unless the user did."
    ),
}

_CURRICULUM_HINTS: dict[str, str] = {
    "programming": "Programming and computer science",
    "game_design": "Game design, mechanics, and player experience",
    "psychology": "Psychology and human behavior",
    "science": "Science and scientific reasoning",
    "education": "Education, pedagogy, and learning",
    "general": "General academic tutoring across subjects",
}


def domain_to_str(domain: Domain) -> str:
    return _DOMAIN_TO_STR[domain]


def domain_guidance(domain_str: str) -> str:
    return _DOMAIN_GUIDANCE.get(domain_str, _DOMAIN_GUIDANCE["general"])


def curriculum_hint_for_domain(domain_str: str) -> str:
    return _CURRICULUM_HINTS.get(domain_str, _CURRICULUM_HINTS["general"])


def detect_domain(text: str) -> Domain:
    """
    Score keyword matches per domain; pick the strongest signal.
    Defaults to GENERAL — never assumes programming.
    """
    text_clean = text.strip().lower()
    if not text_clean:
        return Domain.GENERAL

    scores: dict[Domain, int] = {d: 0 for d in Domain if d != Domain.GENERAL}

    for domain, patterns in _DOMAIN_KEYWORDS.items():
        for pat in patterns:
            if re.search(pat, text_clean, re.IGNORECASE):
                scores[domain] += 1

    # Strong code markers force programming
    if re.search(r"```|traceback|syntaxerror|def |class |import ", text_clean, re.IGNORECASE):
        scores[Domain.PROGRAMMING] += 3

    best_domain = max(scores, key=scores.get)  # type: ignore[arg-type]
    if scores[best_domain] == 0:
        return Domain.GENERAL
    return best_domain
