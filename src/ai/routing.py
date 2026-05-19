"""
Unified message analysis: intent + domain (always run before tutoring).
"""
from __future__ import annotations

from dataclasses import dataclass

from ai.domain import Domain, curriculum_hint_for_domain, detect_domain, domain_to_str
from ai.intent import Intent, classify, intent_to_str


@dataclass(frozen=True)
class MessageAnalysis:
    intent: Intent
    domain: Domain

    @property
    def intent_str(self) -> str:
        return intent_to_str(self.intent)

    @property
    def domain_str(self) -> str:
        return domain_to_str(self.domain)

    @property
    def curriculum_hint(self) -> str:
        return curriculum_hint_for_domain(self.domain_str)


def analyze_message(text: str) -> MessageAnalysis:
    """Classify intent and domain for every user turn."""
    return MessageAnalysis(intent=classify(text), domain=detect_domain(text))
