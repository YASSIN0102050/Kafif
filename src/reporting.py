"""
Session reporting — generates a plain-text + JSON summary after each session.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from memory.manager import MemoryManager


@dataclass
class SessionReport:
    session_id: str
    start_time: float
    end_time: float
    total_turns: int
    avg_cli: float
    peak_cli: float
    main_topics: list[str]
    difficulty_level: float
    total_questions: int
    reroute_events: int

    @property
    def duration_minutes(self) -> float:
        return (self.end_time - self.start_time) / 60

    def to_text(self) -> str:
        topics = ", ".join(self.main_topics) if self.main_topics else "متنوعة"
        return (
            f"تقرير جلسة Smart Basira\n"
            f"{'=' * 40}\n"
            f"المدة: {self.duration_minutes:.1f} دقيقة\n"
            f"عدد التفاعلات: {self.total_turns}\n"
            f"عدد الأسئلة: {self.total_questions}\n"
            f"المواضيع: {topics}\n"
            f"متوسط الحمل المعرفي: {self.avg_cli:.2f}/1.0\n"
            f"أعلى حمل معرفي: {self.peak_cli:.2f}/1.0\n"
            f"مستوى الصعوبة المقدر: {self.difficulty_level:.0%}\n"
            f"مرات تبسيط المحتوى: {self.reroute_events}\n"
        )

    def save(self, directory: Path) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        ts = int(self.start_time)
        path = directory / f"session_{ts}.json"
        path.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2), encoding="utf-8")
        return path


class SessionTracker:
    """Tracks CLI values and generates end-of-session report."""

    def __init__(self, memory: MemoryManager) -> None:
        self._memory = memory
        self._cli_values: list[float] = []
        self._reroutes = 0
        self._questions = 0
        self._start = time.time()
        self._session_id = str(int(self._start))

    def record_turn(self, cli: float, was_rerouted: bool, is_question: bool) -> None:
        self._cli_values.append(cli)
        if was_rerouted:
            self._reroutes += 1
        if is_question:
            self._questions += 1

    def finalize(self) -> SessionReport:
        profile = self._memory.profile
        topics = sorted(profile.topic_counts, key=profile.topic_counts.get, reverse=True)[:3]
        avg_cli = sum(self._cli_values) / max(len(self._cli_values), 1)
        return SessionReport(
            session_id=self._session_id,
            start_time=self._start,
            end_time=time.time(),
            total_turns=profile.turns,
            avg_cli=avg_cli,
            peak_cli=max(self._cli_values, default=0.0),
            main_topics=topics,
            difficulty_level=profile.difficulty_level,
            total_questions=self._questions,
            reroute_events=self._reroutes,
        )
