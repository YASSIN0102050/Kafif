"""Session reporting tests."""

from __future__ import annotations

from pathlib import Path

from memory.manager import MemoryManager, MemoryMode
from reporting import SessionTracker


def test_session_tracker_finalize(tmp_path: Path) -> None:
    mem = MemoryManager(mode=MemoryMode.SESSION_ONLY)
    tracker = SessionTracker(mem)

    tracker.record_turn(cli=0.3, was_rerouted=False, is_question=True)
    tracker.record_turn(cli=0.8, was_rerouted=True, is_question=False)
    mem.add_turn("user", "how do for loops work?", cli=0.3)

    report = tracker.finalize()
    assert report.total_questions == 1
    assert report.reroute_events == 1
    assert report.avg_cli > 0
    assert "تقرير جلسة" in report.to_text()

    saved = report.save(tmp_path / "reports")
    assert saved.exists()
