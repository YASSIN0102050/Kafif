"""
Semantic sonification: map Python abstract syntax trees to spatialized audio cues.

Binaural illusion is approximated via **interaural level difference (ILD)** pan
law and frequency-coded events; full HRTF convolution can be swapped in via
``assets/spatial_audio`` without changing the planner API.

Complexity
----------
AST walk is O(N) in number of nodes for ``build_plan``; synthesis helpers are
O(E) over generated events E (typically E = O(N) for structured programs).
"""

from __future__ import annotations

import ast
import enum
import math
from dataclasses import dataclass
from typing import Iterable, Iterator, Optional

import numpy as np
from numpy.typing import NDArray


class SonificationKind(enum.Enum):
    """Auditory metaphor for syntactic or semantic constructs."""

    FOR_LOOP_PAN = "for_loop_circular_pan"
    BRANCH_TRUE = "branch_true_left"
    BRANCH_FALSE = "branch_false_right"
    ERROR_DISCORD = "error_discordant"
    FUNCTION_DEF = "function_def_tone"
    GENERIC_NODE = "generic_tick"


@dataclass(frozen=True)
class SonificationEvent:
    """
    One scheduled audio cue for low-level synthesis (e.g. sounddevice/scipy).

    Parameters
    ----------
    kind:
        Semantic category driving renderer choice.
    frequency_hz:
        Carrier or center frequency.
    duration_s:
        Event length in seconds.
    pan:
        Stereo pan in [-1, 1] (left to right); binaural ILD proxy.
    metadata:
        Optional debug payload (node type, lineno).
    """

    kind: SonificationKind
    frequency_hz: float
    duration_s: float
    pan: float
    metadata: dict[str, str | int | float]


class AuditorySyntaxSonifier:
    """
    Parse Python source into an AST and emit a **sonification plan**.

    Mapping rules (innovation: Auditory Syntax Tree)
    -------------------------------------------------
    - ``for`` / ``while``: circular panning pattern (phase advances per body stmt).
    - ``if``: true-branch cues biased left, false-branch (``orelse``) biased right.
    - ``Try`` without matching handlers for obvious NameError patterns: optional
      static discord cue (conservative — only for empty ``body`` edge demo).
    - Syntax errors: discordant cluster before any execution (parse failure path).

    Complexity
    ----------
    ``build_plan``: O(N) nodes.
    ``synthesize_stereo_chunk``: O(S) samples S = sample_rate * sum(duration).
    """

    def __init__(self, sample_rate: int = 44_100) -> None:
        self.sample_rate = sample_rate

    def parse_or_discord(self, source: str) -> tuple[Optional[ast.AST], list[SonificationEvent]]:
        """
        Parse source; on ``SyntaxError``, return discordant pre-execution cues.

        Time: O(|source|) for parser; error path O(1) extra events.
        """
        try:
            tree = ast.parse(source)
            return tree, []
        except SyntaxError as exc:
            ev = [
                SonificationEvent(
                    kind=SonificationKind.ERROR_DISCORD,
                    frequency_hz=140.0,
                    duration_s=0.22,
                    pan=0.0,
                    metadata={"error": str(exc), "lineno": exc.lineno or -1},
                ),
                SonificationEvent(
                    kind=SonificationKind.ERROR_DISCORD,
                    frequency_hz=415.0,
                    duration_s=0.18,
                    pan=0.3,
                    metadata={"error": "secondary_partial", "lineno": exc.lineno or -1},
                ),
            ]
            return None, ev

    def build_plan(self, tree: ast.AST) -> list[SonificationEvent]:
        events: list[SonificationEvent] = []
        for node in ast.walk(tree):
            if isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
                events.extend(self._events_for_loop(node))
            elif isinstance(node, ast.If):
                events.extend(self._events_if(node))
            elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                events.append(
                    SonificationEvent(
                        kind=SonificationKind.FUNCTION_DEF,
                        frequency_hz=330.0,
                        duration_s=0.08,
                        pan=0.0,
                        metadata={"name": node.name, "lineno": node.lineno},
                    )
                )
        events.sort(key=lambda e: int(e.metadata.get("lineno", 0)) if "lineno" in e.metadata else 0)
        return events

    def _events_for_loop(self, node: ast.For | ast.AsyncFor | ast.While) -> list[SonificationEvent]:
        body_len = max(1, len(node.body))
        out: list[SonificationEvent] = []
        for i in range(body_len):
            phase = (i / body_len) * 2.0 * math.pi
            pan = math.sin(phase)
            out.append(
                SonificationEvent(
                    kind=SonificationKind.FOR_LOOP_PAN,
                    frequency_hz=220.0 + 40.0 * (i / body_len),
                    duration_s=0.06,
                    pan=float(pan),
                    metadata={"lineno": getattr(node, "lineno", 0), "index": i},
                )
            )
        return out

    def _events_if(self, node: ast.If) -> list[SonificationEvent]:
        ev = [
            SonificationEvent(
                kind=SonificationKind.BRANCH_TRUE,
                frequency_hz=523.25,
                duration_s=0.07,
                pan=-0.65,
                metadata={"branch": "true", "lineno": node.lineno},
            )
        ]
        if node.orelse:
            ev.append(
                SonificationEvent(
                    kind=SonificationKind.BRANCH_FALSE,
                    frequency_hz=392.0,
                    duration_s=0.07,
                    pan=0.65,
                    metadata={"branch": "false", "lineno": node.lineno},
                )
            )
        return ev

    @staticmethod
    def pan_to_gains(pan: float) -> tuple[float, float]:
        """
        Constant-power stereo pan.

        Time: O(1).
        """
        p = max(-1.0, min(1.0, pan))
        angle = (p + 1.0) * 0.25 * math.pi
        left = math.sqrt(2.0) / 2.0 * math.cos(angle)
        right = math.sqrt(2.0) / 2.0 * math.sin(angle)
        return left, right

    def synthesize_stereo_chunk(self, events: Iterable[SonificationEvent]) -> NDArray[np.float32]:
        """
        Deterministic additive sine burst renderer (offline-safe, no GUI).

        Time: O(S) total samples; Space: O(S).
        """
        events_list = list(events)
        total_dur = sum(e.duration_s for e in events_list) + 0.05
        n = int(self.sample_rate * total_dur)
        buf = np.zeros((n, 2), dtype=np.float32)
        cursor = 0
        for ev in events_list:
            n_ev = int(self.sample_rate * ev.duration_s)
            t = np.linspace(0.0, ev.duration_s, n_ev, endpoint=False, dtype=np.float64)
            tone = np.sin(2.0 * math.pi * ev.frequency_hz * t).astype(np.float32)
            env = np.hanning(n_ev).astype(np.float32)
            tone *= env
            lg, rg = self.pan_to_gains(ev.pan)
            end = min(cursor + n_ev, n)
            span = end - cursor
            buf[cursor:end, 0] += tone[:span] * lg
            buf[cursor:end, 1] += tone[:span] * rg
            cursor += n_ev
        return buf

    def iter_binaural_proxy(self, events: Iterable[SonificationEvent]) -> Iterator[SonificationEvent]:
        """Yield events unchanged (hook point for HRTF-filtered playback)."""
        yield from events
