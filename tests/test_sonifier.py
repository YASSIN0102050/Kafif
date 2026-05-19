"""AST auditory mapping tests."""

from __future__ import annotations

import ast

import numpy as np

from audio.sonifier import AuditorySyntaxSonifier, SonificationKind


def test_parse_syntax_error_emits_discord() -> None:
    son = AuditorySyntaxSonifier()
    tree, ev = son.parse_or_discord("def broken(\n")
    assert tree is None
    assert ev and ev[0].kind == SonificationKind.ERROR_DISCORD


def test_for_and_if_mapping() -> None:
    son = AuditorySyntaxSonifier()
    src = """
for i in range(3):
    pass
if x:
    pass
else:
    pass
"""
    tree = ast.parse(src)
    plan = son.build_plan(tree)
    kinds = {e.kind for e in plan}
    assert SonificationKind.FOR_LOOP_PAN in kinds
    assert SonificationKind.BRANCH_TRUE in kinds
    assert SonificationKind.BRANCH_FALSE in kinds


def test_synthesize_nonzero_energy() -> None:
    son = AuditorySyntaxSonifier(sample_rate=8000)
    ev = son.build_plan(ast.parse("for i in range(2):\n    x=1\n"))
    buf = son.synthesize_stereo_chunk(ev)
    assert buf.ndim == 2
    assert float(np.max(np.abs(buf))) > 0.01
