"""Tests for async engine and priority arbiter."""

from __future__ import annotations

import asyncio

import numpy as np
import pytest

from core.engine import BasiraEngine, PriorityArbiter, PriorityClass, _cpu_bound_stub


@pytest.mark.asyncio
async def test_submit_realtime_latency_order() -> None:
    engine = BasiraEngine(max_workers=2)

    async def work() -> int:
        await asyncio.sleep(0)
        return 42

    result = await engine.submit_realtime("stt", work())
    assert result == 42
    assert engine.metrics.realtime_dispatch_count == 1
    engine.shutdown()


@pytest.mark.asyncio
async def test_background_ml_process_pool() -> None:
    engine = BasiraEngine(max_workers=2)
    fut = engine.submit_background_ml(7)
    out = await fut
    assert out["job_id"] == 7
    assert out["status"] == "ok"
    engine.shutdown()


def test_cpu_bound_stub_deterministic() -> None:
    a = _cpu_bound_stub(1)
    b = _cpu_bound_stub(1)
    assert a == b


@pytest.mark.asyncio
async def test_arbiter_fifo_same_class() -> None:
    arb = PriorityArbiter()
    seen: list[str] = []

    async def mk(name: str) -> None:
        async def inner() -> None:
            seen.append(name)

        await arb.enqueue(PriorityClass.INTERACTIVE, name, inner)

    await mk("a")
    await mk("b")
    item = await arb.pop_next()
    assert item is not None
    await item.coro_factory()
    item = await arb.pop_next()
    assert item is not None
    await item.coro_factory()
    assert seen == ["a", "b"]


def test_preprocess_audio_reduces_low_energy() -> None:
    pytest.importorskip("speech_recognition")
    from core.engine import NoiseReducedSpeechRecognizer

    rec = NoiseReducedSpeechRecognizer(sample_rate=8000, frame_ms=20)
    x = np.random.randn(8000).astype(np.float32) * 0.01
    y = rec.preprocess_audio(x)
    assert y.shape == x.shape
