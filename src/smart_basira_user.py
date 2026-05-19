"""
Smart Basira "final user mode".

Goal
----
Provide a single integrated run path that:
- disables debug logging and warnings (product feel)
- runs a full local pipeline (engine → cognition → curriculum search → sonification plan)
- returns **only** the end-user-facing result string (no internal telemetry)

This is a reference "end-to-end" demo suitable for ISEF-style evaluation; swap
mock curriculum shards / sample interaction windows for real classroom inputs.
"""

from __future__ import annotations

import asyncio
import logging
import os
import warnings

import numpy as np
from dotenv import load_dotenv

from ai.intelligence import CognitiveLoadQuantifier, HybridCognitiveModel, InteractionSample
from ai.tutor import SocraticTutor, TutorContext, TutorServiceError
from audio.sonifier import AuditorySyntaxSonifier
from core.engine import BasiraEngine
from edge.optimizer import CurriculumVectorStore


def _configure_product_silence() -> None:
    # Hard clamp logs to error only (library code should still log exceptions).
    logging.basicConfig(level=logging.ERROR, force=True)
    for name in ("core", "ai", "audio", "edge"):
        logging.getLogger(name).setLevel(logging.ERROR)
    # Silence noisy ML convergence warnings in end-user mode.
    warnings.filterwarnings("ignore")


async def _run_full_pipeline() -> str:
    """
    Run an end-to-end local session using deterministic placeholders.

    Returns
    -------
    str
        A single user-facing line (suitable for TTS) with the next step.
    """
    engine = BasiraEngine()

    # 1) Offline curriculum store (Egyptian Ministry placeholder shards).
    store = CurriculumVectorStore(dimension=64)
    store.build_index(
        [
            "Mathematics - Unit: Linear equations and substitution (Grade 7)",
            "Programming - Unit: for-loops and iteration patterns (Python)",
            "Arabic Language - Unit: Reading comprehension micro-exercises",
            "Science - Unit: Photosynthesis and energy flow",
        ]
    )

    # 2) Cognitive inference (synthetic interaction window; replace with real telemetry).
    rng = np.random.default_rng(2)
    lat = (rng.uniform(90.0, 320.0, size=14)).tolist()
    sample = InteractionSample(
        inter_key_latencies_ms=lat,
        error_correction_latency_ms=420.0,
        voice_command_hesitation_ms=680.0,
        label_frustrated=0,
    )
    model = HybridCognitiveModel(n_estimators=40, lstm_hidden=16)
    # Tiny local fit for demo; production uses cached per-student model.
    train = [
        InteractionSample(
            inter_key_latencies_ms=(rng.uniform(80.0, 380.0, size=int(rng.integers(6, 18)))).tolist(),
            error_correction_latency_ms=float(rng.uniform(0, 1200)),
            voice_command_hesitation_ms=float(rng.uniform(0, 2000)),
            label_frustrated=int(rng.random() > 0.7),
        )
        for _ in range(30)
    ]
    model.fit(train)
    frustration = model.predict_frustration_proba(sample)
    cli_q = CognitiveLoadQuantifier()
    cli = cli_q.compute(sample, frustration)

    # 3) Sonification plan (AST preview for the next lesson).
    lesson_src = "for i in range(3):\n    if i % 2 == 0:\n        pass\n    else:\n        pass\n"
    son = AuditorySyntaxSonifier(sample_rate=8000)
    tree, discord = son.parse_or_discord(lesson_src)
    if tree is None:
        n_events = len(discord)
    else:
        n_events = len(son.build_plan(tree))

    # 4) Curriculum routing + live Socratic tutoring response.
    query = "for loop iteration python"
    hits = store.search(query, k=1)
    next_unit = hits[0][1] if hits else "Programming - Unit: for-loops and iteration patterns (Python)"
    tutor = SocraticTutor(model="models/gemini-1.5-pro", temperature=0.7)

    async def _compose_result() -> str:
        lesson_hint = next_unit
        if cli_q.should_reroute(cli):
            lesson_hint += " | High cognitive load detected: keep next action minimal."
        if n_events:
            lesson_hint += f" | Audio structure map prepared with {n_events} events."
        try:
            return await tutor.generate_reply_async(
                TutorContext(
                    user_text=(
                        "I want to practice loops and conditions. "
                        "Help me reason through this snippet:\n"
                        "for i in range(3):\n"
                        "    if i % 2 == 0:\n"
                        "        pass\n"
                        "    else:\n"
                        "        pass"
                    ),
                    curriculum_hint=lesson_hint,
                    cognitive_load_index=cli,
                    frustration_probability=frustration,
                    recalled_memories=[],
                    top_topic="loops",
                    session_turn_count=1,
                )
            )
        except TutorServiceError:
            return (
                "Basira: Live tutoring is temporarily unavailable due to API limits. "
                "Please retry shortly or update Gemini billing/quota."
            )

    try:
        # Prioritize composing/returning the user output on the realtime lane.
        result = await engine.submit_realtime("user_output", _compose_result())
    finally:
        engine.shutdown()

    # Ensure we don't leak internal counters; we only keep a product-friendly hint.
    _ = n_events  # computed to drive internal preview generation; not printed
    return result


def run_product_mode() -> str:
    """
    Entry for `smart-basira --product`.

    Prints nothing except the final, user-facing result line.
    """
    _configure_product_silence()
    load_dotenv()
    if not os.getenv("GOOGLE_API_KEY", "").strip():
        raise RuntimeError("GOOGLE_API_KEY is required. Configure it in .env before running --product.")
    return asyncio.run(_run_full_pipeline())

