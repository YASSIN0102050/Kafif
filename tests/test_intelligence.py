"""Tests for hybrid cognition and CLI."""

from __future__ import annotations

import numpy as np

from ai.intelligence import (
    CognitiveLoadQuantifier,
    HybridCognitiveModel,
    InteractionSample,
    TypingDynamicsFeatureExtractor,
    federated_scalar_summary,
)


def test_feature_extractor_shape() -> None:
    ex = TypingDynamicsFeatureExtractor()
    s = InteractionSample([120.0, 300.0, 90.0], 400.0, 800.0, 0)
    v = ex.transform_one(s)
    assert v.shape == (12,)


def test_hybrid_model_fit_predict() -> None:
    rng = np.random.default_rng(0)
    samples = []
    for _ in range(24):
        base = rng.uniform(80.0, 400.0, size=rng.integers(4, 20))
        frustrated = int(rng.random() > 0.65)
        if frustrated:
            base = base * 1.35
        samples.append(
            InteractionSample(
                inter_key_latencies_ms=base.tolist(),
                error_correction_latency_ms=float(rng.uniform(0, 1200)),
                voice_command_hesitation_ms=float(rng.uniform(0, 2000)),
                label_frustrated=frustrated,
            )
        )
    model = HybridCognitiveModel(n_estimators=30, lstm_hidden=16)
    model.fit(samples)
    p = model.predict_frustration_proba(samples[0])
    assert 0.0 <= p <= 1.0


def test_cli_reroute() -> None:
    q = CognitiveLoadQuantifier(threshold=0.5)
    s = InteractionSample([500.0, 600.0], 2000.0, 3000.0, 1)
    cli = q.compute(s, frustration_proba=0.9)
    assert 0.0 <= cli <= 1.0
    assert q.should_reroute(1.0) and not q.should_reroute(0.0)


def test_federated_summary_filters_keys() -> None:
    out = federated_scalar_summary({"mean_cli": 0.4, "extra": 99.0})
    assert "extra" not in out
    assert out["mean_cli"] == 0.4
