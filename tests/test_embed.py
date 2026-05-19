"""Tests for deterministic n-gram embeddings."""

from __future__ import annotations

import numpy as np

from edge.optimizer import CurriculumVectorStore


def test_embed_text_deterministic() -> None:
    v1 = CurriculumVectorStore.embed_text("Python loops", dim=64)
    v2 = CurriculumVectorStore.embed_text("Python loops", dim=64)
    assert np.allclose(v1, v2)


def test_embed_text_different_inputs() -> None:
    v1 = CurriculumVectorStore.embed_text("algebra equations", dim=64)
    v2 = CurriculumVectorStore.embed_text("geometry angles", dim=64)
    assert not np.allclose(v1, v2)


def test_embed_text_normalized() -> None:
    v = CurriculumVectorStore.embed_text("test normalization", dim=128)
    norm = np.linalg.norm(v)
    assert abs(norm - 1.0) < 1e-5
