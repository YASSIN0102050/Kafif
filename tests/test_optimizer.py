"""FAISS curriculum store tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from edge.optimizer import CurriculumVectorStore, estimate_pi_flash_mb


def test_faiss_roundtrip(tmp_path: Path) -> None:
    pytest.importorskip("faiss")
    store = CurriculumVectorStore(dimension=64)
    texts = [
        "Algebra: linear equations unit — Egyptian Ministry sample",
        "Geometry: angles in triangles",
        "Science: photosynthesis overview",
    ]
    store.build_index(texts)
    hits = store.search("algebra equations", k=2)
    assert hits
    store.save(tmp_path / "idx")
    store2 = CurriculumVectorStore(dimension=64)
    store2.load(tmp_path / "idx")
    assert len(store2.search("geometry", k=1)) >= 1


def test_flash_mb_estimate(tmp_path: Path) -> None:
    p = tmp_path / "f.bin"
    p.write_bytes(b"\x00" * 1024)
    assert estimate_pi_flash_mb([p]) > 0.0
