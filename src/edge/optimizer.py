"""
Edge deployment utilities: model quantization entrypoints and offline FAISS
semantic retrieval over Ministry curriculum text (embedded locally).

**Privacy:** embeddings and index materialize only on disk you control; no
cloud round-trip is required for search.
"""

from __future__ import annotations

import json
import logging
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger(__name__)


@dataclass
class CurriculumVectorStore:
    """
    Local FAISS flat IP index over L2-normalized bag-of-embeddings vectors.

    For production, swap ``embed_text`` with a quantized on-device encoder
    (e.g. OpenVINO IR). Default uses deterministic hashing features so the
    module is runnable without downloading transformer weights.

    Complexity
    ----------
    ``build_index``: O(m d + m log m) for m texts, dim d (FAISS construction
    implementation-dependent; flat index ≈ O(md)).
    ``search``: O(m d) brute-force on CPU for IndexFlatIP (exact).
    """

    dimension: int = 256
    _index: Optional[object] = field(default=None, repr=False)
    _texts: list[str] = field(default_factory=list, repr=False)

    @staticmethod
    def embed_text(text: str, dim: int) -> NDArray[np.float32]:
        """
        Lightweight local embedding using TF-IDF-style character n-grams.
        No network required. Deterministic. Better than random hash.
        """
        import hashlib

        text_lower = text.lower().strip()
        ngrams = []
        for n in (2, 3, 4):
            for i in range(len(text_lower) - n + 1):
                ngrams.append(text_lower[i : i + n])

        vec = np.zeros(dim, dtype=np.float32)
        for gram in ngrams:
            h = int(hashlib.sha256(gram.encode()).hexdigest(), 16) % dim
            tf = 1.0 / max(len(ngrams), 1)
            vec[h] += tf

        words = text_lower.split()
        for word in words:
            h = int(hashlib.md5(word.encode()).hexdigest(), 16) % dim
            vec[h] += 0.5

        norm = np.linalg.norm(vec) + 1e-8
        return (vec / norm).astype(np.float32)

    def build_index(self, curriculum_texts: Sequence[str]) -> None:
        import faiss  # type: ignore

        self._texts = list(curriculum_texts)
        if not self._texts:
            raise ValueError("curriculum_texts must be non-empty")
        mat = np.stack([self.embed_text(t, self.dimension) for t in self._texts], axis=0)
        index = faiss.IndexFlatIP(self.dimension)
        index.add(mat)
        self._index = index

    def search(self, query: str, k: int = 5) -> list[tuple[float, str]]:
        if self._index is None:
            raise RuntimeError("Index not built; call build_index first")
        import faiss  # type: ignore

        q = self.embed_text(query, self.dimension).reshape(1, -1)
        scores, idxs = self._index.search(q, k)  # type: ignore[union-attr]
        out: list[tuple[float, str]] = []
        for score, i in zip(scores[0], idxs[0], strict=False):
            if i < 0:
                continue
            out.append((float(score), self._texts[i]))
        return out

    def save(self, directory: Path) -> None:
        if self._index is None:
            raise RuntimeError("No index to save")
        import faiss  # type: ignore

        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(directory / "curriculum.faiss"))
        (directory / "texts.json").write_text(json.dumps(self._texts, ensure_ascii=False), encoding="utf-8")

    def load(self, directory: Path) -> None:
        import faiss  # type: ignore

        self._index = faiss.read_index(str(directory / "curriculum.faiss"))
        self._texts = json.loads((directory / "texts.json").read_text(encoding="utf-8"))


class ModelQuantizationRunner:
    """
    Thin orchestrator invoking optional OpenVINO / TensorFlow Lite converters.

    This class does not bundle proprietary compilers; it emits **ready-to-run**
    subprocess calls suitable for Raspberry Pi build agents.

    Complexity
    ----------
    ``run_openvino_mo``: O(1) process spawn; conversion time external.
    ``run_tflite_converter``: O(1) spawn.
    """

    def __init__(self, workspace: Path) -> None:
        self.workspace = workspace

    def run_openvino_mo(self, onnx_path: Path, output_dir: Path) -> subprocess.CompletedProcess[str]:
        """
        Call OpenVINO Model Optimizer ``mo`` on an ONNX export.

        Requires ``openvino-dev`` in the active environment.
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable,
            "-m",
            "openvino.tools.mo",
            "--input_model",
            str(onnx_path),
            "--output_dir",
            str(output_dir),
        ]
        logger.info("Running OpenVINO MO: %s", " ".join(cmd))
        return subprocess.run(cmd, check=False, capture_output=True, text=True)

    def run_tflite_converter(self, saved_model_dir: Path, out_tflite: Path) -> subprocess.CompletedProcess[str]:
        """
        Invoke TensorFlow Lite Python API via ``-m`` helper script pattern.

        Expects a SavedModel directory produced by your training pipeline.
        """
        out_tflite.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable,
            str(Path(__file__).resolve().parents[2] / "scripts" / "convert_tflite.py"),
            "--saved-model",
            str(saved_model_dir),
            "--out",
            str(out_tflite),
        ]
        logger.info("Running TFLite conversion: %s", " ".join(cmd))
        return subprocess.run(cmd, check=False, capture_output=True, text=True)


def estimate_pi_flash_mb(model_files: Iterable[Path]) -> float:
    """
    Rough aggregate size for SD card budgeting on Raspberry Pi classrooms.

    Time: O(f) files.
    """
    total = 0
    for p in model_files:
        if p.is_file():
            total += p.stat().st_size
    return total / (1024.0 * 1024.0)
