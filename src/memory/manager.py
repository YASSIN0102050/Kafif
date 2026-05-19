"""
Smart Basira Memory System (fully local, user-controlled).

Modes
-----
- OFF: do not use memory for reasoning; keep only UI transcript in the window.
- SESSION_ONLY: keep full chat history + semantic index in RAM (lost on close).
- PERSISTENT_SEMANTIC: also write to disk (JSON + FAISS index) and load on startup.

Privacy
-------
No cloud storage. No external sharing. This module performs only local file I/O.

Complexity
----------
- add_turn: O(d) embedding + O(1) append (+ optional O(1) disk write amortized)
- retrieve: O(n d) for flat FAISS search (IndexFlatIP), n memories, dim d
"""

from __future__ import annotations

import enum
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
from numpy.typing import NDArray

from edge.optimizer import CurriculumVectorStore


class MemoryMode(enum.Enum):
    OFF = "Off"
    SESSION_ONLY = "Session Only"
    PERSISTENT_SEMANTIC = "Persistent + Semantic"


@dataclass(frozen=True)
class ChatTurn:
    ts: float
    role: str  # "user" | "assistant"
    text: str


@dataclass
class CognitiveProfile:
    """
    Lightweight local profile (no PII required).

    Stored fields are intentionally simple: topic counters, difficulty estimate,
    and basic progress markers. Replace with research-grade models as needed.
    """

    difficulty_level: float = 0.5  # 0..1
    topic_counts: dict[str, int] = field(default_factory=dict)
    turns: int = 0

    def update(self, user_text: str, cli: float) -> None:
        """
        Update profile heuristically using the current turn.

        Time: O(|user_text|).
        """
        self.turns += 1
        # Nudge difficulty down if CLI high, up if CLI low.
        if cli >= 0.75:
            self.difficulty_level = max(0.0, self.difficulty_level - 0.03)
        elif cli <= 0.35:
            self.difficulty_level = min(1.0, self.difficulty_level + 0.02)

        topics = []
        low = user_text.lower()
        if "for " in low or "loop" in low:
            topics.append("loops")
        if "if " in low or "else" in low or "condition" in low:
            topics.append("branching")
        if "error" in low or "bug" in low or "traceback" in low:
            topics.append("debugging")
        if "math" in low or "equation" in low:
            topics.append("math")

        for t in topics:
            self.topic_counts[t] = int(self.topic_counts.get(t, 0)) + 1

    def top_topic(self) -> Optional[str]:
        if not self.topic_counts:
            return None
        return max(self.topic_counts.items(), key=lambda kv: kv[1])[0]


class MemoryManager:
    def __init__(
        self,
        mode: MemoryMode = MemoryMode.OFF,
        base_dir: Optional[Path] = None,
        embedding_dim: int = 64,
    ) -> None:
        self.mode = mode
        self.embedding_dim = embedding_dim
        self.base_dir = base_dir or (Path.home() / ".smart_basira" / "memory")
        self.base_dir.mkdir(parents=True, exist_ok=True)

        self.session_history: list[ChatTurn] = []
        self.profile = CognitiveProfile()

        self._faiss_index: Optional[object] = None
        self._semantic_texts: list[str] = []
        self._semantic_meta: list[dict[str, Any]] = []

        if self.mode == MemoryMode.PERSISTENT_SEMANTIC:
            self._load_persistent()

    # ---------- Persistence ----------
    @property
    def _history_path(self) -> Path:
        return self.base_dir / "chat_history.json"

    @property
    def _profile_path(self) -> Path:
        return self.base_dir / "cognitive_profile.json"

    @property
    def _faiss_path(self) -> Path:
        return self.base_dir / "semantic.faiss"

    @property
    def _semantic_json_path(self) -> Path:
        return self.base_dir / "semantic_meta.json"

    def _load_persistent(self) -> None:
        # Load chat history (if exists)
        if self._history_path.exists():
            turns = json.loads(self._history_path.read_text(encoding="utf-8"))
            self.session_history = [ChatTurn(**t) for t in turns]

        # Load profile (if exists)
        if self._profile_path.exists():
            data = json.loads(self._profile_path.read_text(encoding="utf-8"))
            self.profile = CognitiveProfile(**data)

        # Load semantic FAISS (if exists)
        try:
            import faiss  # type: ignore

            if self._faiss_path.exists() and self._semantic_json_path.exists():
                self._faiss_index = faiss.read_index(str(self._faiss_path))
                sem = json.loads(self._semantic_json_path.read_text(encoding="utf-8"))
                self._semantic_texts = list(sem["texts"])
                self._semantic_meta = list(sem["meta"])
        except Exception:
            # If FAISS isn't installed or files are corrupt, fall back safely.
            self._faiss_index = None
            self._semantic_texts = []
            self._semantic_meta = []

    def _save_persistent(self) -> None:
        if self.mode != MemoryMode.PERSISTENT_SEMANTIC:
            return
        self._history_path.write_text(
            json.dumps([asdict(t) for t in self.session_history], ensure_ascii=False),
            encoding="utf-8",
        )
        self._profile_path.write_text(
            json.dumps(asdict(self.profile), ensure_ascii=False),
            encoding="utf-8",
        )
        # Save semantic store
        try:
            import faiss  # type: ignore

            if self._faiss_index is not None:
                faiss.write_index(self._faiss_index, str(self._faiss_path))
                self._semantic_json_path.write_text(
                    json.dumps(
                        {"texts": self._semantic_texts, "meta": self._semantic_meta},
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
        except Exception:
            return

    # ---------- Semantic index ----------
    def _ensure_faiss(self) -> None:
        if self._faiss_index is not None:
            return
        import faiss  # type: ignore

        self._faiss_index = faiss.IndexFlatIP(self.embedding_dim)

    def _embed(self, text: str) -> NDArray[np.float32]:
        return CurriculumVectorStore.embed_text(text, self.embedding_dim).reshape(1, -1)

    # ---------- Public API ----------
    def set_mode(self, mode: MemoryMode) -> None:
        """
        Switch memory mode. Enabling persistent loads on-disk memory.
        Disabling persistent does not delete data (user-controlled).
        """
        self.mode = mode
        if self.mode == MemoryMode.PERSISTENT_SEMANTIC:
            self._load_persistent()

    def add_turn(self, role: str, text: str, cli: float) -> None:
        """
        Add a chat turn to session memory and optional semantic/persistent layers.
        """
        self.session_history.append(ChatTurn(ts=time.time(), role=role, text=text))

        if role == "user":
            self.profile.update(text, cli)

        if self.mode == MemoryMode.OFF:
            return

        # Add only "important" user messages to semantic memory (simple heuristic).
        important = role == "user" and (len(text) >= 18 or "?" in text or "help" in text.lower())
        if important:
            try:
                self._ensure_faiss()
                vec = self._embed(text)
                self._faiss_index.add(vec)  # type: ignore[union-attr]
                self._semantic_texts.append(text)
                self._semantic_meta.append({"role": role, "ts": time.time()})
            except Exception:
                pass

        if self.mode == MemoryMode.PERSISTENT_SEMANTIC:
            self._save_persistent()

    def retrieve(self, query: str, k: int = 3) -> list[str]:
        """
        Retrieve semantically relevant past messages.
        """
        if self.mode == MemoryMode.OFF or self._faiss_index is None or not self._semantic_texts:
            return []
        try:
            q = self._embed(query)
            scores, idxs = self._faiss_index.search(q, k)  # type: ignore[union-attr]
            out: list[str] = []
            for i in idxs[0]:
                if i < 0:
                    continue
                out.append(self._semantic_texts[int(i)])
            return out
        except Exception:
            return []

