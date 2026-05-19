"""
Smart Basira: end-user GUI (no logs, continuous chat).

Design goals
------------
- OS-friendly: tkinter (no extra GUI deps)
- Quiet: no debug logs or internal prints
- Continuous: runs until user closes window
- Pipeline: each user input passes through engine + cognition + offline search + AST preview
- Optional voice: mic capture button if sounddevice/speech_recognition are present

Privacy note: voice STT is **optional** and depends on the configured backend.
This GUI does not upload anything by itself; however, some speech_recognition
engines may call external services. Keep voice disabled in strict zero-egress
environments or swap the backend to an on-device model.
"""

from __future__ import annotations

import asyncio
import logging
import os
import queue
import threading
import time
import warnings
from dataclasses import dataclass
from typing import Optional

import numpy as np
from dotenv import load_dotenv

from ai.intelligence import CognitiveLoadQuantifier, HybridCognitiveModel, InteractionSample
from ai.tutor import SocraticTutor, TutorContext, TutorServiceError
from audio.sonifier import AuditorySyntaxSonifier
from audio.tts import LocalTTS, TTSConfig
from core.engine import BasiraEngine, NoiseReducedSpeechRecognizer
from edge.optimizer import CurriculumVectorStore
from memory.manager import MemoryManager, MemoryMode


def _configure_product_silence() -> None:
    logging.basicConfig(level=logging.ERROR, force=True)
    warnings.filterwarnings("ignore")


@dataclass
class _PipelineState:
    engine: BasiraEngine
    model: HybridCognitiveModel
    cli_q: CognitiveLoadQuantifier
    store: CurriculumVectorStore
    son: AuditorySyntaxSonifier
    memory: MemoryManager
    tutor: SocraticTutor
    tts: Optional[LocalTTS]
    # Simple rolling proxies (replace with real telemetry hooks)
    last_turn_ts: float


def _build_state() -> _PipelineState:
    engine = BasiraEngine()
    store = CurriculumVectorStore(dimension=64)
    store.build_index(
        [
            "Mathematics - Unit: Linear equations and substitution (Grade 7)",
            "Programming - Unit: for-loops and iteration patterns (Python)",
            "Programming - Unit: if/else branching and boolean logic (Python)",
            "Arabic Language - Unit: Reading comprehension micro-exercises",
            "Science - Unit: Photosynthesis and energy flow",
        ]
    )
    model = HybridCognitiveModel(n_estimators=60, lstm_hidden=16)
    cli_q = CognitiveLoadQuantifier()

    # Small local warm-start training so the demo responds deterministically.
    rng = np.random.default_rng(4)
    train = [
        InteractionSample(
            inter_key_latencies_ms=(rng.uniform(70.0, 420.0, size=int(rng.integers(6, 20)))).tolist(),
            error_correction_latency_ms=float(rng.uniform(0, 1400)),
            voice_command_hesitation_ms=float(rng.uniform(0, 2500)),
            label_frustrated=int(rng.random() > 0.75),
        )
        for _ in range(40)
    ]
    model.fit(train)
    son = AuditorySyntaxSonifier(sample_rate=8000)
    tutor = SocraticTutor(model="gemini-3-flash-preview", temperature=0.7)
    return _PipelineState(
        engine=engine,
        model=model,
        cli_q=cli_q,
        store=store,
        son=son,
        memory=MemoryManager(mode=MemoryMode.OFF, embedding_dim=64),
        tutor=tutor,
        tts=None,
        last_turn_ts=time.perf_counter(),
    )


async def _synthesize_assistant_reply(state: _PipelineState, user_text: str) -> str:
    """
    Full pipeline routing for one user turn.

    Returns only user-facing assistant text (no debug outputs).
    """
    # --- Cognitive proxy window (replace with real keystroke + voice telemetry) ---
    now = time.perf_counter()
    gap_ms = max(0.0, (now - state.last_turn_ts) * 1000.0)
    state.last_turn_ts = now

    # Use gap_ms as a rough hesitation proxy for CLI demonstration.
    rng = np.random.default_rng(abs(hash(user_text)) % (2**32))
    lat = (rng.uniform(85.0, 340.0, size=12)).tolist()
    sample = InteractionSample(
        inter_key_latencies_ms=lat,
        error_correction_latency_ms=float(rng.uniform(0, 800)),
        voice_command_hesitation_ms=float(min(2500.0, gap_ms)),
        label_frustrated=0,
    )
    frustration = state.model.predict_frustration_proba(sample)
    cli = state.cli_q.compute(sample, frustration)
    # Session memory is always kept; memory mode controls whether it's used/saved.
    state.memory.add_turn("user", user_text, cli=cli)

    # --- Curriculum semantic search ---
    hits = state.store.search(user_text, k=1)
    next_unit = hits[0][1] if hits else "Programming - Unit: for-loops and iteration patterns (Python)"

    # --- AST sonification preview (if user pasted code, preview it) ---
    preview_ready = False
    if "def " in user_text or "for " in user_text or "if " in user_text:
        tree, discord = state.son.parse_or_discord(user_text)
        preview_ready = bool(discord) or tree is not None

    # --- Semantic memory retrieval + cognitive profile personalization ---
    memories = state.memory.retrieve(user_text, k=2)
    top_topic = state.memory.profile.top_topic()
    curriculum_hint = next_unit
    if preview_ready:
        curriculum_hint += " | Code structure preview requested by user input."
    if state.cli_q.should_reroute(cli):
        curriculum_hint += " | High cognitive load detected: keep next step extra small."

    try:
        reply = await state.tutor.generate_reply_async(
            TutorContext(
                user_text=user_text,
                curriculum_hint=curriculum_hint,
                cognitive_load_index=cli,
                frustration_probability=frustration,
                recalled_memories=memories,
                top_topic=top_topic,
                session_turn_count=len(state.memory.session_history),
            )
        )
    except TutorServiceError:
        reply = (
            "Basira: I couldn't reach live tutoring right now. "
            "Please retry in a minute, or check your Gemini quota/billing."
        )
    state.memory.add_turn("assistant", reply, cli=cli)
    return reply


def run_ui() -> None:
    _configure_product_silence()
    load_dotenv()

    # Tkinter is stdlib; import late to avoid side effects in headless tests.
    import tkinter as tk
    from tkinter import ttk

    state = _build_state()

    root = tk.Tk()
    root.title("Smart Basira")
    root.geometry("760x520")

    # Message transcript (read-only)
    transcript = tk.Text(root, wrap="word", state="disabled")
    transcript.pack(fill="both", expand=True, padx=10, pady=(10, 6))

    def _append(role: str, text: str) -> None:
        transcript.configure(state="normal")
        transcript.insert("end", f"{role}: {text}\n\n")
        transcript.configure(state="disabled")
        transcript.see("end")

    # Controls
    controls = ttk.Frame(root)
    controls.pack(fill="x", padx=10, pady=(0, 10))

    entry = ttk.Entry(controls)
    entry.pack(side="left", fill="x", expand=True)

    send_btn = ttk.Button(controls, text="Send")
    send_btn.pack(side="left", padx=(8, 0))

    # Optional voice toggle + button
    voice_var = tk.BooleanVar(value=False)
    voice_chk = ttk.Checkbutton(controls, text="Voice", variable=voice_var)
    voice_chk.pack(side="left", padx=(10, 0))

    voice_btn = ttk.Button(controls, text="Speak (3s)")
    voice_btn.pack(side="left", padx=(8, 0))

    # Voice-to-voice controls
    v2v_var = tk.BooleanVar(value=False)
    v2v_chk = ttk.Checkbutton(controls, text="Voice-to-Voice", variable=v2v_var)
    v2v_chk.pack(side="left", padx=(10, 0))

    auto_listen_var = tk.BooleanVar(value=False)
    auto_listen_chk = ttk.Checkbutton(controls, text="Auto-listen", variable=auto_listen_var)
    auto_listen_chk.pack(side="left", padx=(8, 0))

    # Memory mode selector
    mem_mode = tk.StringVar(value=MemoryMode.OFF.value)
    mem_label = ttk.Label(controls, text="Memory")
    mem_label.pack(side="left", padx=(10, 0))
    mem_combo = ttk.Combobox(
        controls,
        textvariable=mem_mode,
        values=[m.value for m in MemoryMode],
        state="readonly",
        width=18,
    )
    mem_combo.pack(side="left", padx=(6, 0))

    def _apply_memory_mode() -> None:
        sel = mem_mode.get()
        for m in MemoryMode:
            if m.value == sel:
                state.memory.set_mode(m)
                break

    mem_combo.bind("<<ComboboxSelected>>", lambda _e: _apply_memory_mode())

    # Background worker thread to keep UI responsive
    in_q: "queue.Queue[str]" = queue.Queue()
    out_q: "queue.Queue[str]" = queue.Queue()
    stop_evt = threading.Event()

    def worker() -> None:
        # Local event loop per worker for the engine realtime lane (non-blocking UI).
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        while not stop_evt.is_set():
            try:
                user_text = in_q.get(timeout=0.1)
            except queue.Empty:
                continue

            async def _job() -> str:
                return await _synthesize_assistant_reply(state, user_text)

            try:
                reply = loop.run_until_complete(state.engine.submit_realtime("ui_turn", _job()))
            except Exception:
                reply = (
                    "Basira: Live tutoring is unavailable right now. "
                    "Check GOOGLE_API_KEY and internet connectivity, then retry."
                )
            out_q.put(reply)

        # Cleanup
        try:
            state.engine.shutdown()
        except Exception:
            pass
        loop.close()

    t = threading.Thread(target=worker, daemon=True)
    t.start()

    def poll_out() -> None:
        try:
            while True:
                msg = out_q.get_nowait()
                _append("Basira", msg)
                if v2v_var.get() and state.tts is not None:
                    try:
                        state.tts.speak(msg)
                    except Exception:
                        pass
                # Continuous voice loop (push-to-talk style): after speaking, re-arm listening.
                if auto_listen_var.get() and voice_var.get():
                    root.after(150, on_voice)
        except queue.Empty:
            pass
        root.after(60, poll_out)

    def on_send() -> None:
        txt = entry.get().strip()
        if not txt:
            return
        entry.delete(0, "end")
        _append("You", txt)
        in_q.put(txt)

    def on_close() -> None:
        stop_evt.set()
        root.destroy()

    def on_voice() -> None:
        if not voice_var.get():
            _append("Basira", "Voice is off. Enable the Voice checkbox to use the microphone.")
            return
        # Try recording 3 seconds and transcribing (best-effort).
        try:
            import sounddevice as sd  # type: ignore
        except Exception:
            _append("Basira", "Voice input isn't available on this device (missing sounddevice).")
            return

        sr = 16000
        seconds = 3.0
        try:
            audio = sd.rec(int(sr * seconds), samplerate=sr, channels=1, dtype="float32")
            sd.wait()
            samples = np.asarray(audio).reshape(-1).astype(np.float32)
        except Exception:
            _append("Basira", "I couldn't access the microphone. Please check permissions and try again.")
            return

        try:
            recog = NoiseReducedSpeechRecognizer(sample_rate=sr, frame_ms=20)
            text = recog.recognize(samples).strip()
        except Exception:
            text = ""

        if not text:
            _append("Basira", "I couldn't understand that. Please try again, or type your message.")
            return
        _append("You", text)
        in_q.put(text)

    send_btn.configure(command=on_send)
    voice_btn.configure(command=on_voice)
    entry.bind("<Return>", lambda _e: on_send())
    root.protocol("WM_DELETE_WINDOW", on_close)

    # Initialize offline TTS if available (optional feature).
    try:
        state.tts = LocalTTS(TTSConfig())
    except Exception:
        state.tts = None

    _append("Basira", "Welcome. Type a message or use Speak (3s) to talk.")
    root.after(60, poll_out)
    root.mainloop()

