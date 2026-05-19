"""
Smart Basira — Full Voice Conversation Mode
===========================================
Integrates speech-to-text, intent classification, the Socratic tutor pipeline,
session memory, and TTS into one continuous voice loop.

Run:
    python -m src.voice_mode

STT backend priority:
    1. faster-whisper (local, offline)
    2. speech_recognition + Google STT (online)
    3. keyboard fallback
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(_ROOT))

from dotenv import load_dotenv

load_dotenv()

from ai.routing import analyze_message
from ai.tutor import SocraticTutor, TutorContext
from audio.tts import TTSEngine
from memory.manager import MemoryManager, MemoryMode
from speech_utils import prepare_text_for_speech


class WhisperSTT:
    """Local offline STT using faster-whisper."""

    def __init__(self, model_size: str = "base") -> None:
        from faster_whisper import WhisperModel  # type: ignore

        self._model = WhisperModel(model_size, device="cpu", compute_type="int8")

    def transcribe(self, audio_path: str, language: str | None = None) -> str:
        segments, _ = self._model.transcribe(
            audio_path,
            language=language,
            beam_size=3,
            vad_filter=True,
        )
        return " ".join(seg.text.strip() for seg in segments).strip()


class SpeechRecognitionSTT:
    """STT using speech_recognition (Google online → Sphinx offline)."""

    def __init__(self) -> None:
        import speech_recognition as sr  # type: ignore

        self._sr = sr
        self._recognizer = sr.Recognizer()
        self._recognizer.dynamic_energy_threshold = True
        self._recognizer.pause_threshold = 0.8
        self._recognizer.phrase_threshold = 0.25
        self._recognizer.non_speaking_duration = 0.5

    def listen(self, timeout: int = 8, phrase_limit: int = 15) -> str:
        with self._sr.Microphone(sample_rate=16_000) as source:
            self._recognizer.adjust_for_ambient_noise(source, duration=0.5)
            try:
                audio = self._recognizer.listen(
                    source, timeout=timeout, phrase_time_limit=phrase_limit
                )
            except self._sr.WaitTimeoutError:
                return ""

        for lang in ("ar-EG", "en-US"):
            try:
                text = self._recognizer.recognize_google(audio, language=lang).strip()
                if text:
                    return text
            except Exception:
                pass

        try:
            return self._recognizer.recognize_sphinx(audio).strip()
        except Exception:
            return ""


def _build_stt(whisper_model: str = "base") -> tuple[str, object | None]:
    try:
        return "whisper", WhisperSTT(model_size=whisper_model)
    except ImportError:
        pass
    try:
        return "google_sr", SpeechRecognitionSTT()
    except ImportError:
        pass
    return "none", None


class VoiceCLIEstimator:
    """Estimates cognitive load from voice-mode signals (no keystrokes)."""

    _FILLERS = {"um", "uh", "hmm", "err", "آه", "اممم", "يعني", "إممم", "اه"}

    def __init__(self) -> None:
        self._retry_count = 0
        self._last_response_ts = time.time()

    def record_retry(self) -> None:
        self._retry_count += 1

    def reset_retry(self) -> None:
        self._retry_count = 0

    def mark_user_started(self) -> None:
        self._last_response_ts = time.time()

    def estimate(self, transcribed_text: str) -> float:
        words = transcribed_text.lower().split()
        filler_ratio = sum(1 for w in words if w in self._FILLERS) / max(len(words), 1)
        retry_penalty = min(self._retry_count * 0.15, 0.45)
        latency = time.time() - self._last_response_ts
        latency_score = min(max((latency - 1.0) / 7.0, 0.0), 0.4)
        cli = filler_ratio * 0.3 + retry_penalty + latency_score
        return round(min(cli, 1.0), 3)


class VoiceConversationLoop:
    """Continuous voice conversation loop for Smart Basira."""

    def __init__(
        self,
        language: str = "auto",
        tts_voice: str = "ar-EG-ShakirNeural",
        whisper_model: str = "base",
    ) -> None:
        self._language = language
        self._tts_voice = tts_voice
        self._tts = TTSEngine(lang="ar" if tts_voice.lower().startswith("ar") else "en", default_voice=tts_voice)

        backend_name, self._stt = _build_stt(whisper_model)
        self._stt_backend = backend_name
        self._whisper_model = whisper_model

        self._tutor = SocraticTutor()
        self._memory = MemoryManager(mode=MemoryMode.SESSION_ONLY)
        self._cli_estimator = VoiceCLIEstimator()
        self._turn = 0

        print(f"[Voice Mode] STT backend: {backend_name}")
        print("[Voice Mode] Say 'stop' or 'إيقاف' at any time to exit.\n")

    def run(self) -> None:
        welcome = (
            "Hello! I am Smart Basira, your voice tutor. "
            "Speak when you hear the ready tone. "
            "You can speak in Arabic or English."
        )
        self._speak(welcome)

        while True:
            try:
                user_text = self._listen_turn()
            except KeyboardInterrupt:
                break

            if not user_text:
                continue

            if self._is_stop_command(user_text):
                self._speak("Goodbye! Keep learning.")
                break

            reply = self._process_turn(user_text)
            self._speak(reply)

    def _listen_turn(self) -> str:
        self._cli_estimator.reset_retry()
        self._speak_ready_cue()
        print("🎤  Listening...")
        self._cli_estimator.mark_user_started()

        for attempt in range(3):
            text = self._transcribe()
            if text:
                print(f"👤  You: {text}")
                return text
            self._cli_estimator.record_retry()
            if attempt < 2:
                self._speak("Sorry, I did not hear you. Please try again.")

        return ""

    def _speak_ready_cue(self) -> None:
        """Short spoken cue so blind users know it is safe to speak."""
        time.sleep(0.2)

    def _transcribe(self) -> str:
        if self._stt is None:
            try:
                return input("(Type your message): ").strip()
            except EOFError:
                return ""

        if self._stt_backend == "whisper":
            import sounddevice as sd  # type: ignore
            import soundfile as sf  # type: ignore

            duration = 8
            sample_rate = 16_000
            print(f"   (recording up to {duration}s — speak now)")
            audio = sd.rec(
                int(duration * sample_rate),
                samplerate=sample_rate,
                channels=1,
                dtype="int16",
            )
            sd.wait()
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                tmp = f.name
            sf.write(tmp, audio, sample_rate)
            lang = None if self._language == "auto" else self._language
            text = self._stt.transcribe(tmp, language=lang)
            try:
                os.unlink(tmp)
            except OSError:
                pass
            return text

        return self._stt.listen()

    def _process_turn(self, user_text: str) -> str:
        self._turn += 1
        cli = self._cli_estimator.estimate(user_text)
        analysis = analyze_message(user_text)

        memories = self._memory.retrieve(user_text, k=3)
        self._memory.add_turn("user", user_text, cli)

        ctx = TutorContext(
            user_text=user_text,
            curriculum_hint=analysis.curriculum_hint,
            cognitive_load_index=cli,
            frustration_probability=min(cli * 1.2, 1.0),
            recalled_memories=memories,
            top_topic=self._memory.profile.top_topic(),
            session_turn_count=self._turn,
            intent=analysis.intent_str,
            domain=analysis.domain_str,
        )

        print("💭  Thinking...")
        reply = self._tutor.generate_reply(ctx)
        self._memory.add_turn("assistant", reply, cli)
        print(f"🤖  Basira: {reply}\n")
        return reply

    def _speak(self, text: str) -> None:
        clean = prepare_text_for_speech(text)
        if not clean:
            return
        self._tts.speak(clean, voice=self._tts_voice)

    @staticmethod
    def _is_stop_command(text: str) -> bool:
        low = text.strip().lower()
        return any(cmd in low for cmd in ("stop", "exit", "quit", "إيقاف", "اخرج", "وقف"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Smart Basira Voice Mode")
    parser.add_argument("--lang", default="auto", choices=["auto", "ar", "en"])
    parser.add_argument("--voice", default="ar-EG-ShakirNeural")
    parser.add_argument("--whisper-model", default="base", choices=["tiny", "base", "small"])
    args = parser.parse_args()

    loop = VoiceConversationLoop(
        language=args.lang,
        tts_voice=args.voice,
        whisper_model=args.whisper_model,
    )
    loop.run()


if __name__ == "__main__":
    main()
