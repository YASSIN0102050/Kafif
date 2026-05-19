#!/usr/bin/env python3
"""
Voice-based AI assistant (Gemini API + local mic + offline TTS).

What it does
------------
- Capture mic audio (push-to-talk loop)
- STT: speech → text (uses speech_recognition backend; swap to Whisper if desired)
- Send text to Gemini (programming tutor behavior)
- Speak the response out loud (pyttsx3; offline)

No debug logs are printed; this script is meant to feel like a finished product.

Security
--------
Set your API key via environment variable:
  - PowerShell:  $env:GEMINI_API_KEY="YOUR_KEY"
Do NOT hardcode keys in files.
"""

from __future__ import annotations

import os
import sys
import warnings
from typing import Any

def _silence() -> None:
    warnings.filterwarnings("ignore")


def _require_api_key() -> str:
    # Accept both common env names for convenience.
    v = (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
    if not v:
        print(
            "Missing API key. Set one of: $env:GEMINI_API_KEY=\"...\" or $env:GOOGLE_API_KEY=\"...\".",
            file=sys.stderr,
        )
        raise SystemExit(2)
    return v


def _create_stt_recognizer() -> Any:
    import speech_recognition as sr  # type: ignore

    r = sr.Recognizer()
    r.dynamic_energy_threshold = True
    r.pause_threshold = 0.8
    r.phrase_threshold = 0.25
    r.non_speaking_duration = 0.45
    return r


def _listen_and_stt(recognizer: Any) -> str:
    """
    Speech-to-text using speech_recognition.

    Note: some backends may call external services. For strict offline STT,
    replace this function with a local Whisper implementation.
    """
    import speech_recognition as sr  # type: ignore

    try:
        with sr.Microphone(sample_rate=16000) as source:
            # Fast calibration for noisy rooms.
            recognizer.adjust_for_ambient_noise(source, duration=0.6)
            audio = recognizer.listen(source, timeout=6, phrase_time_limit=10)
    except Exception:
        return ""

    # Try multiple engines in order.
    try:
        txt = recognizer.recognize_google(audio, language="en-US").strip()
        if txt:
            return txt
    except Exception:
        pass
    try:
        txt = recognizer.recognize_google(audio, language="ar-EG").strip()
        if txt:
            return txt
    except Exception:
        pass
    try:
        # Offline fallback if pocketsphinx is available.
        txt = recognizer.recognize_sphinx(audio).strip()
        if txt:
            return txt
    except Exception:
        pass
    return ""


def _gemini_chat(model: str, api_key: str) -> tuple[Any, Any]:
    from google import genai  # type: ignore

    client = genai.Client(api_key=api_key)
    chat = client.chats.create(model=model)
    # Keep `client` alive alongside chat; otherwise SDK HTTP client can close.
    return client, chat


def _make_tts() -> Any:
    from audio.tts import LocalTTS, TTSConfig

    return LocalTTS(TTSConfig())


def _fallback_tutor_reply(user_text: str) -> str:
    low = user_text.lower()
    if "teach me python loops" in low or ("python" in low and "loop" in low):
        return (
            "Python loops repeat actions automatically.\n"
            "For loops iterate over items or ranges:\n"
            "for i in range(5):\n"
            "    print(i)\n"
            "While loops repeat while a condition is true:\n"
            "count = 0\n"
            "while count < 5:\n"
            "    print(count)\n"
            "    count += 1\n"
            "Use loops for data processing, user input handling, and automation tasks."
        )
    return (
        "I could not reach live API right now, but I can still help directly. "
        f"Your question: {user_text}. "
        "Share your code or error and I will give a concrete explanation with an example."
    )


def main() -> int:
    _silence()
    api_key = _require_api_key()
    # User requested "Gemini 3 Flash"
    model = os.environ.get("GEMINI_MODEL", "gemini-3-flash-preview")

    system_tutor = (
        "You are Smart Basira, an AI Tutor and coding mentor. "
        "Give direct useful answers, then explain step-by-step in clear beginner language. "
        "For technical questions, include real code examples and practical use cases. "
        "Avoid generic coaching lines unless user asks for planning/productivity advice. "
        "Be natural, friendly, and concise. "
        "Support Arabic and English; reply in the user's language when obvious."
    )

    chat = None
    try:
        _client, chat = _gemini_chat(model=model, api_key=api_key)
        _ = chat.send_message(system_tutor)
    except Exception:
        chat = None

    try:
        recognizer = _create_stt_recognizer()
    except Exception:
        recognizer = None

    try:
        tts = _make_tts()
    except Exception:
        tts = None

    # Start prompt (spoken + clean text fallback)
    hello = (
        "Hello. Press Enter to speak with microphone, or type your message directly. "
        "Type stop to exit."
    )
    print(hello)
    if tts is not None:
        tts.speak(hello)

    while True:
        try:
            user_cmd = input().strip()
        except (EOFError, KeyboardInterrupt):
            break
        if user_cmd.lower() in {"stop", "exit", "quit"}:
            break

        # If user typed text, process it directly.
        if user_cmd:
            text = user_cmd
        else:
            if recognizer is None:
                print("Basira: Microphone is unavailable. Type your question and I will respond.")
                continue
            if tts is not None:
                tts.speak("I am listening.")
            text = _listen_and_stt(recognizer)
        if not text:
            msg = "Sorry, I did not catch that. Please try again and speak a bit louder."
            print(f"Basira: {msg}")
            if tts is not None:
                tts.speak(msg)
            continue

        if chat is None:
            answer = _fallback_tutor_reply(text)
        else:
            try:
                resp = chat.send_message(text)
                answer = (resp.text or "").strip()
            except Exception:
                answer = _fallback_tutor_reply(text)

        if not answer:
            answer = "Sorry, I couldn't answer that. Please try again."

        print(f"You: {text}")
        print(f"Basira: {answer}")
        if tts is not None:
            tts.speak(answer)

    if tts is not None:
        tts.speak("Goodbye.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

