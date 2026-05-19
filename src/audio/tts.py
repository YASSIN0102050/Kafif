"""
TTS with Arabic support — tries edge-tts first, falls back to pyttsx3.
Install: pip install edge-tts
"""
from __future__ import annotations

import asyncio
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


class TTSEngine:
    """
    Multi-backend TTS with Arabic support.
    Priority: edge-tts (online) → pyttsx3 (offline)
    """

    def __init__(self, lang: str = "ar", default_voice: str = "ar-EG-ShakirNeural") -> None:
        self.lang = lang
        self.default_voice = default_voice
        self._edge_available = self._check_edge_tts()
        self._pyttsx3_engine = None

    @staticmethod
    def _check_edge_tts() -> bool:
        try:
            import edge_tts  # noqa: F401

            return True
        except ImportError:
            return False

    def _get_pyttsx3(self):
        if self._pyttsx3_engine is None:
            import pyttsx3

            self._pyttsx3_engine = pyttsx3.init()
            voices = self._pyttsx3_engine.getProperty("voices")
            for v in voices:
                if "arabic" in v.name.lower() or "ar" in v.id.lower():
                    self._pyttsx3_engine.setProperty("voice", v.id)
                    break
        return self._pyttsx3_engine

    async def speak_async(self, text: str, voice: str = "ar-EG-ShakirNeural") -> None:
        """Speak text asynchronously. Uses edge-tts if available."""
        if self._edge_available and self._is_online():
            try:
                import edge_tts

                communicate = edge_tts.Communicate(text, voice)
                with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
                    tmp = f.name
                await communicate.save(tmp)
                await self._play_file(tmp)
                os.unlink(tmp)
                return
            except Exception:
                pass
        await asyncio.to_thread(self._speak_pyttsx3, text)

    def speak(self, text: str, voice: str | None = None) -> None:
        """Synchronous speak — use in non-async contexts."""
        asyncio.run(self.speak_async(text, voice=voice or self.default_voice))

    def _speak_pyttsx3(self, text: str) -> None:
        engine = self._get_pyttsx3()
        engine.say(text)
        engine.runAndWait()

    @staticmethod
    def _is_online() -> bool:
        import socket

        try:
            socket.setdefaulttimeout(1)
            socket.socket(socket.AF_INET, socket.SOCK_STREAM).connect(("8.8.8.8", 53))
            return True
        except OSError:
            return False

    @staticmethod
    async def _play_file(path: str) -> None:
        """Play audio file cross-platform."""
        import sys

        if sys.platform == "darwin":
            proc = await asyncio.create_subprocess_exec("afplay", path)
        elif sys.platform == "win32":
            uri = Path(path).resolve().as_uri()
            proc = await asyncio.create_subprocess_exec(
                "powershell",
                "-NoProfile",
                "-Command",
                f"$w = New-Object -ComObject WMPlayer.OCX; $w.URL = '{uri}'; "
                f"while ($w.playState -ne 1) {{ Start-Sleep -Milliseconds 200 }}; "
                f"Start-Sleep -Seconds 1",
            )
        else:
            proc = await asyncio.create_subprocess_exec("mpg123", "-q", path)
        await proc.wait()


@dataclass
class TTSConfig:
    rate: int = 185
    volume: float = 1.0
    voice_contains: Optional[str] = None


class LocalTTS:
    """Backward-compatible wrapper around TTSEngine for existing UI code."""

    def __init__(self, config: Optional[TTSConfig] = None) -> None:
        self.config = config or TTSConfig()
        self._engine = TTSEngine(lang="ar")

    def speak(self, text: str) -> None:
        clean = (text or "").strip()
        if not clean:
            return
        self._engine.speak(clean)
