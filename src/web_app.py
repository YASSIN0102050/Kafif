"""
Simple web interface for Smart Basira (voice-to-voice for blind students).
Run: python -m src.web_app
Open: http://localhost:5000  (use Chrome or Edge for best speech support)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(_ROOT))

from dotenv import load_dotenv

load_dotenv()

try:
    from flask import Flask, jsonify, render_template, request
except ImportError:
    print("pip install flask")
    sys.exit(1)

from ai.routing import analyze_message
from ai.tutor import SocraticTutor, TutorContext
from memory.manager import MemoryManager, MemoryMode
from speech_utils import prepare_text_for_speech

app = Flask(
    __name__,
    static_folder=str(_ROOT / "static"),
    template_folder=str(_ROOT / "templates"),
)

_tutor = SocraticTutor()
_memory = MemoryManager(mode=MemoryMode.SESSION_ONLY)
_turn_count = 0


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/voice/config")
def voice_config():
    """Hints for the browser voice UI (no audio streaming on server)."""
    return jsonify(
        {
            "recognition_lang": "ar-EG",
            "fallback_lang": "en-US",
            "default_tts_rate": 1.4,
            "min_rate": 0.5,
            "max_rate": 3.0,
            "space_hold_hint": "Hold Spacebar to talk (when input is empty).",
        }
    )


@app.route("/chat", methods=["POST"])
def chat():
    global _turn_count
    data = request.json or {}
    user_msg = data.get("message", "").strip()
    if not user_msg:
        return jsonify({"error": "empty message"}), 400

    _turn_count += 1
    cli = 0.3

    memories = _memory.retrieve(user_msg, k=3)
    _memory.add_turn("user", user_msg, cli)

    analysis = analyze_message(user_msg)

    ctx = TutorContext(
        user_text=user_msg,
        curriculum_hint=analysis.curriculum_hint,
        cognitive_load_index=cli,
        frustration_probability=0.2,
        recalled_memories=memories,
        top_topic=_memory.profile.top_topic(),
        session_turn_count=_turn_count,
        intent=analysis.intent_str,
        domain=analysis.domain_str,
    )

    reply = _tutor.generate_reply(ctx)
    _memory.add_turn("assistant", reply, cli)

    return jsonify(
        {
            "reply": reply,
            "reply_speakable": prepare_text_for_speech(reply),
            "intent": analysis.intent_str,
            "domain": analysis.domain_str,
            "cli": cli,
            "turn": _turn_count,
        }
    )


if __name__ == "__main__":
    print("\n🌟 Smart Basira Web Interface (Voice-to-Voice)")
    print("   افتح المتصفح على: http://localhost:5000")
    print("   يُفضّل Chrome أو Edge لتفعيل الميكروفون والقراءة الصوتية.\n")
    app.run(debug=False, port=5000, host="0.0.0.0")
