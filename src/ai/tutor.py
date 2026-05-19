"""
Gemini-powered tutoring engine with intent + domain routing.

Direct answers by default. Socratic only on explicit opt-in.
Domain-aware — does not treat all topics as programming.
"""

from __future__ import annotations

import asyncio
import os
import re
from dataclasses import dataclass, replace
from typing import Optional

from ai.domain import domain_guidance
from ai.intent import is_casual_message
from ai.routing import analyze_message

from google import genai
from google.genai import errors as genai_errors
from google.genai import types


@dataclass(frozen=True)
class TutorContext:
    user_text: str
    curriculum_hint: str
    cognitive_load_index: float
    frustration_probability: float
    recalled_memories: list[str]
    top_topic: Optional[str]
    session_turn_count: int
    intent: str = "direct_request"
    domain: str = "general"


class TutorServiceError(RuntimeError):
    """Raised when live tutoring cannot complete after retries/fallbacks."""


class OllamaBackend:
    def __init__(self, model: str = "llama3", base_url: str = "http://localhost:11434") -> None:
        self._model = model
        self._base_url = base_url

    def is_available(self) -> bool:
        try:
            import urllib.request

            urllib.request.urlopen(f"{self._base_url}/api/tags", timeout=1)
            return True
        except Exception:
            return False

    def generate(self, prompt: str, system: str = "") -> str:
        import json
        import urllib.request

        payload = json.dumps(
            {
                "model": self._model,
                "prompt": prompt,
                "system": system,
                "stream": False,
                "options": {"temperature": 0.7, "num_predict": 512},
            }
        ).encode()
        req = urllib.request.Request(
            f"{self._base_url}/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read())
            return data.get("response", "").strip()


class SocraticTutor:
    """Intent- and domain-routed tutor."""

    def __init__(
        self,
        model: str = "gemini-3-flash-preview",
        temperature: float = 0.7,
    ) -> None:
        api_key = os.getenv("GOOGLE_API_KEY", "").strip()
        self._client = genai.Client(api_key=api_key) if api_key else None
        self._model = model
        self._temperature = temperature
        self._fallback_models = [
            self._model,
            "gemini-3-flash-preview",
            "models/gemini-2.5-flash",
            "models/gemini-1.5-flash",
        ]
        self._ollama = OllamaBackend()

    @staticmethod
    def _is_programming_domain(ctx: TutorContext) -> bool:
        return ctx.domain == "programming"

    @staticmethod
    def _extract_code_snippets(user_text: str) -> list[str]:
        fenced = re.findall(r"```(?:\w+)?\s*([\s\S]*?)```", user_text, flags=re.IGNORECASE)
        if fenced:
            return [block.strip() for block in fenced if block.strip()]
        lines = user_text.splitlines()
        inline = [ln for ln in lines if any(tok in ln for tok in ("def ", "for ", "if ", "while ", "="))]
        joined = "\n".join(inline).strip()
        return [joined] if joined else []

    @staticmethod
    def _predict_logic_gaps(user_text: str, top_topic: Optional[str]) -> list[str]:
        low = user_text.lower()
        hints: list[str] = []
        if "for " in low and "range" in low:
            hints.append("Potential off-by-one risk in loop boundaries.")
        if "if " in low and "else" not in low:
            hints.append("Conditional flow may miss an alternate branch.")
        if top_topic == "debugging":
            hints.append("Isolate the smallest failing test case before patching.")
        return hints[:4]

    @staticmethod
    def _voice_base() -> str:
        return (
            "You are Smart Basira, an expert tutor for blind and low-vision students. "
            "Replies are read aloud — use plain spoken sentences. "
            "Avoid markdown unless the user needs code. Never say 'As an AI'. "
            "Match the user's language (Arabic or English)."
        )

    def _domain_block(self, ctx: TutorContext) -> str:
        return (
            f"\nDOMAIN (mandatory): {domain_guidance(ctx.domain)}\n"
            "Never answer a non-programming question with debugging or syntax advice."
        )

    def _build_system_prompt(self, ctx: TutorContext) -> str:
        base = self._voice_base() + self._domain_block(ctx)

        if is_casual_message(ctx.user_text):
            return base + " Brief social message: one warm sentence. No teaching. No questions."

        if ctx.intent == "direct_request":
            return (
                base
                + "\n\nDIRECT REQUEST MODE — MANDATORY:\n"
                "1. Answer fully and immediately in your first sentences.\n"
                "2. Do NOT ask any question before or after the answer.\n"
                "3. Do NOT use Socratic method. Do NOT redirect.\n"
                "4. Stay strictly in the detected subject domain.\n"
                "5. Provide complete explanations, roadmaps, definitions, or solutions as requested.\n"
                f"Cognitive load: {ctx.cognitive_load_index:.0%}. "
                + ("Use simpler words. " if ctx.cognitive_load_index > 0.7 else "")
            )

        if ctx.intent == "teaching_mode":
            return (
                base
                + "\n\nTEACHING MODE:\n"
                "1. Structure: concept, steps, example — in the correct domain.\n"
                "2. Deliver content first; do not open with a question.\n"
                "3. At most ONE short check question at the very end, optional.\n"
                "4. No Socratic interviewing."
            )

        return (
            base
            + "\n\nSOCRATIC MODE (user explicitly opted in):\n"
            "Ask guiding questions only. One at a time. Stay in the correct domain.\n"
            "Do not give the full answer unless the student is stuck."
        )

    def _build_prompt(self, ctx: TutorContext) -> str:
        if is_casual_message(ctx.user_text):
            return f"User: {ctx.user_text}\nOne short friendly sentence only."

        memories = "\n".join(f"- {m}" for m in ctx.recalled_memories[:3]) or "- None"
        code_section = ""
        if self._is_programming_domain(ctx) or "```" in ctx.user_text:
            snippets = self._extract_code_snippets(ctx.user_text)
            code_section = f"\nCode (if relevant):\n{chr(10).join(snippets) if snippets else 'None'}\n"

        domain_note = f"Detected domain: {ctx.domain}. Topic context: {ctx.curriculum_hint}."

        if ctx.intent == "direct_request":
            return (
                f"{domain_note}\n\n"
                f"User request:\n{ctx.user_text}\n\n"
                f"Memories:\n{memories}"
                f"{code_section}\n\n"
                "Give a complete direct answer in the correct domain. "
                "No questions. No Socratic method. No programming advice unless domain is programming."
            )

        if ctx.intent == "teaching_mode":
            notes = ""
            if self._is_programming_domain(ctx):
                gaps = self._predict_logic_gaps(ctx.user_text, ctx.top_topic)
                notes = "\n".join(f"- {g}" for g in gaps) or "- None"
            return (
                f"{domain_note}\n\n"
                f"User wants to learn:\n{ctx.user_text}\n\n"
                f"Memories:\n{memories}\n\n"
                f"Notes:\n{notes or 'N/A'}"
                f"{code_section}\n\n"
                "Structured lesson in the correct domain. Answer first."
            )

        return (
            f"{domain_note}\n\n"
            f"User (Socratic opt-in):\n{ctx.user_text}\n\n"
            f"Memories:\n{memories}\n\n"
            "One guiding question in the correct domain — do not give the full answer yet."
        )

    @staticmethod
    def _local_fallback_reply(ctx: TutorContext) -> str:
        """Domain-aware offline fallback. Defaults to direct helpful content."""
        text_low = ctx.user_text.strip().lower()

        casual_replies = {
            "hi": "Hello! What would you like help with?",
            "hello": "Hi! I'm ready when you are.",
            "thanks": "You're welcome!",
            "شكرا": "العفو!",
            "سلام": "أهلاً! كيف أقدر أساعدك؟",
        }
        for key, reply in casual_replies.items():
            if key in text_low:
                return reply

        if is_casual_message(ctx.user_text):
            return "I'm here — tell me what you need."

        if ctx.intent == "socratic_mode":
            return "What have you tried so far, and which part feels unclear?"

        domain = ctx.domain

        if domain == "game_design":
            return (
                "In game design, start with the core player fantasy and one main mechanic. "
                "Define a clear goal, obstacles, and rewards, then playtest early. "
                "Balance challenge and fairness so players feel skilled, not frustrated."
            )
        if domain == "psychology":
            return (
                "In psychology, name the behavior or mental process first, then explain "
                "what triggers it and what outcome it produces. "
                "Use everyday examples and well-known concepts like motivation, attention, or habit."
            )
        if domain == "science":
            return (
                "In science, state the principle or law, explain the mechanism step by step, "
                "and give a concrete example from the real world. "
                "Separate observation from conclusion."
            )
        if domain == "education":
            return (
                "In education, clarify the learning goal, break content into small steps, "
                "use examples, then check understanding with one simple task. "
                "Match difficulty to the learner's level."
            )

        if domain == "programming":
            low = ctx.user_text.lower()
            if "loop" in low or "for " in low or "while " in low:
                return (
                    "A for loop repeats code for each item in a sequence. "
                    "A while loop repeats until a condition becomes false. "
                    "Use for when you know the count; use while when you wait for a condition."
                )
            if "error" in low or "traceback" in low:
                return (
                    "Read the last line of the traceback for the error type. "
                    "Go to that line and check names, indentation, and missing colons."
                )
            return (
                "State the goal, write the smallest working example, run it, then extend. "
                "Share the exact error or code if you want a precise fix."
            )

        return (
            f"Here is a direct answer to your question about: {ctx.user_text[:100]}. "
            "State the main idea, explain it in simple steps, and give one concrete example. "
            "Tell me the subject if you want a deeper follow-up."
        )

    def _call_llm(self, ctx: TutorContext, system_instruction: str, prompt: str) -> Optional[str]:
        tried: list[str] = []
        for model_name in self._fallback_models:
            if self._client is None:
                break
            if model_name in tried:
                continue
            tried.append(model_name)
            try:
                response = self._client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=self._temperature,
                        system_instruction=system_instruction,
                    ),
                )
                text = (response.text or "").strip()
                if text:
                    return text
            except genai_errors.ClientError:
                continue
            except Exception:  # noqa: BLE001
                continue
        if self._ollama.is_available():
            try:
                return self._ollama.generate(prompt, system_instruction)
            except Exception:
                pass
        return None

    def _generate_direct_reply(self, ctx: TutorContext) -> str:
        system_instruction = self._build_system_prompt(ctx)
        prompt = self._build_prompt(ctx)
        text = self._call_llm(ctx, system_instruction, prompt)
        return text if text else self._local_fallback_reply(ctx)

    def _generate_teaching_reply(self, ctx: TutorContext) -> str:
        system_instruction = self._build_system_prompt(ctx)
        prompt = self._build_prompt(ctx)
        text = self._call_llm(ctx, system_instruction, prompt)
        return text if text else self._local_fallback_reply(ctx)

    def _generate_socratic_reply(self, ctx: TutorContext) -> str:
        system_instruction = self._build_system_prompt(ctx)
        prompt = self._build_prompt(ctx)
        text = self._call_llm(ctx, system_instruction, prompt)
        return text if text else self._local_fallback_reply(ctx)

    def generate_reply(self, ctx: TutorContext) -> str:
        analysis = analyze_message(ctx.user_text)
        ctx = replace(
            ctx,
            intent=analysis.intent_str,
            domain=analysis.domain_str,
            curriculum_hint=analysis.curriculum_hint,
        )

        if ctx.intent == "direct_request":
            return self._generate_direct_reply(ctx)
        if ctx.intent == "teaching_mode":
            return self._generate_teaching_reply(ctx)
        return self._generate_socratic_reply(ctx)

    async def generate_reply_async(self, ctx: TutorContext) -> str:
        return await asyncio.to_thread(self.generate_reply, ctx)
