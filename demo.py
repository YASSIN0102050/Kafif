#!/usr/bin/env python3
"""
Smart Basira — Interactive Demo
تشغيل: python demo.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from dotenv import load_dotenv

load_dotenv()


def demo_ast_sonification():
    """Demo 1: Auditory Syntax Trees — الابتكار الرئيسي"""
    print("\n" + "=" * 60)
    print("🎵 Demo 1: تحويل كود Python لصوت مكاني")
    print("=" * 60)

    from audio.sonifier import AuditorySyntaxSonifier

    sonifier = AuditorySyntaxSonifier()

    code_samples = {
        "for loop": """
for i in range(5):
    print(i)
    result = i * 2
""",
        "if/else branching": """
x = 10
if x > 5:
    print("كبير")
else:
    print("صغير")
""",
        "syntax error": "def broken(:",
    }

    for name, code in code_samples.items():
        print(f"\n📋 الكود ({name}):")
        print(code.strip())
        tree, error_events = sonifier.parse_or_discord(code)
        if error_events:
            print(f"  🔴 خطأ تركيبي — {len(error_events)} إشارة صوتية تنبيه")
            for ev in error_events:
                print(f"     • تردد: {ev.frequency_hz}Hz | مدة: {ev.duration_s}s | pan: {ev.pan:+.2f}")
        else:
            events = sonifier.build_plan(tree)
            print(f"  ✅ {len(events)} حدث صوتي مكاني:")
            for ev in events[:5]:
                direction = "يسار ←" if ev.pan < -0.3 else "→ يمين" if ev.pan > 0.3 else "⟷ وسط"
                print(f"     • {ev.kind.value}: {ev.frequency_hz:.0f}Hz | {direction} | {ev.metadata}")


def demo_cognitive_load():
    """Demo 2: قياس الحمل المعرفي"""
    print("\n" + "=" * 60)
    print("🧠 Demo 2: نموذج الإدراك المعرفي")
    print("=" * 60)

    import random

    from ai.intelligence import CognitiveLoadQuantifier, HybridCognitiveModel, InteractionSample

    random.seed(42)
    samples = []
    for _ in range(30):
        frustrated = random.random() > 0.6
        latencies = [
            random.uniform(300, 800) if frustrated else random.uniform(80, 200) for _ in range(20)
        ]
        samples.append(
            InteractionSample(
                inter_key_latencies_ms=latencies,
                error_correction_latency_ms=random.uniform(500, 1500) if frustrated else 0,
                voice_command_hesitation_ms=random.uniform(800, 2000) if frustrated else 0,
                label_frustrated=int(frustrated),
            )
        )

    model = HybridCognitiveModel()
    model.fit(samples)
    clq = CognitiveLoadQuantifier()

    test_cases = [
        ("طالب مرتاح", [100, 120, 90, 110], 0, 0),
        ("طالب متعب قليلاً", [250, 300, 280, 260], 400, 300),
        ("طالب محبط جداً", [600, 700, 650, 800], 1200, 1500),
    ]

    for name, latencies, err_lat, voice_hes in test_cases:
        sample = InteractionSample(latencies, err_lat, voice_hes, 0)
        fp = model.predict_frustration_proba(sample)
        cli = clq.compute(sample, fp)
        reroute = clq.should_reroute(cli)
        bar = "█" * int(cli * 20) + "░" * (20 - int(cli * 20))
        print(f"\n  👤 {name}")
        print(f"     CLI: [{bar}] {cli:.2f}")
        print(f"     احتمال الإحباط: {fp:.1%}")
        print(f"     توصية: {'⚠️  تبسيط المحتوى' if reroute else '✅ استمر'}")


def demo_memory():
    """Demo 3: الذاكرة الدلالية"""
    print("\n" + "=" * 60)
    print("💾 Demo 3: الذاكرة الدلالية المحلية")
    print("=" * 60)

    from memory.manager import MemoryManager, MemoryMode

    mem = MemoryManager(mode=MemoryMode.SESSION_ONLY)

    turns = [
        ("user", "كيف أكتب for loop في Python؟"),
        ("assistant", "الـ for loop بيتكرر على عناصر sequence..."),
        ("user", "ما الفرق بين while و for؟"),
        ("assistant", "while بيستمر لحد ما الشرط يبقى False..."),
        ("user", "عندي خطأ في الكود: IndexError"),
    ]

    for role, text in turns:
        mem.add_turn(role, text, cli=0.3)

    query = "loop python"
    results = mem.retrieve(query, k=2)
    print(f"\n  🔍 البحث عن: '{query}'")
    print("  📚 النتائج:")
    for r in results:
        print(f"     • {r[:80]}...")

    profile = mem.profile
    print(f"\n  👤 الملف المعرفي:")
    print(f"     عدد الأدوار: {profile.turns}")
    print(f"     المواضيع: {profile.topic_counts}")
    print(f"     الموضوع الأكثر: {profile.top_topic()}")
    print(f"     مستوى الصعوبة المقدر: {profile.difficulty_level:.2f}")


def demo_voice_intent():
    """Demo 5: Intent Classification — casual vs educational vs code."""
    print("\n" + "=" * 60)
    print("🗣️  Demo 5: Conversational Intelligence — Intent Classifier")
    print("=" * 60)

    from ai.intent import Intent, classify, intent_to_str
    from ai.tutor import SocraticTutor, TutorContext

    tutor = SocraticTutor()
    tutor._client = None

    test_inputs = [
        "Hello!",
        "Hi there",
        "Thanks",
        "شكراً",
        "أهلا",
        "How do Python loops work?",
        "What is the difference between a list and a tuple?",
        "كيف أكتب for loop؟",
        "def broken(:",
        "for i in range(5):\n    print(i)",
    ]

    label_map = {
        Intent.DIRECT_REQUEST: "✅ DIRECT",
        Intent.TEACHING_MODE: "📚 TEACHING",
        Intent.SOCRATIC_MODE: "❓ SOCRATIC",
    }

    for text in test_inputs:
        intent = classify(text)
        ctx = TutorContext(
            user_text=text,
            curriculum_hint="Python basics",
            cognitive_load_index=0.3,
            frustration_probability=0.1,
            recalled_memories=[],
            top_topic="general",
            session_turn_count=1,
            intent=intent_to_str(intent),
        )
        reply = tutor.generate_reply(ctx)
        short_text = text[:40].replace("\n", "↵")
        print(f'\n  Input:  "{short_text}"')
        print(f"  Intent: {label_map[intent]}")
        print(f"  Reply:  {reply[:120]}")


def demo_tutor_offline():
    """Demo 4: المعلم بدون إنترنت"""
    print("\n" + "=" * 60)
    print("🎓 Demo 4: المعلم السقراطي (وضع offline)")
    print("=" * 60)

    from ai.tutor import SocraticTutor, TutorContext

    tutor = SocraticTutor()

    ctx = TutorContext(
        user_text="أنا مش فاهم إزاي الـ Python loop بتشتغل",
        curriculum_hint="Python basics: loops and iteration",
        cognitive_load_index=0.4,
        frustration_probability=0.2,
        recalled_memories=["الطالب سأل قبل كده عن variables"],
        top_topic="loops",
        session_turn_count=3,
    )

    tutor._client = None
    reply = tutor.generate_reply(ctx)
    print("\n  🤖 رد المعلم (offline fallback):")
    print("  " + reply.replace("\n", "\n  "))


if __name__ == "__main__":
    print("\n" + "🌟" * 30)
    print("      Smart Basira — Interactive Demo")
    print("      نظام تعليم مساعد للمكفوفين وضعاف البصر")
    print("🌟" * 30)

    demos = {
        "1": ("AST Sonification — تحويل كود لصوت", demo_ast_sonification),
        "2": ("الإدراك المعرفي — قياس الإحباط", demo_cognitive_load),
        "3": ("الذاكرة الدلالية المحلية", demo_memory),
        "4": ("المعلم السقراطي offline", demo_tutor_offline),
        "5": ("تصنيف النية والردود القصيرة", demo_voice_intent),
        "all": ("كل الـ demos", None),
    }

    print("\nاختار demo:")
    for k, (name, _) in demos.items():
        print(f"  [{k}] {name}")

    choice = input("\nاختارك (أو Enter للكل): ").strip() or "all"

    if choice == "all":
        for _, fn in demos.values():
            if fn:
                fn()
    elif choice in demos and demos[choice][1]:
        demos[choice][1]()
    else:
        print("اختيار غير صحيح")

    print("\n" + "=" * 60)
    print("✅ انتهى الـ Demo")
    print("لتشغيل النظام الكامل: python -m src.smart_basira_cli --ui")
    print("=" * 60 + "\n")
