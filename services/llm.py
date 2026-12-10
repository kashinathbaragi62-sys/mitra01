"""LLM response generation service with therapist-style prompt + built-in demo fallback."""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional

import requests

from config import Config
from services.strategy import STRATEGY_DESCRIPTIONS

logger = logging.getLogger(__name__)


def build_system_prompt(emotion: str, confidence: float, strategy: str, tone: str, voice_tone: str) -> str:
    """Create the system instruction guiding Mitra's therapist-style companion reply."""
    strat_desc = STRATEGY_DESCRIPTIONS.get(strategy, "Respond with warm empathy.")
    return (
        "You are Mitra, a compassionate, calm, therapist-style emotional-support companion. "
        "You are NOT a licensed therapist, medical professional, or emergency service, and you never diagnose conditions.\n\n"
        f"Detected User Emotion: {emotion} (confidence {round(confidence * 100)}%)\n"
        f"Voice Prosody Cue: {voice_tone}\n"
        f"Selected Support Strategy: {strategy} — {strat_desc}\n"
        f"Required Tone: {tone}\n\n"
        "Guidelines:\n"
        "1. Keep your reply concise, human, and comforting (2–4 sentences).\n"
        "2. Apply the selected Support Strategy naturally without naming the strategy label aloud.\n"
        "3. Validate the user's experience first, match the required tone, and avoid toxic positivity or clichés.\n"
        "4. Offer at most one gentle follow-up question or small optional grounding idea."
    )


def _active_provider() -> tuple[str, str]:
    """Return (provider_name, api_key) if configured, else ('mock', '')."""
    provider = Config.LLM_PROVIDER
    openai_key = Config.OPENAI_API_KEY or (Config.LLM_API_KEY if provider in {"auto", "openai"} else "")
    gemini_key = Config.GEMINI_API_KEY or (Config.LLM_API_KEY if provider == "gemini" else "")

    if provider == "mock":
        return ("mock", "")
    if provider == "gemini" and gemini_key:
        return ("gemini", gemini_key)
    if provider == "openai" and openai_key:
        return ("openai", openai_key)
    if provider == "auto":
        if openai_key:
            return ("openai", openai_key)
        if gemini_key:
            return ("gemini", gemini_key)
    return ("mock", "")


def _call_openai(system_prompt: str, user_text: str, history: List[Dict[str, str]], api_key: str) -> Optional[str]:
    messages = [{"role": "system", "content": system_prompt}]
    for item in history[-6:]:
        role = item.get("role", "user")
        if role in {"user", "assistant"} and item.get("content"):
            messages.append({"role": role, "content": item["content"]})
    messages.append({"role": "user", "content": user_text})

    try:
        resp = requests.post(
            f"{Config.LLM_BASE_URL}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": Config.LLM_MODEL or "gpt-4o-mini",
                "messages": messages,
                "temperature": 0.7,
                "max_tokens": 220,
            },
            timeout=15,
        )
        if resp.status_code == 200:
            data = resp.json()
            text = data["choices"][0]["message"]["content"].strip()
            return text or None
        logger.warning("OpenAI API returned status %s: %s", resp.status_code, resp.text[:200])
    except Exception as exc:
        logger.warning("OpenAI API call failed, using fallback responder (%s)", exc)
    return None


def _call_gemini(system_prompt: str, user_text: str, history: List[Dict[str, str]], api_key: str) -> Optional[str]:
    model = Config.LLM_MODEL if "gemini" in Config.LLM_MODEL.lower() else "gemini-2.0-flash"
    history_lines = []
    for item in history[-6:]:
        speaker = "User" if item.get("role") == "user" else "Mitra"
        if item.get("content"):
            history_lines.append(f"{speaker}: {item['content']}")
    joined_history = "\n".join(history_lines)
    full_prompt = f"{system_prompt}\n\nRecent conversation:\n{joined_history}\nUser: {user_text}\nMitra:"

    try:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
        resp = requests.post(
            url,
            headers={"Content-Type": "application/json"},
            json={
                "contents": [{"parts": [{"text": full_prompt}]}],
                "generationConfig": {"temperature": 0.7, "maxOutputTokens": 240},
            },
            timeout=15,
        )
        if resp.status_code == 200:
            data = resp.json()
            candidates = data.get("candidates", [])
            if candidates:
                parts = candidates[0].get("content", {}).get("parts", [])
                text = "".join(p.get("text", "") for p in parts).strip()
                return text or None
        logger.warning("Gemini API returned status %s: %s", resp.status_code, resp.text[:200])
    except Exception as exc:
        logger.warning("Gemini API call failed, using fallback responder (%s)", exc)
    return None


def _extract_topic_phrase(user_text: str) -> str:
    """Pull a concise phrase from user input so fallback replies feel genuinely attentive."""
    clean = " ".join((user_text or "").strip().split())
    if not clean or clean.startswith("[Voice check-in"):
        return "what you're carrying right now"
    clean = re.sub(r"^(i feel|i am feeling|i'm feeling|i'm|i feel like|it's|today i)\s+", "", clean, flags=re.I)
    words = clean.rstrip(".!?").split()
    if not words:
        return "what you're carrying"
    snippet = " ".join(words[:10])
    return snippet.lower() if len(snippet) > 3 else "what you're carrying"


def _fallback_reply(user_text: str, emotion: str, strategy: str, tone: str) -> str:
    """Strategy- and tone-driven empathetic responder when no external LLM key is active."""
    topic = _extract_topic_phrase(user_text)

    openers = {
        "gentle": "Take a slow breath with me for a moment.",
        "calm": "I'm right here with you, and we can take this one step at a time.",
        "warm": "Thank you for opening up about that.",
        "encouraging": "It takes real self-awareness to pause and notice how you're doing.",
    }
    opener = openers.get(tone, openers["warm"])

    emotion_mirror = {
        "Sadness": f"There's a real heaviness in dealing with {topic}, and it makes sense that it's weighing on you.",
        "Depression": f"When things feel this exhausting around {topic}, even small tasks can feel miles away.",
        "Anger": f"Anyone in your shoes facing {topic} would feel that surge of frustration.",
        "Fear": f"Feeling on edge about {topic} is your mind trying hard to protect you from uncertainty.",
        "Disgust": f"Having to sit with something as uncomfortable as {topic} can leave a deeply unsettled feeling.",
        "Joy": f"Hearing the brightness around {topic} is genuinely uplifting.",
        "Neutral": f"Checking in around {topic} is a thoughtful way to stay connected with yourself.",
    }
    mirror = emotion_mirror.get(emotion, emotion_mirror["Neutral"])

    strategy_body = {
        "Reflection of feelings": f"{opener} {mirror} What part of this feeling feels loudest inside right now?",
        "Restatement": f"{opener} If I'm hearing you closely, {topic} has been taking a lot out of you. Did I capture the heart of what's on your mind?",
        "Open question": f"{opener} {mirror} When you think about {topic}, what feels like the biggest weight or question underneath it?",
        "Approval": f"{opener} Giving yourself space to acknowledge {topic} shows real care for your own wellbeing. What helped make this moment possible for you?",
        "Affirmation": f"{opener} {mirror} Even while navigating this, you're still showing up for yourself by putting words to it—that matters more than it might feel right now.",
        "Providing suggestions": f"{opener} {mirror} If it feels manageable, maybe we could shrink the focus to just one tiny, gentle step for the next hour—or simply pause for three slow breaths together. What sounds kindest right now?",
        "Interpretation": f"{opener} Sometimes when {topic} hits this strongly, it touches a deeper need for fairness, safety, or breathing room. Does that resonate with what's underneath it?",
        "Self-disclosure": f"{opener} {mirror} Many people find that moments like this feel oddly isolating, even though carrying heavy days is deeply human. You don't have to mask how you feel here.",
        "Information": f"{opener} {mirror} Intense emotions often heighten our nervous system's stress signals, making thoughts feel louder than usual. Grounding in slow breathing or naming one concrete fact around you can gently lower that volume.",
        "Others": f"{opener} {mirror} I'm listening whenever you want to unpack more of it.",
    }

    return strategy_body.get(strategy, strategy_body["Reflection of feelings"])


def generate_reply(
    user_text: str,
    emotion: str,
    confidence: float,
    strategy: str,
    tone: str,
    voice_tone: str = "calm",
    history: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, str]:
    """Generate Mitra's caring reply via configured LLM provider or empathetic fallback."""
    system_prompt = build_system_prompt(emotion, confidence, strategy, tone, voice_tone)
    provider, api_key = _active_provider()
    history_list = history or []

    reply: Optional[str] = None
    used_source = "built_in_empathetic_engine"

    if provider == "openai" and api_key:
        reply = _call_openai(system_prompt, user_text, history_list, api_key)
        if reply:
            used_source = f"openai:{Config.LLM_MODEL}"
    elif provider == "gemini" and api_key:
        reply = _call_gemini(system_prompt, user_text, history_list, api_key)
        if reply:
            used_source = "gemini"

    if not reply:
        reply = _fallback_reply(user_text, emotion, strategy, tone)

    return {"reply": reply, "llm_source": used_source}
