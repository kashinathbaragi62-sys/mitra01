"""Rule-based support strategy and caring system tone selection."""

from __future__ import annotations

from typing import Dict, List, Optional

# Rule-based primary & secondary strategies per emotion from Mitra's 10 strategies:
# Open question, Approval, Restatement, Interpretation, Self-disclosure,
# Reflection of feelings, Providing suggestions, Affirmation, Information, Others
EMOTION_STRATEGY_MAP: Dict[str, List[str]] = {
    "Sadness": ["Reflection of feelings", "Restatement", "Affirmation", "Open question"],
    "Depression": ["Affirmation", "Reflection of feelings", "Self-disclosure", "Providing suggestions"],
    "Anger": ["Restatement", "Reflection of feelings", "Open question", "Providing suggestions"],
    "Fear": ["Providing suggestions", "Information", "Reflection of feelings", "Open question"],
    "Disgust": ["Interpretation", "Restatement", "Open question", "Reflection of feelings"],
    "Joy": ["Approval", "Affirmation", "Open question", "Self-disclosure"],
    "Neutral": ["Open question", "Restatement", "Information", "Others"],
}

# Tone selection per emotion (`gentle`, `warm`, `encouraging`, `calm`)
EMOTION_TONE_MAP: Dict[str, str] = {
    "Sadness": "gentle",
    "Depression": "gentle",
    "Anger": "calm",
    "Fear": "calm",
    "Disgust": "calm",
    "Joy": "warm",
    "Neutral": "warm",
}

STRATEGY_DESCRIPTIONS: Dict[str, str] = {
    "Open question": "Invites deeper reflection with a gentle, open-ended prompt.",
    "Approval": "Validates healthy choices, positive moments, or honest self-expression.",
    "Restatement": "Paraphrases what you shared to show careful, grounded listening.",
    "Interpretation": "Offers a gentle perspective on underlying feelings or patterns.",
    "Self-disclosure": "Shares a brief, relatable human reflection to reduce isolation.",
    "Reflection of feelings": "Names and mirrors the core emotional weight behind your words.",
    "Providing suggestions": "Offers a small, optional, pressure-free next step or grounding idea.",
    "Affirmation": "Recognizes your resilience, effort, and inherent worth.",
    "Information": "Shares clear, helpful context or psychoeducational grounding.",
    "Others": "Maintains warm conversational presence and supportive continuity.",
}


def select_strategy_and_tone(
    emotion: str,
    user_text: str = "",
    voice_tone: str = "calm",
    recent_strategies: Optional[List[str]] = None,
    confidence: float = 0.6,
) -> Dict[str, str]:
    """Choose a support strategy (from the 10 canonical strategies) and caring tone."""
    candidates = list(EMOTION_STRATEGY_MAP.get(emotion, EMOTION_STRATEGY_MAP["Neutral"]))
    lower = (user_text or "").lower()

    # Contextual adjustments before picking among rule-based candidates
    if any(cue in lower for cue in ("what should i do", "how can i", "help me", "advice", "tips", "stuck")):
        if "Providing suggestions" in candidates:
            candidates.remove("Providing suggestions")
        candidates.insert(0, "Providing suggestions")
    elif any(cue in lower for cue in ("why do i", "what does this mean", "understand why", "explain")):
        if "Information" in candidates:
            candidates.remove("Information")
        candidates.insert(0, "Information")
    elif "?" in lower and emotion == "Neutral":
        candidates.insert(0, "Information")

    # Avoid repeating the exact same strategy on back-to-back turns when alternatives exist
    recent = recent_strategies or []
    chosen_strategy = candidates[0]
    if recent and chosen_strategy == recent[-1] and len(candidates) > 1:
        chosen_strategy = candidates[1]

    # Tone selection influenced by detected emotion, voice tone, and strategy
    chosen_tone = EMOTION_TONE_MAP.get(emotion, "warm")
    if voice_tone == "agitated":
        chosen_tone = "calm"
    elif voice_tone == "low" and emotion in {"Neutral", "Sadness", "Depression"}:
        chosen_tone = "gentle"
    elif chosen_strategy in {"Affirmation", "Approval"} and emotion in {"Joy", "Neutral", "Depression"} and confidence > 0.6:
        chosen_tone = "encouraging"

    return {
        "strategy": chosen_strategy,
        "tone": chosen_tone,
        "strategy_description": STRATEGY_DESCRIPTIONS.get(chosen_strategy, ""),
    }
