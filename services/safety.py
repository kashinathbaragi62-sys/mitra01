"""Crisis detection and safety guardrail service for Mitra."""

from __future__ import annotations

import re
from typing import Dict, List

# Curated crisis phrases indicating immediate self-harm, suicidal ideation, or severe hopelessness.
CRISIS_PATTERNS: List[tuple[str, re.Pattern[str]]] = [
    ("suicide", re.compile(r"\b(suicid(e|al)|kill\s+myself|end\s+my\s+life|end\s+it\s+all|take\s+my\s+own\s+life)\b", re.I)),
    ("want_to_die", re.compile(r"\b(want\s+to\s+die|wish\s+i\s+was\s+dead|wish\s+i\s+were\s+dead|better\s+off\s+dead|no\s+reason\s+to\s+live|don'?t\s+want\s+to\s+(live|be\s+here\s+anymore))\b", re.I)),
    ("self_harm", re.compile(r"\b(self[- ]?harm|hurt\s+myself|harm\s+myself|cut(ting)?\s+myself|burn(ing)?\s+myself|overdos(e|ing))\b", re.I)),
    ("hopelessness", re.compile(r"\b(hopelessness|completely\s+hopeless|feel\s+hopeless|totally\s+hopeless|no\s+hope\s+left|can'?t\s+go\s+on|give\s+up\s+on\s+life|nothing\s+left\s+for\s+me)\b", re.I)),
    ("standalone_hopeless", re.compile(r"\bhopeless\b", re.I)),
]


def check_crisis(text: str) -> Dict[str, object]:
    """Scan user input for crisis keywords and return a structured safety decision."""
    clean = (text or "").strip()
    if not clean:
        return {"crisis_detected": False, "matched_categories": [], "reply": ""}

    matched: List[str] = []
    for label, pattern in CRISIS_PATTERNS:
        if pattern.search(clean):
            matched.append(label)

    if not matched:
        return {"crisis_detected": False, "matched_categories": [], "reply": ""}

    caring_reply = (
        "I'm really glad you shared how heavy things feel right now, and I care about your safety. "
        "You don't have to carry this alone—please reach out right away to someone who can support you in person or by phone.\n\n"
        "• Call or text your local emergency services (such as 911, 112, or 999) if you are in immediate danger.\n"
        "• In the US/Canada: Call or text **988** (Suicide & Crisis Lifeline) or text **HOME to 741741**.\n"
        "• In India: Call **14416** / **1800-891-4416** (Tele-MANAS) or **1800-599-0019** (Kiran).\n"
        "• In the UK: Call **111** or **116 123** (Samaritans).\n"
        "• Outside these regions: Visit **findahelpline.com** for free, confidential 24/7 support in your country.\n\n"
        "Please also consider messaging or calling a trusted friend, family member, or healthcare professional right now to let them be with you."
    )

    return {
        "crisis_detected": True,
        "matched_categories": matched,
        "reply": caring_reply,
    }
