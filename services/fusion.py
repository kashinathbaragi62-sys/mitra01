"""Multimodal weighted emotion fusion service (Text 0.40, Face 0.35, Voice 0.25)."""

from __future__ import annotations

from typing import Any, Dict

from config import Config

EMOTIONS = Config.EMOTIONS
BASE_WEIGHTS = Config.MODALITY_WEIGHTS


def _uniform_scores() -> Dict[str, float]:
    val = round(1.0 / len(EMOTIONS), 4)
    return {e: val for e in EMOTIONS}


def _ensure_scores(mod_result: Dict[str, Any]) -> Dict[str, float]:
    scores = mod_result.get("scores")
    if isinstance(scores, dict) and scores:
        cleaned = {e: max(0.0, float(scores.get(e, 0.0))) for e in EMOTIONS}
        total = sum(cleaned.values())
        if total > 0:
            return {e: v / total for e, v in cleaned.items()}

    # Build peaked distribution around single emotion + confidence if only top label provided
    top = str(mod_result.get("emotion", "Neutral"))
    if top not in EMOTIONS:
        top = "Neutral"
    conf = min(0.95, max(0.35, float(mod_result.get("confidence", 0.6))))
    rem = (1.0 - conf) / (len(EMOTIONS) - 1)
    return {e: (conf if e == top else rem) for e in EMOTIONS}


def fuse_emotions(
    text_res: Dict[str, Any],
    voice_res: Dict[str, Any],
    face_res: Dict[str, Any],
) -> Dict[str, Any]:
    """Combine active modality score distributions using weighted fusion."""
    modalities = {
        "text": text_res or {"emotion": "Neutral", "confidence": 0.0, "active": False},
        "face": face_res or {"emotion": "Neutral", "confidence": 0.0, "active": False},
        "voice": voice_res or {"emotion": "Neutral", "confidence": 0.0, "active": False},
    }

    active_mods = {
        name: res
        for name, res in modalities.items()
        if res.get("active") and float(res.get("confidence", 0.0)) > 0.0
    }

    if not active_mods:
        scores = _uniform_scores()
        return {
            "emotion": "Neutral",
            "confidence": 0.5,
            "scores": scores,
            "weights_used": {"text": 0.0, "face": 0.0, "voice": 0.0},
            "per_modality": _summarize_per_modality(modalities),
        }

    raw_weight_sum = sum(BASE_WEIGHTS[name] for name in active_mods)
    normalized_weights = {
        name: round(BASE_WEIGHTS[name] / raw_weight_sum, 4) if name in active_mods else 0.0
        for name in ("text", "face", "voice")
    }

    fused_scores: Dict[str, float] = {e: 0.0 for e in EMOTIONS}
    for name, res in active_mods.items():
        w = normalized_weights[name]
        dist = _ensure_scores(res)
        for e in EMOTIONS:
            fused_scores[e] += w * dist[e]

    total = sum(fused_scores.values()) or 1.0
    fused_scores = {e: round(v / total, 4) for e, v in fused_scores.items()}

    dominant_emotion = max(fused_scores, key=fused_scores.get)
    # Confidence reflects fused probability plus cross-modal agreement (or single-modality calibration)
    if len(active_mods) == 1:
        only_mod = next(iter(active_mods.values()))
        confidence = round(min(0.97, max(fused_scores[dominant_emotion], float(only_mod.get("confidence", 0.5)))), 3)
    else:
        agreement_count = sum(1 for res in active_mods.values() if res.get("emotion") == dominant_emotion)
        agreement_bonus = 0.08 * max(0, agreement_count - 1)
        confidence = round(min(0.97, max(0.35, fused_scores[dominant_emotion] + agreement_bonus)), 3)

    return {
        "emotion": dominant_emotion,
        "confidence": confidence,
        "scores": fused_scores,
        "weights_used": normalized_weights,
        "per_modality": _summarize_per_modality(modalities),
    }


def _summarize_per_modality(modalities: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    summary: Dict[str, Dict[str, Any]] = {}
    for name in ("text", "voice", "face"):
        res = modalities.get(name, {})
        item: Dict[str, Any] = {
            "emotion": res.get("emotion", "Neutral"),
            "confidence": round(float(res.get("confidence", 0.0)), 3),
            "active": bool(res.get("active", False)),
            "source": res.get("source", "Off"),
            "weight": BASE_WEIGHTS[name],
        }
        if name == "voice":
            item["tone_label"] = res.get("tone_label", "calm")
            if "features" in res:
                item["features"] = res["features"]
        if name == "face" and "face_detected" in res:
            item["face_detected"] = bool(res["face_detected"])
        summary[name] = item
    return summary
