"""Text emotion recognition service using Hugging Face DistilRoBERTa with NLP fallback."""

from __future__ import annotations

import logging
import re
from typing import Dict, List

from config import Config

logger = logging.getLogger(__name__)

EMOTIONS = Config.EMOTIONS

# Map Hugging Face `j-hartmann/emotion-english-distilroberta-base` labels to Mitra's 7 emotions
HF_LABEL_MAP = {
    "anger": "Anger",
    "disgust": "Disgust",
    "fear": "Fear",
    "joy": "Joy",
    "neutral": "Neutral",
    "sadness": "Sadness",
    "surprise": "Fear",  # Surprise in emotional-support context leans toward startled/uncertain unless joyful
}

DEPRESSION_CUES = re.compile(
    r"\b(depress(ed|ing|ion)?|empty|numb|worthless|exhausted|drained|lonely|isolated|"
    r"unmotivated|pointless|can'?t\s+sleep|can'?t\s+get\s+up|heavy\s+heart|broken|burnt\s+out|burnout)\b",
    re.I,
)

NEGATIONS = {"not", "never", "no", "don't", "dont", "didn't", "can't", "cant", "won't", "hardly", "barely", "isn't", "wasn't"}
INTENSIFIERS = {"very", "really", "extremely", "so", "deeply", "totally", "completely", "super", "incredibly", "awfully"}

# Weighted lexicon for deterministic NLP fallback across all 7 canonical emotions
LEXICON: Dict[str, Dict[str, float]] = {
    "Anger": {
        "angry": 1.4, "furious": 1.6, "mad": 1.2, "frustrated": 1.3, "irritated": 1.2,
        "annoyed": 1.1, "rage": 1.6, "hate": 1.4, "unfair": 1.0, "yelling": 1.1,
        "resentful": 1.3, "hostile": 1.4, "fed up": 1.4, "infuriating": 1.5, "pissed": 1.4,
    },
    "Sadness": {
        "sad": 1.4, "crying": 1.5, "cry": 1.3, "tears": 1.3, "heartbroken": 1.5,
        "upset": 1.2, "hurt": 1.1, "grief": 1.5, "miss": 1.0, "missing": 1.1,
        "disappointed": 1.2, "down": 1.0, "sorrow": 1.4, "blue": 1.0, "lonely": 1.1,
    },
    "Depression": {
        "depressed": 1.7, "depression": 1.7, "numb": 1.5, "empty": 1.5, "worthless": 1.6,
        "exhausted": 1.3, "drained": 1.4, "pointless": 1.5, "overwhelmed": 1.1,
        "burnt out": 1.4, "burnout": 1.4, "stuck": 1.1, "unmotivated": 1.4, "broken": 1.3,
        "isolated": 1.3, "meaningless": 1.6,
    },
    "Fear": {
        "afraid": 1.4, "scared": 1.4, "anxious": 1.5, "anxiety": 1.5, "worried": 1.3,
        "worry": 1.2, "nervous": 1.3, "panic": 1.6, "panicking": 1.6, "terrified": 1.6,
        "fear": 1.4, "uncertain": 1.1, "dread": 1.4, "stressed": 1.2, "overthinking": 1.3,
        "uneasy": 1.2, "tense": 1.1,
    },
    "Disgust": {
        "disgusted": 1.6, "disgusting": 1.5, "gross": 1.4, "sickening": 1.5, "repulsed": 1.6,
        "revolting": 1.6, "nauseated": 1.4, "toxic": 1.2, "pathetic": 1.2, "ashamed": 1.1,
        "awful": 1.0, "vile": 1.5, "cringe": 1.1,
    },
    "Joy": {
        "happy": 1.4, "joy": 1.5, "joyful": 1.5, "excited": 1.4, "grateful": 1.4,
        "thankful": 1.3, "peaceful": 1.3, "calm": 1.1, "relieved": 1.3, "hopeful": 1.3,
        "proud": 1.3, "wonderful": 1.4, "great": 1.1, "good": 0.9, "better": 1.0,
        "smile": 1.2, "smiling": 1.2, "love": 1.3, "delighted": 1.5, "lighter": 1.2,
    },
    "Neutral": {
        "okay": 0.9, "fine": 0.9, "normal": 1.0, "alright": 0.9, "usual": 1.0,
        "thinking": 0.8, "wondering": 0.8, "routine": 0.9, "steady": 0.9,
    },
}


class TextEmotionAnalyzer:
    """Classifies text into Mitra's 7 emotion classes."""

    def __init__(self) -> None:
        self._hf_pipeline = None
        self._hf_attempted = False
        self.model_name = "NLP Weighted Lexicon Classifier"
        if Config.ENABLE_ML_MODELS in {"true", "1", "yes"}:
            self._load_hf_pipeline()

    def _load_hf_pipeline(self) -> None:
        if self._hf_attempted:
            return
        self._hf_attempted = True
        try:
            from transformers import pipeline  # type: ignore

            self._hf_pipeline = pipeline(
                "text-classification",
                model=Config.HF_TEXT_MODEL,
                top_k=None,
                local_files_only=(Config.ENABLE_ML_MODELS == "auto"),
            )
            self.model_name = f"HuggingFace ({Config.HF_TEXT_MODEL})"
        except Exception as exc:
            logger.info("Using lightweight text emotion fallback (%s)", exc)
            self._hf_pipeline = None

    @staticmethod
    def _normalize_scores(raw: Dict[str, float]) -> Dict[str, float]:
        clipped = {emo: max(0.01, float(raw.get(emo, 0.01))) for emo in EMOTIONS}
        total = sum(clipped.values()) or 1.0
        return {emo: round(val / total, 4) for emo, val in clipped.items()}

    def _predict_hf(self, text: str) -> Dict[str, object] | None:
        if self._hf_pipeline is None and Config.ENABLE_ML_MODELS == "auto":
            self._load_hf_pipeline()
        if self._hf_pipeline is None:
            return None

        try:
            results = self._hf_pipeline(text[:512])
            rows = results[0] if isinstance(results, list) and results and isinstance(results[0], list) else results
            scores: Dict[str, float] = {emo: 0.02 for emo in EMOTIONS}
            for item in rows:
                lbl = str(item.get("label", "")).lower()
                mapped = HF_LABEL_MAP.get(lbl, "Neutral")
                scores[mapped] += float(item.get("score", 0.0))

            # Separate Depression from Sadness when depressive somatic/emptiness cues appear
            if DEPRESSION_CUES.search(text):
                transfer = scores["Sadness"] * 0.55
                scores["Depression"] += transfer + 0.18
                scores["Sadness"] = max(0.05, scores["Sadness"] - transfer * 0.6)

            norm = self._normalize_scores(scores)
            top_emo = max(norm, key=norm.get)
            return {
                "emotion": top_emo,
                "confidence": round(float(norm[top_emo]), 3),
                "scores": norm,
                "active": True,
                "source": self.model_name,
            }
        except Exception as exc:
            logger.warning("HF inference failed, falling back to lexicon (%s)", exc)
            return None

    def _predict_lexicon(self, text: str) -> Dict[str, object]:
        lower = text.lower()
        tokens = re.findall(r"[a-z']+", lower)
        scores: Dict[str, float] = {emo: 0.05 for emo in EMOTIONS}
        scores["Neutral"] = 0.28

        # Phrase matching first
        for emo, vocab in LEXICON.items():
            for phrase, weight in vocab.items():
                if " " in phrase and phrase in lower:
                    scores[emo] += weight

        # Token matching with negation & intensifier window
        for i, tok in enumerate(tokens):
            window = tokens[max(0, i - 2):i]
            negated = any(w in NEGATIONS for w in window)
            boost = 1.35 if any(w in INTENSIFIERS for w in window) else 1.0

            for emo, vocab in LEXICON.items():
                if tok in vocab:
                    w = vocab[tok] * boost
                    if negated:
                        if emo == "Joy":
                            scores["Sadness"] += w * 0.75
                        elif emo in {"Sadness", "Anger", "Fear", "Depression"}:
                            scores["Neutral"] += w * 0.4
                    else:
                        scores[emo] += w

        # Extra depressive cue boost
        if DEPRESSION_CUES.search(lower):
            scores["Depression"] += 0.85

        # Punctuation cues
        if "!" in text and scores["Anger"] > scores["Joy"]:
            scores["Anger"] += 0.25
        elif "!" in text and scores["Joy"] >= scores["Anger"]:
            scores["Joy"] += 0.2
        if "?" in text and max(scores.values()) < 0.6:
            scores["Neutral"] += 0.25

        norm = self._normalize_scores(scores)
        top_emo = max(norm, key=norm.get)
        # Keep confidence realistic and readable (avoid flat 0.14 when clear match exists)
        raw_top = norm[top_emo]
        conf = round(min(0.95, max(0.38, raw_top * 1.15 if top_emo != "Neutral" else raw_top + 0.22)), 3)

        return {
            "emotion": top_emo,
            "confidence": conf,
            "scores": norm,
            "active": True,
            "source": self.model_name,
        }

    def analyze(self, text: str, demo_emotion: str | None = None) -> Dict[str, object]:
        """Analyze text and return emotion, confidence, per-class scores, and metadata."""
        clean = (text or "").strip()
        if not clean:
            if demo_emotion and demo_emotion in EMOTIONS:
                scores = {e: (0.72 if e == demo_emotion else 0.0467) for e in EMOTIONS}
                return {
                    "emotion": demo_emotion,
                    "confidence": 0.72,
                    "scores": scores,
                    "active": True,
                    "source": "Demo Mock Text",
                }
            return {
                "emotion": "Neutral",
                "confidence": 0.5,
                "scores": {e: (0.46 if e == "Neutral" else 0.09) for e in EMOTIONS},
                "active": False,
                "source": "Empty Input",
            }

        hf_res = self._predict_hf(clean)
        if hf_res is not None:
            return hf_res
        return self._predict_lexicon(clean)


text_analyzer = TextEmotionAnalyzer()
