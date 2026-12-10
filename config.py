"""Central configuration for Mitra emotional-support companion."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = BASE_DIR.parent

# Load .env from mitra/ or parent directory if present
load_dotenv(BASE_DIR / ".env")
load_dotenv(WORKSPACE_ROOT / ".env")


def _as_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


class Config:
    """Application settings loaded from environment variables with safe defaults."""

    SECRET_KEY: str = os.getenv("SECRET_KEY", "mitra-dev-secret-change-in-production")
    HOST: str = os.getenv("FLASK_HOST", "127.0.0.1")
    PORT: int = int(os.getenv("FLASK_PORT", os.getenv("PORT", "5000")))
    DEBUG: bool = _as_bool(os.getenv("FLASK_DEBUG"), default=False)

    # Database
    MONGODB_URI: str = os.getenv("MONGODB_URI", "mongodb://localhost:27017/")
    MONGODB_DB: str = os.getenv("MONGODB_DB", "mitra_db")
    LOCAL_DB_PATH: Path = BASE_DIR / "data" / "mitra_store.json"

    # LLM settings
    LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "auto").strip().lower()
    LLM_API_KEY: str = os.getenv("LLM_API_KEY", "").strip()
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "").strip()
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "").strip()
    LLM_MODEL: str = os.getenv("LLM_MODEL", "gpt-4o-mini").strip()
    LLM_BASE_URL: str = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").strip().rstrip("/")

    # ML Model settings
    HF_TEXT_MODEL: str = os.getenv("HF_TEXT_MODEL", "j-hartmann/emotion-english-distilroberta-base")
    ENABLE_ML_MODELS: str = os.getenv("ENABLE_ML_MODELS", "auto").strip().lower()
    DEMO_MODE: bool = _as_bool(os.getenv("DEMO_MODE"), default=True)

    # Optional ONNX facial expression model paths (bundled or sibling model dir)
    FER_ONNX_CANDIDATES = [
        BASE_DIR / "models" / "emotion-ferplus-8.onnx",
        WORKSPACE_ROOT / "models" / "emotion_model" / "emotion-ferplus-8.onnx",
    ]

    # Canonical 7 emotion labels
    EMOTIONS = [
        "Anger",
        "Sadness",
        "Disgust",
        "Depression",
        "Fear",
        "Neutral",
        "Joy",
    ]

    # Multimodal fusion weights (Text 0.4, Face 0.35, Voice 0.25)
    MODALITY_WEIGHTS = {
        "text": 0.40,
        "face": 0.35,
        "voice": 0.25,
    }

    # Canonical 10 support strategies
    STRATEGIES = [
        "Open question",
        "Approval",
        "Restatement",
        "Interpretation",
        "Self-disclosure",
        "Reflection of feelings",
        "Providing suggestions",
        "Affirmation",
        "Information",
        "Others",
    ]

    # Caring system tone options
    TONES = ["gentle", "warm", "encouraging", "calm"]
