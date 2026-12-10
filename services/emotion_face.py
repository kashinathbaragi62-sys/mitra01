"""Facial emotion recognition service using DeepFace or OpenCV (+ FER+ ONNX fallback)."""

from __future__ import annotations

import base64
import logging
from pathlib import Path
from typing import Dict, Optional

import cv2
import numpy as np

from config import Config

logger = logging.getLogger(__name__)

EMOTIONS = Config.EMOTIONS
FER_CLASSES = ["neutral", "happiness", "surprise", "sadness", "anger", "disgust", "fear", "contempt"]

DEEPFACE_MAP = {
    "angry": "Anger",
    "disgust": "Disgust",
    "fear": "Fear",
    "happy": "Joy",
    "sad": "Sadness",
    "surprise": "Fear",
    "neutral": "Neutral",
}


class FaceEmotionAnalyzer:
    """Analyzes base64 webcam frames in memory without persisting video or images."""

    def __init__(self) -> None:
        cascades_dir = Path(cv2.data.haarcascades)
        self.face_cascade = cv2.CascadeClassifier(str(cascades_dir / "haarcascade_frontalface_default.xml"))
        self.smile_cascade = cv2.CascadeClassifier(str(cascades_dir / "haarcascade_smile.xml"))
        self.fer_net = None
        self.model_name = "OpenCV Haar Geometry"
        self._deepface = None
        self._deepface_checked = False
        self._init_models()

    def _init_models(self) -> None:
        for candidate in Config.FER_ONNX_CANDIDATES:
            if candidate.exists():
                try:
                    self.fer_net = cv2.dnn.readNetFromONNX(str(candidate))
                    self.model_name = "OpenCV Haar + FER+ ONNX"
                    break
                except Exception as exc:
                    logger.warning("Could not load FER+ ONNX model %s: %s", candidate, exc)

        if Config.ENABLE_ML_MODELS in {"true", "1", "yes"}:
            self._try_load_deepface()

    def _try_load_deepface(self) -> None:
        if self._deepface_checked:
            return
        self._deepface_checked = True
        try:
            from deepface import DeepFace  # type: ignore

            self._deepface = DeepFace
            self.model_name = "DeepFace"
        except Exception:
            self._deepface = None

    @staticmethod
    def _decode_base64_image(image_b64: str) -> Optional[np.ndarray]:
        if not image_b64:
            return None
        payload = image_b64.split(",", 1)[1] if "," in image_b64 else image_b64
        try:
            raw = base64.b64decode(payload, validate=False)
            arr = np.frombuffer(raw, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            return frame
        except Exception:
            return None

    @staticmethod
    def _normalize_scores(raw: Dict[str, float]) -> Dict[str, float]:
        clipped = {e: max(0.01, float(raw.get(e, 0.01))) for e in EMOTIONS}
        total = sum(clipped.values()) or 1.0
        return {e: round(v / total, 4) for e, v in clipped.items()}

    def _analyze_with_fer(self, face_gray: np.ndarray) -> Dict[str, float]:
        resized = cv2.resize(face_gray, (64, 64), interpolation=cv2.INTER_AREA)
        blob = cv2.dnn.blobFromImage(resized, scalefactor=1.0, size=(64, 64), mean=(0,), swapRB=False, crop=False)
        self.fer_net.setInput(blob)
        logits = self.fer_net.forward()[0]
        shifted = logits - np.max(logits)
        probs = np.exp(shifted) / np.sum(np.exp(shifted))
        fer = {cls: float(p) for cls, p in zip(FER_CLASSES, probs)}

        scores = {
            "Anger": fer["anger"] + 0.3 * fer["contempt"],
            "Sadness": fer["sadness"] * 0.72,
            "Depression": fer["sadness"] * 0.28 + fer["neutral"] * 0.06,
            "Disgust": fer["disgust"] + 0.5 * fer["contempt"],
            "Fear": fer["fear"] + 0.55 * fer["surprise"],
            "Neutral": fer["neutral"],
            "Joy": fer["happiness"] + 0.2 * fer["surprise"],
        }
        return self._normalize_scores(scores)

    def _analyze_with_geometry(self, face_gray: np.ndarray) -> Dict[str, float]:
        """Lightweight OpenCV Haar smile/contrast fallback when FER+/DeepFace aren't present."""
        h, w = face_gray.shape[:2]
        lower_half = face_gray[int(h * 0.52):, :]
        smiles = self.smile_cascade.detectMultiScale(lower_half, scaleFactor=1.4, minNeighbors=18, minSize=(max(16, w // 4), max(12, h // 8)))
        brightness = float(np.mean(face_gray)) / 255.0

        scores = {e: 0.06 for e in EMOTIONS}
        if len(smiles) > 0:
            scores["Joy"] = 0.62
            scores["Neutral"] = 0.20
        elif brightness < 0.35:
            scores["Sadness"] = 0.36
            scores["Neutral"] = 0.34
        else:
            scores["Neutral"] = 0.58
        return self._normalize_scores(scores)

    def analyze_frame(self, image_b64: str | None, demo_emotion: str | None = None) -> Dict[str, object]:
        """Analyze a base64 webcam frame and return emotion probabilities."""
        if not image_b64:
            if Config.DEMO_MODE and demo_emotion and demo_emotion in EMOTIONS:
                scores = {e: (0.68 if e == demo_emotion else 0.0533) for e in EMOTIONS}
                return {
                    "emotion": demo_emotion,
                    "confidence": 0.68,
                    "scores": scores,
                    "face_detected": True,
                    "active": True,
                    "source": "Demo Mock Face",
                }
            return {
                "emotion": "Neutral",
                "confidence": 0.0,
                "scores": {e: 1.0 / len(EMOTIONS) for e in EMOTIONS},
                "face_detected": False,
                "active": False,
                "source": "Camera Off",
            }

        frame = self._decode_base64_image(image_b64)
        if frame is None:
            return {
                "emotion": "Neutral",
                "confidence": 0.0,
                "scores": {e: 1.0 / len(EMOTIONS) for e in EMOTIONS},
                "face_detected": False,
                "active": False,
                "source": "Invalid Frame",
            }

        # Try DeepFace first if enabled and installed
        if self._deepface is not None:
            try:
                res = self._deepface.analyze(frame, actions=["emotion"], enforce_detection=False, silent=True)
                row = res[0] if isinstance(res, list) else res
                raw_emo = row.get("emotion", {})
                scores = {e: 0.02 for e in EMOTIONS}
                for df_lbl, val in raw_emo.items():
                    mapped = DEEPFACE_MAP.get(df_lbl.lower(), "Neutral")
                    scores[mapped] += float(val) / 100.0
                norm = self._normalize_scores(scores)
                top = max(norm, key=norm.get)
                return {
                    "emotion": top,
                    "confidence": round(float(norm[top]), 3),
                    "scores": norm,
                    "face_detected": True,
                    "active": True,
                    "source": "DeepFace",
                }
            except Exception as exc:
                logger.warning("DeepFace frame analysis failed, using OpenCV fallback (%s)", exc)

        # OpenCV Haar Cascade face detection
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=4, minSize=(40, 40))

        if len(faces) == 0:
            return {
                "emotion": "Neutral",
                "confidence": 0.42,
                "scores": {e: (0.48 if e == "Neutral" else 0.0867) for e in EMOTIONS},
                "face_detected": False,
                "active": True,
                "source": f"{self.model_name} (No Face Detected)",
            }

        x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
        face_gray = gray[y:y + h, x:x + w]
        norm = self._analyze_with_fer(face_gray) if self.fer_net is not None else self._analyze_with_geometry(face_gray)
        top = max(norm, key=norm.get)
        return {
            "emotion": top,
            "confidence": round(float(norm[top]), 3),
            "scores": norm,
            "face_detected": True,
            "active": True,
            "source": self.model_name,
        }


face_analyzer = FaceEmotionAnalyzer()
