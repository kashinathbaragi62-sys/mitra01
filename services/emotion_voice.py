"""Voice tone and emotion service using librosa (when installed) or SciPy/FFmpeg/WebAudio."""

from __future__ import annotations

import base64
import io
import logging
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from config import Config

logger = logging.getLogger(__name__)
EMOTIONS = Config.EMOTIONS

try:
    import imageio_ffmpeg  # type: ignore
except Exception:
    imageio_ffmpeg = None

try:
    import speech_recognition as sr  # type: ignore
except Exception:
    sr = None


class VoiceEmotionAnalyzer:
    """Extracts pitch + energy to classify voice tone (low / calm / agitated) and emotion."""

    def __init__(self) -> None:
        self._librosa = None
        try:
            import librosa  # type: ignore

            self._librosa = librosa
            self.backend_name = "Librosa Prosody"
        except Exception:
            self._librosa = None
            self.backend_name = "SciPy / WebAudio Prosody"

    @staticmethod
    def _normalize_scores(raw: Dict[str, float]) -> Dict[str, float]:
        clipped = {e: max(0.01, float(raw.get(e, 0.01))) for e in EMOTIONS}
        total = sum(clipped.values()) or 1.0
        return {e: round(v / total, 4) for e, v in clipped.items()}

    @staticmethod
    def _tone_to_emotion_scores(tone_label: str, pitch_hz: float, energy: float) -> Dict[str, float]:
        """Map rule-based voice tone (low / calm / agitated) onto Mitra's 7 emotion probabilities."""
        scores = {e: 0.03 for e in EMOTIONS}
        if tone_label == "low":
            scores["Sadness"] = 0.50
            scores["Depression"] = 0.30 if energy < 0.025 else 0.22
            scores["Neutral"] = 0.10
            scores["Fear"] = 0.05
        elif tone_label == "agitated":
            if pitch_hz >= 215:
                scores["Fear"] = 0.46
                scores["Anger"] = 0.30
            else:
                scores["Anger"] = 0.50
                scores["Fear"] = 0.24
            scores["Disgust"] = 0.08
            scores["Joy"] = 0.10 if pitch_hz > 195 and energy < 0.14 else 0.04
        else:  # calm
            scores["Neutral"] = 0.52
            scores["Joy"] = 0.30 if pitch_hz >= 155 else 0.22
            scores["Sadness"] = 0.06
        return VoiceEmotionAnalyzer._normalize_scores(scores)

    @staticmethod
    def _classify_tone(pitch_hz: float, energy: float, zcr: float = 0.05) -> str:
        """Simple, transparent rule-based tone classifier -> low | calm | agitated."""
        if energy < 0.032 or (pitch_hz > 0 and pitch_hz < 125 and energy < 0.055):
            return "low"
        if energy > 0.115 or pitch_hz > 210 or zcr > 0.14:
            return "agitated"
        return "calm"

    @staticmethod
    def _calibrated_confidence(scores: Dict[str, float], top: str, energy: float) -> float:
        """Compute readable confidence (0.48 - 0.90) reflecting probability and signal energy."""
        base = float(scores.get(top, 0.5))
        signal_boost = 0.18 if energy >= 0.015 else 0.08
        return round(min(0.90, max(0.45, base + signal_boost)), 3)

    @staticmethod
    def _convert_bytes_to_wav_file(raw_bytes: bytes, out_wav: Path) -> bool:
        """Convert browser WebM/OGG/M4A audio bytes to 16kHz mono PCM WAV in temp storage."""
        if imageio_ffmpeg is None:
            return False
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        with tempfile.NamedTemporaryFile(suffix=".audio", delete=False) as tmp_in:
            tmp_in.write(raw_bytes)
            in_path = Path(tmp_in.name)
        try:
            proc = subprocess.run(
                [
                    ffmpeg_exe,
                    "-y",
                    "-i",
                    str(in_path),
                    "-vn",
                    "-acodec",
                    "pcm_s16le",
                    "-ar",
                    "16000",
                    "-ac",
                    "1",
                    str(out_wav),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=15,
                check=False,
            )
            return proc.returncode == 0 and out_wav.exists() and out_wav.stat().st_size > 44
        except Exception:
            return False
        finally:
            in_path.unlink(missing_ok=True)

    @staticmethod
    def _transcribe_wav(wav_path: Path) -> str:
        if sr is None or not wav_path.exists():
            return ""
        recognizer = sr.Recognizer()
        try:
            with sr.AudioFile(str(wav_path)) as source:
                audio_data = recognizer.record(source)
            return recognizer.recognize_google(audio_data).strip()
        except Exception:
            return ""

    def _extract_from_audio_bytes(
        self, audio_bytes: bytes, transcribe: bool = False
    ) -> tuple[Optional[Dict[str, float]], str]:
        """Decode WAV or compressed WebM/OGG audio in memory/temp, extract pitch+RMS, optionally transcribe."""
        transcript = ""
        wav_bytes = audio_bytes
        converted_wav: Optional[Path] = None

        # If not RIFF/WAVE header, convert via ffmpeg
        if len(audio_bytes) < 12 or audio_bytes[:4] != b"RIFF":
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_out:
                converted_wav = Path(tmp_out.name)
            if self._convert_bytes_to_wav_file(audio_bytes, converted_wav):
                wav_bytes = converted_wav.read_bytes()
                if transcribe:
                    transcript = self._transcribe_wav(converted_wav)
            else:
                converted_wav.unlink(missing_ok=True)
                converted_wav = None
        elif transcribe:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_wav:
                tmp_wav.write(audio_bytes)
                tmp_path = Path(tmp_wav.name)
            try:
                transcript = self._transcribe_wav(tmp_path)
            finally:
                tmp_path.unlink(missing_ok=True)

        if converted_wav is not None:
            converted_wav.unlink(missing_ok=True)

        try:
            with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
                sr_rate = wf.getframerate()
                n_channels = wf.getnchannels()
                sampwidth = wf.getsampwidth()
                frames = wf.readframes(wf.getnframes())
            if not frames:
                return None, transcript

            dtype = np.int16 if sampwidth == 2 else np.int8
            samples = np.frombuffer(frames, dtype=dtype).astype(np.float32)
            if n_channels > 1:
                samples = samples.reshape(-1, n_channels).mean(axis=1)
            max_val = float(np.iinfo(dtype).max)
            y = samples / (max_val or 1.0)
        except Exception:
            if self._librosa is not None:
                try:
                    y, sr_rate = self._librosa.load(io.BytesIO(audio_bytes), sr=16000, mono=True)
                except Exception:
                    return None, transcript
            else:
                return None, transcript

        if len(y) < 128:
            return None, transcript

        if self._librosa is not None:
            rms = float(np.mean(self._librosa.feature.rms(y=y)))
            zcr = float(np.mean(self._librosa.feature.zero_crossing_rate(y=y)))
            try:
                f0 = self._librosa.yin(y, fmin=65, fmax=400, sr=sr_rate)
                voiced = f0[(f0 > 65) & (f0 < 380)]
                pitch_hz = float(np.median(voiced)) if len(voiced) else 155.0
            except Exception:
                pitch_hz = 155.0
            return {"energy": round(rms, 4), "pitch_hz": round(pitch_hz, 1), "zcr": round(zcr, 4)}, transcript

        rms = float(np.sqrt(np.mean(np.square(y))))
        zcr = float(np.mean(np.abs(np.diff(np.signbit(y).astype(np.int8)))))
        segment = y[: min(len(y), sr_rate)]
        segment = segment - np.mean(segment)
        corr = np.correlate(segment, segment, mode="full")[len(segment) - 1 :]
        min_lag = max(1, int(sr_rate / 360))
        max_lag = min(len(corr) - 1, int(sr_rate / 70))
        if max_lag > min_lag and corr[0] > 0:
            lag = int(np.argmax(corr[min_lag:max_lag]) + min_lag)
            pitch_hz = float(sr_rate / lag) if corr[lag] > 0.1 * corr[0] else 155.0
        else:
            pitch_hz = 155.0
        return {"energy": round(rms, 4), "pitch_hz": round(pitch_hz, 1), "zcr": round(zcr, 4)}, transcript

    def analyze(
        self,
        audio_features: Optional[Dict[str, Any]] = None,
        audio_base64: Optional[str] = None,
        demo_emotion: Optional[str] = None,
        transcribe: bool = False,
    ) -> Dict[str, object]:
        """Analyze voice features or base64 audio bytes -> tone label + 7-emotion distribution."""
        extracted: Optional[Dict[str, float]] = None
        transcript = ""
        source = self.backend_name

        if audio_base64:
            payload = audio_base64.split(",", 1)[1] if "," in audio_base64 else audio_base64
            try:
                raw = base64.b64decode(payload, validate=False)
                extracted, transcript = self._extract_from_audio_bytes(raw, transcribe=transcribe)
            except Exception:
                extracted = None

        if extracted is None and isinstance(audio_features, dict) and audio_features.get("active", True):
            energy = float(audio_features.get("energy", audio_features.get("rms", 0.06)))
            pitch_hz = float(audio_features.get("pitch_hz", audio_features.get("pitch", 160.0)))
            zcr = float(audio_features.get("zcr", 0.05))
            if energy >= 0 or pitch_hz > 0:
                extracted = {
                    "energy": round(energy, 4),
                    "pitch_hz": round(pitch_hz, 1),
                    "zcr": round(zcr, 4),
                }
                source = "WebAudio Prosody"

        if extracted is None:
            if Config.DEMO_MODE and demo_emotion and demo_emotion in EMOTIONS:
                tone = "low" if demo_emotion in {"Sadness", "Depression"} else (
                    "agitated" if demo_emotion in {"Anger", "Fear", "Disgust"} else "calm"
                )
                scores = {e: (0.65 if e == demo_emotion else 0.0583) for e in EMOTIONS}
                return {
                    "tone_label": tone,
                    "emotion": demo_emotion,
                    "confidence": 0.65,
                    "scores": scores,
                    "features": {"energy": 0.05, "pitch_hz": 160.0, "zcr": 0.05},
                    "active": True,
                    "source": "Demo Mock Voice",
                    "transcript": transcript,
                }
            return {
                "tone_label": "calm",
                "emotion": "Neutral",
                "confidence": 0.0,
                "scores": {e: 1.0 / len(EMOTIONS) for e in EMOTIONS},
                "features": {"energy": 0.0, "pitch_hz": 0.0, "zcr": 0.0},
                "active": False,
                "source": "Mic Off",
                "transcript": transcript,
            }

        tone_label = self._classify_tone(extracted["pitch_hz"], extracted["energy"], extracted["zcr"])
        scores = self._tone_to_emotion_scores(tone_label, extracted["pitch_hz"], extracted["energy"])
        top = max(scores, key=scores.get)
        conf = self._calibrated_confidence(scores, top, extracted["energy"])

        return {
            "tone_label": tone_label,
            "emotion": top,
            "confidence": conf,
            "scores": scores,
            "features": extracted,
            "active": True,
            "source": source,
            "transcript": transcript,
        }


voice_analyzer = VoiceEmotionAnalyzer()
