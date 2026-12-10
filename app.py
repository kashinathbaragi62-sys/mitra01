"""Mitra — Multimodal Emotional-Support Chatbot Flask Application."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Dict, List

from flask import Flask, jsonify, render_template, request, session
from flask_cors import CORS
from werkzeug.security import check_password_hash, generate_password_hash

from config import Config
from models.db import MitraDB
from services.emotion_face import face_analyzer
from services.emotion_text import text_analyzer
from services.emotion_voice import voice_analyzer
from services.fusion import fuse_emotions
from services.llm import generate_reply
from services.safety import check_crisis
from services.strategy import select_strategy_and_tone

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("mitra")


def create_app() -> Flask:
    """Create and configure the Mitra Flask application."""
    app = Flask(__name__, template_folder="templates", static_folder="static")
    app.config["SECRET_KEY"] = Config.SECRET_KEY
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB max JSON payload
    CORS(app, supports_credentials=True)

    db = MitraDB()
    app.extensions["mitra_db"] = db

    def current_user_id() -> str:
        return str(session.get("user_id") or "guest")

    def current_user_info() -> Dict[str, Any]:
        uid = current_user_id()
        user = db.get_user_by_id(uid)
        if not user:
            session.pop("user_id", None)
            return {"user_id": "guest", "name": "Guest", "email": "", "is_guest": True}
        return user

    # ------------------------------------------------------------------
    # HTML Page Routes
    # ------------------------------------------------------------------
    @app.get("/")
    def landing_page():
        return render_template("index.html", active_page="home")

    @app.get("/chat")
    def chat_page():
        return render_template("chat.html", active_page="chat")

    @app.get("/history")
    def history_page():
        return render_template("history.html", active_page="history")

    @app.get("/about")
    def about_page():
        return render_template("about.html", active_page="about")

    # ------------------------------------------------------------------
    # Health & Diagnostics
    # ------------------------------------------------------------------
    @app.get("/api/health")
    def health():
        return jsonify({
            "status": "ok",
            "app": "Mitra",
            "db": db.status(),
            "models": {
                "text": text_analyzer.model_name,
                "face": face_analyzer.model_name,
                "voice": voice_analyzer.backend_name,
            },
            "demo_mode": Config.DEMO_MODE,
        })

    # ------------------------------------------------------------------
    # Auth Routes (Hashed Passwords + Guest Mode)
    # ------------------------------------------------------------------
    @app.get("/api/auth/me")
    def auth_me():
        return jsonify({"user": current_user_info()})

    @app.post("/api/auth/register")
    def auth_register():
        data = request.get_json(silent=True) or {}
        name = str(data.get("name", "")).strip()
        email = str(data.get("email", "")).strip().lower()
        password = str(data.get("password", ""))

        if not email or "@" not in email:
            return jsonify({"error": "Please enter a valid email address."}), 400
        if len(password) < 6:
            return jsonify({"error": "Password must be at least 6 characters long."}), 400

        try:
            pw_hash = generate_password_hash(password)
            user = db.create_user(name=name or email.split("@")[0], email=email, password_hash=pw_hash)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 409
        except Exception as exc:
            logger.exception("Registration failed: %s", exc)
            return jsonify({"error": "Could not create account right now."}), 500

        session["user_id"] = user["user_id"]
        return jsonify({"user": user, "message": "Account created successfully."}), 201

    @app.post("/api/auth/login")
    def auth_login():
        data = request.get_json(silent=True) or {}
        email = str(data.get("email", "")).strip().lower()
        password = str(data.get("password", ""))

        if not email or not password:
            return jsonify({"error": "Email and password are required."}), 400

        user_doc = db.get_user_by_email(email)
        if not user_doc or not check_password_hash(user_doc.get("password_hash", ""), password):
            return jsonify({"error": "Invalid email or password."}), 401

        session["user_id"] = user_doc["user_id"]
        return jsonify({"user": db._public_user(user_doc), "message": "Signed in."})

    @app.post("/api/auth/logout")
    @app.post("/api/auth/guest")
    def auth_guest():
        session.pop("user_id", None)
        return jsonify({"user": current_user_info(), "message": "Using Guest Mode."})

    # ------------------------------------------------------------------
    # Real-Time Modality Endpoints
    # ------------------------------------------------------------------
    @app.post("/api/emotion/text")
    def analyze_text_live():
        data = request.get_json(silent=True) or {}
        text = str(data.get("text", "")).strip()
        demo_emotion = data.get("demo_emotion")
        return jsonify(text_analyzer.analyze(text, demo_emotion=demo_emotion))

    @app.post("/api/emotion/face")
    def analyze_face():
        data = request.get_json(silent=True) or {}
        image_b64 = data.get("image")
        demo_emotion = data.get("demo_emotion")
        result = face_analyzer.analyze_frame(image_b64=image_b64, demo_emotion=demo_emotion)
        return jsonify(result)

    @app.post("/api/emotion/voice")
    def analyze_voice():
        data = request.get_json(silent=True) or {}
        result = voice_analyzer.analyze(
            audio_features=data.get("audio_features"),
            audio_base64=data.get("audio_base64"),
            demo_emotion=data.get("demo_emotion"),
            transcribe=bool(data.get("transcribe", False)),
        )
        return jsonify(result)

    # ------------------------------------------------------------------
    # Core Multimodal Chat Pipeline
    # ------------------------------------------------------------------
    @app.post("/api/chat")
    def chat():
        data = request.get_json(silent=True) or {}
        user_text = str(data.get("text", "")).strip()
        session_id = data.get("session_id")
        audio_features = data.get("audio_features")
        audio_base64 = data.get("audio_base64")
        face_frame = data.get("face_frame")
        face_emotion_client = data.get("face_emotion")
        simulate_multimodal = bool(data.get("simulate_multimodal", False))
        demo_emotion = data.get("demo_emotion")

        precomputed_voice = None
        is_synthetic_voice_only = False
        if not user_text and (audio_base64 or (isinstance(audio_features, dict) and audio_features.get("active"))):
            precomputed_voice = voice_analyzer.analyze(
                audio_features=audio_features,
                audio_base64=audio_base64,
                demo_emotion=demo_emotion,
                transcribe=bool(audio_base64),
            )
            if precomputed_voice.get("transcript"):
                user_text = str(precomputed_voice["transcript"]).strip()
            elif precomputed_voice.get("active"):
                is_synthetic_voice_only = True
                user_text = f"[Voice check-in — {precomputed_voice.get('tone_label', 'calm')} tone]"

        if not user_text:
            return jsonify({"error": "Please enter or speak a message before sending."}), 400

        uid = current_user_id()

        # 0. Safety / crisis check — skip normal pipeline immediately if crisis cues appear
        safety = check_crisis(user_text)
        if safety["crisis_detected"]:
            crisis_payload: Dict[str, Any] = {
                "reply": safety["reply"],
                "emotion": "Depression",
                "confidence": 0.95,
                "strategy": "Crisis Support",
                "tone": "gentle",
                "strategy_description": "Immediate compassionate safety check and crisis helpline guidance.",
                "per_modality": {
                    "text": {"emotion": "Depression", "confidence": 0.95, "active": True, "source": "Safety Guardrail", "weight": 0.4},
                    "voice": {"emotion": "Neutral", "confidence": 0.0, "tone_label": "calm", "active": False, "source": "Skipped", "weight": 0.25},
                    "face": {"emotion": "Neutral", "confidence": 0.0, "active": False, "source": "Skipped", "weight": 0.35},
                },
                "crisis": True,
                "matched_categories": safety["matched_categories"],
                "llm_source": "safety_guardrail",
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
            saved_sid = db.save_turn(uid, session_id, user_text, crisis_payload)
            crisis_payload["session_id"] = saved_sid
            return jsonify(crisis_payload)

        # 1. Per-modality emotion recognition
        text_res = text_analyzer.analyze("" if is_synthetic_voice_only else user_text, demo_emotion=demo_emotion)
        sim_emo = (demo_emotion or text_res["emotion"]) if simulate_multimodal else None

        voice_res = precomputed_voice or voice_analyzer.analyze(
            audio_features=audio_features,
            audio_base64=audio_base64,
            demo_emotion=sim_emo,
        )

        if face_frame:
            face_res = face_analyzer.analyze_frame(face_frame)
        elif isinstance(face_emotion_client, dict) and face_emotion_client.get("active"):
            face_res = {
                "emotion": face_emotion_client.get("emotion", "Neutral"),
                "confidence": float(face_emotion_client.get("confidence", 0.5)),
                "scores": face_emotion_client.get("scores"),
                "face_detected": bool(face_emotion_client.get("face_detected", True)),
                "active": True,
                "source": face_emotion_client.get("source", "Live Webcam"),
            }
        else:
            face_res = face_analyzer.analyze_frame(None, demo_emotion=sim_emo)

        # 2. Weighted emotion fusion (text 0.40, face 0.35, voice 0.25)
        fused = fuse_emotions(text_res=text_res, voice_res=voice_res, face_res=face_res)

        # Gather recent conversation context for strategy variety & LLM continuity
        history_msgs: List[Dict[str, str]] = []
        recent_strategies: List[str] = []
        if session_id:
            existing_msgs = db.get_session_messages(session_id)
            for msg in existing_msgs:
                history_msgs.append({"role": msg.get("role", "user"), "content": msg.get("content", "")})
                if msg.get("role") == "assistant" and msg.get("strategy"):
                    recent_strategies.append(msg["strategy"])

        # 3 & 4. Rule-based strategy selection + tone selection
        strat_info = select_strategy_and_tone(
            emotion=fused["emotion"],
            user_text=user_text,
            voice_tone=str(voice_res.get("tone_label", "calm")),
            recent_strategies=recent_strategies,
            confidence=float(fused["confidence"]),
        )

        # 5. Generate caring reply
        llm_res = generate_reply(
            user_text=user_text,
            emotion=fused["emotion"],
            confidence=float(fused["confidence"]),
            strategy=strat_info["strategy"],
            tone=strat_info["tone"],
            voice_tone=str(voice_res.get("tone_label", "calm")),
            history=history_msgs,
        )

        response_payload: Dict[str, Any] = {
            "reply": llm_res["reply"],
            "emotion": fused["emotion"],
            "confidence": fused["confidence"],
            "strategy": strat_info["strategy"],
            "tone": strat_info["tone"],
            "strategy_description": strat_info["strategy_description"],
            "per_modality": fused["per_modality"],
            "scores": fused["scores"],
            "weights_used": fused["weights_used"],
            "llm_source": llm_res["llm_source"],
            "crisis": False,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

        # 6. Persist turn + emotion log
        saved_sid = db.save_turn(uid, session_id, user_text, response_payload)
        response_payload["session_id"] = saved_sid

        return jsonify(response_payload)

    # ------------------------------------------------------------------
    # Sessions & Mood History Endpoints
    # ------------------------------------------------------------------
    @app.get("/api/sessions")
    def list_sessions():
        uid = current_user_id()
        return jsonify({"sessions": db.list_sessions(uid)})

    @app.post("/api/sessions")
    def create_session():
        uid = current_user_id()
        data = request.get_json(silent=True) or {}
        title = str(data.get("title", "New Reflection")).strip()
        ses = db.create_session(uid, title=title)
        return jsonify({"session": ses}), 201

    @app.get("/api/sessions/<session_id>")
    def get_session(session_id: str):
        uid = current_user_id()
        ses = db.get_session(session_id)
        if not ses or ses.get("user_id") != uid:
            return jsonify({"error": "Session not found."}), 404
        msgs = db.get_session_messages(session_id)
        return jsonify({"session": ses, "messages": msgs})

    @app.delete("/api/sessions/<session_id>")
    def delete_session(session_id: str):
        uid = current_user_id()
        deleted = db.delete_session(session_id, uid)
        if not deleted:
            return jsonify({"error": "Session not found."}), 404
        return jsonify({"deleted": True, "session_id": session_id})

    @app.get("/api/history")
    def mood_history():
        uid = current_user_id()
        history = db.get_mood_history(uid)
        sessions = db.list_sessions(uid)
        return jsonify({
            "timeline": history["timeline"],
            "emotion_counts": history["emotion_counts"],
            "strategy_counts": history["strategy_counts"],
            "total_checkins": history["total_checkins"],
            "sessions": sessions,
            "user": current_user_info(),
        })

    return app


app = create_app()

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run the Mitra Flask server.")
    parser.add_argument("--host", default=Config.HOST, help="Bind host")
    parser.add_argument("--port", type=int, default=Config.PORT, help="Bind port")
    parser.add_argument("--debug", action="store_true", default=Config.DEBUG, help="Enable debug mode")
    args = parser.parse_args()
    app.run(host=args.host, port=args.port, debug=args.debug)
