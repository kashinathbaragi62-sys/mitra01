"""Database persistence layer for Mitra with MongoDB (PyMongo) and local JSON fallback."""

from __future__ import annotations

import json
import threading
import uuid
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from pymongo import ASCENDING, DESCENDING, MongoClient

from config import Config


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).isoformat()


class MitraDB:
    """Stores users, sessions, messages, and detected emotions in MongoDB or local JSON."""

    def __init__(self, uri: str = Config.MONGODB_URI, db_name: str = Config.MONGODB_DB) -> None:
        self._lock = threading.Lock()
        self.uri = uri
        self.db_name = db_name
        self.mode = "local_json"
        self.client: Optional[MongoClient] = None
        self.users_col = None
        self.sessions_col = None
        self.messages_col = None
        self.emotions_col = None
        self.local_path: Path = Config.LOCAL_DB_PATH
        self._connect()
        self.ensure_demo_seed("guest")

    def _connect(self) -> None:
        try:
            client = MongoClient(self.uri, serverSelectionTimeoutMS=1500)
            client.admin.command("ping")
            db = client[self.db_name]
            self.client = client
            self.users_col = db["users"]
            self.sessions_col = db["sessions"]
            self.messages_col = db["messages"]
            self.emotions_col = db["emotions"]

            self.users_col.create_index([("email", ASCENDING)], unique=True)
            self.sessions_col.create_index([("user_id", ASCENDING), ("updated_at", DESCENDING)])
            self.messages_col.create_index([("session_id", ASCENDING), ("created_at", ASCENDING)])
            self.emotions_col.create_index([("user_id", ASCENDING), ("created_at", ASCENDING)])
            self.mode = "mongodb"
        except Exception:
            self.client = None
            self.users_col = None
            self.sessions_col = None
            self.messages_col = None
            self.emotions_col = None
            self.mode = "local_json"
            self._init_local_store()

    def _init_local_store(self) -> None:
        self.local_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.local_path.exists():
            initial = {"users": {}, "sessions": {}, "messages": [], "emotions": []}
            self.local_path.write_text(json.dumps(initial, indent=2), encoding="utf-8")

    def _read_local(self) -> Dict[str, Any]:
        self._init_local_store()
        try:
            data = json.loads(self.local_path.read_text(encoding="utf-8"))
            for key, default in (("users", {}), ("sessions", {}), ("messages", []), ("emotions", [])):
                data.setdefault(key, default)
            return data
        except Exception:
            return {"users": {}, "sessions": {}, "messages": [], "emotions": []}

    def _write_local(self, data: Dict[str, Any]) -> None:
        self.local_path.parent.mkdir(parents=True, exist_ok=True)
        self.local_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def status(self) -> Dict[str, Any]:
        """Return active storage backend metadata."""
        return {
            "backend": self.mode,
            "connected": self.mode == "mongodb",
            "database": self.db_name if self.mode == "mongodb" else str(self.local_path.name),
        }

    # ------------------------------------------------------------------
    # Users
    # ------------------------------------------------------------------
    def create_user(self, name: str, email: str, password_hash: str) -> Dict[str, Any]:
        """Register a new user account."""
        clean_email = email.strip().lower()
        doc = {
            "user_id": f"usr_{uuid.uuid4().hex[:12]}",
            "name": name.strip() or clean_email.split("@")[0],
            "email": clean_email,
            "password_hash": password_hash,
            "is_guest": False,
            "created_at": utc_now_iso(),
        }
        if self.mode == "mongodb" and self.users_col is not None:
            self.users_col.insert_one(dict(doc))
            return self._public_user(doc)

        with self._lock:
            store = self._read_local()
            if clean_email in store["users"]:
                raise ValueError("An account with this email already exists.")
            store["users"][clean_email] = doc
            self._write_local(store)
        return self._public_user(doc)

    def get_user_by_email(self, email: str) -> Optional[Dict[str, Any]]:
        clean_email = email.strip().lower()
        if self.mode == "mongodb" and self.users_col is not None:
            return self.users_col.find_one({"email": clean_email}, {"_id": 0})
        with self._lock:
            store = self._read_local()
            return store["users"].get(clean_email)

    def get_user_by_id(self, user_id: str) -> Optional[Dict[str, Any]]:
        if user_id == "guest":
            return {"user_id": "guest", "name": "Guest", "email": "", "is_guest": True}
        if self.mode == "mongodb" and self.users_col is not None:
            doc = self.users_col.find_one({"user_id": user_id}, {"_id": 0})
            return self._public_user(doc) if doc else None
        with self._lock:
            store = self._read_local()
            for u in store["users"].values():
                if u.get("user_id") == user_id:
                    return self._public_user(u)
        return None

    @staticmethod
    def _public_user(doc: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "user_id": doc["user_id"],
            "name": doc["name"],
            "email": doc.get("email", ""),
            "is_guest": bool(doc.get("is_guest", False)),
            "created_at": doc.get("created_at", ""),
        }

    # ------------------------------------------------------------------
    # Sessions & Messages
    # ------------------------------------------------------------------
    def create_session(self, user_id: str, title: str = "New Reflection") -> Dict[str, Any]:
        now = utc_now_iso()
        doc = {
            "session_id": f"ses_{uuid.uuid4().hex[:12]}",
            "user_id": user_id,
            "title": title.strip() or "New Reflection",
            "dominant_emotion": "Neutral",
            "message_count": 0,
            "strategies_used": [],
            "created_at": now,
            "updated_at": now,
        }
        if self.mode == "mongodb" and self.sessions_col is not None:
            self.sessions_col.insert_one(dict(doc))
            return doc

        with self._lock:
            store = self._read_local()
            store["sessions"][doc["session_id"]] = doc
            self._write_local(store)
        return doc

    def get_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        if self.mode == "mongodb" and self.sessions_col is not None:
            return self.sessions_col.find_one({"session_id": session_id}, {"_id": 0})
        with self._lock:
            store = self._read_local()
            return store["sessions"].get(session_id)

    def list_sessions(self, user_id: str, limit: int = 30) -> List[Dict[str, Any]]:
        if self.mode == "mongodb" and self.sessions_col is not None:
            cursor = (
                self.sessions_col.find({"user_id": user_id}, {"_id": 0})
                .sort("updated_at", DESCENDING)
                .limit(limit)
            )
            return list(cursor)

        with self._lock:
            store = self._read_local()
            items = [s for s in store["sessions"].values() if s.get("user_id") == user_id]
            items.sort(key=lambda s: s.get("updated_at", ""), reverse=True)
            return items[:limit]

    def get_session_messages(self, session_id: str) -> List[Dict[str, Any]]:
        if self.mode == "mongodb" and self.messages_col is not None:
            cursor = self.messages_col.find({"session_id": session_id}, {"_id": 0}).sort("created_at", ASCENDING)
            return list(cursor)

        with self._lock:
            store = self._read_local()
            msgs = [m for m in store["messages"] if m.get("session_id") == session_id]
            msgs.sort(key=lambda m: m.get("created_at", ""))
            return msgs

    def delete_session(self, session_id: str, user_id: str) -> bool:
        if self.mode == "mongodb" and self.sessions_col is not None:
            res = self.sessions_col.delete_one({"session_id": session_id, "user_id": user_id})
            if res.deleted_count > 0:
                self.messages_col.delete_many({"session_id": session_id, "user_id": user_id})
                self.emotions_col.delete_many({"session_id": session_id, "user_id": user_id})
                return True
            return False

        with self._lock:
            store = self._read_local()
            ses = store["sessions"].get(session_id)
            if not ses or ses.get("user_id") != user_id:
                return False
            del store["sessions"][session_id]
            store["messages"] = [m for m in store["messages"] if m.get("session_id") != session_id]
            store["emotions"] = [e for e in store["emotions"] if e.get("session_id") != session_id]
            self._write_local(store)
            return True

    def save_turn(
        self,
        user_id: str,
        session_id: Optional[str],
        user_text: str,
        bot_payload: Dict[str, Any],
    ) -> str:
        """Persist user message, assistant reply, emotion log, and session summary."""
        now = utc_now_iso()
        session = self.get_session(session_id) if session_id else None
        if not session or session.get("user_id") != user_id:
            session = self.create_session(user_id=user_id, title=self._derive_title(user_text))
        sid = session["session_id"]

        user_msg = {
            "message_id": f"msg_{uuid.uuid4().hex[:12]}",
            "session_id": sid,
            "user_id": user_id,
            "role": "user",
            "content": user_text,
            "emotion": bot_payload.get("emotion", "Neutral"),
            "confidence": bot_payload.get("confidence", 0.5),
            "per_modality": bot_payload.get("per_modality", {}),
            "crisis": bool(bot_payload.get("crisis", False)),
            "created_at": now,
        }

        assistant_ts = datetime.now(timezone.utc) + timedelta(milliseconds=5)
        assistant_msg = {
            "message_id": f"msg_{uuid.uuid4().hex[:12]}",
            "session_id": sid,
            "user_id": user_id,
            "role": "assistant",
            "content": bot_payload.get("reply", ""),
            "emotion": bot_payload.get("emotion", "Neutral"),
            "confidence": bot_payload.get("confidence", 0.5),
            "strategy": bot_payload.get("strategy", "Reflection of feelings"),
            "tone": bot_payload.get("tone", "warm"),
            "per_modality": bot_payload.get("per_modality", {}),
            "crisis": bool(bot_payload.get("crisis", False)),
            "created_at": assistant_ts.isoformat(),
        }

        emotion_log = {
            "log_id": f"emo_{uuid.uuid4().hex[:12]}",
            "user_id": user_id,
            "session_id": sid,
            "emotion": bot_payload.get("emotion", "Neutral"),
            "confidence": bot_payload.get("confidence", 0.5),
            "strategy": bot_payload.get("strategy", "Reflection of feelings"),
            "tone": bot_payload.get("tone", "warm"),
            "per_modality": bot_payload.get("per_modality", {}),
            "created_at": now,
        }

        # Derive updated session title & dominant emotion
        new_title = session.get("title", "New Reflection")
        if new_title in {"New Reflection", "Support Chat", ""} and user_text.strip():
            new_title = self._derive_title(user_text)

        strategies = list(session.get("strategies_used", []))
        strat = bot_payload.get("strategy")
        if strat and strat not in strategies:
            strategies.append(strat)

        if self.mode == "mongodb" and self.messages_col is not None:
            self.messages_col.insert_many([dict(user_msg), dict(assistant_msg)])
            self.emotions_col.insert_one(dict(emotion_log))
            # Recompute dominant emotion across session logs
            session_emos = [
                e.get("emotion", "Neutral")
                for e in self.emotions_col.find({"session_id": sid}, {"emotion": 1, "_id": 0})
            ]
            dominant = Counter(session_emos).most_common(1)[0][0] if session_emos else bot_payload.get("emotion", "Neutral")
            self.sessions_col.update_one(
                {"session_id": sid},
                {
                    "$set": {
                        "title": new_title,
                        "dominant_emotion": dominant,
                        "strategies_used": strategies,
                        "updated_at": assistant_ts.isoformat(),
                    },
                    "$inc": {"message_count": 2},
                },
            )
            return sid

        with self._lock:
            store = self._read_local()
            store["messages"].extend([user_msg, assistant_msg])
            store["emotions"].append(emotion_log)
            session_emos = [e.get("emotion", "Neutral") for e in store["emotions"] if e.get("session_id") == sid]
            dominant = Counter(session_emos).most_common(1)[0][0] if session_emos else bot_payload.get("emotion", "Neutral")
            ses_ref = store["sessions"].get(sid, session)
            ses_ref["title"] = new_title
            ses_ref["dominant_emotion"] = dominant
            ses_ref["strategies_used"] = strategies
            ses_ref["message_count"] = int(ses_ref.get("message_count", 0)) + 2
            ses_ref["updated_at"] = assistant_ts.isoformat()
            store["sessions"][sid] = ses_ref
            self._write_local(store)
        return sid

    def get_mood_history(self, user_id: str, limit: int = 100) -> Dict[str, Any]:
        """Return chronological emotion logs and aggregated breakdown."""
        if self.mode == "mongodb" and self.emotions_col is not None:
            logs = list(
                self.emotions_col.find({"user_id": user_id}, {"_id": 0})
                .sort("created_at", ASCENDING)
                .limit(limit)
            )
        else:
            with self._lock:
                store = self._read_local()
                logs = [e for e in store["emotions"] if e.get("user_id") == user_id]
                logs.sort(key=lambda e: e.get("created_at", ""))
                logs = logs[-limit:]

        emotion_counts = Counter(log.get("emotion", "Neutral") for log in logs)
        strategy_counts = Counter(log.get("strategy", "Reflection of feelings") for log in logs)
        return {
            "timeline": logs,
            "emotion_counts": dict(emotion_counts),
            "strategy_counts": dict(strategy_counts),
            "total_checkins": len(logs),
        }

    @staticmethod
    def _derive_title(text: str) -> str:
        clean = " ".join((text or "").strip().split())
        if not clean:
            return "Reflection Check-in"
        return clean if len(clean) <= 42 else clean[:39].rstrip() + "..."

    # ------------------------------------------------------------------
    # Demo / Seed Data
    # ------------------------------------------------------------------
    def ensure_demo_seed(self, user_id: str = "guest") -> None:
        """Populate gentle demo sessions & mood history once if user has no sessions."""
        existing = self.list_sessions(user_id=user_id, limit=1)
        if existing:
            return

        now = datetime.now(timezone.utc)
        seed_sessions = [
            {
                "offset_days": 5,
                "title": "Navigating a tough week at work",
                "turns": [
                    (
                        "I've been feeling really overwhelmed and exhausted lately with deadlines piling up.",
                        "It makes complete sense that you're feeling drained when deadlines keep stacking up without room to breathe. You've been carrying a heavy load—which part of this week feels most pressing right now?",
                        "Sadness",
                        0.78,
                        "Reflection of feelings",
                        "gentle",
                    ),
                    (
                        "Mainly I worry I'm letting my team down if I slow down even for a day.",
                        "That pressure to keep showing up for everyone else often leaves very little space for your own rest. Taking a small pause to steady yourself isn't letting anyone down—it helps you stay whole.",
                        "Fear",
                        0.74,
                        "Restatement",
                        "calm",
                    ),
                ],
            },
            {
                "offset_days": 2,
                "title": "Small wins and calmer mornings",
                "turns": [
                    (
                        "I actually took a morning walk today and had a peaceful conversation with an old friend.",
                        "Hearing that you carved out time for a morning walk and connected with someone you care about sounds genuinely nourishing. How did it feel to give yourself that quieter start?",
                        "Joy",
                        0.84,
                        "Approval",
                        "warm",
                    ),
                    (
                        "Much lighter—I feel more hopeful about keeping that routine this week.",
                        "Holding onto a gentle routine like a short walk is something you can be proud of. You recognized what helps you feel grounded and acted on it.",
                        "Joy",
                        0.88,
                        "Affirmation",
                        "encouraging",
                    ),
                ],
            },
        ]

        for ses_spec in seed_sessions:
            base_dt = now - timedelta(days=ses_spec["offset_days"], hours=3)
            sid = f"ses_seed_{uuid.uuid4().hex[:8]}"
            emotions_in_ses: List[str] = []
            strategies_in_ses: List[str] = []
            msgs_to_insert: List[Dict[str, Any]] = []
            emos_to_insert: List[Dict[str, Any]] = []

            for idx, (u_text, b_text, emo, conf, strat, tone) in enumerate(ses_spec["turns"]):
                t_user = (base_dt + timedelta(minutes=idx * 4)).isoformat()
                t_bot = (base_dt + timedelta(minutes=idx * 4, seconds=8)).isoformat()
                per_mod = {
                    "text": {"emotion": emo, "confidence": round(conf + 0.03, 2), "active": True, "source": "demo_seed"},
                    "voice": {"emotion": emo, "confidence": round(conf - 0.08, 2), "tone_label": "low" if emo in {"Sadness", "Fear"} else "calm", "active": True, "source": "demo_seed"},
                    "face": {"emotion": emo, "confidence": round(conf - 0.04, 2), "active": True, "source": "demo_seed"},
                }
                msgs_to_insert.append({
                    "message_id": f"msg_{uuid.uuid4().hex[:12]}",
                    "session_id": sid,
                    "user_id": user_id,
                    "role": "user",
                    "content": u_text,
                    "emotion": emo,
                    "confidence": conf,
                    "per_modality": per_mod,
                    "crisis": False,
                    "created_at": t_user,
                })
                msgs_to_insert.append({
                    "message_id": f"msg_{uuid.uuid4().hex[:12]}",
                    "session_id": sid,
                    "user_id": user_id,
                    "role": "assistant",
                    "content": b_text,
                    "emotion": emo,
                    "confidence": conf,
                    "strategy": strat,
                    "tone": tone,
                    "per_modality": per_mod,
                    "crisis": False,
                    "created_at": t_bot,
                })
                emos_to_insert.append({
                    "log_id": f"emo_{uuid.uuid4().hex[:12]}",
                    "user_id": user_id,
                    "session_id": sid,
                    "emotion": emo,
                    "confidence": conf,
                    "strategy": strat,
                    "tone": tone,
                    "per_modality": per_mod,
                    "created_at": t_user,
                })
                emotions_in_ses.append(emo)
                if strat not in strategies_in_ses:
                    strategies_in_ses.append(strat)

            dominant = Counter(emotions_in_ses).most_common(1)[0][0]
            ses_doc = {
                "session_id": sid,
                "user_id": user_id,
                "title": ses_spec["title"],
                "dominant_emotion": dominant,
                "message_count": len(msgs_to_insert),
                "strategies_used": strategies_in_ses,
                "created_at": base_dt.isoformat(),
                "updated_at": (base_dt + timedelta(minutes=10)).isoformat(),
            }

            if self.mode == "mongodb" and self.sessions_col is not None:
                self.sessions_col.insert_one(ses_doc)
                self.messages_col.insert_many(msgs_to_insert)
                self.emotions_col.insert_many(emos_to_insert)
            else:
                with self._lock:
                    store = self._read_local()
                    store["sessions"][sid] = ses_doc
                    store["messages"].extend(msgs_to_insert)
                    store["emotions"].extend(emos_to_insert)
                    self._write_local(store)
