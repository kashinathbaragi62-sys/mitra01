# Mitra — Multimodal Emotional-Support Companion

Mitra is a calm, privacy-first full-stack web application that understands emotional cues across **three modalities**—typed **Text**, **Voice** (speech-to-text + prosody tone), and optional **Webcam Facial Expressions**—combines them with weighted fusion, selects a counseling support strategy and caring tone, and replies like a supportive companion.

> **Disclaimer:** Mitra is an emotional-support tool, not a replacement for professional therapists or emergency services.

---

## Architecture & Core Pipeline

1. **Safety Guardrail (`services/safety.py`)**: Checks input for crisis cues (self-harm, suicide, hopelessness). If detected, bypasses the regular flow and immediately shares a compassionate message with local/international helplines and a prompt to contact emergency services and a trusted person.
2. **Multimodal Emotion Recognition**:
   - **Text (`services/emotion_text.py`)**: Uses Hugging Face `j-hartmann/emotion-english-distilroberta-base` when installed/enabled, with a weighted NLP emotion classifier fallback across 7 emotions (`Anger`, `Sadness`, `Disgust`, `Depression`, `Fear`, `Neutral`, `Joy`).
   - **Face (`services/emotion_face.py`)**: Receives base64 webcam frames (~2s interval) in memory only; uses DeepFace or OpenCV (`haarcascade_frontalface_default` + `emotion-ferplus-8.onnx` / facial geometry fallback).
   - **Voice (`services/emotion_voice.py`)**: Uses `librosa` (pitch + RMS energy) or SciPy / WebAudio prosody metrics to classify voice tone as `low`, `calm`, or `agitated` and map to emotion probabilities.
3. **Weighted Fusion (`services/fusion.py`)**: Fuses active modalities with weights **Text 0.40**, **Face 0.35**, **Voice 0.25** (renormalized over active sensors when camera/mic are off).
4. **Support Strategy & Tone Selection (`services/strategy.py`)**: Selects a support strategy from the 10 canonical strategies (`Open question`, `Approval`, `Restatement`, `Interpretation`, `Self-disclosure`, `Reflection of feelings`, `Providing suggestions`, `Affirmation`, `Information`, `Others`) and a caring system tone (`gentle`, `warm`, `encouraging`, `calm`).
5. **Response Generation (`services/llm.py`)**: Prompts OpenAI or Google Gemini (via `.env` API key) with emotion + strategy + tone, or falls back to a built-in strategy-driven empathetic responder in Demo Mode.
6. **Persistence (`models/db.py`)**: Stores users (PBKDF2/scrypt hashed passwords), sessions, messages, and mood logs in MongoDB (`pymongo`), with automatic local JSON storage (`data/mitra_store.json`) + seeded demo history when `mongod` is offline.

---

## Project Structure

```text
mitra/
├── app.py
├── config.py
├── requirements.txt
├── .env.example
├── README.md
├── models/
│   ├── __init__.py
│   └── db.py
├── services/
│   ├── __init__.py
│   ├── emotion_text.py
│   ├── emotion_face.py
│   ├── emotion_voice.py
│   ├── fusion.py
│   ├── strategy.py
│   ├── llm.py
│   └── safety.py
├── static/
│   ├── css/style.css
│   ├── js/
│   │   ├── app.js
│   │   ├── chat.js
│   │   └── history.js
│   └── img/mitra-logo.svg
└── templates/
    ├── base.html
    ├── index.html
    ├── chat.html
    ├── history.html
    └── about.html
```

---

## Setup & Running Locally

### 1. Create and Activate a Virtual Environment

```bash
cd mitra
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate
```

### 2. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

*(Note: Full `transformers`, `torch`, `librosa`, and `deepface` packages are enabled automatically on Python 3.10–3.12. On Python 3.13+ or offline setups, Mitra seamlessly uses OpenCV + SciPy/WebAudio + NLP fallback and Demo Mode.)*

### 3. Configure Environment Variables

```bash
cp .env.example .env
```

Edit `.env` to set `MONGODB_URI` (e.g., `mongodb://localhost:27017/`) and an optional `OPENAI_API_KEY` or `GEMINI_API_KEY`. Leaving API keys blank runs Mitra in built-in Demo Mode.

### 4. Start MongoDB (Optional)

Ensure `mongod` is running locally on port `27017` (or set a MongoDB Atlas connection string in `.env`). If MongoDB is unavailable, Mitra automatically falls back to `data/mitra_store.json`.

### 5. Run the Flask App

```bash
python app.py
# Or specify another port if 5000 is already in use:
python app.py --port 5050
```

Open **http://127.0.0.1:5000** (or **http://127.0.0.1:5050**) in your browser.
