/* Mitra Chat Page Controller: text chat, direct-gesture mic + WebSpeech + MediaRecorder fallback, webcam ~2s sampling, live % updates */
(function () {
  const { EMOTION_META, escapeHtml, setEmotionAura } = window.MitraApp;

  // DOM references
  const chatMessages = document.getElementById('chatMessages');
  const welcomeCard = document.getElementById('welcomeCard');
  const typingIndicator = document.getElementById('typingIndicator');
  const chatForm = document.getElementById('chatForm');
  const messageInput = document.getElementById('messageInput');
  const sendBtn = document.getElementById('sendBtn');
  const newSessionBtn = document.getElementById('newSessionBtn');
  const simulateChk = document.getElementById('simulateMultimodalChk');

  // Privacy & sensor UI
  const camToggleBtn = document.getElementById('camToggleBtn');
  const micBtn = document.getElementById('micBtn');
  const privacyStopAllBtn = document.getElementById('privacyStopAllBtn');
  const privacyStatusPill = document.getElementById('privacyStatusPill');
  const privacyStatusText = document.getElementById('privacyStatusText');
  const cameraPreviewBox = document.getElementById('cameraPreviewBox');
  const webcamVideo = document.getElementById('webcamVideo');
  const closeCamPreviewBtn = document.getElementById('closeCamPreviewBtn');
  const voiceBanner = document.getElementById('voiceBanner');
  const voiceBannerHeading = document.getElementById('voiceBannerHeading');
  const closeVoiceBannerBtn = document.getElementById('closeVoiceBannerBtn');
  const waveformCanvas = document.getElementById('waveformCanvas');
  const liveVoiceToneText = document.getElementById('liveVoiceToneText');
  const liveTranscriptHint = document.getElementById('liveTranscriptHint');

  // Emotion Panel UI
  const panelEmotionEmoji = document.getElementById('panelEmotionEmoji');
  const panelEmotionLabel = document.getElementById('panelEmotionLabel');
  const panelConfidencePct = document.getElementById('panelConfidencePct');
  const confidenceBarFill = document.getElementById('confidenceBarFill');
  const confidenceBarTrack = document.getElementById('confidenceBarTrack');
  const panelStrategyChip = document.getElementById('panelStrategyChip');
  const panelToneChip = document.getElementById('panelToneChip');
  const textChipVal = document.getElementById('textChipVal');
  const textChipConf = document.getElementById('textChipConf');
  const voiceChipVal = document.getElementById('voiceChipVal');
  const voiceChipConf = document.getElementById('voiceChipConf');
  const faceChipVal = document.getElementById('faceChipVal');
  const faceChipConf = document.getElementById('faceChipConf');

  // Permission Modal (used for camera privacy notice)
  const permissionModal = document.getElementById('permissionModal');
  const permModalTitle = document.getElementById('permModalTitle');
  const permModalBody = document.getElementById('permModalBody');
  const permCancelBtn = document.getElementById('permCancelBtn');
  const permAllowBtn = document.getElementById('permAllowBtn');

  // State
  let currentSessionId = new URLSearchParams(window.location.search).get('session') || null;
  let camStream = null;
  let camIntervalId = null;
  let latestFaceEmotion = null;
  let micStream = null;
  let isRecording = false;
  let audioContext = null;
  let analyserNode = null;
  let waveAnimId = null;
  let speechRecognition = null;
  let mediaRecorder = null;
  let recordedChunks = [];
  let capturedAudioBase64 = null;
  let capturedVoiceStats = null;
  let latestVoiceResult = null;
  let latestTextResult = null;
  let voiceEnergySamples = [];
  let voicePitchSamples = [];
  let lastVoiceSyncAt = 0;
  let textPreviewTimer = null;
  let micPointerDownAt = 0;
  let pendingPermAction = null;
  let cameraNoticeAccepted = false;

  // Offscreen canvas for frame capture
  const frameCanvas = document.createElement('canvas');
  frameCanvas.width = 320;
  frameCanvas.height = 240;

  permCancelBtn?.addEventListener('click', () => {
    permissionModal?.classList.remove('open');
    pendingPermAction = null;
  });

  permAllowBtn?.addEventListener('click', () => {
    permissionModal?.classList.remove('open');
    cameraNoticeAccepted = true;
    const action = pendingPermAction;
    pendingPermAction = null;
    if (typeof action === 'function') action();
  });

  function updatePrivacyStatusUI() {
    const camOn = Boolean(camStream);
    const micOn = Boolean(isRecording);
    if (privacyStatusText) {
      privacyStatusText.textContent = `${camOn ? 'Camera Live' : 'Camera Off'} • ${micOn ? 'Mic Live' : 'Mic Off'}`;
    }
    if (privacyStatusPill) {
      privacyStatusPill.classList.toggle('live', camOn || micOn);
    }
  }

  function scrollToBottom() {
    if (chatMessages) {
      chatMessages.scrollTop = chatMessages.scrollHeight;
    }
  }

  function autoResizeTextarea() {
    if (!messageInput) return;
    messageInput.style.height = 'auto';
    messageInput.style.height = Math.min(messageInput.scrollHeight, 120) + 'px';
  }

  function appendMessage(role, content, meta = {}) {
    if (welcomeCard) welcomeCard.style.display = 'none';

    const row = document.createElement('div');
    const isCrisis = Boolean(meta.crisis);
    row.className = `msg-row ${role}${isCrisis ? ' crisis' : ''}`;

    const avatar = document.createElement('div');
    avatar.className = 'msg-avatar';
    avatar.textContent = role === 'user' ? 'You' : 'M';

    const bubbleWrap = document.createElement('div');
    const bubble = document.createElement('div');
    bubble.className = 'msg-bubble';
    bubble.textContent = content;
    bubbleWrap.appendChild(bubble);

    if (role === 'assistant') {
      const metaRow = document.createElement('div');
      metaRow.className = 'msg-meta';
      const strat = meta.strategy || 'Reflection of feelings';
      const tone = meta.tone || 'warm';
      const emo = meta.emotion || 'Neutral';
      const confPct = Math.round(Math.min(100, Math.max(0, (meta.confidence || 0.5) * 100)));
      metaRow.innerHTML = `
        <span class="strategy-badge" title="${escapeHtml(meta.strategy_description || '')}">
          <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" aria-hidden="true"><path d="M12 2L15.09 8.26L22 9.27L17 14.14L18.18 21.02L12 17.77L5.82 21.02L7 14.14L2 9.27L8.91 8.26L12 2Z"/></svg>
          ${escapeHtml(strat)}
        </span>
        <span class="tone-badge">${escapeHtml(emo)} · ${confPct}%</span>
        <span class="tone-badge">Tone: ${escapeHtml(tone)}</span>
      `;
      bubbleWrap.appendChild(metaRow);
    }

    row.appendChild(avatar);
    row.appendChild(bubbleWrap);
    chatMessages.appendChild(row);
    scrollToBottom();
  }

  function updateMainEmotionSummary(emotion, confidence, strategy, tone) {
    const confPct = Math.round(Math.min(100, Math.max(0, (confidence || 0.5) * 100)));
    const meta = setEmotionAura(emotion);

    if (panelEmotionEmoji) panelEmotionEmoji.textContent = meta.emoji;
    if (panelEmotionLabel) panelEmotionLabel.textContent = emotion;
    if (panelConfidencePct) panelConfidencePct.textContent = `${confPct}%`;
    if (confidenceBarFill) confidenceBarFill.style.width = `${confPct}%`;
    if (confidenceBarTrack) confidenceBarTrack.setAttribute('aria-valuenow', String(confPct));

    if (strategy && panelStrategyChip) {
      panelStrategyChip.textContent = `Strategy: ${strategy}`;
    }
    if (tone && panelToneChip) {
      panelToneChip.textContent = `Tone: ${tone}`;
    }
  }

  function updateLiveFusionPreview() {
    // Recompute a live client preview when typing, speaking, or camera is active
    const weights = { text: 0.40, face: 0.35, voice: 0.25 };
    const active = [];
    if (latestTextResult && latestTextResult.active) active.push({ key: 'text', res: latestTextResult });
    if (latestVoiceResult && latestVoiceResult.active) active.push({ key: 'voice', res: latestVoiceResult });
    if (latestFaceEmotion && latestFaceEmotion.active) active.push({ key: 'face', res: latestFaceEmotion });

    if (!active.length) return;
    let wSum = 0;
    const tally = {};
    active.forEach(({ key, res }) => {
      const w = weights[key];
      wSum += w;
      const emo = res.emotion || 'Neutral';
      tally[emo] = (tally[emo] || 0) + w * (res.confidence || 0.5);
    });
    let topEmo = active[0].res.emotion || 'Neutral';
    let topScore = -1;
    Object.entries(tally).forEach(([emo, sc]) => {
      if (sc > topScore) {
        topScore = sc;
        topEmo = emo;
      }
    });
    const weightedConf = active.reduce((acc, item) => acc + (weights[item.key] / wSum) * (item.res.confidence || 0.5), 0);
    updateMainEmotionSummary(topEmo, weightedConf, null, null);
  }

  function updateEmotionPanel(data) {
    updateMainEmotionSummary(data.emotion || 'Neutral', data.confidence || 0.5, data.strategy, data.tone);

    const pm = data.per_modality || {};
    if (pm.text) {
      latestTextResult = pm.text;
      textChipVal.textContent = pm.text.active ? `${pm.text.emotion}` : 'Waiting';
      textChipConf.textContent = pm.text.active ? `${Math.round((pm.text.confidence || 0) * 100)}%` : '0%';
    }
    if (pm.voice) {
      latestVoiceResult = pm.voice;
      voiceChipVal.textContent = pm.voice.active ? `${pm.voice.tone_label || 'calm'} (${pm.voice.emotion})` : 'Mic off';
      voiceChipConf.textContent = pm.voice.active ? `${Math.round((pm.voice.confidence || 0) * 100)}%` : 'Off';
    }
    if (pm.face) {
      latestFaceEmotion = pm.face;
      faceChipVal.textContent = pm.face.active ? `${pm.face.emotion}` : 'Camera off';
      faceChipConf.textContent = pm.face.active ? `${Math.round((pm.face.confidence || 0) * 100)}%` : 'Off';
    }
  }

  // ------------------------------------------------------------------
  // Live Text Emotion Preview (debounced while typing)
  // ------------------------------------------------------------------
  async function previewTextEmotion(text) {
    const clean = (text || '').trim();
    if (!clean) {
      latestTextResult = null;
      if (textChipVal) textChipVal.textContent = 'Ready';
      if (textChipConf) textChipConf.textContent = '0%';
      return;
    }
    try {
      const res = await fetch('/api/emotion/text', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text: clean }),
      });
      if (!res.ok) return;
      const data = await res.json();
      latestTextResult = data;
      if (data.active) {
        if (textChipVal) textChipVal.textContent = data.emotion;
        if (textChipConf) textChipConf.textContent = `${Math.round((data.confidence || 0) * 100)}%`;
        updateLiveFusionPreview();
      }
    } catch (_) {}
  }

  function scheduleTextPreview() {
    clearTimeout(textPreviewTimer);
    textPreviewTimer = setTimeout(() => previewTextEmotion(messageInput?.value || ''), 350);
  }

  // ------------------------------------------------------------------
  // Camera Toggle + ~2s Frame Sampling
  // ------------------------------------------------------------------
  async function acquireCameraStream() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      faceChipVal.textContent = 'Unsupported';
      faceChipConf.textContent = '0%';
      return;
    }
    try {
      camStream = await navigator.mediaDevices.getUserMedia({ video: { width: 320, height: 240 }, audio: false });
      webcamVideo.srcObject = camStream;
      cameraPreviewBox.classList.add('active');
      camToggleBtn.classList.add('cam-active');
      camToggleBtn.setAttribute('aria-pressed', 'true');
      faceChipVal.textContent = 'Scanning...';
      faceChipConf.textContent = '0%';
      updatePrivacyStatusUI();

      webcamVideo.addEventListener('loadeddata', () => sampleCameraFrame(), { once: true });
      setTimeout(sampleCameraFrame, 350);
      camIntervalId = setInterval(sampleCameraFrame, 2000);
    } catch (_) {
      camStream = null;
      faceChipVal.textContent = 'Permission denied';
      faceChipConf.textContent = '0%';
      updatePrivacyStatusUI();
    }
  }

  function startCamera() {
    if (cameraNoticeAccepted) {
      acquireCameraStream();
      return;
    }
    if (!permissionModal) {
      acquireCameraStream();
      return;
    }
    permModalTitle.textContent = 'Enable camera for facial cues?';
    permModalBody.textContent = 'Mitra captures a lightweight snapshot in memory every ~2 seconds while enabled to sense facial expressions. Nothing is recorded or stored.';
    pendingPermAction = acquireCameraStream;
    permissionModal.classList.add('open');
  }

  async function sampleCameraFrame() {
    if (!camStream || !webcamVideo || webcamVideo.readyState < 2) return;
    try {
      const ctx = frameCanvas.getContext('2d');
      ctx.drawImage(webcamVideo, 0, 0, frameCanvas.width, frameCanvas.height);
      const dataUrl = frameCanvas.toDataURL('image/jpeg', 0.68);
      const res = await fetch('/api/emotion/face', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ image: dataUrl }),
      });
      if (!res.ok) return;
      const faceData = await res.json();
      latestFaceEmotion = faceData;
      if (faceData.active) {
        faceChipVal.textContent = faceData.face_detected ? faceData.emotion : `${faceData.emotion} (no face)`;
        faceChipConf.textContent = `${Math.round((faceData.confidence || 0) * 100)}%`;
        updateLiveFusionPreview();
      }
    } catch (_) {}
  }

  function stopCamera() {
    if (camIntervalId) {
      clearInterval(camIntervalId);
      camIntervalId = null;
    }
    if (camStream) {
      camStream.getTracks().forEach((t) => t.stop());
      camStream = null;
    }
    if (webcamVideo) webcamVideo.srcObject = null;
    cameraPreviewBox?.classList.remove('active');
    camToggleBtn?.classList.remove('cam-active');
    camToggleBtn?.setAttribute('aria-pressed', 'false');
    latestFaceEmotion = null;
    if (faceChipVal) faceChipVal.textContent = 'Camera off';
    if (faceChipConf) faceChipConf.textContent = 'Off';
    updatePrivacyStatusUI();
  }

  camToggleBtn?.addEventListener('click', () => {
    if (camStream) stopCamera();
    else startCamera();
  });
  closeCamPreviewBtn?.addEventListener('click', stopCamera);

  // ------------------------------------------------------------------
  // Microphone + Web Speech API + MediaRecorder Fallback + Live % Sync
  // ------------------------------------------------------------------
  function estimatePitchAndZcr(timeDomainFloat, sampleRate) {
    let rms = 0;
    let zeroCrossings = 0;
    for (let i = 0; i < timeDomainFloat.length; i++) {
      const v = timeDomainFloat[i];
      rms += v * v;
      if (i > 0 && ((v >= 0 && timeDomainFloat[i - 1] < 0) || (v < 0 && timeDomainFloat[i - 1] >= 0))) {
        zeroCrossings++;
      }
    }
    rms = Math.sqrt(rms / timeDomainFloat.length);
    const zcr = zeroCrossings / timeDomainFloat.length;
    if (rms < 0.012) return { rms, pitch: 0, zcr };

    const minLag = Math.floor(sampleRate / 360);
    const maxLag = Math.min(Math.floor(sampleRate / 75), Math.floor(timeDomainFloat.length / 2));
    let bestLag = 0;
    let bestCorr = 0;
    for (let lag = minLag; lag < maxLag; lag++) {
      let corr = 0;
      for (let i = 0; i < timeDomainFloat.length - lag; i++) {
        corr += timeDomainFloat[i] * timeDomainFloat[i + lag];
      }
      if (corr > bestCorr) {
        bestCorr = corr;
        bestLag = lag;
      }
    }
    const pitch = bestLag > 0 ? sampleRate / bestLag : 155;
    return { rms, pitch, zcr };
  }

  async function syncVoiceWithBackend(audioB64 = null, transcribe = false) {
    if (!capturedVoiceStats && !audioB64) return null;
    try {
      const res = await fetch('/api/emotion/voice', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          audio_features: capturedVoiceStats,
          audio_base64: audioB64,
          transcribe,
        }),
      });
      if (!res.ok) return null;
      const voiceData = await res.json();
      latestVoiceResult = voiceData;
      if (voiceData.active) {
        const pct = Math.round((voiceData.confidence || 0) * 100);
        if (liveVoiceToneText) liveVoiceToneText.textContent = `${voiceData.tone_label} · ${pct}%`;
        if (voiceChipVal) voiceChipVal.textContent = `${voiceData.tone_label} (${voiceData.emotion})`;
        if (voiceChipConf) voiceChipConf.textContent = `${pct}%`;
        if (voiceData.transcript && messageInput && !messageInput.value.trim()) {
          messageInput.value = voiceData.transcript;
          autoResizeTextarea();
          scheduleTextPreview();
        }
        updateLiveFusionPreview();
      }
      return voiceData;
    } catch (_) {
      return null;
    }
  }

  function drawWaveform() {
    if (!isRecording || !analyserNode || !waveformCanvas) return;
    const ctx = waveformCanvas.getContext('2d');
    const bufLen = analyserNode.fftSize;
    const dataArr = new Float32Array(bufLen);
    analyserNode.getFloatTimeDomainData(dataArr);

    const { rms, pitch, zcr } = estimatePitchAndZcr(dataArr, audioContext.sampleRate);
    if (rms > 0.01) {
      voiceEnergySamples.push(rms);
      if (pitch > 65 && pitch < 380) voicePitchSamples.push(pitch);
    }

    const avgEnergy = voiceEnergySamples.length
      ? voiceEnergySamples.reduce((a, b) => a + b, 0) / voiceEnergySamples.length
      : rms;
    const avgPitch = voicePitchSamples.length
      ? voicePitchSamples.reduce((a, b) => a + b, 0) / voicePitchSamples.length
      : 155;

    let liveTone = 'calm';
    let liveEmo = 'Neutral';
    let liveConf = 0.70;
    if (avgEnergy < 0.032 || (avgPitch < 125 && avgEnergy < 0.055)) {
      liveTone = 'low';
      liveEmo = 'Sadness';
      liveConf = 0.68;
    } else if (avgEnergy > 0.115 || avgPitch > 210 || zcr > 0.14) {
      liveTone = 'agitated';
      liveEmo = avgPitch >= 215 ? 'Fear' : 'Anger';
      liveConf = 0.68;
    }

    capturedVoiceStats = {
      active: true,
      energy: Number(avgEnergy.toFixed(4)),
      pitch_hz: Number(avgPitch.toFixed(1)),
      zcr: Number(zcr.toFixed(4)),
    };

    const pct = Math.round(liveConf * 100);
    if (liveVoiceToneText) liveVoiceToneText.textContent = `${liveTone} · ${pct}%`;
    if (voiceChipVal) voiceChipVal.textContent = `${liveTone} (${liveEmo})`;
    if (voiceChipConf) voiceChipConf.textContent = `${pct}%`;

    const now = Date.now();
    if (now - lastVoiceSyncAt > 1100) {
      lastVoiceSyncAt = now;
      syncVoiceWithBackend(null, false);
    }

    // Draw smooth bars
    ctx.clearRect(0, 0, waveformCanvas.width, waveformCanvas.height);
    const barCount = 24;
    const step = Math.floor(bufLen / barCount);
    const w = waveformCanvas.width / barCount;
    for (let i = 0; i < barCount; i++) {
      let sum = 0;
      for (let j = 0; j < step; j++) sum += Math.abs(dataArr[i * step + j]);
      const amp = Math.min(1, (sum / step) * 8.0);
      const barH = Math.max(4, amp * (waveformCanvas.height - 4));
      const y = (waveformCanvas.height - barH) / 2;
      ctx.fillStyle = i % 2 === 0 ? '#6C63FF' : '#5EEAD4';
      ctx.beginPath();
      if (ctx.roundRect) ctx.roundRect(i * w + 1, y, Math.max(3, w - 3), barH, 3);
      else ctx.rect(i * w + 1, y, Math.max(3, w - 3), barH);
      ctx.fill();
    }

    waveAnimId = requestAnimationFrame(drawWaveform);
  }

  function startWebSpeech(baseTextSnapshot) {
    const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRec) {
      if (liveTranscriptHint) {
        liveTranscriptHint.textContent = 'Voice tone live — backend transcription runs when you stop.';
      }
      return;
    }

    let committedBase = baseTextSnapshot;
    const rec = new SpeechRec();
    rec.continuous = true;
    rec.interimResults = true;
    rec.lang = 'en-US';

    rec.onresult = (event) => {
      let finalSeg = '';
      let interimSeg = '';
      for (let i = 0; i < event.results.length; i++) {
        const txt = event.results[i][0].transcript;
        if (event.results[i].isFinal) finalSeg += txt + ' ';
        else interimSeg += txt;
      }
      const combined = [committedBase, finalSeg.trim(), interimSeg.trim()].filter(Boolean).join(' ');
      messageInput.value = combined;
      autoResizeTextarea();
      scheduleTextPreview();
      if (liveTranscriptHint) {
        liveTranscriptHint.textContent = interimSeg ? `"${interimSeg}"` : 'Listening — speak naturally...';
      }
    };

    rec.onerror = (evt) => {
      if (liveTranscriptHint) {
        liveTranscriptHint.textContent = evt.error === 'not-allowed'
          ? 'Speech permission blocked — check browser mic permissions.'
          : 'Prosody active — audio will be analyzed when you stop.';
      }
    };

    rec.onend = () => {
      // Keep listening seamlessly across pauses while mic is toggled on
      if (isRecording && speechRecognition === rec) {
        committedBase = messageInput.value.trim();
        try { rec.start(); } catch (_) {}
      }
    };

    speechRecognition = rec;
    try {
      rec.start();
    } catch (_) {}
  }

  async function startMic() {
    voiceEnergySamples = [];
    voicePitchSamples = [];
    recordedChunks = [];
    capturedAudioBase64 = null;
    capturedVoiceStats = { active: true, energy: 0.06, pitch_hz: 155, zcr: 0.05 };
    lastVoiceSyncAt = 0;

    // Show immediate active UI state
    isRecording = true;
    micBtn?.classList.add('recording');
    micBtn?.setAttribute('aria-pressed', 'true');
    voiceBanner?.classList.add('active');
    if (voiceBannerHeading) voiceBannerHeading.textContent = 'Listening...';
    if (liveVoiceToneText) liveVoiceToneText.textContent = 'calm · 70%';
    if (liveTranscriptHint) liveTranscriptHint.textContent = 'Requesting microphone access...';
    if (voiceChipVal) voiceChipVal.textContent = 'Listening...';
    if (voiceChipConf) voiceChipConf.textContent = '70%';
    updatePrivacyStatusUI();

    // Start Web Speech inside user gesture path
    startWebSpeech(messageInput?.value.trim() || '');

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      if (voiceBannerHeading) voiceBannerHeading.textContent = 'Mic Notice';
      if (liveTranscriptHint) {
        liveTranscriptHint.textContent = 'Microphone API unavailable in this browser context. Type or use Demo Multimodal.';
      }
      if (voiceChipVal) voiceChipVal.textContent = 'Unavailable';
      if (voiceChipConf) voiceChipConf.textContent = '0%';
      isRecording = false;
      micBtn?.classList.remove('recording');
      micBtn?.setAttribute('aria-pressed', 'false');
      updatePrivacyStatusUI();
      return;
    }

    try {
      micStream = await navigator.mediaDevices.getUserMedia({ audio: true, video: false });
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      if (AudioCtx) {
        audioContext = new AudioCtx();
        if (audioContext.state === 'suspended') {
          await audioContext.resume();
        }
        const src = audioContext.createMediaStreamSource(micStream);
        analyserNode = audioContext.createAnalyser();
        analyserNode.fftSize = 512;
        src.connect(analyserNode);
        drawWaveform();
      }

      // Parallel MediaRecorder fallback for backend transcription + accurate audio stats
      if (typeof window.MediaRecorder !== 'undefined') {
        try {
          mediaRecorder = new MediaRecorder(micStream);
          mediaRecorder.ondataavailable = (e) => {
            if (e.data && e.data.size > 0) recordedChunks.push(e.data);
          };
          mediaRecorder.start(250);
        } catch (_) {
          mediaRecorder = null;
        }
      }
      if (liveTranscriptHint && liveTranscriptHint.textContent === 'Requesting microphone access...') {
        liveTranscriptHint.textContent = 'Listening — speak naturally, tap mic again to stop.';
      }
    } catch (err) {
      const denied = err && (err.name === 'NotAllowedError' || err.name === 'PermissionDeniedError');
      if (voiceBannerHeading) voiceBannerHeading.textContent = 'Mic Notice';
      if (voiceChipVal) voiceChipVal.textContent = denied ? 'Mic denied' : 'No mic detected';
      if (voiceChipConf) voiceChipConf.textContent = '0%';
      if (liveVoiceToneText) liveVoiceToneText.textContent = denied ? 'Blocked' : 'Unavailable';
      if (liveTranscriptHint) {
        liveTranscriptHint.textContent = denied
          ? 'Browser blocked microphone access. Allow mic in the address bar or use Demo Multimodal.'
          : 'No microphone hardware found. You can type or enable Demo Multimodal.';
      }
      isRecording = false;
      micBtn?.classList.remove('recording');
      micBtn?.setAttribute('aria-pressed', 'false');
      if (speechRecognition) {
        try { speechRecognition.stop(); } catch (_) {}
        speechRecognition = null;
      }
      updatePrivacyStatusUI();
    }
  }

  function finalizeRecorderAndSync(clearStats) {
    if (!mediaRecorder || mediaRecorder.state === 'inactive') {
      if (!clearStats && capturedVoiceStats) {
        return syncVoiceWithBackend(null, false);
      }
      return Promise.resolve();
    }
    return new Promise((resolve) => {
      const rec = mediaRecorder;
      mediaRecorder = null;
      const timer = setTimeout(() => resolve(), 900);
      rec.onstop = () => {
        clearTimeout(timer);
        if (!recordedChunks.length || clearStats) {
          if (!clearStats && capturedVoiceStats) {
            syncVoiceWithBackend(null, false).finally(resolve);
          } else {
            resolve();
          }
          return;
        }
        const blob = new Blob(recordedChunks, { type: rec.mimeType || 'audio/webm' });
        const reader = new FileReader();
        reader.onloadend = async () => {
          capturedAudioBase64 = typeof reader.result === 'string' ? reader.result : null;
          const needTranscript = !(messageInput && messageInput.value.trim());
          await syncVoiceWithBackend(capturedAudioBase64, needTranscript);
          resolve();
        };
        reader.onerror = () => resolve();
        reader.readAsDataURL(blob);
      };
      try {
        rec.stop();
      } catch (_) {
        clearTimeout(timer);
        resolve();
      }
    });
  }

  async function stopMic(clearStats = false) {
    isRecording = false;
    if (waveAnimId) {
      cancelAnimationFrame(waveAnimId);
      waveAnimId = null;
    }
    if (speechRecognition) {
      const rec = speechRecognition;
      speechRecognition = null;
      try { rec.stop(); } catch (_) {}
    }

    micBtn?.classList.remove('recording');
    micBtn?.setAttribute('aria-pressed', 'false');
    voiceBanner?.classList.remove('active');

    await finalizeRecorderAndSync(clearStats);

    if (micStream) {
      micStream.getTracks().forEach((t) => t.stop());
      micStream = null;
    }
    if (audioContext) {
      try { audioContext.close(); } catch (_) {}
      audioContext = null;
      analyserNode = null;
    }

    if (clearStats) {
      capturedVoiceStats = null;
      capturedAudioBase64 = null;
      latestVoiceResult = null;
      if (voiceChipVal) voiceChipVal.textContent = 'Mic off';
      if (voiceChipConf) voiceChipConf.textContent = 'Off';
    }
    updatePrivacyStatusUI();
  }

  closeVoiceBannerBtn?.addEventListener('click', () => {
    if (isRecording) stopMic(false);
    else voiceBanner?.classList.remove('active');
  });

  // Supports both click-to-toggle and push-and-hold (>450ms)
  micBtn?.addEventListener('pointerdown', () => {
    micPointerDownAt = Date.now();
  });
  micBtn?.addEventListener('pointerup', () => {
    if (isRecording && micPointerDownAt && Date.now() - micPointerDownAt > 450) {
      stopMic(false);
    }
  });
  micBtn?.addEventListener('click', () => {
    if (micPointerDownAt && Date.now() - micPointerDownAt > 450) {
      micPointerDownAt = 0;
      return;
    }
    if (isRecording) stopMic(false);
    else startMic();
  });

  privacyStopAllBtn?.addEventListener('click', () => {
    stopCamera();
    stopMic(true);
  });

  // ------------------------------------------------------------------
  // Chat Send & Session Loading
  // ------------------------------------------------------------------
  async function sendMessage(textOverride = null) {
    if (isRecording) {
      await stopMic(false);
    }

    const rawText = textOverride !== null ? textOverride : (messageInput?.value || '');
    const clean = rawText.trim();
    const hasVoicePayload = Boolean(capturedAudioBase64 || (capturedVoiceStats && capturedVoiceStats.active));
    if (!clean && !hasVoicePayload) return;

    const optimisticUserLabel = clean || '🎤 Voice message';
    appendMessage('user', optimisticUserLabel);
    if (messageInput && textOverride === null) {
      messageInput.value = '';
      autoResizeTextarea();
    }
    sendBtn.disabled = true;
    typingIndicator?.classList.add('visible');

    const payload = {
      text: clean,
      session_id: currentSessionId,
      audio_features: capturedVoiceStats,
      audio_base64: capturedAudioBase64,
      face_emotion: latestFaceEmotion && latestFaceEmotion.active ? latestFaceEmotion : null,
      simulate_multimodal: Boolean(simulateChk?.checked),
    };

    try {
      const res = await fetch('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      typingIndicator?.classList.remove('visible');

      if (!res.ok) {
        appendMessage('assistant', data.error || 'Something went wrong. Please try again.', { strategy: 'Others', tone: 'gentle' });
        return;
      }

      if (data.session_id) {
        currentSessionId = data.session_id;
        const url = new URL(window.location.href);
        url.searchParams.set('session', currentSessionId);
        window.history.replaceState({}, '', url.toString());
      }

      appendMessage('assistant', data.reply, data);
      updateEmotionPanel(data);
      capturedVoiceStats = null;
      capturedAudioBase64 = null;
    } catch (_) {
      typingIndicator?.classList.remove('visible');
      appendMessage('assistant', 'I could not reach the server right now. Please make sure the Flask backend is running.', {
        strategy: 'Information',
        tone: 'calm',
      });
    } finally {
      sendBtn.disabled = false;
      messageInput?.focus();
    }
  }

  async function loadExistingSession(sessionId) {
    if (!sessionId) return;
    try {
      const res = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}`);
      if (!res.ok) return;
      const data = await res.json();
      const msgs = data.messages || [];
      if (!msgs.length) return;
      if (welcomeCard) welcomeCard.style.display = 'none';
      msgs.forEach((m) => appendMessage(m.role, m.content, m));
      const lastBot = [...msgs].reverse().find((m) => m.role === 'assistant');
      if (lastBot) updateEmotionPanel(lastBot);
    } catch (_) {}
  }

  chatForm?.addEventListener('submit', (e) => {
    e.preventDefault();
    sendMessage();
  });

  messageInput?.addEventListener('input', () => {
    autoResizeTextarea();
    scheduleTextPreview();
  });

  messageInput?.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      sendMessage();
    }
  });

  document.querySelectorAll('.prompt-chip').forEach((btn) => {
    btn.addEventListener('click', () => {
      const prompt = btn.getAttribute('data-prompt') || '';
      sendMessage(prompt);
    });
  });

  newSessionBtn?.addEventListener('click', () => {
    currentSessionId = null;
    latestTextResult = null;
    const url = new URL(window.location.href);
    url.searchParams.delete('session');
    window.history.replaceState({}, '', url.toString());
    chatMessages.innerHTML = '';
    if (welcomeCard) {
      welcomeCard.style.display = 'block';
      chatMessages.appendChild(welcomeCard);
    }
    setEmotionAura('Neutral');
    if (panelEmotionLabel) panelEmotionLabel.textContent = 'Neutral';
    if (panelEmotionEmoji) panelEmotionEmoji.textContent = EMOTION_META.Neutral.emoji;
    if (panelConfidencePct) panelConfidencePct.textContent = '50%';
    if (confidenceBarFill) confidenceBarFill.style.width = '50%';
    if (panelStrategyChip) panelStrategyChip.textContent = 'Strategy: Waiting';
    if (panelToneChip) panelToneChip.textContent = 'Tone: warm';
    if (textChipVal) textChipVal.textContent = 'Ready';
    if (textChipConf) textChipConf.textContent = '0%';
  });

  if (currentSessionId) {
    loadExistingSession(currentSessionId);
  }
  updatePrivacyStatusUI();
})();
