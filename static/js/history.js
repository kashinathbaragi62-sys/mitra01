/* Mitra Mood History Controller: Chart.js visualizations + Canvas fallback + past sessions list */
(function () {
  const { EMOTION_META, escapeHtml } = window.MitraApp;

  const statTotalCheckins = document.getElementById('statTotalCheckins');
  const statTopEmotion = document.getElementById('statTopEmotion');
  const statTopStrategy = document.getElementById('statTopStrategy');
  const sessionsList = document.getElementById('sessionsList');
  const sessionsCountBadge = document.getElementById('sessionsCountBadge');
  const timelineCanvas = document.getElementById('moodTimelineChart');
  const mixCanvas = document.getElementById('emotionMixChart');

  let timelineChart = null;
  let mixChart = null;

  function formatShortDate(iso) {
    try {
      const d = new Date(iso);
      return d.toLocaleDateString(undefined, { month: 'short', day: 'numeric' }) +
        ' ' + d.toLocaleTimeString(undefined, { hour: '2-digit', minute: '2-digit' });
    } catch (_) {
      return iso || '';
    }
  }

  function renderFallbackCanvasLine(canvas, labels, values, colors) {
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    const parent = canvas.parentElement;
    canvas.width = parent ? parent.clientWidth : 520;
    canvas.height = 260;
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    if (!values.length) {
      ctx.fillStyle = '#76739C';
      ctx.font = '14px Inter, sans-serif';
      ctx.fillText('No mood check-ins yet.', 24, h / 2);
      return;
    }

    const pad = 36;
    const stepX = values.length > 1 ? (w - pad * 2) / (values.length - 1) : 0;
    ctx.strokeStyle = '#6C63FF';
    ctx.lineWidth = 3;
    ctx.beginPath();
    values.forEach((v, i) => {
      const x = pad + i * stepX;
      const y = h - pad - (v / 100) * (h - pad * 2);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();

    values.forEach((v, i) => {
      const x = pad + i * stepX;
      const y = h - pad - (v / 100) * (h - pad * 2);
      ctx.fillStyle = colors[i] || '#6C63FF';
      ctx.beginPath();
      ctx.arc(x, y, 5, 0, Math.PI * 2);
      ctx.fill();
    });
  }

  function renderCharts(data) {
    const timeline = data.timeline || [];
    const counts = data.emotion_counts || {};
    const isDark = document.documentElement.getAttribute('data-theme') === 'dark';
    const textColor = isDark ? '#C5C2E6' : '#4C4973';
    const gridColor = isDark ? 'rgba(167,139,250,0.12)' : 'rgba(108,99,255,0.10)';

    const labels = timeline.map((e) => formatShortDate(e.created_at));
    const confValues = timeline.map((e) => Math.round((e.confidence || 0.5) * 100));
    const pointColors = timeline.map((e) => (EMOTION_META[e.emotion] || EMOTION_META.Neutral).color);

    if (typeof window.Chart === 'undefined') {
      renderFallbackCanvasLine(timelineCanvas, labels, confValues, pointColors);
      return;
    }

    if (timelineChart) timelineChart.destroy();
    if (mixChart) mixChart.destroy();

    if (timelineCanvas) {
      timelineChart = new window.Chart(timelineCanvas, {
        type: 'line',
        data: {
          labels,
          datasets: [{
            label: 'Confidence %',
            data: confValues,
            borderColor: '#6C63FF',
            backgroundColor: 'rgba(108, 99, 255, 0.16)',
            fill: true,
            tension: 0.36,
            pointRadius: 6,
            pointBackgroundColor: pointColors,
            pointBorderColor: '#FFFFFF',
            pointBorderWidth: 2,
          }],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: {
            legend: { display: false },
            tooltip: {
              callbacks: {
                label: (ctx) => {
                  const row = timeline[ctx.dataIndex];
                  return `${row ? row.emotion : 'Emotion'}: ${ctx.parsed.y}% (${row?.strategy || ''})`;
                },
              },
            },
          },
          scales: {
            x: { ticks: { color: textColor, maxTicksLimit: 6 }, grid: { color: gridColor } },
            y: { min: 0, max: 100, ticks: { color: textColor }, grid: { color: gridColor } },
          },
        },
      });
    }

    const mixLabels = Object.keys(counts);
    const mixValues = Object.values(counts);
    const mixColors = mixLabels.map((emo) => (EMOTION_META[emo] || EMOTION_META.Neutral).color);

    if (mixCanvas) {
      mixChart = new window.Chart(mixCanvas, {
        type: 'doughnut',
        data: {
          labels: mixLabels.length ? mixLabels : ['No data'],
          datasets: [{
            data: mixValues.length ? mixValues : [1],
            backgroundColor: mixColors.length ? mixColors : ['#A78BFA'],
            borderWidth: 0,
          }],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          cutout: '64%',
          plugins: {
            legend: { position: 'bottom', labels: { color: textColor, padding: 14 } },
          },
        },
      });
    }
  }

  function renderSessions(sessions) {
    if (!sessionsList) return;
    if (sessionsCountBadge) {
      sessionsCountBadge.textContent = `${sessions.length} session${sessions.length === 1 ? '' : 's'}`;
    }
    if (!sessions.length) {
      sessionsList.innerHTML = `<p style="color:var(--text-muted);">No sessions recorded yet. Start a conversation to see your history here.</p>`;
      return;
    }

    sessionsList.innerHTML = sessions.map((s) => {
      const meta = EMOTION_META[s.dominant_emotion] || EMOTION_META.Neutral;
      const strats = (s.strategies_used || []).slice(0, 3).map((st) => `<span class="strategy-badge">${escapeHtml(st)}</span>`).join('');
      return `
        <article class="session-item">
          <div>
            <div style="display:flex; align-items:center; gap:10px; flex-wrap:wrap;">
              <span style="font-size:1.2rem;" aria-hidden="true">${meta.emoji}</span>
              <strong>${escapeHtml(s.title || 'Reflection Session')}</strong>
              <span class="mod-badge">${escapeHtml(s.dominant_emotion || 'Neutral')}</span>
            </div>
            <div style="font-size:0.82rem; color:var(--text-muted); margin-top:4px;">
              ${escapeHtml(formatShortDate(s.updated_at || s.created_at))} • ${Number(s.message_count || 0)} messages
            </div>
            <div style="display:flex; gap:6px; flex-wrap:wrap; margin-top:8px;">${strats}</div>
          </div>
          <div style="display:flex; gap:8px; align-items:center;">
            <a href="/chat?session=${encodeURIComponent(s.session_id)}" class="btn btn-soft btn-sm">Open</a>
            <button type="button" class="btn btn-soft btn-sm delete-ses-btn" data-id="${escapeHtml(s.session_id)}" aria-label="Delete session">Delete</button>
          </div>
        </article>
      `;
    }).join('');

    sessionsList.querySelectorAll('.delete-ses-btn').forEach((btn) => {
      btn.addEventListener('click', async () => {
        const sid = btn.getAttribute('data-id');
        if (!sid) return;
        const res = await fetch(`/api/sessions/${encodeURIComponent(sid)}`, { method: 'DELETE' });
        if (res.ok) loadHistory();
      });
    });
  }

  async function loadHistory() {
    try {
      const res = await fetch('/api/history');
      if (!res.ok) return;
      const data = await res.json();

      if (statTotalCheckins) statTotalCheckins.textContent = String(data.total_checkins || 0);

      const emoEntries = Object.entries(data.emotion_counts || {});
      emoEntries.sort((a, b) => b[1] - a[1]);
      if (statTopEmotion) {
        const topEmo = emoEntries.length ? emoEntries[0][0] : 'Neutral';
        const meta = EMOTION_META[topEmo] || EMOTION_META.Neutral;
        statTopEmotion.textContent = `${meta.emoji} ${topEmo}`;
      }

      const stratEntries = Object.entries(data.strategy_counts || {});
      stratEntries.sort((a, b) => b[1] - a[1]);
      if (statTopStrategy) {
        statTopStrategy.textContent = stratEntries.length ? stratEntries[0][0] : 'Reflection of feelings';
      }

      renderCharts(data);
      renderSessions(data.sessions || []);
    } catch (_) {}
  }

  window.addEventListener('DOMContentLoaded', loadHistory);
  window.addEventListener('mitra:auth-changed', loadHistory);
  window.addEventListener('mitra:theme-changed', loadHistory);
})();
