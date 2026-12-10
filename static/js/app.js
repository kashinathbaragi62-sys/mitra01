/* Shared Mitra client utilities: theme, auth modal, emotion aura, escaping */
(function () {
  const EMOTION_META = {
    Anger: { emoji: '😠', slug: 'anger', color: '#F43F5E' },
    Sadness: { emoji: '😢', slug: 'sadness', color: '#60A5FA' },
    Disgust: { emoji: '🤢', slug: 'disgust', color: '#34D399' },
    Depression: { emoji: '😔', slug: 'depression', color: '#6366F1' },
    Fear: { emoji: '😨', slug: 'fear', color: '#2DD4BF' },
    Neutral: { emoji: '😌', slug: 'neutral', color: '#A78BFA' },
    Joy: { emoji: '😊', slug: 'joy', color: '#FBBF24' },
  };

  function escapeHtml(str) {
    const div = document.createElement('div');
    div.textContent = str == null ? '' : String(str);
    return div.innerHTML;
  }

  function setEmotionAura(emotion) {
    const meta = EMOTION_META[emotion] || EMOTION_META.Neutral;
    document.body.setAttribute('data-emotion', meta.slug);
    return meta;
  }

  // Theme Toggle
  const themeBtn = document.getElementById('themeToggleBtn');
  const sunIcon = document.getElementById('themeIconSun');
  const moonIcon = document.getElementById('themeIconMoon');

  function applyTheme(theme) {
    if (theme === 'dark') {
      document.documentElement.setAttribute('data-theme', 'dark');
      if (sunIcon) sunIcon.style.display = 'none';
      if (moonIcon) moonIcon.style.display = 'block';
    } else {
      document.documentElement.removeAttribute('data-theme');
      if (sunIcon) sunIcon.style.display = 'block';
      if (moonIcon) moonIcon.style.display = 'none';
    }
    localStorage.setItem('mitra_theme', theme);
    window.dispatchEvent(new CustomEvent('mitra:theme-changed', { detail: { theme } }));
  }

  const savedTheme = localStorage.getItem('mitra_theme') || 'light';
  applyTheme(savedTheme);

  if (themeBtn) {
    themeBtn.addEventListener('click', () => {
      const current = document.documentElement.getAttribute('data-theme') === 'dark' ? 'dark' : 'light';
      applyTheme(current === 'dark' ? 'light' : 'dark');
    });
  }

  // Mobile Menu
  const mobileMenuBtn = document.getElementById('mobileMenuBtn');
  const navLinks = document.getElementById('navLinks');
  if (mobileMenuBtn && navLinks) {
    mobileMenuBtn.addEventListener('click', () => {
      navLinks.classList.toggle('open');
    });
  }

  // Auth Modal & User State
  const authModal = document.getElementById('authModal');
  const authTriggerBtn = document.getElementById('authTriggerBtn');
  const closeAuthModalBtn = document.getElementById('closeAuthModalBtn');
  const authUserLabel = document.getElementById('authUserLabel');
  const tabLoginBtn = document.getElementById('tabLoginBtn');
  const tabSignupBtn = document.getElementById('tabSignupBtn');
  const nameFieldWrap = document.getElementById('nameFieldWrap');
  const authForm = document.getElementById('authForm');
  const authSubmitBtn = document.getElementById('authSubmitBtn');
  const authError = document.getElementById('authError');
  const continueGuestBtn = document.getElementById('continueGuestBtn');
  const signedInPanel = document.getElementById('signedInPanel');
  const authFormsPanel = document.getElementById('authFormsPanel');
  const signedInName = document.getElementById('signedInName');
  const signedInEmail = document.getElementById('signedInEmail');
  const logoutBtn = document.getElementById('logoutBtn');

  let authMode = 'login';
  let currentUser = { user_id: 'guest', name: 'Guest', is_guest: true };

  function renderUserUI(user) {
    currentUser = user || { user_id: 'guest', name: 'Guest', is_guest: true };
    if (authUserLabel) {
      authUserLabel.textContent = currentUser.is_guest ? 'Guest Mode' : currentUser.name;
    }
    if (signedInPanel && authFormsPanel) {
      if (currentUser.is_guest) {
        signedInPanel.style.display = 'none';
        authFormsPanel.style.display = 'block';
      } else {
        signedInPanel.style.display = 'block';
        authFormsPanel.style.display = 'none';
        if (signedInName) signedInName.textContent = currentUser.name || '';
        if (signedInEmail) signedInEmail.textContent = currentUser.email || '';
      }
    }
  }

  async function refreshAuthUser() {
    try {
      const res = await fetch('/api/auth/me');
      if (res.ok) {
        const data = await res.json();
        renderUserUI(data.user);
      }
    } catch (_) {
      // keep guest fallback
    }
  }

  function setAuthMode(mode) {
    authMode = mode;
    if (authError) authError.textContent = '';
    if (mode === 'signup') {
      tabSignupBtn?.classList.add('active');
      tabLoginBtn?.classList.remove('active');
      if (nameFieldWrap) nameFieldWrap.style.display = 'flex';
      if (authSubmitBtn) authSubmitBtn.textContent = 'Create account';
    } else {
      tabLoginBtn?.classList.add('active');
      tabSignupBtn?.classList.remove('active');
      if (nameFieldWrap) nameFieldWrap.style.display = 'none';
      if (authSubmitBtn) authSubmitBtn.textContent = 'Sign in';
    }
  }

  function openAuthModal() {
    if (authModal) authModal.classList.add('open');
  }
  function closeAuthModal() {
    if (authModal) authModal.classList.remove('open');
  }

  authTriggerBtn?.addEventListener('click', openAuthModal);
  closeAuthModalBtn?.addEventListener('click', closeAuthModal);
  authModal?.addEventListener('click', (e) => {
    if (e.target === authModal) closeAuthModal();
  });
  tabLoginBtn?.addEventListener('click', () => setAuthMode('login'));
  tabSignupBtn?.addEventListener('click', () => setAuthMode('signup'));

  authForm?.addEventListener('submit', async (e) => {
    e.preventDefault();
    if (authError) authError.textContent = '';
    const email = document.getElementById('authEmail')?.value.trim() || '';
    const password = document.getElementById('authPassword')?.value || '';
    const name = document.getElementById('authName')?.value.trim() || '';

    const endpoint = authMode === 'signup' ? '/api/auth/register' : '/api/auth/login';
    try {
      const res = await fetch(endpoint, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ name, email, password }),
      });
      const data = await res.json();
      if (!res.ok) {
        if (authError) authError.textContent = data.error || 'Authentication failed.';
        return;
      }
      renderUserUI(data.user);
      closeAuthModal();
      window.dispatchEvent(new CustomEvent('mitra:auth-changed', { detail: { user: data.user } }));
    } catch (_) {
      if (authError) authError.textContent = 'Network error. Please try again.';
    }
  });

  async function switchToGuest() {
    try {
      const res = await fetch('/api/auth/guest', { method: 'POST' });
      const data = await res.json();
      renderUserUI(data.user);
      closeAuthModal();
      window.dispatchEvent(new CustomEvent('mitra:auth-changed', { detail: { user: data.user } }));
    } catch (_) {
      closeAuthModal();
    }
  }

  continueGuestBtn?.addEventListener('click', switchToGuest);
  logoutBtn?.addEventListener('click', switchToGuest);

  refreshAuthUser();

  window.MitraApp = {
    EMOTION_META,
    escapeHtml,
    setEmotionAura,
    getUser: () => currentUser,
  };
})();
