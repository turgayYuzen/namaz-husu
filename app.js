import { FaceLandmarker, FilesetResolver } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";

const WASM_URL = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm";
const MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";
const STORAGE_KEY = "namaz_husu_v2_prefs";
const THOUGHT_KEY = "namaz_husu_v2_thought";

const CALIB_FRAMES_NEEDED = 45;
const POSTURE_PAUSE_MIN_MS = 800;
const GRACE_AFTER_RETURN_MS = 900;
const REPEAT_ALERT_MS = 4500;
const CLEAR_HOLD_MS = 350;

const $ = (id) => document.getElementById(id);

const els = {
  screenSetup: $("screen-setup"),
  screenActive: $("screen-active"),
  screenSummary: $("screen-summary"),

  modeCards: $("mode-cards"),
  cameraSection: $("camera-section"),
  timerSection: $("timer-section"),
  intervalPills: $("interval-pills"),
  countdownPills: $("countdown-pills"),
  chkJitter: $("chk-jitter"),

  toggleSound: $("toggle-sound"),
  toggleVibrate: $("toggle-vibrate"),
  toggleGlow: $("toggle-glow"),
  toggleTorch: $("toggle-torch"),
  btnTestAlert: $("btn-test-alert"),

  btnTogglePrep: $("btn-toggle-prep"),
  prepBody: $("prep-body"),
  prepChevron: $("prep-chevron"),
  parkedThought: $("parked-thought"),

  zikirPills: $("zikir-pills"),
  zikirCount: $("zikir-count"),
  zikirPhrase: $("zikir-phrase"),
  btnZikirTap: $("btn-zikir-tap"),
  btnZikirReset: $("btn-zikir-reset"),

  btnStart: $("btn-start"),

  video: $("video"),
  procCanvas: $("proc-canvas"),
  dimLayer: $("dim-layer"),
  timerBackdrop: $("timer-backdrop"),
  activeElapsed: $("active-elapsed"),
  timerNextLabel: $("timer-next-label"),

  countdownOverlay: $("countdown-overlay"),
  cdNumber: $("cd-number"),

  btnFinish: $("btn-finish"),
  activeModePill: $("active-mode-pill"),
  btnRecalib: $("btn-recalib"),
  btnBlackout: $("btn-blackout"),
  blackoutOverlay: $("blackout-overlay"),
  blackoutDot: $("blackout-dot"),
  glowOverlay: $("glow-overlay"),

  camErrorCard: $("cam-error-card"),
  camErrorMsg: $("cam-error-msg"),
  btnRetryCam: $("btn-retry-cam"),
  btnFallbackTimer: $("btn-fallback-timer"),

  calibCard: $("calib-card"),
  calibPct: $("calib-pct"),
  calibBar: $("calib-bar"),

  postureBadge: $("posture-badge"),
  distractBanner: $("distract-banner"),

  statusDot: $("status-dot"),
  statusTitle: $("status-title"),
  statusSub: $("status-sub"),
  delayTrack: $("delay-track"),
  delayFill: $("delay-fill"),
  liveClockMini: $("live-clock-mini"),

  metersRow: $("meters-row"),
  meterHeadUp: $("meter-head-up"),
  meterEyeUp: $("meter-eye-up"),
  meterSide: $("meter-side"),

  cameraSliders: $("camera-sliders"),
  rngZoom: $("rng-zoom"),
  rngSens: $("rng-sens"),
  rngDelay: $("rng-delay"),
  rngBright: $("rng-bright"),
  valZoom: $("val-zoom"),
  valSens: $("val-sens"),
  valDelay: $("val-delay"),
  valBright: $("val-bright"),

  sumDuration: $("sum-duration"),
  sumFocus: $("sum-focus"),
  sumAlerts: $("sum-alerts"),
  sumThoughtCard: $("sum-thought-card"),
  sumThoughtText: $("sum-thought-text"),
  btnCopyThought: $("btn-copy-thought"),
  btnClearThought: $("btn-clear-thought"),
  btnRestart: $("btn-restart"),
  btnBackSetup: $("btn-back-setup"),
};

const defaultPrefs = {
  mode: "both", // "camera" | "timer" | "both"
  facing: "user", // "user" | "environment"
  intervalSec: 60,
  jitter: true,
  countdownSec: 5,
  alerts: {
    sound: true,
    vibrate: true,
    glow: false,
    torch: false,
  },
  zoom: 2.0,
  sensitivity: 5,
  delaySec: 2.0,
  brightness: 35,
  zikirPhrase: "Sübhanallah",
};

function loadPrefs() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return structuredClone(defaultPrefs);
    const parsed = JSON.parse(raw);
    return {
      ...defaultPrefs,
      ...parsed,
      alerts: { ...defaultPrefs.alerts, ...(parsed.alerts || {}) },
    };
  } catch {
    return structuredClone(defaultPrefs);
  }
}

let prefs = loadPrefs();
let zikirCounter = 0;

function savePrefs() {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(prefs));
  } catch {
    // Ignore storage errors in private mode
  }
}

// ── RUNTIME STATE ───────────────────────────────────────────────
let audioCtx = null;
let wakeLock = null;
let faceLandmarker = null;
let mediaStream = null;
let videoTrack = null;
let hwZoomCap = null;
let procCtx = null;

let sessionActive = false;
let effectiveMode = "both";
let rafId = null;
let clockInterval = null;
let countdownInterval = null;
let reminderTimeout = null;
let lastVideoTs = 0;

// Tracking & Calibration State
let calibSamples = [];
let baseline = null;
let ema = { headUp: 0, headSide: 0, eyeUp: 0, eyeSide: 0 };
let faceMissingSince = 0;
let faceReturnedAt = 0;
let wasPosturePaused = false;
let inGracePeriod = false;
let distractStartTs = 0;
let clearStartTs = 0;
let isDistracted = false;
let lastAlertTs = 0;
let glowTimeout = null;
let torchBusy = false;
let consecutiveDetectErrors = 0;
let recreatingModel = false;

// Session Metrics
let sessionStartMs = 0;
let lastTickMs = 0;
let monitoredMs = 0;
let focusedMs = 0;
let alertCount = 0;
let nextReminderMs = 0;
let lastBlackoutTap = 0;

// ── AUDIO SYNTHESIZER (Web Audio API) ───────────────────────────
function ensureAudio() {
  const Ctx = window.AudioContext || window.webkitAudioContext;
  if (!Ctx) return null;
  if (!audioCtx) audioCtx = new Ctx();
  if (audioCtx.state === "suspended") {
    audioCtx.resume().catch(() => {});
  }
  return audioCtx;
}

function scheduleTone(ctx, freqStart, freqEnd, durationSec, peakGain, type, delayOffset) {
  const t0 = ctx.currentTime + delayOffset;
  const osc = ctx.createOscillator();
  const gain = ctx.createGain();
  osc.type = type;
  osc.frequency.setValueAtTime(freqStart, t0);
  if (freqEnd !== freqStart) {
    osc.frequency.exponentialRampToValueAtTime(Math.max(40, freqEnd), t0 + durationSec);
  }
  gain.gain.setValueAtTime(0.0001, t0);
  gain.gain.linearRampToValueAtTime(peakGain, t0 + 0.025);
  gain.gain.exponentialRampToValueAtTime(0.0001, t0 + durationSec);
  osc.connect(gain);
  gain.connect(ctx.destination);
  osc.start(t0);
  osc.stop(t0 + durationSec + 0.02);
}

function playTone(freqStart, freqEnd, durationSec, peakGain, type = "sine", delayOffset = 0) {
  const ctx = ensureAudio();
  if (!ctx) return;
  if (ctx.state === "suspended") {
    ctx
      .resume()
      .then(() => {
        scheduleTone(ctx, freqStart, freqEnd, durationSec, peakGain, type, delayOffset);
      })
      .catch(() => {});
  } else {
    scheduleTone(ctx, freqStart, freqEnd, durationSec, peakGain, type, delayOffset);
  }
}

function playGentleAlert() {
  // Warm, non-startling wooden/chime pulse tuned for phone speakers at 1.5-2.5m
  playTone(440, 392, 0.24, 0.42, "sine", 0);
  playTone(660, 587, 0.18, 0.14, "triangle", 0);
}

function playCalibDone() {
  // Two soft ascending notes confirming calibration without looking at screen
  playTone(330, 330, 0.14, 0.28, "sine", 0);
  playTone(440, 440, 0.16, 0.28, "sine", 0.16);
}

function playTimerAnchor() {
  // Ultra-soft single low chime for camera-free autopilot breaker
  playTone(330, 294, 0.20, 0.30, "sine", 0);
}

function playTick() {
  playTone(300, 280, 0.07, 0.09, "sine", 0);
}

// ── HAPTIC & VISUAL ALERTS ──────────────────────────────────────
function triggerGlow() {
  els.glowOverlay.classList.add("active");
  if (glowTimeout) clearTimeout(glowTimeout);
  glowTimeout = setTimeout(() => {
    els.glowOverlay.classList.remove("active");
  }, 550);
}

async function triggerTorchPulse() {
  if (!videoTrack || prefs.facing !== "environment" || torchBusy) return;
  torchBusy = true;
  try {
    await videoTrack.applyConstraints({ advanced: [{ torch: true }] });
    setTimeout(async () => {
      try {
        await videoTrack?.applyConstraints({ advanced: [{ torch: false }] });
      } catch {}
      torchBusy = false;
    }, 220);
  } catch {
    torchBusy = false;
  }
}

function fireGentleReminder(kind = "distract") {
  if (prefs.alerts.sound) {
    if (kind === "timer") playTimerAnchor();
    else playGentleAlert();
  }
  if (prefs.alerts.vibrate && navigator.vibrate) {
    navigator.vibrate(kind === "timer" ? [60] : [70, 50, 70]);
  }
  if (prefs.alerts.glow) {
    triggerGlow();
  }
  if (prefs.alerts.torch && effectiveMode !== "timer") {
    triggerTorchPulse();
  }
}

// ── WAKE LOCK ───────────────────────────────────────────────────
async function acquireWakeLock() {
  if (!("wakeLock" in navigator)) return;
  try {
    wakeLock = await navigator.wakeLock.request("screen");
  } catch {
    wakeLock = null;
  }
}

function releaseWakeLock() {
  if (wakeLock) {
    wakeLock.release().catch(() => {});
    wakeLock = null;
  }
}

document.addEventListener("visibilitychange", () => {
  if (document.visibilityState === "visible" && sessionActive) {
    acquireWakeLock();
  }
});

// ── SETUP UI BINDINGS ───────────────────────────────────────────
function syncSetupUI() {
  els.modeCards.querySelectorAll(".select-card").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.mode === prefs.mode);
  });

  const usesCam = prefs.mode === "camera" || prefs.mode === "both";
  const usesTimer = prefs.mode === "timer" || prefs.mode === "both";

  els.cameraSection.classList.toggle("hidden", !usesCam);
  els.timerSection.classList.toggle("hidden", !usesTimer);

  els.cameraSection.querySelectorAll(".seg-card").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.facing === prefs.facing);
  });

  els.intervalPills.querySelectorAll(".pill").forEach((btn) => {
    btn.classList.toggle("active", Number(btn.dataset.interval) === prefs.intervalSec);
  });

  els.countdownPills.querySelectorAll(".pill").forEach((btn) => {
    btn.classList.toggle("active", Number(btn.dataset.cd) === prefs.countdownSec);
  });

  els.chkJitter.checked = prefs.jitter;

  els.toggleSound.classList.toggle("active", prefs.alerts.sound);
  els.toggleVibrate.classList.toggle("active", prefs.alerts.vibrate);
  els.toggleGlow.classList.toggle("active", prefs.alerts.glow);
  els.toggleTorch.classList.toggle("active", prefs.alerts.torch);

  const showTorch = usesCam && prefs.facing === "environment";
  els.toggleTorch.classList.toggle("hidden", !showTorch);

  els.zikirPills.querySelectorAll(".zikir-pill").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.zikir === prefs.zikirPhrase);
  });
  els.zikirPhrase.textContent = prefs.zikirPhrase;
  els.zikirCount.textContent = String(zikirCounter);

  els.rngZoom.value = String(prefs.zoom);
  els.rngSens.value = String(prefs.sensitivity);
  els.rngDelay.value = String(prefs.delaySec);
  els.rngBright.value = String(prefs.brightness);

  els.valZoom.textContent = `${prefs.zoom.toFixed(1)}x`;
  els.valSens.textContent = String(prefs.sensitivity);
  els.valDelay.textContent = `${prefs.delaySec.toFixed(1)} sn`;
  els.valBright.textContent = `%${prefs.brightness}`;
}

function initSetupEvents() {
  // Restore parked thought if any
  try {
    const savedThought = localStorage.getItem(THOUGHT_KEY);
    if (savedThought) els.parkedThought.value = savedThought;
  } catch {}

  els.parkedThought.addEventListener("input", () => {
    try {
      localStorage.setItem(THOUGHT_KEY, els.parkedThought.value);
    } catch {}
  });

  els.modeCards.addEventListener("click", (e) => {
    const card = e.target.closest(".select-card");
    if (!card) return;
    prefs.mode = card.dataset.mode;
    savePrefs();
    syncSetupUI();
  });

  els.cameraSection.addEventListener("click", (e) => {
    const card = e.target.closest(".seg-card");
    if (!card) return;
    prefs.facing = card.dataset.facing;
    if (prefs.facing !== "environment") prefs.alerts.torch = false;
    savePrefs();
    syncSetupUI();
  });

  els.intervalPills.addEventListener("click", (e) => {
    const pill = e.target.closest(".pill");
    if (!pill) return;
    prefs.intervalSec = Number(pill.dataset.interval);
    savePrefs();
    syncSetupUI();
  });

  els.countdownPills.addEventListener("click", (e) => {
    const pill = e.target.closest(".pill");
    if (!pill) return;
    prefs.countdownSec = Number(pill.dataset.cd);
    savePrefs();
    syncSetupUI();
  });

  els.chkJitter.addEventListener("change", () => {
    prefs.jitter = els.chkJitter.checked;
    savePrefs();
  });

  [els.toggleSound, els.toggleVibrate, els.toggleGlow, els.toggleTorch].forEach((btn) => {
    btn.addEventListener("click", () => {
      const key = btn.dataset.alert;
      prefs.alerts[key] = !prefs.alerts[key];
      savePrefs();
      syncSetupUI();
    });
  });

  els.btnTestAlert.addEventListener("click", () => {
    ensureAudio();
    fireGentleReminder("distract");
  });

  els.btnTogglePrep.addEventListener("click", () => {
    const isHidden = els.prepBody.classList.toggle("hidden");
    els.btnTogglePrep.setAttribute("aria-expanded", String(!isHidden));
    els.prepChevron.textContent = isHidden ? "▸" : "▾";
  });

  els.zikirPills.addEventListener("click", (e) => {
    const pill = e.target.closest(".zikir-pill");
    if (!pill) return;
    prefs.zikirPhrase = pill.dataset.zikir;
    savePrefs();
    syncSetupUI();
  });

  els.btnZikirTap.addEventListener("click", () => {
    zikirCounter += 1;
    els.zikirCount.textContent = String(zikirCounter);
    if (navigator.vibrate) navigator.vibrate(25);
  });

  els.btnZikirReset.addEventListener("click", () => {
    zikirCounter = 0;
    els.zikirCount.textContent = "0";
  });

  els.btnStart.addEventListener("click", () => {
    ensureAudio();
    startSession();
  });

  // Active screen controls
  els.btnFinish.addEventListener("click", finishSession);
  els.btnRecalib.addEventListener("click", resetCalibration);

  els.btnBlackout.addEventListener("click", () => {
    els.blackoutOverlay.classList.remove("hidden");
  });

  els.blackoutOverlay.addEventListener("click", () => {
    const now = Date.now();
    if (now - lastBlackoutTap < 420) {
      els.blackoutOverlay.classList.add("hidden");
      lastBlackoutTap = 0;
    } else {
      lastBlackoutTap = now;
    }
  });

  els.btnRetryCam.addEventListener("click", () => {
    els.camErrorCard.classList.add("hidden");
    initCameraAndModel();
  });

  els.btnFallbackTimer.addEventListener("click", () => {
    els.camErrorCard.classList.add("hidden");
    switchToTimerFallback();
  });

  els.rngZoom.addEventListener("input", () => {
    prefs.zoom = Number(els.rngZoom.value);
    els.valZoom.textContent = `${prefs.zoom.toFixed(1)}x`;
    applyZoomSettings();
    savePrefs();
  });

  els.rngSens.addEventListener("input", () => {
    prefs.sensitivity = Number(els.rngSens.value);
    els.valSens.textContent = String(prefs.sensitivity);
    savePrefs();
  });

  els.rngDelay.addEventListener("input", () => {
    prefs.delaySec = Number(els.rngDelay.value);
    els.valDelay.textContent = `${prefs.delaySec.toFixed(1)} sn`;
    savePrefs();
  });

  els.rngBright.addEventListener("input", () => {
    prefs.brightness = Number(els.rngBright.value);
    els.valBright.textContent = `%${prefs.brightness}`;
    updateDimmer();
    savePrefs();
  });

  // Summary screen actions
  els.btnCopyThought.addEventListener("click", async () => {
    const txt = els.sumThoughtText.textContent || "";
    try {
      await navigator.clipboard.writeText(txt);
      els.btnCopyThought.textContent = "Kopyalandı ✓";
      setTimeout(() => (els.btnCopyThought.textContent = "Kopyala"), 1500);
    } catch {}
  });

  els.btnClearThought.addEventListener("click", () => {
    els.parkedThought.value = "";
    try {
      localStorage.removeItem(THOUGHT_KEY);
    } catch {}
    els.sumThoughtCard.classList.add("hidden");
  });

  els.btnRestart.addEventListener("click", () => {
    ensureAudio();
    startSession();
  });

  els.btnBackSetup.addEventListener("click", () => {
    showScreen("setup");
  });

  syncSetupUI();
}

function showScreen(name) {
  els.screenSetup.classList.toggle("hidden", name !== "setup");
  els.screenActive.classList.toggle("hidden", name !== "active");
  els.screenSummary.classList.toggle("hidden", name !== "summary");
}

function updateDimmer() {
  const dimOpacity = 1 - prefs.brightness / 100;
  els.dimLayer.style.opacity = String(Math.max(0, Math.min(1, dimOpacity)));
}

function setStatus(type, title, sub) {
  const color = type === "focused" ? "#52b788" : type === "distracted" ? "#e74c3c" : "#d4ac0d";
  els.statusDot.style.background = color;
  els.statusDot.style.boxShadow = `0 0 10px ${color}`;
  els.blackoutDot.style.background = color;
  els.statusTitle.textContent = title;
  els.statusSub.textContent = sub;
}

function formatClock(ms) {
  const totalSec = Math.max(0, Math.floor(ms / 1000));
  const m = String(Math.floor(totalSec / 60)).padStart(2, "0");
  const s = String(totalSec % 60).padStart(2, "0");
  return `${m}:${s}`;
}

// ── ZOOM ENGINE (Hardware + Upper-Center Software Crop) ──────────
function getSoftwareZoom() {
  if (!hwZoomCap) return prefs.zoom;
  const hwMax = Math.min(hwZoomCap.max || 1, 3.5);
  return prefs.zoom > hwMax ? prefs.zoom / hwMax : 1.0;
}

async function applyZoomSettings() {
  if (videoTrack && hwZoomCap) {
    const hwMin = hwZoomCap.min || 1;
    const hwMax = Math.min(hwZoomCap.max || 1, 3.5);
    const targetHw = Math.max(hwMin, Math.min(hwMax, prefs.zoom));
    try {
      await videoTrack.applyConstraints({ advanced: [{ zoom: targetHw }] });
    } catch {}
  }

  const swZoom = getSoftwareZoom();
  const mirror = prefs.facing === "user" ? "scaleX(-1)" : "scaleX(1)";
  els.video.style.transform = `${mirror} scale(${swZoom.toFixed(2)})`;
}

function getDetectionInput() {
  const swZoom = getSoftwareZoom();
  const vw = els.video.videoWidth;
  const vh = els.video.videoHeight;
  if (!vw || !vh) {
    return els.video;
  }

  if (!procCtx) {
    procCtx = els.procCanvas.getContext("2d", { willReadFrequently: false });
  }

  // Keep consistent aspect ratio (longest side 640px) so portrait video isn't stretched
  const useZoomCrop = swZoom > 1.05;
  const cropW = useZoomCrop ? vw / swZoom : vw;
  const cropH = useZoomCrop ? vh / swZoom : vh;
  const sx = useZoomCrop ? Math.max(0, (vw - cropW) / 2) : 0;
  const sy = useZoomCrop ? Math.max(0, (vh - cropH) * 0.25) : 0;

  const scale = 640 / Math.max(cropW, cropH);
  const targetW = Math.max(1, Math.round(cropW * scale));
  const targetH = Math.max(1, Math.round(cropH * scale));

  if (els.procCanvas.width !== targetW || els.procCanvas.height !== targetH) {
    els.procCanvas.width = targetW;
    els.procCanvas.height = targetH;
  }

  procCtx.drawImage(els.video, sx, sy, cropW, cropH, 0, 0, targetW, targetH);
  return els.procCanvas;
}

// ── SESSION LIFECYCLE ───────────────────────────────────────────
function startSession() {
  effectiveMode = prefs.mode;
  sessionActive = true;
  calibSamples = [];
  baseline = null;
  ema = { headUp: 0, headSide: 0, eyeUp: 0, eyeSide: 0 };
  faceMissingSince = 0;
  faceReturnedAt = 0;
  wasPosturePaused = false;
  inGracePeriod = false;
  distractStartTs = 0;
  clearStartTs = 0;
  isDistracted = false;
  lastAlertTs = 0;
  consecutiveDetectErrors = 0;

  sessionStartMs = 0;
  lastTickMs = 0;
  monitoredMs = 0;
  focusedMs = 0;
  alertCount = 0;

  els.camErrorCard.classList.add("hidden");
  els.blackoutOverlay.classList.add("hidden");
  els.postureBadge.classList.add("hidden");
  els.distractBanner.classList.add("hidden");
  els.calibCard.classList.add("hidden");
  els.delayFill.style.width = "0%";
  updateMeters(0, 0, 0, 1, 1, 1);
  updateDimmer();

  const usesCam = effectiveMode === "camera" || effectiveMode === "both";
  els.timerBackdrop.classList.toggle("hidden", usesCam);
  els.video.classList.toggle("hidden", !usesCam);
  els.metersRow.classList.toggle("hidden", !usesCam);
  els.cameraSliders.classList.toggle("hidden", !usesCam);
  els.delayTrack.classList.toggle("hidden", !usesCam);
  els.btnRecalib.classList.toggle("hidden", !usesCam);

  els.activeModePill.textContent =
    effectiveMode === "camera"
      ? "KAMERA TAKİBİ"
      : effectiveMode === "timer"
      ? "KAMERASIZ MOD"
      : "İKİSİ BİRDEN";

  showScreen("active");
  acquireWakeLock();

  runCountdown(prefs.countdownSec, () => {
    if (!sessionActive) return;
    sessionStartMs = Date.now();
    lastTickMs = sessionStartMs;
    startClockLoop();

    if (effectiveMode === "timer" || effectiveMode === "both") {
      scheduleNextTimerReminder();
    }
    if (usesCam) {
      initCameraAndModel();
    } else {
      setStatus("focused", "Kamerasız Huşu Aktif", "Periyodik nazik hatırlatıcı devrede");
    }
  });
}

function runCountdown(seconds, onComplete) {
  let rem = seconds;
  els.cdNumber.textContent = String(rem);
  els.countdownOverlay.classList.remove("hidden");

  if (countdownInterval) clearInterval(countdownInterval);
  countdownInterval = setInterval(() => {
    rem -= 1;
    if (rem <= 0) {
      clearInterval(countdownInterval);
      countdownInterval = null;
      els.countdownOverlay.classList.add("hidden");
      onComplete();
    } else {
      els.cdNumber.textContent = String(rem);
      if (rem === 1 && prefs.alerts.sound) playTick();
    }
  }, 1000);
}

function startClockLoop() {
  if (clockInterval) clearInterval(clockInterval);
  clockInterval = setInterval(() => {
    if (!sessionActive || !sessionStartMs) return;
    const now = Date.now();
    const dt = now - lastTickMs;
    lastTickMs = now;

    if (effectiveMode === "timer") {
      monitoredMs += dt;
      focusedMs += dt;
      if (nextReminderMs > now) {
        const remSec = Math.ceil((nextReminderMs - now) / 1000);
        els.timerNextLabel.textContent = `Sonraki hatırlatma: ~${remSec} sn`;
      }
    } else if (baseline && !faceMissingSince) {
      monitoredMs += dt;
      if (!isDistracted) focusedMs += dt;
    }

    const formatted = formatClock(now - sessionStartMs);
    els.liveClockMini.textContent = formatted;
    els.activeElapsed.textContent = formatted;
  }, 250);
}

function scheduleNextTimerReminder() {
  if (reminderTimeout) clearTimeout(reminderTimeout);
  if (!sessionActive) return;
  if (effectiveMode !== "timer" && effectiveMode !== "both") return;

  let ms = prefs.intervalSec * 1000;
  if (prefs.jitter) {
    const factor = 0.85 + Math.random() * 0.30; // +-15%
    ms = Math.round(ms * factor);
  }
  nextReminderMs = Date.now() + ms;

  reminderTimeout = setTimeout(() => {
    if (!sessionActive) return;
    // In "both" mode, skip timer anchor if user is actively looking at alert already
    if (!isDistracted) {
      fireGentleReminder("timer");
      if (effectiveMode === "timer") {
        setStatus("focused", "Huşu Hatırlatması", "Secde yerine ve kıraate odaklanın");
      }
    }
    scheduleNextTimerReminder();
  }, ms);
}

function switchToTimerFallback() {
  stopCameraStream();
  effectiveMode = "timer";
  els.timerBackdrop.classList.remove("hidden");
  els.video.classList.add("hidden");
  els.metersRow.classList.add("hidden");
  els.cameraSliders.classList.add("hidden");
  els.delayTrack.classList.add("hidden");
  els.btnRecalib.classList.add("hidden");
  els.calibCard.classList.add("hidden");
  els.postureBadge.classList.add("hidden");
  els.activeModePill.textContent = "KAMERASIZ MOD";
  setStatus("focused", "Kamerasız Huşu Aktif", "Periyodik nazik hatırlatıcı devrede");
  scheduleNextTimerReminder();
}

function resetCalibration() {
  calibSamples = [];
  baseline = null;
  ema = { headUp: 0, headSide: 0, eyeUp: 0, eyeSide: 0 };
  faceMissingSince = 0;
  faceReturnedAt = 0;
  wasPosturePaused = false;
  inGracePeriod = false;
  isDistracted = false;
  distractStartTs = 0;
  clearStartTs = 0;
  consecutiveDetectErrors = 0;
  els.distractBanner.classList.add("hidden");
  els.postureBadge.classList.add("hidden");
  els.calibCard.classList.remove("hidden");
  els.calibPct.textContent = "%0";
  els.calibBar.style.width = "0%";
  els.delayFill.style.width = "0%";
  setStatus("loading", "Yeniden kalibre ediliyor...", "Kıyamda secde noktasına bakın");
}

function stopCameraStream() {
  if (rafId) {
    cancelAnimationFrame(rafId);
    rafId = null;
  }
  if (mediaStream) {
    mediaStream.getTracks().forEach((t) => t.stop());
    mediaStream = null;
  }
  videoTrack = null;
  hwZoomCap = null;
  els.video.pause();
  els.video.srcObject = null;
  els.video.load();
}

function finishSession() {
  sessionActive = false;
  if (countdownInterval) {
    clearInterval(countdownInterval);
    countdownInterval = null;
  }
  if (clockInterval) {
    clearInterval(clockInterval);
    clockInterval = null;
  }
  if (reminderTimeout) {
    clearTimeout(reminderTimeout);
    reminderTimeout = null;
  }
  stopCameraStream();
  releaseWakeLock();
  els.blackoutOverlay.classList.add("hidden");
  els.countdownOverlay.classList.add("hidden");

  const totalMs = sessionStartMs ? Date.now() - sessionStartMs : 0;
  const focusPct = monitoredMs > 0 ? Math.round((focusedMs / monitoredMs) * 100) : 100;

  els.sumDuration.textContent = formatClock(totalMs);
  els.sumFocus.textContent = `%${Math.max(0, Math.min(100, focusPct))}`;
  els.sumAlerts.textContent = String(alertCount);

  const thought = els.parkedThought.value.trim();
  if (thought) {
    els.sumThoughtText.textContent = thought;
    els.sumThoughtCard.classList.remove("hidden");
  } else {
    els.sumThoughtCard.classList.add("hidden");
  }

  showScreen("summary");
}

// ── MEDIAPIPE FACELANDMARKER + CAMERA ───────────────────────────
async function ensureFaceLandmarker(forceCpu = false) {
  if (faceLandmarker) return faceLandmarker;
  setStatus("loading", "Yapay zekâ modeli yükleniyor...", "İlk açılışta birkaç saniye sürebilir");
  const fileset = await FilesetResolver.forVisionTasks(WASM_URL);

  const opts = {
    baseOptions: { modelAssetPath: MODEL_URL, delegate: forceCpu ? "CPU" : "GPU" },
    runningMode: "VIDEO",
    numFaces: 1,
    outputFaceBlendshapes: true,
    outputFacialTransformationMatrixes: false,
    minFaceDetectionConfidence: 0.3,
    minFacePresenceConfidence: 0.3,
    minTrackingConfidence: 0.3,
  };

  try {
    faceLandmarker = await FaceLandmarker.createFromOptions(fileset, opts);
  } catch {
    // Fallback to CPU delegate if WebGL/GPU delegate is unavailable
    faceLandmarker = await FaceLandmarker.createFromOptions(fileset, {
      ...opts,
      baseOptions: { modelAssetPath: MODEL_URL, delegate: "CPU" },
    });
  }
  return faceLandmarker;
}

async function initCameraAndModel() {
  if (!sessionActive) return;
  setStatus("loading", "Kamera açılıyor...", "Lütfen izin verin");

  try {
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error("Tarayıcı kamera API'sini desteklemiyor.");
    }

    mediaStream = await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode: prefs.facing,
        width: { ideal: 1280 },
        height: { ideal: 720 },
      },
      audio: false,
    });

    if (!sessionActive) {
      stopCameraStream();
      return;
    }

    videoTrack = mediaStream.getVideoTracks()[0];
    const caps = videoTrack?.getCapabilities ? videoTrack.getCapabilities() : {};
    hwZoomCap = caps.zoom || null;

    const readyPromise = new Promise((resolve) => {
      const checkReady = () => {
        if (els.video.videoWidth > 0 && els.video.videoHeight > 0) {
          els.video.removeEventListener("loadedmetadata", checkReady);
          els.video.removeEventListener("loadeddata", checkReady);
          resolve();
        }
      };
      els.video.addEventListener("loadedmetadata", checkReady);
      els.video.addEventListener("loadeddata", checkReady);
      els.video.srcObject = mediaStream;
      checkReady();
    });
    await readyPromise;
    await els.video.play();
    await applyZoomSettings();

    await ensureFaceLandmarker();
    if (!sessionActive) return;

    resetCalibration();
    detectionLoop();
  } catch (err) {
    const msg =
      err?.name === "NotAllowedError"
        ? "Kamera izni reddedildi.\nAdres çubuğundan kamera izni verip tekrar deneyebilir veya Kamerasız Mod ile devam edebilirsiniz."
        : err?.message || "Kamera veya model başlatılamadı.";
    els.camErrorMsg.textContent = msg;
    els.camErrorCard.classList.remove("hidden");
    setStatus("distracted", "Kamera Hazır Değil", "Kamerasız moda geçebilirsiniz");
  }
}

// ── HYBRID DISTANCE-RESILIENT GAZE & HEAD TRACKING ──────────────
function extractFeatures(result) {
  const lm = result.faceLandmarks?.[0];
  if (!lm || lm.length < 460) return null;

  const bsMap = Object.create(null);
  const cats = result.faceBlendshapes?.[0]?.categories;
  if (cats) {
    for (let i = 0; i < cats.length; i++) {
      bsMap[cats[i].categoryName] = cats[i].score;
    }
  }

  // Skip frame if eyes are blinking
  const blink = ((bsMap.eyeBlinkLeft || 0) + (bsMap.eyeBlinkRight || 0)) / 2;
  if (blink > 0.55) {
    return { blinking: true };
  }

  const faceH = Math.hypot(lm[152].x - lm[10].x, lm[152].y - lm[10].y);
  if (faceH < 0.02) return null;

  // 1. Scale-invariant vertical head pitch (nose position + 3D chin-forehead depth tilt)
  const eyeMidY = (lm[33].y + lm[263].y) / 2;
  const chinFromEye = Math.max(0.01, lm[152].y - eyeMidY);
  const noseVertRatio = (lm[1].y - eyeMidY) / chinFromEye;
  const zTilt = (lm[152].z - lm[10].z) / faceH;

  // 2. Scale-invariant horizontal head yaw
  const leftDist = Math.abs(lm[1].x - lm[234].x);
  const rightDist = Math.abs(lm[454].x - lm[1].x);
  const yawRatio = (leftDist - rightDist) / Math.max(0.005, leftDist + rightDist);

  // 3. Eye gaze blendshapes (strong at close/medium distance, soft assist at far distance)
  const eyeUp = ((bsMap.eyeLookUpLeft || 0) + (bsMap.eyeLookUpRight || 0)) / 2;
  const eyeSide = Math.max(
    Math.abs((bsMap.eyeLookOutLeft || 0) - (bsMap.eyeLookInLeft || 0)),
    Math.abs((bsMap.eyeLookOutRight || 0) - (bsMap.eyeLookInRight || 0))
  );

  return {
    blinking: false,
    faceH,
    noseVertRatio,
    zTilt,
    yawRatio,
    eyeUp,
    eyeSide,
  };
}

function updateMeters(headUp, eyeUp, side, headThr, eyeThr, yawThr) {
  const setBar = (el, ratio) => {
    const pct = Math.min(100, Math.round(ratio * 100));
    el.style.width = `${pct}%`;
    el.style.backgroundColor = ratio >= 1 ? "#e74c3c" : ratio >= 0.7 ? "#d4ac0d" : "#52b788";
  };
  setBar(els.meterHeadUp, headUp / Math.max(0.01, headThr));
  setBar(els.meterEyeUp, eyeUp / Math.max(0.01, eyeThr));
  setBar(els.meterSide, side / Math.max(0.01, yawThr));
}

function handleDetectionResult(result, nowMs) {
  const feat = extractFeatures(result);

  if (!feat) {
    if (!faceMissingSince) faceMissingSince = nowMs;
    if (baseline && nowMs - faceMissingSince >= POSTURE_PAUSE_MIN_MS) {
      wasPosturePaused = true;
      els.postureBadge.classList.remove("hidden");
      els.distractBanner.classList.add("hidden");
      els.delayFill.style.width = "0%";
      distractStartTs = 0;
      clearStartTs = 0;
      isDistracted = false;
      setStatus("loading", "Rükû / Secde / Beklemede", "Yüz kadraja dönünce takip devam edecek");
    } else if (!baseline) {
      setStatus("loading", "Yüz algılanamıyor", "Telefon açısını veya zoom'u ayarlayın");
    }
    return;
  }

  // Face returned: only enter grace period if it had genuinely paused for ruku/secde
  faceMissingSince = 0;
  if (wasPosturePaused) {
    wasPosturePaused = false;
    faceReturnedAt = nowMs;
    inGracePeriod = true;
    ema = { headUp: 0, headSide: 0, eyeUp: 0, eyeSide: 0 };
    els.postureBadge.classList.add("hidden");
  }

  if (feat.blinking) return;

  // Calibration phase
  if (!baseline) {
    calibSamples.push(feat);
    const pct = Math.min(100, Math.round((calibSamples.length / CALIB_FRAMES_NEEDED) * 100));
    els.calibPct.textContent = `%${pct}`;
    els.calibBar.style.width = `${pct}%`;
    setStatus("loading", "Kalibre ediliyor...", `%${pct} — kıyamda secde noktasına bakın`);

    if (calibSamples.length >= CALIB_FRAMES_NEEDED) {
      const n = calibSamples.length;
      baseline = {
        noseVertRatio: calibSamples.reduce((s, f) => s + f.noseVertRatio, 0) / n,
        zTilt: calibSamples.reduce((s, f) => s + f.zTilt, 0) / n,
        yawRatio: calibSamples.reduce((s, f) => s + f.yawRatio, 0) / n,
        eyeUp: calibSamples.reduce((s, f) => s + f.eyeUp, 0) / n,
        eyeSide: calibSamples.reduce((s, f) => s + f.eyeSide, 0) / n,
      };
      els.calibCard.classList.add("hidden");
      setStatus("focused", "Huşu Takibi Aktif ✓", "Gözleriniz secde noktasında");
      if (prefs.alerts.sound) playCalibDone();
    }
    return;
  }

  // Grace period right after rising from genuine rükû/secde
  if (inGracePeriod) {
    if (nowMs - faceReturnedAt < GRACE_AFTER_RETURN_MS) {
      setStatus("focused", "Kıyama Dönüş", "Odak sabitleniyor...");
      return;
    }
    inGracePeriod = false;
    setStatus("focused", "Huşu Takibi Aktif ✓", "Gözleriniz secde noktasında");
  }

  // Upward head tilt ONLY (tilting down toward secde yields 0)
  const rawHeadUp = Math.max(
    0,
    (baseline.noseVertRatio - feat.noseVertRatio) * 1.6 + (baseline.zTilt - feat.zTilt) * 0.9
  );
  const rawHeadSide = Math.abs(feat.yawRatio - baseline.yawRatio);

  // Weight eye gaze blendshapes higher when face is larger (closer), softer at 2m+
  const eyeWeight = Math.max(0.45, Math.min(1.0, feat.faceH / 0.16));
  const rawEyeUp = Math.max(0, feat.eyeUp - baseline.eyeUp) * eyeWeight;
  const rawEyeSide = Math.max(0, feat.eyeSide - baseline.eyeSide) * eyeWeight;

  const alpha = 0.25;
  ema.headUp = ema.headUp * (1 - alpha) + rawHeadUp * alpha;
  ema.headSide = ema.headSide * (1 - alpha) + rawHeadSide * alpha;
  ema.eyeUp = ema.eyeUp * (1 - alpha) + rawEyeUp * alpha;
  ema.eyeSide = ema.eyeSide * (1 - alpha) + rawEyeSide * alpha;

  const s = prefs.sensitivity; // 1 (least) .. 10 (most)
  const headThr = 0.14 - (s - 1) * 0.009;
  const yawThr = 0.28 - (s - 1) * 0.017;
  const eyeThr = 0.26 - (s - 1) * 0.017;

  updateMeters(ema.headUp, ema.eyeUp, Math.max(ema.headSide, ema.eyeSide * 0.7), headThr, eyeThr, yawThr);

  const frameDistracted =
    ema.headUp > headThr ||
    ema.headSide > yawThr ||
    ema.eyeUp > eyeThr ||
    ema.eyeSide > eyeThr * 1.35;

  const delayMs = prefs.delaySec * 1000;

  if (frameDistracted) {
    clearStartTs = 0;
    if (!distractStartTs) distractStartTs = nowMs;

    const elapsed = nowMs - distractStartTs;
    els.delayFill.style.width = `${Math.min(100, Math.round((elapsed / delayMs) * 100))}%`;

    if (elapsed >= delayMs) {
      if (!isDistracted) {
        isDistracted = true;
        alertCount += 1;
        lastAlertTs = nowMs;
        els.distractBanner.classList.remove("hidden");
        setStatus("distracted", "Dikkat Dağıldı", "Bakışınızı secde noktasına indirin");
        fireGentleReminder("distract");
      } else if (nowMs - lastAlertTs >= REPEAT_ALERT_MS) {
        lastAlertTs = nowMs;
        fireGentleReminder("distract");
      }
    }
  } else {
    if (!isDistracted) {
      distractStartTs = 0;
      els.delayFill.style.width = "0%";
    } else {
      if (!clearStartTs) clearStartTs = nowMs;
      if (nowMs - clearStartTs >= CLEAR_HOLD_MS) {
        isDistracted = false;
        distractStartTs = 0;
        clearStartTs = 0;
        els.delayFill.style.width = "0%";
        els.distractBanner.classList.add("hidden");
        setStatus("focused", "Huşu Takibi Aktif ✓", "Gözleriniz secde noktasında");
      }
    }
  }
}

async function recoverModelWithCpu() {
  if (recreatingModel) return;
  recreatingModel = true;
  try {
    faceLandmarker?.close?.();
  } catch {}
  faceLandmarker = null;
  try {
    await ensureFaceLandmarker(true);
    consecutiveDetectErrors = 0;
  } catch (err) {
    console.warn("CPU fallback model init failed:", err);
  } finally {
    recreatingModel = false;
  }
}

function detectionLoop() {
  if (!sessionActive) return;
  if (effectiveMode !== "camera" && effectiveMode !== "both") return;

  if (faceLandmarker && !recreatingModel && els.video.readyState >= 2 && els.video.videoWidth > 0) {
    const input = getDetectionInput();
    const ts = Math.max(Math.floor(performance.now()), lastVideoTs + 1);
    lastVideoTs = ts;
    try {
      const result = faceLandmarker.detectForVideo(input, ts);
      consecutiveDetectErrors = 0;
      handleDetectionResult(result, Date.now());
    } catch (err) {
      consecutiveDetectErrors += 1;
      console.warn("detectForVideo error:", err);
      if (consecutiveDetectErrors >= 3 && !recreatingModel) {
        recoverModelWithCpu();
      }
    }
  }

  rafId = requestAnimationFrame(detectionLoop);
}

initSetupEvents();
