/* =======================================================================
 * Live Vocal Tract — Application entrypoint.
 *
 * Orchestrates:
 *   - AudioWorklet (~21 ms hop, 42 ms sliding LPC/YIN window) with
 *     ScriptProcessor fallback
 *   - FrontCamera (offline-bundled MediaPipe Face Landmarker)
 *   - ArticulationController (audio-visual fusion & smoothing)
 *   - RendererHost (Renderer2D today, ready for Renderer3D next)
 *   - UI controls, URL test hooks, and window.__vt diagnostics
 * ===================================================================== */

import {
  VOWELS, VOWEL_POSE, NAMED_POSES,
  WORKLET_HOP_SAMPLES, ANALYSIS_WIN_SEC, BUFFER_SIZE,
  REC_SECONDS, PLAY_SECONDS,
  clamp, median,
} from "./constants.js";
import { Decimator, DspAnalyzer, createTongueTracker } from "./dsp.js";
import {
  ArticulationController,
  poseFromFormants, nearestVowel, fricationCue, stopBurstCue, rhoticScore,
  acousticRoundVs, effectiveRound, uRescueStrength,
} from "./fusion.js";
import { FrontCamera } from "./vision.js";
import { CalibrationSession, loadCalibration, saveCalibration } from "./calibration.js";
import { ReplayController, PRACTICE_PAIRS, drawReplayTimeline } from "./replay.js";
import { RendererHost } from "./renderer.js";
import { Renderer2D, lipStateLabel } from "./renderer2d.js";
import { Renderer3D } from "./renderer3d.js";

/* ======================= DOM refs ======================= */
const $ = (id) => document.getElementById(id);
const canvas = $("chart");
const canvasWrap = canvas.parentElement;
const chartCard = $("chartCard");
const btnStart = $("btnStart"), btnCapture = $("btnCapture"), btnClear = $("btnClear"), btnCam = $("btnCam"), btnCal = $("btnCal");
const calPanel = $("calPanel"), calTitle = $("calTitle"), calStepCount = $("calStepCount");
const calPrompt = $("calPrompt"), calBar = $("calBar"), calHint = $("calHint");
const btnCalSkip = $("btnCalSkip"), btnCalReset = $("btnCalReset"), btnCalClose = $("btnCalClose");
const btnWords = $("btnWords"), targetLbl = $("targetLbl"), targetChipsEl = $("targetChips");
const pairChipsEl = $("pairChips"), pairTipEl = $("pairTip");
const replayBar = $("replayBar"), btnReplayPlay = $("btnReplayPlay"), btnReplayLive = $("btnReplayLive");
const replayTimeEl = $("replayTime"), replayTagEl = $("replayTag");
const replayTimelineEl = $("replayTimeline"), replayScrubEl = $("replayScrub");
const btnMale = $("btnMale"), btnFemale = $("btnFemale");
const btnPlay = $("btnPlay"), btnTongue = $("btnTongue"), btn3d = $("btn3d"), btnBark = $("btnBark"), btnLinear = $("btnLinear");
const btnMode2d = $("btnMode2d"), btnMode3d = $("btnMode3d"), btnExpand = $("btnExpand");
const intervalInput = $("interval"), intervalVal = $("intervalVal");
const errEl = $("err");
const camVideoEl = $("camVideo");

function setStartLabel(full, short) {
  btnStart.innerHTML =
    '<span class="label-full">' + full + '</span>' +
    '<span class="label-short">' + (short || full) + '</span>';
}

function showErr(msg) {
  errEl.textContent = msg;
  errEl.style.display = "block";
}

function setCamHint(t) {
  $("camHint").textContent = t;
}

/* ======================= App state ======================= */
let gender = "m";
let scaleMode = "tongue";
let targetVowel = null;
let showLabels = true;

let audioCtx = null, sourceNode = null, captureNode = null, muteNode = null;
let audioMode = "none";            // "worklet" | "script" | "none"
let stream = null;
let running = false;
let fs2 = 16000;
let decimator = null, decOut = null;
let winBuf = null, winLen = 682, winFilled = 0;  // ~42 ms sliding decimated analysis window
let dotIntervalMs = 100;
let dotTimer = null;

let recBuf = null, recPos = 0, recFilled = false;
let isPlayingBack = false;

let userDots = [];
let recentPoints = [];
let latest = null;
let lastReadoutUpdate = 0;
let lastVoicedAt = 0;
let nasalLastUi = 0;
let artLastUi = 0;

/* ======================= Core subsystems ======================= */
const dsp = new DspAnalyzer(16000);
const tongueTracker = createTongueTracker();
const ctrl = new ArticulationController();
const calSession = new CalibrationSession();
const replay = new ReplayController({ maxSec: 12.0 });
let calibration = loadCalibration();
let lastAudioRes = null;
let wordsMode = false;
let activePairId = null;

function applyCalibration(cal, persist = true) {
  calibration = cal || null;
  camera.setCalibration(calibration);
  if (calibration && calibration.noiseFloor != null) {
    ctrl.noiseFloor = Math.max(0.001, calibration.noiseFloor);
  }
  if (persist) saveCalibration(calibration);
  if (btnCal) {
    const active = !!(calibration && (calibration.voice || calibration.camera));
    btnCal.classList.toggle("calibrated", active);
    btnCal.textContent = active ? "✦ Calibrated" : "✦ Calibrate";
  }
  if (btnCalReset) {
    btnCalReset.style.display = calibration ? "inline-block" : "none";
  }
}

const camera = new FrontCamera(camVideoEl, {
  onStatus: ({ phase, hint }) => {
    setCamHint(hint);
    if (phase === "starting" || phase === "loading") {
      btnCam.disabled = true;
      btnCam.textContent = "◉ Starting…";
    } else if (phase === "on") {
      btnCam.disabled = false;
      btnCam.classList.add("active");
      btnCam.textContent = "◉ Camera on";
    } else {
      btnCam.disabled = false;
      btnCam.classList.remove("active");
      btnCam.textContent = "◉ Camera";
    }
  },
  onError: (msg) => showErr(msg),
  onStarted: () => {
    if (scaleMode !== "tongue" && scaleMode !== "3d") setScale("tongue");
  },
});

const rendererHost = new RendererHost(canvasWrap);
const renderer2d = new Renderer2D(canvas);
const renderer3d = new Renderer3D(canvasWrap);
rendererHost.register("2d", renderer2d);
rendererHost.register("3d", renderer3d);
rendererHost.use("2d");
applyCalibration(calibration, false);

/* ======================= Audio chunk processing ======================= */
function processAudioChunk(input) {
  const n = input.length;
  let sum = 0;
  for (let i = 0; i < n; i++) sum += input[i] * input[i];
  updateLevel(Math.sqrt(sum / n));

  if (isPlayingBack || replay.playing) return;

  if (replay.capturing && audioCtx) {
    replay.recordAudioChunk(input, audioCtx.sampleRate);
  }

  if (recBuf) {
    for (let i = 0; i < n; i++) {
      recBuf[recPos++] = input[i];
      if (recPos >= recBuf.length) { recPos = 0; recFilled = true; }
    }
  }

  const m = decimator.process(input, decOut);
  if (m <= 0) return;

  // Slide new decimated samples into the fixed ~42 ms analysis window so
  // ~21 ms worklet hops keep 2× update rate with full LPC/YIN window length.
  if (m >= winLen) {
    winBuf.set(decOut.subarray(m - winLen, m), 0);
    winFilled = winLen;
  } else {
    winBuf.copyWithin(0, m, winLen);
    winBuf.set(decOut.subarray(0, m), winLen - m);
    winFilled = Math.min(winLen, winFilled + m);
  }
  if (winFilled < Math.min(winLen, 256)) return;

  const res = dsp.analyzeFrame(winBuf, winFilled, fs2);
  lastAudioRes = res;
  const now = performance.now();

  if (res) {
    ctrl.updateNoiseFloor(dsp.voiceDbg.rms);
    lastVoicedAt = now;
    const stable = tongueTracker.push(res.f1, res.f2, now, res.f3, res.f4);
    if (stable) {
      latest = { ...res, f1: stable.f1, f2: stable.f2, f3: stable.f3, f4: stable.f4 };
      recentPoints.push({ f1: stable.f1, f2: stable.f2 });
      updateReadout(stable.f1, stable.f2, res.f0, now, stable.f3);
    } else {
      $("f0").textContent = res.f0 > 0 ? Math.round(res.f0) : "—";
      $("voiceState").textContent = "voiced";
    }
  } else {
    ctrl.ingestUnvoiced(dsp.voiceDbg, now);
    if (now - lastVoicedAt > 120) {
      $("f0").textContent = "—";
      $("voiceState").textContent = "silent";
      if (now - lastReadoutUpdate > 500) {
        $("status").className = "status";
        $("status").innerHTML = "Listening… (no sustained voiced vowel detected)";
        lastReadoutUpdate = now;
      }
    }
  }
}

/* ======================= Readout helpers ======================= */
function updateReadout(f1, f2, f0, now, f3) {
  if (now - lastReadoutUpdate < 80) return;
  lastReadoutUpdate = now;
  $("f1").textContent = Math.round(f1);
  $("f2").textContent = Math.round(f2);
  $("f0").textContent = Number.isFinite(f0) && f0 > 0 ? Math.round(f0) : "—";
  $("voiceState").textContent = "voiced";
  const camSnap = camera.snapshot();
  const { vowel, dist } = nearestVowel(f1, f2, f3, ctrl.fusionLip(camSnap), gender, ctrl.lipCue.r, calibration);
  const st = $("status");
  if (vowel) {
    $("nearest").textContent = "/" + vowel.ipa + "/";
    $("nearestWord").textContent = vowel.word;
    $("dist").textContent = Math.round(dist);
    let cls, msg;
    if (dist < 120) { cls = "good"; msg = "Close to /" + vowel.ipa + "/ (" + vowel.word + ") — well within the norm."; }
    else if (dist < 260) { cls = "warn"; msg = "Near /" + vowel.ipa + "/ (" + vowel.word + "), but with a noticeable deviation."; }
    else { cls = "bad"; msg = "Far from the nearest reference /" + vowel.ipa + "/ (" + vowel.word + ") — production is deviated."; }
    st.className = "status " + cls;
    st.innerHTML = "<b>" + Math.round(f1) + " / " + Math.round(f2) + " Hz</b> &nbsp;·&nbsp; " + msg;
  } else {
    $("nearest").textContent = "—"; $("nearestWord").textContent = "";
    $("dist").textContent = "—";
    st.className = "status";
    st.innerHTML = "Detected voice, but could not resolve F1/F2 reliably.";
  }
}

function updateLevel(rms) {
  const pct = Math.min(100, Math.round((rms / 0.25) * 100));
  $("levelPct").textContent = pct + "%";
  $("meterBar").style.width = pct + "%";
}

function updateNasalityUi(now) {
  if (now - nasalLastUi <= 90) return;
  nasalLastUi = now;
  const voiced = !!latest && (now - lastVoicedAt < 150);
  const pct = Math.round(ctrl.nasalSmooth * 100);
  const active = ctrl.nasalForced != null || voiced || ctrl.nasalSmooth > 0.02;
  $("nasalVal").textContent = active ? pct + "%" : "—";
  $("nasalBar").style.width = pct + "%";
  $("nasalBar").style.background = ctrl.nasalSmooth > 0.55 ? "#0e7490"
    : ctrl.nasalSmooth > 0.22 ? "#0d9488" : "#94a3b8";
  $("portState").textContent = ctrl.nasalForced != null ? "forced (test)"
    : ctrl.nasalSmooth > 0.55 ? "open · nasal"
    : ctrl.nasalSmooth > 0.22 ? "partly open" : "closed · oral";
}

function updateArtReadout(now, camSnap) {
  if (now - artLastUi < 100) return;
  artLastUi = now;
  const cam = camSnap.on && !!camSnap.landmarks;
  const why = ctrl.mode === "vowel" || ctrl.mode === "hold" ? null
    : ctrl.mode === "fric" ? "sibilant" : ctrl.mode === "demo" ? "target preview"
    : ctrl.mode === "forced" ? "forced (test)" : "at rest";
  const jawPct = Math.round(100 * clamp((ctrl.art.jaw - 1) / 10, 0, 1));
  $("jawVal").textContent = jawPct + "%";
  $("jawBar").style.width = jawPct + "%";
  $("jawState").textContent = ctrl.jawForced != null ? "forced (test)"
    : cam ? "measured · camera" : (why || "inferred from the vowel");
  const lipMeasured = cam && camSnap.lip;
  const badge = why == null && ctrl.lipCue.r != null;
  const lipLbl = lipStateLabel(ctrl.art);
  $("lipVal").textContent = lipMeasured ? lipLbl
    : badge ? ctrl.lipCue.rLabel + (ctrl.lipCue.pLabel !== "neutral" ? ", " + ctrl.lipCue.pLabel : "")
    : lipLbl;
  $("lipState").textContent = lipMeasured ? "measured · camera"
    : badge ? "inferred · F2–F4 z-scores (R " + ctrl.lipCue.r.toFixed(2) + " · P " + ctrl.lipCue.p.toFixed(2) + ")"
    : (why || "typical for this vowel");
  const tt = ctrl.fusionTongue(camSnap);
  const cons = ctrl.consonant;
  $("tipVal").textContent = cons ? cons.label
    : ctrl.tongueCue.dental ? "dental (th)"
    : ctrl.tongueCue.vis != null ? Math.round(100 * ctrl.tongueCue.vis) + "%" : "—";
  $("tipState").textContent = cons ? ("place · " + cons.source)
    : ctrl.tongueForced != null ? "forced (test) · " + ctrl.tongueCue.label
    : camSnap.on ? ctrl.tongueCue.label + " · camera" : "camera off · acoustic only";
}

function placeDot() {
  if (!recentPoints.length) return;
  const f1 = median(recentPoints.map(pt => pt.f1));
  const f2 = median(recentPoints.map(pt => pt.f2));
  if (f1 == null || f2 == null) return;
  userDots.push({ f1, f2 });
  recentPoints = [];
}

function syncReplayUi(rf) {
  if (!replayBar) return;
  if (!replay.active || !replay.take) {
    replayBar.style.display = "none";
    return;
  }
  replayBar.style.display = "block";
  const dur = replay.take.duration;
  const cur = replay.cursorSec;
  btnReplayPlay.textContent = replay.playing ? "⏸ Pause" : "▶ Play";
  replayTimeEl.textContent = cur.toFixed(2) + " / " + dur.toFixed(2) + " s";
  if (replayScrubEl && document.activeElement !== replayScrubEl) {
    replayScrubEl.value = String(Math.round(clamp(cur / Math.max(0.01, dur), 0, 1) * 1000));
  }
  if (rf) {
    let tag = rf.mode;
    if (rf.consonant) tag = rf.consonant.label;
    else if (rf.velum > 0.45) tag = "nasal · velum open";
    else if (rf.latest) {
      const nv = nearestVowel(rf.latest.f1, rf.latest.f2, rf.latest.f3, rf.fusionLip, gender, rf.lipCue && rf.lipCue.r, calibration);
      if (nv && nv.vowel) tag = "/" + nv.vowel.ipa + "/ (" + nv.vowel.word + ")";
    }
    replayTagEl.textContent = tag;
  }
  drawReplayTimeline(replayTimelineEl, replay.take, cur);
}

function openReplayTake(take, autoPlay = true) {
  if (!take) {
    $("status").className = "status warn";
    $("status").innerHTML = "Speak a word first, then tap <b>● Capture</b> or <b>▶ Slow-mo</b>.";
    return;
  }
  syncReplayUi(replay.currentFrame());
  $("status").className = "status good";
  $("status").innerHTML = "<b>Replay ready (" + take.duration.toFixed(2) + " s)</b> — playing at " + replay.speed + "×. Scrub the timeline or switch 1× / 0.5× / 0.25×.";
  if (autoPlay) replay.play(audioCtx);
}

function playBack() {
  if (!audioCtx || !recBuf) return;
  const take = replay.freezeFromRing(recBuf, recPos, recFilled, audioCtx.sampleRate, PLAY_SECONDS);
  openReplayTake(take, true);
}

async function toggleCapture() {
  if (replay.capturing) {
    const take = replay.finishCapture();
    btnCapture.classList.remove("capturing");
    btnCapture.textContent = "● Capture";
    openReplayTake(take, true);
    return;
  }
  if (!running) await start();
  if (!running || !audioCtx) return;
  replay.startCapture(performance.now(), audioCtx.sampleRate, 10000);
  btnCapture.classList.add("capturing");
  btnCapture.textContent = "■ Stop capture";
  $("status").className = "status";
  $("status").innerHTML = "<b>Capturing (up to 10 s)…</b> Speak your words or phrase, then tap <b>■ Stop capture</b> anytime to replay.";
}

/* ======================= Start / stop audio ======================= */
async function start() {
  errEl.style.display = "none";
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false },
    });
  } catch (err) {
    showErr("Microphone access denied or unavailable. Run this page over http://localhost (or https) and allow mic access. (" + err.name + ")");
    return;
  }

  audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  await audioCtx.resume();

  const fsFull = audioCtx.sampleRate;
  const factor = Math.max(1, Math.round(fsFull / 16000));
  fs2 = fsFull / factor;
  dsp.configure(fs2);
  decimator = new Decimator(factor);

  // Analysis window = ~42.6 ms (matches 2048@48kHz / 682@16kHz); hop = ~21 ms in AudioWorklet
  winLen = Math.max(256, Math.round(fs2 * ANALYSIS_WIN_SEC));
  winBuf = new Float32Array(winLen);
  winFilled = 0;
  decOut = new Float32Array(Math.ceil(Math.max(BUFFER_SIZE, WORKLET_HOP_SAMPLES) / factor) + 4);
  recBuf = new Float32Array(Math.floor(fsFull * REC_SECONDS));
  recPos = 0;
  recFilled = false;

  sourceNode = audioCtx.createMediaStreamSource(stream);
  muteNode = audioCtx.createGain();
  muteNode.gain.value = 0;

  // Prefer AudioWorklet (off-main-thread capture, ~21 ms hop); fall back to ScriptProcessorNode.
  let usedWorklet = false;
  if (audioCtx.audioWorklet && typeof AudioWorkletNode !== "undefined") {
    try {
      const workletUrl = new URL("./audio-worklet.js", import.meta.url).href;
      await audioCtx.audioWorklet.addModule(workletUrl);
      const node = new AudioWorkletNode(audioCtx, "capture-processor", {
        numberOfInputs: 1,
        numberOfOutputs: 1,
        channelCount: 1,
        processorOptions: { hopSize: WORKLET_HOP_SAMPLES },
      });
      node.port.onmessage = (ev) => {
        if (ev.data && ev.data.length) processAudioChunk(ev.data);
      };
      captureNode = node;
      audioMode = "worklet";
      usedWorklet = true;
    } catch (_) {
      usedWorklet = false;
    }
  }
  if (!usedWorklet) {
    const node = audioCtx.createScriptProcessor(BUFFER_SIZE, 1, 1);
    node.onaudioprocess = (e) => processAudioChunk(e.inputBuffer.getChannelData(0));
    captureNode = node;
    audioMode = "script";
  }

  sourceNode.connect(captureNode);
  captureNode.connect(muteNode);
  muteNode.connect(audioCtx.destination);

  running = true;
  tongueTracker.reset();
  setStartLabel("■ Stop", "■ Stop");
  btnStart.classList.add("running");
  btnPlay.disabled = false;
  dotTimer = setInterval(placeDot, dotIntervalMs);
  $("status").className = "status";
  $("status").innerHTML = "Recording at " + Math.round(fsFull) + " Hz (analysis " + Math.round(fs2) + " Hz · " + audioMode + "). Speak a vowel or word.";
}

function stop() {
  running = false;
  tongueTracker.reset();
  if (dotTimer) { clearInterval(dotTimer); dotTimer = null; }
  if (captureNode) {
    if (captureNode.port) captureNode.port.onmessage = null;
    if ("onaudioprocess" in captureNode) captureNode.onaudioprocess = null;
    captureNode.disconnect();
    captureNode = null;
  }
  audioMode = "none";
  if (sourceNode) { sourceNode.disconnect(); sourceNode = null; }
  if (muteNode) { muteNode.disconnect(); muteNode = null; }
  if (stream) { stream.getTracks().forEach(t => t.stop()); stream = null; }
  if (audioCtx) { audioCtx.close(); audioCtx = null; }
  isPlayingBack = false;
  if (replay.capturing) {
    replay.finishCapture();
    if (btnCapture) { btnCapture.classList.remove("capturing"); btnCapture.textContent = "● Capture"; }
  }
  btnPlay.disabled = true;
  btnPlay.textContent = "▶ Replay (10 s)";
  setStartLabel("▶ Start microphone", "▶ Start mic");
  btnStart.classList.remove("running");
  $("status").className = "status";
  $("status").innerHTML = "Stopped.";
  $("f0").textContent = "—";
  $("voiceState").textContent = "silent";
}

/* ======================= UI wiring ======================= */
btnStart.addEventListener("click", () => { running ? stop() : start(); });
if (btnCapture) btnCapture.addEventListener("click", toggleCapture);
if (btnReplayPlay) btnReplayPlay.addEventListener("click", () => {
  if (!replay.take) return;
  if (replay.playing) replay.pause(); else replay.play(audioCtx);
});
if (btnReplayLive) btnReplayLive.addEventListener("click", () => {
  replay.exitReplay();
  syncReplayUi(null);
});
if (replayScrubEl) {
  replayScrubEl.addEventListener("input", () => {
    if (!replay.take) return;
    const u = parseFloat(replayScrubEl.value) / 1000;
    replay.seek(u * replay.take.duration);
  });
}
if (replayTimelineEl) {
  const seekFromPointer = (ev) => {
    if (!replay.take) return;
    const r = replayTimelineEl.getBoundingClientRect();
    const u = clamp((ev.clientX - r.left) / Math.max(1, r.width), 0, 1);
    replay.seek(u * replay.take.duration);
  };
  replayTimelineEl.addEventListener("pointerdown", seekFromPointer);
}
document.querySelectorAll(".replay-speed button").forEach((b) => {
  b.addEventListener("click", () => {
    const rate = parseFloat(b.dataset.speed);
    if (!isFinite(rate)) return;
    replay.setSpeed(rate);
    document.querySelectorAll(".replay-speed button").forEach((x) => {
      x.classList.toggle("active", parseFloat(x.dataset.speed) === replay.speed);
    });
  });
});
btnCam.addEventListener("click", () => {
  if (camera.busy) return;
  camera.on ? camera.stop() : camera.start();
});

function renderCalStatus(st) {
  if (!calPanel) return;
  if (!st || !st.active) {
    calPanel.style.display = "none";
    if (st && st.done && st.calibration) {
      applyCalibration(st.calibration, true);
      const parts = [];
      if (st.calibration.voice) parts.push("voice (/i, ɑ, u/)");
      if (st.calibration.camera) parts.push("camera lips/jaw");
      if (st.calibration.nasal) parts.push("nasality");
      $("status").className = "status good";
      $("status").innerHTML = "<b>Personal calibration saved</b> (" + parts.join(" · ") + "). Speak a word to try it!";
    }
    return;
  }
  calPanel.style.display = "block";
  calTitle.textContent = st.step.title;
  calStepCount.textContent = (st.stepIdx + 1) + " / " + st.total;
  calPrompt.textContent = st.step.prompt;
  calBar.style.width = Math.round(st.progress * 100) + "%";
  calHint.textContent = st.waitingVoice
    ? "Waiting for clear voice — speak steadily for ~1 s…"
    : st.step.needVoice ? "Capturing voice & face…" : "Hold relaxed face…";
  btnCalSkip.textContent = st.step.optional ? "Skip (optional)" : "Skip step";
}

async function startCalibration() {
  if (calSession.active) {
    calSession.cancel();
    renderCalStatus({ active: false });
    return;
  }
  if (!running) await start();
  if (!running) return;
  calSession.start(performance.now());
  renderCalStatus({
    active: true,
    step: calSession.currentStep(),
    stepIdx: 0,
    total: 5,
    progress: 0,
    waitingVoice: false,
  });
}

if (btnCal) btnCal.addEventListener("click", startCalibration);
if (btnCalSkip) btnCalSkip.addEventListener("click", () => renderCalStatus(calSession.skipStep(performance.now())));
if (btnCalClose) btnCalClose.addEventListener("click", () => { calSession.cancel(); renderCalStatus({ active: false }); });
if (btnCalReset) btnCalReset.addEventListener("click", () => {
  applyCalibration(null, true);
  calSession.cancel();
  renderCalStatus({ active: false });
  $("status").className = "status";
  $("status").innerHTML = "Personal calibration cleared — using default reference targets.";
});
btnClear.addEventListener("click", () => { userDots = []; recentPoints = []; });

const controlsCard = $("controlsCard");
const btnMore = $("btnMore");
if (btnMore && controlsCard) {
  btnMore.addEventListener("click", () => {
    const open = controlsCard.classList.toggle("more-open");
    btnMore.setAttribute("aria-expanded", open ? "true" : "false");
    btnMore.textContent = open ? "Less ▴" : "More ▾";
  });
}
const metricsCard = $("metricsCard");
const btnMetrics = $("btnMetrics");
if (btnMetrics && metricsCard) {
  btnMetrics.setAttribute("aria-expanded", "true");
  btnMetrics.textContent = "Hide meters ▴";
  btnMetrics.addEventListener("click", () => {
    const collapsed = metricsCard.classList.toggle("metrics-collapsed");
    btnMetrics.setAttribute("aria-expanded", collapsed ? "false" : "true");
    btnMetrics.textContent = collapsed ? "Show meters ▾" : "Hide meters ▴";
  });
}

function setGender(g) {
  gender = g;
  btnMale.classList.toggle("active", g === "m");
  btnFemale.classList.toggle("active", g === "w");
}
btnMale.addEventListener("click", () => setGender("m"));
btnFemale.addEventListener("click", () => setGender("w"));
btnPlay.addEventListener("click", playBack);

function setScale(mode) {
  scaleMode = mode;
  const is3d = mode === "3d";
  rendererHost.use(is3d ? "3d" : "2d");
  btnTongue.classList.toggle("active", mode === "tongue");
  if (btn3d) btn3d.classList.toggle("active", is3d);
  btnBark.classList.toggle("active", mode === "bark");
  btnLinear.classList.toggle("active", mode === "linear");
  if (btnMode2d) btnMode2d.classList.toggle("active", !is3d);
  if (btnMode3d) btnMode3d.classList.toggle("active", is3d);
  $("btnLabels").style.display = is3d ? "none" : "";
  $("scaleHint").textContent = is3d
    ? "Full 3D transparent vocal tract — drag/swipe to rotate 360°, pinch/scroll to zoom, adjust Face & Bones transparency."
    : mode === "tongue"
      ? "Midsagittal view, face to the left. Tongue, jaw and lips follow your vowel; the velum follows nasality; the vocal folds follow voicing."
      : mode === "bark"
        ? "F1 (height) × F2 (backness) on a Bark scale"
        : "F1 × F2 in linear Hz";
}
btnTongue.addEventListener("click", () => setScale("tongue"));
if (btn3d) btn3d.addEventListener("click", () => setScale("3d"));
btnBark.addEventListener("click", () => setScale("bark"));
btnLinear.addEventListener("click", () => setScale("linear"));
if (btnMode2d) btnMode2d.addEventListener("click", () => setScale("tongue"));
if (btnMode3d) btnMode3d.addEventListener("click", () => setScale("3d"));

/* Expandable fullscreen view (CSS fullscreen overlay + optional Fullscreen API) */
let isExpanded = false;
function setExpanded(flag) {
  isExpanded = !!flag;
  if (chartCard) chartCard.classList.toggle("is-expanded", isExpanded);
  if (btnExpand) {
    btnExpand.textContent = isExpanded ? "✕" : "⛶";
    btnExpand.title = isExpanded ? "Exit fullscreen" : "Expand vocal tract view to fullscreen";
    btnExpand.classList.toggle("active", isExpanded);
  }
  if (isExpanded) {
    if (chartCard && chartCard.requestFullscreen && !document.fullscreenElement) {
      chartCard.requestFullscreen().catch(() => {});
    }
  } else if (document.fullscreenElement && document.exitFullscreen) {
    document.exitFullscreen().catch(() => {});
  }
  setTimeout(() => rendererHost.resize(), 40);
}
if (btnExpand) btnExpand.addEventListener("click", () => setExpanded(!isExpanded));
document.addEventListener("fullscreenchange", () => {
  if (!document.fullscreenElement && isExpanded) setExpanded(false);
  rendererHost.resize();
});
window.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && isExpanded) setExpanded(false);
});
window.addEventListener("resize", () => rendererHost.resize());

function setTarget(ipa) {
  targetVowel = ipa && VOWEL_POSE[ipa] ? ipa : null;
  for (const b of $("targetChips").children) {
    b.classList.toggle("active", (b.dataset.ipa || null) === targetVowel);
  }
}

function selectPair(id) {
  const pair = PRACTICE_PAIRS.find(p => p.id === id) || null;
  activePairId = pair ? pair.id : null;
  if (pairChipsEl) {
    for (const b of pairChipsEl.children) {
      b.classList.toggle("active", b.dataset.pair === activePairId);
    }
  }
  if (pair && pairTipEl) {
    pairTipEl.style.display = "block";
    pairTipEl.innerHTML = "<b>" + pair.label + "</b><span class=\"pair-ipa\">" + pair.ipa + "</span>— " + pair.watch;
    if (pair.targetVowel) setTarget(pair.targetVowel);
  } else if (pairTipEl) {
    pairTipEl.style.display = "none";
  }
}

function setWordsMode(flag) {
  wordsMode = !!flag;
  if (btnWords) btnWords.classList.toggle("active", wordsMode);
  if (targetLbl) targetLbl.style.display = wordsMode ? "none" : "";
  if (targetChipsEl) targetChipsEl.style.display = wordsMode ? "none" : "";
  if (pairChipsEl) pairChipsEl.style.display = wordsMode ? "inline-flex" : "none";
  if (wordsMode) {
    selectPair(activePairId || PRACTICE_PAIRS[0].id);
  } else if (pairTipEl) {
    pairTipEl.style.display = "none";
  }
}

if (btnWords) btnWords.addEventListener("click", () => setWordsMode(!wordsMode));

(function buildPairChips() {
  if (!pairChipsEl) return;
  for (const p of PRACTICE_PAIRS) {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = p.label;
    b.title = p.ipa + " — " + p.watch;
    b.dataset.pair = p.id;
    b.addEventListener("click", () => selectPair(p.id));
    pairChipsEl.appendChild(b);
  }
})();

(function buildTargetChips() {
  const box = $("targetChips");
  const add = (text, ipa, title) => {
    const b = document.createElement("button");
    b.textContent = text;
    b.title = title;
    if (ipa) b.dataset.ipa = ipa; else b.className = "auto";
    b.addEventListener("click", () => setTarget(ipa));
    box.appendChild(b);
  };
  add("Auto", null, "Follow the nearest reference vowel");
  for (const v of VOWELS) add(v.ipa, v.ipa, "/" + v.ipa + "/ as in “" + v.word + "”");
  setTarget(null);
})();

$("btnLabels").addEventListener("click", () => {
  showLabels = !showLabels;
  $("btnLabels").classList.toggle("active", showLabels);
});

intervalInput.addEventListener("input", () => {
  dotIntervalMs = parseInt(intervalInput.value, 10);
  intervalVal.textContent = (dotIntervalMs / 1000).toFixed(1) + " s";
  $("howtoInterval").textContent = (dotIntervalMs / 1000).toFixed(1);
  if (running && dotTimer) { clearInterval(dotTimer); dotTimer = setInterval(placeDot, dotIntervalMs); }
});

if (!window.isSecureContext) {
  showErr("Microphone requires a secure context. Open this file via a local server (e.g. `python3 -m http.server` and visit http://localhost:8000) or over https.");
}

/* ======================= URL test hooks ======================= */
const params = new URLSearchParams(location.search);
const demo = params.get("demo");
if (demo) {
  const [df1, df2, df3, df4] = demo.split(",").map(Number);
  if (isFinite(df1) && isFinite(df2)) {
    latest = { f1: df1, f2: df2, f3: isFinite(df3) ? df3 : null, f4: isFinite(df4) ? df4 : null };
    lastVoicedAt = performance.now() + 1e9;
  }
}
if (params.get("gender") === "w") setGender("w");
if (["3d", "bark", "linear"].includes(params.get("view"))) setScale(params.get("view"));
if (params.get("preset")) renderer3d.setPreset(params.get("preset"), true);
const cutParam = parseFloat(params.get("cutaway"));
if (isFinite(cutParam)) renderer3d.setCutaway(clamp(cutParam, 0, 1), true);
const jawParam = parseFloat(params.get("jaw"));
if (isFinite(jawParam)) ctrl.jawForced = clamp(jawParam, 0, 1);
const nasalParam = parseFloat(params.get("nasal"));
if (isFinite(nasalParam)) ctrl.nasalForced = clamp(nasalParam, 0, 1);
if (params.get("camera") === "1") setTimeout(() => camera.start(), 400);
if (NAMED_POSES[params.get("pose")]) ctrl.poseForced = NAMED_POSES[params.get("pose")];
if (params.get("target")) setTarget(params.get("target"));
if (params.get("labels") === "0") { showLabels = false; $("btnLabels").classList.remove("active"); }

const lipParam = params.get("lip");
if (lipParam) {
  const [lr, ls, lg, lp] = lipParam.split(",").map(Number);
  if (isFinite(lr)) ctrl.lipForced = {
    round: clamp(lr, 0, 1), spread: clamp(isFinite(ls) ? ls : 0.5, 0, 1),
    ...(isFinite(lg) ? { gap: clamp(lg, 0, 2.2) } : {}),
    ...(isFinite(lp) ? { prot: clamp(lp, -0.2, 0.8) } : {}),
  };
}

const tongueParam = params.get("tongue");
if (tongueParam) {
  const [tv, th, tp] = tongueParam.split(",").map(Number);
  if (isFinite(tv)) ctrl.tongueForced = {
    vis: clamp(tv, 0, 1), tip: clamp(isFinite(th) ? th : 0.5, 0, 1),
    prot: clamp(isFinite(tp) ? tp : 0.5, 0, 1),
  };
}

/* ======================= Diagnostics / test API (window.__vt) ======================= */
window.__vt = {
  audioMode: () => audioMode,
  dsp,
  voiceDbg: () => dsp.voiceDbg,
  tongueTracker,
  state: () => ({
    latest,
    lastVoicedAt,
    fricSharp: ctrl.fricSharp,
    voiceDbg: dsp.voiceDbg,
    audioMode,
    modelSource: camera.modelSource,
  }),
  art: () => ({ ...ctrl.art, mode: ctrl.mode, velum: ctrl.nasalSmooth, voicing: ctrl.vibAmp }),
  setPose: (v) => { ctrl.poseForced = v == null ? null : (typeof v === "string" ? NAMED_POSES[v] || null : v); },
  setTarget,
  poseFromFormants: (f1, f2, f3, lip) => poseFromFormants(f1, f2, f3, lip, gender, ctrl.lipCue.r, calibration),
  nearestVowel: (f1, f2, f3, lip) => nearestVowel(f1, f2, f3, lip, gender, ctrl.lipCue.r, calibration),
  getCalibration: () => calibration,
  setCalibration: (cal, persist = false) => applyCalibration(cal, persist),
  clearCalibration: () => applyCalibration(null, true),
  fricationCue: (d) => fricationCue(d, ctrl.noiseFloor),
  stopBurstCue: (d) => stopBurstCue(d, ctrl.noiseFloor),
  rhoticScore: (f3) => rhoticScore(f3, gender, calibration),
  setAnterior: (v) => {
    ctrl.anteriorForced = v == null ? null : {
      bilabial: clamp(v.bilabial || 0, 0, 1),
      labiodental: clamp(v.labiodental || 0, 0, 1),
      upperTeeth: clamp(v.upperTeeth || 0, 0, 1),
    };
  },
  consDbg: () => ({
    consonant: ctrl.consonant,
    anterior: ctrl.fusionAnterior(camera.snapshot()),
    centroid: dsp.voiceDbg.centroid,
    spread: dsp.voiceDbg.spread,
    hiRatio: dsp.voiceDbg.hiRatio,
    flux: dsp.voiceDbg.flux,
    burst: dsp.voiceDbg.burst,
  }),
  feed: (res) => {
    const now = performance.now();
    if (res && res.fric != null) { ctrl.lastFricAt = now; ctrl.fricSharp = res.fric; return; }
    if (res) { latest = { pitch: 0.9, ...res }; lastVoicedAt = now; }
  },
  nasalDbg: () => ({ raw: ctrl.nasalRaw, smooth: ctrl.nasalSmooth, forced: ctrl.nasalForced, ...dsp.nasalDbg }),
  setNasal: (v) => { ctrl.nasalForced = (v == null || !isFinite(v)) ? null : clamp(v, 0, 1); },
  setLip: (v) => {
    ctrl.lipForced = v == null ? null : {
      round: v.round != null ? clamp(v.round, 0, 1) : 0.5,
      spread: v.spread != null ? clamp(v.spread, 0, 1) : 0.5,
      ...(v.gap != null ? { gap: v.gap } : {}),
      ...(v.prot != null ? { prot: v.prot } : {}),
    };
  },
  lipCues: () => ({ r: ctrl.lipCue.r, p: ctrl.lipCue.p, rLabel: ctrl.lipCue.rLabel, pLabel: ctrl.lipCue.pLabel }),
  fusionLip: () => ctrl.fusionLip(camera.snapshot()),
  effectiveRound: (lip, f1, f2, f3) => effectiveRound(lip, f1, f2, f3, gender, ctrl.lipCue.r),
  uRescueStrength: (f1, f2, lip, f3) => uRescueStrength(f1, f2, lip, f3, gender, ctrl.lipCue.r),
  uDiag: (f1, f2, f3, lip) => {
    const L = lip !== undefined ? lip : ctrl.fusionLip(camera.snapshot());
    const pose = poseFromFormants(f1, f2, f3, L, gender, ctrl.lipCue.r);
    const nv = nearestVowel(f1, f2, f3, L, gender, ctrl.lipCue.r);
    return {
      f1, f2, f3,
      fusionLip: L,
      lipCueR: ctrl.lipCue.r,
      acVsI: acousticRoundVs("ɪ", f1, f2, f3, null, gender),
      effR: effectiveRound(L, f1, f2, f3, gender, ctrl.lipCue.r),
      rescue: uRescueStrength(f1, f2, L, f3, gender, ctrl.lipCue.r),
      nearest: nv.vowel ? nv.vowel.ipa : null,
      cx: +pose.cx.toFixed(3), cy: +pose.cy.toFixed(3),
      prot: +pose.prot.toFixed(3),
    };
  },
  setTongueTip: (v) => {
    ctrl.tongueForced = v == null ? null : {
      vis: clamp(v.vis != null ? v.vis : 0, 0, 1),
      tip: clamp(v.tip != null ? v.tip : 0.5, 0, 1),
      prot: clamp(v.prot != null ? v.prot : 0.5, 0, 1),
    };
  },
  tongueCues: () => ({
    vis: ctrl.tongueCue.vis, tip: ctrl.tongueCue.tip, prot: ctrl.tongueCue.prot,
    label: ctrl.tongueCue.label, dental: ctrl.tongueCue.dental,
    forced: ctrl.tongueForced, cam: camera.on ? (camera.tongue || null) : null,
  }),
  rendererHost,
  setView: (mode) => setScale(mode === "2d" ? "tongue" : mode),
  set3dPreset: (name, instant = true) => renderer3d.setPreset(name, instant),
  set3dCutaway: (v, instant = true) => renderer3d.setCutaway(v, instant),
  setExpanded,
  setWordsMode,
  selectPair,
  replay,
  replaySeek: (sec) => { replay.seek(sec); syncReplayUi(replay.currentFrame()); },
  replaySetSpeed: (rate) => {
    replay.setSpeed(rate);
    document.querySelectorAll(".replay-speed button").forEach((x) => {
      x.classList.toggle("active", parseFloat(x.dataset.speed) === replay.speed);
    });
  },
  replayExit: () => { replay.exitReplay(); syncReplayUi(null); },
  loadDemoTake: (frames, duration = 1.2) => {
    const sr = 16000;
    const take = { duration, sampleRate: sr, audio: new Float32Array(Math.round(sr * duration)), frames };
    replay.loadTake(take);
    openReplayTake(take, false);
  },
};

/* ======================= Main render loop ======================= */
function renderLoop() {
  const now = performance.now();
  camera.smooth(ctrl.jawForced);
  const camSnap = camera.snapshot();

  if (calSession.active) {
    const st = calSession.ingest({
      now,
      audioRes: (now - lastVoicedAt < 120) ? lastAudioRes : null,
      voiceDbg: dsp.voiceDbg,
      nasalDbg: dsp.nasalDbg,
      camFeat: camera.on ? camera.rawFeat : null,
    });
    renderCalStatus(st);
  }

  ctrl.step({
    now, running, gender, targetVowel, latest, lastVoicedAt, cam: camSnap,
    cal: calibration,
    nasalScore: dsp.nasalDbg ? dsp.nasalDbg.score : null,
  });

  updateNasalityUi(now);
  updateArtReadout(now, camSnap);

  const liveState = {
    now,
    running,
    gender,
    scaleMode,
    targetVowel,
    showLabels,
    userDots,
    latest,
    lastVoicedAt,
    cal: calibration,
    art: ctrl.art,
    mode: ctrl.mode,
    velum: ctrl.nasalSmooth,
    voicing: ctrl.vibAmp,
    vibPhase: ctrl.vibPhase,
    flowPhase: ctrl.flowPhase,
    fricAmp: ctrl.fricAmp,
    consonant: ctrl.consonant,
    lipCue: ctrl.lipCue,
    tongueCue: ctrl.tongueCue,
    fusionLip: ctrl.fusionLip(camSnap),
    fusionTongue: ctrl.fusionTongue(camSnap),
    cam: camSnap,
  };

  // Record synchronized 60 fps rolling / take frames while live
  if (running && !replay.active) {
    const autoDone = replay.recordFrame(now, liveState);
    if (replay.capturing && btnCapture) {
      const sec = ((now - replay.captureStartMs) / 1000).toFixed(1);
      btnCapture.textContent = "■ " + sec + " s";
    }
    if (autoDone) {
      if (btnCapture) { btnCapture.classList.remove("capturing"); btnCapture.textContent = "● Capture"; }
      openReplayTake(autoDone, true);
    }
  }

  // Render either the interpolated slow-mo replay frame or the live frame
  if (replay.active) {
    const rf = replay.currentFrame();
    syncReplayUi(rf);
    if (rf) {
      rendererHost.render({
        ...liveState,
        latest: rf.latest,
        lastVoicedAt: rf.latest ? now : 0,
        art: rf.art,
        mode: rf.mode,
        velum: rf.velum,
        voicing: rf.voicing,
        vibPhase: rf.vibPhase,
        flowPhase: rf.flowPhase,
        fricAmp: rf.fricAmp,
        consonant: rf.consonant,
        lipCue: rf.lipCue || liveState.lipCue,
        tongueCue: rf.tongueCue || liveState.tongueCue,
        fusionLip: rf.fusionLip,
        fusionTongue: rf.fusionTongue,
      });
    }
  } else {
    rendererHost.render(liveState);
  }

  requestAnimationFrame(renderLoop);
}

requestAnimationFrame(renderLoop);
