/* =======================================================================
 * Phase 4 — Synchronized 1–2 Word Capture, Slow-Motion Replay (0.25× /
 * 0.5× / 1×), Timeline Event Strip, and Curated ESL Minimal-Pair Sets.
 *
 * Records synchronized audio samples + 60 fps ArticulatorState snapshots
 * so learners can inspect fast 1–2 word consonant/vowel transitions in
 * slow motion or scrub frame-by-frame in both 2D and interactive 3D.
 * ===================================================================== */

import { POSE_KEYS, clamp, lerp } from "./constants.js";

/* ======================= Curated ESL Minimal-Pair Practice Sets ======================= */
export const PRACTICE_PAIRS = [
  {
    id: "very-berry",
    label: "very / berry",
    ipa: "/vɛɹi/ vs /bɛɹi/",
    targetVowel: "ɛ",
    watch: "Lips: tuck lower lip under upper teeth on “very” vs. full lip seal on “berry”.",
  },
  {
    id: "think-sink",
    label: "think / sink",
    ipa: "/θɪŋk/ vs /sɪŋk/",
    targetVowel: "ɪ",
    watch: "Tongue tip: peeks between teeth on “think” vs. grooved behind alveolar ridge on “sink”.",
  },
  {
    id: "see-she",
    label: "see / she",
    ipa: "/si/ vs /ʃi/",
    targetVowel: "i",
    watch: "Sibilant + lips: sharp alveolar hiss on “see” vs. rounded lips & backer blade on “she”.",
  },
  {
    id: "ship-sheep",
    label: "ship / sheep",
    ipa: "/ʃɪp/ vs /ʃip/",
    targetVowel: "i",
    watch: "Tongue height: looser mid-high /ɪ/ in “ship” vs. tight high-front spread /i/ in “sheep”.",
  },
  {
    id: "light-right",
    label: "light / right",
    ipa: "/laɪt/ vs /ɹaɪt/",
    targetVowel: "ɑ",
    watch: "Rhotic /ɹ/: curl tongue blade back with mild lip rounding on “right” (watch low F3).",
  },
  {
    id: "boot-book",
    label: "boot / book",
    ipa: "/but/ vs /bʊk/",
    targetVowel: "u",
    watch: "Lip rounding + height: tight protruded lips & high-back /u/ on “boot” vs. relaxed /ʊ/ on “book”.",
  },
  {
    id: "sun-some",
    label: "sun / some",
    ipa: "/sʌn/ vs /sʌm/",
    targetVowel: "ʌ",
    watch: "Velum + lips: both open the velum for nasal flow — watch lips seal shut at the end of “some”.",
  },
  {
    id: "my-boat",
    label: "my boat",
    ipa: "/maɪ boʊt/",
    targetVowel: "u",
    watch: "2-word flow: nasal /m/ seal → /aɪ/ diphthong glide → /b/ burst → rounded /oʊ/ → /t/ tap.",
  },
];

/* Encode mono Float32 PCM into a lightweight WAV Blob so <audio> can use
 * browser-native preservesPitch=true during 0.5x / 0.25x slow-motion! */
function encodeWavBlob(samples, sampleRate) {
  const n = samples.length;
  const buf = new ArrayBuffer(44 + n * 2);
  const dv = new DataView(buf);
  const wr = (off, s) => { for (let i = 0; i < s.length; i++) dv.setUint8(off + i, s.charCodeAt(i)); };
  wr(0, "RIFF");
  dv.setUint32(4, 36 + n * 2, true);
  wr(8, "WAVE");
  wr(12, "fmt ");
  dv.setUint32(16, 16, true);
  dv.setUint16(20, 1, true);
  dv.setUint16(22, 1, true);
  dv.setUint32(24, Math.round(sampleRate), true);
  dv.setUint32(28, Math.round(sampleRate) * 2, true);
  dv.setUint16(32, 2, true);
  dv.setUint16(34, 16, true);
  wr(36, "data");
  dv.setUint32(40, n * 2, true);
  let off = 44;
  for (let i = 0; i < n; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    dv.setInt16(off, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    off += 2;
  }
  return new Blob([buf], { type: "audio/wav" });
}

/* ======================= Synchronized Rolling + Take Buffer ======================= */
export class ReplayController {
  constructor({ maxSec = 12.0 } = {}) {
    this.maxSec = maxSec;
    this.rollingFrames = [];       // continuous ring of recent live frames (~maxSec)

    this.capturing = false;
    this.captureStartMs = 0;
    this.captureMaxMs = 10000;
    this.captureAudioChunks = [];
    this.captureSampleRate = 48000;
    this.captureFrames = [];

    // Frozen take ready for replay & scrubbing
    this.take = null;              // { duration, sampleRate, audio: Float32Array, frames: [] }
    this.active = false;           // true when UI is displaying replay instead of live
    this.playing = false;
    this.speed = 1.0;              // default 1× natural speed; user can switch to 0.5× / 0.25× slow-mo
    this.cursorSec = 0;            // current playback / scrub position (seconds)
    this.playStartCtxTime = 0;
    this.playStartCursor = 0;
    this.audioSrc = null;
    this.audioCtx = null;
    this.audioEl = null;
    this.audioUrl = null;
  }

  /* Push one live render-loop frame into the rolling buffer (and active take if capturing). */
  recordFrame(nowMs, snap) {
    const entry = {
      tMs: nowMs,
      art: { ...snap.art },
      mode: snap.mode,
      velum: snap.velum,
      voicing: snap.voicing,
      vibPhase: snap.vibPhase,
      flowPhase: snap.flowPhase,
      fricAmp: snap.fricAmp,
      latest: snap.latest ? {
        f1: snap.latest.f1, f2: snap.latest.f2, f3: snap.latest.f3, f0: snap.latest.f0,
      } : null,
      consonant: snap.consonant ? { ...snap.consonant } : null,
      lipCue: { ...snap.lipCue },
      tongueCue: { ...snap.tongueCue },
      fusionLip: snap.fusionLip ? { ...snap.fusionLip } : null,
      fusionTongue: snap.fusionTongue ? { ...snap.fusionTongue } : null,
    };

    this.rollingFrames.push(entry);
    const cutoff = nowMs - this.maxSec * 1000;
    while (this.rollingFrames.length > 10 && this.rollingFrames[0].tMs < cutoff) {
      this.rollingFrames.shift();
    }

    if (this.capturing) {
      this.captureFrames.push(entry);
      if (nowMs - this.captureStartMs >= this.captureMaxMs) {
        return this.finishCapture();
      }
    }
    return null;
  }

  recordAudioChunk(chunk, sampleRate) {
    if (!this.capturing) return;
    this.captureSampleRate = sampleRate || this.captureSampleRate;
    this.captureAudioChunks.push(new Float32Array(chunk));
  }

  startCapture(nowMs, sampleRate = 48000, maxMs = 10000) {
    this.stopPlayback();
    this.active = false;
    this.capturing = true;
    this.captureStartMs = nowMs;
    this.captureMaxMs = maxMs;
    this.captureSampleRate = sampleRate;
    this.captureAudioChunks = [];
    this.captureFrames = [];
  }

  captureProgress(nowMs) {
    if (!this.capturing) return 0;
    return clamp((nowMs - this.captureStartMs) / Math.max(1, this.captureMaxMs), 0, 1);
  }

  finishCapture() {
    if (!this.capturing) return null;
    this.capturing = false;
    const totalSamples = this.captureAudioChunks.reduce((s, c) => s + c.length, 0);
    const audio = new Float32Array(totalSamples);
    let off = 0;
    for (const c of this.captureAudioChunks) {
      audio.set(c, off);
      off += c.length;
    }
    return this._buildTake(audio, this.captureSampleRate, this.captureFrames, true);
  }

  /* Freeze the last `sec` seconds from the live ring buffer + rolling frames. */
  freezeFromRing(recBuf, recPos, recFilled, sampleRate, sec = 10.0) {
    if (!recBuf || !this.rollingFrames.length) return null;
    const want = Math.floor(sampleRate * sec);
    const avail = recFilled ? recBuf.length : recPos;
    const count = Math.min(want, avail);
    if (count < Math.floor(sampleRate * 0.12)) return null;

    const audio = new Float32Array(count);
    const startIdx = (recPos - count + recBuf.length) % recBuf.length;
    for (let i = 0; i < count; i++) audio[i] = recBuf[(startIdx + i) % recBuf.length];

    const durMs = (count / sampleRate) * 1000;
    const endMs = this.rollingFrames[this.rollingFrames.length - 1].tMs;
    const startMs = endMs - durMs;
    const frames = this.rollingFrames.filter(f => f.tMs >= startMs);
    return this._buildTake(audio, sampleRate, frames, false);
  }

  _buildTake(audio, sampleRate, rawFrames, autoTrim) {
    if (!rawFrames.length) return null;
    const t0 = rawFrames[0].tMs;
    let frames = rawFrames.map(f => ({ ...f, t: (f.tMs - t0) / 1000 }));
    let duration = audio.length > 0 ? audio.length / sampleRate : (frames[frames.length - 1].t || 0.5);

    // Optional auto-trim of long leading/trailing silence on explicit word capture
    if (autoTrim && frames.length > 8) {
      const isActive = (f) => f.voicing > 0.08 || f.fricAmp > 0.08 || !!f.consonant || f.mode === "vowel" || f.mode === "fric";
      let first = frames.findIndex(isActive);
      let last = -1;
      for (let i = frames.length - 1; i >= 0; i--) { if (isActive(frames[i])) { last = i; break; } }
      if (first >= 0 && last > first) {
        const sSec = Math.max(0, frames[first].t - 0.14);
        const eSec = Math.min(duration, frames[last].t + 0.18);
        if (eSec - sSec >= 0.25) {
          const sSamp = Math.floor(sSec * sampleRate);
          const eSamp = Math.min(audio.length, Math.floor(eSec * sampleRate));
          audio = audio.subarray(sSamp, eSamp);
          frames = frames.filter(f => f.t >= sSec && f.t <= eSec).map(f => ({ ...f, t: f.t - sSec }));
          duration = Math.max(0.25, eSec - sSec);
        }
      }
    }

    if (!frames.length) return null;
    if (this.audioUrl) {
      try { URL.revokeObjectURL(this.audioUrl); } catch (_) {}
      this.audioUrl = null;
    }
    this.take = { duration, sampleRate, audio, frames };
    if (audio && audio.length > 64 && typeof Blob !== "undefined" && typeof URL !== "undefined" && URL.createObjectURL) {
      try {
        this.audioUrl = URL.createObjectURL(encodeWavBlob(audio, sampleRate));
      } catch (_) {}
    }
    this.active = true;
    this.cursorSec = 0;
    this.stopPlayback();
    return this.take;
  }

  /* Load a synthetic take (for testing / demo without a live microphone). */
  loadTake(take) {
    this.stopPlayback();
    this.take = take;
    this.active = !!take;
    this.cursorSec = 0;
  }

  exitReplay() {
    this.stopPlayback();
    this.active = false;
  }

  setSpeed(rate) {
    const wasPlaying = this.playing;
    if (wasPlaying) this.pause();
    this.speed = clamp(rate, 0.25, 1.0);
    if (wasPlaying) this.play(this.audioCtx);
  }

  seek(sec) {
    if (!this.take) return;
    const wasPlaying = this.playing;
    if (wasPlaying) this.pause();
    this.cursorSec = clamp(sec, 0, this.take.duration);
    if (wasPlaying) this.play(this.audioCtx);
  }

  play(audioCtx) {
    if (!this.take) return;
    this.stopPlayback();
    if (this.cursorSec >= this.take.duration - 0.02) this.cursorSec = 0;

    this.audioCtx = audioCtx || this.audioCtx || new (window.AudioContext || window.webkitAudioContext)();
    if (this.audioCtx.state === "suspended") this.audioCtx.resume().catch(() => {});

    this.playing = true;
    this.playStartCursor = this.cursorSec;
    this.playStartCtxTime = performance.now() / 1000;

    // Prefer HTMLAudioElement with preservesPitch=true so 1x is exact real-time AND
    // 0.5x / 0.25x slow-motion preserve the speaker's natural voice pitch!
    if (this.audioUrl && typeof Audio !== "undefined") {
      try {
        const el = new Audio(this.audioUrl);
        el.preservesPitch = true;
        el.mozPreservesPitch = true;
        el.webkitPreservesPitch = true;
        el.playbackRate = this.speed;
        el.volume = 0.95;
        el.currentTime = clamp(this.cursorSec, 0, Math.max(0, this.take.duration - 0.02));
        this.audioEl = el;
        el.play().catch(() => {
          if (this.audioEl === el) this._playWebAudioFallback();
        });
        return;
      } catch (_) { /* fall through to WebAudio */ }
    }
    this._playWebAudioFallback();
  }

  _playWebAudioFallback() {
    if (!this.take || !this.take.audio || this.take.audio.length <= 64 || !this.audioCtx) return;
    try {
      const buf = this.audioCtx.createBuffer(1, this.take.audio.length, this.take.sampleRate);
      buf.copyToChannel(this.take.audio, 0);
      const src = this.audioCtx.createBufferSource();
      src.buffer = buf;
      src.playbackRate.value = this.speed;
      const g = this.audioCtx.createGain();
      g.gain.value = 0.92;
      src.connect(g);
      g.connect(this.audioCtx.destination);
      src.start(0, this.cursorSec);
      this.audioSrc = src;
    } catch (_) { /* visual-only replay fallback */ }
  }

  pause() {
    if (!this.playing) return;
    this.updateClock();
    this.stopPlayback();
  }

  stopPlayback() {
    this.playing = false;
    if (this.audioEl) {
      try { this.audioEl.pause(); } catch (_) {}
      this.audioEl = null;
    }
    if (this.audioSrc) {
      try { this.audioSrc.stop(); } catch (_) {}
      try { this.audioSrc.disconnect(); } catch (_) {}
      this.audioSrc = null;
    }
  }

  updateClock() {
    if (!this.playing || !this.take) return;
    const elapsed = (performance.now() / 1000 - this.playStartCtxTime) * this.speed;
    this.cursorSec = this.playStartCursor + elapsed;
    if (this.cursorSec >= this.take.duration) {
      this.cursorSec = this.take.duration;
      this.stopPlayback();
    }
  }

  /* Interpolated frame at current cursorSec for silky-smooth 0.25× slow-motion! */
  currentFrame() {
    if (!this.active || !this.take || !this.take.frames.length) return null;
    this.updateClock();
    const frames = this.take.frames;
    const t = this.cursorSec;
    if (t <= frames[0].t) return frames[0];
    if (t >= frames[frames.length - 1].t) return frames[frames.length - 1];

    // Binary search surrounding frames
    let lo = 0, hi = frames.length - 1;
    while (lo + 1 < hi) {
      const mid = (lo + hi) >> 1;
      if (frames[mid].t <= t) lo = mid; else hi = mid;
    }
    const a = frames[lo], b = frames[hi];
    const span = Math.max(1e-6, b.t - a.t);
    const u = clamp((t - a.t) / span, 0, 1);

    const art = {};
    for (const k of POSE_KEYS) art[k] = lerp(a.art[k] || 0, b.art[k] || 0, u);
    const base = u < 0.5 ? a : b;
    return {
      ...base,
      art,
      velum: lerp(a.velum, b.velum, u),
      voicing: lerp(a.voicing, b.voicing, u),
      vibPhase: lerp(a.vibPhase, b.vibPhase, u),
      flowPhase: lerp(a.flowPhase, b.flowPhase, u),
      fricAmp: lerp(a.fricAmp, b.fricAmp, u),
    };
  }
}

/* ======================= Timeline Event Strip Drawer ======================= */
export function drawReplayTimeline(canvasEl, take, cursorSec) {
  if (!canvasEl || !take || !take.frames.length) return;
  const ctx = canvasEl.getContext("2d");
  const w = canvasEl.width, h = canvasEl.height;
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = "#f1f5f9";
  ctx.fillRect(0, 0, w, h);

  const dur = Math.max(0.05, take.duration);
  const frames = take.frames;
  for (let i = 0; i < frames.length; i++) {
    const f = frames[i];
    const x0 = (f.t / dur) * w;
    const x1 = ((i + 1 < frames.length ? frames[i + 1].t : dur) / dur) * w;
    const bw = Math.max(1.5, x1 - x0);

    // Band color by dominant speech event
    let col = null;
    if (f.consonant && (f.consonant.ipa === "f" || f.consonant.ipa === "v" || f.consonant.ipa === "m" || f.consonant.ipa === "p" || f.consonant.ipa === "b" || f.consonant.ipa === "t" || f.consonant.ipa === "k")) {
      col = "#8b5cf6"; // violet: anterior / stop consonant
    } else if (f.velum > 0.30) {
      col = "#d97706"; // amber: nasal / velum open
    } else if (f.fricAmp > 0.25) {
      col = "#0e8fa0"; // teal: fricative / sibilant / dental
    } else if (f.voicing > 0.15 || f.mode === "vowel") {
      col = "#fb7185"; // rose: voiced vowel
    }
    if (col) {
      const amp = Math.max(0.35, f.voicing, f.fricAmp, f.velum, f.consonant ? 0.8 : 0);
      const bh = Math.round(h * clamp(amp, 0.3, 0.92));
      ctx.fillStyle = col;
      ctx.fillRect(x0, h - bh, bw, bh);
    }
  }

  // Playhead cursor line
  const cx = clamp((cursorSec / dur) * w, 1, w - 1);
  ctx.fillStyle = "#1d4ed8";
  ctx.fillRect(cx - 1.5, 0, 3, h);
}
