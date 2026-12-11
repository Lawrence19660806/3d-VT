/* =======================================================================
 * Personal Voice + Front-Camera Calibration (5-second guided flow).
 *
 * Captures per-speaker anchors:
 *   1. neutral (relaxed face + room noise floor)
 *   2. /i/  ("ee" — high-front vowel + spread lips)
 *   3. /ɑ/  ("ah" — low-back/open vowel + max jaw + oral nasality baseline)
 *   4. /u/  ("oo" — high-back vowel + rounded/protruded lips, handles fronted /u/)
 *   5. /m/  ("mmm" — nasal murmur baseline + closed bilabial gap, optional)
 *
 * Persists in localStorage (`lvt_calibration_v1`) and provides:
 *   - normalizeFormantDims(d0, gender, cal): affine Bark-space normalization
 *   - normalizeCameraFeatures(feat, jaw, cal): per-face jaw/round/spread/prot
 *   - normalizeNasality(scoreG, rawVal, cal): speaker-specific oral/nasal range
 * ===================================================================== */

import { VOWELS, toBark, clamp, median, lerp } from "./constants.js";

const STORAGE_KEY = "lvt_calibration_v1";

export const CAL_STEPS = [
  {
    id: "neutral",
    title: "1. Relaxed face",
    prompt: "Stay silent with a relaxed, closed mouth looking at the camera.",
    needVoice: false,
    durationMs: 1000,
    optional: false,
  },
  {
    id: "i",
    title: "2. Say “ee” (/i/)",
    prompt: "Say “ee” as in heed (high-front tongue, gently spread lips).",
    needVoice: true,
    durationMs: 1100,
    optional: false,
  },
  {
    id: "ɑ",
    title: "3. Say “ah” (/ɑ/)",
    prompt: "Say “ah” as in hod (open jaw, low-back tongue).",
    needVoice: true,
    durationMs: 1100,
    optional: false,
  },
  {
    id: "u",
    title: "4. Say “oo” (/u/)",
    prompt: "Say “oo” as in who’d (rounded, protruded lips).",
    needVoice: true,
    durationMs: 1100,
    optional: false,
  },
  {
    id: "m",
    title: "5. Hum “mmm” (/m/)",
    prompt: "Hum “mmm” with lips gently sealed (calibrates velum & lip seal).",
    needVoice: true,
    durationMs: 1000,
    optional: true,
  },
];

/* ======================= Persistence ======================= */
export function loadCalibration() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return null;
    const obj = JSON.parse(raw);
    if (!obj || obj.version !== 1) return null;
    return obj;
  } catch (_) {
    return null;
  }
}

export function saveCalibration(cal) {
  try {
    if (!cal) localStorage.removeItem(STORAGE_KEY);
    else localStorage.setItem(STORAGE_KEY, JSON.stringify(cal));
  } catch (_) { /* private mode / storage quota */ }
}

/* ======================= Derived voice normalization ======================= */
function barkDims(f1, f2, f3) {
  const b1 = toBark(f1);
  return { h: b1, b: toBark(f2) - b1, r: f3 != null ? toBark(f3) : null };
}

function refCornerDims(gender) {
  const get = (ipa) => {
    const v = VOWELS.find(x => x.ipa === ipa)[gender];
    return barkDims(v.f1, v.f2, v.f3);
  };
  return { i: get("i"), "ɑ": get("ɑ"), u: get("u") };
}

/**
 * Computes exact 2D affine Bark-space transform mapping the speaker's corner
 * vowel triangle (/i/, /ɑ/, /u/) onto the reference triangle, plus an F3 VTL
 * shift. Maps all three corners accurately — including fronted AmE /u/ without
 * pulling /ɑ/ toward /ɔ/.
 */
export function computeVoiceTransform(cal, gender = "m") {
  if (!cal || !cal.voice) return null;
  const { i: vi, "ɑ": va, u: vu } = cal.voice;
  if (!vi || !va || !vu) return null;

  const uI = barkDims(vi.f1, vi.f2, vi.f3);
  const uA = barkDims(va.f1, va.f2, va.f3);
  const uU = barkDims(vu.f1, vu.f2, vu.f3);
  const ref = refCornerDims(gender);

  // Build 2×2 affine transform anchored at /ɑ/:
  //   du1 = uI - uA,  du2 = uU - uA  ->  dr1 = ref.i - ref.ɑ,  dr2 = ref.u - ref.ɑ
  const a11 = uI.h - uA.h, a21 = uI.b - uA.b;
  const a12 = uU.h - uA.h, a22 = uU.b - uA.b;
  const det = a11 * a22 - a12 * a21;

  const b11 = ref.i.h - ref["ɑ"].h, b21 = ref.i.b - ref["ɑ"].b;
  const b12 = ref.u.h - ref["ɑ"].h, b22 = ref.u.b - ref["ɑ"].b;
  const refDet = b11 * b22 - b12 * b21;

  // Reject degenerate/collapsed speaker triangles (e.g., user spoke same vowel 3×)
  if (!isFinite(det) || Math.abs(det) < Math.abs(refDet) * 0.22 || det * refDet <= 0) {
    return null;
  }

  // M = B * A^-1
  const inv00 = a22 / det, inv01 = -a12 / det;
  const inv10 = -a21 / det, inv11 = a11 / det;
  const m00 = clamp(b11 * inv00 + b12 * inv10, 0.45, 2.2);
  const m01 = clamp(b11 * inv01 + b12 * inv11, -0.75, 0.75);
  const m10 = clamp(b21 * inv00 + b22 * inv10, -1.2, 1.2);
  const m11 = clamp(b21 * inv01 + b22 * inv11, 0.45, 2.4);

  // F3 VTL shift (mean offset across available corners)
  const rDiffs = [];
  if (uI.r != null) rDiffs.push(ref.i.r - uI.r);
  if (uA.r != null) rDiffs.push(ref["ɑ"].r - uA.r);
  if (uU.r != null) rDiffs.push(ref.u.r - uU.r);
  const rShift = rDiffs.length
    ? clamp(rDiffs.reduce((s, x) => s + x, 0) / rDiffs.length, -1.8, 1.8)
    : 0;

  return {
    uAh: uA.h, uAb: uA.b,
    rAh: ref["ɑ"].h, rAb: ref["ɑ"].b,
    m00, m01, m10, m11,
    rShift,
  };
}

export function normalizeFormantDims(d0, gender, cal) {
  const xform = computeVoiceTransform(cal, gender);
  if (!xform) return d0;
  const dh = d0.h - xform.uAh;
  const db = d0.b - xform.uAb;
  return {
    h: xform.rAh + xform.m00 * dh + xform.m01 * db,
    b: xform.rAb + xform.m10 * dh + xform.m11 * db,
    r: d0.r != null ? d0.r + xform.rShift : null,
  };
}

/**
 * Calibrated speaker-specific camera lip/jaw mapping.
 * Resolves phone-camera dynamic range compression (where /u/ only moved raw
 * rounding to ~0.55) by anchoring directly to the user's own neutral, /i/,
 * /ɑ/, and /u/ face measurements.
 */
export function normalizeCameraLip(feat, jawRaw, gapRaw, cal) {
  const cam = cal && cal.camera;
  if (!cam || !cam.neutral) return null;
  const neu = cam.neutral;

  // Jaw opening: neutral -> /ɑ/ open jaw (maps /ɑ/ to ~0.82)
  const jawLo = neu.jaw || 0;
  const jawHi = (cam["ɑ"] && cam["ɑ"].jaw > jawLo + 0.08) ? cam["ɑ"].jaw : jawLo + 0.55;
  const jawNorm = clamp((jawRaw - jawLo) / Math.max(0.12, jawHi - jawLo) * 0.82, 0, 1);

  // Width delta relative to neutral
  const dW = (feat.width - neu.width) / Math.max(neu.width, 1e-6);

  // Rounding score: calibrated against user's /u/ if available
  let round;
  const uCam = cam.u;
  if (uCam) {
    const uRaw = -(uCam.width - neu.width) / Math.max(neu.width, 1e-6) * 1.2
      + 0.45 * (uCam.pucker - neu.pucker) + 0.25 * (uCam.funnel - neu.funnel);
    const curRaw = -dW * 1.2 + 0.45 * (feat.pucker - neu.pucker) + 0.25 * (feat.funnel - neu.funnel);
    const span = Math.max(0.10, uRaw);
    round = clamp(0.5 + 0.45 * (curRaw / span), 0, 1);
  } else {
    round = clamp(0.5 - 1.2 * dW + 0.35 * (feat.pucker - neu.pucker) + 0.2 * (feat.funnel - neu.funnel), 0, 1);
  }

  // Spreading score: calibrated against user's /i/ if available
  let spread;
  const iCam = cam.i;
  if (iCam) {
    const iRaw = (iCam.width - neu.width) / Math.max(neu.width, 1e-6) * 1.2
      + 0.40 * (iCam.stretch - neu.stretch) + 0.28 * (iCam.smile - neu.smile);
    const curRaw = dW * 1.2 + 0.40 * (feat.stretch - neu.stretch) + 0.28 * (feat.smile - neu.smile);
    const span = Math.max(0.10, iRaw);
    spread = clamp(0.5 + 0.45 * (curRaw / span), 0, 1);
  } else {
    spread = clamp(0.5 + 1.2 * dW + 0.35 * (feat.stretch - neu.stretch) + 0.25 * (feat.smile - neu.smile), 0, 1);
  }

  // Protrusion index: combine calibrated rounding with z-depth & pucker/roll
  const zTerm = clamp(16 * (feat.zRel - neu.zRel), -0.4, 0.5);
  const puckerTerm = 0.45 * (feat.pucker - neu.pucker) + 0.20 * (feat.roll - neu.roll);
  const protIdx = clamp(0.5 * round + 0.30 * clamp(0.5 + zTerm + puckerTerm, 0, 1) + 0.20 * (1 - spread), 0, 1);
  const prot = lerp(-0.08, 0.75, protIdx);

  // Gap closed floor (from neutral or /m/)
  const gapFloor = cam.m && cam.m.gap != null ? cam.m.gap : (neu.gap || 0);
  const gap = clamp(Math.max(0, gapRaw - gapFloor * 0.75), 0, 2.2);

  return { jawNorm, gap, prot, round, spread };
}

/**
 * Calibrated speaker nasality score mapping (when /ɑ/ oral + /m/ nasal captured).
 */
export function normalizeNasality(rawVal, rawScore, cal) {
  const nc = cal && cal.nasal;
  if (!nc || nc.oralScore == null || nc.nasalScore == null) return rawVal;
  const lo = nc.oralScore + 4;
  const hi = Math.max(lo + 10, nc.nasalScore);
  return clamp((rawScore - lo) / (hi - lo), 0, 1);
}

/* ======================= Guided Calibration Recorder ======================= */
export class CalibrationSession {
  constructor() {
    this.active = false;
    this.stepIdx = 0;
    this.stepStartAt = 0;
    this.collectedMs = 0;
    this.lastFrameAt = 0;
    this.buffers = {};
    this.result = null;
  }

  start(now = performance.now()) {
    this.active = true;
    this.stepIdx = 0;
    this.stepStartAt = now;
    this.collectedMs = 0;
    this.lastFrameAt = now;
    this.buffers = {};
    this.result = null;
  }

  cancel() {
    this.active = false;
  }

  currentStep() {
    return this.active ? CAL_STEPS[this.stepIdx] || null : null;
  }

  _buf(id) {
    if (!this.buffers[id]) {
      this.buffers[id] = {
        f1: [], f2: [], f3: [], rms: [], nasalScore: [],
        cam: { width: [], zRel: [], pucker: [], funnel: [], stretch: [], smile: [], roll: [], jaw: [], gap: [] },
      };
    }
    return this.buffers[id];
  }

  /**
   * Feed one frame while calibration is active.
   * Returns { active, step, progress (0..1), done, calibration? }.
   */
  ingest({ now, audioRes, voiceDbg, nasalDbg, camFeat }) {
    if (!this.active) return { active: false };
    const step = this.currentStep();
    if (!step) {
      this.active = false;
      return { active: false, done: true, calibration: this.result };
    }

    const dt = clamp(now - (this.lastFrameAt || now), 0, 120);
    this.lastFrameAt = now;
    const b = this._buf(step.id);

    const hasVoice = !!audioRes && isFinite(audioRes.f1) && isFinite(audioRes.f2);
    const shouldAccept = !step.needVoice || hasVoice;

    if (shouldAccept) {
      this.collectedMs += dt;
      if (voiceDbg && voiceDbg.rms != null) b.rms.push(voiceDbg.rms);
      if (hasVoice) {
        b.f1.push(audioRes.f1);
        b.f2.push(audioRes.f2);
        if (audioRes.f3 != null) b.f3.push(audioRes.f3);
        if (nasalDbg && nasalDbg.score != null) b.nasalScore.push(nasalDbg.score);
      }
      if (camFeat) {
        for (const k of Object.keys(b.cam)) {
          if (camFeat[k] != null && isFinite(camFeat[k])) b.cam[k].push(camFeat[k]);
        }
      }
    }

    const progress = clamp(this.collectedMs / step.durationMs, 0, 1);
    if (this.collectedMs >= step.durationMs) {
      return this._advance(now);
    }
    return { active: true, step, stepIdx: this.stepIdx, total: CAL_STEPS.length, progress, waitingVoice: step.needVoice && !hasVoice };
  }

  skipStep(now = performance.now()) {
    if (!this.active) return { active: false };
    return this._advance(now);
  }

  _advance(now) {
    this.stepIdx++;
    this.stepStartAt = now;
    this.collectedMs = 0;
    this.lastFrameAt = now;
    if (this.stepIdx >= CAL_STEPS.length) {
      this.active = false;
      this.result = this._finalize();
      return { active: false, done: true, calibration: this.result };
    }
    return {
      active: true,
      step: CAL_STEPS[this.stepIdx],
      stepIdx: this.stepIdx,
      total: CAL_STEPS.length,
      progress: 0,
    };
  }

  _finalize() {
    const voice = {};
    const camera = {};
    const nasal = {};

    const medCam = (id) => {
      const b = this.buffers[id];
      if (!b || b.cam.width.length < 3) return null;
      const out = {};
      for (const k of Object.keys(b.cam)) {
        out[k] = b.cam[k].length ? median(b.cam[k]) : 0;
      }
      return out;
    };

    for (const ipa of ["i", "ɑ", "u"]) {
      const b = this.buffers[ipa];
      if (b && b.f1.length >= 3) {
        voice[ipa] = {
          f1: Math.round(median(b.f1)),
          f2: Math.round(median(b.f2)),
          f3: b.f3.length >= 2 ? Math.round(median(b.f3)) : null,
        };
      }
    }

    for (const id of ["neutral", "i", "ɑ", "u", "m"]) {
      const c = medCam(id);
      if (c) camera[id] = c;
    }

    const bA = this.buffers["ɑ"];
    const bM = this.buffers["m"];
    if (bA && bA.nasalScore.length >= 3) nasal.oralScore = median(bA.nasalScore);
    if (bM && bM.nasalScore.length >= 3) nasal.nasalScore = median(bM.nasalScore);

    const bN = this.buffers.neutral;
    const noiseFloor = bN && bN.rms.length >= 3 ? median(bN.rms) : null;

    if (!voice.i && !voice["ɑ"] && !voice.u && !camera.neutral) return null;
    return {
      version: 1,
      createdAt: Date.now(),
      voice: (voice.i && voice["ɑ"] && voice.u) ? voice : null,
      camera: camera.neutral ? camera : null,
      nasal: (nasal.oralScore != null && nasal.nasalScore != null) ? nasal : null,
      noiseFloor,
    };
  }
}
