/* =======================================================================
 * Acoustic-visual fusion, formant → posture mapping, and cue trackers.
 *
 * Pure mapping functions (poseFromFormants, nearestVowel, fricationCue,
 * dentalCue, lipRoundMeas, etc.) are exported cleanly alongside the
 * ArticulationController that manages per-frame smoothing and state.
 * ===================================================================== */

import {
  VOWELS, POSE_KEYS, REST_POSE, VOWEL_POSE,
  S_POSE, SH_POSE, TH_POSE, F_POSE, M_POSE, T_POSE, K_POSE, R_POSE,
  toBark, clamp, lerp, median,
} from "./constants.js";
import { normalizeFormantDims, normalizeNasality } from "./calibration.js";

/* ======================= Whitened Bark formant space ======================= */
export const F3_W = 0.55;

export function formantDims(f1, f2, f3) {
  const b1 = toBark(f1);
  return { h: b1, b: toBark(f2) - b1, r: f3 != null ? toBark(f3) : null };
}

const dimScale = { m: null, w: null };
export function getDimScale(g) {
  if (!dimScale[g]) {
    const rows = VOWELS.map(v => formantDims(v[g].f1, v[g].f2, v[g].f3));
    const sd = (k) => {
      const vals = rows.map(d => d[k]);
      const mu = vals.reduce((s, x) => s + x, 0) / vals.length;
      return Math.sqrt(vals.reduce((s, x) => s + (x - mu) * (x - mu), 0) / vals.length) || 1;
    };
    dimScale[g] = { h: sd("h"), b: sd("b"), r: sd("r") };
  }
  return dimScale[g];
}

export function formantDist(d0, d, sd) {
  let dd = Math.pow((d0.h - d.h) / sd.h, 2) + Math.pow((d0.b - d.b) / sd.b, 2);
  if (d0.r != null && d.r != null) dd += Math.pow(F3_W * (d0.r - d.r) / sd.r, 2);
  return Math.sqrt(dd);
}

/* ======================= Lip fusion & /u/ rescue constants ======================= */
export const VOWEL_ROUND = {
  "i": 0.40, "ɪ": 0.45, "ɛ": 0.50, "æ": 0.50, "ɑ": 0.50,
  "ɔ": 0.80, "ʊ": 0.88, "u": 1.00, "ʌ": 0.50, "ɝ": 0.50,
};
export const FRONT_SPREAD = new Set(["i", "ɪ", "ɛ", "æ"]);
export const BACK_ROUNDED = new Set(["u", "ʊ", "ɔ"]);

export const LIP_K1 = 0.05;
export const LIP_K2 = 0.15;
export const LIP_K3 = 0.10;
export const LIP_PRIOR = 7.5;
export const LIP_FRONT_PEN = 1.35;
export const LIP_ROUND_PULL = 1.10;
export const LIP_HIGH_F1 = 580;
export const LIP_FRONT_F2 = 2100;
export const LIP_BACK_F2 = 1600;

export const U_RESCUE_F1 = 450;
export const U_RESCUE_F2_FULL = 1800;
export const U_RESCUE_F2_MAX = 2000;
export const U_RESCUE_BLEND = 0.92;
export const U_RESCUE_ROUND = 0.55;
export const U_RESCUE_SPREAD = 0.42;
export const U_RESCUE_FLOOR = 0.85;

export function lipRoundMeas(lip) {
  if (!lip || !isFinite(lip.round) || !isFinite(lip.spread)) return null;
  return clamp(0.5 + (lip.round - lip.spread), 0, 1);
}

export function acousticRoundVs(ipa, f1, f2, f3, f4, gender = "m") {
  if (f1 == null || f2 == null) return null;
  const v = VOWELS.find(x => x.ipa === ipa);
  if (!v) return null;
  const ref = gender === "m" ? v.m : v.w;
  const z = (x, i) => (x != null && ref.sd[i - 1] > 0
    ? clamp((x - ref[["", "f1", "f2", "f3", "f4"][i]]) / ref.sd[i - 1], -4, 4) : null);
  const z2 = z(f2, 2);
  const z3 = ipa === "ɝ" ? null : z(f3, 3);
  if (z2 == null) return null;
  return clamp(0.5 - (0.7 * (z3 != null ? z3 : 0) + 0.3 * z2) / 3, 0, 1);
}

export function effectiveRound(lip, f1, f2, f3, gender = "m", lipCueR = null) {
  const camR = lipRoundMeas(lip);
  const acNearest = (lipCueR != null && isFinite(lipCueR)) ? lipCueR : null;
  const acI = (f1 != null) ? acousticRoundVs("ɪ", f1, f2, f3, null, gender) : null;
  const acVals = [acNearest, acI].filter(x => x != null);
  const acR = acVals.length ? Math.max(...acVals) : null;
  if (camR != null && camR < U_RESCUE_SPREAD) return camR;
  if (acR != null && acR < U_RESCUE_SPREAD && (camR == null || camR < 0.58)) return acR;
  let R = null;
  if (camR != null) R = camR;
  if (acR != null) R = R == null ? acR : Math.max(R, acR);
  return R;
}

export function uRescueStrength(f1, f2, lip, f3, gender = "m", lipCueR = null) {
  if (f1 == null || !isFinite(f1) || f1 >= U_RESCUE_F1) return 0;
  if (f2 != null && isFinite(f2) && f2 >= U_RESCUE_F2_MAX) return 0;
  const R = effectiveRound(lip, f1, f2, f3, gender, lipCueR);
  if (R == null || R < U_RESCUE_ROUND) return 0;
  const rStr = clamp((R - U_RESCUE_ROUND) / 0.30, 0, 1);
  const hStr = clamp((U_RESCUE_F1 - f1) / (U_RESCUE_F1 - 320), 0, 1);
  const bStr = (f2 == null || !isFinite(f2)) ? 1
    : clamp((U_RESCUE_F2_MAX - f2) / (U_RESCUE_F2_MAX - U_RESCUE_F2_FULL), 0, 1);
  let s = rStr * hStr * Math.max(bStr, 0.75);
  if (s > 0 && (f2 == null || f2 <= U_RESCUE_F2_FULL)) s = Math.max(s, U_RESCUE_FLOOR * rStr);
  return s;
}

export function lipHeightGate(f1) {
  if (f1 == null || !isFinite(f1)) return 1;
  return clamp((LIP_HIGH_F1 - f1) / (LIP_HIGH_F1 - 400), 0, 1);
}

export function lipBacknessGate(f2) {
  if (f2 == null || !isFinite(f2)) return 1;
  return clamp((LIP_FRONT_F2 - f2) / (LIP_FRONT_F2 - LIP_BACK_F2), 0, 1);
}

export function lipGate(f1, f2) {
  return lipHeightGate(f1) * lipBacknessGate(f2);
}

export function refFormants(ref, ipa, lip) {
  const R = lipRoundMeas(lip);
  if (R == null) return [ref.f1, ref.f2, ref.f3];
  const dR = Math.min(0, R - VOWEL_ROUND[ipa]);
  return [
    ref.f1 * (1 - LIP_K1 * dR),
    ref.f2 * (1 - LIP_K2 * dR),
    ipa === "ɝ" ? ref.f3 : ref.f3 * (1 - LIP_K3 * dR),
  ];
}

export function vowelDist(d0, ref, ipa, lip, sd, f1, f2) {
  let d = formantDist(d0, formantDims(...refFormants(ref, ipa, lip)), sd);
  const R = lipRoundMeas(lip);
  if (R == null) return d;
  const g = lipGate(f1, f2);
  if (R > 0.65 && FRONT_SPREAD.has(ipa)) {
    d += LIP_FRONT_PEN * ((R - 0.65) / 0.35) * Math.max(g, 0.35);
  }
  if (R > 0.70 && g > 0 && BACK_ROUNDED.has(ipa)) {
    const roundness = Math.max(0, VOWEL_ROUND[ipa] - 0.55);
    d -= LIP_ROUND_PULL * ((R - 0.70) / 0.30) * g * roundness;
    if (ipa === "u" && R >= 0.85) {
      d -= 0.40 * g * ((R - 0.85) / 0.15);
    }
    d = Math.max(0.04, d);
  }
  return d;
}

export function vowelWeight(d, ipa, lip, f1, f2) {
  let w = 1 / (d * d * d + 0.01);
  const R = lipRoundMeas(lip);
  if (R != null) {
    const g = lipGate(f1, f2);
    const t = Math.max(0, R - 0.50) * g;
    const s = t + 1.2 * t * t;
    w *= (1 + LIP_PRIOR * s * Math.max(0, VOWEL_ROUND[ipa] - 0.55));
    w /= (1 + LIP_PRIOR * s * Math.max(0, 0.55 - VOWEL_ROUND[ipa]));
  }
  return w;
}

export function blendPose(a, b, t) {
  const out = {};
  for (const k of POSE_KEYS) out[k] = lerp(a[k], b[k], t);
  return out;
}

export function nearestVowel(f1, f2, f3, lip, gender = "m", lipCueR = null, cal = null) {
  const hasVoiceCal = !!(cal && cal.voice);
  const d0 = normalizeFormantDims(formantDims(f1, f2, f3), gender, cal);
  const sd = getDimScale(gender);
  let best = null, bestD = Infinity, bestHz = 0;
  for (const v of VOWELS) {
    const ref = gender === "m" ? v.m : v.w;
    const d = vowelDist(d0, ref, v.ipa, lip, sd, f1, f2);
    const dHz = Math.hypot(f1 - ref.f1, f2 - ref.f2);
    if (d < bestD) { bestD = d; best = v; bestHz = dHz; }
  }
  // When personal voice calibration is active, the user's own /u/ is already
  // anchored directly onto reference /u/ in Bark space — no hard rescue needed.
  if (!hasVoiceCal && uRescueStrength(f1, f2, lip, f3, gender, lipCueR) >= 0.25) {
    const u = VOWELS.find(v => v.ipa === "u");
    if (u) {
      const ref = gender === "m" ? u.m : u.w;
      return { vowel: u, dist: Math.hypot(f1 - ref.f1, f2 - ref.f2) };
    }
  }
  return { vowel: best, dist: bestHz };
}

export function poseFromFormants(f1, f2, f3, lip, gender = "m", lipCueR = null, cal = null) {
  const hasVoiceCal = !!(cal && cal.voice);
  const d0 = normalizeFormantDims(formantDims(f1, f2, f3), gender, cal);
  const sd = getDimScale(gender);
  const out = {}; let wsum = 0;
  for (const k of POSE_KEYS) out[k] = 0;
  for (const v of VOWELS) {
    const ref = gender === "m" ? v.m : v.w;
    const d = vowelDist(d0, ref, v.ipa, lip, sd, f1, f2);
    const w = vowelWeight(d, v.ipa, lip, f1, f2);
    const ps = VOWEL_POSE[v.ipa];
    for (const k of POSE_KEYS) out[k] += w * ps[k];
    wsum += w;
  }
  for (const k of POSE_KEYS) out[k] /= wsum;
  if (!hasVoiceCal) {
    const uStr = uRescueStrength(f1, f2, lip, f3, gender, lipCueR);
    if (uStr > 0) return blendPose(out, VOWEL_POSE.u, U_RESCUE_BLEND * uStr);
  }
  return out;
}

/* ======================= Consonant & frication heuristics (Phase 3) ======================= */
export const FRIC_ZCR_MIN = 0.34;
export const FRIC_RMS_MIN = 0.010;

export function fricationCue(d, noiseFloor = 0.002) {
  if (!d || d.rms == null) return null;
  if (d.rms < Math.max(FRIC_RMS_MIN, 3 * noiseFloor)) return null;
  const hasSpec = d.centroid != null && d.centroid > 0 && d.hiRatio != null;
  const zcrOk = d.zcr != null && d.zcr >= FRIC_ZCR_MIN;
  const specOk = hasSpec && d.hiRatio >= 0.36 && d.centroid >= 2600;
  if (!zcrOk && !specOk) return null;
  const zSharp = d.zcr != null ? clamp((d.zcr - 0.42) / 0.2, 0, 1) : 0.5;
  if (hasSpec) {
    const cSharp = clamp((d.centroid - 2800) / 3000, 0, 1);
    return clamp(0.65 * cSharp + 0.35 * zSharp, 0, 1); // 0 = /ʃ/, 1 = /s/
  }
  return zSharp;
}

export function dentalCue(d, noiseFloor = 0.002) {
  if (!d || d.zcr == null || d.rms == null) return null;
  if (d.zcr < 0.08 || d.zcr >= FRIC_ZCR_MIN) return null;
  const floor = Math.max(0.0035, 2.5 * noiseFloor);
  if (d.rms < floor || d.rms >= FRIC_RMS_MIN * 1.4) return null;
  return clamp((FRIC_ZCR_MIN - d.zcr) / 0.16, 0, 1)
       * clamp((d.rms - floor) / (FRIC_RMS_MIN - floor), 0, 1);
}

/* Stop release burst classifier (/t, d/ vs /k, g/ vs /p, b/) from spectral moments. */
export function stopBurstCue(d, noiseFloor = 0.002) {
  if (!d || !d.burst || d.rms == null) return null;
  if (d.rms < Math.max(0.014, 3.5 * noiseFloor)) return null;
  const c = d.centroid || 0;
  const sp = d.spread || 2500;
  if (c >= 3800) return { place: "t", label: "/t, d/ alveolar burst", centroid: c };
  if (c >= 1300 && c < 3800 && sp < 2100) return { place: "k", label: "/k, g/ velar burst", centroid: c };
  return { place: "p", label: "/p, b/ labial burst", centroid: c };
}

/* Rhotic /ɹ/ cue from low F3 (speaker-calibrated when voice anchors exist). */
export function rhoticScore(f3, gender = "m", cal = null) {
  if (f3 == null || !isFinite(f3)) return 0;
  let refF3 = gender === "m" ? 2550 : 2900;
  if (cal && cal.voice) {
    const f3s = [cal.voice.i && cal.voice.i.f3, cal.voice["ɑ"] && cal.voice["ɑ"].f3]
      .filter(x => x != null && isFinite(x));
    if (f3s.length) refF3 = f3s.reduce((s, x) => s + x, 0) / f3s.length;
  }
  const thresh = refF3 - 480;   // onset ~2070 Hz (m) / ~2420 Hz (w)
  return clamp((thresh - f3) / 420, 0, 1);
}

export function cueLabel(cur, v, hi, lo) {
  if (cur === hi && v > 0.55) return hi;
  if (cur === lo && v < 0.45) return lo;
  if (v > 0.65) return hi;
  if (v < 0.35) return lo;
  return "neutral";
}

/* ======================= Articulation state controller ======================= */
export class ArticulationController {
  constructor() {
    this.art = { ...REST_POSE };
    this.mode = "rest";
    this.lastT = 0;

    this.poseForced = null;
    this.lipForced = null;
    this.tongueForced = null;
    this.anteriorForced = null;   // test hook: { bilabial, labiodental }
    this.jawForced = null;
    this.nasalForced = null;

    this.vibPhase = 0;
    this.vibAmp = 0;
    this.nasalRaw = 0;
    this.nasalSmooth = 0;
    this.flowPhase = 0;

    this.lastFricAt = 0;
    this.fricSharp = 0;
    this.fricAmp = 0;
    this.lastDentalAt = 0;
    this.lastBurstAt = 0;
    this.lastBurstPlace = null;
    this.consonant = null;        // active consonant tag { ipa, label, source }
    this.noiseFloor = 0.002;

    this.lipCue = { r: null, p: null, rLabel: "—", pLabel: "—", hist: [] };
    this.tongueCue = { vis: null, tip: null, prot: null, label: "—", dental: false, hist: [] };
  }

  acousticLipProxy() {
    if (this.lipCue.r == null || !isFinite(this.lipCue.r)) return null;
    return { round: clamp(this.lipCue.r, 0, 1), spread: clamp(1 - this.lipCue.r, 0, 1) };
  }

  fusionLip(cam) {
    if (this.lipForced) return this.lipForced;
    if (cam && cam.on && cam.landmarks && cam.lip) {
      const R = lipRoundMeas(cam.lip);
      if (R != null && R >= 0.38 && R <= 0.62) {
        const ac = this.acousticLipProxy();
        if (ac && (this.lipCue.r >= U_RESCUE_ROUND || this.lipCue.r <= U_RESCUE_SPREAD)) {
          return ac;
        }
      }
      return cam.lip;
    }
    return this.acousticLipProxy();
  }

  fusionTongue(cam) {
    return this.tongueForced || (cam && cam.on && cam.tongue ? cam.tongue : null);
  }

  fusionAnterior(cam) {
    return this.anteriorForced || (cam && cam.on && cam.anterior ? cam.anterior : null);
  }

  ingestUnvoiced(voiceDbg, now) {
    if (voiceDbg && voiceDbg.rms != null) {
      this.noiseFloor += (voiceDbg.rms - this.noiseFloor) *
        (voiceDbg.rms < this.noiseFloor ? 0.25 : 0.002);
    }
    const fric = fricationCue(voiceDbg, this.noiseFloor);
    if (fric != null) {
      this.lastFricAt = now;
      this.fricSharp += (fric - this.fricSharp) * 0.5;
    }
    if (dentalCue(voiceDbg, this.noiseFloor) != null) {
      this.lastDentalAt = now;
    }
    const burst = stopBurstCue(voiceDbg, this.noiseFloor);
    if (burst) {
      this.lastBurstAt = now;
      this.lastBurstPlace = burst.place;
    }
  }

  updateNoiseFloor(rms) {
    if (rms != null) {
      this.noiseFloor += (rms - this.noiseFloor) * (rms < this.noiseFloor ? 0.25 : 0.002);
    }
  }

  step({ now, running, gender, targetVowel, latest, lastVoicedAt, cam, cal = null, nasalScore = null }) {
    const dt = clamp((now - (this.lastT || now)) / 1000, 0, 0.1);
    this.lastT = now;

    // 1) Articulator posture (Phase 3 multimodal vowel + consonant engine)
    const voiced = !!latest && (now - lastVoicedAt < 140);
    const tt0 = this.fusionTongue(cam);
    const ant = this.fusionAnterior(cam);
    const dentalNow = now - this.lastDentalAt < 180 && !!tt0 && tt0.vis > 0.35;
    const labiodentalNow = !!ant && ant.labiodental > 0.50 &&
      (now - this.lastDentalAt < 180 || now - this.lastFricAt < 140 || (voiced && (latest.hiRatio || 0) > 0.14));
    const bilabialNow = !!ant && ant.bilabial > 0.55 &&
      ((voiced && this.nasalSmooth > 0.25) || (now - this.lastBurstAt < 110));
    const voicedSib = voiced && (latest.hiRatio || 0) > 0.36 && (latest.centroid || 0) > 2700;
    const burstNow = !voiced && (now - this.lastBurstAt < 95) && !!this.lastBurstPlace;

    let tgt = null, tau = 0.048;
    this.consonant = null;

    if (this.poseForced) {
      tgt = this.poseForced; this.mode = "forced";
    } else if (labiodentalNow) {
      tgt = F_POSE; tau = 0.04; this.mode = "fric";
      this.consonant = { ipa: voiced ? "v" : "f", label: voiced ? "/v/ labiodental" : "/f/ labiodental", source: "camera+audio" };
    } else if (bilabialNow) {
      tgt = M_POSE; tau = 0.04; this.mode = voiced ? "vowel" : "fric";
      const isNasal = voiced && this.nasalSmooth > 0.25;
      this.consonant = {
        ipa: isNasal ? "m" : (voiced ? "b" : "p"),
        label: isNasal ? "/m/ bilabial nasal" : "/p, b/ bilabial stop",
        source: "camera+audio",
      };
    } else if (dentalNow) {
      tgt = TH_POSE; tau = 0.045; this.mode = "fric";
      this.consonant = { ipa: voiced ? "ð" : "θ", label: voiced ? "/ð/ dental" : "/θ/ dental", source: "camera+audio" };
    } else if (voicedSib) {
      const sSharp = clamp(((latest.centroid || 4500) - 2800) / 3000, 0, 1);
      this.fricSharp += (sSharp - this.fricSharp) * 0.5;
      tgt = blendPose(SH_POSE, S_POSE, this.fricSharp); tau = 0.045; this.mode = "fric";
      this.consonant = { ipa: this.fricSharp > 0.5 ? "z" : "ʒ", label: this.fricSharp > 0.5 ? "/z/ voiced sibilant" : "/ʒ/ postalveolar", source: "acoustic" };
    } else if (voiced) {
      tgt = poseFromFormants(latest.f1, latest.f2, latest.f3, this.fusionLip(cam), gender, this.lipCue.r, cal);
      const rSc = rhoticScore(latest.f3, gender, cal);
      if (rSc > 0.30) {
        tgt = blendPose(tgt, R_POSE, 0.78 * rSc);
        if (rSc > 0.55) this.consonant = { ipa: "ɹ", label: "/ɹ/ rhotic (low F3)", source: "acoustic" };
      }
      this.mode = "vowel";
    } else if (now - this.lastFricAt < 110) {
      tgt = blendPose(SH_POSE, S_POSE, this.fricSharp); tau = 0.045; this.mode = "fric";
      this.consonant = { ipa: this.fricSharp > 0.5 ? "s" : "ʃ", label: this.fricSharp > 0.5 ? "/s/ alveolar sibilant" : "/ʃ/ postalveolar", source: "acoustic" };
    } else if (burstNow) {
      const place = (ant && ant.bilabial > 0.45) ? "p" : this.lastBurstPlace;
      tgt = place === "t" ? T_POSE : place === "k" ? K_POSE : M_POSE;
      tau = 0.035; this.mode = "fric";
      this.consonant = {
        ipa: place,
        label: place === "t" ? "/t, d/ alveolar burst" : place === "k" ? "/k, g/ velar burst" : "/p, b/ labial burst",
        source: (ant && ant.bilabial > 0.45) ? "camera+audio" : "acoustic",
      };
    } else if (!running && targetVowel) {
      tgt = VOWEL_POSE[targetVowel]; tau = 0.12; this.mode = "demo";
    } else if (Math.max(lastVoicedAt, this.lastFricAt, this.lastBurstAt) > 0 &&
               now - Math.max(lastVoicedAt, this.lastFricAt, this.lastBurstAt) < 220) {
      this.mode = "hold";
    } else {
      tgt = REST_POSE; tau = 0.16; this.mode = "rest";
    }

    if (tgt) {
      if (this.jawForced != null) {
        tgt = { ...tgt, jaw: 1 + 11 * this.jawForced };
        tgt.gap = Math.max(tgt.gap, 1.45 * this.jawForced);
      } else if (cam && cam.on && cam.landmarks) {
        tgt = { ...tgt, jaw: 1 + 11 * clamp(cam.jaw / 0.7, 0, 1) };
        if (cam.lip) { tgt.gap = cam.lip.gap; tgt.prot = cam.lip.prot; }
      }
      if (ant && ant.labiodental > 0.35 && this.mode !== "forced") {
        tgt = { ...tgt, lipTuck: Math.max(tgt.lipTuck || 0, ant.labiodental) };
      }
      if (this.lipForced) {
        if (this.lipForced.gap != null) tgt.gap = this.lipForced.gap;
        if (this.lipForced.prot != null) tgt.prot = this.lipForced.prot;
        if (this.lipForced.lipTuck != null) tgt.lipTuck = this.lipForced.lipTuck;
      }
      const tt = this.mode === "forced" ? null : this.fusionTongue(cam);
      if (tt && tt.vis > 0.25) {
        const v = clamp((tt.vis - 0.25) / 0.5, 0, 1);
        tgt = {
          ...tgt,
          tx: lerp(tgt.tx, 0.48, 0.55 * v * clamp(tt.prot, 0, 1)),
          ty: lerp(tgt.ty, -1.15, 0.55 * v * clamp(tt.tip, 0, 1)),
        };
      }
      const k = 1 - Math.exp(-dt / tau);
      for (const key of POSE_KEYS) {
        const tv = tgt[key] != null ? tgt[key] : 0;
        this.art[key] += (tv - this.art[key]) * k;
      }
    }

    this.fricAmp += ((this.mode === "fric" ? 1 : 0) - this.fricAmp) * (1 - Math.exp(-dt / 0.045));
    if (this.fricAmp < 0.002) this.fricAmp = 0;

    // 2) Nasality / velum (speaker-calibrated when /ɑ/ + /m/ anchors exist)
    const voicedNas = !!latest && (now - lastVoicedAt < 150);
    let nasTgt;
    if (this.nasalForced != null) nasTgt = this.nasalForced;
    else if (voicedNas && latest.nasal != null) {
      nasTgt = (nasalScore != null && cal && cal.nasal)
        ? normalizeNasality(latest.nasal, nasalScore, cal)
        : latest.nasal;
    } else nasTgt = 0;
    this.nasalRaw = nasTgt;
    const kn = nasTgt > this.nasalSmooth ? 0.18 : 0.10;
    this.nasalSmooth += (nasTgt - this.nasalSmooth) * kn;
    if (this.nasalSmooth < 0.002) this.nasalSmooth = 0;
    this.flowPhase = now * 0.045;

    // 3) Vocal-fold vibration
    const voicedVib = !!latest && (now - lastVoicedAt < 120);
    const conf = latest && latest.pitch != null ? latest.pitch : 0.6;
    const vibTgt = voicedVib ? clamp(0.25 + 0.75 * conf, 0, 1) : 0;
    this.vibAmp += (vibTgt - this.vibAmp) * 0.25;
    if (this.vibAmp < 0.001) this.vibAmp = 0;
    if (voicedVib) {
      const f0 = (latest && latest.f0) || 120;
      const rate = clamp(f0 / 18, 5, 12);
      this.vibPhase += 2 * Math.PI * rate / 60;
      if (this.vibPhase > Math.PI * 2) this.vibPhase -= Math.PI * 2;
    }

    // 4) Lip z-score cues
    this.updateLipCues(now, latest, lastVoicedAt, gender, cam, cal);

    // 5) Camera tongue-tip cues
    this.updateTongueCues(now, cam);
  }

  updateLipCues(now, latest, lastVoicedAt, gender, cam, cal = null) {
    const voiced = !!latest && (now - lastVoicedAt < 400);
    if (!voiced || !latest) {
      this.lipCue.hist = [];
      return;
    }
    const { vowel } = nearestVowel(latest.f1, latest.f2, latest.f3, this.fusionLip(cam), gender, this.lipCue.r, cal);
    if (!vowel) return;
    const ref = gender === "m" ? vowel.m : vowel.w;
    const z = (x, i) => (x != null && ref.sd[i - 1] > 0
      ? clamp((x - ref[["", "f1", "f2", "f3", "f4"][i]]) / ref.sd[i - 1], -4, 4) : null);
    const z2 = z(latest.f2, 2);
    const z3 = vowel.ipa === "ɝ" ? null : z(latest.f3, 3);
    const z4 = z(latest.f4, 4);
    const r = clamp(0.5 - (0.7 * (z3 != null ? z3 : 0) + 0.3 * z2) / 3, 0, 1);
    const zs = [z2, z3, z4].filter(x => x != null);
    const p = zs.length ? clamp(0.5 - (zs.reduce((s, x) => s + x, 0) / zs.length) / 3, 0, 1) : 0.5;
    this.lipCue.hist.push({ r, p });
    if (this.lipCue.hist.length > 5) this.lipCue.hist.shift();
    const mr = median(this.lipCue.hist.map(h => h.r));
    const mp = median(this.lipCue.hist.map(h => h.p));
    this.lipCue.r = mr;
    this.lipCue.p = mp;
    this.lipCue.rLabel = cueLabel(this.lipCue.rLabel, mr, "rounded", "spread");
    this.lipCue.pLabel = cueLabel(this.lipCue.pLabel, mp, "protruded", "retracted");
  }

  updateTongueCues(now, cam) {
    const t = this.fusionTongue(cam);
    const dental = now - this.lastDentalAt < 180 && !!t && t.vis > 0.35;
    this.tongueCue.dental = dental;
    if (!t || t.vis <= 0.05) {
      this.tongueCue.hist = [];
      this.tongueCue.vis = t ? t.vis : null;
      this.tongueCue.tip = this.tongueCue.prot = null;
      this.tongueCue.label = dental ? "possible · th (acoustic only)"
        : (cam && cam.on) ? "occluded / hidden" : "—";
      return;
    }
    this.tongueCue.hist.push({ v: t.vis, h: t.tip, p: t.prot });
    if (this.tongueCue.hist.length > 5) this.tongueCue.hist.shift();
    const med = (k) => median(this.tongueCue.hist.map(h => h[k]));
    this.tongueCue.vis = med("v");
    this.tongueCue.tip = med("h");
    this.tongueCue.prot = med("p");
    this.tongueCue.label = dental ? "visible · dental (th)"
      : this.tongueCue.vis > 0.45
        ? "visible · tip " + (this.tongueCue.tip > 0.6 ? "high" : this.tongueCue.tip > 0.3 ? "mid" : "low")
        : "barely visible";
  }
}
