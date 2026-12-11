/* =======================================================================
 * Reference data, tunable constants, articulatory prototypes, and helpers.
 *
 * Reference data — Hillenbrand, Getty, Clark & Wheeler (1995).
 * "Acoustic characteristics of American English vowels", JASA 97:3099–3111.
 * Mean F1/F2 (Hz) for men (45) and women (48), /hVd/ context. Mean F3/F4 and the
 * within-vowel SDs `sd = [σF1, σF2, σF3, σF4]` are from the Hillenbrand archive
 * (vowdata.ds) — see articulation-acoustics.md §8.
 * ===================================================================== */

export const VOWELS = [
  { ipa: "i",  word: "heed",  m: { f1: 342, f2: 2322, f3: 3001, f4: 3658, sd: [28, 136, 201, 218] }, w: { f1: 437, f2: 2761, f3: 3373, f4: 4353, sd: [41, 147, 237, 420] } },
  { ipa: "ɪ",  word: "hid",   m: { f1: 427, f2: 2034, f3: 2687, f4: 3628, sd: [31, 122, 129, 207] }, w: { f1: 483, f2: 2365, f3: 3057, f4: 4333, sd: [34, 149, 190, 303] } },
  { ipa: "ɛ",  word: "head",  m: { f1: 580, f2: 1799, f3: 2604, f4: 3699, sd: [41, 117, 139, 256] }, w: { f1: 731, f2: 2058, f3: 2953, f4: 4312, sd: [74, 143, 189, 384] } },
  { ipa: "æ",  word: "had",   m: { f1: 588, f2: 1952, f3: 2595, f4: 3642, sd: [42, 133, 137, 292] }, w: { f1: 669, f2: 2349, f3: 2973, f4: 4315, sd: [69, 159, 200, 368] } },
  { ipa: "ɑ",  word: "hod",   m: { f1: 768, f2: 1333, f3: 2535, f4: 3684, sd: [62, 111, 149, 265] }, w: { f1: 936, f2: 1551, f3: 2832, f4: 4291, sd: [97, 125, 177, 401] } },
  { ipa: "ɔ",  word: "hawed", m: { f1: 652, f2: 997,  f3: 2521, f4: 3520, sd: [34, 66, 179, 214] }, w: { f1: 781, f2: 1136, f3: 2824, f4: 3946, sd: [75, 129, 212, 250] } },
  { ipa: "ʊ",  word: "hood",  m: { f1: 469, f2: 1122, f3: 2435, f4: 3401, sd: [28, 97, 127, 227] }, w: { f1: 519, f2: 1225, f3: 2829, f4: 4061, sd: [41, 145, 183, 244] } },
  { ipa: "u",  word: "who'd", m: { f1: 378, f2: 997,  f3: 2355, f4: 3378, sd: [33, 113, 133, 294] }, w: { f1: 459, f2: 1105, f3: 2735, f4: 4116, sd: [39, 205, 140, 335] } },
  { ipa: "ʌ",  word: "hud",   m: { f1: 623, f2: 1200, f3: 2548, f4: 3564, sd: [30, 87, 142, 212] }, w: { f1: 753, f2: 1426, f3: 2901, f4: 4133, sd: [58, 115, 173, 283] } },
  { ipa: "ɝ",  word: "heard", m: { f1: 474, f2: 1379, f3: 1711, f4: 3335, sd: [29, 78, 108, 279] }, w: { f1: 586, f2: 1718, f3: 1930, f4: 3914, sd: [45, 126, 131, 367] } },
];

/* ======================= Tunable DSP & tracker constants ======================= */
export const F1_MIN = 200;
export const F1_MAX = 1000;
export const F2_MIN = 600;
export const F2_MAX = 3000;
export const PREEMPH = 0.97;
export const ENERGY_THRESHOLD = 0.004;   // RMS silence gate (float32 scale)
export const VOICE_CONF_MIN = 0.50;      // YIN confidence (1 − aperiodicity)
export const ZCR_MAX = 0.32;             // reject noise-like frames (/s/, /t/ bursts)

/* Tongue stabiliser: plausibility + transition-aware spike rejection + median-of-3.
   Tuned for ~21 ms AudioWorklet hops so 1–2 word CV transitions and diphthongs
   (/aɪ, aʊ, oʊ/) track smoothly without stalling while one-frame spikes still reject. */
export const TRACK_F1_MIN = 180;
export const TRACK_F1_MAX = 1150;
export const TRACK_F2_MIN = 550;
export const TRACK_F2_MAX = 3200;
export const TRACK_MIN_GAP = 150;        // F2 − F1 (Hz)
export const TRACK_JUMP_HZ = 650;        // max single-hop jump before velocity check
export const TRACK_VEL_JUMP_HZ = 950;    // allowed when continuing an active glide
export const TRACK_HOLD_MS = 240;        // clear history after a gap
export const TRACK_MAX_REJECTS = 2;      // re-acquire quickly (~42 ms) after bursts

export const NFFT = 4096;
export const WORKLET_HOP_SAMPLES = 1024; // ~21.3 ms @ 48 kHz (8 render quanta)
export const ANALYSIS_WIN_SEC = 0.0426;  // ~42.6 ms LPC/YIN window (matches 2048@48k)
export const BUFFER_SIZE = 2048;         // ScriptProcessor fallback buffer size
export const REC_SECONDS = 12;           // ring-buffer capacity (seconds)
export const PLAY_SECONDS = 10;          // playback length (seconds)

/* ======================= Math & perceptual scale helpers ======================= */
export function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

export function lerp(a, b, t) {
  return a + (b - a) * t;
}

export function mix(a, b, t) {
  return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
}

export function median(arr) {
  if (!arr.length) return null;
  const a = arr.slice().sort((x, y) => x - y);
  const m = a.length >> 1;
  return a.length % 2 ? a[m] : (a[m - 1] + a[m]) / 2;
}

/* Bark (critical-band rate) transform (Zwicker). */
export function toBark(hz) {
  return 13 * Math.atan(0.76 * hz / 1000) + 3.5 * Math.atan(Math.pow(hz / 7500, 2));
}

export const B1_MIN = toBark(F1_MIN);
export const B1_MAX = toBark(F1_MAX);
export const B2_MIN = toBark(F2_MIN);
export const B2_MAX = toBark(F2_MAX);

/* ======================= Canvas & palette constants ======================= */
export const VIEW_W = 800;
export const VIEW_H = 660;
export const CM = 31;                    // pixels per centimetre
export const OX = 282;
export const OY = 318;                   // pixel position of the origin (upper incisor tip)
export const DEG = Math.PI / 180;
export const PX = 1 / CM;                // one screen pixel, in cm

export const PAL = {
  bg: "#f7fafc",
  skinHi: "#fbe2d3", skinLo: "#efc2ab", skinLine: "#8c5d4c",
  mucosaLine: "#b9605c", mucosaRim: "rgba(214,110,104,.40)",
  tongueHi: "#f7a79d", tongueMid: "#ea817d", tongueLo: "#cf5f69", tongueLine: "#9a3847",
  velumHi: "#f5ada1", velumLo: "#e2827e", velumLine: "#a54a51",
  boneHi: "#fffbee", boneLo: "#f0e2c0", boneLine: "#c2ab7e",
  tooth: "#ffffff", toothShade: "#e9e4d6", toothLine: "#9f9685",
  cart: "#dbe8f2", cartHi: "#eef5fa", cartLine: "#86a0b8",
  accent: "#0e8fa0", label: "#3a312d", sub: "#0b7f8f",
  leader: "rgba(70,56,50,.42)",
};

/* ======================= Articulatory prototype postures ======================= */
export const POSE_KEYS = ["jaw", "cx", "cy", "tx", "ty", "gap", "prot", "lipTuck"];
export const REST_POSE = { jaw: 1.0, cx: 3.75, cy: 0.42, tx: 0.60, ty: 0.02, gap: 0, prot: 0, lipTuck: 0 };

export const VOWEL_POSE = {
  "i": { jaw: 4.0, cx: 2.95, cy: 0.30, tx: 0.64, ty: 0.06, gap: 0.55, prot: -0.08, lipTuck: 0 },
  "ɪ": { jaw: 4.8, cx: 3.20, cy: 0.62, tx: 0.65, ty: 0.06, gap: 0.70, prot: -0.04, lipTuck: 0 },
  "ɛ": { jaw: 6.2, cx: 3.35, cy: 1.00, tx: 0.66, ty: 0.08, gap: 0.90, prot: 0, lipTuck: 0 },
  "æ": { jaw: 8.2, cx: 3.45, cy: 1.50, tx: 0.68, ty: 0.08, gap: 1.25, prot: 0, lipTuck: 0 },
  "ɑ": { jaw: 9.2, cx: 4.55, cy: 1.75, tx: 1.00, ty: 0.30, gap: 1.30, prot: 0, lipTuck: 0 },
  "ɔ": { jaw: 7.4, cx: 4.70, cy: 1.30, tx: 1.15, ty: 0.38, gap: 0.85, prot: 0.42, lipTuck: 0 },
  "ʊ": { jaw: 4.8, cx: 4.50, cy: 0.70, tx: 1.15, ty: 0.32, gap: 0.50, prot: 0.52, lipTuck: 0 },
  "u": { jaw: 4.0, cx: 4.75, cy: 0.34, tx: 1.28, ty: 0.20, gap: 0.25, prot: 0.72, lipTuck: 0 },
  "ʌ": { jaw: 6.5, cx: 4.20, cy: 1.25, tx: 0.90, ty: 0.22, gap: 0.85, prot: 0, lipTuck: 0 },
  "ɝ": { jaw: 4.6, cx: 4.15, cy: 0.70, tx: 1.65, ty: -0.85, gap: 0.55, prot: 0.30, lipTuck: 0 },
};

/* Consonant prototype postures (Phase 3 — English anterior & oral closures) */
export const S_POSE  = { jaw: 2.4, cx: 3.45, cy: 0.85, tx: 0.95, ty: -1.52, gap: 0.42, prot: -0.04, lipTuck: 0 };
export const SH_POSE = { jaw: 2.6, cx: 3.40, cy: 0.62, tx: 1.55, ty: -1.90, gap: 0.42, prot: 0.45, lipTuck: 0 };
export const TH_POSE = { jaw: 2.8, cx: 3.55, cy: 0.95, tx: 0.48, ty: -0.72, gap: 0.78, prot: 0.04, lipTuck: 0 };
export const F_POSE  = { jaw: 2.3, cx: 3.65, cy: 0.80, tx: 0.72, ty: 0.08,  gap: 0.16, prot: -0.06, lipTuck: 0.92 };
export const M_POSE  = { jaw: 1.3, cx: 3.70, cy: 0.62, tx: 0.66, ty: 0.05,  gap: 0.00, prot: 0.02, lipTuck: 0 };
export const T_POSE  = { jaw: 2.4, cx: 3.40, cy: 0.75, tx: 0.86, ty: -1.72, gap: 0.48, prot: 0.00, lipTuck: 0 };
export const K_POSE  = { jaw: 3.2, cx: 4.65, cy: -0.10, tx: 1.25, ty: 0.28, gap: 0.60, prot: 0.00, lipTuck: 0 };
export const R_POSE  = { jaw: 4.2, cx: 4.10, cy: 0.68, tx: 1.72, ty: -1.08, gap: 0.48, prot: 0.34, lipTuck: 0 };

export const NAMED_POSES = {
  rest: REST_POSE,
  s: S_POSE, sh: SH_POSE, th: TH_POSE,
  f: F_POSE, v: F_POSE, m: M_POSE, p: M_POSE, b: M_POSE,
  t: T_POSE, d: T_POSE, n: T_POSE, k: K_POSE, g: K_POSE, r: R_POSE,
  ...VOWEL_POSE,
};

/* ======================= Camera panel & lip landmarks ======================= */
export const CAM_VERSION = "0.10.14";
export const CAM_PANEL = { x: 528, y: 12, w: 132, h: 99 };
export const CAM_LIP_OUTER = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185];
export const CAM_LIP_INNER = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191];
