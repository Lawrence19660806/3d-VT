/* =======================================================================
 * 2D Canvas Renderer (midsagittal articulatory cutaway + Cartesian F1×F2).
 *
 * Implements the pluggable Renderer interface:
 *   mount(containerEl), unmount(), resize(), render(state)
 *
 * All anatomy is specified in CENTIMETRES in a head-fixed frame:
 *   origin = tip of the upper central incisor, x → posterior, y → down.
 * Face looks LEFT.
 * ===================================================================== */

import {
  VOWELS, F1_MIN, F1_MAX, F2_MIN, F2_MAX, B1_MIN, B1_MAX, B2_MIN, B2_MAX,
  VIEW_W, VIEW_H, CM, OX, OY, DEG, PX, PAL,
  VOWEL_POSE, CAM_PANEL, CAM_LIP_OUTER, CAM_LIP_INNER,
  toBark, clamp, lerp, mix,
} from "./constants.js";
import { nearestVowel } from "./fusion.js";

const MARGIN = { left: 58, right: 22, top: 22, bottom: 44 };
const VSPACE = { x: 12, y: 12, w: 176, h: 148 };
const GLOT = { x: 78, y: 560, r: 46 };

const toPx = (q) => [OX + CM * q[0], OY + CM * q[1]];

/* ---------- small geometry helpers (cm) ---------- */
function curveThrough(path, pts, move) {
  const n = pts.length;
  if (move) path.moveTo(pts[0][0], pts[0][1]); else path.lineTo(pts[0][0], pts[0][1]);
  for (let i = 0; i < n - 1; i++) {
    const a = pts[i > 0 ? i - 1 : i], b = pts[i], c = pts[i + 1], d = pts[i + 2 < n ? i + 2 : n - 1];
    path.bezierCurveTo(
      b[0] + (c[0] - a[0]) / 6, b[1] + (c[1] - a[1]) / 6,
      c[0] - (d[0] - b[0]) / 6, c[1] - (d[1] - b[1]) / 6,
      c[0], c[1]
    );
  }
}

function openCurve(...runs) {
  const q = new Path2D();
  runs.forEach((run, i) => curveThrough(q, run, i === 0));
  return q;
}

function closedCurve(pts) {
  const q = new Path2D(), n = pts.length;
  q.moveTo(pts[0][0], pts[0][1]);
  for (let i = 0; i < n; i++) {
    const a = pts[(i - 1 + n) % n], b = pts[i], c = pts[(i + 1) % n], d = pts[(i + 2) % n];
    q.bezierCurveTo(
      b[0] + (c[0] - a[0]) / 6, b[1] + (c[1] - a[1]) / 6,
      c[0] - (d[0] - b[0]) / 6, c[1] - (d[1] - b[1]) / 6,
      c[0], c[1]
    );
  }
  q.closePath();
  return q;
}

function polyAt(poly, k, v) {
  if (v <= poly[0][k]) return poly[0][1 - k];
  for (let i = 1; i < poly.length; i++) {
    if (v <= poly[i][k]) {
      const t = (v - poly[i - 1][k]) / (poly[i][k] - poly[i - 1][k]);
      return lerp(poly[i - 1][1 - k], poly[i][1 - k], t);
    }
  }
  return poly[poly.length - 1][1 - k];
}

function ribbon(chain, widths, cap) {
  const n = chain.length, up = [], dn = [];
  let tx = 1, ty = 0;
  for (let i = 0; i < n; i++) {
    const a = chain[Math.max(0, i - 1)], b = chain[Math.min(n - 1, i + 1)];
    tx = b[0] - a[0]; ty = b[1] - a[1];
    const l = Math.hypot(tx, ty) || 1; tx /= l; ty /= l;
    up.push([chain[i][0] + ty * widths[i], chain[i][1] - tx * widths[i]]);
    dn.push([chain[i][0] - ty * widths[i], chain[i][1] + tx * widths[i]]);
  }
  const tip = [chain[n - 1][0] + tx * cap, chain[n - 1][1] + ty * cap];
  const q = new Path2D();
  curveThrough(q, [...up, tip, ...dn.reverse()], true);
  q.closePath();
  return q;
}

export const JAW_PIVOT = [8.8, -1.2];
export function jawRot(q, th, w) {
  const a = th * (w == null ? 1 : w), c = Math.cos(a), s = Math.sin(a);
  const vx = q[0] - JAW_PIVOT[0], vy = q[1] - JAW_PIVOT[1];
  return [JAW_PIVOT[0] + vx * c + vy * s, JAW_PIVOT[1] - vx * s + vy * c];
}

/* ---------- static anatomy (cm) ---------- */
const FACE_UP = [
  [-0.5, -11.6], [-0.7, -10.2], [-0.88, -9.2], [-0.76, -8.45], [-0.4, -7.75],
  [-0.56, -7.1], [-1.08, -6.0], [-1.76, -4.75], [-2.46, -3.7], [-2.88, -3.16],
  [-3.02, -2.82], [-2.88, -2.5], [-2.36, -2.36], [-1.78, -2.3], [-1.28, -2.2],
];
const LOW_LIP = [
  [-0.22, 1.5, 0], [-0.37, 1.12, 0.3], [-0.46, 0.62, 0.6], [-0.64, 0.2, 0.9],
  [-0.9, -0.12, 1], [-1.15, -0.18, 1], [-1.42, -0.1, 1], [-1.57, 0.25, 0.9],
  [-1.5, 0.8, 0.65], [-1.2, 1.42, 0.3], [-1.02, 1.95, 0.1],
];
const LOW_LIP_TOP = 5;
const CHIN_NECK = [
  [-1.06, 2.55, 1], [-1.2, 3.25, 1], [-1.04, 4.0, 1], [-0.4, 4.7, 1], [0.6, 5.03, 1],
  [2.0, 5.2, 0.8], [3.2, 5.35, 0.55], [4.0, 5.6, 0.3], [4.45, 6.1, 0.12],
  [4.6, 6.9, 0.04], [4.8, 8.2, 0], [5.15, 9.8, 0], [5.6, 11.6, 0],
];
export const PALATE = [
  [0.45, -0.92], [0.8, -1.08], [1.2, -1.42], [1.7, -1.8], [2.4, -2.04],
  [3.2, -2.15], [4.1, -2.1], [4.9, -1.96],
];
export const PHAR_WALL = [
  [7.42, -3.3], [7.58, -2.4], [7.56, -1.0], [7.5, 0.5], [7.45, 2.0],
  [7.4, 3.5], [7.4, 4.8], [7.42, 5.7],
];
const NOSTRIL_SEG = 12;
const AIR_UPPER = [
  [0, 0], [0.22, -0.42], ...PALATE,
  [5.08, -2.15], [4.9, -2.36],
  [4.0, -2.6], [3.0, -2.68], [1.5, -2.7], [0.2, -2.72], [-0.7, -2.72],
  [-1.3, -2.7], [-1.62, -2.6], FACE_UP[NOSTRIL_SEG + 1],
];
const AIR_NOSE = [
  FACE_UP[NOSTRIL_SEG], [-2.44, -2.66], [-2.5, -3.0], [-2.3, -3.4],
  [-1.75, -4.0], [-1.1, -4.95], [-0.4, -5.95], [0.3, -6.7],
  [1.3, -7.05], [2.6, -6.95], [3.6, -6.55], [4.25, -5.75], [4.7, -4.95],
  [5.4, -4.6], [6.3, -4.35], [7.0, -3.95],
  ...PHAR_WALL, [7.32, 6.2],
];
const AIR_LARYNX_BACK = [
  [7.32, 6.2], [7.12, 5.78], [6.94, 5.5], [6.8, 5.78], [6.76, 6.25],
  [6.84, 6.7], [6.95, 7.6], [7.12, 8.6], [7.45, 10.0], [7.85, 11.6],
];
const AIR_LARYNX_FRONT = [
  [6.3, 11.6], [5.92, 10.0], [5.65, 8.6], [5.52, 7.6], [5.5, 6.8], [5.58, 6.3], [5.72, 5.75],
];
const VALLECULA = [5.62, 3.95];

export const VEL_UP = [[4.92, -2.17], [5.65, -2.45], [6.4, -2.6], [7.0, -2.5], [7.24, -2.0], [7.08, -1.45]];
export const VEL_DN = [[4.92, -2.17], [5.5, -1.95], [6.0, -1.5], [6.38, -0.95], [6.6, -0.35], [6.68, 0.2]];
export const VEL_W = [0.2, 0.32, 0.4, 0.4, 0.3, 0.17];
export const TONGUE_R = 2.15;

let STATIC = null;
function statics() {
  if (STATIC) return STATIC;
  const S = {};

  S.skullIn = [
    [1.05, -11.6], [0.8, -10.2], [0.72, -9.0], [0.95, -7.95], [1.6, -7.62], [2.8, -7.5],
    [4.0, -7.48], [4.65, -7.38], [5.0, -7.0], [5.45, -6.92], [5.85, -7.2], [6.15, -7.45],
    [6.5, -6.85], [7.1, -5.75], [7.75, -4.55], [8.35, -3.5],
  ];
  const skullOut = [
    [8.05, -3.25], [7.7, -3.55], [7.25, -4.2], [6.4, -4.62], [5.45, -4.87], [4.85, -5.15],
    [4.45, -5.9], [3.75, -6.78], [2.65, -7.2], [1.3, -7.3], [0.45, -6.98], [-0.15, -6.5],
    [-0.62, -6.05], [-0.72, -6.2], [-0.3, -6.95], [0.08, -7.55], [-0.28, -8.3],
    [-0.5, -9.2], [-0.4, -10.2], [-0.2, -11.6],
  ];
  S.skull = new Path2D();
  curveThrough(S.skull, S.skullIn, true);
  curveThrough(S.skull, skullOut, false);
  S.skull.closePath();
  S.frontalSinus = closedCurve([[0.18, -9.0], [0.48, -8.6], [0.5, -8.15], [0.22, -7.95], [-0.02, -8.3], [-0.06, -8.75]]);
  S.sphenoidSinus = closedCurve([[4.75, -6.25], [5.1, -6.7], [5.6, -6.62], [6.0, -6.2], [5.95, -5.6], [5.4, -5.2], [4.9, -5.45]]);
  S.cranium = new Path2D();
  curveThrough(S.cranium, S.skullIn, true);
  curveThrough(S.cranium, [[9.5, -2.6], [9.66, -1], [9.56, 2], [9.5, 4.5], [9.6, 7], [9.85, 9.5], [10.3, 11.6]], false);
  S.cranium.lineTo(14, 11.6); S.cranium.lineTo(14, -11.6); S.cranium.closePath();

  const vert = (xa, y0, y1, depth, tilt) => {
    const cx = xa + depth / 2, cy = (y0 + y1) / 2, c = Math.cos(tilt), s = Math.sin(tilt);
    const pts = [
      [xa + 0.12, y0], [cx, y0 + 0.06], [xa + depth - 0.12, y0], [xa + depth, y0 + 0.16],
      [xa + depth - 0.07, cy], [xa + depth, y1 - 0.16], [xa + depth - 0.12, y1], [cx, y1 - 0.06],
      [xa + 0.12, y1], [xa, y1 - 0.16], [xa + 0.08, cy], [xa, y0 + 0.16],
    ].map(([x, y]) => [cx + (x - cx) * c - (y - cy) * s, cy + (x - cx) * s + (y - cy) * c]);
    return closedCurve(pts);
  };
  S.vertebrae = [
    closedCurve([[8.0, -0.95], [8.12, -1.9], [8.3, -2.7], [8.62, -2.95], [8.9, -2.6], [8.98, -1.7],
                 [9.3, -1.2], [9.52, -0.6], [9.5, 0.9], [9.3, 1.2], [8.75, 1.14], [8.2, 1.2], [8.0, 0.95], [8.06, 0.0]]),
    vert(7.94, 1.66, 3.24, 1.55, -0.03),
    vert(7.9, 3.72, 5.3, 1.55, 0.0),
    vert(7.94, 5.78, 7.36, 1.55, 0.05),
    vert(8.06, 7.84, 9.42, 1.55, 0.1),
    vert(8.3, 9.9, 11.5, 1.55, 0.15),
  ];
  S.atlas = closedCurve([[7.82, -2.3], [7.98, -2.72], [8.16, -2.3], [8.0, -1.86]]);
  S.discs = [[1.2, 1.66, 7.98], [3.24, 3.72, 7.94], [5.3, 5.78, 7.94], [7.36, 7.84, 8.02], [9.42, 9.9, 8.2]]
    .map(([y0, y1, xa]) => closedCurve([[xa + 0.1, y0 + 0.02], [xa + 0.8, y0 + 0.1], [xa + 1.5, y0 + 0.06],
                                        [xa + 1.56, y1 - 0.04], [xa + 0.8, y1 - 0.1], [xa + 0.12, y1 - 0.02]]));

  S.palateBone = closedCurve([
    [-0.55, -2.62], [0.3, -2.56], [1.5, -2.55], [3.0, -2.53], [4.0, -2.46], [4.74, -2.3],
    [4.1, -2.26], [3.2, -2.3], [2.4, -2.2], [1.75, -1.97], [1.3, -1.6], [0.95, -1.28],
    [0.62, -1.18], [0.3, -1.3], [-0.1, -1.24], [-0.2, -1.7], [-0.32, -2.2],
  ]);
  S.upperRoot = closedCurve([[-0.25, -1.05], [0.18, -1.7], [0.6, -2.2], [0.76, -2.2], [0.64, -1.6], [0.46, -0.98]]);
  S.upperCrown = new Path2D();
  curveThrough(S.upperCrown, [[0.46, -0.98], [0.44, -0.85], [0.22, -0.42], [0, 0]], true);
  curveThrough(S.upperCrown, [[0, 0], [-0.34, -0.5], [-0.27, -1.02]], false);
  S.upperCrown.closePath();

  S.turbinates = [
    closedCurve([[0.08, -3.56], [0.55, -3.95], [1.6, -4.06], [2.8, -4.02], [3.9, -3.86], [4.56, -3.58],
                 [4.3, -3.3], [3.2, -3.2], [1.8, -3.15], [0.7, -3.18], [0.2, -3.32]]),
    closedCurve([[0.88, -4.86], [1.45, -5.25], [2.5, -5.32], [3.5, -5.16], [4.3, -4.82],
                 [4.1, -4.52], [3.1, -4.46], [2.0, -4.45], [1.2, -4.52], [0.9, -4.66]]),
    closedCurve([[2.3, -6.04], [2.9, -6.3], [3.6, -6.16], [4.0, -5.86], [3.6, -5.66], [2.9, -5.64], [2.4, -5.78]]),
  ];
  S.turbHi = [
    openCurve([[0.5, -3.72], [1.6, -3.86], [2.8, -3.82], [3.9, -3.66]]),
    openCurve([[1.3, -5.02], [2.5, -5.12], [3.5, -4.96]]),
    openCurve([[2.6, -6.04], [3.0, -6.1], [3.5, -5.98]]),
  ];

  S.mandible = closedCurve([
    [-0.06, 0.86], [-0.1, 1.4], [-0.04, 2.0], [-0.18, 2.7], [-0.24, 3.3], [-0.06, 3.9], [0.4, 4.3],
    [0.95, 4.34], [1.38, 4.05], [1.56, 3.5], [1.44, 2.8], [1.2, 1.95], [0.95, 1.25], [0.72, 0.84], [0.32, 0.95],
  ]);
  S.lowerRoot = closedCurve([[-0.02, 0.8], [0.2, 1.5], [0.5, 2.05], [0.68, 2.08], [0.72, 1.5], [0.66, 0.76]]);
  S.lowerCrown = new Path2D();
  curveThrough(S.lowerCrown, [[0.66, 0.76], [0.55, 0.3], [0.3, -0.2]], true);
  curveThrough(S.lowerCrown, [[0.3, -0.2], [0.04, 0.3], [-0.02, 0.8]], false);
  S.lowerCrown.closePath();

  S.thyroid = closedCurve([[5.02, 5.32], [5.26, 5.24], [5.4, 5.85], [5.44, 6.6], [5.38, 7.0], [5.18, 7.02], [5.1, 6.3], [4.98, 5.72]]);
  S.cricoidArch = closedCurve([[5.18, 7.2], [5.42, 7.2], [5.46, 7.72], [5.2, 7.74]]);
  S.cricoidLamina = closedCurve([[7.0, 6.42], [7.26, 6.42], [7.4, 7.2], [7.42, 7.95], [7.14, 8.02], [7.02, 7.3]]);
  S.arytenoid = closedCurve([[6.86, 5.82], [7.02, 5.66], [7.14, 5.9], [7.12, 6.3], [6.92, 6.34]]);
  S.rings = [8.3, 8.95, 9.6, 10.25, 10.9].map((y) => {
    const x = polyAt([[5.52, 7.6], [5.65, 8.6], [5.92, 10.0], [6.3, 11.6]], 1, y) - 0.2;
    return closedCurve([[x - 0.13, y - 0.2], [x + 0.13, y - 0.2], [x + 0.17, y + 0.2], [x - 0.09, y + 0.2]]);
  });
  S.esophagus = openCurve([[7.32, 6.2], [7.52, 7.0], [7.62, 8.5], [7.9, 10.0], [8.25, 11.6]]);
  S.pharBand = new Path2D();
  curveThrough(S.pharBand, PHAR_WALL, true);
  curveThrough(S.pharBand, PHAR_WALL.slice().reverse().map(([x, y]) => [x + 0.26, y]), false);
  S.pharBand.closePath();

  S.nasalFlow = openCurve([[7.15, 0.5], [7.3, -1.2], [7.2, -2.9], [6.4, -3.75], [5.0, -4.2],
                           [3.0, -4.26], [1.0, -4.28], [-0.6, -4.0], [-1.6, -3.2], [-1.98, -2.7], [-2.1, -2.0]]);
  // Stop faceLine at the front edge of the nostril (FACE_UP[12]); the back
  // edge (FACE_UP[13]) flows seamlessly into F.skinUp around the subnasale
  // so protruding /u/ lips never produce a corner/notch under the nose.
  S.faceLine = openCurve(FACE_UP.slice(0, NOSTRIL_SEG + 1));
  STATIC = S;
  return S;
}

export function velumChain(n) {
  const pts = [VEL_UP[0].slice()];
  for (let i = 1; i < VEL_UP.length; i++) {
    const ux = VEL_UP[i][0] - VEL_UP[i - 1][0], uy = VEL_UP[i][1] - VEL_UP[i - 1][1];
    const dx = VEL_DN[i][0] - VEL_DN[i - 1][0], dy = VEL_DN[i][1] - VEL_DN[i - 1][1];
    const a = lerp(Math.atan2(uy, ux), Math.atan2(dy, dx), n);
    const l = lerp(Math.hypot(ux, uy), Math.hypot(dx, dy), n);
    pts.push([pts[i - 1][0] + l * Math.cos(a), pts[i - 1][1] + l * Math.sin(a)]);
  }
  return pts;
}

export function buildFrame(st, vel) {
  const th = st.jaw * DEG;
  const J = (q, w) => jawRot(q, th, w);
  const F = { th };

  // ---- lips ----
  // Start upOuter directly at the back edge of the nostril (FACE_UP[13]) so the
  // subnasale → philtrum → vermilion contour is one C1-smooth curve with zero
  // crease/notch even at strong /u/ protrusion (prot ≈ 0.72 cm).
  const PROT_VIS = 1.35;
  const pr = st.prot > 0 ? st.prot * PROT_VIS : st.prot, prP = Math.max(0, pr);
  const yU = -0.2 + 0.28 * prP;
  const upOuter = [
    FACE_UP[NOSTRIL_SEG + 1],                        // back of nostril [-1.78, -2.3]
    [-1.34 - 0.06 * pr, -2.14],                      // smooth subnasale fillet
    [-1.36 - 0.30 * pr, -1.66],                      // upper philtrum
    [-1.50 - 0.72 * pr, -1.14],                      // lower philtrum
    [-1.64 - 1.12 * pr, -0.78 + 0.10 * prP],         // vermilion border
    [-1.62 - 1.28 * pr, -0.45 + 0.18 * prP],         // lip tubercle
    [-1.42 - 1.22 * pr, yU - 0.04],
    [-1.15 - 1.08 * pr, yU],                         // upper lip tip (idx 7)
  ];
  const UP_FORNIX = 5;
  const upInner = [
    [-1.15 - 1.08 * pr, yU], [-0.9 - 0.75 * pr, yU - 0.06], [-0.62 - 0.40 * pr, -0.55],
    [-0.5 - 0.12 * pr, -1.05], [-0.46, -1.45], [-0.37, -1.72],
    [-0.27, -1.45], [-0.27, -1.02], [-0.34, -0.5], [0, 0],
  ];
  const topJ = J([LOW_LIP[LOW_LIP_TOP][0], LOW_LIP[LOW_LIP_TOP][1]]);
  const want = yU + (st.gap < 0.04 ? -0.03 : st.gap);
  const dl = clamp(want - topJ[1], -1.1, 0.5);
  const tuck = clamp(st.lipTuck || 0, 0, 1);
  // Labiodental tuck (/f, v/): pull lower lip vermilion back (+X) and slightly up
  // directly beneath the upper central incisor tip (0, 0).
  const low = LOW_LIP.map(([x, y, w]) => {
    const q = J([x, y]);
    return [
      q[0] - 1.20 * pr * w + 0.92 * tuck * w,
      q[1] + dl * w - 0.14 * tuck * w,
    ];
  });
  const chin = CHIN_NECK.map(([x, y, w]) => J([x, y], w));
  F.lipGap = Math.max(0, low[LOW_LIP_TOP][1] - yU);
  F.upTip = upOuter[upOuter.length - 1];
  F.lowTip = low[LOW_LIP_TOP];

  F.sil = new Path2D();
  curveThrough(F.sil, FACE_UP.slice(0, NOSTRIL_SEG + 1), true);
  curveThrough(F.sil, [...upOuter, ...upInner.slice(1, UP_FORNIX + 1)], false);
  curveThrough(F.sil, [...low, ...chin], false);
  F.sil.lineTo(14, 11.6); F.sil.lineTo(14, -11.6); F.sil.closePath();
  F.skinUp = openCurve(upOuter);
  F.skinLow = openCurve([...low.slice(LOW_LIP_TOP), ...chin]);

  // ---- velum ----
  const vc = velumChain(vel);
  F.velChain = vc;
  F.velum = ribbon(vc, VEL_W, 0.14);
  const velCircles = [];
  for (let i = 1; i < vc.length; i++) {
    velCircles.push([vc[i][0], vc[i][1], VEL_W[i]]);
    const m = mix(vc[i - 1], vc[i], 0.5);
    velCircles.push([m[0], m[1], (VEL_W[i - 1] + VEL_W[i]) / 2]);
  }
  const inside = (q) => {
    let x = q[0], y = q[1];
    if (x > 0.5 && x < 4.95) { const py = polyAt(PALATE, 0, x) + 0.15; if (y < py) y = py; }
    for (const c of velCircles) {
      const dx = x - c[0], dy = y - c[1], d = Math.hypot(dx, dy), rr = c[2] + 0.07;
      if (d < rr) { const s = rr / (d || 1e-6); x = c[0] + dx * s; y = c[1] + dy * s; }
    }
    const wx = polyAt(PHAR_WALL, 1, y) - 0.14;
    if (x > wx) x = wx;
    return [x, y];
  };

  // ---- tongue ----
  const R = TONGUE_R, C = [st.cx, st.cy];
  const tip = inside(J([st.tx, st.ty]));
  F.tipPt = tip;
  const A0 = J([clamp(st.tx + 0.42 + 0.3 * clamp(-st.ty, 0, 2), 1.05, 2.2), 1.22]);
  const dxT = tip[0] - C[0], dyT = tip[1] - C[1], DT = Math.hypot(dxT, dyT);
  let a0 = Math.atan2(dxT, -dyT) + 0.35;
  if (DT > R * 1.03) {
    const phi = Math.atan2(dyT, dxT), beta = Math.acos(R / DT);
    const ang = Math.sin(phi + beta) < Math.sin(phi - beta) ? phi + beta : phi - beta;
    a0 = Math.atan2(Math.cos(ang), -Math.sin(ang));
  }
  a0 = clamp(a0, -100 * DEG, 25 * DEG);
  const a1 = 116 * DEG, NARC = 11;
  const arc = [];
  for (let i = 0; i < NARC; i++) {
    const a = lerp(a0, a1, i / (NARC - 1));
    arc.push(inside([C[0] + R * Math.sin(a), C[1] - R * Math.cos(a)]));
  }
  let bx = arc[0][0] - tip[0], by = arc[0][1] - tip[1];
  const bl = Math.hypot(bx, by) || 1; bx /= bl; by /= bl;
  const tipTop = inside([tip[0] + 0.3 * bx + 0.13 * by, tip[1] + 0.3 * by - 0.13 * bx]);
  const under = [tip[0] + 0.12, tip[1] + 0.42];
  const underMid = mix(under, A0, 0.5); underMid[0] += 0.04;
  const blade = inside([lerp(tip[0], arc[0][0], 0.55) + by * 0.1, lerp(tip[1], arc[0][1], 0.55) - bx * 0.1]);
  const V = VALLECULA;
  const rootMid = inside([lerp(arc[NARC - 1][0], V[0], 0.5) + 0.2, lerp(arc[NARC - 1][1], V[1], 0.5)]);
  const dors = [A0, underMid, under, tip, tipTop, blade, ...arc, rootMid, V];

  F.hyoid = J([4.62, 4.56], 0.3);
  const floor = [[F.hyoid[0] + 0.22, F.hyoid[1] - 0.36], J([3.7, 4.0], 0.35), J([2.6, 3.76], 0.7), J([1.66, 3.4])];
  const base = [V, [5.35, 4.16], ...floor, J([1.52, 2.7]), J([1.28, 1.9]), A0];
  F.geniohyoid = new Path2D();
  curveThrough(F.geniohyoid, floor, true);
  curveThrough(F.geniohyoid, [J([1.6, 3.84]), J([2.6, 4.18], 0.7), J([3.7, 4.44], 0.35),
                              [F.hyoid[0] - 0.2, F.hyoid[1] + 0.12]], false);
  F.geniohyoid.closePath();
  F.geniohyoidMid = openCurve([J([1.8, 3.62]), J([2.6, 3.97], 0.7), J([3.7, 4.22], 0.35), [F.hyoid[0] - 0.3, F.hyoid[1] - 0.1]]);
  F.tongueBase = openCurve([[5.35, 4.16], ...floor]);
  F.tongue = new Path2D();
  curveThrough(F.tongue, dors, true);
  curveThrough(F.tongue, base, false);
  F.tongue.closePath();
  F.tongueLine = openCurve(dors);
  F.tongueTop = openCurve([tip, tipTop, blade, ...arc, rootMid]);
  F.genial = J([1.66, 3.36]);
  F.fibres = [1, 3, 5, 7, 9].map((i) => mix(arc[i], C, 0.24));
  F.C = C; F.tip = tip; F.rootMid = rootMid; F.arc = arc;
  F.dors = dors; F.base = base; F.upOuter = upOuter; F.lowLip = low;
  F.top = arc.reduce((m, q) => (q[1] < m[1] ? q : m), arc[0]);

  // ---- epiglottis ----
  const e = clamp((rootMid[0] - 5.95) / 0.7, 0, 1) * 0.42;
  const epi = [[5.7, 5.62], [5.86, 4.85], [6.02 + 0.35 * e, 4.1], [6.22 + 0.75 * e, 3.45], [6.36 + e, 3.02]];
  F.epiPts = epi;
  F.epi = ribbon(epi, [0.1, 0.17, 0.19, 0.15, 0.08], 0.1);
  F.epiCore = openCurve(epi.slice(0, 4));
  F.epiMid = epi[3];

  // ---- airway ----
  const airLower = [A0, J([0.88, 1.06]), J([0.72, 0.86]), J([0.66, 0.76]), J([0.55, 0.3]), J([0.3, -0.2])];
  const airLowLip = [J([0.3, -0.2]), J([0.04, 0.3]), J([-0.02, 0.8]), J([-0.08, 1.2]),
                     ...low.slice(0, LOW_LIP_TOP + 1)];
  const runs = [
    upInner, AIR_UPPER, AIR_NOSE, AIR_LARYNX_BACK, AIR_LARYNX_FRONT,
    [[5.72, 5.75], epi[1], [epi[2][0], 4.12], [5.8, 4.14], V],
    airLower, airLowLip,
  ];
  F.air = new Path2D();
  runs.forEach((run, i) => curveThrough(F.air, run, i === 0));
  F.air.closePath();
  F.airLine = openCurve(upInner, AIR_UPPER);
  F.airLine2 = openCurve(AIR_NOSE, AIR_LARYNX_BACK);
  F.airLine3 = openCurve(AIR_LARYNX_FRONT, [[5.72, 5.75], epi[1]]);
  F.airLine4 = openCurve(airLower, airLowLip);

  F.anchor = {
    nasal: [-0.55, -3.55], palate: [2.3, -2.38], ridge: [0.98, -1.2],
    lips: [upOuter[4][0] + 0.12, upOuter[4][1] + 0.1], teeth: [-0.12, -0.5],
    tip: [tip[0] + 0.14, tip[1] + 0.1], jaw: J([0.66, 3.3]),
    velum: vc[2], uvula: vc[5],
    pharynx: [(polyAt(PHAR_WALL, 1, 1.4) + Math.min(7.2, rootMid[0] + 0.3)) / 2 + 0.25, 1.4],
    root: [rootMid[0] - 0.25, rootMid[1]], epi: epi[3],
    folds: [6.35, 6.3], eso: [7.6, 8.6], trachea: [6.45, 9.4],
    tongue: [C[0] - 0.1, C[1] + 0.75], hyoid: F.hyoid,
  };
  return F;
}

export function lipStateLabel(art) {
  if ((art.lipTuck || 0) > 0.45) return "labiodental (f/v)";
  if (art.gap < 0.06) return "closed";
  if (art.prot > 0.2) return "rounded";
  if (art.prot < -0.03) return "spread";
  return "open";
}

function tongueStateLabel(art, F) {
  const h = F.top[1] < -1.5 ? "high" : F.top[1] < -0.9 ? "mid" : "low";
  const b = art.cx < 3.5 ? "front" : art.cx < 4.3 ? "central" : "back";
  return h + " · " + b;
}

function camContainRect(vw, vh, dx, dy, dw, dh) {
  const s = Math.min(dw / Math.max(vw, 1), dh / Math.max(vh, 1));
  const rw = vw * s, rh = vh * s;
  return { x: dx + (dw - rw) / 2, y: dy + (dh - rh) / 2, w: rw, h: rh };
}

/* ======================= Renderer2D class ======================= */
export class Renderer2D {
  constructor(canvasEl) {
    this.canvas = canvasEl;
    this.ctx = canvasEl.getContext("2d");
    this.dpr = 1;
    this.layers = null;
    this.ghostCache = {};
  }

  mount() {
    this.canvas.style.display = "block";
    this.resize();
  }

  unmount() {
    this.canvas.style.display = "none";
  }

  resize() {
    this.dpr = clamp(window.devicePixelRatio || 1, 1, 2);
    const w = Math.round(VIEW_W * this.dpr), h = Math.round(VIEW_H * this.dpr);
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }
  }

  _roundRect(ctx, x, y, w, h, r) {
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.arcTo(x + w, y, x + w, y + h, r);
    ctx.arcTo(x + w, y + h, x, y + h, r);
    ctx.arcTo(x, y + h, x, y, r);
    ctx.arcTo(x, y, x + w, y, r);
    ctx.closePath();
  }

  _boneFill(ctx, x0, y0, x1, y1) {
    const g = ctx.createLinearGradient(x0, y0, x1, y1);
    g.addColorStop(0, PAL.boneHi); g.addColorStop(1, PAL.boneLo);
    return g;
  }

  _paint(ctx, path, fill, stroke, lwPx) {
    if (fill) { ctx.fillStyle = fill; ctx.fill(path); }
    if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = lwPx * PX; ctx.stroke(path); }
  }

  _staticLayers() {
    if (this.layers && this.layers.dpr === this.dpr) return this.layers;
    const S = statics();
    const dpr = this.dpr;
    const layer = (draw) => {
      const c = document.createElement("canvas");
      c.width = Math.round(VIEW_W * dpr); c.height = Math.round(VIEW_H * dpr);
      const lctx = c.getContext("2d");
      lctx.setTransform(dpr * CM, 0, 0, dpr * CM, dpr * OX, dpr * OY);
      lctx.lineJoin = "round"; lctx.lineCap = "round";
      draw(lctx);
      return c;
    };
    this.layers = {
      dpr,
      deep: layer((c) => {
        c.fillStyle = "rgba(255,255,255,.30)";
        c.fill(S.cranium);
        this._paint(c, S.skull, this._boneFill(c, 0, -8, 8, -3), PAL.boneLine, 1.2);
        this._paint(c, S.frontalSinus, PAL.bg, PAL.boneLine, 1);
        this._paint(c, S.sphenoidSinus, PAL.bg, PAL.boneLine, 1);
        for (const d of S.discs) this._paint(c, d, PAL.cart, PAL.cartLine, 0.8);
        for (const v of S.vertebrae) this._paint(c, v, this._boneFill(c, 8, 0, 9.6, 0), PAL.boneLine, 1.2);
        this._paint(c, S.atlas, this._boneFill(c, 7.8, -2.7, 8.2, -1.9), PAL.boneLine, 1.1);
        this._paint(c, S.pharBand, "rgba(222,128,118,.34)", null, 0);
        c.strokeStyle = "rgba(226,140,128,.55)"; c.lineWidth = 7 * PX; c.stroke(S.esophagus);
        c.strokeStyle = "rgba(150,70,70,.55)"; c.lineWidth = 1.1 * PX; c.stroke(S.esophagus);
      }),
      nasal: layer((c) => {
        const tg = c.createLinearGradient(0, -6.3, 0, -3.1);
        tg.addColorStop(0, "#f8c9bc"); tg.addColorStop(1, "#eea799");
        for (const t of S.turbinates) this._paint(c, t, tg, "#c07d74", 1.1);
        c.strokeStyle = "rgba(255,255,255,.55)"; c.lineWidth = 2.2 * PX;
        for (const h of S.turbHi) c.stroke(h);
      }),
      hard: layer((c) => {
        this._paint(c, S.palateBone, this._boneFill(c, 0, -2.7, 0, -1.2), PAL.boneLine, 1.2);
        this._paint(c, S.upperRoot, "#f6efdc", PAL.toothLine, 0.9);
        const tgU = c.createLinearGradient(-0.4, 0, 0.5, 0);
        tgU.addColorStop(0, PAL.tooth); tgU.addColorStop(1, PAL.toothShade);
        this._paint(c, S.upperCrown, tgU, PAL.toothLine, 1.3);
        for (const k of [S.thyroid, S.cricoidArch, S.cricoidLamina, S.arytenoid, ...S.rings]) {
          this._paint(c, k, PAL.cart, PAL.cartLine, 1.1);
        }
      }),
      fade: layer((c) => {
        c.setTransform(dpr, 0, 0, dpr, 0, 0);
        const fr = c.createLinearGradient(590, 0, 660, 0);
        fr.addColorStop(0, "rgba(247,250,252,0)"); fr.addColorStop(1, PAL.bg);
        c.fillStyle = fr; c.fillRect(590, 0, VIEW_W - 590, VIEW_H);
        const ft = c.createLinearGradient(0, 0, 0, 34);
        ft.addColorStop(0, PAL.bg); ft.addColorStop(1, "rgba(247,250,252,0)");
        c.fillStyle = ft; c.fillRect(0, 0, VIEW_W, 34);
        const fb = c.createLinearGradient(0, VIEW_H - 30, 0, VIEW_H);
        fb.addColorStop(0, "rgba(247,250,252,0)"); fb.addColorStop(1, PAL.bg);
        c.fillStyle = fb; c.fillRect(0, VIEW_H - 30, VIEW_W, 30);
      }),
    };
    return this.layers;
  }

  _blit(ctx, layer) {
    ctx.save();
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.drawImage(layer, 0, 0);
    ctx.restore();
  }

  _ghostFor(ipa) {
    if (!this.ghostCache[ipa]) this.ghostCache[ipa] = buildFrame(VOWEL_POSE[ipa], 0);
    return this.ghostCache[ipa];
  }

  _currentTarget(state) {
    if (state.targetVowel) return state.targetVowel;
    if (state.latest && state.now - state.lastVoicedAt < 400) {
      return nearestVowel(
        state.latest.f1, state.latest.f2, state.latest.f3,
        state.fusionLip, state.gender, state.lipCue.r, state.cal
      ).vowel.ipa;
    }
    return null;
  }

  render(state) {
    this.resize();
    const ctx = this.ctx;
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    ctx.globalAlpha = 1;
    ctx.fillStyle = state.scaleMode === "tongue" ? PAL.bg : "#ffffff";
    ctx.fillRect(0, 0, VIEW_W, VIEW_H);

    if (state.scaleMode === "tongue") this._drawTongueChart(ctx, state);
    else this._drawCartesianChart(ctx, state);
  }

  _drawCartesianChart(ctx, state) {
    const plotL = MARGIN.left, plotR = VIEW_W - MARGIN.right;
    const plotT = MARGIN.top, plotB = VIEW_H - MARGIN.bottom;
    const pw = plotR - plotL, ph = plotB - plotT;
    const linear = state.scaleMode === "linear";
    const yVal = (f1) => (linear ? f1 : toBark(f1));
    const xVal = (f2) => (linear ? f2 : toBark(f2));
    const [xlo, xhi] = linear ? [F2_MIN, F2_MAX] : [B2_MIN, B2_MAX];
    const [ylo, yhi] = linear ? [F1_MIN, F1_MAX] : [B1_MIN, B1_MAX];
    const toXY = (f1, f2) => [
      plotL + (xhi - xVal(f2)) / (xhi - xlo) * pw,
      plotT + (yVal(f1) - ylo) / (yhi - ylo) * ph,
    ];

    ctx.font = "11px -apple-system, system-ui, sans-serif";
    ctx.fillStyle = "#9ca3af";
    ctx.strokeStyle = "#eceef1";
    ctx.lineWidth = 1;
    for (let f1 = F1_MIN; f1 <= F1_MAX; f1 += 100) {
      const y = plotT + (yVal(f1) - ylo) / (yhi - ylo) * ph;
      ctx.beginPath(); ctx.moveTo(plotL, y); ctx.lineTo(plotL + pw, y); ctx.stroke();
      ctx.textAlign = "right"; ctx.textBaseline = "middle";
      ctx.fillText(String(f1), plotL - 8, y);
    }
    const f2Ticks = !linear
      ? [600, 800, 1000, 1300, 1700, 2200, 2800]
      : Array.from({ length: 13 }, (_, i) => F2_MIN + i * 200);
    for (const f2 of f2Ticks) {
      const v = !linear ? toBark(f2) : f2;
      const x = plotL + (xhi - v) / (xhi - xlo) * pw;
      ctx.beginPath(); ctx.moveTo(x, plotT); ctx.lineTo(x, plotT + ph); ctx.stroke();
      ctx.textAlign = "center"; ctx.textBaseline = "top";
      ctx.fillText(String(f2), x, plotT + ph + 6);
    }

    ctx.fillStyle = "#6b7280";
    ctx.save();
    ctx.translate(14, plotT + ph / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = "center"; ctx.textBaseline = "middle";
    ctx.fillText("F1 (Hz)", 0, 0);
    ctx.restore();
    ctx.textAlign = "center"; ctx.textBaseline = "top";
    ctx.fillText("F2 (Hz) — front ← / back →", plotL + pw / 2, VIEW_H - 18);

    const refColor = state.gender === "m" ? "#2563eb" : "#7c3aed";
    ctx.font = "600 15px -apple-system, system-ui, sans-serif";
    for (const v of VOWELS) {
      const ref = state.gender === "m" ? v.m : v.w;
      const [x, y] = toXY(ref.f1, ref.f2);
      ctx.beginPath();
      ctx.fillStyle = refColor;
      ctx.globalAlpha = 0.18;
      ctx.arc(x, y, 11, 0, Math.PI * 2);
      ctx.fill();
      ctx.globalAlpha = 1;
      ctx.beginPath();
      ctx.arc(x, y, 4, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = refColor;
      ctx.textAlign = "left"; ctx.textBaseline = "bottom";
      ctx.fillText(v.ipa, x + 8, y - 4);
    }

    ctx.fillStyle = "#f43f5e";
    for (let i = 0; i < state.userDots.length; i++) {
      const d = state.userDots[i];
      const [x, y] = toXY(d.f1, d.f2);
      ctx.globalAlpha = i === state.userDots.length - 1 ? 1 : 0.55;
      ctx.beginPath();
      ctx.arc(x, y, 4.5, 0, Math.PI * 2);
      ctx.fill();
    }
    if (state.userDots.length) {
      const d = state.userDots[state.userDots.length - 1];
      const [x, y] = toXY(d.f1, d.f2);
      ctx.globalAlpha = 1;
      ctx.strokeStyle = "#f43f5e";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(x, y, 8, 0, Math.PI * 2);
      ctx.stroke();
    }

    if (state.latest) {
      const [x, y] = toXY(state.latest.f1, state.latest.f2);
      const silent = state.now - state.lastVoicedAt > 1200;
      ctx.globalAlpha = silent ? 0.35 : 1;
      ctx.fillStyle = "#f43f5e";
      ctx.beginPath();
      ctx.arc(x, y, 5.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(x, y, 5.5, 0, Math.PI * 2);
      ctx.stroke();
    }
    ctx.globalAlpha = 1;
  }

  _drawTongueChart(ctx, state) {
    const F = buildFrame(state.art, state.velum);
    this._drawAnatomy(ctx, F, state);
    this._drawTargetGhost(ctx, state);
    if (state.showLabels) this._drawLabels(ctx, F, state);
    this._drawVowelInset(ctx, state);
    this._drawGlottisInset(ctx, state);
    this._drawCameraPanel(ctx, state.cam);
  }

  _drawAnatomy(ctx, F, state) {
    const S = statics(), L = this._staticLayers();
    const n = state.velum;
    const vibAmp = state.voicing;
    const vibPhase = state.vibPhase;
    const voiced = vibAmp > 0.02;
    const osc = voiced ? 0.5 + 0.5 * Math.sin(vibPhase) : 0;

    ctx.save();
    ctx.translate(OX, OY);
    ctx.scale(CM, CM);
    ctx.lineJoin = "round";
    ctx.lineCap = "round";

    // 1 — head soft tissue
    const skin = ctx.createLinearGradient(-3, -9, 8, 10);
    skin.addColorStop(0, PAL.skinHi);
    skin.addColorStop(1, PAL.skinLo);
    ctx.fillStyle = skin;
    ctx.fill(F.sil);

    // 2 — deep structures
    this._blit(ctx, L.deep);

    // 3 — mucosa lining
    ctx.save();
    ctx.clip(F.sil);
    ctx.strokeStyle = PAL.mucosaRim;
    ctx.lineWidth = 8 * PX;
    ctx.stroke(F.air);
    ctx.restore();

    // 4 — air column
    ctx.fillStyle = PAL.bg;
    ctx.fill(F.air);

    ctx.save();
    ctx.clip(F.air);
    const cav = ctx.createLinearGradient(0, -7, 0, 6);
    cav.addColorStop(0, "rgba(226,170,160,.20)");
    cav.addColorStop(0.5, "rgba(226,170,160,.07)");
    cav.addColorStop(1, "rgba(226,170,160,.16)");
    ctx.fillStyle = cav;
    ctx.fillRect(-4, -8, 13, 20);
    if (n > 0.06) {
      ctx.strokeStyle = `rgba(14,143,160,${0.07 + 0.12 * n})`;
      ctx.lineWidth = 16 * PX;
      ctx.stroke(S.nasalFlow);
    }
    this._blit(ctx, L.nasal);
    if (n > 0.06) {
      ctx.setLineDash([7 * PX, 9 * PX]);
      ctx.lineDashOffset = -state.flowPhase * 0.5 * PX;
      ctx.strokeStyle = `rgba(11,120,137,${0.25 + 0.65 * n})`;
      ctx.lineWidth = 2.2 * PX;
      ctx.stroke(S.nasalFlow);
      ctx.setLineDash([]);
    }
    ctx.restore();

    // 5 — mucosal edge of the airway
    ctx.strokeStyle = PAL.mucosaLine;
    ctx.lineWidth = 1.5 * PX;
    for (const l of [F.airLine, F.airLine2, F.airLine3, F.airLine4]) ctx.stroke(l);

    // 6 — hard structures
    this._blit(ctx, L.hard);

    // 7 — mandible + lower incisor
    ctx.save();
    ctx.translate(JAW_PIVOT[0], JAW_PIVOT[1]);
    ctx.rotate(-F.th);
    ctx.translate(-JAW_PIVOT[0], -JAW_PIVOT[1]);
    this._paint(ctx, S.mandible, this._boneFill(ctx, 0, 1, 1.6, 4.4), PAL.boneLine, 1.2);
    this._paint(ctx, S.lowerRoot, "#f6efdc", PAL.toothLine, 0.9);
    const tgL = ctx.createLinearGradient(-0.1, 0, 0.7, 0);
    tgL.addColorStop(0, PAL.tooth); tgL.addColorStop(1, PAL.toothShade);
    this._paint(ctx, S.lowerCrown, tgL, PAL.toothLine, 1.3);
    ctx.restore();

    // 8 — hyoid + larynx folds
    ctx.save();
    ctx.translate(F.hyoid[0], F.hyoid[1]);
    ctx.rotate(-0.42);
    ctx.beginPath(); ctx.ellipse(0, 0, 0.46, 0.2, 0, 0, Math.PI * 2);
    ctx.restore();
    ctx.fillStyle = this._boneFill(ctx, 4.2, 4.3, 5.0, 4.8); ctx.fill();
    ctx.strokeStyle = PAL.boneLine; ctx.lineWidth = 1.2 * PX; ctx.stroke();

    ctx.save();
    ctx.clip(F.air);
    this._drawLarynxFolds(ctx, voiced, osc, vibAmp, vibPhase);
    ctx.restore();

    // 9 — floor of mouth + tongue
    this._paint(ctx, F.geniohyoid, "#dd9488", "#a8625c", 1.1);
    ctx.strokeStyle = "rgba(150,70,66,.35)"; ctx.lineWidth = 1 * PX; ctx.stroke(F.geniohyoidMid);
    const tgr = ctx.createLinearGradient(0, F.top[1] - 0.2, 0, 4.3);
    tgr.addColorStop(0, PAL.tongueHi);
    tgr.addColorStop(0.45, PAL.tongueMid);
    tgr.addColorStop(1, PAL.tongueLo);
    ctx.fillStyle = tgr;
    ctx.fill(F.tongue);
    ctx.save();
    ctx.clip(F.tongue);
    ctx.strokeStyle = "rgba(140,40,62,.20)";
    ctx.lineWidth = 1.2 * PX;
    for (const q of F.fibres) {
      const m = mix(F.genial, q, 0.5);
      ctx.beginPath();
      ctx.moveTo(F.genial[0], F.genial[1]);
      ctx.quadraticCurveTo(m[0] - 0.12, m[1] - 0.28, q[0], q[1]);
      ctx.stroke();
    }
    ctx.strokeStyle = "rgba(255,255,255,.30)";
    ctx.lineWidth = 9 * PX;
    ctx.stroke(F.tongueTop);
    ctx.restore();
    ctx.strokeStyle = "rgba(122,40,56,.55)";
    ctx.lineWidth = 1.3 * PX;
    ctx.stroke(F.tongueBase);
    ctx.strokeStyle = PAL.tongueLine;
    ctx.lineWidth = 1.9 * PX;
    ctx.stroke(F.tongueLine);

    const ttMark = state.fusionTongue;
    if (ttMark && ttMark.vis > 0.25 && F.tipPt) {
      const q = F.tipPt, rr = 0.14 + 0.12 * ttMark.vis;
      ctx.beginPath(); ctx.arc(q[0], q[1], rr, 0, 2 * Math.PI);
      ctx.fillStyle = state.tongueCue.dental ? "rgba(251,113,133,.85)" : "rgba(251,113,133,.35)";
      ctx.fill();
      ctx.strokeStyle = "rgba(255,255,255,.9)"; ctx.lineWidth = 1.2 * PX; ctx.stroke();
      if (state.tongueCue.dental) {
        ctx.fillStyle = "#7c2d3c"; ctx.font = (3.2 * PX) + "px sans-serif";
        ctx.textAlign = "center"; ctx.textBaseline = "middle";
        ctx.fillText("th", q[0], q[1] - rr - 0.42);
      }
    }

    // 10 — epiglottis
    this._paint(ctx, F.epi, "#f3b7a6", PAL.velumLine, 1.3);
    ctx.strokeStyle = "rgba(255,246,222,.85)"; ctx.lineWidth = 2.4 * PX; ctx.stroke(F.epiCore);

    // 11 — velum
    const vg = ctx.createLinearGradient(4.6, 0, 5.7, 0);
    vg.addColorStop(0, "#f2c8b6");
    vg.addColorStop(1, PAL.velumHi);
    this._paint(ctx, F.velum, vg, null, 0);
    ctx.save();
    ctx.clip(F.velum);
    const vg2 = ctx.createLinearGradient(0, -2.8, 0, 0.4);
    vg2.addColorStop(0, "rgba(226,130,126,0)"); vg2.addColorStop(1, "rgba(214,104,108,.55)");
    ctx.fillStyle = vg2; ctx.fillRect(4.6, -3.2, 3.4, 4);
    ctx.restore();
    ctx.strokeStyle = PAL.velumLine; ctx.lineWidth = 1.6 * PX; ctx.stroke(F.velum);
    ctx.fillStyle = "#f2c8b6";
    ctx.beginPath(); ctx.ellipse(4.86, -2.17, 0.16, 0.17, 0, 0, Math.PI * 2); ctx.fill();

    // 12 — lips blush + skin outline
    ctx.save();
    ctx.clip(F.sil);
    for (const q of [[F.upTip[0] - 0.22, F.upTip[1] - 0.2], [F.lowTip[0] - 0.2, F.lowTip[1] + 0.25]]) {
      const lg = ctx.createRadialGradient(q[0], q[1], 0.05, q[0], q[1], 0.72);
      lg.addColorStop(0, "rgba(206,84,96,.62)");
      lg.addColorStop(0.6, "rgba(214,100,106,.30)");
      lg.addColorStop(1, "rgba(214,100,106,0)");
      ctx.fillStyle = lg;
      ctx.fillRect(q[0] - 0.8, q[1] - 0.8, 1.6, 1.6);
    }
    ctx.restore();
    ctx.strokeStyle = PAL.skinLine;
    ctx.lineWidth = 2.0 * PX;
    ctx.stroke(S.faceLine);
    ctx.stroke(F.skinUp);
    ctx.stroke(F.skinLow);

    // 13 — radiated sound & frication hiss
    const oralAmp = Math.max(vibAmp, 0.7 * state.fricAmp) * clamp(F.lipGap / 0.3, 0, 1);
    if (oralAmp > 0.03) {
      this._drawSoundWaves(ctx, (F.upTip[0] + F.lowTip[0]) / 2 - 0.35, (F.upTip[1] + F.lowTip[1]) / 2, Math.PI, oralAmp, state.now);
    }
    if (state.fricAmp > 0.05) {
      const t = state.now / 1000;
      ctx.strokeStyle = `rgba(14,143,160,${0.6 * state.fricAmp})`;
      ctx.lineWidth = 1.3 * PX;
      for (let k = 0; k < 5; k++) {
        const u = (t * 2.6 + k / 5) % 1;
        const x = lerp(F.tip[0] - 0.25, F.upTip[0] - 0.5, u);
        const y = lerp(F.tip[1] + 0.15, (F.upTip[1] + F.lowTip[1]) / 2, Math.min(1, u * 1.6)) + 0.07 * Math.sin(40 * u + k * 2.1);
        ctx.globalAlpha = Math.sin(Math.PI * u);
        ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(x - 0.2, y + 0.03 * Math.sin(k * 5 + 30 * u)); ctx.stroke();
      }
      ctx.globalAlpha = 1;
    }
    if (vibAmp * n > 0.05) this._drawSoundWaves(ctx, -2.1, -2.2, Math.PI * 0.72, vibAmp * n, state.now);

    ctx.restore();
    this._blit(ctx, L.fade);
  }

  _drawLarynxFolds(ctx, voiced, osc, vibAmp, vibPhase) {
    const x0 = 5.62, x1 = 6.76, y = 6.3;
    if (voiced) {
      const g = ctx.createRadialGradient(6.2, y, 0.1, 6.2, y, 1.25);
      g.addColorStop(0, `rgba(14,143,160,${0.30 * vibAmp * (0.55 + 0.45 * osc)})`);
      g.addColorStop(1, "rgba(14,143,160,0)");
      ctx.fillStyle = g;
      ctx.fillRect(4.9, 5.0, 2.6, 2.6);
    }
    ctx.strokeStyle = "rgba(232,150,140,.9)";
    ctx.lineWidth = 4.2 * PX;
    ctx.beginPath(); ctx.moveTo(x0 + 0.08, y - 0.33); ctx.lineTo(x1 + 0.02, y - 0.36); ctx.stroke();
    ctx.strokeStyle = "rgba(120,48,56,.55)";
    ctx.lineWidth = 1.2 * PX;
    ctx.beginPath(); ctx.moveTo(x0 + 0.1, y - 0.17); ctx.lineTo(x1 - 0.04, y - 0.19); ctx.stroke();
    const wave = (lw, style) => {
      ctx.strokeStyle = style; ctx.lineWidth = lw * PX;
      ctx.beginPath();
      for (let i = 0; i <= 16; i++) {
        const t = i / 16, x = lerp(x0, x1, t);
        const yy = y + (voiced ? 0.055 * vibAmp * Math.sin(t * 9 - vibPhase) * Math.sin(Math.PI * t) : 0);
        if (i) ctx.lineTo(x, yy); else ctx.moveTo(x, yy);
      }
      ctx.stroke();
    };
    wave(6.4, voiced ? PAL.accent : "#b98f86");
    wave(4.4, "#fff7ea");
  }

  _drawSoundWaves(ctx, x, y, dir, amp, now) {
    const ph = (now / 900) % 1;
    for (let k = 0; k < 3; k++) {
      const t = (ph + k / 3) % 1;
      ctx.strokeStyle = `rgba(14,143,160,${0.55 * amp * (1 - t)})`;
      ctx.lineWidth = 2 * PX;
      ctx.beginPath();
      ctx.arc(x, y, 0.35 + 1.5 * t, dir - 0.62, dir + 0.62);
      ctx.stroke();
    }
  }

  _drawTargetGhost(ctx, state) {
    const ipa = this._currentTarget(state);
    if (!ipa || (state.mode === "demo" && !state.running)) return;
    const G = this._ghostFor(ipa);
    const col = state.gender === "m" ? "37,99,235" : "109,40,217";
    ctx.save();
    ctx.translate(OX, OY); ctx.scale(CM, CM);
    ctx.lineCap = "round";
    ctx.setLineDash([5 * PX, 5 * PX]);
    ctx.strokeStyle = "rgba(255,255,255,.75)"; ctx.lineWidth = 4.2 * PX; ctx.stroke(G.tongueTop);
    ctx.strokeStyle = `rgba(${col},.85)`; ctx.lineWidth = 2 * PX; ctx.stroke(G.tongueTop);
    ctx.setLineDash([]);
    ctx.restore();

    const [tx, ty] = toPx(G.top);
    ctx.font = "700 12px -apple-system, system-ui, sans-serif";
    const label = "target /" + ipa + "/";
    const w = ctx.measureText(label).width + 14;
    const bx = clamp(tx - w / 2, 300, 520), by = Math.max(250, ty - 30);
    this._roundRect(ctx, bx, by, w, 19, 9.5);
    ctx.fillStyle = `rgba(${col},.92)`; ctx.fill();
    ctx.fillStyle = "#fff"; ctx.textAlign = "center"; ctx.textBaseline = "middle";
    ctx.fillText(label, bx + w / 2, by + 10);
  }

  _drawLabels(ctx, F, state) {
    const A = F.anchor;
    const voiced = state.voicing > 0.02;
    const f0 = state.latest && state.latest.f0 ? Math.round(state.latest.f0) : null;
    const n = state.velum;
    const jawPct = Math.round(100 * clamp((state.art.jaw - 1) / 10, 0, 1));
    const L = [
      ["Nasal cavity", 206, A.nasal],
      ["Hard palate", 244, A.palate],
      ["Alveolar ridge", 276, A.ridge],
      ["Lips", 306, A.lips, lipStateLabel(state.art)],
      ["Teeth", 346, A.teeth],
      ["Tongue tip", 384, A.tip, F.tip[1] < -0.55 ? "raised" : "down"],
      ["Jaw", 432, A.jaw, jawPct + "% open"],
    ];
    const Rt = [
      ["Velum (soft palate)", 196, A.velum, n > 0.55 ? "lowered · nasal" : n > 0.22 ? "partly lowered" : "raised · oral"],
      ["Uvula", 242, A.uvula],
      ["Pharynx", 290, A.pharynx],
      ["Tongue", 338, A.root, tongueStateLabel(state.art, F)],
      ["Epiglottis", 396, A.epi],
      ["Hyoid bone", 440, A.hyoid],
      ["Vocal folds", 492, A.folds, voiced ? "vibrating" + (f0 ? " · " + f0 + " Hz" : "") : "apart · voiceless"],
      ["Esophagus", 548, A.eso],
      ["Trachea", 592, A.trachea],
    ];
    ctx.lineCap = "round";
    ctx.textBaseline = "middle";
    const one = (side, [text, y, anchor, sub]) => {
      const [ax, ay] = toPx(anchor);
      ctx.font = "600 12.5px -apple-system, system-ui, sans-serif";
      const w = ctx.measureText(text).width;
      const tx = side < 0 ? 14 : 674;
      const sx = side < 0 ? tx + w + 7 : tx - 7;
      ctx.strokeStyle = PAL.leader; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(sx, y); ctx.lineTo(ax, ay); ctx.stroke();
      ctx.beginPath(); ctx.arc(ax, ay, 2.6, 0, Math.PI * 2);
      ctx.fillStyle = "#fff"; ctx.fill();
      ctx.strokeStyle = "rgba(58,49,45,.8)"; ctx.lineWidth = 1.2; ctx.stroke();
      ctx.textAlign = "left";
      ctx.strokeStyle = "rgba(247,250,252,.95)"; ctx.lineWidth = 3.5; ctx.lineJoin = "round";
      ctx.strokeText(text, tx, y);
      ctx.fillStyle = PAL.label; ctx.fillText(text, tx, y);
      if (sub) {
        ctx.font = "600 10.5px -apple-system, system-ui, sans-serif";
        ctx.strokeText(sub, tx, y + 14);
        ctx.fillStyle = PAL.sub; ctx.fillText(sub, tx, y + 14);
      }
    };
    for (const it of L) one(-1, it);
    for (const it of Rt) one(1, it);
  }

  _drawVowelInset(ctx, state) {
    const { x, y, w, h } = VSPACE;
    this._roundRect(ctx, x, y, w, h, 12);
    ctx.fillStyle = "rgba(255,255,255,.96)"; ctx.fill();
    this._roundRect(ctx, x, y, w, h, 12);
    ctx.strokeStyle = "rgba(70,56,50,.14)"; ctx.lineWidth = 1; ctx.stroke();

    ctx.font = "700 9px -apple-system, system-ui, sans-serif";
    ctx.fillStyle = "#8a7b74"; ctx.textAlign = "left"; ctx.textBaseline = "middle";
    ctx.fillText("VOWEL SPACE", x + 12, y + 14);
    ctx.font = "500 8.5px -apple-system, system-ui, sans-serif";
    ctx.fillStyle = "#a59a94";
    ctx.textAlign = "right"; ctx.fillText("front ← F2 → back", x + w - 10, y + 14);

    const px0 = x + 16, px1 = x + w - 16, py0 = y + 32, py1 = y + h - 16;
    const bx0 = toBark(3000), bx1 = toBark(750), by0 = toBark(230), by1 = toBark(1000);
    const map = (f1, f2) => [
      px0 + clamp((bx0 - toBark(f2)) / (bx0 - bx1), -0.05, 1.05) * (px1 - px0),
      py0 + clamp((toBark(f1) - by0) / (by1 - by0), -0.05, 1.05) * (py1 - py0),
    ];
    const refs = {};
    for (const v of VOWELS) refs[v.ipa] = state.gender === "m" ? v.m : v.w;
    ctx.beginPath();
    ["i", "æ", "ɑ", "u"].forEach((k, i) => {
      const [qx, qy] = map(refs[k].f1, refs[k].f2);
      if (i) ctx.lineTo(qx, qy); else ctx.moveTo(qx, qy);
    });
    ctx.closePath();
    ctx.fillStyle = "rgba(37,99,235,.05)"; ctx.fill();
    ctx.strokeStyle = "rgba(37,99,235,.18)"; ctx.lineWidth = 1; ctx.stroke();

    const refColor = state.gender === "m" ? "#2563eb" : "#6d28d9";
    const tgt = this._currentTarget(state);
    const NUDGE = { "i": [-8, 0], "ɪ": [8, -2], "ɛ": [8, 3], "æ": [-9, 4], "ɑ": [0, 10], "ɔ": [9, 2],
                    "ʊ": [8, 2], "u": [8, -3], "ʌ": [-9, 2], "ɝ": [-1, -9] };
    ctx.font = "700 11px -apple-system, system-ui, sans-serif";
    ctx.textBaseline = "middle"; ctx.textAlign = "center";
    for (const v of VOWELS) {
      const [qx, qy] = map(refs[v.ipa].f1, refs[v.ipa].f2);
      if (v.ipa === tgt) {
        ctx.beginPath(); ctx.arc(qx, qy, 7.5, 0, Math.PI * 2);
        ctx.fillStyle = state.gender === "m" ? "rgba(37,99,235,.16)" : "rgba(109,40,217,.16)"; ctx.fill();
      }
      ctx.beginPath(); ctx.arc(qx, qy, 2.4, 0, Math.PI * 2);
      ctx.fillStyle = refColor; ctx.fill();
      const [ox, oy] = NUDGE[v.ipa];
      ctx.fillText(v.ipa, qx + ox, qy + oy);
    }
    for (let i = 0; i < state.userDots.length; i++) {
      const [qx, qy] = map(state.userDots[i].f1, state.userDots[i].f2);
      ctx.globalAlpha = 0.15 + 0.5 * (i / Math.max(1, state.userDots.length - 1));
      ctx.fillStyle = "#f43f5e";
      ctx.beginPath(); ctx.arc(qx, qy, 2.2, 0, Math.PI * 2); ctx.fill();
    }
    ctx.globalAlpha = 1;
    if (state.latest && state.now - state.lastVoicedAt < 1200) {
      const [qx, qy] = map(state.latest.f1, state.latest.f2);
      ctx.beginPath(); ctx.arc(qx, qy, 8, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(244,63,94,.18)"; ctx.fill();
      ctx.beginPath(); ctx.arc(qx, qy, 4, 0, Math.PI * 2);
      ctx.fillStyle = "#f43f5e"; ctx.fill();
      ctx.strokeStyle = "#fff"; ctx.lineWidth = 1.5; ctx.stroke();
    }
  }

  _drawGlottisInset(ctx, state) {
    const { x, y, r } = GLOT;
    const vibAmp = state.voicing;
    const voiced = vibAmp > 0.02;
    const osc = voiced ? 0.5 + 0.5 * Math.sin(state.vibPhase) : 0;
    const half = voiced ? 0.015 + 0.085 * osc * (0.5 + 0.5 * vibAmp) : 0.30;

    ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fillStyle = "#fff"; ctx.fill();
    ctx.save();
    ctx.beginPath(); ctx.arc(x, y, r - 4, 0, Math.PI * 2); ctx.clip();
    const g = ctx.createRadialGradient(x, y, 4, x, y, r);
    g.addColorStop(0, "#f5b9ad"); g.addColorStop(1, "#e48f88");
    ctx.fillStyle = g; ctx.fillRect(x - r, y - r, 2 * r, 2 * r);
    if (voiced) {
      const gg = ctx.createRadialGradient(x, y, 2, x, y, r);
      gg.addColorStop(0, `rgba(14,143,160,${0.30 * vibAmp})`); gg.addColorStop(1, "rgba(14,143,160,0)");
      ctx.fillStyle = gg; ctx.fillRect(x - r, y - r, 2 * r, 2 * r);
    }
    const ax = x - r * 0.56, ay = y, Lf = r * 1.02;
    const ex = ax + Lf * Math.cos(half), dy = Lf * Math.sin(half);
    ctx.beginPath();
    ctx.moveTo(ax, ay); ctx.lineTo(ex, ay - dy);
    ctx.quadraticCurveTo(ex + 6, ay, ex, ay + dy);
    ctx.closePath();
    ctx.fillStyle = "#4f1a22"; ctx.fill();
    ctx.lineCap = "round";
    for (const s of [-1, 1]) {
      ctx.beginPath(); ctx.moveTo(ax, ay + s * 2.2); ctx.lineTo(ex, ay + s * (dy + 3.2));
      ctx.strokeStyle = "#c79a8e"; ctx.lineWidth = 9; ctx.stroke();
      ctx.strokeStyle = "#fff8ec"; ctx.lineWidth = 6.4; ctx.stroke();
      ctx.beginPath(); ctx.arc(ex + 4, ay + s * (dy + 6.5), 5.2, 0, Math.PI * 2);
      ctx.fillStyle = "#ee9f96"; ctx.fill();
      ctx.strokeStyle = "rgba(150,70,70,.6)"; ctx.lineWidth = 1; ctx.stroke();
    }
    ctx.restore();
    ctx.beginPath(); ctx.arc(x, y, r - 4, 0, Math.PI * 2);
    ctx.strokeStyle = "rgba(150,80,74,.55)"; ctx.lineWidth = 1.2; ctx.stroke();
    ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.strokeStyle = voiced ? PAL.accent : "rgba(70,56,50,.18)"; ctx.lineWidth = voiced ? 2 : 1; ctx.stroke();

    ctx.textAlign = "center"; ctx.textBaseline = "middle";
    ctx.font = "700 9px -apple-system, system-ui, sans-serif";
    ctx.fillStyle = "#8a7b74";
    ctx.fillText("VOCAL FOLDS · FROM ABOVE", x + 8, y + r + 14);
    ctx.font = "600 11px -apple-system, system-ui, sans-serif";
    ctx.fillStyle = voiced ? PAL.sub : "#6b5f59";
    const f0 = state.latest && state.latest.f0 ? Math.round(state.latest.f0) : null;
    ctx.fillText(voiced ? "voiced" + (f0 ? " · " + f0 + " Hz" : "") : "open · no voice", x + 8, y + r + 29);
  }

  _drawCamLandmarks(ctx, lm, x, y, w, h) {
    const X = p => x + (1 - p.x) * w;
    const Y = p => y + p.y * h;
    const stroke = (idx, color, lw) => {
      ctx.beginPath();
      idx.forEach((i, k) => {
        const p = lm[i];
        if (!p) return;
        if (k) ctx.lineTo(X(p), Y(p)); else ctx.moveTo(X(p), Y(p));
      });
      ctx.closePath();
      ctx.strokeStyle = color;
      ctx.lineWidth = lw;
      ctx.stroke();
    };
    ctx.save();
    ctx.lineJoin = "round";
    ctx.lineCap = "round";
    stroke(CAM_LIP_OUTER, "rgba(18,10,8,.55)", 2.6);
    stroke(CAM_LIP_OUTER, "rgba(255,255,255,.95)", 1.3);
    stroke(CAM_LIP_INNER, "rgba(255,190,170,.95)", 1.1);
    ctx.restore();
  }

  _drawCameraPanel(ctx, cam) {
    if (!cam || (!cam.on && !cam.busy)) return;
    const { x, y, w, h } = CAM_PANEL;
    const r = 10;
    ctx.save();
    this._roundRect(ctx, x, y, w, h, r);
    ctx.fillStyle = "#1f1a17";
    ctx.fill();

    ctx.save();
    this._roundRect(ctx, x, y, w, h, r);
    ctx.clip();
    let faceRect = { x, y, w, h };
    const vid = cam.videoEl;
    if (vid && vid.readyState >= 2) {
      const vw = vid.videoWidth || 640, vh = vid.videoHeight || 480;
      faceRect = camContainRect(vw, vh, x, y, w, h);
      ctx.save();
      ctx.translate(x + w, y);
      ctx.scale(-1, 1);
      const mx = w - (faceRect.x - x) - faceRect.w;
      ctx.drawImage(vid, mx, faceRect.y - y, faceRect.w, faceRect.h);
      ctx.restore();
    } else {
      ctx.fillStyle = "#2a2320";
      ctx.fillRect(x, y, w, h);
      ctx.fillStyle = "rgba(255,255,255,.75)";
      ctx.font = "10px -apple-system, system-ui, sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText("camera…", x + w / 2, y + h / 2);
    }
    if (cam.landmarks) this._drawCamLandmarks(ctx, cam.landmarks, faceRect.x, faceRect.y, faceRect.w, faceRect.h);
    ctx.restore();

    this._roundRect(ctx, x, y, w, h, r);
    ctx.strokeStyle = "rgba(255,255,255,.88)";
    ctx.lineWidth = 1.5;
    ctx.stroke();

    this._roundRect(ctx, x + 5, y + 5, 38, 14, 5);
    ctx.fillStyle = "rgba(20,12,10,.58)";
    ctx.fill();
    ctx.fillStyle = "#fff";
    ctx.font = "700 8px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText("FRONT", x + 9, y + 12);

    if (cam.on && !cam.landmarks) {
      ctx.fillStyle = "rgba(20,12,10,.55)";
      this._roundRect(ctx, x + w - 52, y + 5, 46, 14, 5);
      ctx.fill();
      ctx.fillStyle = "#ffd9c9";
      ctx.font = "600 8px -apple-system, system-ui, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("no face", x + w - 29, y + 12);
    }
    ctx.restore();
  }
}
