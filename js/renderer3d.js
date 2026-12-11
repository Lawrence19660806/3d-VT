/* =======================================================================
 * Interactive Full-3D Transparent Vocal Tract Renderer (Three.js).
 *
 * Full 360° transparent-articulators view (NO cutaway slicing plane!):
 *   - Loads real MRI/CT-derived BodyParts3D human anatomy from assets/anatomy.bin:
 *       28 permanent teeth, upper & lower gingiva, maxillae, mandible,
 *       cranium, inferior nasal conchae, C1-C7 cervical vertebrae, hyoid,
 *       thyroid & cricoid cartilages, epiglottis, arytenoids, and trachea.
 *   - Full 3D open-eye, open-mouth Loop-subdivided sculpted human face mesh
 *     with live jaw/lip/chin vertex animation, subtle translucent eyes, and
 *     complete transparent head/neck skin shell.
 *   - Every articulator is rendered as a complete, whole 3D organ with
 *     harmonious layered transparent colors (strict inner->outer renderOrder
 *     + depthWrite:false on outer translucent shells -> zero cutaway planes,
 *     zero Z-fighting, zero flashing while rotating 360°!).
 *
 * Coordinate convention (exact cm-space alignment with renderer2d.js):
 *   x =  x2d   (face / lips look -X left; pharynx/spine are +X right)
 *   y = -y2d   (+Y is up: forehead/palate above, larynx/trachea below)
 *   z =  0     (midsagittal plane; -Z far/left side, +Z near/right side)
 * ===================================================================== */

import * as THREE from "../vendor/three/three.module.min.js";
import { OrbitControls } from "../vendor/three/OrbitControls.js";
import {
  VOWEL_POSE, DEG,
  CAM_LIP_OUTER, CAM_LIP_INNER,
  clamp, lerp,
} from "./constants.js";
import {
  JAW_PIVOT, PALATE, PHAR_WALL,
  buildFrame,
} from "./renderer2d.js";
import { nearestVowel } from "./fusion.js";

/* ======================= Full-3D Camera Presets ======================= */
export const CAM_PRESETS = {
  front34: {
    label: "Front 3/4",
    pos: [-22.5, 3.2, 21.5],
    target: [2.2, 1.8, 0],
  },
  side: {
    label: "Side profile",
    pos: [3.2, 1.4, 30.0],
    target: [3.6, 1.0, 0],
  },
  lips: {
    label: "Lips & teeth",
    pos: [-13.8, 0.8, 7.6],
    target: [-0.2, 0.2, 0],
  },
  inside: {
    label: "Oral vault",
    pos: [-11.5, 4.2, 11.8],
    target: [2.4, 0.2, 0],
  },
  glottis: {
    label: "Vocal folds",
    pos: [0.8, -2.0, 7.4],
    target: [6.45, -5.85, 0],
  },
};

const GLOTTIS_POS = { x: 6.45, y: -5.92 };

/* ======================= Spline helpers ======================= */
function sampleCatmull1D(arr, t) {
  const n = arr.length;
  const f = clamp(t, 0, 1) * (n - 1);
  const i = Math.min(n - 2, Math.floor(f));
  const u = f - i;
  const p0 = arr[Math.max(0, i - 1)];
  const p1 = arr[i];
  const p2 = arr[i + 1];
  const p3 = arr[Math.min(n - 1, i + 2)];
  const u2 = u * u, u3 = u2 * u;
  return 0.5 * (
    (2 * p1) +
    (-p0 + p2) * u +
    (2 * p0 - 5 * p1 + 4 * p2 - p3) * u2 +
    (-p0 + 3 * p1 - 3 * p2 + p3) * u3
  );
}

function resampleSmooth2D(pts, count) {
  const xs = pts.map(p => p[0]);
  const ys = pts.map(p => p[1]);
  const out = [];
  for (let k = 0; k < count; k++) {
    const t = k / (count - 1);
    out.push([sampleCatmull1D(xs, t), sampleCatmull1D(ys, t)]);
  }
  return out;
}

/* ======================= Compact Binary Anatomy Loader (LVT1) ======================= */
let _anatomyPromise = null;
function loadAnatomyPack() {
  if (_anatomyPromise) return _anatomyPromise;
  const url = new URL("../assets/anatomy.bin", import.meta.url).href;
  _anatomyPromise = fetch(url)
    .then((r) => {
      if (!r.ok) throw new Error(`anatomy.bin HTTP ${r.status}`);
      return r.arrayBuffer();
    })
    .then((buf) => {
      const dv = new DataView(buf);
      const magic = String.fromCharCode(dv.getUint8(0), dv.getUint8(1), dv.getUint8(2), dv.getUint8(3));
      if (magic !== "LVT1") throw new Error("Invalid anatomy pack magic: " + magic);
      const headerLen = dv.getUint32(4, true);
      const headerText = new TextDecoder().decode(new Uint8Array(buf, 8, headerLen));
      const meta = JSON.parse(headerText);
      const payloadOff = 8 + headerLen;

      const pack = {};
      for (const m of meta.meshes) {
        const vCount = m.vCount;
        const iCount = m.iCount;
        const qpos = new Uint16Array(buf, payloadOff + m.posOff, vCount * 3);
        const pos = new Float32Array(vCount * 3);
        const [mnx, mny, mnz] = m.min;
        const sx = (m.max[0] - mnx) / 65535;
        const sy = (m.max[1] - mny) / 65535;
        const sz = (m.max[2] - mnz) / 65535;
        for (let i = 0; i < vCount; i++) {
          const k = i * 3;
          pos[k] = mnx + qpos[k] * sx;
          pos[k + 1] = mny + qpos[k + 1] * sy;
          pos[k + 2] = mnz + qpos[k + 2] * sz;
        }
        const idx = m.iBytes === 4
          ? new Uint32Array(buf, payloadOff + m.idxOff, iCount)
          : new Uint16Array(buf, payloadOff + m.idxOff, iCount);

        const geo = new THREE.BufferGeometry();
        geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
        geo.setIndex(new THREE.BufferAttribute(new (m.iBytes === 4 ? Uint32Array : Uint16Array)(idx), 1));
        geo.computeVertexNormals();

        // Keep basePos as an independent copy so _deformFaceMesh never compounds in-place!
        const entry = { geo, basePos: new Float32Array(pos) };
        if (m.wOff >= 0) {
          const stride = m.wStride || 4;
          const wRaw = new Uint8Array(buf, payloadOff + m.wOff, vCount * stride);
          entry.weights = new Uint8Array(wRaw);
          entry.wStride = stride;

          const lipMask = new Float32Array(vCount);
          const feat = new Float32Array(vCount * 4);
          for (let i = 0; i < vCount; i++) {
            const o = i * stride;
            lipMask[i] = wRaw[o + 3] / 255;
            if (stride >= 8) {
              feat[i * 4]     = wRaw[o + 4] / 255;
              feat[i * 4 + 1] = wRaw[o + 5] / 255;
              feat[i * 4 + 2] = wRaw[o + 6] / 255;
              feat[i * 4 + 3] = wRaw[o + 7] / 255;
            }
          }
          geo.setAttribute("aLipMask", new THREE.BufferAttribute(lipMask, 1));
          geo.setAttribute("aFeat", new THREE.BufferAttribute(feat, 4));
        }
        pack[m.name] = entry;
      }
      return pack;
    });
  return _anatomyPromise;
}

/* ======================= Procedural Studio IBL & Textures ======================= */
function createStudioEnvMap(renderer) {
  const pmrem = new THREE.PMREMGenerator(renderer);
  const envScene = new THREE.Scene();
  envScene.background = new THREE.Color(0x131d2e);

  const addPanel = (color, intensity, pos, rot, sx, sy) => {
    const mat = new THREE.MeshBasicMaterial({
      color: new THREE.Color(color).multiplyScalar(intensity),
      side: THREE.DoubleSide,
    });
    const m = new THREE.Mesh(new THREE.PlaneGeometry(sx, sy), mat);
    m.position.set(...pos);
    m.rotation.set(...rot);
    envScene.add(m);
  };
  addPanel(0xfff5e8, 3.2, [-15, 15, 15], [0.45, 0.72, 0], 14, 11);
  addPanel(0x93c5fd, 2.4, [16, 9, -12], [0.22, -0.82, 0], 14, 12);
  addPanel(0xf8fafc, 2.0, [0, 20, 3], [Math.PI / 2, 0, 0], 16, 10);
  addPanel(0x6b3235, 0.9, [0, -15, 6], [-Math.PI / 2, 0, 0], 18, 12);

  const envRT = pmrem.fromScene(envScene, 0.04);
  pmrem.dispose();
  return envRT.texture;
}

function createBackdropTexture() {
  const c = document.createElement("canvas");
  c.width = 512; c.height = 512;
  const g = c.getContext("2d");
  const rad = g.createRadialGradient(256, 224, 24, 256, 260, 360);
  rad.addColorStop(0.0, "#223047");
  rad.addColorStop(0.48, "#141d2e");
  rad.addColorStop(1.0, "#090d16");
  g.fillStyle = rad;
  g.fillRect(0, 0, 512, 512);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function heightToNormalTexture(heightCanvas, strength = 1.2, wrap = THREE.ClampToEdgeWrapping) {
  const w = heightCanvas.width, h = heightCanvas.height;
  const src = heightCanvas.getContext("2d").getImageData(0, 0, w, h).data;
  const outC = document.createElement("canvas");
  outC.width = w; outC.height = h;
  const og = outC.getContext("2d");
  const img = og.createImageData(w, h);
  const dst = img.data;
  const sample = (x, y) => {
    const cx = wrap === THREE.RepeatWrapping ? ((x % w) + w) % w : Math.max(0, Math.min(w - 1, x));
    const cy = wrap === THREE.RepeatWrapping ? ((y % h) + h) % h : Math.max(0, Math.min(h - 1, y));
    return src[(cy * w + cx) * 4] / 255;
  };
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const tl = sample(x - 1, y - 1), t = sample(x, y - 1), tr = sample(x + 1, y - 1);
      const l = sample(x - 1, y), r = sample(x + 1, y);
      const bl = sample(x - 1, y + 1), b = sample(x, y + 1), br = sample(x + 1, y + 1);
      const dx = (tr + 2 * r + br - tl - 2 * l - bl) * strength;
      const dy = (bl + 2 * b + br - tl - 2 * t - tr) * strength;
      const dz = 1.0;
      const len = Math.hypot(dx, dy, dz) || 1;
      const k = (y * w + x) * 4;
      dst[k] = Math.round(((-dx / len) * 0.5 + 0.5) * 255);
      dst[k + 1] = Math.round(((-dy / len) * 0.5 + 0.5) * 255);
      dst[k + 2] = Math.round(((dz / len) * 0.5 + 0.5) * 255);
      dst[k + 3] = 255;
    }
  }
  og.putImageData(img, 0, 0);
  const tex = new THREE.CanvasTexture(outC);
  tex.wrapS = tex.wrapT = wrap;
  return tex;
}

function createTongueTextures() {
  const w = 256, h = 256;
  const colC = document.createElement("canvas"); colC.width = w; colC.height = h;
  const cg = colC.getContext("2d");

  const grad = cg.createLinearGradient(0, 0, 0, h);
  grad.addColorStop(0.0, "#ee7a84");
  grad.addColorStop(0.35, "#e06472");
  grad.addColorStop(0.75, "#ca4f5f");
  grad.addColorStop(1.0, "#a83c4e");
  cg.fillStyle = grad;
  cg.fillRect(0, 0, w, h);

  const lat = cg.createLinearGradient(0, 0, w, 0);
  lat.addColorStop(0.0, "rgba(115,24,40,0.28)");
  lat.addColorStop(0.26, "rgba(255,222,218,0.14)");
  lat.addColorStop(0.50, "rgba(105,22,38,0.30)");
  lat.addColorStop(0.74, "rgba(255,222,218,0.14)");
  lat.addColorStop(1.0, "rgba(115,24,40,0.28)");
  cg.fillStyle = lat;
  cg.fillRect(0, 0, w, h);

  const htC = document.createElement("canvas"); htC.width = w; htC.height = h;
  const hg = htC.getContext("2d");
  hg.fillStyle = "#808080";
  hg.fillRect(0, 0, w, h);

  const rghC = document.createElement("canvas"); rghC.width = w; rghC.height = h;
  const rg = rghC.getContext("2d");
  const rGrad = rg.createRadialGradient(w * 0.5, h * 0.42, 14, w * 0.5, h * 0.45, w * 0.55);
  rGrad.addColorStop(0.0, "#7c7c7c");
  rGrad.addColorStop(0.55, "#5c5c5c");
  rGrad.addColorStop(1.0, "#383838");
  rg.fillStyle = rGrad;
  rg.fillRect(0, 0, w, h);

  let seed = 4219;
  const rand = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; };
  for (let i = 0; i < 4200; i++) {
    const x = rand() * w, y = rand() * h, r = 0.4 + rand() * 0.8;
    const bright = rand() > 0.48;
    cg.fillStyle = bright ? "rgba(255,218,215,0.05)" : "rgba(115,24,42,0.05)";
    cg.beginPath(); cg.arc(x, y, r, 0, Math.PI * 2); cg.fill();
    hg.fillStyle = bright ? "rgba(225,225,225,0.28)" : "rgba(55,55,55,0.24)";
    hg.beginPath(); hg.arc(x, y, r, 0, Math.PI * 2); hg.fill();
  }

  const map = new THREE.CanvasTexture(colC);
  map.colorSpace = THREE.SRGBColorSpace;
  const normalMap = heightToNormalTexture(htC, 0.65);
  const roughnessMap = new THREE.CanvasTexture(rghC);
  return { map, normalMap, roughnessMap };
}

function createLipTextures() {
  const w = 256, h = 128;
  const colC = document.createElement("canvas"); colC.width = w; colC.height = h;
  const cg = colC.getContext("2d");
  const grad = cg.createLinearGradient(0, 0, 0, h);
  grad.addColorStop(0.0, "#b48177");
  grad.addColorStop(0.24, "#c9968c");
  grad.addColorStop(0.50, "#d7a79c");
  grad.addColorStop(0.76, "#c69288");
  grad.addColorStop(1.0, "#ac7970");
  cg.fillStyle = grad;
  cg.fillRect(0, 0, w, h);

  const htC = document.createElement("canvas"); htC.width = w; htC.height = h;
  const hg = htC.getContext("2d");
  hg.fillStyle = "#808080";
  hg.fillRect(0, 0, w, h);

  let seed = 9187;
  const rand = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; };
  for (let i = 0; i < 180; i++) {
    const x = rand() * w;
    const alpha = 0.014 + rand() * 0.022;
    cg.strokeStyle = `rgba(105,62,56,${alpha})`;
    cg.lineWidth = 0.5 + rand() * 0.8;
    cg.beginPath(); cg.moveTo(x, 0); cg.lineTo(x + (rand() - 0.5) * 3, h); cg.stroke();
    hg.strokeStyle = `rgba(45,45,45,${0.12 + rand() * 0.14})`;
    hg.lineWidth = 0.8;
    hg.beginPath(); cg.moveTo(x, 0); cg.lineTo(x + (rand() - 0.5) * 3, h); cg.stroke();
  }
  const map = new THREE.CanvasTexture(colC);
  map.colorSpace = THREE.SRGBColorSpace;
  map.wrapS = THREE.RepeatWrapping;
  const normalMap = heightToNormalTexture(htC, 1.0, THREE.RepeatWrapping);
  return { map, normalMap };
}

function createEyeTexture() {
  const w = 256, h = 128;
  const c = document.createElement("canvas"); c.width = w; c.height = h;
  const g = c.getContext("2d");
  g.fillStyle = "#eae4dc";
  g.fillRect(0, 0, w, h);
  const radS = g.createRadialGradient(w * 0.5, h * 0.5, 18, w * 0.5, h * 0.5, 90);
  radS.addColorStop(0, "rgba(255,255,255,0)");
  radS.addColorStop(1, "rgba(180,140,136,0.35)");
  g.fillStyle = radS;
  g.fillRect(0, 0, w, h);
  const cx = w * 0.5, cy = h * 0.5;
  const irisG = g.createRadialGradient(cx, cy, 4, cx, cy, 24);
  irisG.addColorStop(0.0, "#1c1512");
  irisG.addColorStop(0.42, "#1c1512");
  irisG.addColorStop(0.46, "#6a4a36");
  irisG.addColorStop(0.84, "#4b3326");
  irisG.addColorStop(0.95, "#281e1a");
  irisG.addColorStop(1.0, "rgba(40,30,26,0)");
  g.fillStyle = irisG;
  g.beginPath(); g.arc(cx, cy, 25, 0, Math.PI * 2); g.fill();
  g.fillStyle = "rgba(255,255,255,0.88)";
  g.beginPath(); g.arc(cx - 5, cy - 6, 3.2, 0, Math.PI * 2); g.fill();
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

/* Warm full-3D transparent human face shader (FrontSide, depthWrite:false, zero clipping seams!) */
function createFaceSkinMaterial(alphaScale = 1.0) {
  return new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    side: THREE.FrontSide,
    uniforms: {
      uSkinLit:    { value: new THREE.Color(0xf6d3bc) },
      uSkinShade:  { value: new THREE.Color(0xa67460) },
      uBlush:      { value: new THREE.Color(0xdf9789) },
      uBrow:       { value: new THREE.Color(0x3f281f) },
      uEyeRim:     { value: new THREE.Color(0x5d3930) },
      uLipCol:     { value: new THREE.Color(0xc89288) },
      uFaceAlpha:  { value: 0.84 },
      uAlphaScale: { value: alphaScale },
    },
    vertexShader: `
      attribute float aLipMask;
      attribute vec4 aFeat; // x=brow, y=eyeRim, z=cheekWarm, w=oralWindow
      varying vec3 vNormalV;
      varying vec3 vViewPos;
      varying float vLipMask;
      varying vec4 vFeat;
      void main() {
        vLipMask = aLipMask;
        vFeat = aFeat;
        vec4 mvPosition = modelViewMatrix * vec4(position, 1.0);
        vViewPos = -mvPosition.xyz;
        vNormalV = normalize(normalMatrix * normal);
        gl_Position = projectionMatrix * mvPosition;
      }
    `,
    fragmentShader: `
      uniform vec3 uSkinLit;
      uniform vec3 uSkinShade;
      uniform vec3 uBlush;
      uniform vec3 uBrow;
      uniform vec3 uEyeRim;
      uniform vec3 uLipCol;
      uniform float uFaceAlpha;
      uniform float uAlphaScale;
      varying vec3 vNormalV;
      varying vec3 vViewPos;
      varying float vLipMask;
      varying vec4 vFeat;
      void main() {
        vec3 N = normalize(vNormalV);
        vec3 V = normalize(vViewPos);
        float ndv = clamp(dot(N, V), 0.0, 1.0);
        float fresnel = pow(1.0 - ndv, 1.85);

        vec3 L1 = normalize(vec3(-0.56, 0.58, 0.59));
        vec3 L2 = normalize(vec3(0.65, 0.32, -0.52));
        float diff = pow(clamp(dot(N, L1) * 0.62 + 0.38, 0.0, 1.0), 1.35);
        float rimL = pow(max(0.0, dot(N, L2)), 2.2) * 0.28;
        vec3 H = normalize(L1 + V);
        float spec = pow(max(0.0, dot(N, H)), 28.0) * 0.32;

        vec3 baseCol = mix(uSkinShade, uSkinLit, diff);
        baseCol = mix(baseCol, uBlush, vFeat.z * 0.14);
        baseCol = mix(baseCol, uBrow, vFeat.x * 0.78);
        baseCol = mix(baseCol, uEyeRim, vFeat.y * 0.50);
        baseCol = mix(baseCol, uLipCol, vLipMask * 0.36);
        vec3 col = baseCol + vec3(1.0, 0.94, 0.90) * spec + vec3(0.62, 0.80, 0.98) * rimL;

        // Clear oral/cheek window so internal articulators remain legible inside a more solid face
        float windowClear = mix(1.0, 0.38, vFeat.w);
        float featureBoost = max(vFeat.x * 0.34, vFeat.y * 0.22);
        float innerFade = 1.0 - smoothstep(0.68, 0.98, vLipMask) * 0.68;
        float alpha = ((0.42 + 0.44 * fresnel) * windowClear + featureBoost + spec * 0.22) * uFaceAlpha * uAlphaScale * innerFade;
        alpha = clamp(alpha, 0.0, 0.86);
        if (alpha < 0.008) discard;
        gl_FragColor = vec4(col, alpha);
      }
    `,
  });
}

/* Complete smooth full-3D transparent head-back & neck shell */
function createHeadBackShellGeometry() {
  const ctrl = [
    { y: -17.4, xf: 6.2,  xb: 11.2, zw: 4.0 },
    { y: -16.6, xf: 2.2,  xb: 15.8, zw: 6.4 },
    { y: -14.8, xf: 0.4,  xb: 18.6, zw: 7.4 },
    { y: -12.0, xf: 0.2,  xb: 19.6, zw: 7.8 },
    { y: -8.6,  xf: 0.6,  xb: 19.8, zw: 7.7 },
    { y: -5.4,  xf: 1.6,  xb: 18.8, zw: 7.5 },
    { y: -2.2,  xf: 2.4,  xb: 16.8, zw: 7.0 },
    { y: 1.2,   xf: 2.6,  xb: 14.5, zw: 6.2 },
    { y: 4.0,   xf: 2.4,  xb: 13.0, zw: 5.3 },
    { y: 6.4,   xf: 4.0,  xb: 12.6, zw: 5.0 },
    { y: 9.0,   xf: 4.8,  xb: 13.2, zw: 5.4 },
    { y: 11.6,  xf: 5.4,  xb: 14.0, zw: 6.0 },
  ];
  const ys = ctrl.map(c => c.y), xfs = ctrl.map(c => c.xf), xbs = ctrl.map(c => c.xb), zws = ctrl.map(c => c.zw);
  const NS = 38, NA = 48;
  const pos = [], idx = [], lipM = [], feat = [];

  for (let i = 0; i < NS; i++) {
    const t = i / (NS - 1);
    const y2 = sampleCatmull1D(ys, t);
    const xf = sampleCatmull1D(xfs, t);
    const xb = sampleCatmull1D(xbs, t);
    const zw = Math.max(1.0, sampleCatmull1D(zws, t));
    const cx = (xf + xb) * 0.5, rx = (xb - xf) * 0.5;
    const y3d = -y2;
    for (let j = 0; j <= NA; j++) {
      const a = (j / NA) * Math.PI * 2;
      const ca = Math.cos(a), sa = Math.sin(a);
      const x = cx - rx * ca;
      const z = zw * sa;
      pos.push(x, y3d, z);
      lipM.push(0);
      const frontFade = y3d > -4.8 && y3d < 12.2 ? clamp((5.8 - x) / 3.2, 0, 1) : 0;
      feat.push(0, 0, 0, frontFade);
    }
  }
  const stride = NA + 1;
  for (let i = 0; i < NS - 1; i++) {
    for (let j = 0; j < NA; j++) {
      const a = i * stride + j, b = (i + 1) * stride + j;
      const c = (i + 1) * stride + j + 1, d = i * stride + j + 1;
      const midY = pos[a * 3 + 1];
      const ang = ((j + 0.5) / NA) * Math.PI * 2;
      if (Math.cos(ang) > 0.45 && midY > -4.4 && midY < 11.4) continue;
      idx.push(a, b, d, b, c, d);
    }
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
  geo.setAttribute("aLipMask", new THREE.Float32BufferAttribute(lipM, 1));
  geo.setAttribute("aFeat", new THREE.Float32BufferAttribute(feat, 4));
  geo.setIndex(idx);
  geo.computeVertexNormals();
  return geo;
}

/* Smooth translucent arched hard-palate mucosa lining the oral roof */
function createOralPalateMucosa() {
  const raw = [[0.65, -1.16], [1.15, -1.44], ...PALATE.slice(3), [4.95, -2.02]];
  const pts = resampleSmooth2D(raw, 20);
  const NU = pts.length, NV = 18;
  const pos = [], idx = [];
  for (let i = 0; i < NU; i++) {
    const [x2, y2] = pts[i];
    const t = i / (NU - 1);
    const w = lerp(1.50, 2.34, Math.sin(Math.min(1, t * 1.18) * Math.PI * 0.5));
    for (let j = 0; j <= NV; j++) {
      const v = (j / NV) * 2 - 1;
      const z = v * w;
      const archBack = 1.15 * v * v * Math.pow(1 - t, 1.35);
      const archDrop = 0.30 * v * v * t;
      const y2c = Math.min(-1.06, y2 + archDrop) + 0.24;
      pos.push(x2 + archBack, -y2c, z);
    }
  }
  const stride = NV + 1;
  for (let i = 0; i < NU - 1; i++) {
    for (let j = 0; j < NV; j++) {
      const a = i * stride + j, b = (i + 1) * stride + j;
      const c = (i + 1) * stride + j + 1, d = i * stride + j + 1;
      idx.push(a, d, b, b, d, c);
    }
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
  geo.setIndex(idx);
  geo.computeVertexNormals();
  const mat = new THREE.MeshPhysicalMaterial({
    color: 0xe6888a,
    roughness: 0.34,
    clearcoat: 0.35,
    transparent: true,
    opacity: 0.30,
    depthWrite: false,
    side: THREE.DoubleSide,
  });
  const m = new THREE.Mesh(geo, mat);
  m.renderOrder = 5;
  return m;
}

/* Soft translucent curved posterior pharyngeal airway wall */
function createPharynxMesh() {
  const pts = resampleSmooth2D(PHAR_WALL, 22);
  const NU = pts.length, NV = 20;
  const pos = [], idx = [];
  for (let i = 0; i < NU; i++) {
    const [x2, y2] = pts[i];
    for (let j = 0; j <= NV; j++) {
      const a = lerp(-Math.PI * 0.44, Math.PI * 0.44, j / NV);
      const z = 2.24 * Math.sin(a);
      const x = x2 + 0.18 - 0.62 * (1 - Math.cos(a));
      pos.push(x, -y2, z);
    }
  }
  const stride = NV + 1;
  for (let i = 0; i < NU - 1; i++) {
    for (let j = 0; j < NV; j++) {
      const a = i * stride + j, b = (i + 1) * stride + j;
      const c = (i + 1) * stride + j + 1, d = i * stride + j + 1;
      idx.push(a, b, d, b, c, d);
    }
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
  geo.setIndex(idx);
  geo.computeVertexNormals();
  const mat = new THREE.MeshPhysicalMaterial({
    color: 0xd0747e,
    roughness: 0.42,
    clearcoat: 0.20,
    transparent: true,
    opacity: 0.22,
    depthWrite: false,
    side: THREE.DoubleSide,
  });
  const m = new THREE.Mesh(geo, mat);
  m.renderOrder = 5;
  return m;
}

/* ======================= Dynamic in-place articulated 3D meshes ======================= */
class TongueMesh3D {
  constructor(material) {
    this.NU = 44;
    this.NV = 32;
    const count = this.NU * (this.NV + 1);
    const positions = new Float32Array(count * 3);
    const uvs = new Float32Array(count * 2);
    const indices = [];
    const stride = this.NV + 1;

    let uvIdx = 0;
    for (let i = 0; i < this.NU; i++) {
      const u = i / (this.NU - 1);
      for (let j = 0; j <= this.NV; j++) {
        uvs[uvIdx++] = j / this.NV;
        uvs[uvIdx++] = u;
      }
    }
    for (let i = 0; i < this.NU - 1; i++) {
      for (let j = 0; j < this.NV; j++) {
        const a = i * stride + j, b = (i + 1) * stride + j;
        const c = (i + 1) * stride + j + 1, d = i * stride + j + 1;
        indices.push(a, d, b, b, d, c);
      }
    }
    this.geo = new THREE.BufferGeometry();
    this.geo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    this.geo.setAttribute("uv", new THREE.BufferAttribute(uvs, 2));
    this.geo.setIndex(indices);
    this.mesh = new THREE.Mesh(this.geo, material);
  }

  update(F, fricAmp = 0, allowDental = false, inflate = 0) {
    const topPts = resampleSmooth2D(F.dors.slice(2), this.NU);
    const botPts = resampleSmooth2D(F.base.slice().reverse(), this.NU);

    const pos = this.geo.attributes.position;
    const grooveDepth = 0.18 + 0.28 * clamp(fricAmp, 0, 1);
    let idx = 0;

    for (let i = 0; i < this.NU; i++) {
      const u = i / (this.NU - 1);
      const tx = topPts[i][0], ty = topPts[i][1];
      const bx = botPts[i][0], by = botPts[i][1];

      const cx = (tx + bx) * 0.5;
      const cy = (ty + by) * 0.5;
      const baseRx = Math.hypot(tx - cx, ty - cy);
      const rx = baseRx + inflate;
      const nx = (tx - cx) / (baseRx || 1);
      const ny = (ty - cy) / (baseRx || 1);

      const tipProfile = Math.sin(Math.pow(clamp(u, 0, 1), 0.78) * Math.PI * 0.88);
      const halfW = (1.62 + inflate) * tipProfile;

      let endScale = 1.0;
      if (i === 0 || i === this.NU - 1) endScale = 0.0;
      else if (i === 1) endScale = 0.58;
      else if (i === this.NU - 2) endScale = 0.66;

      for (let j = 0; j <= this.NV; j++) {
        const ang = (j / this.NV) * Math.PI * 2;
        const ca = Math.cos(ang), sa = Math.sin(ang);

        let rad = rx;
        if (ca > 0.18 && u > 0.07 && u < 0.85) {
          const g = Math.exp(-Math.pow(sa / 0.30, 2)) * Math.sin(u * Math.PI);
          rad = Math.max(0.14, rad - grooveDepth * g * ((ca - 0.18) / 0.82));
        }

        const vertScale = ca < 0 ? 0.78 : 1.0;
        let x2 = cx + nx * rad * ca * vertScale * endScale;
        const y2 = cy + ny * rad * ca * vertScale * endScale;
        let z = halfW * sa * endScale;

        const y3d = -y2;
        if (!allowDental || y3d < -0.55) {
          const lingualWallX = lerp(0.88, 2.15, clamp((-y3d - 0.15) / 2.2, 0, 1));
          if (x2 < lingualWallX) x2 = lingualWallX;
        }
        const maxArchZ = clamp(0.75 + 0.52 * Math.max(0, x2 - 0.65), 0.75, 1.95);
        if (Math.abs(z) > maxArchZ) z = Math.sign(z) * maxArchZ;

        pos.setXYZ(idx++, x2, y3d, z);
      }
    }
    pos.needsUpdate = true;
    this.geo.computeVertexNormals();
  }
}

class LipRing3D {
  constructor(lipMat) {
    this.NU = 56;
    this.NV = 22;
    const count = (this.NU + 1) * (this.NV + 1);
    const positions = new Float32Array(count * 3);
    const uvs = new Float32Array(count * 2);
    const indices = [];
    const stride = this.NV + 1;

    let uvIdx = 0;
    for (let i = 0; i <= this.NU; i++) {
      for (let j = 0; j <= this.NV; j++) {
        uvs[uvIdx++] = (i / this.NU) * 2;
        uvs[uvIdx++] = j / this.NV;
      }
    }
    for (let i = 0; i < this.NU; i++) {
      for (let j = 0; j < this.NV; j++) {
        const a = i * stride + j, b = (i + 1) * stride + j;
        const c = (i + 1) * stride + j + 1, d = i * stride + j + 1;
        indices.push(a, b, d, b, c, d);
      }
    }
    this.geo = new THREE.BufferGeometry();
    this.geo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    this.geo.setAttribute("uv", new THREE.BufferAttribute(uvs, 2));
    this.geo.setIndex(indices);
    this.mesh = new THREE.Mesh(this.geo, lipMat);
  }

  update(st, F, lipMeas) {
    const prot = clamp(st.prot || 0, -0.15, 0.85);
    const prP = Math.max(0, prot);
    const tuck = clamp(st.lipTuck || 0, 0, 1);
    const roundBoost = lipMeas && isFinite(lipMeas.round) ? (lipMeas.round - 0.5) * 0.7 : 0;
    const spreadBoost = lipMeas && isFinite(lipMeas.spread) ? (lipMeas.spread - 0.5) * 0.7 : 0;

    const halfW = clamp(2.40 - 1.15 * prP - 0.45 * roundBoost + 0.50 * spreadBoost, 1.26, 2.96);
    const yUpEdge = -F.upTip[1];
    const yLoEdge = -F.lowTip[1];
    const gap = Math.max(0, yUpEdge - yLoEdge);
    const yMid = (yUpEdge + yLoEdge) * 0.5;
    const halfH = Math.max(0.24, gap * 0.5 + 0.24);

    const xFrontUp = -1.12 - 0.82 * prot;
    const xFrontLo = -1.12 - 0.78 * prot + 1.10 * tuck;
    const xCorner = -0.12 - 0.36 * prP + 0.16 * tuck;

    const pos = this.geo.attributes.position;
    let idx = 0;

    for (let i = 0; i <= this.NU; i++) {
      const th = (i / this.NU) * Math.PI * 2;
      const ct = Math.cos(th), stH = Math.sin(th);
      const isUpper = stH >= 0;
      const mid = Math.abs(stH);

      const z = halfW * ct;
      const cupid = isUpper
        ? (-0.095 * Math.exp(-Math.pow(ct / 0.19, 2)) + 0.072 * Math.exp(-Math.pow((Math.abs(ct) - 0.25) / 0.16, 2)))
        : (-0.032 * Math.exp(-Math.pow(ct / 0.34, 2)));
      const yCenter = yMid + halfH * Math.sign(stH) * Math.pow(mid, 0.84) + cupid * (1 - 0.35 * prP);
      const xFront = isUpper ? xFrontUp : xFrontLo;
      const xCenter = lerp(xCorner, xFront, Math.pow(mid, 0.78));

      const cornerTaper = 0.15 + 0.85 * Math.pow(mid, 0.64);
      const tubercle = isUpper ? 0.055 * Math.exp(-Math.pow(ct / 0.22, 2)) : 0;
      const tubeY = ((isUpper ? 0.30 : 0.37) + tubercle) * cornerTaper * (1 + 0.16 * prP);
      const tubeX = 0.35 * cornerTaper * (1 + 0.26 * prP);

      for (let j = 0; j <= this.NV; j++) {
        const ph = (j / this.NV) * Math.PI * 2;
        const cp = Math.cos(ph), sp = Math.sin(ph);
        const flare = prP * 0.15 * mid * (isUpper ? Math.max(0, sp) : Math.max(0, -sp));
        const px = xCenter - (tubeX + flare) * cp;
        const py = yCenter + tubeY * sp;
        const pz = z + 0.04 * ct * cp;
        pos.setXYZ(idx++, px, py, pz);
      }
    }
    pos.needsUpdate = true;
    this.geo.computeVertexNormals();
  }
}

class VelumMesh3D {
  constructor(material) {
    this.NU = 14;
    this.NV = 18;
    const count = this.NU * (this.NV + 1) * 2;
    const positions = new Float32Array(count * 3);
    const indices = [];
    const stride = this.NV + 1;
    const half = this.NU * stride;

    for (let i = 0; i < this.NU - 1; i++) {
      for (let j = 0; j < this.NV; j++) {
        const a = i * stride + j, b = (i + 1) * stride + j;
        const c = (i + 1) * stride + j + 1, d = i * stride + j + 1;
        indices.push(a, d, b, b, d, c);
        const at = half + a, bt = half + b, ct = half + c, dt = half + d;
        indices.push(at, bt, dt, bt, ct, dt);
      }
    }
    const last = (this.NU - 1) * stride;
    for (let j = 0; j < this.NV; j++) {
      const a = last + j, b = last + j + 1, c = half + last + j + 1, d = half + last + j;
      indices.push(a, b, d, b, c, d);
    }
    for (let i = 0; i < this.NU - 1; i++) {
      const a0 = i * stride, b0 = (i + 1) * stride, c0 = half + (i + 1) * stride, d0 = half + i * stride;
      indices.push(a0, d0, b0, b0, d0, c0);
      const a1 = i * stride + this.NV, b1 = (i + 1) * stride + this.NV;
      const c1 = half + (i + 1) * stride + this.NV, d1 = half + i * stride + this.NV;
      indices.push(a1, b1, d1, b1, c1, d1);
    }

    this.geo = new THREE.BufferGeometry();
    this.geo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    this.geo.setIndex(indices);
    this.mesh = new THREE.Mesh(this.geo, material);
    this.mesh.renderOrder = 4;
    this.uvula = new THREE.Mesh(new THREE.CapsuleGeometry(0.18, 0.28, 8, 12), material);
    this.uvula.renderOrder = 4;
    this.group = new THREE.Group();
    this.group.add(this.mesh, this.uvula);
  }

  update(F) {
    const vc = resampleSmooth2D(F.velChain, this.NU);
    const pos = this.geo.attributes.position;
    const stride = this.NV + 1;
    const half = this.NU * stride;

    for (let i = 0; i < this.NU; i++) {
      const [x2, y2] = vc[i];
      const t = i / (this.NU - 1);
      const halfZ = lerp(2.18, 1.52, t);
      const thick = lerp(0.30, 0.16, t);
      for (let j = 0; j <= this.NV; j++) {
        const v = (j / this.NV) * 2 - 1;
        const z = v * halfZ;
        const archDrop = 0.44 * v * v * (0.3 + 0.7 * t);
        const yBot = -(y2 + archDrop);
        const k = i * stride + j;
        pos.setXYZ(k, x2, yBot, z);
        pos.setXYZ(half + k, x2 + thick * 0.28, yBot + thick, z);
      }
    }
    pos.needsUpdate = true;
    this.geo.computeVertexNormals();
    const tip = vc[vc.length - 1];
    this.uvula.position.set(tip[0], -tip[1] - 0.16, 0);
  }
}

/* ======================= Main Renderer3D class ======================= */
export class Renderer3D {
  constructor(hostEl, { onPresetChange, onCutawayChange } = {}) {
    this.hostEl = hostEl;
    this.onPresetChange = onPresetChange || (() => {});
    this.onCutawayChange = onCutawayChange || (() => {});

    this.mounted = false;
    this.initialized = false;
    this.anatomyLoaded = false;
    this.faceOpacity = 0.84;   // 0..1 transparent human face visibility
    this.bonesOpacity = 0.48;  // 0..1 transparent jaw / skull / teeth visibility
    this.activePreset = "front34";
    this.tiltEnabled = false;
    this.tiltOffset = { x: 0, y: 0 };
    this.camAnim = null;

    this.renderer = null;
    this.scene = null;
    this.camera = null;
    this.controls = null;
    this.ghostCache = {};
    this.lastGhostIpa = null;
    this.ghostAlpha = 0;
    this.xrSupported = false;

    this.faceEntry = null;
    this.faceMesh = null;
    this.headBackMesh = null;
    this.eyeMat = null;
    this.toothMat = null;
    this.gumMat = null;
    this.boneMat = null;
    this.craniumMat = null;
    this.spineMat = null;
    this.epiPivot = null;
    this._lastFaceKey = "";
    this._lastW = 0;
    this._lastH = 0;
    this._lastDpr = 0;

    this._onOrientation = (ev) => {
      if (!this.tiltEnabled || ev.gamma == null || ev.beta == null) return;
      const gx = clamp(ev.gamma / 35, -1, 1);
      const gy = clamp((ev.beta - 45) / 35, -1, 1);
      this.tiltOffset.x += (gx * 2.2 - this.tiltOffset.x) * 0.12;
      this.tiltOffset.y += (gy * 1.4 - this.tiltOffset.y) * 0.12;
    };
  }

  _initScene() {
    if (this.initialized) return;
    this.initialized = true;

    this.rootEl = document.createElement("div");
    this.rootEl.className = "viewport-3d";
    this.rootEl.style.display = "none";

    this.renderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: false,
      powerPreference: "high-performance",
      preserveDrawingBuffer: true,
    });
    this.renderer.setClearColor(0x0b101b, 1);
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.08;
    // Full 3D transparent mode — NO cutaway clipping plane!
    this.renderer.localClippingEnabled = false;
    this.renderer.shadowMap.enabled = false;
    this.renderer.domElement.className = "canvas-3d";
    this.renderer.domElement.style.position = "absolute";
    this.renderer.domElement.style.inset = "0";
    this.renderer.domElement.style.width = "100%";
    this.renderer.domElement.style.height = "100%";
    this.rootEl.style.position = "relative";
    this.rootEl.style.overflow = "hidden";
    this.rootEl.appendChild(this.renderer.domElement);

    this.pipCanvas = document.createElement("canvas");
    this.pipCanvas.width = 160;
    this.pipCanvas.height = 120;
    this.pipCanvas.className = "pip-3d";
    this.pipCanvas.style.display = "none";
    this.pipCtx = this.pipCanvas.getContext("2d");
    this.rootEl.appendChild(this.pipCanvas);

    this._buildHud();
    this.hostEl.appendChild(this.rootEl);

    this.scene = new THREE.Scene();
    this.scene.background = createBackdropTexture();
    this.scene.environment = createStudioEnvMap(this.renderer);

    this.camera = new THREE.PerspectiveCamera(34, 800 / 660, 1.5, 150);
    const p0 = CAM_PRESETS.front34;
    this.camera.position.set(...p0.pos);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.minDistance = 4.5;
    this.controls.maxDistance = 48;
    this.controls.target.set(...p0.target);
    this.controls.update();
    this.controls.addEventListener("start", () => { this.camAnim = null; });

    this.scene.add(new THREE.HemisphereLight(0xdbeafe, 0x3b1f26, 0.56));
    const key = new THREE.DirectionalLight(0xfff5ea, 1.85);
    key.position.set(-14, 16, 16);
    this.scene.add(key);

    const rim = new THREE.DirectionalLight(0x7dd3fc, 1.15);
    rim.position.set(16, 9, -13);
    this.scene.add(rim);

    const under = new THREE.DirectionalLight(0xfda4af, 0.40);
    under.position.set(-5, -12, 10);
    this.scene.add(under);

    const oralBounce = new THREE.PointLight(0xffb4a2, 0.90, 14);
    oralBounce.position.set(1.2, 0.4, 2.5);
    this.scene.add(oralBounce);

    this.world = new THREE.Group();
    this.scene.add(this.world);

    this._buildDynamicAnatomy();
    this._buildAirflowAndWaves();
    this._loadRealAnatomyMeshes();

    if (navigator.xr && typeof navigator.xr.isSessionSupported === "function") {
      navigator.xr.isSessionSupported("immersive-vr").then((ok) => {
        this.xrSupported = !!ok;
        if (ok && this.btnVr) this.btnVr.style.display = "inline-flex";
      }).catch(() => {});
    }
  }

  _buildHud() {
    const hud = document.createElement("div");
    hud.className = "hud-3d";

    const row1 = document.createElement("div");
    row1.className = "hud-3d-row";
    this.presetBtns = {};
    for (const [key, cfg] of Object.entries(CAM_PRESETS)) {
      const b = document.createElement("button");
      b.type = "button";
      b.textContent = cfg.label;
      b.dataset.preset = key;
      if (key === "front34") b.classList.add("active");
      b.addEventListener("click", () => this.setPreset(key));
      row1.appendChild(b);
      this.presetBtns[key] = b;
    }

    const row2 = document.createElement("div");
    row2.className = "hud-3d-row hud-3d-tools";

    // Transparent Face slider
    const faceLbl = document.createElement("label");
    faceLbl.className = "hud-3d-slider";
    faceLbl.innerHTML = '<span>Face</span>';
    this.faceInput = document.createElement("input");
    this.faceInput.type = "range";
    this.faceInput.min = "0";
    this.faceInput.max = "100";
    this.faceInput.value = "84";
    this.faceInput.title = "Adjust transparent human face visibility";
    this.faceInput.addEventListener("input", () => {
      this.setFaceOpacity(parseFloat(this.faceInput.value) / 100);
    });
    faceLbl.appendChild(this.faceInput);
    row2.appendChild(faceLbl);

    // Transparent Bones & Teeth slider
    const boneLbl = document.createElement("label");
    boneLbl.className = "hud-3d-slider";
    boneLbl.innerHTML = '<span>Jaw & Teeth</span>';
    this.boneInput = document.createElement("input");
    this.boneInput.type = "range";
    this.boneInput.min = "10";
    this.boneInput.max = "100";
    this.boneInput.value = "48";
    this.boneInput.title = "Adjust transparency of jaw, skull, and teeth";
    this.boneInput.addEventListener("input", () => {
      this.setBonesOpacity(parseFloat(this.boneInput.value) / 100);
    });
    boneLbl.appendChild(this.boneInput);
    row2.appendChild(boneLbl);

    this.btnTilt = document.createElement("button");
    this.btnTilt.type = "button";
    this.btnTilt.textContent = "VR Tilt";
    this.btnTilt.title = "Use phone gyroscope for subtle 3D parallax";
    this.btnTilt.addEventListener("click", () => this.toggleTilt());
    row2.appendChild(this.btnTilt);

    this.btnVr = document.createElement("button");
    this.btnVr.type = "button";
    this.btnVr.textContent = "Enter VR";
    this.btnVr.style.display = "none";
    this.btnVr.addEventListener("click", () => this._enterWebXR());
    row2.appendChild(this.btnVr);

    const dragHint = document.createElement("span");
    dragHint.className = "hud-3d-hint";
    dragHint.textContent = "Drag 360° to rotate · Pinch/scroll to zoom";
    row2.appendChild(dragHint);

    hud.appendChild(row1);
    hud.appendChild(row2);
    this.rootEl.appendChild(hud);
  }

  _buildDynamicAnatomy() {
    const tongueTex = createTongueTextures();
    const lipTex = createLipTextures();

    this.jawGroup = new THREE.Group();
    this.jawGroup.position.set(JAW_PIVOT[0], -JAW_PIVOT[1], 0);
    this.world.add(this.jawGroup);

    // Translucent hard palate mucosa & posterior pharyngeal wall (no clipping!)
    this.world.add(createOralPalateMucosa());
    this.world.add(createPharynxMesh());

    // Complete full-3D transparent human face + head-back/neck skin shells
    this.faceMat = createFaceSkinMaterial(1.0);
    this.headBackMat = createFaceSkinMaterial(0.68);
    this.headBackMesh = new THREE.Mesh(createHeadBackShellGeometry(), this.headBackMat);
    this.headBackMesh.renderOrder = 11;
    this.world.add(this.headBackMesh);

    // Subtle translucent human eyes behind the open eyelids
    const eyeTex = createEyeTexture();
    this.eyeMat = new THREE.MeshPhysicalMaterial({
      map: eyeTex,
      roughness: 0.14,
      clearcoat: 0.85,
      clearcoatRoughness: 0.08,
      transparent: true,
      opacity: 0.30,
      depthWrite: false,
      side: THREE.FrontSide,
    });
    const eyeGeo = new THREE.SphereGeometry(0.86, 24, 18);
    eyeGeo.rotateY(Math.PI);
    for (const side of [-1, 1]) {
      const eye = new THREE.Mesh(eyeGeo, this.eyeMat);
      eye.position.set(1.58, 6.54, side * 3.04);
      eye.renderOrder = 10;
      this.world.add(eye);
    }

    // Star articulator: Luminous velvety translucent 3D tongue (clearly visible through every outer shell!)
    const tongueMat = new THREE.MeshPhysicalMaterial({
      map: tongueTex.map,
      normalMap: tongueTex.normalMap,
      normalScale: new THREE.Vector2(0.28, 0.28),
      roughnessMap: tongueTex.roughnessMap,
      roughness: 0.52,
      metalness: 0.01,
      emissive: 0x4a1420,
      emissiveIntensity: 0.30,
      clearcoat: 0.52,
      clearcoatRoughness: 0.24,
      sheen: 0.52,
      sheenColor: new THREE.Color(0xffd0cd),
      sheenRoughness: 0.48,
      transparent: true,
      opacity: 0.86,
      depthWrite: true,
      side: THREE.DoubleSide,
    });
    this.tongue3d = new TongueMesh3D(tongueMat);
    this.tongue3d.mesh.renderOrder = 2;
    this.world.add(this.tongue3d.mesh);

    this.tipMarker = new THREE.Mesh(
      new THREE.SphereGeometry(0.22, 16, 12),
      new THREE.MeshBasicMaterial({ color: 0xfb7185, transparent: true, opacity: 0.92 })
    );
    this.tipMarker.visible = false;
    this.tipMarker.renderOrder = 3;
    this.world.add(this.tipMarker);

    // Holographic sky-blue Target Vowel Ghost shell
    this.ghostMat = new THREE.MeshPhysicalMaterial({
      color: 0x38bdf8,
      emissive: 0x0284c7,
      emissiveIntensity: 0.48,
      roughness: 0.24,
      transparent: true,
      opacity: 0.0,
      depthWrite: false,
      polygonOffset: true,
      polygonOffsetFactor: -1,
      polygonOffsetUnits: -1,
      side: THREE.FrontSide,
    });
    this.ghost3d = new TongueMesh3D(this.ghostMat);
    this.ghost3d.mesh.visible = false;
    this.ghost3d.mesh.renderOrder = 3;
    this.world.add(this.ghost3d.mesh);

    // Full 3D translucent natural bilateral lips (NEVER sliced open!)
    const lipMat = new THREE.MeshPhysicalMaterial({
      map: lipTex.map,
      normalMap: lipTex.normalMap,
      normalScale: new THREE.Vector2(0.45, 0.45),
      emissive: 0x261714,
      emissiveIntensity: 0.12,
      roughness: 0.42,
      clearcoat: 0.28,
      clearcoatRoughness: 0.34,
      sheen: 0.22,
      sheenColor: new THREE.Color(0xf0d2c8),
      transparent: true,
      opacity: 0.64,
      depthWrite: false,
      side: THREE.FrontSide,
    });
    this.lips3d = new LipRing3D(lipMat);
    this.lips3d.mesh.renderOrder = 9;
    this.world.add(this.lips3d.mesh);

    // Full 3D translucent soft palate (velum) + uvula
    const velMat = new THREE.MeshPhysicalMaterial({
      color: 0xe27284,
      emissive: 0x300d16,
      emissiveIntensity: 0.22,
      roughness: 0.34,
      clearcoat: 0.44,
      clearcoatRoughness: 0.24,
      transparent: true,
      opacity: 0.54,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    this.velum3d = new VelumMesh3D(velMat);
    this.world.add(this.velum3d.group);

    // Luminous bilateral pearly vocal folds inside the translucent glass larynx
    const foldMat = new THREE.MeshPhysicalMaterial({
      color: 0xfffaf0,
      emissive: 0x22d3ee,
      emissiveIntensity: 0.12,
      roughness: 0.16,
      clearcoat: 0.88,
      clearcoatRoughness: 0.10,
      transparent: true,
      opacity: 0.94,
    });
    this.foldMat = foldMat;

    const makeFold = (side) => {
      const g = new THREE.Group();
      const body = new THREE.Mesh(new THREE.CapsuleGeometry(0.12, 1.10, 10, 18), foldMat);
      body.rotation.z = Math.PI / 2;
      body.scale.set(1.0, 1.0, 1.35);
      body.position.set(0.62, 0, side * 0.04);
      body.renderOrder = 1;
      g.add(body);
      g.position.set(GLOTTIS_POS.x - 0.65, GLOTTIS_POS.y, side * 0.04);
      return g;
    };
    this.foldL = makeFold(-1);
    this.foldR = makeFold(1);
    this.world.add(this.foldL, this.foldR);

    this.voiceGlow = new THREE.PointLight(0x22d3ee, 0, 6.0);
    this.voiceGlow.position.set(GLOTTIS_POS.x, GLOTTIS_POS.y + 0.1, 0.35);
    this.world.add(this.voiceGlow);
  }

  _loadRealAnatomyMeshes() {
    loadAnatomyPack().then((pack) => {
      if (!this.world) return;

      // Full-3D translucent color-coded materials (FrontSide + depthWrite:false + strict renderOrder!)
      this.toothMat = new THREE.MeshPhysicalMaterial({
        color: 0xfbf8f0,
        roughness: 0.12,
        metalness: 0.02,
        clearcoat: 0.94,
        clearcoatRoughness: 0.08,
        transparent: true,
        opacity: 0.56,
        depthWrite: false,
        side: THREE.FrontSide,
      });
      this.gumMat = new THREE.MeshPhysicalMaterial({
        color: 0xde7884,
        emissive: 0x2c0b14,
        emissiveIntensity: 0.20,
        roughness: 0.28,
        clearcoat: 0.50,
        clearcoatRoughness: 0.22,
        transparent: true,
        opacity: 0.34,
        depthWrite: false,
        side: THREE.FrontSide,
      });
      this.boneMat = new THREE.MeshPhysicalMaterial({
        color: 0xebdeb8,
        roughness: 0.42,
        metalness: 0.02,
        clearcoat: 0.16,
        transparent: true,
        opacity: 0.28,
        depthWrite: false,
        side: THREE.FrontSide,
      });
      this.spineMat = new THREE.MeshPhysicalMaterial({
        color: 0xe6d8ba,
        roughness: 0.46,
        metalness: 0.02,
        transparent: true,
        opacity: 0.28,
        depthWrite: false,
        side: THREE.FrontSide,
      });
      this.craniumMat = new THREE.MeshPhysicalMaterial({
        color: 0xe5d8be,
        roughness: 0.46,
        metalness: 0.02,
        transparent: true,
        opacity: 0.10,
        depthWrite: false,
        side: THREE.FrontSide,
      });
      const turbMat = new THREE.MeshPhysicalMaterial({
        color: 0xd97476,
        emissive: 0x280a12,
        emissiveIntensity: 0.18,
        roughness: 0.36,
        clearcoat: 0.34,
        transparent: true,
        opacity: 0.44,
        depthWrite: false,
        side: THREE.FrontSide,
      });
      const cartMat = new THREE.MeshPhysicalMaterial({
        color: 0x7dd3fc,
        roughness: 0.22,
        clearcoat: 0.60,
        transparent: true,
        opacity: 0.34,
        depthWrite: false,
        side: THREE.FrontSide,
      });
      const epiMat = new THREE.MeshPhysicalMaterial({
        color: 0xf09082,
        emissive: 0x2a0c12,
        emissiveIntensity: 0.20,
        roughness: 0.32,
        clearcoat: 0.40,
        transparent: true,
        opacity: 0.62,
        depthWrite: false,
        side: THREE.FrontSide,
      });
      const arytMat = new THREE.MeshPhysicalMaterial({
        color: 0xe67680,
        emissive: 0x280a10,
        emissiveIntensity: 0.18,
        roughness: 0.32,
        clearcoat: 0.38,
        transparent: true,
        opacity: 0.68,
        depthWrite: false,
        side: THREE.FrontSide,
      });

      const addStatic = (name, mat, renderOrder) => {
        if (!pack[name]) return null;
        const m = new THREE.Mesh(pack[name].geo, mat);
        m.renderOrder = renderOrder;
        this.world.add(m);
        return m;
      };

      addStatic("turbinates", turbMat, 5);
      addStatic("spine", this.spineMat, 6);
      addStatic("hyoid", this.spineMat, 6);
      addStatic("thyroid", cartMat, 6);
      addStatic("cricoid", cartMat, 6);
      addStatic("trachea", cartMat, 6);
      addStatic("arytenoids", arytMat, 4);

      addStatic("upper_gum", this.gumMat, 7);
      addStatic("upper_teeth", this.toothMat, 7);
      addStatic("maxilla", this.boneMat, 8);
      addStatic("cranium", this.craniumMat, 8);

      const addJawPart = (name, mat, renderOrder) => {
        if (!pack[name]) return;
        const m = new THREE.Mesh(pack[name].geo, mat);
        m.position.set(-JAW_PIVOT[0], JAW_PIVOT[1], 0);
        m.renderOrder = renderOrder;
        this.jawGroup.add(m);
      };
      addJawPart("lower_gum", this.gumMat, 7);
      addJawPart("lower_teeth", this.toothMat, 7);
      addJawPart("mandible", this.boneMat, 8);

      if (pack.epiglottis) {
        this.epiPivot = new THREE.Group();
        this.epiPivot.position.set(6.05, -5.55, 0);
        const epiMesh = new THREE.Mesh(pack.epiglottis.geo, epiMat);
        epiMesh.position.set(-6.05, 5.55, 0);
        epiMesh.renderOrder = 4;
        this.epiPivot.add(epiMesh);
        this.world.add(this.epiPivot);
      }

      if (pack.face) {
        this.faceEntry = pack.face;
        this.faceMesh = new THREE.Mesh(pack.face.geo, this.faceMat);
        this.faceMesh.renderOrder = 12;
        this.world.add(this.faceMesh);
      }

      this._applyBonesOpacity();
      this.anatomyLoaded = true;
    }).catch((err) => {
      console.warn("3D anatomy.bin load failed:", err);
    });
  }

  _applyBonesOpacity() {
    const b = this.bonesOpacity;
    if (this.toothMat) this.toothMat.opacity = lerp(0.24, 0.88, b);
    if (this.gumMat) this.gumMat.opacity = lerp(0.14, 0.58, b);
    if (this.boneMat) this.boneMat.opacity = lerp(0.10, 0.56, b);
    if (this.spineMat) this.spineMat.opacity = lerp(0.12, 0.52, b);
    if (this.craniumMat) this.craniumMat.opacity = lerp(0.04, 0.24, b);
  }

  _deformFaceMesh(st) {
    if (!this.faceEntry) return;
    const jawVal = st.jaw || 0;
    const prot = clamp(st.prot || 0, -0.15, 0.85);
    const tuck = clamp(st.lipTuck || 0, 0, 1);
    const key = `${jawVal.toFixed(3)}|${prot.toFixed(3)}|${tuck.toFixed(3)}`;
    if (key === this._lastFaceKey) return;
    this._lastFaceKey = key;

    const { geo, basePos, weights, wStride = 8 } = this.faceEntry;
    const pos = geo.attributes.position.array;
    const n = pos.length / 3;

    const jawRad = jawVal * DEG;
    const cosJ = Math.cos(jawRad), sinJ = Math.sin(jawRad);
    const px0 = JAW_PIVOT[0], py0 = -JAW_PIVOT[1];

    for (let i = 0; i < n; i++) {
      const k = i * 3;
      const wk = i * wStride;
      let x = basePos[k], y = basePos[k + 1], z = basePos[k + 2];
      const jawW = weights[wk] / 255;
      const upLipW = weights[wk + 1] / 255;
      const loLipW = weights[wk + 2] / 255;

      if (jawW > 0.002 && Math.abs(jawRad) > 1e-4) {
        const dx = x - px0, dy = y - py0;
        const rx = px0 + dx * cosJ - dy * sinJ;
        const ry = py0 + dx * sinJ + dy * cosJ;
        x = lerp(x, rx, jawW);
        y = lerp(y, ry, jawW);
      }
      if (upLipW > 0.002) {
        x -= prot * 0.42 * upLipW;
        z *= 1 - Math.max(0, prot) * 0.18 * upLipW;
      }
      if (loLipW > 0.002) {
        x += (-prot * 0.40 + tuck * 0.65) * loLipW;
        z *= 1 - Math.max(0, prot) * 0.18 * loLipW;
      }
      pos[k] = x;
      pos[k + 1] = y;
      pos[k + 2] = z;
    }
    geo.attributes.position.needsUpdate = true;
    geo.computeVertexNormals();
  }

  _buildAirflowAndWaves() {
    const dropGeo = new THREE.SphereGeometry(0.11, 10, 8);
    this.oralFlowMat = new THREE.MeshBasicMaterial({
      color: 0x38bdf8, transparent: true, opacity: 0.0, depthWrite: false,
    });
    this.oralDrops = [];
    for (let i = 0; i < 18; i++) {
      const m = new THREE.Mesh(dropGeo, this.oralFlowMat);
      m.renderOrder = 3;
      this.world.add(m);
      this.oralDrops.push(m);
    }

    this.nasalFlowMat = new THREE.MeshBasicMaterial({
      color: 0x2dd4bf, transparent: true, opacity: 0.0, depthWrite: false,
    });
    this.nasalPath = new THREE.CatmullRomCurve3([
      new THREE.Vector3(7.1, -0.4, 0),
      new THREE.Vector3(7.25, 1.4, 0),
      new THREE.Vector3(7.0, 3.0, 0),
      new THREE.Vector3(5.2, 4.1, 0),
      new THREE.Vector3(2.4, 4.3, 0),
      new THREE.Vector3(-0.6, 3.8, 0),
      new THREE.Vector3(-1.95, 2.5, 0),
      new THREE.Vector3(-2.4, 1.5, 0),
    ]);
    this.nasalDrops = [];
    for (let i = 0; i < 14; i++) {
      const m = new THREE.Mesh(dropGeo, this.nasalFlowMat);
      m.renderOrder = 3;
      this.world.add(m);
      this.nasalDrops.push(m);
    }

    this.waveRings = [];
    for (let k = 0; k < 3; k++) {
      const mat = new THREE.MeshBasicMaterial({
        color: 0x38bdf8, transparent: true, opacity: 0, side: THREE.DoubleSide, depthWrite: false,
      });
      const mesh = new THREE.Mesh(new THREE.RingGeometry(0.42, 0.49, 32), mat);
      mesh.rotation.y = Math.PI / 2;
      mesh.renderOrder = 13;
      this.world.add(mesh);
      this.waveRings.push({ mesh, mat });
    }
  }

  /* ======================= Public controls ======================= */
  setPreset(name, instant = false) {
    const cfg = CAM_PRESETS[name];
    if (!cfg) return;
    this.activePreset = name;
    if (this.presetBtns) {
      for (const [k, b] of Object.entries(this.presetBtns)) {
        b.classList.toggle("active", k === name);
      }
    }
    if (!this.camera || !this.controls) return;
    if (instant) {
      this.camAnim = null;
      this.camera.position.set(...cfg.pos);
      this.controls.target.set(...cfg.target);
      this.controls.update();
    } else {
      this.camAnim = {
        t0: performance.now(),
        dur: 480,
        p0: this.camera.position.clone(),
        p1: new THREE.Vector3(...cfg.pos),
        tStart: this.controls.target.clone(),
        tEnd: new THREE.Vector3(...cfg.target),
      };
    }
    this.onPresetChange(name);
  }

  // Compatibility hook: maps legacy cutaway calls onto bones transparency
  setCutaway(v) {
    this.setBonesOpacity(v);
    this.onCutawayChange(this.bonesOpacity);
  }

  setFaceOpacity(v) {
    this.faceOpacity = clamp(v, 0, 1);
    if (this.faceInput) this.faceInput.value = String(Math.round(this.faceOpacity * 100));
  }

  setBonesOpacity(v) {
    this.bonesOpacity = clamp(v, 0.1, 1);
    if (this.boneInput) this.boneInput.value = String(Math.round(this.bonesOpacity * 100));
    this._applyBonesOpacity();
  }

  async toggleTilt() {
    if (!this.tiltEnabled) {
      if (typeof DeviceOrientationEvent !== "undefined" &&
          typeof DeviceOrientationEvent.requestPermission === "function") {
        try {
          const res = await DeviceOrientationEvent.requestPermission();
          if (res !== "granted") return;
        } catch (_) { return; }
      }
      this.tiltEnabled = true;
      window.addEventListener("deviceorientation", this._onOrientation);
    } else {
      this.tiltEnabled = false;
      window.removeEventListener("deviceorientation", this._onOrientation);
      this.tiltOffset = { x: 0, y: 0 };
    }
    if (this.btnTilt) this.btnTilt.classList.toggle("active", this.tiltEnabled);
  }

  async _enterWebXR() {
    if (!navigator.xr || !this.renderer) return;
    try {
      const session = await navigator.xr.requestSession("immersive-vr", {
        optionalFeatures: ["local-floor", "bounded-floor"],
      });
      this.renderer.xr.enabled = true;
      await this.renderer.xr.setSession(session);
      session.addEventListener("end", () => { this.renderer.xr.enabled = false; });
    } catch (_) { /* cancelled */ }
  }

  /* ======================= Renderer lifecycle ======================= */
  mount() {
    this._initScene();
    this.mounted = true;
    this.rootEl.style.display = "block";
    this.resize();
  }

  unmount() {
    this.mounted = false;
    if (this.rootEl) this.rootEl.style.display = "none";
  }

  resize() {
    if (!this.initialized || !this.mounted) return;
    const rect = this.rootEl.getBoundingClientRect();
    const w = Math.max(200, Math.round(rect.width || 800));
    let h = Math.round(rect.height || 0);
    if (h < 40) {
      h = Math.max(240, Math.round((w * 660) / 800));
      this.rootEl.style.height = `${h}px`;
    }
    const dpr = clamp(window.devicePixelRatio || 1, 1, 2);
    if (w === this._lastW && h === this._lastH && dpr === this._lastDpr) return;
    this._lastW = w;
    this._lastH = h;
    this._lastDpr = dpr;
    this.renderer.setPixelRatio(dpr);
    this.renderer.setSize(w, h, false);
    const aspect = w / h;
    this.camera.aspect = aspect;
    // Widen FOV slightly on narrow portrait phone screens so the full 3D head fits comfortably
    this.camera.fov = aspect < 1.0 ? clamp(34 / Math.pow(aspect, 0.42), 34, 48) : 34;
    this.camera.updateProjectionMatrix();
    if (this.scene && this.camera) {
      this.renderer.render(this.scene, this.camera);
    }
  }

  _drawPip(cam) {
    if (!cam || (!cam.on && !cam.busy)) {
      this.pipCanvas.style.display = "none";
      return;
    }
    this.pipCanvas.style.display = "block";
    const ctx = this.pipCtx;
    const w = this.pipCanvas.width, h = this.pipCanvas.height;
    ctx.fillStyle = "#1f1a17";
    ctx.fillRect(0, 0, w, h);
    const vid = cam.videoEl;
    if (vid && vid.readyState >= 2) {
      const vw = vid.videoWidth || 640, vh = vid.videoHeight || 480;
      const s = Math.min(w / vw, h / vh);
      const rw = vw * s, rh = vh * s;
      const dx = (w - rw) / 2, dy = (h - rh) / 2;
      ctx.save();
      ctx.translate(w, 0);
      ctx.scale(-1, 1);
      ctx.drawImage(vid, w - dx - rw, dy, rw, rh);
      ctx.restore();
      if (cam.landmarks) {
        const stroke = (idx, col, lw) => {
          ctx.beginPath();
          idx.forEach((i, k) => {
            const p = cam.landmarks[i];
            if (!p) return;
            const px = dx + (1 - p.x) * rw, py = dy + p.y * rh;
            if (k) ctx.lineTo(px, py); else ctx.moveTo(px, py);
          });
          ctx.closePath();
          ctx.strokeStyle = col; ctx.lineWidth = lw; ctx.stroke();
        };
        stroke(CAM_LIP_OUTER, "rgba(255,255,255,.92)", 1.3);
        stroke(CAM_LIP_INNER, "rgba(255,190,170,.95)", 1.0);
      }
    }
  }

  render(state) {
    if (!this.mounted || !this.initialized) return;

    const rect = this.rootEl.getBoundingClientRect();
    const cw = Math.round(rect.width || 0), ch = Math.round(rect.height || 0);
    if (cw > 10 && ch > 10 && (Math.abs(cw - this._lastW) > 2 || Math.abs(ch - this._lastH) > 2)) {
      this.resize();
    }

    if (this.camAnim) {
      const u = clamp((state.now - this.camAnim.t0) / this.camAnim.dur, 0, 1);
      const ease = 1 - Math.pow(1 - u, 3);
      this.camera.position.lerpVectors(this.camAnim.p0, this.camAnim.p1, ease);
      this.controls.target.lerpVectors(this.camAnim.tStart, this.camAnim.tEnd, ease);
      if (u >= 1) this.camAnim = null;
    }
    this.controls.update();

    this.world.rotation.y += (this.tiltOffset.x * 0.16 - this.world.rotation.y) * 0.1;
    this.world.rotation.x += (this.tiltOffset.y * 0.12 - this.world.rotation.x) * 0.1;

    const faceVis = this.faceOpacity;
    if (this.faceMat && this.faceMat.uniforms) {
      this.faceMat.uniforms.uFaceAlpha.value = faceVis;
    }
    if (this.headBackMat && this.headBackMat.uniforms) {
      this.headBackMat.uniforms.uFaceAlpha.value = faceVis;
    }
    if (this.faceMesh) this.faceMesh.visible = faceVis > 0.02;
    if (this.headBackMesh) this.headBackMesh.visible = faceVis > 0.02;
    if (this.eyeMat) {
      this.eyeMat.opacity = clamp(faceVis * 0.56, 0, 0.52);
    }

    const F = buildFrame(state.art, state.velum);

    this.jawGroup.rotation.z = state.art.jaw * DEG;
    this._deformFaceMesh(state.art);

    const isDental = !!(state.tongueCue && state.tongueCue.dental) || (state.consonant === "th");
    this.tongue3d.update(F, state.fricAmp, isDental);

    const tt = state.fusionTongue;
    if (tt && tt.vis > 0.25 && F.tipPt) {
      this.tipMarker.visible = true;
      this.tipMarker.position.set(F.tipPt[0] - 0.12, -F.tipPt[1], 0);
      this.tipMarker.scale.setScalar(state.tongueCue.dental ? 1.35 : 0.9);
      this.tipMarker.material.opacity = state.tongueCue.dental ? 0.94 : 0.48;
    } else {
      this.tipMarker.visible = false;
    }

    let tgtIpa = state.targetVowel;
    if (!tgtIpa && state.latest && state.now - state.lastVoicedAt < 400) {
      tgtIpa = nearestVowel(
        state.latest.f1, state.latest.f2, state.latest.f3,
        state.fusionLip, state.gender, state.lipCue.r, state.cal
      ).vowel.ipa;
    }
    const wantGhost = !!(tgtIpa && !(state.mode === "demo" && !state.running) && VOWEL_POSE[tgtIpa]);
    if (wantGhost) {
      if (this.lastGhostIpa !== tgtIpa) {
        this.lastGhostIpa = tgtIpa;
        if (!this.ghostCache[tgtIpa]) this.ghostCache[tgtIpa] = buildFrame(VOWEL_POSE[tgtIpa], 0);
        this.ghost3d.update(this.ghostCache[tgtIpa], 0, false, 0.08);
      }
      this.ghostMat.color.setHex(state.gender === "m" ? 0x38bdf8 : 0xc084fc);
      this.ghostMat.emissive.setHex(state.gender === "m" ? 0x0284c7 : 0x7e22ce);
    }
    this.ghostAlpha += ((wantGhost ? 0.24 : 0) - this.ghostAlpha) * 0.18;
    this.ghostMat.opacity = this.ghostAlpha;
    this.ghost3d.mesh.visible = this.ghostAlpha > 0.01;

    this.lips3d.update(state.art, F, state.fusionLip);
    this.velum3d.update(F);

    if (this.epiPivot) {
      const epiLean = clamp((F.rootMid[0] - 5.95) / 0.7, 0, 1) * 0.34;
      this.epiPivot.rotation.z = -epiLean;
    }

    const vibAmp = state.voicing;
    const voiced = vibAmp > 0.02;
    const smoothFlutter = voiced ? 0.5 + 0.5 * Math.sin(state.now * 0.088) : 0;
    const halfAng = voiced ? 0.02 + 0.08 * smoothFlutter * (0.4 + 0.6 * vibAmp) : 0.32;
    this.foldL.rotation.y = halfAng;
    this.foldR.rotation.y = -halfAng;
    this.foldMat.emissiveIntensity = voiced ? 0.36 + 0.62 * vibAmp : 0.12;
    this.voiceGlow.intensity = voiced ? 2.1 * vibAmp : 0;

    const oralFlow = Math.max(vibAmp, 0.85 * state.fricAmp) * clamp(F.lipGap / 0.25, 0, 1);
    this.oralFlowMat.opacity = oralFlow > 0.04 ? clamp(oralFlow * 0.85, 0, 0.88) : 0;
    if (oralFlow > 0.04) {
      const tBase = (state.now * 0.0014) % 1;
      const midX = -1.3 - 0.8 * Math.max(0, state.art.prot || 0);
      const midY = -(F.upTip[1] + F.lowTip[1]) * 0.5;
      const passY = Math.max(-F.top[1] + 0.35, 0.2);
      const pts = [
        [GLOTTIS_POS.x, GLOTTIS_POS.y], [6.6, -3.5], [6.5, -0.5], [F.top[0], passY], [0.8, 0.65], [midX, midY],
      ];
      for (let i = 0; i < this.oralDrops.length; i++) {
        const u = (tBase + i / this.oralDrops.length) % 1;
        const f = u * (pts.length - 1);
        const k = Math.min(pts.length - 2, Math.floor(f));
        const frac = f - k;
        this.oralDrops[i].position.set(
          lerp(pts[k][0], pts[k + 1][0], frac),
          lerp(pts[k][1], pts[k + 1][1], frac),
          0.26 * Math.sin(u * 12 + i * 1.7)
        );
        this.oralDrops[i].visible = true;
      }
    } else {
      for (const m of this.oralDrops) m.visible = false;
    }

    const nas = state.velum;
    this.nasalFlowMat.opacity = nas > 0.12 ? clamp(nas * 0.85, 0, 0.88) : 0;
    if (nas > 0.12) {
      const tBase = (state.now * 0.0011) % 1;
      for (let i = 0; i < this.nasalDrops.length; i++) {
        const u = (tBase + i / this.nasalDrops.length) % 1;
        const p = this.nasalPath.getPoint(u);
        this.nasalDrops[i].position.set(p.x, p.y, p.z + 0.20 * Math.sin(i * 2.1));
        this.nasalDrops[i].visible = true;
      }
    } else {
      for (const m of this.nasalDrops) m.visible = false;
    }

    const ph = (state.now / 900) % 1;
    const lipMidX = -1.45 - 0.85 * Math.max(0, state.art.prot || 0);
    const lipMidY = -(F.upTip[1] + F.lowTip[1]) * 0.5;
    for (let k = 0; k < this.waveRings.length; k++) {
      const { mesh, mat } = this.waveRings[k];
      if (oralFlow > 0.04) {
        const t = (ph + k / 3) % 1;
        mesh.visible = true;
        mesh.position.set(lipMidX - t * 2.1, lipMidY, 0);
        const s = 0.65 + t * 2.4;
        mesh.scale.set(s, s, 1);
        mat.opacity = 0.58 * oralFlow * (1 - t);
      } else {
        mesh.visible = false;
      }
    }

    this._drawPip(state.cam);
    this.renderer.render(this.scene, this.camera);
  }
}
