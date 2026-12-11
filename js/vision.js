/* =======================================================================
 * Front-camera MediaPipe Face Landmarker controller.
 *
 * Loads bundled local MediaPipe assets (`./vendor/mediapipe/`) first so
 * both the Android WebView APK and local web servers work 100% offline,
 * with automatic fallback to jsDelivr / Google Storage CDN if the local
 * vendor folder is absent.
 * ===================================================================== */

import { CAM_VERSION, CAM_LIP_INNER, clamp, lerp } from "./constants.js";
import { normalizeCameraLip } from "./calibration.js";

const LOCAL_BASE = new URL("../vendor/mediapipe/", import.meta.url).href;
const CDN_BUNDLE = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${CAM_VERSION}/vision_bundle.mjs`;
const CDN_WASM = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${CAM_VERSION}/wasm`;
const CDN_MODEL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";

export class FrontCamera {
  constructor(videoEl, { onStatus, onError, onStarted } = {}) {
    this.videoEl = videoEl;
    this.onStatus = onStatus || (() => {});
    this.onError = onError || (() => {});
    this.onStarted = onStarted || (() => {});

    this.stream = null;
    this.model = null;
    this.modelSource = null;   // "local" | "cdn"
    this.on = false;
    this.busy = false;

    this.landmarks = null;
    this.jawRaw = 0;
    this.jaw = 0;
    this.lipRaw = null;
    this.lip = null;
    this.tongueRaw = null;
    this.tongue = null;
    this.anteriorRaw = null;   // { bilabial, labiodental, upperTeeth }
    this.anterior = null;
    this.neutral = null;
    this.neutralAcc = null;
    this.rawFeat = null;       // latest raw camera features (for calibration recorder)
    this.calibration = null;   // personal camera calibration (optional)
    this.tickN = 0;

    this.pxCanvas = document.createElement("canvas");
    this.pxCanvas.width = 64;
    this.pxCanvas.height = 48;
    this.pxCtx = this.pxCanvas.getContext("2d", { willReadFrequently: true });
  }

  async _createLandmarker(bundleUrl, wasmPath, modelUrl) {
    const mp = await import(bundleUrl);
    const vision = await mp.FilesetResolver.forVisionTasks(wasmPath);
    const common = {
      runningMode: "VIDEO",
      numFaces: 1,
      outputFaceBlendshapes: true,
      baseOptions: { modelAssetPath: modelUrl },
    };
    try {
      return await mp.FaceLandmarker.createFromOptions(vision, {
        ...common,
        baseOptions: { ...common.baseOptions, delegate: "GPU" },
      });
    } catch (_) {
      return await mp.FaceLandmarker.createFromOptions(vision, {
        ...common,
        baseOptions: { ...common.baseOptions, delegate: "CPU" },
      });
    }
  }

  async ensureModel() {
    if (this.model) return this.model;
    try {
      this.model = await this._createLandmarker(
        LOCAL_BASE + "vision_bundle.mjs",
        LOCAL_BASE + "wasm",
        LOCAL_BASE + "face_landmarker.task"
      );
      this.modelSource = "local";
      return this.model;
    } catch (localErr) {
      // Fall back to CDN if local vendor files are unavailable (or legacy non-SIMD browser).
      this.model = await this._createLandmarker(CDN_BUNDLE, CDN_WASM, CDN_MODEL);
      this.modelSource = "cdn";
      return this.model;
    }
  }

  async start() {
    if (this.busy || this.on) return;
    this.busy = true;
    this.onStatus({ phase: "starting", hint: "Camera: requesting permission…" });
    try {
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        throw new Error("getUserMedia is not available in this browser");
      }
      this.stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30 } },
      });
      this.videoEl.srcObject = this.stream;
      await this.videoEl.play();
      this.onStatus({ phase: "loading", hint: "Camera: loading face model…" });
      await this.ensureModel();
      this.on = true;
      this.busy = false;
      this.onStatus({
        phase: "on",
        hint: "Camera on — the jaw and lips follow your face. Video stays on this device.",
      });
      this.onStarted();
      this._tick();
    } catch (e) {
      this.busy = false;
      this.on = false;
      this.jawRaw = 0;
      if (this.stream) { this.stream.getTracks().forEach(t => t.stop()); this.stream = null; }
      this.videoEl.srcObject = null;
      this.onStatus({ phase: "off", hint: "Camera unavailable: " + e.message });
      this.onError("Camera: " + e.message + ". The audio-only view still works.");
    }
  }

  setCalibration(cal) {
    this.calibration = cal || null;
  }

  stop() {
    this.on = false;
    this.busy = false;
    this.jawRaw = 0;
    this.landmarks = null;
    this.lipRaw = null;
    this.lip = null;
    this.tongueRaw = null;
    this.tongue = null;
    this.anteriorRaw = null;   // { bilabial, labiodental, upperTeeth }
    this.anterior = null;
    this.neutral = null;
    this.neutralAcc = null;
    this.rawFeat = null;
    if (this.stream) { this.stream.getTracks().forEach(t => t.stop()); this.stream = null; }
    this.videoEl.srcObject = null;
    this.onStatus({
      phase: "off",
      hint: "Camera off — with the camera on, your real jaw and lips drive the figure.",
    });
  }

  measureTongue() {
    const lm = this.landmarks;
    if (!lm || !lm[13] || !lm[14] || !lm[78] || !lm[308]) return null;
    const vw = this.videoEl.videoWidth || 640, vh = this.videoEl.videoHeight || 480;
    const xs = [], ys = [];
    for (const i of CAM_LIP_INNER) { xs.push(lm[i].x * vw); ys.push(lm[i].y * vh); }
    const bx0 = Math.min(...xs), bx1 = Math.max(...xs), by0 = Math.min(...ys), by1 = Math.max(...ys);
    const iw = (bx1 - bx0) * 0.86, ih = (by1 - by0) * 0.86;
    if (iw < 6 || ih < 6) return { vis: 0, tip: 0, prot: 0, pt: [0.5, 0.5] };
    this.pxCtx.drawImage(this.videoEl, bx0 + (bx1 - bx0) * 0.07, by0 + (by1 - by0) * 0.07, iw, ih, 0, 0, 64, 48);
    const img = this.pxCtx.getImageData(0, 0, 64, 48).data;
    let n = 0, vis = 0, teethTop = 0, nTop = 0, topY = 48, sx = 0, sy = 0;
    for (let y = 0; y < 48; y++) for (let x = 0; x < 64; x++) {
      const i = (y * 64 + x) * 4, r = img[i], g = img[i + 1], b = img[i + 2];
      const v = Math.max(r, g, b), mn = Math.min(r, g, b);
      const rg = (r - g) / (r + g + 1);
      const rb = (r - b) / (r + b + 1);
      n++;
      if (y < 24) {
        nTop++;
        // Bright neutral upper incisors (high brightness, low color cast)
        if (v > 145 && (v - mn) < 32 && Math.abs(rg) < 0.08) teethTop++;
      }
      // Lighting-normalized tongue flesh: chromatic red dominance + mid brightness
      if (r > 48 && v < 232 && rg > 0.075 && rb > 0.03 && (v - mn) > 12) {
        vis++;
        if (y < topY) topY = y;
        sx += x; sy += y;
      }
    }
    const upperTeeth = nTop ? clamp(teethTop / (0.30 * nTop), 0, 1) : 0;
    if (!n || !vis) return { vis: 0, tip: 0, prot: 0, pt: [0.5, 0.5], upperTeeth };
    const fill = clamp(vis / (0.42 * n), 0, 1);
    const tip = clamp(1 - topY / 47, 0, 1);
    const prot = clamp(fill * (0.35 + 0.65 * tip), 0, 1);
    const cx = 0.07 + 0.86 * ((sx / vis) / 64), cy = 0.07 + 0.86 * ((sy / vis) / 48);
    return { vis: fill, tip, prot, pt: [cx, cy], upperTeeth };
  }

  _tick() {
    if (!this.on) return;
    if (this.model && this.videoEl.readyState >= 2) {
      try {
        const res = this.model.detectForVideo(this.videoEl, performance.now());
        if (res.faceLandmarks && res.faceLandmarks.length) {
          this.landmarks = res.faceLandmarks[0];
          const cats = res.faceBlendshapes && res.faceBlendshapes[0]
            ? res.faceBlendshapes[0].categories : null;
          let jaw = 0;
          const bs = {
            mouthPucker: 0, mouthFunnel: 0, mouthStretch: 0, mouthSmile: 0,
            mouthRoll: 0, mouthRollLower: 0, mouthClose: 0, mouthPress: 0, mouthUpperUp: 0,
          };
          if (cats) for (const c of cats) {
            if (c.categoryName === "jawOpen") jaw = c.score;
            else if (c.categoryName === "mouthPucker") bs.mouthPucker = c.score;
            else if (c.categoryName === "mouthFunnel") bs.mouthFunnel = c.score;
            else if (c.categoryName === "mouthClose") bs.mouthClose = c.score;
            else if (c.categoryName === "mouthRollLower") { bs.mouthRollLower = c.score; bs.mouthRoll += c.score / 2; }
            else if (c.categoryName === "mouthRollUpper") bs.mouthRoll += c.score / 2;
            else if (c.categoryName === "mouthPressLeft" || c.categoryName === "mouthPressRight") bs.mouthPress += c.score / 2;
            else if (c.categoryName === "mouthUpperUpLeft" || c.categoryName === "mouthUpperUpRight") bs.mouthUpperUp += c.score / 2;
            else if (c.categoryName === "mouthStretchLeft" || c.categoryName === "mouthStretchRight") bs.mouthStretch += c.score / 2;
            else if (c.categoryName === "mouthSmileLeft" || c.categoryName === "mouthSmileRight") bs.mouthSmile += c.score / 2;
          }
          this.jawRaw = clamp(jaw, 0, 1);

          const lm = this.landmarks, vw = this.videoEl.videoWidth || 640, vh = this.videoEl.videoHeight || 480;
          if (lm[13] && lm[14] && lm[10] && lm[152]) {
            const dist = (a, b) => Math.hypot((a.x - b.x) * vw, (a.y - b.y) * vh);
            const d2 = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
            const face = dist(lm[10], lm[152]);
            const gap = face > 1 ? clamp(18.5 * dist(lm[13], lm[14]) / face, 0, 2.2) : 0;
            const iod = d2(lm[33], lm[263]) || 1e-6;
            const faceW = d2(lm[234], lm[454]) || iod;
            const feat = {
              width: d2(lm[61], lm[291]) / faceW,
              zRel: ((lm[1].z + lm[152].z + lm[168].z) / 3 - (lm[13].z + lm[14].z) / 2) / iod,
              pucker: bs.mouthPucker, funnel: bs.mouthFunnel,
              stretch: bs.mouthStretch, smile: bs.mouthSmile, roll: bs.mouthRoll,
            };
            this.rawFeat = { ...feat, jaw: this.jawRaw, gap };
            const calMapped = normalizeCameraLip(feat, this.jawRaw, gap, this.calibration);
            if (calMapped) {
              this.jawRaw = calMapped.jawNorm * 0.7; // preserve /0.7 jaw scale downstream
              this.lipRaw = {
                gap: calMapped.gap,
                prot: calMapped.prot,
                round: calMapped.round,
                spread: calMapped.spread,
              };
            } else {
              const LIP_KEYS = ["width", "zRel", "pucker", "funnel", "stretch", "smile", "roll"];
              if (!this.neutral) {
                if (!this.neutralAcc) this.neutralAcc = { n: 0, tries: 0 };
                this.neutralAcc.tries++;
                const relaxed = jaw < 0.25 && feat.pucker < 0.15 && feat.smile < 0.15 && feat.stretch < 0.15;
                if (relaxed || this.neutralAcc.tries > 90) {
                  this.neutralAcc.n++;
                  for (const k of LIP_KEYS) this.neutralAcc[k] = (this.neutralAcc[k] || 0) + feat[k];
                }
                if (this.neutralAcc.n >= 15) {
                  this.neutral = {};
                  for (const k of LIP_KEYS) this.neutral[k] = this.neutralAcc[k] / this.neutralAcc.n;
                }
              }
              if (this.neutral) {
                const dWidth = (feat.width - this.neutral.width) / Math.max(this.neutral.width, 1e-6);
                const round = clamp(0.5 - 1.2 * dWidth + 0.35 * (feat.pucker - this.neutral.pucker)
                                    + 0.2 * (feat.funnel - this.neutral.funnel), 0, 1);
                const spread = clamp(0.5 + 1.2 * dWidth + 0.35 * (feat.stretch - this.neutral.stretch)
                                     + 0.25 * (feat.smile - this.neutral.smile), 0, 1);
                const protIdx = clamp(0.5 + 20 * (feat.zRel - this.neutral.zRel)
                                      + 0.35 * ((feat.pucker - this.neutral.pucker) - (feat.funnel - this.neutral.funnel))
                                      + 0.25 * (feat.roll - this.neutral.roll), 0, 1);
                this.lipRaw = { gap, prot: lerp(-0.05, 0.75, protIdx), round, spread };
              } else {
                this.lipRaw = {
                  gap,
                  prot: lerp(-0.05, 0.75, clamp(bs.mouthPucker, 0, 1)),
                  round: 0.5,
                  spread: 0.5,
                };
              }
            }
            if ((this.tickN++ & 1) === 0) this.tongueRaw = this.measureTongue();
            // Anterior consonant place cues directly from front camera:
            //   bilabial (/p, b, m/): lips sealed (tiny gap + press/close)
            //   labiodental (/f, v/): lower lip rolled under upper incisors
            const effGap = this.lipRaw ? this.lipRaw.gap : gap;
            const upperTeeth = (this.tongueRaw && this.tongueRaw.upperTeeth) || 0;
            const bilabial = clamp((0.12 - effGap) / 0.10, 0, 1) *
              clamp(0.45 + 0.55 * Math.max(bs.mouthPress, bs.mouthClose), 0, 1);
            const labiodental = clamp(
              bs.mouthRollLower * 1.45 + 0.35 * upperTeeth + 0.25 * bs.mouthUpperUp - 0.55 * bs.mouthPucker,
              0, 1
            ) * clamp((0.65 - effGap) / 0.45, 0, 1);
            this.anteriorRaw = { bilabial, labiodental, upperTeeth };
          }
        } else {
          this.landmarks = null;
          this.jawRaw = 0;
          this.lipRaw = null;
          this.tongueRaw = null;
          this.anteriorRaw = null;
        }
      } catch (_) { /* keep loop alive */ }
    }
    if (typeof this.videoEl.requestVideoFrameCallback === "function") {
      this.videoEl.requestVideoFrameCallback(() => this._tick());
    } else {
      setTimeout(() => this._tick(), 33);
    }
  }

  smooth(jawForced = null) {
    if (jawForced != null) {
      this.jaw = jawForced;
    } else {
      const target = this.on ? this.jawRaw : 0;
      this.jaw += (target - this.jaw) * 0.18;
      if (this.jaw < 0.001) this.jaw = 0;
    }
    if (this.on && this.lipRaw) {
      if (!this.lip) this.lip = { ...this.lipRaw };
      this.lip.gap += (this.lipRaw.gap - this.lip.gap) * 0.3;
      this.lip.prot += (this.lipRaw.prot - this.lip.prot) * 0.3;
      this.lip.round += (this.lipRaw.round - this.lip.round) * 0.3;
      this.lip.spread += (this.lipRaw.spread - this.lip.spread) * 0.3;
    } else {
      this.lip = null;
    }
    if (this.on && this.tongueRaw) {
      if (!this.tongue) this.tongue = { ...this.tongueRaw };
      this.tongue.vis += (this.tongueRaw.vis - this.tongue.vis) * 0.35;
      this.tongue.tip += (this.tongueRaw.tip - this.tongue.tip) * 0.35;
      this.tongue.prot += (this.tongueRaw.prot - this.tongue.prot) * 0.35;
    } else {
      this.tongue = null;
    }
    if (this.on && this.anteriorRaw) {
      if (!this.anterior) this.anterior = { ...this.anteriorRaw };
      this.anterior.bilabial += (this.anteriorRaw.bilabial - this.anterior.bilabial) * 0.35;
      this.anterior.labiodental += (this.anteriorRaw.labiodental - this.anterior.labiodental) * 0.35;
      this.anterior.upperTeeth += (this.anteriorRaw.upperTeeth - this.anterior.upperTeeth) * 0.35;
    } else {
      this.anterior = null;
    }
  }

  snapshot() {
    return {
      on: this.on,
      busy: this.busy,
      videoEl: this.videoEl,
      landmarks: this.landmarks,
      jaw: this.jaw,
      lip: this.lip,
      tongue: this.tongue,
      anterior: this.anterior,
      modelSource: this.modelSource,
    };
  }
}
