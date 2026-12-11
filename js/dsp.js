/* =======================================================================
 * Acoustic DSP pipeline: FFT, Levinson–Durbin LPC, streaming decimator,
 * Durand–Kerner pole root solver, progressive 4-tier formant picker,
 * tilt-invariant height/shelf-guarded nasality estimator, YIN voicing/F0,
 * and median-of-3 tongue stabiliser.
 * ===================================================================== */

import {
  PREEMPH, ENERGY_THRESHOLD, VOICE_CONF_MIN, ZCR_MAX,
  TRACK_F1_MIN, TRACK_F1_MAX, TRACK_F2_MIN, TRACK_F2_MAX,
  TRACK_MIN_GAP, TRACK_JUMP_HZ, TRACK_VEL_JUMP_HZ, TRACK_HOLD_MS, TRACK_MAX_REJECTS,
  clamp, median,
} from "./constants.js";

/* ======================= FFT ======================= */
export function fft(re, im) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      let t = re[i]; re[i] = re[j]; re[j] = t;
      t = im[i]; im[i] = im[j]; im[j] = t;
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = -2 * Math.PI / len;
    const wRe = Math.cos(ang), wIm = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let cRe = 1, cIm = 0;
      const half = len >> 1;
      for (let k = 0; k < half; k++) {
        const uRe = re[i + k], uIm = im[i + k];
        const vRe = re[i + k + half] * cRe - im[i + k + half] * cIm;
        const vIm = re[i + k + half] * cIm + im[i + k + half] * cRe;
        re[i + k] = uRe + vRe; im[i + k] = uIm + vIm;
        re[i + k + half] = uRe - vRe; im[i + k + half] = uIm - vIm;
        const nRe = cRe * wRe - cIm * wIm;
        cIm = cRe * wIm + cIm * wRe;
        cRe = nRe;
      }
    }
  }
}

/* ======================= Levinson-Durbin ======================= */
/* Solves the autocorrelation (Yule-Walker) equations; fills a[1..p]. */
export function levinson(rr, pp, a) {
  a[0] = 1;
  let E = rr[0];
  for (let i = 1; i <= pp; i++) {
    let acc = rr[i];
    for (let j = 1; j < i; j++) acc -= a[j] * rr[i - j];
    const lambda = acc / E;
    const prev = a.slice(0, i);
    a[i] = lambda;
    for (let j = 1; j < i; j++) a[j] = prev[j] - lambda * prev[i - j];
    E = E * (1 - lambda * lambda);
    if (!isFinite(E) || E <= 1e-30) break;
  }
}

/* ======================= Streaming decimator ======================= */
export class Decimator {
  constructor(factor, numTaps = 33) {
    this.factor = factor;
    const cutoff = 0.5 / factor;           // relative to full-rate Nyquist
    const taps = Math.max(7, numTaps);
    const center = (taps - 1) / 2;
    this.coeffs = new Float32Array(taps);
    let sum = 0;
    for (let i = 0; i < taps; i++) {
      const x = i - center;
      let c = (x === 0) ? 2 * cutoff : Math.sin(2 * Math.PI * cutoff * x) / (Math.PI * x);
      c *= 0.54 - 0.46 * Math.cos(2 * Math.PI * i / (taps - 1)); // Hamming
      this.coeffs[i] = c;
      sum += c;
    }
    for (let i = 0; i < taps; i++) this.coeffs[i] /= sum;
    this.buf = new Float32Array(taps);
    this.counter = 0;
  }

  process(input, out) {
    const factor = this.factor;
    let oi = 0;
    for (let i = 0; i < input.length; i++) {
      this.buf.copyWithin(0, 1);
      this.buf[this.buf.length - 1] = input[i];
      if (this.counter % factor === 0) {
        let acc = 0;
        const c = this.coeffs, b = this.buf;
        for (let j = 0; j < c.length; j++) acc += c[j] * b[j];
        out[oi++] = acc;
      }
      this.counter++;
    }
    return oi;
  }
}

/* ======================= Pole-based formant extraction ======================= */
export function lpcRoots(n, poly, rootsRe, rootsIm) {
  const lead = poly[n];
  if (lead !== 1) for (let i = 0; i <= n; i++) poly[i] /= lead;

  // initial guesses: z_k = (0.4 + 0.9i)^k
  let re = 1, im = 0;
  for (let k = 0; k < n; k++) {
    rootsRe[k] = re; rootsIm[k] = im;
    const nr = re * 0.4 - im * 0.9, ni = re * 0.9 + im * 0.4;
    re = nr; im = ni;
  }

  for (let it = 0; it < 400; it++) {
    let maxd = 0;
    for (let i = 0; i < n; i++) {
      let pr = poly[n], pi = 0;
      for (let k = n - 1; k >= 0; k--) {
        const nr = pr * rootsRe[i] - pi * rootsIm[i] + poly[k];
        const ni = pr * rootsIm[i] + pi * rootsRe[i];
        pr = nr; pi = ni;
      }
      let qr = 1, qi = 0;
      for (let j = 0; j < n; j++) {
        if (j === i) continue;
        const dr = rootsRe[i] - rootsRe[j], di = rootsIm[i] - rootsIm[j];
        const nr = qr * dr - qi * di, ni = qr * di + qi * dr;
        qr = nr; qi = ni;
      }
      const den = qr * qr + qi * qi;
      if (den < 1e-30) continue;
      const dr = (pr * qr + pi * qi) / den;
      const di = (pi * qr - pr * qi) / den;
      rootsRe[i] -= dr; rootsIm[i] -= di;
      const d = dr * dr + di * di;
      if (d > maxd) maxd = d;
    }
    if (maxd < 1e-22) break;
  }
}

export function formantsFromRoots(n, fs, rootsRe, rootsIm) {
  const poles = [];
  for (let i = 0; i < n; i++) {
    if (rootsIm[i] <= 0) continue;                 // upper half-plane only
    const radius = Math.hypot(rootsRe[i], rootsIm[i]);
    const freq = Math.atan2(rootsIm[i], rootsRe[i]) / (2 * Math.PI) * fs;
    const bw = -Math.log(radius) / Math.PI * fs;
    poles.push({ freq, bw, radius });
  }
  poles.sort((a, b) => a.freq - b.freq);
  if (poles.length === 0) return null;

  const tiers = [
    { fMin: 100, fMax: 4200, rMin: 0.70, bwMax: 300 },       // A: strict
    { fMin: 80,  fMax: 4200, rMin: 0.65, bwMax: 400 },       // B: moderate
    { fMin: 60,  fMax: 4200, rMin: 0.60, bwMax: 500 },       // C: permissive
    { fMin: 60,  fMax: 4200, rMin: 0.00, bwMax: Infinity },  // D: last resort
  ];

  let f1 = null, f2 = null, p1 = null, p2 = null;
  for (const tier of tiers) {
    const fm = poles.filter(p =>
      p.freq >= tier.fMin && p.freq <= tier.fMax &&
      p.radius >= tier.rMin && p.bw <= tier.bwMax
    );
    if (fm.length < 2) continue;
    p1 = fm[0];
    f1 = p1.freq;
    for (let i = 1; i < fm.length; i++) {
      if (fm[i].freq >= f1 + 100) { p2 = fm[i]; f2 = p2.freq; break; }
    }
    if (f2 !== null) break;
  }

  if (f1 === null) {
    const fm = poles.filter(p => p.freq >= 60 && p.freq <= 4200);
    if (fm.length === 0) return null;
    p1 = fm[0];
    f1 = p1.freq;
    for (let i = 1; i < fm.length; i++) {
      if (fm[i].freq >= f1 + 100) { p2 = fm[i]; f2 = p2.freq; break; }
    }
  }

  if (f1 === null || f2 === null) return null;   // never invent a synthetic F2

  const pickAbove = (minHz) => {
    for (const pole of poles) {
      if (pole.freq < minHz || pole.freq > 5000) continue;
      if (pole.radius < 0.50 || pole.bw > 600) continue;
      return pole;
    }
    return null;
  };
  const p3 = pickAbove(f2 + 150);
  const p4 = p3 ? pickAbove(p3.freq + 150) : null;
  return {
    f1, f2,
    f3: p3 ? p3.freq : null, bw3: p3 ? p3.bw : null,
    f4: p4 ? p4.freq : null, bw4: p4 ? p4.bw : null,
    bw1: p1.bw, bw2: p2.bw,
  };
}

/* ======================= Acoustic nasality (velum) ======================= */
export function nasalityFromLpc(fs, f1, bw1, lpcA, p) {
  const a = lpcA, pp = p, pre = PREEMPH;
  const k = 2 * Math.PI / fs;
  const c0 = 1 + pre * pre;
  const a1Lo = Math.max(360, f1 - 140), a1Hi = Math.min(1500, f1 + 170);
  let p0 = -1e9, a1 = -1e9, vSum = 0, vN = 0, sSum = 0, sN = 0;

  for (let f = 120; f <= 2400; f += 20) {
    const w = k * f, cw = Math.cos(w), sw = Math.sin(w);
    let cr = 1, ci = 0, re = 1, im = 0;
    for (let i = 1; i <= pp; i++) {
      const ncr = cr * cw - ci * sw;
      ci = cr * sw + ci * cw;
      cr = ncr;
      re -= a[i] * cr;
      im += a[i] * ci;
    }
    const mag2 = Math.max(re * re + im * im, 1e-12);
    const preMag2 = Math.max(c0 - 2 * pre * cw, 1e-9);
    const db = -10 * Math.log10(mag2) - 10 * Math.log10(preMag2);
    if (f >= 180 && f <= 330 && db > p0) p0 = db;
    if (f >= a1Lo && f <= a1Hi && db > a1) a1 = db;
    if (f >= 400 && f <= 650) { vSum += db; vN++; }
    if (f >= 120 && f <= 180) { sSum += db; sN++; }
  }
  const valley = vSum / Math.max(1, vN);
  const sub = sSum / Math.max(1, sN);
  const sharp = Math.max(0, p0 - sub);
  const score = 1.5 * p0 - 0.5 * a1 - valley - 0.3 * sharp;

  const prom = p0 - sub;
  const distinct = clamp((prom - 2.5) / 2.5, 0, 1) * clamp((bw1 - 85) / 55, 0, 1);
  const murmurShape = clamp((330 - f1) / 60, 0, 1) * clamp((bw1 - 110) / 60, 0, 1);
  const highPen = clamp((480 - f1) / 120, 0, 1);
  const shelfPen = clamp(-prom / 2, 0, 1) * clamp((p0 - a1) / 5, 0, 1) * 14;
  const scoreG = score + 16 * murmurShape
               - highPen * (1 - Math.max(distinct, murmurShape)) * 14
               - shelfPen;
  const value = clamp((scoreG - 8) / 24, 0, 1);
  return {
    value, score: scoreG, sharp, a1p0: a1 - p0, p0, a1, valley, sub,
    prom, bw1, highPen,
  };
}

/* ======================= Stateful per-frame DSP analyzer ======================= */
export function lpcOrderFor(fs) {
  // p = 16 at 16 kHz (decision §4: ceil avoids the round() p=15 off-by-one).
  return Math.max(10, 2 + Math.ceil(fs / 1200));
}

export class DspAnalyzer {
  constructor(fs = 16000) {
    this.voiceDbg = {};
    this.nasalDbg = {};
    this.configure(fs);
  }

  configure(fs) {
    this.fs = fs;
    this.p = lpcOrderFor(fs);
    this.maxLag = Math.max(Math.floor(fs / 70), this.p);
    this.lpcA = new Float64Array(this.p + 1);
    this.r = new Float64Array(this.maxLag + 1);
    this.wbuf = new Float32Array(4096);
    this.poly = new Float64Array(this.p + 1);
    this.rootsRe = new Float64Array(this.p);
    this.rootsIm = new Float64Array(this.p);
    this.yinD = new Float64Array(this.maxLag + 1);
    this.yinDP = new Float64Array(this.maxLag + 1);

    // 512-pt FFT buffers for spectral moments (centroid, spread, hiRatio, flux)
    this.specN = 512;
    this.specRe = new Float32Array(this.specN);
    this.specIm = new Float32Array(this.specN);
    this.prevMag = new Float32Array(this.specN >> 1);
    this.prevRms = 0;
    this.quietStreak = 0;
  }

  _spectralMoments(x, n, fs) {
    const N = this.specN;
    const re = this.specRe, im = this.specIm, prev = this.prevMag;
    const use = Math.min(n, N);
    const off = n - use; // analyze the most recent 512 samples (~32 ms @ 16 kHz)
    for (let i = 0; i < N; i++) {
      if (i < use) {
        const w = 0.54 - 0.46 * Math.cos(2 * Math.PI * i / (use - 1));
        re[i] = x[off + i] * w;
      } else {
        re[i] = 0;
      }
      im[i] = 0;
    }
    fft(re, im);

    const half = N >> 1;
    const binHz = fs / N;
    const kLo = Math.max(1, Math.floor(300 / binHz));
    const kHi = Math.min(half - 1, Math.floor(7800 / binHz));
    const kSplit = Math.min(kHi, Math.floor(3500 / binHz));

    let pSum = 0, fSum = 0, hiSum = 0, flux = 0, magNorm = 0;
    for (let k = kLo; k <= kHi; k++) {
      const m2 = re[k] * re[k] + im[k] * im[k];
      const mag = Math.sqrt(m2);
      const f = k * binHz;
      pSum += m2;
      fSum += f * m2;
      if (k >= kSplit) hiSum += m2;
      const diff = mag - prev[k];
      if (diff > 0) flux += diff;
      magNorm += mag;
      prev[k] = mag;
    }
    const centroid = pSum > 1e-12 ? fSum / pSum : 0;
    let varSum = 0;
    if (pSum > 1e-12) {
      for (let k = kLo; k <= kHi; k++) {
        const m2 = re[k] * re[k] + im[k] * im[k];
        const df = k * binHz - centroid;
        varSum += df * df * m2;
      }
    }
    const spread = pSum > 1e-12 ? Math.sqrt(varSum / pSum) : 0;
    const hiRatio = pSum > 1e-12 ? hiSum / pSum : 0;
    const fluxNorm = magNorm > 1e-9 ? flux / magNorm : 0;
    return { centroid, spread, hiRatio, flux: fluxNorm };
  }

  analyzeFrame(x, n, fs = this.fs) {
    if (fs !== this.fs) this.configure(fs);
    const { p, maxLag, lpcA, r, wbuf, poly, rootsRe, rootsIm, yinD, yinDP } = this;

    // 1) energy (silence) gate on the raw frame
    let e = 0;
    for (let i = 0; i < n; i++) e += x[i] * x[i];
    const rms = Math.sqrt(e / n);
    const prevRms = this.prevRms;
    const hadClosure = this.quietStreak >= 1;
    if (rms < ENERGY_THRESHOLD * 1.4) this.quietStreak = Math.min(20, this.quietStreak + 1);
    else this.quietStreak = 0;
    this.prevRms = rms;

    this.voiceDbg = { rms, prevRms, hadClosure };
    if (rms < ENERGY_THRESHOLD) return null;

    let zc = 0;
    for (let i = 1; i < n; i++) {
      if ((x[i - 1] >= 0) !== (x[i] >= 0)) zc++;
    }
    const zcr = zc / Math.max(1, n - 1);
    this.voiceDbg.zcr = zcr;

    // Spectral moments (centroid, spread, hiRatio, flux) for fricatives & stop bursts
    const spec = this._spectralMoments(x, n, fs);
    const burst = rms > Math.max(0.012, prevRms * 2.3) &&
                  (hadClosure || spec.flux > 0.34);
    this.voiceDbg.centroid = spec.centroid;
    this.voiceDbg.spread = spec.spread;
    this.voiceDbg.hiRatio = spec.hiRatio;
    this.voiceDbg.flux = spec.flux;
    this.voiceDbg.burst = burst;

    if (zcr > ZCR_MAX) return null;   // sibilant / burst: not voiced

    // 2) pre-emphasis + Hamming window
    for (let i = 0; i < n; i++) {
      const prev = i > 0 ? x[i - 1] : 0;
      const y = x[i] - PREEMPH * prev;
      const w = 0.54 - 0.46 * Math.cos(2 * Math.PI * i / (n - 1));
      wbuf[i] = y * w;
    }

    // 3) autocorrelation (0..maxLag)
    for (let k = 0; k <= maxLag; k++) {
      let s = 0;
      const nn = n - k;
      for (let i = 0; i < nn; i++) s += wbuf[i] * wbuf[i + k];
      r[k] = s;
    }
    r[0] *= 1.0001;

    // 4) voicing via YIN cumulative-mean-normalized difference
    const minLag = Math.floor(fs / 400);
    const maxL = maxLag;
    const W = n - maxL;
    if (W < 64) return null;

    for (let tau = 1; tau <= maxL; tau++) {
      let s = 0;
      for (let j = 0; j < W; j++) {
        const d = wbuf[j] - wbuf[j + tau];
        s += d * d;
      }
      yinD[tau] = s;
    }
    let running = 0;
    yinDP[0] = 1;
    for (let tau = 1; tau <= maxL; tau++) {
      running += yinD[tau];
      yinDP[tau] = running > 1e-12 ? yinD[tau] * tau / running : 1;
    }

    let tauEst = -1;
    for (let tau = minLag; tau <= maxL; tau++) {
      if (yinDP[tau] < 0.20) {
        let t = tau;
        while (t + 1 <= maxL && yinDP[t + 1] < yinDP[t]) t++;
        tauEst = t;
        break;
      }
    }
    if (tauEst < 0) {
      let bestD = Infinity;
      for (let tau = minLag; tau <= maxL; tau++) {
        if (yinDP[tau] < bestD) { bestD = yinDP[tau]; tauEst = tau; }
      }
    }
    const aper = yinDP[tauEst];
    const conf = clamp(1 - aper, 0, 1);
    this.voiceDbg.aper = aper;
    this.voiceDbg.conf = conf;
    if (conf < VOICE_CONF_MIN) return null;

    let shift = 0;
    if (tauEst > minLag && tauEst < maxL) {
      const y0 = yinDP[tauEst - 1], y1 = yinDP[tauEst], y2 = yinDP[tauEst + 1];
      const den = y0 - 2 * y1 + y2;
      if (Math.abs(den) > 1e-12) shift = 0.5 * (y0 - y2) / den;
    }
    const f0 = fs / (tauEst + shift);

    // 5) LPC coefficients
    lpcA.fill(0);
    levinson(r, p, lpcA);

    // 6) formants from LPC poles (Durand–Kerner roots)
    poly[p] = 1;
    for (let i = 1; i <= p; i++) poly[p - i] = -lpcA[i];
    lpcRoots(p, poly, rootsRe, rootsIm);
    const res = formantsFromRoots(p, fs, rootsRe, rootsIm);
    this.voiceDbg.formants = res ? [res.f1, res.f2, res.f3, res.f4] : null;
    if (!res) return null;

    // 7) nasality from the same LPC coefficients
    const nas = nasalityFromLpc(fs, res.f1, res.bw1, lpcA, p);
    this.nasalDbg = {
      value: nas.value, score: nas.score, sharp: nas.sharp,
      a1p0: nas.a1p0, p0: nas.p0, a1: nas.a1,
      valley: nas.valley, sub: nas.sub, f1: res.f1, f0,
      prom: nas.prom, bw1: nas.bw1, highPen: nas.highPen,
    };
    this.voiceDbg.nasal = nas.value;
    return {
      f1: res.f1, f2: res.f2, f3: res.f3, f4: res.f4,
      bw1: res.bw1, bw2: res.bw2,
      f0, pitch: conf, rms, zcr, nasal: nas.value,
      centroid: spec.centroid, spread: spec.spread, hiRatio: spec.hiRatio,
      flux: spec.flux, burst,
    };
  }
}

/* ======================= Tongue stabiliser (word-speed) ======================= */
export function createTongueTracker() {
  return {
    raw: [], lastRaw: null, prevVel: null, lastRawAt: 0, rejectRun: 0,
    reset() {
      this.raw = []; this.lastRaw = null; this.prevVel = null; this.lastRawAt = 0; this.rejectRun = 0;
    },
    reject() {
      this.rejectRun++;
      if (this.rejectRun > TRACK_MAX_REJECTS) this.reset();
      return null;
    },
    push(f1, f2, now, f3, f4) {
      const plausible = f1 >= TRACK_F1_MIN && f1 <= TRACK_F1_MAX &&
                        f2 >= TRACK_F2_MIN && f2 <= TRACK_F2_MAX &&
                        f2 >= f1 + TRACK_MIN_GAP;
      if (!plausible) return this.reject();

      if (!this.lastRaw || now - this.lastRawAt > TRACK_HOLD_MS) {
        this.raw = [];
        this.prevVel = null;
      }

      if (this.lastRaw && now - this.lastRawAt <= TRACK_HOLD_MS) {
        const df1 = f1 - this.lastRaw.f1;
        const df2 = f2 - this.lastRaw.f2;
        const jump = Math.hypot(df1, df2);
        if (jump > TRACK_JUMP_HZ) {
          // Allow larger transitions up to TRACK_VEL_JUMP_HZ if continuing a diphthong glide
          let aligned = false;
          if (jump <= TRACK_VEL_JUMP_HZ && this.prevVel) {
            const pLen = Math.hypot(this.prevVel.df1, this.prevVel.df2);
            if (pLen > 30) {
              const cos = (df1 * this.prevVel.df1 + df2 * this.prevVel.df2) / (jump * pLen);
              aligned = cos > 0.35;
            }
          }
          if (!aligned) return this.reject();
        }
        this.prevVel = { df1, df2 };
      }

      this.raw.push({ f1, f2, f3: f3 != null ? f3 : null, f4: f4 != null ? f4 : null });
      if (this.raw.length > 3) this.raw.shift();
      this.lastRaw = { f1, f2 };
      this.lastRawAt = now;
      this.rejectRun = 0;

      const med = (k) => {
        const xs = this.raw.map(pt => pt[k]).filter(x => x != null);
        return xs.length ? median(xs) : null;
      };
      return {
        f1: median(this.raw.map(pt => pt.f1)),
        f2: median(this.raw.map(pt => pt.f2)),
        f3: med("f3"),
        f4: med("f4"),
      };
    },
  };
}
