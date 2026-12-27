/**
 * Core DSP & Signal Processing Utilities
 * - In-place Radix-2 Cooley-Tukey FFT / IFFT
 * - Exact PyTorch-parity Stereo STFT / iSTFT (center=True, reflect padding, periodic Hann)
 * - Zero-phase forward-backward 2nd-order Butterworth filters (filtfilt)
 * - COLA raised-cosine overlap-add windowing
 * - Frequency-domain STFT Cross-Bleed Suppression (replaces bleed-prone broadband residual mixing)
 * - Phase-aligned Complex STFT Multi-Model Fusion (for BS-RoFormer-SW x HT-Demucs 6s Ensemble)
 * - Realistic 5-instrument musical demo track synthesizer
 */

export const TARGET_SAMPLE_RATE = 44100;

/**
 * In-place iterative Radix-2 Cooley-Tukey FFT.
 * @param {Float32Array} re Real part (length must be power of 2)
 * @param {Float32Array} im Imaginary part (same length)
 * @param {boolean} inverse True for IFFT (scaled by 1/N)
 */
export function fft(re, im, inverse = false) {
  const n = re.length;
  // Bit-reversal permutation
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) {
      j ^= bit;
    }
    j ^= bit;
    if (i < j) {
      let tmp = re[i];
      re[i] = re[j];
      re[j] = tmp;
      tmp = im[i];
      im[i] = im[j];
      im[j] = tmp;
    }
  }

  const sign = inverse ? 1 : -1;
  for (let len = 2; len <= n; len <<= 1) {
    const half = len >> 1;
    const ang = (sign * 2 * Math.PI) / len;
    const wLenRe = Math.cos(ang);
    const wLenIm = Math.sin(ang);

    for (let i = 0; i < n; i += len) {
      let wRe = 1;
      let wIm = 0;
      for (let j = 0; j < half; j++) {
        const uRe = re[i + j];
        const uIm = im[i + j];
        const vRe = re[i + j + half] * wRe - im[i + j + half] * wIm;
        const vIm = re[i + j + half] * wIm + im[i + j + half] * wRe;

        re[i + j] = uRe + vRe;
        im[i + j] = uIm + vIm;
        re[i + j + half] = uRe - vRe;
        im[i + j + half] = uIm - vIm;

        const nextWRe = wRe * wLenRe - wIm * wLenIm;
        wIm = wRe * wLenIm + wIm * wLenRe;
        wRe = nextWRe;
      }
    }
  }

  if (inverse) {
    const invN = 1 / n;
    for (let i = 0; i < n; i++) {
      re[i] *= invN;
      im[i] *= invN;
    }
  }
}

/**
 * Compute periodic Hann window of length n (matches torch.hann_window(n, periodic=True)).
 */
export function createHannWindow(n) {
  const w = new Float32Array(n);
  const factor = (2 * Math.PI) / n;
  for (let i = 0; i < n; i++) {
    w[i] = 0.5 * (1 - Math.cos(factor * i));
  }
  return w;
}

/**
 * Reflect index into [0, len). Matches torch.stft(center=True, pad_mode='reflect').
 */
export function reflectIndex(i, len) {
  if (i >= 0 && i < len) return i;
  if (len <= 1) return 0;
  const period = 2 * (len - 1);
  i = ((i % period) + period) % period;
  return i < len ? i : period - i;
}

/**
 * Forward Stereo STFT matching PyTorch:
 * torch.stft(audio, n_fft=2048, hop_length=512, win_length=2048, window=hann_periodic, center=True, normalized=False)
 *
 * Output layout: [2, F, T] planar where index = (c * F + k) * T + t.
 */
export function stftStereoTorch(left, right, nFft = 2048, hopLength = 512) {
  const numSamples = left.length;
  const half = nFft >> 1;
  const F = half + 1;
  const T = Math.floor(numSamples / hopLength) + 1;
  const window = createHannWindow(nFft);

  const real = new Float32Array(2 * F * T);
  const imag = new Float32Array(2 * F * T);
  const re = new Float32Array(nFft);
  const im = new Float32Array(nFft);
  const channels = [left, right];

  for (let c = 0; c < 2; c++) {
    const chData = channels[c];
    const cBase = c * F * T;
    for (let t = 0; t < T; t++) {
      const frameStart = t * hopLength - half;
      for (let i = 0; i < nFft; i++) {
        const idx = reflectIndex(frameStart + i, numSamples);
        re[i] = chData[idx] * window[i];
        im[i] = 0;
      }
      fft(re, im, false);
      for (let k = 0; k < F; k++) {
        const outIdx = cBase + k * T + t;
        real[outIdx] = re[k];
        imag[outIdx] = im[k];
      }
    }
  }

  return { real, imag, F, T };
}

// Cache iSTFT COLA synthesis window normalization per (nFft, T, hopLength)
const istftCache = new Map();
function getIstftPlan(nFft, T, hopLength) {
  const key = `${nFft}-${T}-${hopLength}`;
  let entry = istftCache.get(key);
  if (entry) return entry;

  const window = createHannWindow(nFft);
  const pad = nFft >> 1;
  const paddedLen = (T - 1) * hopLength + nFft;
  const winSum = new Float32Array(paddedLen);
  for (let t = 0; t < T; t++) {
    const start = t * hopLength;
    for (let i = 0; i < nFft; i++) {
      winSum[start + i] += window[i] * window[i];
    }
  }
  const invWinSum = new Float32Array(paddedLen);
  for (let i = 0; i < paddedLen; i++) {
    invWinSum[i] = winSum[i] > 1e-8 ? 1 / winSum[i] : 0;
  }

  entry = { window, invWinSum, paddedLen, pad };
  istftCache.set(key, entry);
  return entry;
}

/**
 * Inverse STFT for a single mono spectrogram slice [F, T] starting at offset `sliceOffset`.
 * Matches PyTorch torch.istft(center=True, normalized=False, length=length).
 */
export function istftMonoSliceTorch(real, imag, sliceOffset, F, T, length, nFft = 2048, hopLength = 512) {
  const { window, invWinSum, paddedLen, pad } = getIstftPlan(nFft, T, hopLength);
  const padded = new Float32Array(paddedLen);
  const re = new Float32Array(nFft);
  const im = new Float32Array(nFft);

  for (let t = 0; t < T; t++) {
    // DC & Nyquist
    re[0] = real[sliceOffset + t];
    im[0] = imag[sliceOffset + t];
    re[F - 1] = real[sliceOffset + (F - 1) * T + t];
    im[F - 1] = imag[sliceOffset + (F - 1) * T + t];

    // Hermitian symmetry for real signal
    for (let k = 1; k < F - 1; k++) {
      const idx = sliceOffset + k * T + t;
      const r = real[idx];
      const m = imag[idx];
      re[k] = r;
      im[k] = m;
      const mirror = nFft - k;
      re[mirror] = r;
      im[mirror] = -m;
    }

    fft(re, im, true);

    const start = t * hopLength;
    for (let i = 0; i < nFft; i++) {
      padded[start + i] += re[i] * window[i];
    }
  }

  const out = new Float32Array(length);
  for (let i = 0; i < length; i++) {
    out[i] = padded[pad + i] * invWinSum[pad + i];
  }
  return out;
}

/**
 * Compute trapezoid cosine-tapered overlap-add window for chunked AI inference.
 * Guarantees exact COLA (Constant Overlap-Add) unity sum across overlaps.
 */
export function createCosineTaperWindow(n, overlap) {
  const w = new Float32Array(n);
  w.fill(1.0);
  if (overlap > 0) {
    for (let i = 0; i < overlap; i++) {
      const t = (i + 0.5) / overlap;
      const gain = 0.5 * (1 - Math.cos(Math.PI * t));
      w[i] = gain;
      w[n - 1 - i] = gain;
    }
  }
  return w;
}

/**
 * Design 2nd-order Butterworth biquad coefficients.
 */
export function designBiquad(type, freq, sr, Q = Math.SQRT1_2, gainDb = 0) {
  const w0 = (2 * Math.PI * Math.min(freq, sr * 0.48)) / sr;
  const cosW0 = Math.cos(w0);
  const sinW0 = Math.sin(w0);
  const alpha = sinW0 / (2 * Q);
  const A = Math.pow(10, gainDb / 40);

  let b0, b1, b2, a0, a1, a2;

  if (type === 'highpass') {
    b0 = (1 + cosW0) / 2;
    b1 = -(1 + cosW0);
    b2 = (1 + cosW0) / 2;
    a0 = 1 + alpha;
    a1 = -2 * cosW0;
    a2 = 1 - alpha;
  } else if (type === 'lowpass') {
    b0 = (1 - cosW0) / 2;
    b1 = 1 - cosW0;
    b2 = (1 - cosW0) / 2;
    a0 = 1 + alpha;
    a1 = -2 * cosW0;
    a2 = 1 - alpha;
  } else if (type === 'highshelf') {
    const twoSqrtAAlpha = 2 * Math.sqrt(A) * alpha;
    b0 = A * ((A + 1) + (A - 1) * cosW0 + twoSqrtAAlpha);
    b1 = -2 * A * ((A - 1) + (A + 1) * cosW0);
    b2 = A * ((A + 1) + (A - 1) * cosW0 - twoSqrtAAlpha);
    a0 = (A + 1) - (A - 1) * cosW0 + twoSqrtAAlpha;
    a1 = 2 * ((A - 1) - (A + 1) * cosW0);
    a2 = (A + 1) - (A - 1) * cosW0 - twoSqrtAAlpha;
  } else {
    b0 = 1 + alpha * A;
    b1 = -2 * cosW0;
    b2 = 1 - alpha * A;
    a0 = 1 + alpha / A;
    a1 = -2 * cosW0;
    a2 = 1 - alpha / A;
  }

  return {
    b0: b0 / a0,
    b1: b1 / a0,
    b2: b2 / a0,
    a1: a1 / a0,
    a2: a2 / a0,
  };
}

/**
 * Apply biquad filter forward once (Direct Form II Transposed).
 */
export function applyBiquad(input, coeffs) {
  const { b0, b1, b2, a1, a2 } = coeffs;
  const n = input.length;
  const out = new Float32Array(n);
  let z1 = 0;
  let z2 = 0;
  for (let i = 0; i < n; i++) {
    const x = input[i];
    const y = b0 * x + z1;
    z1 = b1 * x - a1 * y + z2;
    z2 = b2 * x - a2 * y;
    out[i] = y;
  }
  return out;
}

/**
 * Zero-phase forward-backward IIR filtering (filtfilt).
 */
export function zeroPhaseBiquad(input, coeffs) {
  const n = input.length;
  if (n < 16) return new Float32Array(input);
  const fwd = applyBiquad(input, coeffs);
  const { b0, b1, b2, a1, a2 } = coeffs;
  const out = new Float32Array(n);
  let z1 = 0;
  let z2 = 0;
  for (let i = n - 1; i >= 0; i--) {
    const x = fwd[i];
    const y = b0 * x + z1;
    z1 = b1 * x - a1 * y + z2;
    z2 = b2 * x - a2 * y;
    out[i] = y;
  }
  return out;
}

/**
 * Compute quick median of small array (used in HPSS median filtering).
 */
export function quickMedian(arr, len) {
  const copy = new Float32Array(len);
  for (let i = 0; i < len; i++) copy[i] = arr[i];
  copy.sort();
  const mid = len >> 1;
  return len & 1 ? copy[mid] : 0.5 * (copy[mid - 1] + copy[mid]);
}

/**
 * Resample an AudioBuffer to 44.1 kHz Stereo Float32Array pair [left, right].
 */
export async function decodeAndResampleTo44100(audioBuffer) {
  const origSr = audioBuffer.sampleRate;
  const origChannels = audioBuffer.numberOfChannels;
  const duration = audioBuffer.duration;
  const targetLen = Math.max(1, Math.round(duration * TARGET_SAMPLE_RATE));

  if (origSr === TARGET_SAMPLE_RATE && origChannels >= 2) {
    return {
      left: new Float32Array(audioBuffer.getChannelData(0)),
      right: new Float32Array(audioBuffer.getChannelData(1)),
      sampleRate: TARGET_SAMPLE_RATE,
      originalSampleRate: origSr,
      originalChannels: origChannels,
    };
  }

  if (origSr === TARGET_SAMPLE_RATE && origChannels === 1) {
    const mono = new Float32Array(audioBuffer.getChannelData(0));
    return {
      left: mono,
      right: new Float32Array(mono),
      sampleRate: TARGET_SAMPLE_RATE,
      originalSampleRate: origSr,
      originalChannels: origChannels,
    };
  }

  const offlineCtx = new OfflineAudioContext(2, targetLen, TARGET_SAMPLE_RATE);
  const src = offlineCtx.createBufferSource();
  src.buffer = audioBuffer;
  src.connect(offlineCtx.destination);
  src.start(0);
  const rendered = await offlineCtx.startRendering();

  return {
    left: new Float32Array(rendered.getChannelData(0)),
    right: new Float32Array(rendered.getChannelData(1)),
    sampleRate: TARGET_SAMPLE_RATE,
    originalSampleRate: origSr,
    originalChannels: origChannels,
  };
}

/**
 * Frequency-Domain Multi-Stem Post-Refinement (Zero-Phase Bleed Cleanup + Spectral Wiener Cross-Bleed Gate).
 *
 * IMPORTANT: Unlike broadband time-domain residual redistribution (which dumps bleed back into stems),
 * this operates purely per time-frequency bin (t, f):
 *  1. Zero-phase out-of-band filtering (removes kick/bass sub-rumble from vocals/guitar,
 *     and removes ultra-high cymbal hiss from bass).
 *  2. Soft-knee STFT Spectral Cross-Bleed Suppression: when stem k holds < bleedThreshold (e.g. 3.5%)
 *     of the instantaneous bin power across all 5 stems, gently attenuates the ghost bleed
 *     while leaving active musical content (> threshold) 100% untouched (gain = 1.0)!
 */
export async function applyPostRefinement(stems, originalMix, plan, onProgress = null) {
  const stemKeys = ['vocals', 'guitar', 'bass', 'drums', 'other'];
  const n = originalMix[0].length;
  const sr = TARGET_SAMPLE_RATE;

  // 1. Pre-analysis-guided zero-phase out-of-band bleed cleanup
  if (plan.enableBleedCleanup) {
    const vocalHpf = designBiquad('highpass', plan.vocalHighpassHz || 78, sr);
    const guitarHpf = designBiquad('highpass', plan.guitarHighpassHz || 68, sr);
    const bassLpf = designBiquad('lowpass', plan.bassLowpassHz || 6200, sr);

    for (let ch = 0; ch < 2; ch++) {
      stems.vocals[ch] = zeroPhaseBiquad(stems.vocals[ch], vocalHpf);
      stems.guitar[ch] = zeroPhaseBiquad(stems.guitar[ch], guitarHpf);
      if (plan.enableBassLowpass !== false) {
        stems.bass[ch] = zeroPhaseBiquad(stems.bass[ch], bassLpf);
      }
    }
  }

  // 2. Frequency-domain STFT Soft-Knee Cross-Bleed Suppression
  const bleedStrength = plan.spectralBleedSuppression ?? 0.55; // 0 = off, 0.35..0.75 = gentle..strong
  if (bleedStrength <= 0.01) return stems;

  const fftSize = 2048;
  const hop = 512;
  const pad = fftSize >> 1;
  const nBins = (fftSize >> 1) + 1;
  const hann = createHannWindow(fftSize);
  const nFrames = Math.max(1, Math.ceil((n + 2 * pad - fftSize) / hop) + 1);

  // Per-stem threshold (fraction of total bin power below which energy is treated as faint ghost bleed)
  // Vocals & Guitar benefit most from crisp bleed gating; Drums & Other use a gentler floor to keep reverb/air natural
  const baseThresh = 0.025 + 0.045 * bleedStrength; // ~0.05 at default 0.55
  const stemThresh = [
    baseThresh * 1.15, // vocals
    baseThresh * 1.10, // guitar
    baseThresh * 0.95, // bass
    baseThresh * 0.70, // drums
    baseThresh * 0.65, // other
  ];
  const exponent = 0.85 + 0.95 * bleedStrength; // smooth power curve (1.35..1.6)

  const reArr = Array.from({ length: 5 }, () => new Float32Array(fftSize));
  const imArr = Array.from({ length: 5 }, () => new Float32Array(fftSize));
  const powBin = new Float32Array(5);

  for (let ch = 0; ch < 2; ch++) {
    const srcArrs = stemKeys.map((k) => stems[k][ch]);
    const dstArrs = stemKeys.map(() => new Float32Array(n));
    const winNorm = new Float32Array(n);

    for (let f = 0; f < nFrames; f++) {
      const start = f * hop - pad;

      // Forward FFT of all 5 stems for this frame
      for (let s = 0; s < 5; s++) {
        const src = srcArrs[s];
        const re = reArr[s];
        const im = imArr[s];
        for (let i = 0; i < fftSize; i++) {
          const idx = start + i;
          re[i] = idx >= 0 && idx < n ? src[idx] * hann[i] : 0;
          im[i] = 0;
        }
        fft(re, im, false);
      }

      // Per-bin soft-knee cross-bleed attenuation
      for (let k = 0; k < nBins; k++) {
        let totalPow = 1e-12;
        for (let s = 0; s < 5; s++) {
          const r = reArr[s][k];
          const m = imArr[s][k];
          const p = r * r + m * m;
          powBin[s] = p;
          totalPow += p;
        }

        const mirror = fftSize - k;
        for (let s = 0; s < 5; s++) {
          const ratio = powBin[s] / totalPow;
          const th = stemThresh[s];
          if (ratio < th) {
            // Smooth attenuation towards 0.08 floor (never harsh zero-clipping artifacts)
            const norm = ratio / th;
            const gain = 0.08 + 0.92 * Math.pow(norm, exponent);
            reArr[s][k] *= gain;
            imArr[s][k] *= gain;
            if (k > 0 && k < nBins - 1) {
              reArr[s][mirror] *= gain;
              imArr[s][mirror] *= gain;
            }
          }
        }
      }

      // Overlap-add IFFT
      for (let i = 0; i < fftSize; i++) {
        const idx = start + i;
        if (idx >= 0 && idx < n) {
          winNorm[idx] += hann[i] * hann[i];
        }
      }

      for (let s = 0; s < 5; s++) {
        fft(reArr[s], imArr[s], true);
        const dst = dstArrs[s];
        const re = reArr[s];
        for (let i = 0; i < fftSize; i++) {
          const idx = start + i;
          if (idx >= 0 && idx < n) {
            dst[idx] += re[i] * hann[i];
          }
        }
      }

      if (f % 260 === 0 && onProgress) {
        await new Promise((r) => setTimeout(r, 0));
      }
    }

    for (let i = 0; i < n; i++) {
      const invW = winNorm[i] > 1e-8 ? 1 / winNorm[i] : 0;
      for (let s = 0; s < 5; s++) {
        dstArrs[s][i] *= invW;
      }
    }

    for (let s = 0; s < 5; s++) {
      stems[stemKeys[s]][ch] = dstArrs[s];
    }
  }

  return stems;
}

/**
 * Phase-Aligned Complex STFT Multi-Model Fusion (BS-RoFormer-SW 6s x HT-Demucs 6s Ensemble).
 *
 * Blends two independent neural separation models in the frequency domain per stem:
 *  - Uses benchmark-optimal + pre-analysis-tuned weights per stem
 *  - Prevents phase-cancellation comb-filtering by aligning phase to the dominant model
 *    when complex vectors oppose by >90 degrees!
 */
export async function fuseStemsInSTFT(stemsA, stemsB, weightsA, onProgress = null) {
  const stemKeys = ['vocals', 'guitar', 'bass', 'drums', 'other'];
  const n = stemsA.vocals[0].length;
  const fftSize = 2048;
  const hop = 512;
  const pad = fftSize >> 1;
  const nBins = (fftSize >> 1) + 1;
  const hann = createHannWindow(fftSize);
  const nFrames = Math.max(1, Math.ceil((n + 2 * pad - fftSize) / hop) + 1);

  const reA = new Float32Array(fftSize);
  const imA = new Float32Array(fftSize);
  const reB = new Float32Array(fftSize);
  const imB = new Float32Array(fftSize);
  const reOut = new Float32Array(fftSize);
  const imOut = new Float32Array(fftSize);

  const fused = {};

  for (let sIdx = 0; sIdx < stemKeys.length; sIdx++) {
    const key = stemKeys[sIdx];
    const wA = weightsA[key] ?? 0.75;
    const wB = 1 - wA;
    const outChs = [new Float32Array(n), new Float32Array(n)];

    for (let ch = 0; ch < 2; ch++) {
      const a = stemsA[key][ch];
      const b = stemsB[key][ch];
      const dst = outChs[ch];
      const winNorm = new Float32Array(n);

      for (let f = 0; f < nFrames; f++) {
        const start = f * hop - pad;
        for (let i = 0; i < fftSize; i++) {
          const idx = start + i;
          const h = hann[i];
          reA[i] = idx >= 0 && idx < n ? a[idx] * h : 0;
          imA[i] = 0;
          reB[i] = idx >= 0 && idx < n ? b[idx] * h : 0;
          imB[i] = 0;
        }
        fft(reA, imA, false);
        fft(reB, imB, false);

        for (let k = 0; k < nBins; k++) {
          const aR = reA[k];
          const aI = imA[k];
          const bR = reB[k];
          const bI = imB[k];
          const dot = aR * bR + aI * bI;

          let oR, oI;
          if (dot >= 0) {
            // Coherent phase: complex weighted average (reduces uncorrelated artifacts/bleed!)
            oR = wA * aR + wB * bR;
            oI = wA * aI + wB * bI;
          } else {
            // Opposing phase (>90 deg): keep weighted magnitude with dominant model's phase
            // to prevent phase cancellation holes
            const magA = Math.hypot(aR, aI);
            const magB = Math.hypot(bR, bI);
            const targetMag = wA * magA + wB * magB;
            if (wA * magA >= wB * magB && magA > 1e-10) {
              const sc = targetMag / magA;
              oR = aR * sc;
              oI = aI * sc;
            } else if (magB > 1e-10) {
              const sc = targetMag / magB;
              oR = bR * sc;
              oI = bI * sc;
            } else {
              oR = 0;
              oI = 0;
            }
          }

          reOut[k] = oR;
          imOut[k] = oI;
          if (k > 0 && k < nBins - 1) {
            const mirror = fftSize - k;
            reOut[mirror] = oR;
            imOut[mirror] = -oI;
          }
        }

        fft(reOut, imOut, true);
        for (let i = 0; i < fftSize; i++) {
          const idx = start + i;
          if (idx >= 0 && idx < n) {
            const h = hann[i];
            winNorm[idx] += h * h;
            dst[idx] += reOut[i] * h;
          }
        }

        if (f % 320 === 0) {
          await new Promise((r) => setTimeout(r, 0));
        }
      }

      for (let i = 0; i < n; i++) {
        dst[i] *= winNorm[i] > 1e-8 ? 1 / winNorm[i] : 0;
      }
    }

    fused[key] = outChs;
    onProgress?.(sIdx + 1, stemKeys.length);
  }

  return fused;
}

/**
 * Compute per-stem energy share (%) and acoustic separation quality metrics for UI diagnostics.
 */
export function computeSeparationDiagnostics(stems, originalMix) {
  const stemKeys = ['vocals', 'guitar', 'bass', 'drums', 'other'];
  const n = originalMix[0].length;

  const rmsByStem = {};
  let totalEnergy = 1e-12;
  for (const k of stemKeys) {
    const [L, R] = stems[k];
    let e = 0;
    for (let i = 0; i < n; i++) {
      e += 0.5 * (L[i] * L[i] + R[i] * R[i]);
    }
    rmsByStem[k] = e;
    totalEnergy += e;
  }

  const shares = {};
  for (const k of stemKeys) {
    shares[k] = Math.round((rmsByStem[k] / totalEnergy) * 100);
  }

  // Pairwise average orthogonality (lower inter-stem correlation = cleaner separation!)
  let corrSum = 0;
  let pairCount = 0;
  for (let a = 0; a < stemKeys.length; a++) {
    for (let b = a + 1; b < stemKeys.length; b++) {
      const [La] = stems[stemKeys[a]];
      const [Lb] = stems[stemKeys[b]];
      let dot = 0;
      let ea = 1e-12;
      let eb = 1e-12;
      const step = Math.max(1, Math.floor(n / 60000));
      for (let i = 0; i < n; i += step) {
        dot += La[i] * Lb[i];
        ea += La[i] * La[i];
        eb += Lb[i] * Lb[i];
      }
      corrSum += Math.abs(dot / Math.sqrt(ea * eb));
      pairCount++;
    }
  }
  const avgCrossCorr = pairCount > 0 ? corrSum / pairCount : 0;
  const isolationScore = Math.max(0, Math.min(100, Math.round((1 - avgCrossCorr) * 100)));

  return { shares, isolationScore, avgCrossCorr: Number(avgCrossCorr.toFixed(3)) };
}

/**
 * Synthesize a rich, musical 14-second 5-instrument demo stereo AudioBuffer.
 */
export function generateDemoTrack(audioContext, durationSec = 14) {
  const sr = TARGET_SAMPLE_RATE;
  const n = Math.floor(durationSec * sr);
  const buffer = audioContext.createBuffer(2, n, sr);
  const L = buffer.getChannelData(0);
  const R = buffer.getChannelData(1);

  const bpm = 112;
  const beatSec = 60 / bpm;
  const sixteenth = beatSec / 4;

  const chords = [
    { bass: 110.0, guitar: [220.0, 261.63, 329.63, 392.0], pad: [440.0, 523.25, 659.25] },
    { bass: 87.31, guitar: [174.61, 220.0, 261.63, 329.63], pad: [349.23, 440.0, 523.25] },
    { bass: 130.81, guitar: [261.63, 329.63, 392.0, 493.88], pad: [523.25, 659.25, 783.99] },
    { bass: 98.0, guitar: [196.0, 246.94, 293.66, 329.63], pad: [392.0, 493.88, 659.25] },
  ];

  const vocalNotes = [
    523.25, 587.33, 659.25, 659.25, 587.33, 523.25, 440.0, 0,
    440.0, 523.25, 587.33, 523.25, 440.0, 392.0, 440.0, 0,
    523.25, 659.25, 783.99, 659.25, 587.33, 523.25, 587.33, 659.25,
    587.33, 523.25, 493.88, 440.0, 392.0, 440.0, 0, 0,
  ];

  let seed = 1234567;
  const rand = () => {
    seed = (seed * 16807) % 2147483647;
    return seed / 1073741823.5 - 1;
  };

  for (let i = 0; i < n; i++) {
    const t = i / sr;
    const beatPos = t / beatSec;
    const barIdx = Math.floor(beatPos / 4) % chords.length;
    const chord = chords[barIdx];
    const step16 = Math.floor(t / sixteenth);
    const local16 = t - step16 * sixteenth;
    const stepInBar = step16 % 16;

    let l = 0;
    let r = 0;

    // 1. DRUMS
    let drumL = 0;
    let drumR = 0;
    if (stepInBar === 0 || stepInBar === 6 || stepInBar === 8 || stepInBar === 10) {
      const env = Math.exp(-local16 * 22);
      const pitch = 48 + 115 * Math.exp(-local16 * 36);
      const kick = Math.sin(2 * Math.PI * pitch * local16) * env * 0.42;
      drumL += kick;
      drumR += kick;
    }
    if (stepInBar === 4 || stepInBar === 12) {
      const toneEnv = Math.exp(-local16 * 28);
      const noiseEnv = Math.exp(-local16 * 18);
      const snare =
        Math.sin(2 * Math.PI * 195 * local16) * toneEnv * 0.16 +
        rand() * noiseEnv * 0.22;
      drumL += snare * 0.95;
      drumR += snare * 1.05;
    }
    if (stepInBar % 2 === 0) {
      const hatEnv = Math.exp(-local16 * 55);
      const hat = rand() * hatEnv * (stepInBar % 4 === 2 ? 0.12 : 0.06);
      drumL += hat * 0.7;
      drumR += hat * 1.2;
    }
    l += drumL;
    r += drumR;

    // 2. BASS
    const bassBeat = beatPos % 1;
    const bassT = bassBeat * beatSec;
    const bassEnv = Math.min(1, bassT * 90) * Math.exp(-bassT * 3.8);
    const bf = chord.bass;
    const bass =
      (Math.sin(2 * Math.PI * bf * t) * 0.8 + Math.sin(2 * Math.PI * bf * 2 * t) * 0.25) *
      bassEnv *
      0.32;
    l += bass;
    r += bass;

    // 3. GUITAR
    const gStep = step16 % 4;
    const gFreq = chord.guitar[gStep];
    const gEnv = Math.min(1, local16 * 180) * Math.exp(-local16 * 6.5);
    const guitar =
      (Math.sin(2 * Math.PI * gFreq * t) * 0.55 +
        Math.sin(2 * Math.PI * gFreq * 2 * t) * 0.3 +
        Math.sin(2 * Math.PI * gFreq * 3 * t) * 0.16 +
        Math.sin(2 * Math.PI * gFreq * 4 * t) * 0.08) *
      gEnv *
      0.22;
    l += guitar * 1.25;
    r += guitar * 0.45;

    // 4. VOCALS
    const eighthIdx = Math.floor(beatPos * 2) % vocalNotes.length;
    const vFreq = vocalNotes[eighthIdx];
    if (vFreq > 0 && t > 0.5) {
      const local8 = (beatPos * 2 - Math.floor(beatPos * 2)) * (beatSec * 0.5);
      const vEnv = Math.min(1, local8 * 35) * Math.exp(-local8 * 2.2);
      const vib = 1 + 0.006 * Math.sin(2 * Math.PI * 5.6 * t);
      const f = vFreq * vib;
      const vocal =
        (Math.sin(2 * Math.PI * f * t) * 0.5 +
          Math.sin(2 * Math.PI * f * 2 * t) * 0.35 +
          Math.sin(2 * Math.PI * f * 3 * t) * 0.22 +
          Math.sin(2 * Math.PI * f * 4 * t) * 0.1) *
        vEnv *
        0.24;
      l += vocal;
      r += vocal;
    }

    // 5. OTHER
    const barLocalT = (beatPos % 4) * beatSec;
    const padEnv = Math.min(1, barLocalT * 4) * Math.exp(-barLocalT * 0.55);
    let padL = 0;
    let padR = 0;
    for (let p = 0; p < chord.pad.length; p++) {
      const pf = chord.pad[p];
      padL += Math.sin(2 * Math.PI * (pf * 0.999) * t) * 0.055;
      padR += Math.sin(2 * Math.PI * (pf * 1.001) * t) * 0.075;
    }
    l += padL * padEnv;
    r += padR * padEnv;

    let edge = 1;
    if (i < sr * 0.05) edge = i / (sr * 0.05);
    if (i > n - sr * 0.4) edge = Math.max(0, (n - i) / (sr * 0.4));

    L[i] = Math.tanh(l * edge * 0.95);
    R[i] = Math.tanh(r * edge * 0.95);
  }

  return buffer;
}
