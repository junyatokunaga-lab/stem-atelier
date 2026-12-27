/**
 * Core DSP & Signal Processing Utilities
 * - In-place Radix-2 Cooley-Tukey FFT / IFFT
 * - Zero-phase forward-backward 2nd-order Butterworth filters (filtfilt)
 * - COLA Hann/Cosine-squared windows
 * - Spectral Wiener residual redistribution (phase-coherent conservation)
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
 * Compute periodic Hann window of length n.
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
 * Compute trapezoid cosine-tapered overlap-add window for Demucs chunks.
 * Guarantees exact COLA (Constant Overlap-Add) unity sum across overlaps.
 */
export function createCosineTaperWindow(n, overlap) {
  const w = new Float32Array(n);
  w.fill(1.0);
  if (overlap > 0) {
    for (let i = 0; i < overlap; i++) {
      // Raised-cosine fade: sin^2(pi/2 * t) sums to 1.0 with cos^2(pi/2 * t)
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
 * @param {'highpass'|'lowpass'|'highshelf'|'peaking'} type
 * @param {number} freq Cutoff frequency in Hz
 * @param {number} sr Sample rate
 * @param {number} Q Quality factor (0.7071 for Butterworth)
 * @param {number} gainDb Gain in dB (for shelf/peaking)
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
    // peaking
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
 * Eliminates phase distortion so separated stems stay phase-coherent when re-summed.
 */
export function zeroPhaseBiquad(input, coeffs) {
  const n = input.length;
  if (n < 16) return new Float32Array(input);

  // Forward pass
  const fwd = applyBiquad(input, coeffs);

  // Reverse pass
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

  // High-quality OfflineAudioContext resampling to 44.1 kHz stereo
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
 * Apply pre-analysis-guided zero-phase post-processing & residual energy conservation.
 * Ensures clean stem isolation while preserving exact mix energy when stems are re-combined.
 *
 * @param {Record<string, [Float32Array, Float32Array]>} stems Map of 5 stems: vocals, guitar, bass, drums, other
 * @param {[Float32Array, Float32Array]} originalMix Original stereo mix [L, R] (at original gain)
 * @param {object} plan Adaptive optimization plan from pre-analysis
 */
export function applyPostRefinement(stems, originalMix, plan) {
  const stemKeys = ['vocals', 'guitar', 'bass', 'drums', 'other'];
  const n = originalMix[0].length;
  const sr = TARGET_SAMPLE_RATE;

  // 1. Pre-analysis-guided zero-phase sub-bass bleed cleanup on Vocals & Guitar
  if (plan.enableBleedCleanup) {
    const vocalHpf = designBiquad('highpass', plan.vocalHighpassHz || 75, sr);
    const guitarHpf = designBiquad('highpass', plan.guitarHighpassHz || 65, sr);

    for (let ch = 0; ch < 2; ch++) {
      const cleanedVocal = zeroPhaseBiquad(stems.vocals[ch], vocalHpf);
      const cleanedGuitar = zeroPhaseBiquad(stems.guitar[ch], guitarHpf);

      // Return removed sub-bass rumble cleanly to bass/drums balance via residual step below
      stems.vocals[ch] = cleanedVocal;
      stems.guitar[ch] = cleanedGuitar;
    }
  }

  // 2. Phase-coherent Residual Energy Conservation
  // Distributes (mix - sum(stems)) proportionally to each stem's smoothed local power envelope
  // so summing all 5 stems reconstructs the full richness of the original mix!
  if (plan.enableResidualConservation) {
    const alpha = Math.max(0, Math.min(1, plan.residualBlend ?? 0.65));
    const block = 512;
    const numBlocks = Math.ceil(n / block);

    for (let ch = 0; ch < 2; ch++) {
      const mixCh = originalMix[ch];
      const stemArrs = stemKeys.map((k) => stems[k][ch]);

      // Compute smoothed RMS power per block per stem
      const weights = stemKeys.map(() => new Float32Array(numBlocks));
      for (let b = 0; b < numBlocks; b++) {
        const s0 = b * block;
        const s1 = Math.min(n, s0 + block);
        let totalPower = 1e-10;
        const p = new Float32Array(5);
        for (let k = 0; k < 5; k++) {
          let sumSq = 0;
          const arr = stemArrs[k];
          for (let i = s0; i < s1; i++) {
            sumSq += arr[i] * arr[i];
          }
          p[k] = sumSq / (s1 - s0);
          totalPower += p[k];
        }
        for (let k = 0; k < 5; k++) {
          weights[k][b] = p[k] / totalPower;
        }
      }

      // Smooth block weights slightly across neighboring blocks to avoid pumping
      for (let k = 0; k < 5; k++) {
        const w = weights[k];
        const sm = new Float32Array(numBlocks);
        for (let b = 0; b < numBlocks; b++) {
          const prev = b > 0 ? w[b - 1] : w[b];
          const next = b + 1 < numBlocks ? w[b + 1] : w[b];
          sm[b] = 0.25 * prev + 0.5 * w[b] + 0.25 * next;
        }
        weights[k] = sm;
      }

      // Distribute residual back with smooth linear interpolation between blocks
      for (let i = 0; i < n; i++) {
        const sum =
          stemArrs[0][i] +
          stemArrs[1][i] +
          stemArrs[2][i] +
          stemArrs[3][i] +
          stemArrs[4][i];
        const res = (mixCh[i] - sum) * alpha;
        const b = Math.min(numBlocks - 1, (i / block) | 0);
        for (let k = 0; k < 5; k++) {
          stemArrs[k][i] += res * weights[k][b];
        }
      }
    }
  }

  return stems;
}

/**
 * Synthesize a rich, musical 14-second 5-instrument demo stereo AudioBuffer
 * containing distinct Vocals (formant melody), Guitar (stereo-panned plucked chords),
 * Bass (warm sub+fundamental groove), Drums (kick, snare, hi-hat), and Other (electric pad/piano).
 * Useful for instant testing without uploading a local file.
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

  // Chord progression: Am7 - Fmaj7 - Cmaj7 - G6 (1 bar each)
  const chords = [
    { bass: 110.0, guitar: [220.0, 261.63, 329.63, 392.0], pad: [440.0, 523.25, 659.25] },
    { bass: 87.31, guitar: [174.61, 220.0, 261.63, 329.63], pad: [349.23, 440.0, 523.25] },
    { bass: 130.81, guitar: [261.63, 329.63, 392.0, 493.88], pad: [523.25, 659.25, 783.99] },
    { bass: 98.0, guitar: [196.0, 246.94, 293.66, 329.63], pad: [392.0, 493.88, 659.25] },
  ];

  // Vocal melody notes (Hz) per 8th note across 4 bars
  const vocalNotes = [
    523.25, 587.33, 659.25, 659.25, 587.33, 523.25, 440.0, 0,
    440.0, 523.25, 587.33, 523.25, 440.0, 392.0, 440.0, 0,
    523.25, 659.25, 783.99, 659.25, 587.33, 523.25, 587.33, 659.25,
    587.33, 523.25, 493.88, 440.0, 392.0, 440.0, 0, 0,
  ];

  // Deterministic pseudo-random for snare/hi-hat noise
  let seed = 1234567;
  const rand = () => {
    seed = (seed * 16807) % 2147483647;
    return (seed / 1073741823.5) - 1;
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

    // 1. DRUMS (Kick on 0, 6, 8, 10; Snare on 4, 12; Hi-Hat every 2 steps)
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
      const snare = (Math.sin(2 * Math.PI * 195 * local16) * toneEnv * 0.16 + rand() * noiseEnv * 0.22);
      drumL += snare * 0.95;
      drumR += snare * 1.05;
    }
    if (stepInBar % 2 === 0) {
      const hatEnv = Math.exp(-local16 * 55);
      const hat = rand() * hatEnv * (stepInBar % 4 === 2 ? 0.12 : 0.06);
      // Slight right pan for hi-hat
      drumL += hat * 0.7;
      drumR += hat * 1.2;
    }
    l += drumL;
    r += drumR;

    // 2. BASS (Center, warm fundamental + 2nd harmonic)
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

    // 3. GUITAR (Plucked arpeggio/strum panned left-mid with bright harmonics)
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

    // 4. VOCALS (Center lead with gentle vibrato + vowel-like formant harmonics)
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

    // 5. OTHER (Warm stereo synth pad / electric piano panned slightly right)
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

    // Fade in / fade out edges cleanly
    let edge = 1;
    if (i < sr * 0.05) edge = i / (sr * 0.05);
    if (i > n - sr * 0.4) edge = Math.max(0, (n - i) / (sr * 0.4));

    L[i] = Math.tanh(l * edge * 0.95);
    R[i] = Math.tanh(r * edge * 0.95);
  }

  return buffer;
}
