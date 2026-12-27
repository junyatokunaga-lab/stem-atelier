/**
 * Pre-Analysis-Guided High-Speed Local DSP 5-Stem Separator
 *
 * Works 100% offline/instantly (no model download required) using:
 *  1. Pre-analysis-driven conditioning (DC removal, sub-sonic cleanup, LUFS calibration)
 *  2. Stereo STFT with 75% COLA Hann overlap (N=2048, Hop=512)
 *  3. Harmonic-Percussive Source Separation (HPSS) via median filtering along
 *     time (harmonic) and frequency (percussive) axes
 *  4. Stereo Mid/Side & Inter-channel Phase/Azimuth Coherence decomposition:
 *     - Drums: percussive transient mask + low-end kick impulse + high-end cymbal transients
 *     - Bass: harmonic low-frequency (<240 Hz, adaptive from pre-analysis) center-focused mask
 *     - Vocals: center-panned harmonic mid-presence (200 Hz–5.5 kHz) with high L/R phase coherence
 *     - Guitar: off-center/wide harmonic mid-range + plucked transient-harmonic mid body (160 Hz–5 kHz)
 *     - Other: soft Wiener complement (exact energy conservation: sum of all 5 == original mix!)
 */

import {
  TARGET_SAMPLE_RATE,
  fft,
  createHannWindow,
  quickMedian,
  applyPostRefinement,
} from './dsp-utils.js';
import { applyPreConditioning } from './audio-analyzer.js';

function yieldToUI() {
  return new Promise((resolve) => setTimeout(resolve, 0));
}

function smoothStep(edge0, edge1, x) {
  const t = Math.max(0, Math.min(1, (x - edge0) / (edge1 - edge0)));
  return t * t * (3 - 2 * t);
}

function bandWindow(freq, low0, low1, high0, high1) {
  return smoothStep(low0, low1, freq) * (1 - smoothStep(high0, high1, freq));
}

/**
 * Separate stereo 44.1 kHz audio into 5 stems via Pre-Analysis-Guided STFT-HPSS + Stereo Wiener Masking.
 */
export async function separateWithLocalDSP(audioData, analysis, options = {}) {
  const { onProgress, signal } = options;
  const t0 = performance.now();

  onProgress?.({
    phase: 'pre',
    percent: 4,
    message: '事前解析プロファイルから帯域・定位マスクを最適化中...',
  });
  await yieldToUI();

  const conditioned = applyPreConditioning(audioData.left, audioData.right, analysis);
  const L = conditioned.left;
  const R = conditioned.right;
  const n = L.length;
  const sr = TARGET_SAMPLE_RATE;

  const fftSize = 2048;
  const hop = 512; // 75% overlap (exact COLA: sum of Hann^2 == 1.5 everywhere)
  const pad = fftSize / 2; // 1024 samples padding on both ends for edge-free COLA
  const nBins = fftSize / 2 + 1;
  const binHz = sr / fftSize;
  const hann = createHannWindow(fftSize);

  const nFrames = Math.max(1, Math.ceil((n + 2 * pad - fftSize) / hop) + 1);

  // Store STFT complex spectra for L and R
  const stftLRe = new Float32Array(nFrames * nBins);
  const stftLIm = new Float32Array(nFrames * nBins);
  const stftRRe = new Float32Array(nFrames * nBins);
  const stftRIm = new Float32Array(nFrames * nBins);
  const monoMag = new Float32Array(nFrames * nBins);

  const re = new Float32Array(fftSize);
  const im = new Float32Array(fftSize);

  // 1. Forward STFT (centered with pad so edges have full COLA overlap)
  for (let f = 0; f < nFrames; f++) {
    if (signal?.aborted) throw new DOMException('処理がキャンセルされました', 'AbortError');
    const start = f * hop - pad;
    const base = f * nBins;

    // Left channel
    for (let i = 0; i < fftSize; i++) {
      const idx = start + i;
      re[i] = idx >= 0 && idx < n ? L[idx] * hann[i] : 0;
      im[i] = 0;
    }
    fft(re, im, false);
    for (let k = 0; k < nBins; k++) {
      stftLRe[base + k] = re[k];
      stftLIm[base + k] = im[k];
    }

    // Right channel
    for (let i = 0; i < fftSize; i++) {
      const idx = start + i;
      re[i] = idx >= 0 && idx < n ? R[idx] * hann[i] : 0;
      im[i] = 0;
    }
    fft(re, im, false);
    for (let k = 0; k < nBins; k++) {
      stftRRe[base + k] = re[k];
      stftRIm[base + k] = im[k];
      const mRe = 0.5 * (stftLRe[base + k] + re[k]);
      const mIm = 0.5 * (stftLIm[base + k] + im[k]);
      monoMag[base + k] = Math.hypot(mRe, mIm);
    }

    if (f % 180 === 0) {
      onProgress?.({
        phase: 'infer',
        percent: 5 + Math.round((f / nFrames) * 28),
        message: `STFT時間周波数解析中... (${Math.round((f / nFrames) * 100)}%)`,
      });
      await yieldToUI();
    }
  }

  // 2. Adaptive HPSS (Harmonic vs Percussive median filtering)
  // Adapt filter lengths from pre-analysis transient density
  const timeRadius = analysis.transientDensity > 0.5 ? 5 : 7;
  const freqRadius = 6;
  const hMag = new Float32Array(nFrames * nBins);
  const pMag = new Float32Array(nFrames * nBins);
  const tmpBuf = new Float32Array(Math.max(timeRadius * 2 + 1, freqRadius * 2 + 1));

  for (let f = 0; f < nFrames; f++) {
    if (signal?.aborted) throw new DOMException('処理がキャンセルされました', 'AbortError');
    const base = f * nBins;
    const fMin = Math.max(0, f - timeRadius);
    const fMax = Math.min(nFrames - 1, f + timeRadius);

    for (let k = 0; k < nBins; k++) {
      // Horizontal (time) median -> Harmonic
      let cntT = 0;
      for (let ff = fMin; ff <= fMax; ff++) {
        tmpBuf[cntT++] = monoMag[ff * nBins + k];
      }
      hMag[base + k] = quickMedian(tmpBuf, cntT);

      // Vertical (frequency) median -> Percussive
      const kMin = Math.max(0, k - freqRadius);
      const kMax = Math.min(nBins - 1, k + freqRadius);
      let cntF = 0;
      for (let kk = kMin; kk <= kMax; kk++) {
        tmpBuf[cntF++] = monoMag[base + kk];
      }
      pMag[base + k] = quickMedian(tmpBuf, cntF);
    }

    if (f % 120 === 0) {
      onProgress?.({
        phase: 'infer',
        percent: 34 + Math.round((f / nFrames) * 32),
        message: `ハーモニック・パーカッシブ分離 (HPSS) 解析中... (${Math.round((f / nFrames) * 100)}%)`,
      });
      await yieldToUI();
    }
  }

  // 3. Pre-analysis-adapted crossover & stereo azimuth weights
  const bassTopHz = analysis.bands.sub + analysis.bands.bass > 32 ? 255 : 225;
  const stereoFactor = analysis.isEffectivelyMono ? 0.25 : 1.0;

  // Output buffers for 5 stems
  const stemNames = ['vocals', 'guitar', 'bass', 'drums', 'other'];
  const outL = Object.fromEntries(stemNames.map((s) => [s, new Float32Array(n)]));
  const outR = Object.fromEntries(stemNames.map((s) => [s, new Float32Array(n)]));
  const winNorm = new Float32Array(n);

  const sReL = Array.from({ length: 5 }, () => new Float32Array(fftSize));
  const sImL = Array.from({ length: 5 }, () => new Float32Array(fftSize));
  const sReR = Array.from({ length: 5 }, () => new Float32Array(fftSize));
  const sImR = Array.from({ length: 5 }, () => new Float32Array(fftSize));

  // Precompute frequency band profiles per bin
  const bassBand = new Float32Array(nBins);
  const vocalBand = new Float32Array(nBins);
  const guitarBand = new Float32Array(nBins);
  const cymbalBand = new Float32Array(nBins);
  const kickBand = new Float32Array(nBins);

  for (let k = 0; k < nBins; k++) {
    const freq = k * binHz;
    bassBand[k] = bandWindow(freq, 22, 42, bassTopHz - 40, bassTopHz + 65);
    vocalBand[k] = bandWindow(freq, 175, 310, 3800, 6800);
    guitarBand[k] = bandWindow(freq, 130, 240, 2900, 5600);
    cymbalBand[k] = smoothStep(4800, 7500, freq);
    kickBand[k] = bandWindow(freq, 30, 55, 115, 195);
  }

  // 4. Soft Wiener 5-stem masking & Inverse STFT overlap-add
  for (let f = 0; f < nFrames; f++) {
    if (signal?.aborted) throw new DOMException('処理がキャンセルされました', 'AbortError');
    const base = f * nBins;

    for (let s = 0; s < 5; s++) {
      sReL[s].fill(0);
      sImL[s].fill(0);
      sReR[s].fill(0);
      sImR[s].fill(0);
    }

    for (let k = 0; k < nBins; k++) {
      const lRe = stftLRe[base + k];
      const lIm = stftLIm[base + k];
      const rRe = stftRRe[base + k];
      const rIm = stftRIm[base + k];

      // Sharper harmonic/percussive margin separation (power-2 Wiener)
      const h2 = hMag[base + k] * hMag[base + k];
      const p2 = pMag[base + k] * pMag[base + k];
      const h4 = h2 * h2;
      const p4 = p2 * p2;
      const hpSum = h4 + p4 + 1e-18;
      const harmRatio = h4 / hpSum;
      const percRatio = p4 / hpSum;

      // Stereo center coherence vs side width (with inter-channel cosine similarity)
      const mRe = 0.5 * (lRe + rRe);
      const mIm = 0.5 * (lIm + rIm);
      const sideRe = 0.5 * (lRe - rRe);
      const sideIm = 0.5 * (lIm - rIm);
      const midPow = mRe * mRe + mIm * mIm;
      const sidePow = sideRe * sideRe + sideIm * sideIm;
      const msTotal = midPow + sidePow + 1e-12;

      const centerCoherence = Math.pow(midPow / msTotal, 2.2);
      const sidePresence = Math.pow(sidePow / msTotal, 1.35);

      // Sharp power-Wiener affinity scores for cleaner local DSP isolation
      // 0: Vocals (Harmonic + tightly center-panned + vocal formant presence)
      const rawVocals =
        harmRatio *
        vocalBand[k] *
        (stereoFactor > 0.5 ? Math.pow(centerCoherence, 2.1) * 1.9 : 0.72);

      // 1: Guitar (Harmonic + off-center stereo azimuth + plucked mid-high harmonics)
      const pluckBoost = 0.6 + 0.65 * (1 - Math.abs(harmRatio - 0.62));
      const rawGuitar =
        guitarBand[k] *
        pluckBoost *
        (stereoFactor > 0.5 ? (0.14 + 2.25 * sidePresence) : 0.52) *
        (0.35 + 0.65 * harmRatio);

      // 2: Bass (Harmonic + low-end band + center focus)
      const rawBass =
        bassBand[k] *
        (0.18 + 1.15 * harmRatio) *
        (0.55 + 0.45 * centerCoherence) *
        1.75;

      // 3: Drums (Percussive transients across full spectrum + kick/snare/cymbal emphasis)
      const rawDrums =
        percRatio * (1.4 + 0.9 * kickBand[k] + 0.85 * cymbalBand[k]) +
        Math.pow(percRatio, 2.0) * 0.85;

      // 4: Other (Pads, piano, synths, ambient stereo harmonics)
      const rawOther =
        harmRatio * (0.15 + 0.6 * sidePresence) * (1 - 0.7 * bassBand[k]) * (1 - 0.35 * centerCoherence) +
        0.09 * (1 - vocalBand[k]) * (1 - bassBand[k]) +
        0.14 * cymbalBand[k] * harmRatio;

      // Power-sharpened energy-conserving Wiener masks (sum == 1.0!)
      const pExp = 1.65;
      const wVocals = Math.pow(rawVocals + 1e-6, pExp);
      const wGuitar = Math.pow(rawGuitar + 1e-6, pExp);
      const wBass = Math.pow(rawBass + 1e-6, pExp);
      const wDrums = Math.pow(rawDrums + 1e-6, pExp);
      const wOther = Math.pow(rawOther + 1e-6, pExp);

      const invSum = 1 / (wVocals + wGuitar + wBass + wDrums + wOther);
      const masks = [
        wVocals * invSum,
        wGuitar * invSum,
        wBass * invSum,
        wDrums * invSum,
        wOther * invSum,
      ];

      for (let s = 0; s < 5; s++) {
        const m = masks[s];
        sReL[s][k] = lRe * m;
        sImL[s][k] = lIm * m;
        sReR[s][k] = rRe * m;
        sImR[s][k] = rIm * m;
        if (k > 0 && k < nBins - 1) {
          const conjIdx = fftSize - k;
          sReL[s][conjIdx] = sReL[s][k];
          sImL[s][conjIdx] = -sImL[s][k];
          sReR[s][conjIdx] = sReR[s][k];
          sImR[s][conjIdx] = -sImR[s][k];
        }
      }
    }

    // IFFT & overlap-add (centered with pad so winNorm == 1.5 everywhere in [0, n))
    const start = f * hop - pad;
    for (let i = 0; i < fftSize; i++) {
      const idx = start + i;
      if (idx >= 0 && idx < n) {
        winNorm[idx] += hann[i] * hann[i];
      }
    }

    for (let s = 0; s < 5; s++) {
      fft(sReL[s], sImL[s], true);
      fft(sReR[s], sImR[s], true);
      const dstL = outL[stemNames[s]];
      const dstR = outR[stemNames[s]];
      for (let i = 0; i < fftSize; i++) {
        const idx = start + i;
        if (idx >= 0 && idx < n) {
          const w = hann[i];
          dstL[idx] += sReL[s][i] * w;
          dstR[idx] += sReR[s][i] * w;
        }
      }
    }

    if (f % 150 === 0) {
      onProgress?.({
        phase: 'infer',
        percent: 66 + Math.round((f / nFrames) * 30),
        message: `5パート適応ウィーナー分離 & 再合成中... (${Math.round((f / nFrames) * 100)}%)`,
      });
      await yieldToUI();
    }
  }

  // Normalize synthesis window & restore original gain
  const invGain = conditioned.inverseGain;
  for (let i = 0; i < n; i++) {
    const scale = (winNorm[i] > 1e-8 ? 1 / winNorm[i] : 0) * invGain;
    for (let s = 0; s < 5; s++) {
      const key = stemNames[s];
      outL[key][i] *= scale;
      outR[key][i] *= scale;
    }
  }

  const stems = {};
  for (const key of stemNames) {
    stems[key] = [outL[key], outR[key]];
  }

  onProgress?.({
    phase: 'post',
    percent: 96,
    message: 'ゼロ位相帯域整理 & STFTクロスブリード抑制を適用中...',
  });
  await yieldToUI();
  await applyPostRefinement(stems, [audioData.left, audioData.right], analysis.plan, onProgress);

  onProgress?.({
    phase: 'done',
    percent: 100,
    message: '高速ローカルDSP 5パート分離が完了しました',
  });

  return {
    stems,
    backend: 'Pre-Analysis Adaptive DSP (HPSS + Power-Wiener)',
    elapsedSec: Number(((performance.now() - t0) / 1000).toFixed(2)),
  };
}
