/**
 * Acoustic Pre-Analysis & Adaptive Optimization Planner
 *
 * Performs deep pre-separation analysis on decoded audio to maximize
 * stem separation accuracy:
 *  1. Sample rate, channel topology, mono/stereo & phase-correlation check
 *  2. DC offset & sub-sonic (<20 Hz) rumble detection
 *  3. ITU-R BS.1770-4 K-weighted Integrated LUFS, RMS, True Peak & Crest Factor
 *  4. Clipping ratio & headroom diagnostic
 *  5. Leading / trailing silence detection (active region bounding)
 *  6. Multi-frame STFT spectral analysis:
 *     - 5-band frequency distribution (Sub / Bass / Low-Mid / Presence / Air)
 *     - Spectral Centroid, Spectral Flatness, Harmonic-to-Percussive Ratio (HPR)
 *     - Spectral Flux onset envelope & Autocorrelation BPM estimator
 *  7. Adaptive Optimization Plan generator:
 *     - Exact pre-gain calibration to HT-Demucs optimal training window (-14 LUFS)
 *     - Adaptive COLA overlap ratio (25% / 37.5% / 50%)
 *     - Equivariant Time-Shift TTA passes (1x / 2x / 3x)
 *     - Zero-phase sub-bass bleed cleanup cutoffs
 *     - Phase-coherent residual energy conservation strength
 */

import {
  TARGET_SAMPLE_RATE,
  fft,
  createHannWindow,
  designBiquad,
  applyBiquad,
  zeroPhaseBiquad,
} from './dsp-utils.js';

/**
 * Compute approximate ITU-R BS.1770-4 K-weighted integrated loudness (LUFS).
 */
function computeIntegratedLUFS(left, right, sr) {
  // Stage 1: Pre-filter high-shelf (+4 dB above ~1500 Hz)
  const shelf = designBiquad('highshelf', 1500, sr, 0.7071, 4.0);
  // Stage 2: RLB high-pass (~38 Hz)
  const hpf = designBiquad('highpass', 38, sr, 0.5);

  const n = left.length;
  // Subsample stride for ultra-long tracks? No, biquad is O(N) and ~30ms for 4 min audio!
  const kL = applyBiquad(applyBiquad(left, shelf), hpf);
  const kR = applyBiquad(applyBiquad(right, shelf), hpf);

  // 400ms gating blocks with 75% overlap (100ms step)
  const blockSamples = Math.round(sr * 0.4);
  const stepSamples = Math.round(sr * 0.1);
  if (n < blockSamples) {
    let meanSq = 0;
    for (let i = 0; i < n; i++) {
      meanSq += kL[i] * kL[i] + kR[i] * kR[i];
    }
    meanSq /= Math.max(1, n);
    return meanSq > 1e-12 ? -0.691 + 10 * Math.log10(meanSq) : -70;
  }

  const blockEnergies = [];
  for (let start = 0; start + blockSamples <= n; start += stepSamples) {
    let sumSq = 0;
    for (let i = start; i < start + blockSamples; i++) {
      sumSq += kL[i] * kL[i] + kR[i] * kR[i];
    }
    const meanSq = sumSq / blockSamples;
    const loudness = meanSq > 1e-12 ? -0.691 + 10 * Math.log10(meanSq) : -100;
    // Absolute gate: -70 LUFS
    if (loudness > -70) {
      blockEnergies.push(meanSq);
    }
  }

  if (blockEnergies.length === 0) return -70;

  // Relative gate: -10 dB below ungated average
  let avg1 = 0;
  for (let i = 0; i < blockEnergies.length; i++) avg1 += blockEnergies[i];
  avg1 /= blockEnergies.length;
  const relThreshold = avg1 * 0.1; // -10 dB

  let sum2 = 0;
  let count2 = 0;
  for (let i = 0; i < blockEnergies.length; i++) {
    if (blockEnergies[i] >= relThreshold) {
      sum2 += blockEnergies[i];
      count2++;
    }
  }

  const finalMeanSq = count2 > 0 ? sum2 / count2 : avg1;
  return finalMeanSq > 1e-12 ? -0.691 + 10 * Math.log10(finalMeanSq) : -70;
}

/**
 * Estimate BPM via onset spectral-flux autocorrelation (60–185 BPM).
 */
function estimateBPM(fluxEnvelope, hopSec) {
  const m = fluxEnvelope.length;
  if (m < 40) return null;

  // Mean-center and half-wave rectify
  let mean = 0;
  for (let i = 0; i < m; i++) mean += fluxEnvelope[i];
  mean /= m;

  const centered = new Float32Array(m);
  for (let i = 0; i < m; i++) {
    centered[i] = Math.max(0, fluxEnvelope[i] - mean);
  }

  const minLag = Math.max(2, Math.floor(60 / (185 * hopSec)));
  const maxLag = Math.min(m - 1, Math.ceil(60 / (62 * hopSec)));
  if (maxLag <= minLag) return null;

  let bestLag = -1;
  let bestScore = -1;

  for (let lag = minLag; lag <= maxLag; lag++) {
    let corr = 0;
    const len = m - lag;
    for (let i = 0; i < len; i++) {
      corr += centered[i] * centered[i + lag];
    }
    corr /= len;
    // Slight perceptual tempo prior peaking around 115 BPM
    const bpmCandidate = 60 / (lag * hopSec);
    const prior = 1 + 0.12 * Math.exp(-Math.pow((bpmCandidate - 116) / 38, 2));
    const score = corr * prior;
    if (score > bestScore) {
      bestScore = score;
      bestLag = lag;
    }
  }

  if (bestLag < 0 || bestScore <= 1e-9) return null;
  return Math.round(60 / (bestLag * hopSec));
}

/**
 * Run complete acoustic pre-analysis on 44.1 kHz stereo buffers.
 *
 * @param {object} audioData { left, right, sampleRate, originalSampleRate, originalChannels }
 * @param {string} precisionPreset 'balanced' | 'high' | 'extreme'
 * @returns {object} Detailed acoustic metrics + adaptive optimization plan
 */
export function analyzeAudio(audioData, precisionPreset = 'high') {
  const { left, right, sampleRate, originalSampleRate, originalChannels } = audioData;
  const n = left.length;
  const durationSec = n / sampleRate;

  // 1. Time-domain statistics: DC offset, Peak, True-Peak approx, RMS, Stereo Correlation, Clipping
  let sumL = 0;
  let sumR = 0;
  let sumSqL = 0;
  let sumSqR = 0;
  let sumLR = 0;
  let sumMidSq = 0;
  let sumSideSq = 0;
  let maxPeak = 0;
  let truePeak = 0;
  let clippedSamples = 0;

  for (let i = 0; i < n; i++) {
    const l = left[i];
    const r = right[i];
    sumL += l;
    sumR += r;
    sumSqL += l * l;
    sumSqR += r * r;
    sumLR += l * r;

    const mid = 0.5 * (l + r);
    const side = 0.5 * (l - r);
    sumMidSq += mid * mid;
    sumSideSq += side * side;

    const absL = Math.abs(l);
    const absR = Math.abs(r);
    if (absL > maxPeak) maxPeak = absL;
    if (absR > maxPeak) maxPeak = absR;
    if (absL >= 0.995 || absR >= 0.995) clippedSamples++;

    // Fast cubic inter-sample true-peak approximation near high peaks
    if (i > 1 && i < n - 2 && (absL > 0.7 || absR > 0.7)) {
      const interpL = Math.abs(-0.0625 * left[i - 1] + 0.5625 * l + 0.5625 * left[i + 1] - 0.0625 * left[i + 2]);
      const interpR = Math.abs(-0.0625 * right[i - 1] + 0.5625 * r + 0.5625 * right[i + 1] - 0.0625 * right[i + 2]);
      if (interpL > truePeak) truePeak = interpL;
      if (interpR > truePeak) truePeak = interpR;
    }
  }
  truePeak = Math.max(truePeak, maxPeak);

  const dcL = sumL / Math.max(1, n);
  const dcR = sumR / Math.max(1, n);
  const maxDcOffset = Math.max(Math.abs(dcL), Math.abs(dcR));

  const rms = Math.sqrt((sumSqL + sumSqR) / Math.max(1, 2 * n));
  const rmsDb = rms > 1e-8 ? 20 * Math.log10(rms) : -96;
  const peakDb = maxPeak > 1e-8 ? 20 * Math.log10(maxPeak) : -96;
  const truePeakDb = truePeak > 1e-8 ? 20 * Math.log10(truePeak) : -96;
  const crestFactorDb = Math.max(0, peakDb - rmsDb);
  const clippedRatio = clippedSamples / Math.max(1, n);

  // Stereo correlation & width
  const denom = Math.sqrt(sumSqL * sumSqR);
  const stereoCorrelation = denom > 1e-10 ? Math.max(-1, Math.min(1, sumLR / denom)) : 1;
  const totalMS = sumMidSq + sumSideSq + 1e-12;
  const sideEnergyRatio = sumSideSq / totalMS;
  const stereoWidthPct = Math.round(Math.min(100, Math.sqrt(sideEnergyRatio) * 145));
  const isEffectivelyMono = originalChannels === 1 || stereoCorrelation > 0.996;
  const hasPhaseIssue = stereoCorrelation < -0.25;

  // 2. Leading & trailing silence detection (-58 dBFS threshold, 50ms windows)
  const silWin = Math.round(sampleRate * 0.05);
  const silThreshSq = Math.pow(10, -58 / 10);
  let activeStartSample = 0;
  let activeEndSample = n;

  for (let i = 0; i < n; i += silWin) {
    let e = 0;
    const end = Math.min(n, i + silWin);
    for (let j = i; j < end; j++) {
      e += 0.5 * (left[j] * left[j] + right[j] * right[j]);
    }
    if (e / (end - i) > silThreshSq) {
      activeStartSample = Math.max(0, i - silWin);
      break;
    }
  }
  for (let i = n - silWin; i >= 0; i -= silWin) {
    let e = 0;
    const start = Math.max(0, i);
    const end = Math.min(n, start + silWin);
    for (let j = start; j < end; j++) {
      e += 0.5 * (left[j] * left[j] + right[j] * right[j]);
    }
    if (e / (end - start) > silThreshSq) {
      activeEndSample = Math.min(n, end + silWin);
      break;
    }
  }
  if (activeEndSample <= activeStartSample) {
    activeStartSample = 0;
    activeEndSample = n;
  }
  const leadingSilenceSec = activeStartSample / sampleRate;
  const trailingSilenceSec = (n - activeEndSample) / sampleRate;

  // 3. Integrated K-weighted LUFS
  const integratedLUFS = computeIntegratedLUFS(left, right, sampleRate);

  // 4. Multi-frame STFT Spectral & Transient Analysis
  const fftSize = 2048;
  const halfBins = fftSize / 2;
  const binHz = sampleRate / fftSize;
  const hann = createHannWindow(fftSize);

  // Analyze up to 600 evenly spaced frames across the active region (covers 100% of a 30s track, dense sampling on longer songs)
  const activeLen = activeEndSample - activeStartSample;
  const baseHop = 1024;
  const maxFrames = 650;
  const rawFrameCount = Math.max(1, Math.floor((activeLen - fftSize) / baseHop));
  const frameStride = Math.max(1, Math.floor(rawFrameCount / maxFrames));
  const actualHop = baseHop * frameStride;

  const re = new Float32Array(fftSize);
  const im = new Float32Array(fftSize);
  const prevMag = new Float32Array(halfBins);
  const fluxList = [];

  // 5-band accumulators: Sub(20-80), Bass(80-250), LowMid/Guitar(250-1200), Presence/Vocal(1200-4500), Air(4500-18000)
  let eSubSonic = 0;
  let eSub = 0;
  let eBass = 0;
  let eLowMid = 0;
  let ePresence = 0;
  let eAir = 0;
  let centroidNum = 0;
  let centroidDen = 0;
  let totalSpectralFlux = 0;
  let harmonicEnergy = 0;
  let percussiveEnergy = 0;
  let frameCount = 0;

  for (let pos = activeStartSample; pos + fftSize <= activeEndSample; pos += actualHop) {
    for (let i = 0; i < fftSize; i++) {
      re[i] = 0.5 * (left[pos + i] + right[pos + i]) * hann[i];
      im[i] = 0;
    }
    fft(re, im, false);

    let frameFlux = 0;
    let frameMagSum = 0;
    for (let k = 1; k < halfBins; k++) {
      const mag = Math.hypot(re[k], im[k]);
      const pow = mag * mag;
      const freq = k * binHz;

      if (freq < 22) eSubSonic += pow;
      else if (freq < 80) eSub += pow;
      else if (freq < 250) eBass += pow;
      else if (freq < 1200) eLowMid += pow;
      else if (freq < 4500) ePresence += pow;
      else if (freq < 18000) eAir += pow;

      centroidNum += freq * mag;
      centroidDen += mag;
      frameMagSum += mag;

      if (frameCount > 0) {
        const diff = mag - prevMag[k];
        if (diff > 0) frameFlux += diff;
      }
      prevMag[k] = mag;
    }

    if (frameCount > 0) {
      const normFlux = frameMagSum > 1e-6 ? frameFlux / frameMagSum : 0;
      fluxList.push(normFlux);
      totalSpectralFlux += normFlux;
      // High spectral flux frames indicate transients/percussion; steady frames indicate harmonics
      if (normFlux > 0.24) percussiveEnergy += frameMagSum;
      else harmonicEnergy += frameMagSum;
    }
    frameCount++;
  }

  const totalBandEnergy = eSub + eBass + eLowMid + ePresence + eAir + 1e-12;
  const subSonicRatio = eSubSonic / (totalBandEnergy + eSubSonic);
  const bands = {
    sub: Math.round((eSub / totalBandEnergy) * 100),
    bass: Math.round((eBass / totalBandEnergy) * 100),
    lowMid: Math.round((eLowMid / totalBandEnergy) * 100),
    presence: Math.round((ePresence / totalBandEnergy) * 100),
    air: Math.round((eAir / totalBandEnergy) * 100),
  };

  const spectralCentroidHz = centroidDen > 1e-8 ? Math.round(centroidNum / centroidDen) : 1200;
  const avgFlux = fluxList.length > 0 ? totalSpectralFlux / fluxList.length : 0.15;
  const transientDensity = Math.min(1, avgFlux / 0.38); // 0..1
  const harmonicRatio = harmonicEnergy / Math.max(1e-8, harmonicEnergy + percussiveEnergy);

  // Estimate BPM only when frameStride == 1 or small enough to keep ~20-45ms hop resolution
  let estimatedBpm = null;
  if (actualHop / sampleRate <= 0.05) {
    estimatedBpm = estimateBPM(fluxList, actualHop / sampleRate);
  } else {
    // Quick dedicated 30-second center slice at 1024-hop for accurate BPM on long songs
    const sliceCenter = Math.floor((activeStartSample + activeEndSample) / 2);
    const sliceLen = Math.min(activeLen, Math.round(sampleRate * 28));
    const sliceStart = Math.max(activeStartSample, sliceCenter - Math.floor(sliceLen / 2));
    const sliceEnd = Math.min(activeEndSample, sliceStart + sliceLen);
    const bpmFlux = [];
    const bpmPrev = new Float32Array(halfBins);
    let idx = 0;
    for (let pos = sliceStart; pos + fftSize <= sliceEnd; pos += baseHop) {
      for (let i = 0; i < fftSize; i++) {
        re[i] = 0.5 * (left[pos + i] + right[pos + i]) * hann[i];
        im[i] = 0;
      }
      fft(re, im, false);
      let fl = 0;
      for (let k = 2; k < halfBins; k++) {
        const m = Math.hypot(re[k], im[k]);
        if (idx > 0 && m > bpmPrev[k]) fl += m - bpmPrev[k];
        bpmPrev[k] = m;
      }
      if (idx > 0) bpmFlux.push(fl);
      idx++;
    }
    estimatedBpm = estimateBPM(bpmFlux, baseHop / sampleRate);
  }

  // Classify acoustic character
  const isDenseMidMix = bands.lowMid + bands.presence > 58;
  const isPercussiveHeavy = transientDensity > 0.52 || harmonicRatio < 0.55;
  const isLowLevelRecording = integratedLUFS < -18.5;
  const isHotMaster = integratedLUFS > -8.5 || clippedRatio > 0.001;

  // 5. Build Adaptive Optimization Plan (concrete parameters that directly control pre-conditioning & separation!)
  const plan = buildOptimizationPlan({
    durationSec,
    integratedLUFS,
    truePeakDb,
    maxDcOffset,
    subSonicRatio,
    isEffectivelyMono,
    hasPhaseIssue,
    isDenseMidMix,
    isPercussiveHeavy,
    isLowLevelRecording,
    isHotMaster,
    transientDensity,
    bands,
    leadingSilenceSec,
    trailingSilenceSec,
    precisionPreset,
  });

  return {
    durationSec,
    sampleRate,
    originalSampleRate,
    originalChannels,
    integratedLUFS: Number(integratedLUFS.toFixed(1)),
    rmsDb: Number(rmsDb.toFixed(1)),
    peakDb: Number(peakDb.toFixed(1)),
    truePeakDb: Number(truePeakDb.toFixed(1)),
    crestFactorDb: Number(crestFactorDb.toFixed(1)),
    clippedRatio,
    dcOffset: { left: dcL, right: dcR, max: maxDcOffset },
    subSonicRatio,
    stereoCorrelation: Number(stereoCorrelation.toFixed(3)),
    stereoWidthPct,
    isEffectivelyMono,
    hasPhaseIssue,
    leadingSilenceSec: Number(leadingSilenceSec.toFixed(2)),
    trailingSilenceSec: Number(trailingSilenceSec.toFixed(2)),
    activeStartSample,
    activeEndSample,
    spectralCentroidHz,
    transientDensity: Number(transientDensity.toFixed(2)),
    harmonicRatio: Number(harmonicRatio.toFixed(2)),
    estimatedBpm,
    bands,
    plan,
  };
}

/**
 * Derive concrete adaptive pre-conditioning & inference settings from acoustic analysis.
 */
export function buildOptimizationPlan(metrics) {
  const {
    integratedLUFS,
    truePeakDb,
    maxDcOffset,
    subSonicRatio,
    isEffectivelyMono,
    hasPhaseIssue,
    isDenseMidMix,
    isPercussiveHeavy,
    transientDensity,
    bands,
    precisionPreset = 'high',
  } = metrics;

  // Pre-separation Gain Calibration toward HT-Demucs optimal operating window (-14 LUFS, ceiling -1.5 dBTP)
  const targetLUFS = -14.0;
  let gainDb = targetLUFS - integratedLUFS;
  // Cap gain so true peak never exceeds -1.2 dBFS (prevents neural saturation / distortion)
  const maxSafeGainDb = -1.2 - truePeakDb;
  gainDb = Math.min(gainDb, maxSafeGainDb);
  gainDb = Math.max(-9.0, Math.min(14.0, gainDb));
  if (Math.abs(gainDb) < 0.6) gainDb = 0;
  const preGainLinear = Math.pow(10, gainDb / 20);

  const removeDcOffset = maxDcOffset > 0.0005;
  const applySubSonicHpf = subSonicRatio > 0.015;

  // Adaptive Overlap-Add ratio (higher overlap eliminates boundary phasing on dense / percussive mixes)
  let overlapRatio = 0.25;
  if (precisionPreset === 'extreme') {
    overlapRatio = 0.5;
  } else if (precisionPreset === 'high') {
    overlapRatio = isPercussiveHeavy || isDenseMidMix || transientDensity > 0.48 ? 0.5 : 0.375;
  } else {
    overlapRatio = isPercussiveHeavy ? 0.375 : 0.25;
  }

  // Equivariant Time-Shift TTA passes (proven Demucs --shifts accuracy booster)
  let shiftPasses = 1;
  if (precisionPreset === 'extreme') {
    shiftPasses = 3;
  } else if (precisionPreset === 'high') {
    shiftPasses = isDenseMidMix || isEffectivelyMono ? 2 : 1;
  } else {
    shiftPasses = 1;
  }

  // Adaptive zero-phase out-of-band bleed cleanup cutoffs
  const vocalHighpassHz = bands.sub + bands.bass > 32 ? 88 : 74;
  const guitarHighpassHz = bands.sub + bands.bass > 35 ? 74 : 62;
  const bassLowpassHz = bands.air > 12 ? 7200 : 5800;
  const enableBassLowpass = true;

  // Frequency-domain STFT soft-knee cross-bleed suppression strength (0..1)
  // Higher on dense mid-range mixes or extreme preset to eliminate ghost bleed without adding artifacts
  const spectralBleedSuppression =
    precisionPreset === 'extreme'
      ? 0.72
      : precisionPreset === 'high'
        ? isDenseMidMix ? 0.62 : 0.52
        : 0.35;

  // Human-readable Japanese diagnostic steps explaining WHY each optimization was chosen
  const steps = [];

  if (removeDcOffset) {
    steps.push({
      tag: 'DC補正',
      title: 'DCオフセット除去',
      detail: `直流バイアス (${(maxDcOffset * 100).toFixed(3)}%) を検出し、STFT低域歪みを防止`,
      active: true,
    });
  }

  if (applySubSonicHpf) {
    steps.push({
      tag: '超低域整理',
      title: '20Hz ゼロ位相サブソニックカット',
      detail: `可聴域外の超低域ノイズ (${(subSonicRatio * 100).toFixed(1)}%) を除去してベース判定精度を向上`,
      active: true,
    });
  }

  steps.push({
    tag: 'レベル最適化',
    title: gainDb === 0 ? '最適ラウドネス確認済' : `プリゲイン校正 (${gainDb > 0 ? '+' : ''}${gainDb.toFixed(1)} dB → 復元)`,
    detail:
      gainDb === 0
        ? `現在 ${integratedLUFS.toFixed(1)} LUFS でTransformerモデルの学習最適レンジ内`
        : `${integratedLUFS.toFixed(1)} LUFS を最適帯 (-14 LUFS / 上限 -1.2 dBTP) に正規化し、分離後に完全復元`,
    active: gainDb !== 0,
  });

  if (hasPhaseIssue) {
    steps.push({
      tag: '位相警告',
      title: '逆相成分を検出・補正監視',
      detail: `L/R相関係数 ${metrics.stereoCorrelation ?? '低'} のためセンター定位抽出を慎重に処理`,
      active: true,
    });
  }

  steps.push({
    tag: '窓オーバーラップ',
    title: `COLA コサイン重み ${Math.round(overlapRatio * 100)}% オーバーラップ`,
    detail:
      overlapRatio >= 0.5
        ? '高密度な中域・アタック成分を検出したため、チャンク境界アーティファクトを徹底排除'
        : '過渡応答特性に合わせてチャンク重複率を自動設定',
    active: true,
  });

  steps.push({
    tag: 'Shift-TTA',
    title: shiftPasses > 1 ? `時間不変シフトアンサンブル (${shiftPasses}パス平均)` : 'シングルパス推論 (高速)',
    detail:
      shiftPasses > 1
        ? `波形を微小時間シフトして${shiftPasses}回推論・位相整合平均し、ギター/ボーカル間の分離SDRを底上げ`
        : 'バランス重視の1パス推論（精度モード「極限」で最大3パスへ拡張可能）',
    active: shiftPasses > 1,
  });

  steps.push({
    tag: 'STFT被り抑制',
    title: `周波数領域クロスブリード抑制 (${Math.round(spectralBleedSuppression * 100)}%) & ゼロ位相帯域整理`,
    detail: `ボーカル(${vocalHighpassHz}Hz↑) / ギター(${guitarHighpassHz}Hz↑) / ベース(${(bassLowpassHz / 1000).toFixed(1)}kHz↓) の帯域外漏れを位相歪みゼロで除去し、無音区間のゴースト被りをSTFTビン単位で減衰`,
    active: true,
  });

  return {
    precisionPreset,
    preGainDb: Number(gainDb.toFixed(2)),
    preGainLinear,
    removeDcOffset,
    applySubSonicHpf,
    overlapRatio,
    shiftPasses,
    enableBleedCleanup: true,
    vocalHighpassHz,
    guitarHighpassHz,
    bassLowpassHz,
    enableBassLowpass,
    spectralBleedSuppression,
    steps,
  };
}

/**
 * Apply pre-conditioning to stereo audio before feeding to the separation model.
 * Returns conditioned buffers plus exact restoration metadata.
 */
export function applyPreConditioning(left, right, analysis) {
  const n = left.length;
  const { dcOffset, plan } = analysis;

  let cL = new Float32Array(n);
  let cR = new Float32Array(n);

  const offL = plan.removeDcOffset ? dcOffset.left : 0;
  const offR = plan.removeDcOffset ? dcOffset.right : 0;
  const gain = plan.preGainLinear;

  for (let i = 0; i < n; i++) {
    cL[i] = (left[i] - offL) * gain;
    cR[i] = (right[i] - offR) * gain;
  }

  if (plan.applySubSonicHpf) {
    const hpf = designBiquad('highpass', 20, TARGET_SAMPLE_RATE, 0.7071);
    cL = zeroPhaseBiquad(cL, hpf);
    cR = zeroPhaseBiquad(cR, hpf);
  }

  return {
    left: cL,
    right: cR,
    inverseGain: 1 / gain,
  };
}
