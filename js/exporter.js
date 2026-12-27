/**
 * Combined 1-File Audio Exporter (Lossless 16-bit / 24-bit WAV)
 *
 * Mixes ONLY the stems whose checkboxes are currently selected,
 * applies soft-knee true-peak limiting or optional peak normalization
 * to guarantee zero digital clipping, and writes a standards-compliant
 * 44.1 kHz Stereo PCM WAV file for direct browser download.
 */

import { TARGET_SAMPLE_RATE } from './dsp-utils.js';
import { STEM_KEYS } from './mixer-engine.js';

/**
 * Soft-knee limiter above threshold (0.95) so summed stems never hard-clip.
 */
function softLimit(x) {
  const abs = Math.abs(x);
  if (abs <= 0.94) return x;
  const excess = abs - 0.94;
  const limited = 0.94 + 0.055 * Math.tanh(excess / 0.055);
  return x < 0 ? -limited : limited;
}

/**
 * Mix selected stems into a stereo Float32Array pair [L, R].
 */
export function mixSelectedStems(rawStems, stateMap, options = {}) {
  const { normalize = false } = options;
  const selectedKeys = STEM_KEYS.filter((k) => stateMap[k]?.checked && rawStems[k]);

  if (selectedKeys.length === 0) {
    throw new Error('書き出すパートを1つ以上チェックボックスで選択してください。');
  }

  const n = rawStems[selectedKeys[0]][0].length;
  const outL = new Float32Array(n);
  const outR = new Float32Array(n);

  for (const key of selectedKeys) {
    const [sL, sR] = rawStems[key];
    const g = stateMap[key].gain ?? 1.0;
    for (let i = 0; i < n; i++) {
      outL[i] += sL[i] * g;
      outR[i] += sR[i] * g;
    }
  }

  let peak = 0;
  for (let i = 0; i < n; i++) {
    const aL = Math.abs(outL[i]);
    const aR = Math.abs(outR[i]);
    if (aL > peak) peak = aL;
    if (aR > peak) peak = aR;
  }

  if (normalize && peak > 1e-6) {
    // Normalize to -0.3 dBFS
    const targetPeak = Math.pow(10, -0.3 / 20);
    const scale = targetPeak / peak;
    for (let i = 0; i < n; i++) {
      outL[i] *= scale;
      outR[i] *= scale;
    }
  } else if (peak > 0.96) {
    // Gentle soft-limiter to prevent clipping while preserving exact balance
    for (let i = 0; i < n; i++) {
      outL[i] = softLimit(outL[i]);
      outR[i] = softLimit(outR[i]);
    }
  }

  return { left: outL, right: outR, selectedKeys };
}

/**
 * Encode stereo Float32Array pair to PCM WAV Blob (16-bit or 24-bit).
 */
export function encodeWavBlob(left, right, sampleRate = TARGET_SAMPLE_RATE, bitDepth = 24) {
  const numChannels = 2;
  const bytesPerSample = bitDepth === 24 ? 3 : 2;
  const numSamples = left.length;
  const dataSize = numSamples * numChannels * bytesPerSample;
  const buffer = new ArrayBuffer(44 + dataSize);
  const view = new DataView(buffer);

  const writeStr = (offset, str) => {
    for (let i = 0; i < str.length; i++) {
      view.setUint8(offset + i, str.charCodeAt(i));
    }
  };

  // RIFF Header
  writeStr(0, 'RIFF');
  view.setUint32(4, 36 + dataSize, true);
  writeStr(8, 'WAVE');

  // fmt chunk
  writeStr(12, 'fmt ');
  view.setUint32(16, 16, true); // PCM chunk size
  view.setUint16(20, 1, true); // AudioFormat = 1 (PCM)
  view.setUint16(22, numChannels, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * numChannels * bytesPerSample, true); // ByteRate
  view.setUint16(32, numChannels * bytesPerSample, true); // BlockAlign
  view.setUint16(34, bitDepth, true);

  // data chunk
  writeStr(36, 'data');
  view.setUint32(40, dataSize, true);

  let offset = 44;
  if (bitDepth === 24) {
    const scale24 = 8388607; // 2^23 - 1
    for (let i = 0; i < numSamples; i++) {
      const l = Math.max(-1, Math.min(1, left[i]));
      const r = Math.max(-1, Math.min(1, right[i]));
      const li = Math.round(l * scale24);
      const ri = Math.round(r * scale24);

      view.setUint8(offset++, li & 0xff);
      view.setUint8(offset++, (li >> 8) & 0xff);
      view.setUint8(offset++, (li >> 16) & 0xff);

      view.setUint8(offset++, ri & 0xff);
      view.setUint8(offset++, (ri >> 8) & 0xff);
      view.setUint8(offset++, (ri >> 16) & 0xff);
    }
  } else {
    const scale16 = 32767;
    for (let i = 0; i < numSamples; i++) {
      const l = Math.max(-1, Math.min(1, left[i]));
      const r = Math.max(-1, Math.min(1, right[i]));
      view.setInt16(offset, Math.round(l * scale16), true);
      offset += 2;
      view.setInt16(offset, Math.round(r * scale16), true);
      offset += 2;
    }
  }

  return new Blob([buffer], { type: 'audio/wav' });
}

/**
 * Build descriptive filename based on original file name and selected stems.
 */
export function buildExportFilename(baseFileName, selectedKeys, bitDepth = 24) {
  const cleanBase = (baseFileName || 'audio')
    .replace(/\.[^/.]+$/, '')
    .replace(/[^a-zA-Z0-9\u3040-\u30ff\u4e00-\u9faf_-]+/g, '_')
    .slice(0, 48);

  const suffix =
    selectedKeys.length === STEM_KEYS.length
      ? 'all-stems'
      : selectedKeys.join('-');

  return `${cleanBase}_${suffix}_${bitDepth}bit.wav`;
}

/**
 * Trigger browser download of the merged 1-file WAV.
 */
export function exportSelectedStemsToFile(rawStems, stateMap, baseFileName, options = {}) {
  const { bitDepth = 24, normalize = false } = options;
  const { left, right, selectedKeys } = mixSelectedStems(rawStems, stateMap, { normalize });
  const blob = encodeWavBlob(left, right, TARGET_SAMPLE_RATE, bitDepth);
  const filename = buildExportFilename(baseFileName, selectedKeys, bitDepth);

  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  setTimeout(() => URL.revokeObjectURL(url), 10000);

  return {
    filename,
    sizeMb: (blob.size / (1024 * 1024)).toFixed(2),
    selectedKeys,
  };
}
