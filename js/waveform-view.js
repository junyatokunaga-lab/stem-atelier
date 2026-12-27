/**
 * High-DPI Canvas Waveform, Frequency Band & Live Master Meter Renderers
 */

/**
 * Precompute downsampled peak-envelope array (length = buckets) for fast crisp rendering.
 */
export function computeWaveformPeaks(left, right, buckets = 360) {
  const n = left.length;
  const peaks = new Float32Array(buckets);
  if (n === 0) return peaks;

  const step = Math.max(1, n / buckets);
  let globalMax = 0.001;

  for (let b = 0; b < buckets; b++) {
    const s0 = Math.floor(b * step);
    const s1 = Math.min(n, Math.floor((b + 1) * step));
    let maxVal = 0;
    // Stride if very large bucket so peak scan stays < 2ms
    const inc = Math.max(1, Math.floor((s1 - s0) / 160));
    for (let i = s0; i < s1; i += inc) {
      const v = Math.max(Math.abs(left[i]), Math.abs(right[i]));
      if (v > maxVal) maxVal = v;
    }
    peaks[b] = maxVal;
    if (maxVal > globalMax) globalMax = maxVal;
  }

  // Robust 99th-percentile scaling so single transients never flatten a stem's waveform
  const sorted = Float32Array.from(peaks).sort();
  const p99 = sorted[Math.min(buckets - 1, Math.floor(buckets * 0.99))] || globalMax;
  const ref = Math.max(0.06, p99);
  const scale = Math.min(4.0, 0.92 / ref);
  for (let b = 0; b < buckets; b++) {
    peaks[b] = Math.min(1, peaks[b] * scale);
  }
  return peaks;
}

/**
 * Draw a stem's stereo waveform with playhead indicator & active/muted styling.
 */
export function renderStemWaveform(canvas, peaks, options) {
  const { color, checked, progress = 0 } = options;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const rect = canvas.getBoundingClientRect();
  const width = Math.max(120, Math.round(rect.width));
  const height = Math.max(40, Math.round(rect.height));

  if (canvas.width !== width * dpr || canvas.height !== height * dpr) {
    canvas.width = width * dpr;
    canvas.height = height * dpr;
  }

  const ctx = canvas.getContext('2d');
  ctx.save();
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, width, height);

  const midY = height / 2;

  // Subtle center reference line
  ctx.strokeStyle = 'rgba(24, 24, 27, 0.08)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, midY);
  ctx.lineTo(width, midY);
  ctx.stroke();

  if (!peaks || peaks.length === 0) {
    ctx.restore();
    return;
  }

  const barCount = Math.min(peaks.length, Math.floor(width / 2.6));
  const slotW = width / barCount;
  const barW = Math.max(1.2, slotW - 1.1);
  const playX = progress * width;

  for (let i = 0; i < barCount; i++) {
    const pIdx = Math.min(peaks.length - 1, Math.floor((i / barCount) * peaks.length));
    const amp = Math.max(0.035, peaks[pIdx]);
    const barH = amp * (height - 8);
    const x = i * slotW;
    const y = midY - barH / 2;
    const played = x <= playX;

    if (!checked) {
      ctx.fillStyle = played ? 'rgba(120, 118, 110, 0.32)' : 'rgba(120, 118, 110, 0.16)';
    } else if (played) {
      ctx.fillStyle = color;
    } else {
      ctx.fillStyle = hexToRgba(color, 0.42);
    }

    ctx.fillRect(x, y, barW, barH);
  }

  // Crisp playhead needle
  if (progress > 0 || progress === 0) {
    const clampedX = Math.max(0.5, Math.min(width - 0.5, playX));
    ctx.strokeStyle = checked ? '#18181B' : 'rgba(24, 24, 27, 0.35)';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(clampedX, 2);
    ctx.lineTo(clampedX, height - 2);
    ctx.stroke();
  }

  ctx.restore();
}

/**
 * Render live real-time master spectrum & output level meter.
 */
export function renderMasterMeter(canvas, meterData) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const rect = canvas.getBoundingClientRect();
  const width = Math.max(100, Math.round(rect.width));
  const height = Math.max(24, Math.round(rect.height));

  if (canvas.width !== width * dpr || canvas.height !== height * dpr) {
    canvas.width = width * dpr;
    canvas.height = height * dpr;
  }

  const ctx = canvas.getContext('2d');
  ctx.save();
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, width, height);

  const bins = meterData?.bins;
  const bars = 28;
  const gap = 2;
  const barW = (width - (bars - 1) * gap) / bars;

  for (let i = 0; i < bars; i++) {
    let val = 0.04;
    if (bins && bins.length > 0) {
      // Logarithmic bin grouping so bass & vocal bands look natural
      const binIdx = Math.min(bins.length - 1, Math.floor(Math.pow(i / bars, 1.45) * (bins.length * 0.72)));
      val = Math.max(0.05, bins[binIdx] / 255);
    }
    const h = Math.max(2, val * (height - 4));
    const x = i * (barW + gap);
    const y = height - h - 2;

    if (val > 0.85) ctx.fillStyle = '#D94F30';
    else if (val > 0.55) ctx.fillStyle = '#C97B16';
    else ctx.fillStyle = '#1F7A63';

    ctx.fillRect(x, y, barW, h);
  }

  ctx.restore();
}

function hexToRgba(hex, alpha) {
  const clean = hex.replace('#', '');
  const r = parseInt(clean.slice(0, 2), 16);
  const g = parseInt(clean.slice(2, 4), 16);
  const b = parseInt(clean.slice(4, 6), 16);
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}
