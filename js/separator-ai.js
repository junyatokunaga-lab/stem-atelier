/**
 * HT-Demucs 6-Stem In-Browser AI Separator (onnxruntime-web: WebGPU + WASM)
 *
 * Uses the MIT-licensed HT-Demucs 6-stem ONNX model (drums, bass, other, vocals, guitar, piano)
 * and combines (other + piano) into the 5 target stems:
 *   vocals / guitar / bass / drums / other
 *
 * Pre-analysis optimizations applied during inference:
 *  - DC offset removal, sub-sonic cleanup, ITU-R BS.1770 LUFS pre-gain calibration
 *  - Active-region chunk bounding (skips pure silence)
 *  - Adaptive COLA cosine-tapered overlap-add (25% / 37.5% / 50%)
 *  - Equivariant Time-Shift TTA ensemble (1–3 shifted passes averaged for higher SDR)
 *  - Exact inverse gain restoration + zero-phase bleed cleanup + residual conservation
 */

import {
  TARGET_SAMPLE_RATE,
  createCosineTaperWindow,
  applyPostRefinement,
} from './dsp-utils.js';
import { applyPreConditioning } from './audio-analyzer.js';

const ORT_CDN_BASE = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.24.3/dist/';
const ORT_MODULE_URL = `${ORT_CDN_BASE}ort.webgpu.min.mjs`;

const MODEL_CACHE_NAME = 'stem-atelier-htdemucs6s-v1';

const MODELS = {
  webgpu: [
    {
      url: 'https://huggingface.co/kramp/htdemucs-6s-webgpu-onnx/resolve/main/htdemucs_6s.onnx',
      label: 'HT-Demucs 6s (WebGPU最適化版)',
      approxMb: 285,
    },
  ],
  wasm: [
    {
      url: 'https://huggingface.co/StemSplitio/htdemucs-6s-onnx/resolve/main/htdemucs_6s_fp16weights.onnx',
      label: 'HT-Demucs 6s (FP16軽量版)',
      approxMb: 136,
    },
    {
      url: 'https://huggingface.co/Acapellas/htdemucs-6s-onnx/resolve/main/htdemucs_6s_fp16weights.onnx',
      label: 'HT-Demucs 6s (Mirror FP16)',
      approxMb: 136,
    },
  ],
};

// Fixed segment spec of htdemucs_6s ONNX graph: 7.8s @ 44.1 kHz
const N_SAMPLES = 343980;
const N_STEMS_MODEL = 6; // [drums, bass, other, vocals, guitar, piano]
const SHIFT_OFFSETS_SAMPLES = [0, 18963, 40131]; // 0s, ~0.43s, ~0.91s

let cachedOrt = null;
let activeSession = null;
let activeBackend = null;
let activeModelUrl = null;

function yieldToUI() {
  return new Promise((resolve) => setTimeout(resolve, 0));
}

/**
 * Detect whether WebGPU is available and can acquire a GPU adapter.
 */
export async function detectWebGPU() {
  if (typeof navigator === 'undefined' || !navigator.gpu) return false;
  try {
    const adapter = await navigator.gpu.requestAdapter();
    return Boolean(adapter);
  } catch {
    return false;
  }
}

/**
 * Check if a model is already cached in browser Cache Storage.
 */
export async function isModelCached() {
  if (typeof caches === 'undefined') return false;
  try {
    const cache = await caches.open(MODEL_CACHE_NAME);
    const keys = await cache.keys();
    return keys.length > 0;
  } catch {
    return false;
  }
}

/**
 * Clear cached ONNX models from browser Cache Storage.
 */
export async function clearModelCache() {
  if (activeSession) {
    try {
      await activeSession.release();
    } catch {
      // ignore
    }
    activeSession = null;
    activeBackend = null;
    activeModelUrl = null;
  }
  if (typeof caches !== 'undefined') {
    await caches.delete(MODEL_CACHE_NAME);
  }
}

/**
 * Load onnxruntime-web dynamically from CDN.
 */
async function loadOrt() {
  if (cachedOrt) return cachedOrt;
  const ort = await import(ORT_MODULE_URL);
  ort.env.wasm.wasmPaths = ORT_CDN_BASE;
  ort.env.wasm.simd = true;
  ort.env.wasm.numThreads =
    typeof self !== 'undefined' && self.crossOriginIsolated
      ? Math.min(4, navigator.hardwareConcurrency || 4)
      : 1;
  cachedOrt = ort;
  return ort;
}

/**
 * Fetch ONNX model bytes with Cache API persistence and streaming progress.
 */
async function fetchModelBytes(modelInfo, onProgress, signal) {
  const { url, label, approxMb } = modelInfo;

  // 1. Check Cache Storage first
  if (typeof caches !== 'undefined') {
    try {
      const cache = await caches.open(MODEL_CACHE_NAME);
      const cachedResp = await cache.match(url);
      if (cachedResp && cachedResp.ok) {
        onProgress?.({
          phase: 'model',
          percent: 100,
          message: `${label} をブラウザキャッシュから読み込み中...`,
        });
        const buf = await cachedResp.arrayBuffer();
        return new Uint8Array(buf);
      }
    } catch {
      // Cache unavailable (e.g., private browsing quota) — fall through to network
    }
  }

  // 2. Stream download from Hugging Face Hub
  onProgress?.({
    phase: 'model',
    percent: 0,
    message: `${label} をダウンロード中 (約 ${approxMb} MB・初回のみキャッシュ保存)...`,
  });

  const resp = await fetch(url, { mode: 'cors', signal });
  if (!resp.ok) {
    throw new Error(`モデル取得失敗 (HTTP ${resp.status}): ${url}`);
  }

  const contentLength = Number(resp.headers.get('content-length')) || approxMb * 1024 * 1024;
  if (!resp.body) {
    const ab = await resp.arrayBuffer();
    return new Uint8Array(ab);
  }

  const reader = resp.body.getReader();
  const chunks = [];
  let received = 0;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.byteLength;
    const pct = Math.min(99, Math.round((received / contentLength) * 100));
    const recMb = (received / (1024 * 1024)).toFixed(1);
    const totMb = (contentLength / (1024 * 1024)).toFixed(0);
    onProgress?.({
      phase: 'model',
      percent: pct,
      message: `${label} をダウンロード中... ${recMb} / ${totMb} MB (${pct}%)`,
    });
  }

  // Merge chunks into a single Uint8Array
  const full = new Uint8Array(received);
  let offset = 0;
  for (const chunk of chunks) {
    full.set(chunk, offset);
    offset += chunk.byteLength;
  }

  // Persist to Cache API in background (non-blocking error)
  if (typeof caches !== 'undefined') {
    try {
      const cache = await caches.open(MODEL_CACHE_NAME);
      const cacheResp = new Response(full.buffer, {
        headers: {
          'Content-Type': 'application/octet-stream',
          'Content-Length': String(full.byteLength),
        },
      });
      await cache.put(url, cacheResp);
    } catch {
      // Storage quota exceeded — fine, continue in memory
    }
  }

  return full;
}

/**
 * Initialize or reuse the ONNX InferenceSession (WebGPU primary, WASM fallback).
 */
async function ensureSession(preferWebGPU, onProgress, signal) {
  const ort = await loadOrt();
  const hasWebGPU = preferWebGPU && (await detectWebGPU());

  if (activeSession) {
    return { ort, session: activeSession, backend: activeBackend };
  }

  // Try WebGPU first if available
  if (hasWebGPU) {
    for (const modelInfo of MODELS.webgpu) {
      try {
        const bytes = await fetchModelBytes(modelInfo, onProgress, signal);
        onProgress?.({
          phase: 'init',
          percent: 100,
          message: 'WebGPU 推論セッションを構築中...',
        });
        await yieldToUI();
        const sess = await ort.InferenceSession.create(bytes, {
          executionProviders: ['webgpu'],
        });
        activeSession = sess;
        activeBackend = 'webgpu';
        activeModelUrl = modelInfo.url;
        return { ort, session: sess, backend: 'webgpu' };
      } catch (err) {
        if (signal?.aborted) throw err;
        console.warn('WebGPU session init failed, falling back to WASM:', err);
      }
    }
  }

  // Fallback to WASM (compact 136MB fp16-weights model)
  let lastErr = null;
  for (const modelInfo of MODELS.wasm) {
    try {
      const bytes = await fetchModelBytes(modelInfo, onProgress, signal);
      onProgress?.({
        phase: 'init',
        percent: 100,
        message: 'WASM SIMD 推論セッションを構築中...',
      });
      await yieldToUI();
      const sess = await ort.InferenceSession.create(bytes, {
        executionProviders: ['wasm'],
        graphOptimizationLevel: 'all',
      });
      activeSession = sess;
      activeBackend = 'wasm';
      activeModelUrl = modelInfo.url;
      return { ort, session: sess, backend: 'wasm' };
    } catch (err) {
      if (signal?.aborted) throw err;
      lastErr = err;
      console.warn('WASM model candidate failed:', modelInfo.url, err);
    }
  }

  throw lastErr || new Error('HT-Demucs 6s ONNX モデルの初期化に失敗しました。');
}

/**
 * Run a single chunked overlap-add pass over [left, right] for a specific time shift.
 */
async function runSinglePass({
  ort,
  session,
  left,
  right,
  activeStart,
  activeEnd,
  overlapRatio,
  shiftSamples,
  passIndex,
  totalPasses,
  onChunkDone,
  signal,
}) {
  const totalLen = left.length;
  const margin = Math.round(TARGET_SAMPLE_RATE * 0.45);
  const segStart = Math.max(0, activeStart - margin);
  const segEnd = Math.min(totalLen, activeEnd + margin);
  const activeLen = segEnd - segStart;

  const overlap = Math.min(Math.floor(N_SAMPLES * overlapRatio), N_SAMPLES - 44100);
  const stride = N_SAMPLES - overlap;
  const window = createCosineTaperWindow(N_SAMPLES, overlap);

  // Shifted active region length
  const paddedLen = activeLen + shiftSamples;
  const nChunks = Math.max(1, Math.ceil((paddedLen - overlap) / stride));

  // Accumulate 6 model stems: [drums, bass, other, vocals, guitar, piano]
  const outL = Array.from({ length: N_STEMS_MODEL }, () => new Float32Array(activeLen));
  const outR = Array.from({ length: N_STEMS_MODEL }, () => new Float32Array(activeLen));
  const weight = new Float32Array(activeLen);

  // Reusable flat Float32Array for input tensor [1, 2, N_SAMPLES]
  const inputData = new Float32Array(2 * N_SAMPLES);
  const inputName = session.inputNames?.[0] || 'mix';
  const outputName = session.outputNames?.[0] || 'stems';

  for (let c = 0; c < nChunks; c++) {
    if (signal?.aborted) {
      throw new DOMException('分離処理がキャンセルされました', 'AbortError');
    }

    const chunkPaddedStart = c * stride;
    inputData.fill(0);

    // Fill chunk with shifted audio (pad with 0 outside [0, activeLen))
    for (let i = 0; i < N_SAMPLES; i++) {
      const srcIdx = chunkPaddedStart + i - shiftSamples;
      if (srcIdx >= 0 && srcIdx < activeLen) {
        const absIdx = segStart + srcIdx;
        inputData[i] = left[absIdx];
        inputData[N_SAMPLES + i] = right[absIdx];
      }
    }

    const inputTensor = new ort.Tensor('float32', inputData, [1, 2, N_SAMPLES]);
    const results = await session.run({ [inputName]: inputTensor });
    const outTensor = results[outputName];
    const stemsData = outTensor.data; // Float32Array of shape [1, 6, 2, N_SAMPLES]

    // Overlap-add unshifted output back into [0, activeLen)
    for (let i = 0; i < N_SAMPLES; i++) {
      const dstIdx = chunkPaddedStart + i - shiftSamples;
      if (dstIdx >= 0 && dstIdx < activeLen) {
        const w = window[i];
        weight[dstIdx] += w;
        for (let s = 0; s < N_STEMS_MODEL; s++) {
          const base = s * 2 * N_SAMPLES;
          outL[s][dstIdx] += stemsData[base + i] * w;
          outR[s][dstIdx] += stemsData[base + N_SAMPLES + i] * w;
        }
      }
    }

    // Release GPU/WASM memory promptly
    inputTensor.dispose?.();
    outTensor.dispose?.();

    onChunkDone?.(c + 1, nChunks, passIndex, totalPasses);
    await yieldToUI();
  }

  // Normalize overlap weights & copy back into full-track length
  const fullL = Array.from({ length: N_STEMS_MODEL }, () => new Float32Array(totalLen));
  const fullR = Array.from({ length: N_STEMS_MODEL }, () => new Float32Array(totalLen));

  for (let i = 0; i < activeLen; i++) {
    const invW = weight[i] > 1e-8 ? 1 / weight[i] : 0;
    const dst = segStart + i;
    for (let s = 0; s < N_STEMS_MODEL; s++) {
      fullL[s][dst] = outL[s][i] * invW;
      fullR[s][dst] = outR[s][i] * invW;
    }
  }

  return { fullL, fullR };
}

/**
 * Separate stereo 44.1 kHz audio into 5 stems using HT-Demucs 6s ONNX AI
 * guided by the pre-analysis optimization plan.
 *
 * @returns {Promise<{ stems: Record<string, [Float32Array, Float32Array]>, backend: string, elapsedSec: number }>}
 */
export async function separateWithDemucsAI(audioData, analysis, options = {}) {
  const { preferWebGPU = true, onProgress, signal } = options;
  const t0 = performance.now();

  // 1. Initialize ONNX session (WebGPU or WASM)
  const { ort, session, backend } = await ensureSession(preferWebGPU, onProgress, signal);

  // 2. Apply pre-analysis pre-conditioning (DC removal, sub-sonic HPF, LUFS gain calibration)
  onProgress?.({
    phase: 'pre',
    percent: 2,
    message: `事前解析に基づく信号最適化を適用中 (${backend.toUpperCase()})...`,
  });
  await yieldToUI();

  const conditioned = applyPreConditioning(audioData.left, audioData.right, analysis);
  const { plan } = analysis;
  const totalPasses = Math.max(1, Math.min(3, plan.shiftPasses || 1));
  const totalLen = audioData.left.length;

  // Accumulator across Shift-TTA passes
  const accL = Array.from({ length: N_STEMS_MODEL }, () => new Float32Array(totalLen));
  const accR = Array.from({ length: N_STEMS_MODEL }, () => new Float32Array(totalLen));

  // 3. Run Equivariant Time-Shift TTA passes
  for (let p = 0; p < totalPasses; p++) {
    const shiftSamples = SHIFT_OFFSETS_SAMPLES[p] || 0;
    const passRes = await runSinglePass({
      ort,
      session,
      left: conditioned.left,
      right: conditioned.right,
      activeStart: analysis.activeStartSample,
      activeEnd: analysis.activeEndSample,
      overlapRatio: plan.overlapRatio,
      shiftSamples,
      passIndex: p,
      totalPasses,
      signal,
      onChunkDone: (chunk, nChunks, pIdx, pTot) => {
        const overall = ((pIdx + chunk / nChunks) / pTot) * 90 + 4;
        const passLabel = pTot > 1 ? ` [Shift-TTA パス ${pIdx + 1}/${pTot}]` : '';
        onProgress?.({
          phase: 'infer',
          percent: Math.min(94, Math.round(overall)),
          message: `HT-Demucs 6s AI 推論中 (${backend.toUpperCase()})${passLabel} — チャンク ${chunk}/${nChunks}`,
        });
      },
    });

    for (let s = 0; s < N_STEMS_MODEL; s++) {
      const dstL = accL[s];
      const dstR = accR[s];
      const srcL = passRes.fullL[s];
      const srcR = passRes.fullR[s];
      for (let i = 0; i < totalLen; i++) {
        dstL[i] += srcL[i];
        dstR[i] += srcR[i];
      }
    }
  }

  // 4. Average TTA passes & invert exact pre-gain calibration
  onProgress?.({
    phase: 'post',
    percent: 96,
    message: 'ゲイン完全復元・ゼロ位相ブリード補正・残差エネルギー保存を適用中...',
  });
  await yieldToUI();

  const scale = conditioned.inverseGain / totalPasses;

  // Map 6 Demucs stems [0:drums, 1:bass, 2:other, 3:vocals, 4:guitar, 5:piano] -> 5 stems
  // Combine other(2) + piano(5) into 'other'
  const makeScaled = (idx) => {
    const outL = new Float32Array(totalLen);
    const outR = new Float32Array(totalLen);
    const srcL = accL[idx];
    const srcR = accR[idx];
    for (let i = 0; i < totalLen; i++) {
      outL[i] = srcL[i] * scale;
      outR[i] = srcR[i] * scale;
    }
    return [outL, outR];
  };

  const otherL = new Float32Array(totalLen);
  const otherR = new Float32Array(totalLen);
  for (let i = 0; i < totalLen; i++) {
    otherL[i] = (accL[2][i] + accL[5][i]) * scale;
    otherR[i] = (accR[2][i] + accR[5][i]) * scale;
  }

  const stems = {
    vocals: makeScaled(3),
    guitar: makeScaled(4),
    bass: makeScaled(1),
    drums: makeScaled(0),
    other: [otherL, otherR],
  };

  // 5. Post-refinement (zero-phase sub-bass cleanup + residual energy conservation)
  applyPostRefinement(stems, [audioData.left, audioData.right], plan);

  onProgress?.({
    phase: 'done',
    percent: 100,
    message: '5パートAI分離が完了しました',
  });

  return {
    stems,
    backend: `HT-Demucs 6s (${backend.toUpperCase()})`,
    elapsedSec: Number(((performance.now() - t0) / 1000).toFixed(1)),
  };
}
