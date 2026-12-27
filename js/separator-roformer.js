/**
 * BS-RoFormer-SW 6-Stem In-Browser AI Separator & Dual-AI Ensemble Engine
 *
 * Uses Band-Split RoPE Transformer (BS-RoFormer-SW 6-stem, jarredou/BS-ROFO-SW-Fixed)
 * exported for onnxruntime-web (WebGPU + WASM SIMD):
 *   - 6 stems: [0:bass, 1:drums, 2:other, 3:vocals, 4:guitar, 5:piano]
 *   - Mapped to 5 target stems: vocals, guitar, bass, drums, other (other + piano)
 *   - Dramatically higher SDR than HT-Demucs 6s across vocals, guitar, bass, drums & other!
 *
 * Exact ONNX Graph I/O Contract:
 *   - Chunk length: 176,400 samples (4.0s @ 44.1 kHz) -> STFT F=1025, T=345
 *   - Inputs:  spec_real [1, 2, 1025, 345], spec_imag [1, 2, 1025, 345] (float32)
 *   - Outputs: out_spec_real [1, 6, 2, 1025, 345], out_spec_imag [1, 6, 2, 1025, 345] (float32)
 *   - WebGPU note: graphOptimizationLevel MUST be 'disabled' to preserve Chrome <=7-way
 *     Split/Concat tree layout (prevents maxStorageBuffersPerShaderStage=8 zero outputs).
 */

import {
  TARGET_SAMPLE_RATE,
  stftStereoTorch,
  istftMonoSliceTorch,
  createCosineTaperWindow,
  applyPostRefinement,
  fuseStemsInSTFT,
} from './dsp-utils.js';
import { applyPreConditioning } from './audio-analyzer.js';
import {
  loadOrt,
  detectWebGPU,
  fetchModelBytes,
  separateWithDemucsAI,
} from './separator-ai.js';

const ROFORMER_MODELS = [
  {
    url: 'https://huggingface.co/elicwhite/bs-roformer-sw-6stem-onnx/resolve/main/bs_roformer_sw_6stem_fp16.onnx',
    label: 'BS-RoFormer-SW 6s (FP16 WebGPU/WASM)',
    approxMb: 336,
  },
  {
    url: 'https://huggingface.co/Acapellas/bs-roformer-sw-6stem-FP16-FP32-onnx/resolve/main/bs_roformer_sw_6stem_fp16.onnx',
    label: 'BS-RoFormer-SW 6s (Mirror FP16)',
    approxMb: 336,
  },
];

// Fixed trace spec of bs_roformer_sw_6stem ONNX graph
const CHUNK_SAMPLES = 176400; // 4.0s @ 44.1 kHz
const N_FFT = 2048;
const HOP_LENGTH = 512;
const N_STEMS_MODEL = 6; // [0:bass, 1:drums, 2:other, 3:vocals, 4:guitar, 5:piano]
const SHIFT_OFFSETS_SAMPLES = [0, 14700, 31311]; // 0s, ~0.33s, ~0.71s

let roformerSession = null;
let roformerBackend = null;

function yieldToUI() {
  return new Promise((resolve) => setTimeout(resolve, 0));
}

export async function releaseRoformerSession() {
  if (roformerSession) {
    try {
      await roformerSession.release();
    } catch {
      // ignore
    }
    roformerSession = null;
    roformerBackend = null;
  }
}

/**
 * Initialize or reuse BS-RoFormer-SW 6-stem ONNX session (WebGPU primary, WASM fallback).
 */
async function ensureRoformerSession(preferWebGPU, onProgress, signal) {
  const ort = await loadOrt();
  if (roformerSession) {
    return { ort, session: roformerSession, backend: roformerBackend };
  }

  const hasWebGPU = preferWebGPU && (await detectWebGPU());
  let lastErr = null;

  for (const modelInfo of ROFORMER_MODELS) {
    try {
      const bytes = await fetchModelBytes(modelInfo, onProgress, signal);

      if (hasWebGPU) {
        try {
          onProgress?.({
            phase: 'init',
            percent: 100,
            message: 'BS-RoFormer-SW WebGPU セッションを構築中...',
          });
          await yieldToUI();
          // CRITICAL: graphOptimizationLevel:'disabled' preserves <=7-way WebGPU split/concat trees!
          const sess = await ort.InferenceSession.create(bytes, {
            executionProviders: ['webgpu', 'wasm'],
            graphOptimizationLevel: 'disabled',
          });
          roformerSession = sess;
          roformerBackend = 'webgpu';
          return { ort, session: sess, backend: 'webgpu' };
        } catch (gpuErr) {
          if (signal?.aborted) throw gpuErr;
          console.warn('BS-RoFormer WebGPU init failed, falling back to WASM:', gpuErr);
        }
      }

      onProgress?.({
        phase: 'init',
        percent: 100,
        message: 'BS-RoFormer-SW WASM SIMD セッションを構築中...',
      });
      await yieldToUI();
      const sess = await ort.InferenceSession.create(bytes, {
        executionProviders: ['wasm'],
        graphOptimizationLevel: 'all',
      });
      roformerSession = sess;
      roformerBackend = 'wasm';
      return { ort, session: sess, backend: 'wasm' };
    } catch (err) {
      if (signal?.aborted) throw err;
      lastErr = err;
      console.warn('BS-RoFormer candidate failed:', modelInfo.url, err);
    }
  }

  throw lastErr || new Error('BS-RoFormer-SW 6s モデルの初期化に失敗しました。');
}

/**
 * Run a single chunked overlap-add pass of BS-RoFormer-SW over stereo [left, right].
 */
async function runSingleRoformerPass({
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
  const margin = Math.round(TARGET_SAMPLE_RATE * 0.4);
  const segStart = Math.max(0, activeStart - margin);
  const segEnd = Math.min(totalLen, activeEnd + margin);
  const activeLen = segEnd - segStart;

  // BS-RoFormer uses 4.0s chunks; clamp overlap cleanly to [25%, 50%]
  const effectiveOverlapRatio = Math.max(0.25, Math.min(0.5, overlapRatio));
  const overlap = Math.floor(CHUNK_SAMPLES * effectiveOverlapRatio);
  const stride = CHUNK_SAMPLES - overlap;
  const window = createCosineTaperWindow(CHUNK_SAMPLES, overlap);

  const paddedLen = activeLen + shiftSamples;
  const nChunks = Math.max(1, Math.ceil((paddedLen - overlap) / stride));

  // Accumulate 6 stems: [0:bass, 1:drums, 2:other, 3:vocals, 4:guitar, 5:piano]
  const outL = Array.from({ length: N_STEMS_MODEL }, () => new Float32Array(activeLen));
  const outR = Array.from({ length: N_STEMS_MODEL }, () => new Float32Array(activeLen));
  const weight = new Float32Array(activeLen);

  const chunkL = new Float32Array(CHUNK_SAMPLES);
  const chunkR = new Float32Array(CHUNK_SAMPLES);

  for (let c = 0; c < nChunks; c++) {
    if (signal?.aborted) {
      throw new DOMException('分離処理がキャンセルされました', 'AbortError');
    }

    const chunkPaddedStart = c * stride;
    chunkL.fill(0);
    chunkR.fill(0);

    for (let i = 0; i < CHUNK_SAMPLES; i++) {
      const srcIdx = chunkPaddedStart + i - shiftSamples;
      if (srcIdx >= 0 && srcIdx < activeLen) {
        const absIdx = segStart + srcIdx;
        chunkL[i] = left[absIdx];
        chunkR[i] = right[absIdx];
      }
    }

    // 1. Exact PyTorch-parity STFT -> [2, 1025, 345]
    const { real, imag, F, T } = stftStereoTorch(chunkL, chunkR, N_FFT, HOP_LENGTH);

    // 2. ONNX Runtime inference
    const tReal = new ort.Tensor('float32', real, [1, 2, F, T]);
    const tImag = new ort.Tensor('float32', imag, [1, 2, F, T]);

    const out = await session.run({ spec_real: tReal, spec_imag: tImag });
    const outReal = out.out_spec_real.data; // [1, 6, 2, F, T]
    const outImag = out.out_spec_imag.data;

    const sliceStride = F * T;
    const stemStride = 2 * sliceStride;

    // 3. Exact iSTFT per (stem, channel) + raised-cosine COLA overlap-add
    const stemChunksL = new Array(N_STEMS_MODEL);
    const stemChunksR = new Array(N_STEMS_MODEL);

    for (let s = 0; s < N_STEMS_MODEL; s++) {
      const base = s * stemStride;
      stemChunksL[s] = istftMonoSliceTorch(outReal, outImag, base, F, T, CHUNK_SAMPLES, N_FFT, HOP_LENGTH);
      stemChunksR[s] = istftMonoSliceTorch(outReal, outImag, base + sliceStride, F, T, CHUNK_SAMPLES, N_FFT, HOP_LENGTH);
    }

    tReal.dispose?.();
    tImag.dispose?.();
    out.out_spec_real.dispose?.();
    out.out_spec_imag.dispose?.();

    for (let i = 0; i < CHUNK_SAMPLES; i++) {
      const dstIdx = chunkPaddedStart + i - shiftSamples;
      if (dstIdx >= 0 && dstIdx < activeLen) {
        const w = window[i];
        weight[dstIdx] += w;
        for (let s = 0; s < N_STEMS_MODEL; s++) {
          outL[s][dstIdx] += stemChunksL[s][i] * w;
          outR[s][dstIdx] += stemChunksR[s][i] * w;
        }
      }
    }

    onChunkDone?.(c + 1, nChunks, passIndex, totalPasses);
    await yieldToUI();
  }

  // Normalize overlap weights & place back into full-length buffers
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
 * Separate stereo 44.1 kHz audio into 5 stems using BS-RoFormer-SW 6s AI.
 */
export async function separateWithBSRoFormer(audioData, analysis, options = {}) {
  const {
    preferWebGPU = true,
    onProgress,
    signal,
    skipPostRefinement = false,
  } = options;
  const t0 = performance.now();

  const { ort, session, backend } = await ensureRoformerSession(preferWebGPU, onProgress, signal);

  onProgress?.({
    phase: 'pre',
    percent: 2,
    message: `事前解析に基づく信号最適化を適用中 (BS-RoFormer-SW / ${backend.toUpperCase()})...`,
  });
  await yieldToUI();

  const conditioned = applyPreConditioning(audioData.left, audioData.right, analysis);
  const { plan } = analysis;
  const totalPasses = Math.max(1, Math.min(3, plan.shiftPasses || 1));
  const totalLen = audioData.left.length;

  const accL = Array.from({ length: N_STEMS_MODEL }, () => new Float32Array(totalLen));
  const accR = Array.from({ length: N_STEMS_MODEL }, () => new Float32Array(totalLen));

  for (let p = 0; p < totalPasses; p++) {
    const shiftSamples = SHIFT_OFFSETS_SAMPLES[p] || 0;
    const passRes = await runSingleRoformerPass({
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
        const overall = ((pIdx + chunk / nChunks) / pTot) * 88 + 4;
        const passLabel = pTot > 1 ? ` [Shift-TTA ${pIdx + 1}/${pTot}]` : '';
        onProgress?.({
          phase: 'infer',
          percent: Math.min(92, Math.round(overall)),
          message: `BS-RoFormer-SW 6s AI 推論中 (${backend.toUpperCase()})${passLabel} — チャンク ${chunk}/${nChunks}`,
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

  const scale = conditioned.inverseGain / totalPasses;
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

  // BS-RoFormer-SW order: [0:bass, 1:drums, 2:other, 3:vocals, 4:guitar, 5:piano]
  const otherL = new Float32Array(totalLen);
  const otherR = new Float32Array(totalLen);
  for (let i = 0; i < totalLen; i++) {
    otherL[i] = (accL[2][i] + accL[5][i]) * scale;
    otherR[i] = (accR[2][i] + accR[5][i]) * scale;
  }

  const stems = {
    vocals: makeScaled(3),
    guitar: makeScaled(4),
    bass: makeScaled(0),
    drums: makeScaled(1),
    other: [otherL, otherR],
  };

  if (!skipPostRefinement) {
    onProgress?.({
      phase: 'post',
      percent: 95,
      message: 'ゼロ位相帯域整理 & STFTクロスブリード抑制を適用中...',
    });
    await yieldToUI();
    await applyPostRefinement(stems, [audioData.left, audioData.right], plan, onProgress);

    onProgress?.({
      phase: 'done',
      percent: 100,
      message: 'BS-RoFormer-SW 6s AI による5パート分離が完了しました',
    });
  }

  return {
    stems,
    backend: `BS-RoFormer-SW 6s (${backend.toUpperCase()})`,
    elapsedSec: Number(((performance.now() - t0) / 1000).toFixed(1)),
  };
}

/**
 * Dual-AI Architecture Ensemble: BS-RoFormer-SW 6s × HT-Demucs 6s Complex STFT Fusion.
 *
 * Combines frequency-domain Band-Split Rotary Transformer (BS-RoFormer-SW) with
 * hybrid time/frequency U-Net Transformer (HT-Demucs 6s) using pre-analysis-tuned
 * per-stem weights and phase-aligned complex STFT blending for maximum possible SDR!
 */
export async function separateWithDualEnsemble(audioData, analysis, options = {}) {
  const { preferWebGPU = true, onProgress, signal } = options;
  const t0 = performance.now();

  // Stage 1 (0–52%): BS-RoFormer-SW 6s
  const roformerRes = await separateWithBSRoFormer(audioData, analysis, {
    preferWebGPU,
    skipPostRefinement: true,
    signal,
    onProgress: (p) => {
      const scaled = p.phase === 'model' ? p.percent : Math.round((p.percent || 0) * 0.52);
      onProgress?.({
        phase: p.phase,
        percent: p.phase === 'model' ? p.percent : scaled,
        message: `[1/2] ${p.message}`,
      });
    },
  });

  // Release BS-RoFormer session RAM before loading HT-Demucs on memory-constrained devices
  await releaseRoformerSession();

  // Stage 2 (52–88%): HT-Demucs 6s
  const demucsRes = await separateWithDemucsAI(audioData, analysis, {
    preferWebGPU,
    skipPostRefinement: true,
    signal,
    onProgress: (p) => {
      const scaled = p.phase === 'model' ? p.percent : 52 + Math.round((p.percent || 0) * 0.36);
      onProgress?.({
        phase: p.phase,
        percent: p.phase === 'model' ? p.percent : scaled,
        message: `[2/2] ${p.message}`,
      });
    },
  });

  // Stage 3 (88–95%): Pre-analysis-adapted complex STFT weighted fusion
  onProgress?.({
    phase: 'post',
    percent: 90,
    message: 'デュアルAI 複素STFT位相整合アンサンブル融合中...',
  });
  await yieldToUI();

  // Pre-analysis dynamically adapts fusion weights:
  // BS-RoFormer-SW dominates Vocals/Guitar/Other; HT-Demucs reinforces time-domain Drums/Bass transients
  const subHeavy = analysis.bands.sub + analysis.bands.bass > 36;
  const percHeavy = analysis.transientDensity > 0.5;
  const roformerWeights = {
    vocals: 0.86,
    guitar: 0.84,
    bass: subHeavy ? 0.64 : 0.70,
    drums: percHeavy ? 0.58 : 0.65,
    other: 0.80,
  };

  const fusedStems = await fuseStemsInSTFT(
    roformerRes.stems,
    demucsRes.stems,
    roformerWeights,
    (done, total) => {
      onProgress?.({
        phase: 'post',
        percent: 90 + Math.round((done / total) * 5),
        message: `複素STFT位相整合アンサンブル融合中 (${done}/${total} パート)...`,
      });
    }
  );

  // Stage 4 (95–100%): Zero-phase out-of-band cleanup & soft-knee STFT cross-bleed gate
  onProgress?.({
    phase: 'post',
    percent: 96,
    message: 'ゼロ位相帯域整理 & STFTクロスブリード抑制を適用中...',
  });
  await yieldToUI();
  await applyPostRefinement(fusedStems, [audioData.left, audioData.right], analysis.plan, onProgress);

  onProgress?.({
    phase: 'done',
    percent: 100,
    message: 'デュアルAIアンサンブル分離が完了しました',
  });

  return {
    stems: fusedStems,
    backend: `Dual-AI Ensemble (BS-RoFormer-SW × HT-Demucs 6s)`,
    elapsedSec: Number(((performance.now() - t0) / 1000).toFixed(1)),
  };
}
