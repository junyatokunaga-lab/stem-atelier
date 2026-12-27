/**
 * Stem Atelier — Main Application Controller
 * Coordinates audio ingestion, acoustic pre-analysis, BS-RoFormer-SW 6s / Dual-AI Ensemble /
 * HT-Demucs 6s / Local DSP separation, synchronized multi-stem checkbox playback,
 * waveform scrubbing, and combined 1-file WAV export.
 */

import {
  decodeAndResampleTo44100,
  generateDemoTrack,
  computeSeparationDiagnostics,
  TARGET_SAMPLE_RATE,
} from './dsp-utils.js';
import { analyzeAudio, buildOptimizationPlan } from './audio-analyzer.js';
import {
  separateWithDemucsAI,
  detectWebGPU,
  getCachedModelsInfo,
  clearModelCache,
} from './separator-ai.js';
import {
  separateWithBSRoFormer,
  separateWithDualEnsemble,
  releaseRoformerSession,
} from './separator-roformer.js';
import { separateWithLocalDSP } from './separator-dsp.js';
import { MultiStemMixer, STEM_KEYS, STEM_META } from './mixer-engine.js';
import { exportSelectedStemsToFile } from './exporter.js';
import {
  computeWaveformPeaks,
  renderStemWaveform,
  renderMasterMeter,
} from './waveform-view.js';

// Application State
const mixer = new MultiStemMixer();
let currentFileName = '';
let currentAudioData = null;
let currentAnalysis = null;
let currentDiagnostics = null;
let stemPeaks = {};
let stemCanvases = {};
let isSeparating = false;
let currentAbortController = null;
let rafId = null;

// DOM Elements
const $ = (id) => document.getElementById(id);

const els = {
  hwBadge: $('hw-badge'),
  cacheBadge: $('cache-badge'),
  btnClearCache: $('btn-clear-cache'),

  dropzone: $('dropzone'),
  fileInput: $('file-input'),
  fileSummary: $('file-summary'),
  loadedFileName: $('loaded-file-name'),
  loadedFileMeta: $('loaded-file-meta'),
  btnLoadDemo: $('btn-load-demo'),

  sectionAnalysis: $('section-analysis'),
  analysisStatus: $('analysis-status'),
  mLufs: $('m-lufs'),
  mPeak: $('m-peak'),
  mCrest: $('m-crest'),
  mStereo: $('m-stereo'),
  mBpm: $('m-bpm'),
  mCentroid: $('m-centroid'),
  mHpr: $('m-hpr'),
  mSilence: $('m-silence'),
  bandSub: $('band-sub'),
  bandSubVal: $('band-sub-val'),
  bandBass: $('band-bass'),
  bandBassVal: $('band-bass-val'),
  bandLowmid: $('band-lowmid'),
  bandLowmidVal: $('band-lowmid-val'),
  bandPresence: $('band-presence'),
  bandPresenceVal: $('band-presence-val'),
  bandAir: $('band-air'),
  bandAirVal: $('band-air-val'),
  planStepsList: $('plan-steps-list'),

  engineSelect: $('engine-select'),
  precisionSelect: $('precision-select'),
  btnSeparate: $('btn-separate'),
  btnCancel: $('btn-cancel'),
  engineNote: $('engine-note'),
  progressBay: $('progress-bay'),
  progressMessage: $('progress-message'),
  progressPercent: $('progress-percent'),
  progressFill: $('progress-fill'),

  sectionMixer: $('section-mixer'),
  separationMeta: $('separation-meta'),
  btnPlay: $('btn-play'),
  iconPlay: $('icon-play'),
  iconPause: $('icon-pause'),
  btnPlayLabel: $('btn-play-label'),
  btnStop: $('btn-stop'),
  btnLoop: $('btn-loop'),
  btnCompare: $('btn-compare'),
  timeCurrent: $('time-current'),
  timeTotal: $('time-total'),
  masterMeter: $('master-meter'),
  stemsRack: $('stems-rack'),

  exportSelectedCount: $('export-selected-count'),
  exportSelectedTags: $('export-selected-tags'),
  exportBitdepth: $('export-bitdepth'),
  exportNormalize: $('export-normalize'),
  btnExport: $('btn-export'),
  exportFeedback: $('export-feedback'),
  toast: $('toast'),
};

const ENGINE_NOTES = {
  'bs-roformer':
    'BS-RoFormer-SW 6s（Band-Split RoPE Transformer）はボーカル・ギター・ベース・ドラム・その他を高解像度に分離する最新鋭モデルです（初回のみ約336MBをブラウザキャッシュ保存・2回目以降は即起動）。',
  ensemble:
    'デュアルAIアンサンブルは BS-RoFormer-SW 6s と HT-Demucs 6s の2つの異なる深層学習モデルを両方実行し、複素STFT位相整合融合することで単体モデルを超える最高クラスの分離精度を実現します（処理時間は約2倍）。',
  htdemucs:
    'HT-Demucs 6s AIは軽量・高速な6ステムモデルです（WebGPU約285MB / WASM約136MBを初回のみキャッシュ保存）。BS-RoFormer-SWより高速ですが、ギターやボーカルの緻密さはBS-RoFormer-SWが優位です。',
  dsp:
    '高速ローカルDSPモードはAIモデルを使わずSTFT-HPSSとステレオ定位フィルタで数秒処理します（オフライン簡易プレビュー用・高精度分離には BS-RoFormer-SW 6s をお選びください）。',
};

let toastTimer = null;
function showToast(msg, duration = 4200) {
  els.toast.textContent = msg;
  els.toast.classList.remove('hidden');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    els.toast.classList.add('hidden');
  }, duration);
}

function formatTime(sec) {
  const s = Math.max(0, sec || 0);
  const mins = Math.floor(s / 60);
  const rem = s - mins * 60;
  return `${String(mins).padStart(2, '0')}:${rem.toFixed(1).padStart(4, '0')}`;
}

async function refreshHardwareAndCacheBadges() {
  const hasWebGPU = await detectWebGPU();
  if (hasWebGPU) {
    els.hwBadge.textContent = 'WebGPU GPU加速 対応';
    els.hwBadge.classList.add('status-tag--ok');
  } else {
    els.hwBadge.textContent = 'WASM SIMD 推論対応';
  }

  const info = await getCachedModelsInfo();
  if (info.count > 0) {
    const names = [];
    if (info.hasRoformer) names.push('BS-RoFormer');
    if (info.hasDemucs) names.push('HT-Demucs');
    els.cacheBadge.textContent = `キャッシュ済: ${names.join(' + ') || 'AIモデル'}`;
    els.cacheBadge.classList.remove('status-tag--muted');
    els.cacheBadge.classList.add('status-tag--ok');
    els.btnClearCache.classList.remove('hidden');
  } else {
    els.cacheBadge.textContent = 'AIモデル 未キャッシュ';
    els.cacheBadge.classList.add('status-tag--muted');
    els.cacheBadge.classList.remove('status-tag--ok');
    els.btnClearCache.classList.add('hidden');
  }
}

/**
 * Ingest decoded AudioBuffer -> Resample to 44.1 kHz Stereo -> Run Pre-Analysis.
 */
async function processLoadedBuffer(audioBuffer, fileName) {
  mixer.stop();
  updatePlayButtonUI();
  els.sectionMixer.classList.add('hidden');
  els.exportFeedback.classList.add('hidden');

  currentFileName = fileName;
  els.loadedFileName.textContent = fileName;
  els.loadedFileMeta.textContent = '44.1 kHz ステレオ校正・事前解析中...';
  els.fileSummary.classList.remove('hidden');

  currentAudioData = await decodeAndResampleTo44100(audioBuffer);
  const dur = currentAudioData.left.length / TARGET_SAMPLE_RATE;
  const chLabel = currentAudioData.originalChannels === 1 ? 'Mono → Stereo' : `${currentAudioData.originalChannels}ch`;
  els.loadedFileMeta.textContent = `${formatTime(dur)} · ${(currentAudioData.originalSampleRate / 1000).toFixed(1)}kHz (${chLabel}) → 44.1kHz校正済`;

  runPreAnalysisAndRender();
  els.sectionAnalysis.classList.remove('hidden');
  els.sectionAnalysis.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

function runPreAnalysisAndRender() {
  if (!currentAudioData) return;
  const preset = els.precisionSelect.value;
  currentAnalysis = analyzeAudio(currentAudioData, preset);

  els.mLufs.textContent = `${currentAnalysis.integratedLUFS.toFixed(1)} LUFS`;
  els.mPeak.textContent = `${currentAnalysis.truePeakDb.toFixed(1)} dBTP`;
  els.mCrest.textContent = `${currentAnalysis.crestFactorDb.toFixed(1)} dB`;
  const monoTag = currentAnalysis.isEffectivelyMono ? ' (Mono)' : '';
  els.mStereo.textContent = `${currentAnalysis.stereoWidthPct}% / r=${currentAnalysis.stereoCorrelation}${monoTag}`;
  els.mBpm.textContent = currentAnalysis.estimatedBpm ? `${currentAnalysis.estimatedBpm} BPM` : '自由テンポ';
  els.mCentroid.textContent = `${currentAnalysis.spectralCentroidHz} Hz`;

  els.mHpr.textContent = `倍音 ${Math.round(currentAnalysis.harmonicRatio * 100)}% / 打撃 ${Math.round((1 - currentAnalysis.harmonicRatio) * 100)}%`;
  const silInfo =
    currentAnalysis.leadingSilenceSec > 0.25 || currentAnalysis.trailingSilenceSec > 0.25
      ? `前後無音 ${currentAnalysis.leadingSilenceSec}s / ${currentAnalysis.trailingSilenceSec}s 検出`
      : '全区間アクティブ信号';
  els.mSilence.textContent = silInfo;

  const { bands } = currentAnalysis;
  const setBand = (fillEl, valEl, pct) => {
    fillEl.style.width = `${Math.max(2, Math.min(100, pct))}%`;
    valEl.textContent = `${pct}%`;
  };
  setBand(els.bandSub, els.bandSubVal, bands.sub);
  setBand(els.bandBass, els.bandBassVal, bands.bass);
  setBand(els.bandLowmid, els.bandLowmidVal, bands.lowMid);
  setBand(els.bandPresence, els.bandPresenceVal, bands.presence);
  setBand(els.bandAir, els.bandAirVal, bands.air);

  renderOptimizationPlan(currentAnalysis.plan);
}

function renderOptimizationPlan(plan) {
  els.planStepsList.innerHTML = '';
  const engine = els.engineSelect.value;
  const steps = [...plan.steps];

  if (engine === 'ensemble') {
    steps.push({
      tag: 'デュアル融合',
      title: 'BS-RoFormer-SW × HT-Demucs 6s 複素STFT位相整合アンサンブル',
      detail: 'ボーカル・ギター・その他はBS-RoFormer-SW主導、ドラム・ベースは時間領域アタックに強いHT-Demucsと位相整合融合',
      active: true,
    });
  }

  for (const step of steps) {
    const li = document.createElement('li');
    li.className = 'plan-item';

    const badge = document.createElement('span');
    badge.className = `plan-tag ${step.active ? 'plan-tag--active' : ''}`;
    badge.textContent = step.tag;

    const body = document.createElement('div');
    const title = document.createElement('strong');
    title.textContent = step.title;
    const detail = document.createElement('span');
    detail.textContent = step.detail;

    body.appendChild(title);
    body.appendChild(detail);
    li.appendChild(badge);
    li.appendChild(body);
    els.planStepsList.appendChild(li);
  }
}

async function handleFileSelect(file) {
  if (!file) return;
  try {
    const ctx = mixer.ensureContext();
    const arrayBuf = await file.arrayBuffer();
    const decoded = await ctx.decodeAudioData(arrayBuf);
    await processLoadedBuffer(decoded, file.name);
  } catch (err) {
    console.error(err);
    showToast('音声ファイルのデコードに失敗しました。MP3 / WAV / M4A / FLAC 形式をお試しください。');
  }
}

async function handleLoadDemo() {
  try {
    const ctx = mixer.ensureContext();
    const demoBuf = generateDemoTrack(ctx, 14);
    await processLoadedBuffer(demoBuf, 'demo_5piece_band_112bpm.wav');
    showToast('5楽器サンプル音源を読み込み、事前解析を完了しました。');
  } catch (err) {
    console.error(err);
    showToast('サンプル音源の生成に失敗しました。');
  }
}

async function handleSeparate() {
  if (!currentAudioData || !currentAnalysis || isSeparating) return;

  const engine = els.engineSelect.value;
  isSeparating = true;
  currentAbortController = new AbortController();

  els.btnSeparate.disabled = true;
  els.engineSelect.disabled = true;
  els.precisionSelect.disabled = true;
  els.btnCancel.classList.remove('hidden');
  els.progressBay.classList.remove('hidden');
  els.progressFill.style.width = '2%';
  els.progressPercent.textContent = '2%';
  els.progressMessage.textContent = '分離エンジンを初期化中...';

  const onProgress = ({ percent, message }) => {
    const p = Math.max(0, Math.min(100, percent || 0));
    els.progressFill.style.width = `${p}%`;
    els.progressPercent.textContent = `${p}%`;
    if (message) els.progressMessage.textContent = message;
  };

  try {
    let result;
    if (engine === 'bs-roformer') {
      result = await separateWithBSRoFormer(currentAudioData, currentAnalysis, {
        preferWebGPU: true,
        onProgress,
        signal: currentAbortController.signal,
      });
      await refreshHardwareAndCacheBadges();
    } else if (engine === 'ensemble') {
      result = await separateWithDualEnsemble(currentAudioData, currentAnalysis, {
        preferWebGPU: true,
        onProgress,
        signal: currentAbortController.signal,
      });
      await refreshHardwareAndCacheBadges();
    } else if (engine === 'htdemucs') {
      result = await separateWithDemucsAI(currentAudioData, currentAnalysis, {
        preferWebGPU: true,
        onProgress,
        signal: currentAbortController.signal,
      });
      await refreshHardwareAndCacheBadges();
    } else {
      result = await separateWithLocalDSP(currentAudioData, currentAnalysis, {
        onProgress,
        signal: currentAbortController.signal,
      });
    }

    currentDiagnostics = computeSeparationDiagnostics(result.stems, [
      currentAudioData.left,
      currentAudioData.right,
    ]);

    mixer.loadStems(result.stems, [currentAudioData.left, currentAudioData.right]);
    els.separationMeta.textContent = `${result.backend} · 独立度 ${currentDiagnostics.isolationScore}% · ${result.elapsedSec}秒`;

    stemPeaks = {};
    for (const key of STEM_KEYS) {
      stemPeaks[key] = computeWaveformPeaks(result.stems[key][0], result.stems[key][1], 360);
    }

    buildStemRackUI();
    updateSelectionSummaryUI();
    els.timeTotal.textContent = formatTime(mixer.duration);
    els.timeCurrent.textContent = formatTime(0);
    els.exportFeedback.classList.add('hidden');
    els.sectionMixer.classList.remove('hidden');

    requestAnimationFrame(() => {
      redrawAllWaveforms();
      renderMasterMeter(els.masterMeter, { bins: null });
    });
    els.sectionMixer.scrollIntoView({ behavior: 'smooth', block: 'start' });
    showToast(`5パート分離が完了しました（分離独立度 ${currentDiagnostics.isolationScore}%）。`);
  } catch (err) {
    if (err?.name === 'AbortError') {
      els.progressMessage.textContent = '分離処理を中止しました。';
      showToast('分離処理を中止しました。');
    } else {
      console.error('Separation error:', err);
      els.progressMessage.textContent = `エラー: ${err.message || err}`;
      showToast(
        'AIモデルの読み込みまたは推論に失敗しました。メモリ不足や回線状況の場合は「HT-Demucs 6s AI（軽量）」または「高速ローカルDSP」をお試しください。',
        6500
      );
    }
  } finally {
    isSeparating = false;
    currentAbortController = null;
    els.btnSeparate.disabled = false;
    els.engineSelect.disabled = false;
    els.precisionSelect.disabled = false;
    els.btnCancel.classList.add('hidden');
  }
}

function buildStemRackUI() {
  els.stemsRack.innerHTML = '';
  stemCanvases = {};

  STEM_KEYS.forEach((key, idx) => {
    const meta = STEM_META[key];
    const sharePct = currentDiagnostics?.shares?.[key];
    const shareText = typeof sharePct === 'number' ? ` · ${sharePct}%` : '';

    const row = document.createElement('div');
    row.className = 'stem-row';
    row.id = `stem-row-${key}`;
    row.style.setProperty('--stem-color', meta.color);

    row.innerHTML = `
      <div class="stem-controls">
        <label class="stem-check-area" for="chk-${key}">
          <input class="stem-checkbox" type="checkbox" id="chk-${key}" data-stem="${key}" checked />
          <div class="stem-info">
            <div class="stem-name-line">
              <span class="stem-dot" aria-hidden="true"></span>
              <span class="stem-title">${meta.label}</span>
              <span class="stem-en">${meta.en} · ${idx + 1}${shareText}</span>
            </div>
            <p class="stem-desc">${meta.desc}</p>
          </div>
        </label>
        <div class="stem-subcontrols">
          <button class="solo-btn" type="button" id="solo-${key}" data-stem="${key}" title="${meta.label}のみを選択">S</button>
          <input class="gain-slider" type="range" id="gain-${key}" data-stem="${key}" min="0" max="150" value="100" aria-label="${meta.label} 音量" />
          <span class="gain-value mono" id="gain-val-${key}">100%</span>
        </div>
      </div>
      <div class="stem-waveform-wrap" data-stem="${key}" title="クリックまたはドラッグで再生位置を移動">
        <canvas class="stem-waveform" id="wave-${key}" height="68"></canvas>
      </div>
    `;

    els.stemsRack.appendChild(row);
    const canvas = row.querySelector(`#wave-${key}`);
    stemCanvases[key] = canvas;

    const chk = row.querySelector(`#chk-${key}`);
    chk.addEventListener('change', () => {
      mixer.setStemChecked(key, chk.checked);
      syncStemRowStates();
      updateSelectionSummaryUI();
      redrawAllWaveforms();
    });

    const soloBtn = row.querySelector(`#solo-${key}`);
    soloBtn.addEventListener('click', () => {
      const selected = mixer.getSelectedKeys();
      const alreadyExclusive = selected.length === 1 && selected[0] === key;
      for (const k of STEM_KEYS) {
        mixer.setStemChecked(k, alreadyExclusive ? true : k === key);
      }
      syncStemRowStates();
      updateSelectionSummaryUI();
      redrawAllWaveforms();
    });

    const slider = row.querySelector(`#gain-${key}`);
    const gainVal = row.querySelector(`#gain-val-${key}`);
    slider.addEventListener('input', () => {
      const pct = Number(slider.value);
      gainVal.textContent = `${pct}%`;
      mixer.setStemGain(key, pct / 100);
    });

    const wrap = row.querySelector('.stem-waveform-wrap');
    const seekFromEvent = (e) => {
      if (!mixer.hasStems()) return;
      const rect = wrap.getBoundingClientRect();
      const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
      const targetSec = ratio * mixer.duration;
      mixer.seek(targetSec);
      els.timeCurrent.textContent = formatTime(targetSec);
      redrawAllWaveforms();
    };

    let dragging = false;
    wrap.addEventListener('pointerdown', (e) => {
      dragging = true;
      wrap.setPointerCapture(e.pointerId);
      seekFromEvent(e);
    });
    wrap.addEventListener('pointermove', (e) => {
      if (dragging) seekFromEvent(e);
    });
    wrap.addEventListener('pointerup', () => {
      dragging = false;
    });
  });
}

function syncStemRowStates() {
  const selected = mixer.getSelectedKeys();
  for (const key of STEM_KEYS) {
    const checked = mixer.state[key].checked;
    const chk = $(`chk-${key}`);
    const row = $(`stem-row-${key}`);
    const soloBtn = $(`solo-${key}`);
    if (chk) chk.checked = checked;
    if (row) row.classList.toggle('is-unchecked', !checked);
    if (soloBtn) {
      soloBtn.classList.toggle('is-active', selected.length === 1 && selected[0] === key);
    }
  }
}

function updateSelectionSummaryUI() {
  const selected = mixer.getSelectedKeys();
  els.exportSelectedCount.textContent = `${selected.length} / ${STEM_KEYS.length} パート選択中`;
  els.exportSelectedTags.innerHTML = '';

  if (selected.length === 0) {
    const warn = document.createElement('span');
    warn.className = 'selected-empty';
    warn.textContent = 'パートが選択されていません。チェックボックスを1つ以上オンにしてください。';
    els.exportSelectedTags.appendChild(warn);
    els.btnExport.disabled = true;
  } else {
    for (const key of selected) {
      const meta = STEM_META[key];
      const tag = document.createElement('span');
      tag.className = 'selected-tag';
      tag.innerHTML = `<i style="background:${meta.color}"></i>${meta.label}`;
      els.exportSelectedTags.appendChild(tag);
    }
    els.btnExport.disabled = false;
  }
}

function redrawAllWaveforms() {
  if (!mixer.hasStems()) return;
  const progress = mixer.duration > 0 ? mixer.getCurrentTime() / mixer.duration : 0;
  for (const key of STEM_KEYS) {
    const canvas = stemCanvases[key];
    if (!canvas) continue;
    renderStemWaveform(canvas, stemPeaks[key], {
      color: STEM_META[key].color,
      checked: mixer.compareOriginal ? true : mixer.state[key].checked,
      progress,
    });
  }
}

function updatePlayButtonUI() {
  if (mixer.isPlaying) {
    els.iconPlay.classList.add('hidden');
    els.iconPause.classList.remove('hidden');
    els.btnPlayLabel.textContent = '一時停止';
  } else {
    els.iconPlay.classList.remove('hidden');
    els.iconPause.classList.add('hidden');
    els.btnPlayLabel.textContent = '選択パートを再生';
  }
}

function startAnimationLoop() {
  cancelAnimationFrame(rafId);
  const tick = () => {
    if (!mixer.isPlaying) {
      renderMasterMeter(els.masterMeter, { bins: null });
      return;
    }
    els.timeCurrent.textContent = formatTime(mixer.getCurrentTime());
    redrawAllWaveforms();
    renderMasterMeter(els.masterMeter, mixer.getMeterData());
    rafId = requestAnimationFrame(tick);
  };
  rafId = requestAnimationFrame(tick);
}

async function togglePlayPause() {
  if (!mixer.hasStems()) return;
  if (mixer.isPlaying) {
    mixer.pause();
    updatePlayButtonUI();
    renderMasterMeter(els.masterMeter, { bins: null });
  } else {
    if (!mixer.compareOriginal && mixer.getSelectedKeys().length === 0) {
      showToast('再生するパートを1つ以上チェックボックスで選択してください。');
      return;
    }
    await mixer.play();
    updatePlayButtonUI();
    startAnimationLoop();
  }
}

function applyPreset(presetName) {
  if (!mixer.hasStems()) return;
  const presets = {
    all: ['vocals', 'guitar', 'bass', 'drums', 'other'],
    karaoke: ['guitar', 'bass', 'drums', 'other'],
    'no-guitar': ['vocals', 'bass', 'drums', 'other'],
    'no-bass': ['vocals', 'guitar', 'drums', 'other'],
    rhythm: ['bass', 'drums'],
    'vocals-only': ['vocals'],
    none: [],
  };
  const target = new Set(presets[presetName] || []);
  for (const k of STEM_KEYS) {
    mixer.setStemChecked(k, target.has(k));
  }
  if (mixer.compareOriginal) {
    mixer.setCompareOriginal(false);
    els.btnCompare.setAttribute('aria-pressed', 'false');
  }
  syncStemRowStates();
  updateSelectionSummaryUI();
  redrawAllWaveforms();
}

function handleExport() {
  if (!mixer.hasStems()) return;
  try {
    const bitDepth = Number(els.exportBitdepth.value) || 24;
    const normalize = els.exportNormalize.checked;
    const info = exportSelectedStemsToFile(
      mixer.rawStems,
      mixer.state,
      currentFileName,
      { bitDepth, normalize }
    );
    const labels = info.selectedKeys.map((k) => STEM_META[k].label).join(' + ');
    els.exportFeedback.textContent = `書き出し完了: ${info.filename}（${info.sizeMb} MB・${labels}）`;
    els.exportFeedback.classList.remove('hidden');
    showToast(`${info.filename} をダウンロードしました。`);
  } catch (err) {
    showToast(err.message || '書き出しに失敗しました。');
  }
}

/* ==========================================================================
   Event Wiring
   ========================================================================== */
function init() {
  refreshHardwareAndCacheBadges();

  mixer.onEnded = () => {
    updatePlayButtonUI();
    els.timeCurrent.textContent = formatTime(0);
    redrawAllWaveforms();
    renderMasterMeter(els.masterMeter, { bins: null });
  };

  els.dropzone.addEventListener('click', () => els.fileInput.click());
  els.dropzone.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      els.fileInput.click();
    }
  });
  els.fileInput.addEventListener('change', (e) => {
    const file = e.target.files?.[0];
    if (file) handleFileSelect(file);
    els.fileInput.value = '';
  });

  els.dropzone.addEventListener('dragover', (e) => {
    e.preventDefault();
    els.dropzone.classList.add('is-dragover');
  });
  els.dropzone.addEventListener('dragleave', () => {
    els.dropzone.classList.remove('is-dragover');
  });
  els.dropzone.addEventListener('drop', (e) => {
    e.preventDefault();
    els.dropzone.classList.remove('is-dragover');
    const file = e.dataTransfer?.files?.[0];
    if (file) handleFileSelect(file);
  });

  els.btnLoadDemo.addEventListener('click', handleLoadDemo);

  els.btnClearCache.addEventListener('click', async () => {
    await releaseRoformerSession();
    await clearModelCache();
    await refreshHardwareAndCacheBadges();
    showToast('キャッシュ済みのAIモデルを削除しました。');
  });

  els.precisionSelect.addEventListener('change', () => {
    if (!currentAnalysis) return;
    currentAnalysis.plan = buildOptimizationPlan({
      ...currentAnalysis,
      maxDcOffset: currentAnalysis.dcOffset.max,
      isDenseMidMix: currentAnalysis.bands.lowMid + currentAnalysis.bands.presence > 58,
      isPercussiveHeavy:
        currentAnalysis.transientDensity > 0.52 || currentAnalysis.harmonicRatio < 0.55,
      precisionPreset: els.precisionSelect.value,
    });
    renderOptimizationPlan(currentAnalysis.plan);
  });

  els.engineSelect.addEventListener('change', () => {
    const eng = els.engineSelect.value;
    els.engineNote.textContent = ENGINE_NOTES[eng] || '';
    if (currentAnalysis) {
      renderOptimizationPlan(currentAnalysis.plan);
    }
  });

  els.btnSeparate.addEventListener('click', handleSeparate);
  els.btnCancel.addEventListener('click', () => {
    currentAbortController?.abort();
  });

  els.btnPlay.addEventListener('click', togglePlayPause);
  els.btnStop.addEventListener('click', () => {
    mixer.stop();
    updatePlayButtonUI();
    els.timeCurrent.textContent = formatTime(0);
    redrawAllWaveforms();
    renderMasterMeter(els.masterMeter, { bins: null });
  });

  els.btnLoop.addEventListener('click', () => {
    const next = !mixer.loop;
    mixer.setLoop(next);
    els.btnLoop.setAttribute('aria-pressed', String(next));
  });

  els.btnCompare.addEventListener('click', () => {
    const next = !mixer.compareOriginal;
    mixer.setCompareOriginal(next);
    els.btnCompare.setAttribute('aria-pressed', String(next));
    redrawAllWaveforms();
  });

  document.querySelectorAll('.chip-btn[data-preset]').forEach((btn) => {
    btn.addEventListener('click', () => applyPreset(btn.dataset.preset));
  });

  els.btnExport.addEventListener('click', handleExport);

  window.addEventListener('resize', () => {
    if (mixer.hasStems()) redrawAllWaveforms();
  });

  window.addEventListener('keydown', (e) => {
    if (!mixer.hasStems()) return;
    const tag = e.target?.tagName;
    if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') return;

    if (e.code === 'Space') {
      e.preventDefault();
      togglePlayPause();
    } else if (e.key >= '1' && e.key <= '5') {
      const key = STEM_KEYS[Number(e.key) - 1];
      mixer.setStemChecked(key, !mixer.state[key].checked);
      syncStemRowStates();
      updateSelectionSummaryUI();
      redrawAllWaveforms();
    } else if (e.key.toLowerCase() === 'm') {
      const next = !mixer.compareOriginal;
      mixer.setCompareOriginal(next);
      els.btnCompare.setAttribute('aria-pressed', String(next));
      redrawAllWaveforms();
    }
  });
}

init();
