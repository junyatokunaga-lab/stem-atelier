/**
 * Sample-Accurate Multi-Stem Web Audio Mixer & Synchronized Player
 *
 * Plays any checkbox-selected subset of the 5 separated stems in exact
 * sample synchronization using a shared AudioContext timeline, with
 * click-free 15ms gain ramps whenever checkboxes or sliders change live.
 */

import { TARGET_SAMPLE_RATE } from './dsp-utils.js';

export const STEM_KEYS = ['vocals', 'guitar', 'bass', 'drums', 'other'];

export const STEM_META = {
  vocals: {
    id: 'vocals',
    label: 'ボーカル',
    en: 'Vocals',
    desc: 'リード・コーラス・声帯成分',
    color: '#D94F30',
    softBg: 'rgba(217, 79, 48, 0.10)',
  },
  guitar: {
    id: 'guitar',
    label: 'ギター',
    en: 'Guitar',
    desc: 'エレキ・アコースティックギター',
    color: '#C97B16',
    softBg: 'rgba(201, 123, 22, 0.11)',
  },
  bass: {
    id: 'bass',
    label: 'ベース',
    en: 'Bass',
    desc: 'エレクトリック・シンセベース',
    color: '#235789',
    softBg: 'rgba(35, 87, 137, 0.10)',
  },
  drums: {
    id: 'drums',
    label: 'ドラム',
    en: 'Drums',
    desc: 'キック・スネア・ハイハット・打楽器',
    color: '#1F7A63',
    softBg: 'rgba(31, 122, 99, 0.10)',
  },
  other: {
    id: 'other',
    label: 'その他',
    en: 'Other',
    desc: 'ピアノ・シンセ・ストリングス等',
    color: '#5A5E72',
    softBg: 'rgba(90, 94, 114, 0.11)',
  },
};

export class MultiStemMixer {
  constructor() {
    this.ctx = null;
    this.masterGain = null;
    this.analyser = null;
    this.duration = 0;

    this.originalBuffer = null;
    this.stemBuffers = {}; // key -> AudioBuffer
    this.rawStems = {}; // key -> [Float32Array, Float32Array]

    // State per stem
    this.state = {};
    for (const k of STEM_KEYS) {
      this.state[k] = { checked: true, gain: 1.0 };
    }

    this.compareOriginal = false;
    this.loop = false;
    this.isPlaying = false;
    this.offsetSec = 0;
    this.startedAtCtxTime = 0;

    this.activeSources = {}; // key | 'original' -> { source, gainNode }
    this.onEnded = null;
    this.freqBins = null;
    this.timeBins = null;
  }

  ensureContext() {
    if (!this.ctx) {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      this.ctx = new AudioCtx({ sampleRate: TARGET_SAMPLE_RATE });
      this.masterGain = this.ctx.createGain();
      this.masterGain.gain.value = 1.0;

      this.analyser = this.ctx.createAnalyser();
      this.analyser.fftSize = 256;
      this.analyser.smoothingTimeConstant = 0.78;
      this.freqBins = new Uint8Array(this.analyser.frequencyBinCount);
      this.timeBins = new Float32Array(this.analyser.fftSize);

      this.masterGain.connect(this.analyser);
      this.analyser.connect(this.ctx.destination);
    }
    return this.ctx;
  }

  /**
   * Load raw Float32Array stereo stems + original mix into AudioBuffers.
   */
  loadStems(stemsMap, originalMixPair) {
    this.stop();
    const ctx = this.ensureContext();
    const n = originalMixPair[0].length;
    this.duration = n / TARGET_SAMPLE_RATE;
    this.rawStems = stemsMap;

    const toAudioBuffer = (pair) => {
      const buf = ctx.createBuffer(2, pair[0].length, TARGET_SAMPLE_RATE);
      buf.copyToChannel(pair[0], 0);
      buf.copyToChannel(pair[1], 1);
      return buf;
    };

    this.originalBuffer = toAudioBuffer(originalMixPair);
    this.stemBuffers = {};
    for (const k of STEM_KEYS) {
      this.stemBuffers[k] = toAudioBuffer(stemsMap[k]);
      this.state[k] = { checked: true, gain: 1.0 };
    }
    this.compareOriginal = false;
    this.offsetSec = 0;
  }

  hasStems() {
    return Boolean(this.stemBuffers.vocals);
  }

  getSelectedKeys() {
    return STEM_KEYS.filter((k) => this.state[k].checked);
  }

  setStemChecked(key, checked) {
    if (!this.state[key]) return;
    this.state[key].checked = Boolean(checked);
    this._syncGains();
  }

  setStemGain(key, gain) {
    if (!this.state[key]) return;
    this.state[key].gain = Math.max(0, Math.min(1.5, gain));
    this._syncGains();
  }

  setCompareOriginal(flag) {
    this.compareOriginal = Boolean(flag);
    this._syncGains();
  }

  setLoop(flag) {
    this.loop = Boolean(flag);
    for (const entry of Object.values(this.activeSources)) {
      if (entry?.source) {
        entry.source.loop = this.loop;
      }
    }
  }

  /**
   * Compute effective gain for a stem or original reference.
   */
  _effectiveStemGain(key) {
    if (this.compareOriginal) return 0;
    const st = this.state[key];
    return st && st.checked ? st.gain : 0;
  }

  _syncGains() {
    if (!this.ctx || !this.isPlaying) return;
    const now = this.ctx.currentTime;
    const rampSec = 0.016;

    for (const k of STEM_KEYS) {
      const node = this.activeSources[k]?.gainNode;
      if (node) {
        const target = this._effectiveStemGain(k);
        node.gain.cancelScheduledValues(now);
        node.gain.setValueAtTime(node.gain.value, now);
        node.gain.linearRampToValueAtTime(target, now + rampSec);
      }
    }

    const origNode = this.activeSources.original?.gainNode;
    if (origNode) {
      const target = this.compareOriginal ? 1.0 : 0.0;
      origNode.gain.cancelScheduledValues(now);
      origNode.gain.setValueAtTime(origNode.gain.value, now);
      origNode.gain.linearRampToValueAtTime(target, now + rampSec);
    }
  }

  async play(fromSec = null) {
    if (!this.hasStems()) return;
    const ctx = this.ensureContext();
    if (ctx.state === 'suspended') {
      await ctx.resume();
    }

    if (fromSec !== null) {
      this.offsetSec = Math.max(0, Math.min(this.duration - 0.01, fromSec));
    } else if (this.offsetSec >= this.duration - 0.02) {
      this.offsetSec = 0;
    }

    this._teardownSources();

    const startAt = ctx.currentTime + 0.02;
    const startOffset = this.offsetSec;
    this.startedAtCtxTime = startAt - startOffset;
    this.isPlaying = true;

    const attach = (id, buffer, initialGain) => {
      const source = ctx.createBufferSource();
      source.buffer = buffer;
      source.loop = this.loop;
      const gainNode = ctx.createGain();
      gainNode.gain.setValueAtTime(initialGain, startAt);
      source.connect(gainNode);
      gainNode.connect(this.masterGain);
      source.start(startAt, startOffset);
      this.activeSources[id] = { source, gainNode };
      return source;
    };

    let primarySource = null;
    for (const k of STEM_KEYS) {
      const src = attach(k, this.stemBuffers[k], this._effectiveStemGain(k));
      if (!primarySource) primarySource = src;
    }
    attach('original', this.originalBuffer, this.compareOriginal ? 1.0 : 0.0);

    if (primarySource) {
      primarySource.onended = () => {
        if (!this.isPlaying || this.loop) return;
        const pos = this.getCurrentTime();
        if (pos >= this.duration - 0.08) {
          this.isPlaying = false;
          this.offsetSec = 0;
          this._teardownSources();
          this.onEnded?.();
        }
      };
    }
  }

  pause() {
    if (!this.isPlaying) return;
    this.offsetSec = this.getCurrentTime();
    this.isPlaying = false;
    this._teardownSources();
  }

  stop() {
    this.isPlaying = false;
    this.offsetSec = 0;
    this._teardownSources();
  }

  async seek(sec) {
    const clamped = Math.max(0, Math.min(this.duration, sec));
    this.offsetSec = clamped;
    if (this.isPlaying) {
      await this.play(clamped);
    }
  }

  getCurrentTime() {
    if (!this.isPlaying || !this.ctx || this.duration <= 0) {
      return this.offsetSec;
    }
    const elapsed = Math.max(0, this.ctx.currentTime - this.startedAtCtxTime);
    if (this.loop) {
      return elapsed % this.duration;
    }
    return Math.min(this.duration, elapsed);
  }

  /**
   * Read real-time master peak level (0..1) and FFT frequency bars for metering.
   */
  getMeterData() {
    if (!this.analyser || !this.isPlaying) {
      return { rms: 0, peak: 0, bins: null };
    }
    this.analyser.getByteFrequencyData(this.freqBins);
    this.analyser.getFloatTimeDomainData(this.timeBins);
    let sumSq = 0;
    let peak = 0;
    for (let i = 0; i < this.timeBins.length; i++) {
      const v = Math.abs(this.timeBins[i]);
      sumSq += v * v;
      if (v > peak) peak = v;
    }
    const rms = Math.sqrt(sumSq / this.timeBins.length);
    return { rms, peak, bins: this.freqBins };
  }

  _teardownSources() {
    for (const entry of Object.values(this.activeSources)) {
      if (entry?.source) {
        entry.source.onended = null;
        try {
          entry.source.stop();
        } catch {
          // already stopped
        }
        try {
          entry.source.disconnect();
        } catch {
          // ignore
        }
      }
      if (entry?.gainNode) {
        try {
          entry.gainNode.disconnect();
        } catch {
          // ignore
        }
      }
    }
    this.activeSources = {};
  }
}
