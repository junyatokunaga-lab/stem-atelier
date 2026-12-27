# Stem Atelier — 事前音響解析ベース 5パート高精度音源分離スタジオ

アップロードした音源を事前に音響解析して処理パラメータを最適化し、**ボーカル・ギター・ベース・ドラム・その他**の5パートへ分離するブラウザ完結型 Web アプリケーションです。

> **Live Demo (GitHub Pages):** https://junyatokunaga-lab.github.io/stem-atelier/

## 主な機能

1. **5パート音源分離（ボーカル / ギター / ベース / ドラム / その他）**
   - **HT-Demucs 6s AI エンジン（標準・推奨）**: Meta の Hybrid Transformer Demucs 6-stem ONNX モデル（`drums`, `bass`, `other`, `vocals`, `guitar`, `piano`）を `onnxruntime-web`（WebGPU / WASM SIMD 自動切替）でブラウザ内推論。`other + piano` を「その他」へ統合し、5パートを出力します。モデルは初回のみブラウザの Cache Storage に保存され、2回目以降はオフラインでも高速起動します。
   - **高速ローカル DSP エンジン**: 事前解析プロファイル連動の STFT-HPSS（ハーモニック・パーカッシブ分離）＋ステレオ定位適応ウィーナーフィルタにより、モデルダウンロード不要で数秒で5パート分離が可能です。
2. **事前音響解析による極限精度最適化パイプライン**
   - 音源読み込み直後に以下を自動解析し、音源ごとの最適プランを自動構築します：
     - **44.1 kHz ステレオ校正 & 位相相関診断**（モノラル検出・逆相警告）
     - **DCオフセット除去 & 20Hz サブソニック整理**（STFT 低域歪み防止）
     - **ITU-R BS.1770-4 K-weighted 統合ラウドネス (LUFS) & トゥルーピーク校正**（モデル学習最適レンジ `-14 LUFS / -1.2 dBTP` へ事前正規化し、分離後に完全復元）
     - **前後無音境界検出**（アクティブ区間のみ推論）
     - **5帯域スペクトル分布・過渡応答密度・倍音/打撃比・推定 BPM 解析**
     - **適応 COLA コサイン窓オーバーラップ（25% / 37.5% / 50%）**
     - **時間不変シフトアンサンブル（Shift-TTA 最大3パス平均）**
     - **ゼロ位相ブリード抑制 & 残差エネルギー保存**（位相歪みゼロで被りを抑えつつ、全パート合算時の原音質感を保持）
3. **チェックボックスによる同期マルチトラック再生**
   - 分離した5パートそれぞれのチェックボックスをオン/オフするだけで、再生を止めずにリアルタイム・サンプル同期で試聴可能（クリックノイズ防止 16ms ランプ）。
   - 個別 Solo (`S`)、音量トリム、波形クリックシーク、ループ再生、原音 A/B 比較、クイックプリセット（カラオケ・ギター抜き等）に対応。
4. **選択パートの1ファイル書き出しダウンロード**
   - チェックボックスで選択したパートのみをミックスし、ソフトリミッター／任意ピーク正規化（`-0.3 dBFS`）を適用して **1つのロスレス WAV ファイル（24-bit / 16-bit PCM, 44.1 kHz Stereo）** として書き出せます。

## ローカル起動方法

ビルド不要の静的 ES Modules 構成です。任意の静的 HTTP サーバーで起動できます：

```bash
python3 -m http.server 8080
# http://localhost:8080 をブラウザで開く
```

## ライセンス・クレジット

- 本リポジトリのコード: MIT License
- AI分離モデル: [facebookresearch/demucs](https://github.com/facebookresearch/demucs) (`htdemucs_6s`, MIT License) / ONNX Web 変換版 ([kramp/htdemucs-6s-webgpu-onnx](https://huggingface.co/kramp/htdemucs-6s-webgpu-onnx), [StemSplitio/htdemucs-6s-onnx](https://huggingface.co/StemSplitio/htdemucs-6s-onnx))
