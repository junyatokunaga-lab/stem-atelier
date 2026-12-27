# Stem Atelier — 事前音響解析ベース 5パート高精度音源分離スタジオ

アップロードした音源を事前に音響解析して処理パラメータを最適化し、**ボーカル・ギター・ベース・ドラム・その他**の5パートへ超高精度分離するブラウザ完結型 Web アプリケーションです。

> **Live Demo (GitHub Pages):** https://junyatokunaga-lab.github.io/stem-atelier/

## 分離エンジン（4種類から選択可能）

1. **BS-RoFormer-SW 6s AI（標準・最高精度・推奨）**
   - Band-Split RoPE Transformer 6ステムモデル（`jarredou/BS-ROFO-SW-Fixed`, ONNX WebGPU/WASM 対応版）を採用。従来の HT-Demucs 6s と比較してボーカル・ギター・ピアノ/その他の分離 SDR が大幅に高く、楽器間の被りを極小化します。
   - モデル（約 336 MB）は初回のみブラウザの Cache Storage に保存され、2回目以降はオフラインでも即起動します。
2. **デュアルAIアンサンブル（BS-RoFormer-SW 6s × HT-Demucs 6s・極限精度）**
   - 周波数領域の Band-Split RoPE Transformer（BS-RoFormer-SW 6s）と、時間＋周波数ハイブリッド U-Net Transformer（HT-Demucs 6s）の両方を実行し、**位相整合複素 STFT 融合**によって単体モデルを上回る極限精度を引き出します。
   - ボーカル・ギター・その他は BS-RoFormer-SW を主導重みとし、ドラム・ベースは時間領域アタックに強い HT-Demucs を事前解析結果に応じて動的ブレンドします。
3. **HT-Demucs 6s AI（標準AI・軽量）**
   - 軽量・高速に動作する 6 ステムモデル（WebGPU 約 285 MB / WASM 約 136 MB）。
4. **高速ローカル DSP（オフライン簡易プレビュー用）**
   - モデルダウンロード不要で数秒処理できる STFT-HPSS＋パワーウィーナー分離モード。

## 事前音響解析 & 後処理による高精度化パイプライン

- **44.1 kHz ステレオ校正・DCオフセット除去・20Hz ゼロ位相サブソニックカット**
- **ITU-R BS.1770-4 K-weighted 統合ラウドネス (LUFS) & トゥルーピーク校正**（モデル学習最適帯 `-14 LUFS / -1.2 dBTP` へ事前正規化し、分離後に完全復元）
- **前後無音境界検出 & 適応 COLA コサイン窓オーバーラップ（25% / 37.5% / 50%）**
- **時間不変シフトアンサンブル（Shift-TTA 最大3パス平均）**
- **周波数領域 STFT クロスブリード抑制 & ゼロ位相帯域整理**（ボーカル/ギターの低域被りやベースの高域被りを位相歪みゼロで除去し、無音区間のゴースト被りを STFT ビン単位で減衰）

## その他の機能

- **チェックボックス選択による同期マルチトラック再生**：5パートのチェックボックスをオン/オフするだけで、再生を止めずにサンプル同期・クリックレスで試聴可能（個別 Solo、音量トリム、波形クリックシーク、原音 A/B 比較、クイックプリセット対応）。
- **選択パートの1ファイル書き出し**：チェックボックスで選択したパートのみをミックスし、ソフトリミッター／任意ピーク正規化（`-0.3 dBFS`）を適用して **24-bit / 16-bit ロスレス WAV（44.1 kHz Stereo）** としてダウンロードできます。

## ライセンス・クレジット

- 本リポジトリのコード: MIT License
- AI分離モデル:
  - [lucidrains/BS-RoFormer](https://github.com/lucidrains/BS-RoFormer) / [elicwhite/bs-roformer-sw-6stem-onnx](https://huggingface.co/elicwhite/bs-roformer-sw-6stem-onnx) (MIT License)
  - [facebookresearch/demucs](https://github.com/facebookresearch/demucs) (`htdemucs_6s`, MIT License) / [kramp/htdemucs-6s-webgpu-onnx](https://huggingface.co/kramp/htdemucs-6s-webgpu-onnx), [StemSplitio/htdemucs-6s-onnx](https://huggingface.co/StemSplitio/htdemucs-6s-onnx)
