# Devlog 007: `Qwen2.5-7B-Instruct` 31 GiB 分散稼働・Q8_0/Q4_0 量子化・Qiita ドラフト第1回完成

- **日付**: 2026-12-27

## 達成事項

### 1. マルチシャード `.safetensors` 遅延ローダ & ChatML 自動判別
- `SafetensorsStore` を実装し、`model.safetensors` 単一ファイルと `model.safetensors.index.json` マルチシャードの双方をシームレスに扱えるようにした。
- `Tokenizer::detect_chat_format()` により、`DeepSeek-R1`（`<｜User｜>` / `<think>`）と `Qwen2.5`（ChatML `<|im_start|>`）を自動判別。Web コックピット UI もモデル種別に応じて `<think>` ボックス表示を自動切替。

### 2. Phase 4 オンザフライ量子化（`Q8_0` / `Q4_0`）実測（`DeepSeek-R1-Distill-Qwen-1.5B` / Mac M4）
- **BF16**: `3,390 MiB` | `11.11 tok/s`
- **Q8_0**: **`2,101 MiB (-38%)`** | **`12.10 tok/s`**（ロード＋量子化 `2.54 s`、精度劣化なし・最速）
- **Q4_0**: **`1,365 MiB (-60%)`** | `8.25 tok/s`（ロード＋量子化 `3.12 s`）

### 3. `Qwen2.5-7B-Instruct`（76 億パラメータ）M4 × `king@mini` 異種アーキテクチャ分散稼働
- **Mac M4（Layer 0..15 / `Q8_0`）**: `5,375 MiB`（`9.07 s`）
- **`king@mini`（Layer 15..28 / `Q8_0`）**: `3,250 MiB`（`8.92 s`）
- **速度**: Prefill `0.70 tok/s` / Decode `0.71 tok/s`
- **品質**: 日本語プロンプトに対し英語・中国語の混入ゼロで自然な日本語回答を生成。

### 4. Qiita 顛末記 第1回ドラフト完成
- [docs/qiita/01-rust-zero-dep-llm-m4-intel-mac.md](../qiita/01-rust-zero-dep-llm-m4-intel-mac.md) に、プロジェクト始動から 7B 分散稼働・量子化実測値までの全顛末を執筆完了。
