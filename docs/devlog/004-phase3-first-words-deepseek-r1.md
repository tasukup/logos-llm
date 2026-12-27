# Devlog 004: Phase 3 達成 — 依存ゼロの自作 Rust エンジンで DeepSeek-R1 が初めて喋った日

- **日付**: 2026-12-27
- **コミット環境**: Apple M4（10-core / 16GB / `aarch64-apple-darwin` / `rustc 1.101.0`）

## マイルストーン達成

外部クレート依存 **ゼロ（`Cargo.toml` の `[dependencies]` 完全空）** で実装したフルスクラッチ Rust Transformer エンジン（`logos-core`）が、実物の **`DeepSeek-R1-Distill-Qwen-1.5B`**（339 テンソル / 17.8 億パラメータ / BF16 3.39 GiB）を読み込み、初回実行で日本語による段階的推論（`<think> ... </think>`）と正答生成に成功した。

## 実装したコア機構（[model.rs](../../crates/logos-core/src/model.rs)）
- **BF16 コンパクト重み保持（`Bf16Matrix`）**：`f32` 展開せず `Vec<u16>` のまま保持し、メモリ使用量を約 3.4 GiB に抑制
- **マルチスレッド並列 `matvec_bf16`**：`std::thread::scope` による行分割並列化＋4 要素アンロール
- **Qwen2 / DeepSeek-R1 互換アーキテクチャ**：
  - `RMSNorm`
  - Split-half `RoPE`（`rope_theta = 10000.0`）
  - `Grouped-Query Attention`（12 Q heads / 2 KV heads、`q/k/v_proj.bias` 対応）＋インクリメンタル `KV Cache`
  - `SwiGLU` MLP
  - `StreamDecoder`（BPE で分断されたマルチバイト日本語 UTF-8 文字を綺麗にバッファリング出力）
  - Greedy / Temperature + Top-p サンプリング（xorshift64*）

## 初回実測ベンチマーク（Mac M4 / 10 threads / 純粋 Rust CPU 初版）

```bash
./target/release/logos generate models/deepseek-r1-distill-qwen-1.5b \
  "1 + 2 * 3 はいくつですか？日本語で簡潔に答えてください。" --max-tokens 80
```

- **モデルロード時間**: `3.09 s`（28 層・3.39 GiB）
- **Prefill 速度**: `11.39 tok/s`（28 tokens）
- **Decode 速度**: `11.11 tok/s`（80 tokens）
- **生成出力**:
  - `<think>` 内で乗算優先（`2 * 3 = 6`, `1 + 6 = 7`）を推論し、`</think>` 後に `1 + 2 × 3 は \boxed{7` と正答。

SIMD 命令や Metal GPU、4bit 量子化を一切使っていない「純粋 Rust 基準実装」の時点で、すでに人間の読書速度を上回る **11.1 tok/s** に到達した。ここをベースラインとして、次フェーズ以降の高速化（NEON / AVX2 / 量子化 / Metal）および `king@mini` 連携（クロスベンチマーク・分散推論・Web コックピット UI）の伸び幅を計測していく。
