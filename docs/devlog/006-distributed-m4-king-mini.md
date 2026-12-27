# Devlog 006: Mac M4 × Intel Mac (`king@mini`) 異種アーキテクチャ LAN 分散推論（Pipeline Parallelism）達成

- **日付**: 2026-12-27

## 達成事項

外部クレート依存 **ゼロ** の自作 TCP バイナリプロトコル（[distributed.rs](../../crates/logos-core/src/distributed.rs)）により、**Apple Silicon（macOS / `aarch64`）** と **Intel Mac mini（Debian 12 / `x86_64` / カスタムカーネル `Linux 7.4.0-mini-hacks+`）** の 2 台を LAN で接続し、1 つの `DeepSeek-R1-Distill-Qwen-1.5B`（28 層）を層分割して分散推論することに成功した。

## 設計ポイント
- **1 トークンあたり通信量わずか 12 KB**：Master（M4）が `embed_tokens` + `Layer 0..20` + `final_norm` + `lm_head` を持ち、Worker（`king@mini`）が `Layer 20..28` とその KV Cache のみを保持。境界の隠れ状態（`1536 × f32 = 6,144 bytes`）のみを `TCP_NODELAY` で往復転送する。
- **遅延ロードによる実メモリ分割**：Worker 側は `.safetensors` から担当層（8 層分）のみを **0.53 秒** で読み込むため、将来 7B〜14B クラスを **M4（16 GiB）＋ `king@mini`（15 GiB）＝ 31 GiB 合算メモリ** で動かす基盤がそのまま整った。

## 3 パターン実測ベンチマーク（`DeepSeek-R1-Distill-Qwen-1.5B` / BF16 / 純粋 Rust）

| 構成 | OS / CPU アーキテクチャ | 担当層 | ロード時間 | Prefill | Decode |
| :--- | :--- | :--- | ---: | ---: | ---: |
| **Mac M4 単体** | macOS / `aarch64` (10 threads) | 0..28 (28層) | 3.09 s | 11.39 tok/s | **11.11 tok/s** |
| **`king@mini` 単体** | Debian 12 / `x86_64` AVX2+FMA (4 threads) | 0..28 (28層) | 2.68 s | 5.58 tok/s | **5.06 tok/s** |
| **M4 × `king@mini` 分散** | **macOS `arm64` + Linux `x86_64` (LAN TCP)** | **M4: 0..20 / mini: 20..28** | **M4 2.43s + mini 0.53s** | **5.13 tok/s** | **5.83 tok/s** |

## 正当性検証
- 同一プロンプト（`"1 + 2 * 3 はいくつですか？日本語で簡潔に答えてください。"` / Greedy）で、Mac M4 単体と M4 × `king@mini` 分散推論の 80 トークン出力が **100% 完全一致** することを確認。
- Web コックピット（`logos serve --worker mini:9000 --split 20`）も分散モードに対応し、サイドバーに `worker: mini:9000` と層配分を表示。

## 次のアクション
- 31 GiB 合算メモリを活かし、日本語精度が段違いに高い **7B クラスモデル**（`Qwen2.5-7B-Instruct` または `DeepSeek-R1-Distill-Qwen-7B`）の分散稼働、あるいは 4bit 量子化＋SIMD 高速化（Phase 4）へ進む。
