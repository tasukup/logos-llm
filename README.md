# logos-llm

Rust による**完全フルスクラッチ（外部 ML フレームワーク不使用）**の LLM 推論・分散実行エンジン自作プロジェクトです。  
**Apple Silicon（Mac M4 / 16GB）** と **Intel Mac（`king@mini`）** の 2 台の資源をフル活用し、オープンウェイトモデル（**Qwen 系 / DeepSeek-R1-Distill-Qwen 系**）を自作 Rust エンジンで直接駆動させ、即戦力のローカル LLM 基盤を構築します。  
また、開発の全顛末・設計判断・ベンチマーク結果は GitHub と **Qiita** で詳細に公開します。

## プロジェクト方針

- **完全フルスクラッチ**：PyTorch / candle / burn などの ML フレームワークに依存せず、モデルローダ・トークナイザ・テンソル演算・Transformer 推論・分散通信プロトコルまで Rust で直接実装する。
- **即戦力優先のアプローチ**：
  - オープンウェイト（Qwen / DeepSeek-R1-Distill-Qwen 等）を自作エンジンで高品質・高速に動かす。
  - 基本入力元として **Gemini からの連携入力**（CLI / stdin / JSON / ローカル HTTP API）を前提に設計する。
  - 将来的なハードウェア刷新後、同一エンジンを基盤にゼロからの事前学習（Pretraining）へ拡張する。
- **2 台構成のフル活用（Mac M4 × Intel Mac `king@mini`）**：
  - `aarch64-apple-darwin`（M4 / NEON・Metal）と `x86_64-apple-darwin`（`king@mini` / AVX2）の双方でビルド・最適化。
  - 単機運用にとどまらず、**LAN 経由の分散推論（Pipeline Parallelism：層分割によるメモリ合算）** や、**役割分担（M4＝メイン推論 / `king@mini`＝量子化変換・RAG・Embedding・補助モデル）** で 2 台の資源を使い切る。
- **開発記録と Qiita 発信**：
  - 日次の設計・検証ログは `docs/devlog/` に蓄積。
  - 節目ごとの詳細な技術記事・顛末記は `docs/qiita/` で構成・執筆し、Qiita へ投稿する。

## 開発記録（Devlog）

- [000: プロジェクト始動・方針決定](docs/devlog/000-kickoff.md)（2026-12-27）
- [001: 頭脳戦略とターゲットアーキテクチャ決定](docs/devlog/001-architecture-decision.md)（2026-12-27）
- [002: Intel Mac (`king@mini`) フル活用設計と Qiita 発信計画](docs/devlog/002-king-mini-and-qiita-plan.md)（2026-12-27）
- [003: Phase 1 & 2 完了 — 実モデル DeepSeek-R1-Distill-Qwen-1.5B 読み込み＆BPE 往復検証](docs/devlog/003-phase1-phase2-verified.md)（2026-12-27）
- [004: Phase 3 達成 — 依存ゼロの自作 Rust エンジンで DeepSeek-R1 が初めて喋った日（11.11 tok/s）](docs/devlog/004-phase3-first-words-deepseek-r1.md)（2026-12-27）
- [005: ゼロ依存ローカル HTTP API & 内蔵 Web コックピット UI（`logos serve`）](docs/devlog/005-web-cockpit-and-http-api.md)（2026-12-27）
- [006: Mac M4 × Intel Mac (`king@mini`) 異種アーキテクチャ LAN 分散推論達成](docs/devlog/006-distributed-m4-king-mini.md)（2026-12-27）
- [007: `Qwen2.5-7B-Instruct` 7B 分散稼働・Q8_0/Q4_0 量子化・Qiita ドラフト第1回完成](docs/devlog/007-qwen25-7b-distributed-and-quantization.md)（2026-12-27）
- [008: NEON `SDOT` + AVX2 `VPMADDUBSW` + `Accelerate` FFI 爆速化（1.5B 30.5 tok/s / 7B 分散 3.39 tok/s）](docs/devlog/008-simd-sdot-avx2-accelerate-speedup.md)（2026-12-27）

## Qiita 公開記事

- **第1回（公開済み）**：[外部クレート依存ゼロの Rust で LLM を自作し、Apple M4 と Intel Mac (Debian Linux) で LAN 分散推論した全記録](https://qiita.com/tasukup/items/d22fccb4a196e051c3a5)（2026-12-27）
- 記事構成・下書き管理：[docs/qiita/README.md](docs/qiita/README.md)

## ロードマップ

詳細は [docs/ROADMAP.md](docs/ROADMAP.md) を参照してください。
