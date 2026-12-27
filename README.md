# logos-llm

Rust による**完全フルスクラッチ（外部 ML フレームワーク不使用）**の LLM 推論・拡張エンジン自作プロジェクトです。  
Apple Silicon（Mac M4 / 16GB）と Intel Mac の 2 台構成を活用し、オープンウェイトモデル（**Qwen 系 / DeepSeek-R1-Distill-Qwen 系**）の重みを自作 Rust エンジンで直接駆動させ、即戦力のローカル LLM 基盤を構築します。

## プロジェクト方針

- **完全フルスクラッチ**：PyTorch / candle / burn などの ML フレームワークに依存せず、モデルローダ・トークナイザ・テンソル演算・Transformer 推論（および将来の追加学習）を Rust で直接実装する。
- **即戦力優先のアプローチ（Phase 1〜4）**：
  - まずは既存のオープンウェイト（Qwen 1.5B〜7B / DeepSeek-R1-Distill-Qwen 1.5B〜7B 等）を自作エンジンで高品質・高速に動かせる即戦力基盤を完成させる。
  - 基本入力元として **Gemini からの連携入力**（CLI / stdin / 構造化 I/O / 将来的なローカル HTTP API）を前提に設計する。
  - 将来的なハードウェア刷新後、同一エンジンを基盤にゼロからの事前学習（Pretraining）へ拡張する。
- **クロスアーキテクチャ対応（M4 + Intel Mac）**：
  - `aarch64-apple-darwin`（Apple M4 / 10-core / 16GB）と `x86_64-apple-darwin`（Intel Mac）の双方でビルド・実行可能にする。
- **開発記録の公開**：設計判断、ベンチマーク、検証ログを `docs/devlog/` に継続的に記録する。

## 開発記録（Devlog）

- [000: プロジェクト始動・方針決定](docs/devlog/000-kickoff.md)（2026-12-27）
- [001: 頭脳戦略とターゲットアーキテクチャ決定](docs/devlog/001-architecture-decision.md)（2026-12-27）

## ロードマップ

詳細は [docs/ROADMAP.md](docs/ROADMAP.md) を参照してください。
