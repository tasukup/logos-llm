# Qiita 投稿計画（logos-llm 顛末記）

`logos-llm`（Rust フルスクラッチ LLM × Mac M4 + Intel Mac `king@mini` × Gemini 入力連携）の開発顛末を、設計判断・実装コード・失敗談・実測ベンチマーク込みで Qiita に投稿するための構成管理ディレクトリです。

## 記事構成案（シリーズ）

| # | 仮タイトル | 対応フェーズ | 状態 |
| :-: | :--- | :--- | :--- |
| 01 | [**依存ゼロの Rust で LLM を自作し、Apple M4 と Intel Mac (Debian Linux) で LAN 分散推論した全記録**](01-rust-zero-dep-llm-m4-intel-mac.md) | Phase 0〜5 | [公開済み (Qiita)](https://qiita.com/tasukup/items/d22fccb4a196e051c3a5) |
| 02 | **外部クレートなしで `.safetensors` と BPE トークナイザを Rust フルスクラッチ実装する** | Phase 1〜2 | 未着手 |
| 03 | **自作 Rust エンジンで Qwen / DeepSeek-R1 蒸留版が初めて喋った日（RMSNorm / RoPE / GQA / SwiGLU）** | Phase 3 | 未着手 |
| 04 | **4bit 量子化＋Apple Silicon (M4) vs Intel Mac (`king@mini`) SIMD/BLAS/Metal 最適化ベンチマーク対決** | Phase 4 | 未着手 |
| 05 | **Mac M4 と Intel Mac を LAN で繋いで LLM を分散推論する（Rust フルスクラッチ Pipeline Parallelism）** | Phase 5 | 未着手 |

## 執筆ルール
- 開発中の一次記録（`docs/devlog/`）やエラー・試行錯誤も隠さず「顛末の仔細」として残す。
- 各記事には再現可能なコマンド・コミットハッシュ・実測値（メモリ使用量、tok/s）を必ず記載する。
