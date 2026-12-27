# Devlog 005: ゼロ依存ローカル HTTP API & 内蔵 Web コックピット UI（`logos serve`）

- **日付**: 2026-12-27

## 実装内容

外部クレート（`axum` / `tokio` / `serde` 等）を一切追加せず、Rust 標準ライブラリの `std::net::TcpListener` と `include_str!` のみで **ローカル HTTP/1.1 + SSE ストリーミング API サーバー** と **シングルファイル内蔵 Web コックピット UI** を実装した。

### 実装ファイル
- [server.rs](../../crates/logos-cli/src/server.rs)
  - `GET /` — バイナリ内蔵 Web コックピット（`15,226 bytes`）を配信
  - `GET /api/info` — ハードウェア・モデル構成 JSON（`runtime`, `num_hidden_layers`, `num_threads` 等）
  - `POST /api/generate` — Server-Sent Events（`text/event-stream`）によるトークン単位ストリーミングと `prefill_tps` / `decode_tps` 計測配信
  - `POST /v1/chat/completions` — Gemini や外部ツールから直接呼び出せる OpenAI 互換 JSON エンドポイント
- [cockpit.html](../../crates/logos-cli/src/cockpit.html)
  - DeepSeek-R1 特有の `<think> ... </think>` 思考プロセスをリアルタイムで折りたたみ表示しつつ、最終回答を分離表示
  - ヘッダに `PREFILL tok/s` / `DECODE tok/s` / `TOKENS` メーター、サイドバーにパラメータ調整・プリセットプロンプトを配置

## 実機検証（Mac M4）
```bash
./target/release/logos serve models/deepseek-r1-distill-qwen-1.5b --bind 127.0.0.1 --port 8080
```
- モデルロード時間：`2.44 s`（OS ページキャッシュ効き時）
- `GET /` → `HTTP 200 (15226 bytes)`
- `GET /api/info` → 正常 JSON 応答
- `POST /api/generate` → 日本語 UTF-8 トークンの SSE ストリーミング正常確認

## 次のアクション
- Intel Mac（`king@mini` / Debian 12 `x86_64`）でのクロスビルド＆性能比較ベンチマーク
- Mac M4 × `king@mini` を LAN（TCP）で繋ぐフルスクラッチ分散推論（Pipeline Parallelism）の設計・実装
