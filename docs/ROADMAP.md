# Roadmap — logos-llm

外部 ML フレームワークを使わず、Rust でゼロから LLM エンジンを構築し、**Mac M4 + Intel Mac（`king@mini`）の 2 台の資源をフル活用して Qwen / DeepSeek-R1-Distill-Qwen 系を即戦力として動かす**ロードマップです。  
基本入力元として **Gemini からの連携入力** を想定し、各フェーズの顛末と実測データは **Qiita** で詳細に公開します。

## Phase 0: 基盤整備
- [x] リポジトリ構成・開発記録テンプレートの整備
- [x] Rust ツールチェーン環境構築（Mac M4: `rustc 1.101.0`）
- [x] Cargo ワークスペース初期化・テスト基盤整備（`logos-core` / `logos-cli`）
- [x] Intel Mac（`king@mini` / Debian 12 `x86_64` / i7-4578U AVX2+F16C / 15 GiB RAM）のスペック計測
- [x] `king@mini` への Rust 環境整備（`rustc 1.101.0` / `x86_64-unknown-linux-gnu`）

## Phase 1: モデルローダ & テンソル基盤
- [x] `.safetensors` バイナリパーサのフルスクラッチ実装（ヘッダ遅延読み込み・F32/BF16/F16 デコード）
- [x] `config.json` パーサ（Qwen2.5 / DeepSeek-R1-Distill-Qwen 互換パラメータ読み込み）
- [ ] 基本テンソル演算（行列積 `matmul`、要素演算、Softmax、SiLU、RMSNorm）
- [x] 実モデル（`DeepSeek-R1-Distill-Qwen-1.5B`）の `.safetensors`（339 テンソル / 1.78B パラメータ / 3.39 GiB）と `config.json` 実データ読み込み検証

## Phase 2: トークナイザ（BPE）
- [x] Hugging Face `tokenizer.json`（バイトレベル BPE）のフルスクラッチ実装
- [x] チャットテンプレート（DeepSeek-R1 / `<think>` タグ対応）の実装
- [x] 日本語・英語・数字混在テキストでのエンコード／デコード実データ往復テスト（151,665 語彙）

## Phase 3: Transformer 推論エンジン（1.5B〜3B 稼働）
- [x] RMSNorm / RoPE / Grouped-Query Attention（GQA・QKV bias 対応）＋ KV Cache / SwiGLU
- [x] サンプリング（Greedy / Temperature / Top-p）＋ 日本語ストリーミングデコーダ
- [x] **マイルストーン**：`DeepSeek-R1-Distill-Qwen-1.5B` の `.safetensors` を依存ゼロの自作 Rust エンジンで読み込み、Mac M4 上で **11.11 tok/s** で `<think>` 付き応答生成に成功
- [x] Gemini からの入力連携インターフェース（CLI / stdin・ローカル HTTP API `/v1/chat/completions`・SSE `/api/generate`）＋ Rust バイナリ内蔵の軽量 Web コックピット UI（`<think>` 折りたたみ表示・`tok/s` メーター）

## Phase 4: 量子化 & アーキテクチャ別最適化（M4 × `king@mini`）
- [x] 4bit（`Q4_0`）/ 8bit（`Q8_0`）ブロック量子化＆量子化行列ベクトル積実装（`Q8_0` で M4 1.5B が **12.10 tok/s / RAM -38%**）
- [x] マルチシャード `.safetensors` 対応＋`Qwen2.5-7B-Instruct`（76 億パラメータ）を M4（5.38 GiB）× `king@mini`（3.25 GiB）で分散稼働
- [x] **Mac M4 高速化**：ARM64 NEON `SDOT`（`vdotq_s32`）＋ macOS `Accelerate.framework`（`cblas_sdot` FFI）→ **1.5B 30.50 tok/s**
- [x] **Intel Mac (`king@mini`) 高速化**：x86_64 AVX2 `VPMADDUBSW` + `VPMADDWD` ＋ 22/6 最適層配分 → **7B 分散 3.39 tok/s（4.77 倍速）**

## Phase 5: 2 台フル活用・分散推論 & 役割分担（M4 × `king@mini`）
- [x] **分散推論（Pipeline Parallelism）**：Transformer の層（M4: `0..20` / `king@mini`: `20..28`）を分割配置し、自作 Rust TCP バイナリプロトコルで隠れ状態（6KB）を往復転送して異種アーキテクチャ（`arm64` macOS × `x86_64` Debian Linux）で **5.83 tok/s・出力 100% 一致** を達成
- [ ] **常駐ワーカー分業**：`king@mini` 側でのモデル倉庫・量子化変換バッチ・RAG/Embedding 検索サーバー・軽量補助モデル常駐
- [x] ローカル HTTP API サーバー化（Gemini からのシームレスな呼び出し対応）＋ Rust バイナリ内蔵の軽量 Web コックピット UI（`<think>` 折りたたみ表示・M4/`king@mini` 分散ステータス可視化）

## Phase 6: 独自化・Qiita 発信完了 & 将来拡張
- [ ] Qiita 連載記事の執筆・公開（全フェーズの顛末・コード・ベンチマーク・失敗談を含む）
- [ ] LoRA / 追加学習（逆伝播エンジン追加）による独自モデルの育成
- [ ] ハードウェア刷新後：ゼロからの事前学習（Pretraining from scratch）への拡張
