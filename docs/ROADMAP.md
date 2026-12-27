# Roadmap — logos-llm

外部 ML フレームワークを使わず、Rust でゼロから LLM エンジンを構築し、**Qwen / DeepSeek-R1-Distill-Qwen 系のオープンウェイトを即戦力として動かす**ための段階的ロードマップです。  
基本入力元として **Gemini からの連携入力** を想定し、早期からクリーンな入出力インターフェース（CLI / stdio / JSON / ローカル API）を整備します。

## Phase 0: 基盤整備
- [x] リポジトリ構成・開発記録テンプレートの整備
- [x] Rust ツールチェーン環境構築（Mac M4: `rustc 1.101.0` / Mac Intel は後日）
- [x] Cargo ワークスペース初期化・テスト基盤整備（`logos-core` / `logos-cli`）

## Phase 1: モデルローダ & テンソル基盤
- [ ] `.safetensors` バイナリパーサのフルスクラッチ実装（ゼロコピー mmap 対応）
- [ ] `config.json` パーサ（Qwen2.5 / DeepSeek-R1-Distill-Qwen 互換パラメータ読み込み）
- [ ] 基本テンソル演算（F32 / BF16 / FP16 変換、行列積 `matmul`、要素演算、Softmax、SiLU）
- [ ] 単体テストによる数値精度検証

## Phase 2: トークナイザ（BPE）
- [ ] Hugging Face `tokenizer.json`（バイトレベル BPE）のフルスクラッチ実装
- [ ] チャットテンプレート（ChatML / Qwen 形式・`<think>` タグ対応）の実装
- [ ] 日本語・英語・コード混在テキストでのエンコード／デコード往復テスト

## Phase 3: Transformer 推論エンジン（1.5B〜3B 稼働）
- [ ] RMSNorm
- [ ] RoPE（Rotary Position Embedding）
- [ ] Grouped-Query Attention（GQA）＋ KV Cache
- [ ] SwiGLU Feed-Forward Network
- [ ] サンプリング（Greedy / Temperature / Top-k / Top-p）
- [ ] **マイルストーン**：Qwen 1.5B / DeepSeek-R1-Distill-Qwen-1.5B の `.safetensors` を自作 Rust エンジンで読み込み、日本語・英語で応答生成する
- [ ] Gemini からの入力連携インターフェース（CLI / stdin・JSON I/O）の整備

## Phase 4: 量子化 & ハードウェア高速化（7B〜14B 即戦力化）
- [ ] 4bit / 8bit 量子化フォーマット（GGUF または独自量子化）のデコーダ＆量子化行列積実装
- [ ] CPU 並列化・SIMD（Apple Silicon NEON / Intel AVX）最適化
- [ ] macOS Accelerate（BLAS）および Apple Silicon Metal コンピュートシェーダ検討・実装
- [ ] **マイルストーン**：Mac M4（16GB）上で 7B クラスモデルを実用速度で常時稼働させる
- [ ] Intel Mac との役割分担・クロスアーキテクチャ動作検証

## Phase 5: 独自化 & 将来拡張
- [ ] ローカル HTTP API サーバー化（Gemini / 外部エージェントからの呼び出し対応）
- [ ] LoRA / 追加学習（逆伝播エンジン追加）による独自モデルの育成
- [ ] ハードウェア刷新後：ゼロからの事前学習（Pretraining from scratch）への拡張
