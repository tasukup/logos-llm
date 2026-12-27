# Roadmap — logos-llm

外部 ML フレームワークを使わず、Rust でゼロから LLM を構築するための段階的ロードマップです。各フェーズでは「まず純粋 Rust で数学的に正しい基準実装を作り、単体テスト・勾配チェックを通したうえで高速化する」ことを原則とします。

## Phase 0: 基盤整備
- [x] リポジトリ構成・開発記録テンプレートの整備
- [ ] Rust ツールチェーン環境構築（Mac M4 / Mac Intel）
- [ ] Cargo ワークスペース初期化・CI（テスト / clippy / fmt）整備
- [ ] Mac M4 / Mac Intel のベースライン性能測定（ベンチマーク基盤）

## Phase 1: テンソル & 自動微分エンジン（Autograd）
- [ ] 多次元配列 `Tensor`（メモリレイアウト・ストライド・ブロードキャスト）
- [ ] 基本演算（要素積・加算・転置・行列積 `matmul`）
- [ ] 計算グラフと逆伝播（Reverse-mode Automatic Differentiation）
- [ ] 数値微分による勾配チェックテストの完備

## Phase 2: トークナイザ（BPE）
- [ ] バイトレベル BPE（Byte-Pair Encoding）の学習・エンコード・デコード実装
- [ ] 日本語・英語混在テキストでの語彙構築と往復整合性テスト

## Phase 3: 最小 LLM（Decoder-only Transformer）
- [ ] Embedding / Positional Encoding（RoPE）
- [ ] RMSNorm / LayerNorm
- [ ] Multi-Head Self-Attention（Causal Mask / KV Cache 設計）
- [ ] Feed-Forward Network（SwiGLU）
- [ ] Cross-Entropy Loss / AdamW オプティマイザ / LR スケジューラ
- [ ] 小規模コーパスでの学習・テキスト生成の動作確認

## Phase 4: ハードウェア最適化（Mac M4 + Mac Intel）
- [ ] 計算バックエンドのトレイト抽象化
- [ ] CPU 最適化（キャッシュブロッキング、並列化、NEON / AVX SIMD）
- [ ] macOS Accelerate（BLAS）および Apple Silicon Metal コンピュートシェーダ検討・実装
- [ ] M4 / Intel 2 台構成での役割分担（データ前処理・評価・分散学習実験）

## Phase 5: スケールアップ & 評価
- [ ] チェックポイント保存・再開（独自または標準バイナリ形式）
- [ ] 推論最適化（KV Cache・量子化検討）
- [ ] 学習ログ可視化・パープレキシティ評価
