# Devlog 003: Phase 1 & 2 完了 — 実モデル読み込み & ゼロ依存 BPE 検証

- **日付**: 2026-12-27

## 達成事項

外部クレート依存 **ゼロ** の純粋 Rust 実装で、Hugging Face から取得した実物の **`DeepSeek-R1-Distill-Qwen-1.5B`** 全ファイルの解析・検証に成功した。

### 1. `config.json` 実データ解析（`logos inspect`）
- `model_type`: `qwen2`
- `vocab_size`: `151,936`
- `hidden_size`: `1,536` / `intermediate_size`: `8,960`
- `num_hidden_layers`: `28`
- `attention_heads`: `12` / `kv_heads`: `2`（`head_dim = 128`, GQA 6:1）
- `rms_norm_eps`: `1e-6`, `rope_theta`: `10000.0`, `tie_word_embeddings`: `false`

### 2. `model.safetensors` 実データ解析（`logos inspect`）
- **テンソル数**: `339`（すべて `BF16`）
- **総パラメータ数**: `1,777,088,000`（1,777.09M）
- **ペイロードサイズ**: `3,554,176,000` bytes（`3,389.53 MiB`）
- 重要確認点：`self_attn.{q,k,v}_proj.bias` が存在する（Phase 3 の Attention 実装で必須）。

### 3. `tokenizer.json` 実データ往復検証（`logos tokenize`）
- **語彙数**: `151,665`（基本語彙 `151,643` + 特殊／追加トークン `22`）
- 検証入力：`"<｜begin▁of▁sentence｜><｜User｜>RustでLLMを自作しよう！Hello 2026<｜Assistant｜><think>\n"`
- 結果：`21` トークンへエンコードされ、`<｜begin▁of▁sentence｜>` (`151646`), `<｜User｜>` (`151644`), `<｜Assistant｜>` (`151645`), `<think>` (`151648`)、日本語、英語、数字1桁分割を含め **100% 完全一致でデコード往復成功**。

### 4. `king@mini`（Intel Mac mini / Debian 12 `x86_64`）環境整備
- `rustc 1.101.0` / `cargo 1.101.0`（`stable-x86_64-unknown-linux-gnu`）をインストール完了。

## 次のアクション（Phase 3: Transformer 推論エンジン）
いよいよ **自作 Rust エンジンで `DeepSeek-R1-Distill-Qwen-1.5B` が初めて喋る瞬間** を目指す：
1. RMSNorm / RoPE / GQA + KV Cache / SwiGLU の実装
2. BF16 重みの直接ドット積（メモリ節約：3.4GB のまま推論可能！）＋ `std::thread::scope` 並列化
3. `logos generate` CLI 実装（リアルタイム・ストリーミング出力）
