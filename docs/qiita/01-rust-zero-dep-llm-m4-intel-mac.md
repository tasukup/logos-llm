# 外部クレート依存ゼロの Rust で LLM を自作し、Apple M4 と Intel Mac (Debian Linux) で LAN 分散推論した全記録

> リポジトリ（Public）：https://github.com/tasukup/logos-llm

## はじめに — なぜ「外部クレート依存ゼロ」で LLM を自作したのか

「LLM を自作しよう」と思い立ったとき、手元にあった計算資源は次の 2 台でした。

1. **Apple Mac M4**（10-core CPU / 16 GiB Unified Memory / macOS `aarch64`）
2. **Intel Mac mini (`king@mini`)**（Core i7-4578U 2コア4スレッド AVX2+FMA / 15 GiB RAM / Debian 12 `x86_64` / カスタムカーネル `Linux 7.4.0-mini-hacks+`）

PyTorch や `candle` / `burn` を使えば手っ取り早く動かせますが、今回は **ブラックボックスをゼロにする** ため、次の縛りを設けました。

- **外部クレート依存ゼロ**（`Cargo.toml` の `[dependencies]` は完全に空）
- JSON パーサ、`.safetensors` バイナリローダ、ByteLevel BPE トークナイザ、28 層 Transformer、4bit/8bit 量子化、ローカル HTTP/SSE サーバー、内蔵 Web コックピット UI、さらに 2 台を繋ぐ **TCP 分散推論プロトコル** まですべて Rust 標準ライブラリだけで書く

---

## 1. 「頭脳」はどこから持ってくるか？ — 即戦力優先の現実解

最初にぶつかった問いは「LLM の頭脳（重み）をどうするか」でした。

- **ゼロからの事前学習（Pretraining）**：ローカル Mac 2 台では小型モデル（数Mパラメータ）が限界で、即戦力にはなりにくい。
- **既製のオープンウェイトを自作エンジンで駆動する**：Qwen2.5 や DeepSeek-R1 蒸留版（`DeepSeek-R1-Distill-Qwen`）は内部アーキテクチャが共通（**RMSNorm + Split-half RoPE + GQA + SwiGLU + ByteLevel BPE**）。自作 Rust エンジンを 1 つ組めば、1.5B〜7B クラスの即戦力モデルをそのまま動かせる！

まずは **即戦力の自作 Rust エンジン** を完成させ、将来ハードウェアを刷新した段階でゼロからの事前学習へ進む二段階戦略を採りました。

---

## 2. 依存ゼロで組んだコアコンポーネント

### 2.1 `.safetensors` 遅延ローダ & マルチシャード対応
`.safetensors` の構造は驚くほどシンプルです。
- 先頭 8 バイト：リトルエンディアン `u64`（ヘッダ JSON のバイト長 $N$）
- 続く $N$ バイト：各テンソルの `dtype`・`shape`・`data_offsets` を記した UTF-8 JSON
- 以降：生バイナリペイロード

起動時にヘッダだけを読み込み、必要なテンソルだけを `seek` して読み出す遅延ロード構造にしたことで、分散推論時に「担当層以外のシャードを一切開かない」設計が自然に実現しました。

実物の `DeepSeek-R1-Distill-Qwen-1.5B` を解析した結果：
- テンソル数：`339`（すべて `BF16`）
- 総パラメータ数：`1,777,088,000`（1.78B）
- ペイロードサイズ：`3,389.53 MiB`
- 実データ解析により **`self_attn.{q,k,v}_proj.bias` の存在** を確認（Llama 系には無い Qwen2 特有のポイント）。

### 2.2 ゼロ依存 ByteLevel BPE トークナイザ（151,665 語彙）
`tokenizer.json` から 151,643 語彙＋22 特殊トークン＋151,387 マージ規則を読み込み、GPT-2 / Qwen2 互換の ByteLevel BPE を手書き実装しました。  
日本語のマルチバイト UTF-8 文字が複数トークンに分断されるケースにも対応するため、状態を持つ `StreamDecoder` を組み込み、トークン単位のストリーミング出力でも文字化けゼロを実現しています。

### 2.3 28 層 Transformer 推論エンジン（`BF16` / `Q8_0` / `Q4_0`）
- 重みを `f32` に展開するとメモリが倍増（3.4GB → 6.8GB）するため、`BF16`（`Vec<u16>`）のまま保持して計算時にオンザフライ変換（`f32::from_bits((w as u32) << 16)`）。
- 行列ベクトル積は `std::thread::scope` で全 CPU コアへ行分割並列化（`rayon` 不要）。
- RoPE は HuggingFace Qwen2 規約の **Split-half 方式**（`x[i]` と `x[i + head_dim/2]` のペア回転）を採用。

---

## 3. 初回発話とベンチマーク — 純粋 Rust 初版で 11.11 tok/s！

外部クレートゼロ・SIMD 手書きなし・GPU なしの純粋 Rust CPU 基準実装で、初回実行から `DeepSeek-R1-Distill-Qwen-1.5B` が `<think>` 付きで正しく推論して喋りました。

```text
[logos] loaded 28 layers (10 threads) in 3.09s
<think>
まず、1 + 2 * 3 はいくつですか؟
まず、数学の运算 rulesを recalled します。 multiplication は multiplication が先 processed です。 2 * 3 は 6 です。
afterwards, 1 + 6 は 7 です。
</think>

1 + 2 × 3 は \boxed{7} です。
[logos] prefill: 28 tok (11.39 tok/s) | decode: 80 tok (11.11 tok/s)
```

### 気づき：1.5B 蒸留モデルの言語混在
`DeepSeek-R1-Distill-Qwen-1.5B` は蒸留トレースが英語・中国語中心のため、日本語プロンプトでも `<think>` 内で英語・中国語が混ざりやすく、`max_tokens = 256` だと `</think>` を閉じる前に切れてしまう現象を実測で確認しました。  
対策として `Max Tokens = 1024` / `Temperature = 0.6` への調整と、日本語が自然な **`Qwen2.5-7B-Instruct`**（ChatML 自動判別）への展開を進めました。

---

## 4. バイナリ内蔵 Web コックピット UI & ローカル HTTP/SSE API

Node.js も `axum` も使わず、`std::net::TcpListener` と `include_str!("cockpit.html")` だけで：
- `GET /`：`<think>` 折りたたみ表示＋`PREFILL / DECODE tok/s` メーター付き Web コックピット
- `POST /api/generate`：SSE ストリーミング
- `POST /v1/chat/completions`：Gemini や外部ツールから叩ける OpenAI 互換 API

を単一バイナリに内蔵しました。

---

## 5. ハイライト：Apple M4（`arm64` macOS）× Intel Mac `king@mini`（`x86_64` Linux）LAN 分散推論

10 年前の Intel Mac mini（Core i7-4578U / 15 GiB RAM / Debian 12）は OS 消費がわずか 418 MiB で、約 15 GiB の RAM が丸ごと空いています。Mac M4（16 GiB）と合算すれば **31 GiB** です。

### 1 トークンあたり通信量わずか 12 KB の Pipeline Parallelism
- **Master（Mac M4）**：`embed_tokens` + `Layer 0..split` + `final_norm` + `lm_head`
- **Worker（`king@mini`）**：`Layer split..28` と担当層の KV Cache のみ
- 境界の隠れ状態ベクトル（`hidden_size × 4 bytes`、1.5B なら **6 KB**）だけを `TCP_NODELAY` で往復転送！

### 実測ベンチマーク（`DeepSeek-R1-Distill-Qwen-1.5B` / BF16）

| 構成 | OS / アーキテクチャ | 担当層 | ロード時間 | Prefill | Decode |
| :--- | :--- | :--- | ---: | ---: | ---: |
| **Mac M4 単体** | macOS / `aarch64` (10 threads) | 0..28 (28層) | 3.09 s | 11.39 tok/s | **11.11 tok/s** |
| **`king@mini` 単体** | Debian 12 / `x86_64` AVX2 (4 threads) | 0..28 (28層) | 2.68 s | 5.58 tok/s | **5.06 tok/s** |
| **M4 × `king@mini` 分散** | **macOS `arm64` + Linux `x86_64` (LAN TCP)** | **M4: 0..20 / mini: 20..28** | **M4 1.69s + mini 0.53s** | **5.13 tok/s** | **5.83 tok/s** |

異なる CPU アーキテクチャ（ARM64 と x86_64）と異なる OS（macOS と Debian Linux）をまたいだ分散推論で、80 トークンの推論出力が **1 文字の狂いもなく 100% 完全一致** した瞬間は鳥肌ものでした。

---

## 6. Phase 4 オンザフライ量子化（`Q8_0` / `Q4_0`）と 7B モデル 31 GiB 分散稼働

### 6.1 `BF16` vs `Q8_0` vs `Q4_0` 実測比較（`DeepSeek-R1-Distill-Qwen-1.5B` / Mac M4）

ロード時に重みを行単位で並列量子化するオンザフライ `Q8_0` / `Q4_0` を実装した結果、非常に興味深い実測値が得られました。

| 量子化 | 重みメモリ | ロード＋量子化 | Prefill | Decode | 推論精度（`1 + 2 * 3`） |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **BF16** | 3,390 MiB | 3.09 s | 11.39 tok/s | 11.11 tok/s | ◎ 正答（`7`） |
| **Q8_0** | **2,101 MiB (-38%)** | **2.54 s** | **12.26 tok/s** | **12.10 tok/s** | **◎ 正答（`7`）・最速！** |
| **Q4_0** | **1,365 MiB (-60%)** | 3.12 s | 9.32 tok/s | 8.25 tok/s | △ スカラ展開コスト＋1.5B の 4bit 劣化あり |

メモリ帯域がボトルネックになる LLM 推論では、**`Q8_0` がメモリ 38% 削減・速度向上（12.10 tok/s）・精度維持のスイートスポット** になることが実測で証明されました。

### 6.2 `Qwen2.5-7B-Instruct`（76 億パラメータ）の 2 台分散稼働 & SIMD 爆速化

続いて、M4 単体（16 GiB）では BF16（14.19 GiB）で載らない **`Qwen2.5-7B-Instruct`**（4 シャード構成）にマルチシャード遅延ローダ＋ChatML 自動判別を追加し、さらに **ARM64 NEON `SDOT`（`vdotq_s32`）**・**x86_64 AVX2（`VPMADDUBSW` + `VPMADDWD`）**・**macOS `Accelerate.framework`（`cblas_sdot` FFI）** をすべて外部クレートゼロで実装しました。

| モデル / 構成 | 最適化前（スカラ Q8） | 最適化後（NEON `SDOT` + AVX2 + `Accelerate`） | 倍率 |
| :--- | ---: | ---: | ---: |
| **DeepSeek-R1 1.5B（M4 単体 / `Q8_0`）** | 12.10 tok/s | **30.50 tok/s** | **2.52x** |
| **Qwen2.5-7B 分散（M4 × `king@mini` / `Q8_0`）** | 0.71 tok/s（15/13 分割） | **3.39 tok/s**（22/6 分割：M4 7.1GiB / mini 1.5GiB） | **4.77x** |

- **7B 分散の実出力（抜粋）**：
  > RustでLLM（大型言語モデル）を自作する際の3つのメリットは以下の通りです：
  > 1. 高性能：Rustはメモリ安全性と高速性に優れているため、大規模なモデルでも効率的に動作させることができます。
  > 2. 安全性：Rustの静的型付けと借用システムにより、多くのセキュリティ脆弱性を防ぐことができます。
  > 3. パラレル処理の容易さ：Rustはスレッド間同期の管理が容易で…

1.5B のときに悩まされた英語・中国語の混入が完全に消え、**外部クレート依存ゼロの自作 Rust エンジン＋異種アーキテクチャ 2 台分散で、7B クラスの自然な日本語応答（3.39 tok/s）と 1.5B 30.5 tok/s** に到達しました！

---

## おわりに

外部クレートを一切使わずとも、Rust 標準ライブラリだけで「実モデル読み込み → BPE → Transformer 推論 → Web コックピット → 異種アーキテクチャ LAN 分散推論 → 4bit 量子化」まで到達できることが実証できました。  
次回は Metal GPU シェーダ／SIMD 最適化、さらに 7B〜14B クラスの本格運用と独自化（LoRA）の顛末をお届けします！
