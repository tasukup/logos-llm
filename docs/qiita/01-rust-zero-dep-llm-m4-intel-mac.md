<!--
Qiita 投稿用メタ情報（貼り付け時はこのコメントを外してください）
タイトル: 外部クレート依存ゼロの Rust で LLM を自作し、Apple M4 と Intel Mac (Debian Linux) で LAN 分散推論した全記録
タグ: Rust, LLM, AppleSilicon, Linux, 分散処理
-->

# 外部クレート依存ゼロの Rust で LLM を自作し、Apple M4 と Intel Mac (Debian Linux) で LAN 分散推論した全記録

> **公開リポジトリ（開発ログ Devlog #000〜#008 付き）**：https://github.com/tasukup/logos-llm

## はじめに — なぜ「外部クレート依存ゼロ」で LLM を自作したのか

「LLM を自作しよう」と思い立ったとき、手元にあった計算資源は次の 2 台でした。

1. **Apple Mac M4**（10-core CPU / 16 GiB Unified Memory / macOS `aarch64`）
2. **Intel Mac mini (`king@mini`)**（Core i7-4578U 2コア4スレッド AVX2+FMA / 15 GiB RAM / Debian 12 `x86_64` / カスタムカーネル `Linux 7.4.0-mini-hacks+`）

PyTorch や `candle` / `burn` を使えば手っ取り早く動かせますが、今回は **ブラックボックスをゼロにする** ため、次の縛りを設けました。

- **外部クレート依存ゼロ**（`Cargo.toml` の `[dependencies]` は完全に空）
- JSON パーサ、`.safetensors` バイナリローダ（マルチシャード対応）、ByteLevel BPE トークナイザ、28 層 Transformer、4bit/8bit 量子化、ARM64 NEON / x86_64 AVX2 最適化、ローカル HTTP/SSE サーバー、内蔵 Web コックピット UI、さらに 2 台を繋ぐ **TCP 分散推論プロトコル** まですべて Rust 標準ライブラリだけで書く

---

## 1. 「頭脳」はどこから持ってくるか？ — 即戦力優先の現実解

最初にぶつかった問いは「LLM の頭脳（重み）をどうするか」でした。

- **ゼロからの事前学習（Pretraining）**：ローカル Mac 2 台では小型モデル（数Mパラメータ）が限界で、即戦力にはなりにくい。
- **既製のオープンウェイトを自作エンジンで駆動する**：Qwen2.5 や DeepSeek-R1 蒸留版（`DeepSeek-R1-Distill-Qwen`）は内部アーキテクチャが共通（**RMSNorm + Split-half RoPE + GQA + SwiGLU + ByteLevel BPE**）。自作 Rust エンジンを 1 つ組めば、1.5B〜7B クラスの即戦力モデルをそのまま動かせる！

まずは **即戦力の自作 Rust エンジン** を完成させ、将来ハードウェアを刷新した段階でゼロからの事前学習へ進む二段階戦略を採りました。

---

## 2. 依存ゼロで組んだコアコンポーネント

### 2.1 `.safetensors` 遅延ローダ & マルチシャード対応
`.safetensors` のバイナリ構造は驚くほどシンプルです。
- 先頭 8 バイト：リトルエンディアン `u64`（ヘッダ JSON のバイト長）
- 続くヘッダ JSON：各テンソルの `dtype`・`shape`・`data_offsets`
- 以降：生バイナリペイロード

起動時にヘッダだけを読み込み、必要なテンソルだけを `seek` して読み出す遅延ロード構造（`SafetensorsStore`）にしたことで、分散推論時に「担当層以外のシャードファイルを一切開かない」設計が自然に実現しました。

実物の `DeepSeek-R1-Distill-Qwen-1.5B` を解析した結果：
- テンソル数：`339`（すべて `BF16`）
- 総パラメータ数：`1,777,088,000`（1.78B）
- ペイロードサイズ：`3,389.53 MiB`
- 実データ解析により **`self_attn.{q,k,v}_proj.bias` の存在** を確認（Llama 系には無い Qwen2 特有のポイント）。

### 2.2 ゼロ依存 ByteLevel BPE トークナイザ（151,665 語彙）
`tokenizer.json` から 151,643 語彙＋22 特殊トークン＋151,387 マージ規則を読み込み、GPT-2 / Qwen2 互換の ByteLevel BPE を手書き実装しました。  
日本語のマルチバイト UTF-8 文字が複数トークンに分断されるケースにも対応するため、状態を持つ `StreamDecoder` を組み込み、トークン単位のストリーミング出力でも文字化けゼロを実現しています。  
さらに、`tokenizer.json` の語彙から **DeepSeek-R1（`<｜User｜>` / `<think>`）** と **Qwen2.5（ChatML `<|im_start|>`）** を自動判別するようにしました。

### 2.3 28 層 Transformer 推論エンジン（`BF16` / `Q8_0` / `Q4_0`）
- 重みを `f32` に展開するとメモリが倍増するため、`BF16`（`Vec<u16>`）やオンザフライ `Q8_0` / `Q4_0` でコンパクトに保持。
- 行列ベクトル積は `std::thread::scope` で全 CPU コアへ行分割並列化（`rayon` 不要）。
- RoPE は HuggingFace Qwen2 規約の **Split-half 方式**（`x[i]` と `x[i + head_dim/2]` のペア回転）を採用し、逆周波数を事前計算。

---

## 3. 初回発話と 1.5B モデルのリアルな挙動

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

### 実運用で見えた 1.5B 蒸留モデルの癖
`DeepSeek-R1-Distill-Qwen-1.5B` は蒸留トレースが英語・中国語中心のため、日本語プロンプトでも `<think>` 内で英語・中国語が混ざりやすく、`max_tokens = 256` だと `</think>` を閉じる前に切れてしまう現象を実測で確認しました。  
そこで、日本語が圧倒的に自然な **`Qwen2.5-7B-Instruct`**（BF16 約 14.2 GiB）を 2 台の合算メモリで動かすフェーズへ進みました。

---

## 4. バイナリ内蔵 Web コックピット UI & ローカル HTTP/SSE API

Node.js も `axum` も使わず、`std::net::TcpListener` と `include_str!("cockpit.html")` だけで単一バイナリに以下を内蔵しました。
- `GET /`：`<think>` 折りたたみ表示＋`PREFILL / DECODE tok/s` メーター＋接続ワーカー表示付き Web コックピット
- `POST /api/generate`：Server-Sent Events（SSE）によるトークン単位ストリーミング
- `POST /v1/chat/completions`：Gemini や外部ツールから直接呼び出せる OpenAI 互換 JSON API

---

## 5. ハイライト：Apple M4（`arm64` macOS）× Intel Mac `king@mini`（`x86_64` Linux）LAN 分散推論

10 年前の Intel Mac mini（Core i7-4578U / 15 GiB RAM / Debian 12）は OS 消費がわずか 418 MiB で、約 15 GiB の RAM が丸ごと空いています。Mac M4（16 GiB）と合算すれば **31 GiB** です。

```mermaid
flowchart LR
    G["Gemini / Browser Cockpit"] -->|"HTTP / SSE"| M4["Mac M4 (macOS arm64)<br/>embed + Layer 0..22 + lm_head<br/>NEON SDOT + Accelerate"]
    M4 -->|"TCP_NODELAY (Hidden State ~14KB)"| MINI["king@mini (Debian x86_64)<br/>Layer 22..28 + KV Cache<br/>AVX2 VPMADDUBSW"]
    MINI -->|"TCP_NODELAY (Hidden State ~14KB)"| M4
```

### 1 トークンあたり通信量わずか十数 KB の Pipeline Parallelism
- **Master（Mac M4）**：`embed_tokens` + `Layer 0..split` + `final_norm` + `lm_head`
- **Worker（`king@mini`）**：`Layer split..28` と担当層の KV Cache のみ
- 境界の隠れ状態ベクトル（`hidden_size × 4 bytes`：1.5B なら **6 KB**、7B なら **14 KB**）だけを `TCP_NODELAY` で往復転送！

異なる CPU アーキテクチャ（ARM64 と x86_64）と異なる OS（macOS と Debian Linux）をまたいだ分散推論で、1.5B モデルの 80 トークン推論出力が **M4 単体と 1 文字の狂いもなく 100% 完全一致** した瞬間は鳥肌ものでした。

---

## 6. オンザフライ量子化（`Q8_0` / `Q4_0`）× SIMD イントリンシック爆速化

### 6.1 量子化方式の比較（`DeepSeek-R1-Distill-Qwen-1.5B` / Mac M4・スカラ実装）

| 量子化 | 重みメモリ | ロード＋量子化 | Prefill | Decode | 推論精度（`1 + 2 * 3`） |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **BF16** | 3,390 MiB | 3.09 s | 11.39 tok/s | 11.11 tok/s | ◎ 正答（`7`） |
| **Q8_0** | **2,101 MiB (-38%)** | **2.54 s** | **12.26 tok/s** | **12.10 tok/s** | **◎ 正答（`7`）・最速！** |
| **Q4_0** | **1,365 MiB (-60%)** | 3.12 s | 9.32 tok/s | 8.25 tok/s | △ スカラ展開コスト＋1.5B の 4bit 劣化あり |

メモリ帯域がボトルネックになる LLM 推論では、**`Q8_0` がメモリ 38% 削減・速度向上・精度維持のスイートスポット** でした。

### 6.2 NEON `SDOT` + AVX2 `VPMADDUBSW` + `Accelerate` FFI による大幅高速化

ここから外部クレートゼロのまま、各アーキテクチャの SIMD 命令と macOS 標準フレームワークを直結しました（`crates/logos-core/src/simd.rs`）：
- **Apple M4（`aarch64`）**：入力ベクトル `x` を `matvec` ごとに 1 回だけ `Q8_0` 量子化し、ARMv8.2-A **`vdotq_s32`（`SDOT`）** で 32 要素の `i8 × i8 → i32` 内積を 2 命令で処理
- **Intel Mac `king@mini`（`x86_64` Haswell）**：AVX2 の **`_mm256_abs_epi8` + `_mm256_sign_epi8` + `_mm256_maddubs_epi16` + `_mm256_madd_epi16`** で 32 要素を一括処理
- **macOS `Accelerate.framework` FFI**：`cblas_sdot` を直接リンクし、KV キャッシュ Attention の `f32` 内積を高速化
- **最適層配分（22 / 6 分割）**：7B モデルの配分を M4（`0..22` / `7,125 MiB`）× `king@mini`（`22..28` / `1,500 MiB`）へ最適化

| モデル / 構成 | 最適化前（スカラ Q8） | 最適化後（NEON `SDOT` + AVX2 + `Accelerate`） | 倍率 |
| :--- | ---: | ---: | ---: |
| **DeepSeek-R1 1.5B（M4 単体 / `Q8_0`）** | 12.10 tok/s | **30.50 tok/s**（prefill 28.93） | **2.52x** |
| **Qwen2.5-7B 分散（M4 × `king@mini` / `Q8_0`）** | 0.71 tok/s（15/13 分割） | **3.39 tok/s**（22/6 分割, prefill 2.75） | **4.77x** |

---

## 7. ライブデモ：Gemini から自作ローカル API 経由で 7B 分散 `logos-llm` を叩く

最後に、Gemini 側からローカルの OpenAI 互換 API（`http://127.0.0.1:8080/v1/chat/completions`）へ直接プロンプトを送り、**`logos-llm` 自身に次の高速化アイデア**を尋ねてみました。

> **1. マルチスレッディングの最適化**: Rustの`std::thread`や`rayon`ライブラリを使って並列処理を導入し、推論タスクを分割して並行処理します。  
> **2. キャッシュ効率の改善**: メモリアクセスの最適化を行います。データのレイアウトを改善して、CPUのキャッシュヒット率を上げます。  
> **3. コンパイラ最適化**: `rustc`の最適化レベルを上げる（`-C opt-level=z`など）ことで、コンパイラがより効率的なコード生成を行うようにします。

速度最適化を聞いているのにサイズ最適化の `-C opt-level=z` を勧めてくるご愛嬌はありつつも、**外部クレート依存ゼロの自作 Rust エンジン＋異種アーキテクチャ 2 台分散で、ここまで自然な日本語が返ってくる実用手前の手応え**を得られました。

---

## おわりに

外部クレートを一切使わずとも、Rust 標準ライブラリだけで「実モデル読み込み → BPE → Transformer 推論 → Web コックピット → 異種アーキテクチャ LAN 分散推論 → Q8/Q4 量子化 → NEON/AVX2 SIMD 高速化」まで 1 日で到達できました。

今後は、永続スレッドプールによる pthread 生成コスト削減、Apple Silicon Metal コンピュートシェーダによる 7B のさらなる高速化、そしてハード刷新後のゼロからの事前学習へと挑戦を続けていきます！
