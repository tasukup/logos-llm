# Devlog 002: Intel Mac (`king@mini`) フル活用設計と Qiita 発信計画

- **日付**: 2026-12-27

## 1. Intel Mac（`king@mini`）の実測スペックとフル活用アーキテクチャ

SSH 計測により判明した `king@mini` の実機スペック：
- **OS / Kernel**: Debian GNU/Linux 12 (bookworm) / カスタムカーネル `Linux 7.4.0-mini-hacks+` (`x86_64`)
- **CPU**: Intel Core i7-4578U @ 3.00GHz（2 コア 4 スレッド、**AVX2 / FMA / F16C 対応**）
- **RAM**: **15 GiB**（OS 常駐消費わずか約 418 MiB、利用可能約 15 GiB）
- **ストレージ**: 空き **104 GB**（モデル倉庫・量子化キャッシュに最適）
- **2 台合算メモリ**: Mac M4（16 GiB）＋ `king@mini`（15 GiB）＝ **計 31 GiB**

Mac M4（16GB）単体にとどまらず、`king@mini` のほぼ丸ごと空いている 15 GiB RAM・AVX2/F16C 命令セット・104 GB ストレージを**能動的な計算・ストレージノード**として組み込む。

### 活用パターン A: LAN 分散推論（Pipeline Parallelism）
- Transformer のブロック層（例：全 28 層や 48 層）を、M4 と `king@mini` のメモリ容量・演算速度比に応じて**層単位で分割**する。
- 自作の軽量 TCP バイナリプロトコル（Rust 標準 `std::net::TcpStream` ベース）で、境界層の Hidden States ベクトル（1 トークン生成時は数 KB 程度と極めて軽量）を転送する。
- **狙い**：M4 単体の 16GB の壁を超え、2 台の RAM を合算したサイズ（例：14B〜32B クラス）をローカルで動かす。

### 活用パターン B: 非対称ワークロードの常駐分業
- **Mac M4（`arm64` / 高メモリ帯域 / Metal）**：メインのトークン生成推論、リアルタイム応答
- **Intel Mac（`king@mini` / `x86_64` / AVX2）**：
  - モデル重みの保管・4bit/8bit 量子化変換バッチ処理
  - RAG 用ドキュメント前処理・Embedding 計算・ベクトル検索ノード
  - 補助モデル（ルーティング・要約・Speculative Decoding のドラフト実験）

### 活用パターン C: クロスアーキテクチャ最適化と実測比較
- 同一の Rust ワークスペースを `aarch64-apple-darwin`（NEON / Metal）と `x86_64-apple-darwin`（AVX2 / FMA）の双方でビルド・計測し、純粋 Rust → 並列化 → SIMD → BLAS/GPU の各段階でトークン生成速度（tok/s）を比較記録する。

## 2. Qiita への詳細記事投稿計画

本プロジェクトの顛末を、単なる成功談だけでなく設計判断・つまずき・実測数値まで含めて **Qiita** に投稿する。
- 構成・下書き・ネタメモは `docs/qiita/` で管理する。
- 各フェーズ完了時に `docs/devlog/` と実測ベンチマークから記事ドラフトを起こす運用とする。

## 次のアクション
1. `king@mini` のハードウェアスペック（CPU / コア数 / RAM / ストレージ / Rust 有無）を確認し、層分割・役割分担の初期設計値に反映する。
2. Phase 1（`.safetensors` ローダと `config.json` パーサのフルスクラッチ実装）に着手する。
