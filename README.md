# logos-llm

Rust による**完全フルスクラッチ（外部 ML フレームワーク不使用）**の大規模言語モデル（LLM）自作プロジェクトです。  
Apple Silicon（Mac M4）と Intel Mac の 2 台構成を活用し、テンソル演算・自動微分・トークナイザ・Transformer アーキテクチャ・学習および推論パイプラインまでをゼロから構築し、その設計と検証の記録をすべて公開します。

## プロジェクト方針

- **完全フルスクラッチ**：PyTorch / candle / burn などの ML フレームワークに依存せず、数値計算とディープラーニングの仕組みを Rust で直接実装する。
- **クロスアーキテクチャ対応（M4 + Intel Mac）**：
  - `aarch64-apple-darwin`（Apple M4 / 10-core / 16GB）と `x86_64-apple-darwin`（Intel Mac）の双方でビルド・実行可能なコードベースを維持する。
  - 計算バックエンドを抽象化し、基準実装（純粋 Rust CPU）で正しさを保証したうえで、SIMD や macOS Accelerate / Metal 等によるネイティブ高速化を段階的に組み込む。
- **開発記録の公開**：設計判断、ベンチマーク、つまずき、学習曲線などを `docs/devlog/` に継続的に記録する。

## ディレクトリ構成（予定）

```text
logos-llm/
├── README.md
├── docs/
│   ├── ROADMAP.md          # 開発フェーズとマイルストーン
│   └── devlog/             # 開発記録（時系列ログ）
│       └── 000-kickoff.md
└── (Rust クレート群を順次追加)
```

## 開発記録（Devlog）

- [000: プロジェクト始動・方針決定](docs/devlog/000-kickoff.md)（2026-12-27）

## ロードマップ

詳細は [docs/ROADMAP.md](docs/ROADMAP.md) を参照してください。
