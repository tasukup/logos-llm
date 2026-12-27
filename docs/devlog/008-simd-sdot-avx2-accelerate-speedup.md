# Devlog 008: NEON `SDOT` + AVX2 `VPMADDUBSW` + `Accelerate` FFI による大幅高速化（1.5B 30.5 tok/s / 7B 分散 4.77 倍速）

- **日付**: 2026-12-27

## 実装したゼロ依存ハードウェア最適化（[simd.rs](../../crates/logos-core/src/simd.rs)）

1. **入力ベクトル `x` のオンザフライ `Q8_0` 量子化**：各 `matvec` で 1 回だけ `x` を `Q8_0` 化（数マイクロ秒）し、重み行との内積を整数 SIMD 命令で一括処理。
2. **Apple M4（`aarch64`）**：ARMv8.2-A NEON `SDOT`（`vdotq_s32`）で 32 要素の `i8 × i8 → i32` 内積を 2 命令で処理。
3. **Intel Mac `king@mini`（`x86_64` Haswell）**：AVX2（`_mm256_abs_epi8` + `_mm256_sign_epi8` + `_mm256_maddubs_epi16` + `_mm256_madd_epi16`）で 32 要素の符号付き `i8` 内積を一括処理。
4. **macOS `Accelerate.framework` FFI**：外部クレートなしで `cblas_sdot` を直接リンクし、KV キャッシュ Attention の `f32` 内積を高速化。
5. **最適層配分（22 / 6 分割）**：M4（`0..22` / `7,125 MiB`）× `king@mini`（`22..28` / `1,500 MiB`）で両ノードの計算負荷を最適化。

## Before / After 実測ベンチマーク

| モデル / 構成 | 改善前 | 改善後（NEON `SDOT` + AVX2 + `Accelerate`） | 倍率 |
| :--- | ---: | ---: | ---: |
| **1.5B 単体（Mac M4 / `Q8_0`）** | 12.10 tok/s (BF16: 11.11) | **30.50 tok/s** (prefill 28.93) | **2.52x〜2.75x** |
| **7B 分散（M4 × `king@mini` / `Q8_0`）** | 0.71 tok/s (15/13 分割) | **3.39 tok/s** (22/6 分割, prefill 2.75) | **4.77x** |
