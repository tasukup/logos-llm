//! Full-scratch Qwen2 / DeepSeek-R1-Distill-Qwen Transformer inference engine.
//!
//! Zero external dependencies:
//! - Supports `BF16` (exact), `Q8_0` (8-bit block quantization, 1.125 B/param),
//!   and `Q4_0` (4-bit packed block quantization, 0.625 B/param, ~3.2x smaller RAM & bandwidth).
//! - Matrix-vector multiplications are parallelized across CPU cores via `std::thread::scope`.
//! - Supports layer-range loading for heterogeneous TCP Pipeline Parallelism.

use std::path::Path;
use std::thread;

use crate::config::ModelConfig;
use crate::safetensors::SafetensorsStore;
use crate::tensor::bf16_to_f32;

const QUANT_BLOCK: usize = 32;

/// Weight storage / quantization mode for linear projections.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantMode {
    Bf16,
    Q8,
    Q4,
}

impl QuantMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "bf16" | "f16" => Ok(QuantMode::Bf16),
            "q8" | "q8_0" | "int8" => Ok(QuantMode::Q8),
            "q4" | "q4_0" | "int4" => Ok(QuantMode::Q4),
            other => Err(format!("unknown quant mode '{other}' (expected bf16, q8, or q4)")),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            QuantMode::Bf16 => "bf16",
            QuantMode::Q8 => "q8_0",
            QuantMode::Q4 => "q4_0",
        }
    }
}

/// Compact row-major `BF16` weight matrix `(rows, cols)`.
#[derive(Debug, Clone)]
pub struct Bf16Matrix {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<u16>,
}

impl Bf16Matrix {
    pub fn new(rows: usize, cols: usize, data: Vec<u16>) -> Result<Self, String> {
        if rows * cols != data.len() {
            return Err(format!(
                "Bf16Matrix shape ({rows}, {cols}) expects {}, got {}",
                rows * cols,
                data.len()
            ));
        }
        Ok(Self { rows, cols, data })
    }

    /// Extracts row `row_idx` into `out` as `f32`.
    #[inline]
    pub fn copy_row_f32(&self, row_idx: usize, out: &mut [f32]) {
        let start = row_idx * self.cols;
        let row = &self.data[start..start + self.cols];
        for (dst, &w) in out.iter_mut().zip(row.iter()) {
            *dst = bf16_to_f32(w);
        }
    }
}

/// Symmetric 8-bit block-quantized matrix (block size 32): `val ≈ q * scale`.
#[derive(Debug, Clone)]
pub struct Q8Matrix {
    pub rows: usize,
    pub cols: usize,
    pub blocks_per_row: usize,
    pub scales: Vec<f32>,
    pub quants: Vec<i8>,
}

impl Q8Matrix {
    pub fn from_bf16(rows: usize, cols: usize, data: &[u16], num_threads: usize) -> Self {
        let blocks_per_row = cols.div_ceil(QUANT_BLOCK);
        let mut scales = vec![0.0f32; rows * blocks_per_row];
        let mut quants = vec![0i8; rows * blocks_per_row * QUANT_BLOCK];

        let threads = num_threads.max(1).min(rows.max(1));
        let chunk_rows = rows.div_ceil(threads);

        thread::scope(|s| {
            let mut scale_chunks = scales.chunks_mut(chunk_rows * blocks_per_row);
            let mut quant_chunks = quants.chunks_mut(chunk_rows * blocks_per_row * QUANT_BLOCK);
            for chunk_idx in 0..threads {
                let (Some(sc_out), Some(q_out)) = (scale_chunks.next(), quant_chunks.next()) else {
                    break;
                };
                let start_row = chunk_idx * chunk_rows;
                let row_count = sc_out.len() / blocks_per_row;
                s.spawn(move || {
                    for lr in 0..row_count {
                        let r = start_row + lr;
                        let src_row = &data[r * cols..(r + 1) * cols];
                        for b in 0..blocks_per_row {
                            let c0 = b * QUANT_BLOCK;
                            let c1 = (c0 + QUANT_BLOCK).min(cols);
                            let mut amax = 0.0f32;
                            for &w in &src_row[c0..c1] {
                                amax = amax.max(bf16_to_f32(w).abs());
                            }
                            let scale = amax / 127.0;
                            let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
                            sc_out[lr * blocks_per_row + b] = scale;
                            let q_base = (lr * blocks_per_row + b) * QUANT_BLOCK;
                            for (j, &w) in src_row[c0..c1].iter().enumerate() {
                                let v = (bf16_to_f32(w) * inv).round().clamp(-127.0, 127.0) as i8;
                                q_out[q_base + j] = v;
                            }
                        }
                    }
                });
            }
        });

        Self {
            rows,
            cols,
            blocks_per_row,
            scales,
            quants,
        }
    }
}

/// Symmetric 4-bit packed block-quantized matrix (block size 32, 16 bytes/block):
/// low nibble = even index + 8, high nibble = odd index + 8; `val ≈ (nibble - 8) * scale`.
#[derive(Debug, Clone)]
pub struct Q4Matrix {
    pub rows: usize,
    pub cols: usize,
    pub blocks_per_row: usize,
    pub scales: Vec<f32>,
    /// Packed 4-bit nibbles: 16 bytes per 32-element block.
    pub packed: Vec<u8>,
}

impl Q4Matrix {
    pub fn from_bf16(rows: usize, cols: usize, data: &[u16], num_threads: usize) -> Self {
        let blocks_per_row = cols.div_ceil(QUANT_BLOCK);
        let bytes_per_block = QUANT_BLOCK / 2;
        let mut scales = vec![0.0f32; rows * blocks_per_row];
        let mut packed = vec![0x88u8; rows * blocks_per_row * bytes_per_block];

        let threads = num_threads.max(1).min(rows.max(1));
        let chunk_rows = rows.div_ceil(threads);

        thread::scope(|s| {
            let mut scale_chunks = scales.chunks_mut(chunk_rows * blocks_per_row);
            let mut pack_chunks = packed.chunks_mut(chunk_rows * blocks_per_row * bytes_per_block);
            for chunk_idx in 0..threads {
                let (Some(sc_out), Some(p_out)) = (scale_chunks.next(), pack_chunks.next()) else {
                    break;
                };
                let start_row = chunk_idx * chunk_rows;
                let row_count = sc_out.len() / blocks_per_row;
                s.spawn(move || {
                    for lr in 0..row_count {
                        let r = start_row + lr;
                        let src_row = &data[r * cols..(r + 1) * cols];
                        for b in 0..blocks_per_row {
                            let c0 = b * QUANT_BLOCK;
                            let c1 = (c0 + QUANT_BLOCK).min(cols);
                            let mut amax = 0.0f32;
                            for &w in &src_row[c0..c1] {
                                amax = amax.max(bf16_to_f32(w).abs());
                            }
                            let scale = amax / 7.0;
                            let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
                            sc_out[lr * blocks_per_row + b] = scale;
                            let p_base = (lr * blocks_per_row + b) * bytes_per_block;
                            for pair in 0..bytes_per_block {
                                let i0 = c0 + pair * 2;
                                let i1 = i0 + 1;
                                let q0 = if i0 < c1 {
                                    ((bf16_to_f32(src_row[i0]) * inv).round().clamp(-8.0, 7.0)
                                        as i32
                                        + 8) as u8
                                } else {
                                    8
                                };
                                let q1 = if i1 < c1 {
                                    ((bf16_to_f32(src_row[i1]) * inv).round().clamp(-8.0, 7.0)
                                        as i32
                                        + 8) as u8
                                } else {
                                    8
                                };
                                p_out[p_base + pair] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
                            }
                        }
                    }
                });
            }
        });

        Self {
            rows,
            cols,
            blocks_per_row,
            scales,
            packed,
        }
    }
}

/// Linear layer weight matrix in `BF16`, `Q8_0`, or `Q4_0`.
#[derive(Debug, Clone)]
pub enum WeightMatrix {
    Bf16(Bf16Matrix),
    Q8(Q8Matrix),
    Q4(Q4Matrix),
}

impl WeightMatrix {
    pub fn from_bf16(
        rows: usize,
        cols: usize,
        data: Vec<u16>,
        quant: QuantMode,
        num_threads: usize,
    ) -> Result<Self, String> {
        let bf16 = Bf16Matrix::new(rows, cols, data)?;
        Ok(match quant {
            QuantMode::Bf16 => WeightMatrix::Bf16(bf16),
            QuantMode::Q8 => WeightMatrix::Q8(Q8Matrix::from_bf16(rows, cols, &bf16.data, num_threads)),
            QuantMode::Q4 => WeightMatrix::Q4(Q4Matrix::from_bf16(rows, cols, &bf16.data, num_threads)),
        })
    }

    pub fn rows(&self) -> usize {
        match self {
            WeightMatrix::Bf16(m) => m.rows,
            WeightMatrix::Q8(m) => m.rows,
            WeightMatrix::Q4(m) => m.rows,
        }
    }

    pub fn cols(&self) -> usize {
        match self {
            WeightMatrix::Bf16(m) => m.cols,
            WeightMatrix::Q8(m) => m.cols,
            WeightMatrix::Q4(m) => m.cols,
        }
    }

    pub fn memory_bytes(&self) -> usize {
        match self {
            WeightMatrix::Bf16(m) => m.data.len() * 2,
            WeightMatrix::Q8(m) => m.scales.len() * 4 + m.quants.len(),
            WeightMatrix::Q4(m) => m.scales.len() * 4 + m.packed.len(),
        }
    }
}

/// One Transformer decoder layer (Qwen2 / DeepSeek-R1-Distill-Qwen).
pub struct TransformerLayer {
    pub input_layernorm: Vec<f32>,
    pub q_proj: WeightMatrix,
    pub q_bias: Option<Vec<f32>>,
    pub k_proj: WeightMatrix,
    pub k_bias: Option<Vec<f32>>,
    pub v_proj: WeightMatrix,
    pub v_bias: Option<Vec<f32>>,
    pub o_proj: WeightMatrix,
    pub post_attention_layernorm: Vec<f32>,
    pub gate_proj: WeightMatrix,
    pub up_proj: WeightMatrix,
    pub down_proj: WeightMatrix,
}

/// Complete or layer-sharded Qwen2 / DeepSeek-R1-Distill-Qwen model loaded in memory.
pub struct Qwen2Model {
    pub config: ModelConfig,
    pub quant: QuantMode,
    /// Inclusive start layer index held by this node.
    pub start_layer: usize,
    /// Exclusive end layer index held by this node.
    pub end_layer: usize,
    pub embed_tokens: Option<Bf16Matrix>,
    pub layers: Vec<TransformerLayer>,
    pub final_norm: Option<Vec<f32>>,
    /// Separate `lm_head` weight when `tie_word_embeddings` is `false`.
    pub lm_head: Option<WeightMatrix>,
    /// Precomputed RoPE inverse frequencies (`head_dim / 2`).
    pub rope_inv_freq: Vec<f32>,
    pub num_threads: usize,
}

/// Incremental Key-Value cache for autoregressive decoding (scoped to locally held layers).
pub struct KvCache {
    pub k: Vec<Vec<f32>>,
    pub v: Vec<Vec<f32>>,
    pub kv_dim: usize,
    pub seq_len: usize,
}

impl KvCache {
    pub fn new(config: &ModelConfig) -> Self {
        Self::for_layers(config, config.num_hidden_layers)
    }

    pub fn for_layers(config: &ModelConfig, num_local_layers: usize) -> Self {
        let kv_dim = config.num_key_value_heads * config.head_dim();
        Self {
            k: (0..num_local_layers).map(|_| Vec::new()).collect(),
            v: (0..num_local_layers).map(|_| Vec::new()).collect(),
            kv_dim,
            seq_len: 0,
        }
    }

    pub fn clear(&mut self) {
        for buf in &mut self.k {
            buf.clear();
        }
        for buf in &mut self.v {
            buf.clear();
        }
        self.seq_len = 0;
    }
}

/// Reusable scratch buffers to avoid per-token heap allocations.
pub struct ScratchBuffers {
    pub x: Vec<f32>,
    pub x_norm: Vec<f32>,
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub attn_out: Vec<f32>,
    pub proj_out: Vec<f32>,
    pub gate: Vec<f32>,
    pub up: Vec<f32>,
    pub scores: Vec<f32>,
    pub logits: Vec<f32>,
}

impl ScratchBuffers {
    pub fn new(cfg: &ModelConfig) -> Self {
        let q_dim = cfg.num_attention_heads * cfg.head_dim();
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim();
        Self {
            x: vec![0.0; cfg.hidden_size],
            x_norm: vec![0.0; cfg.hidden_size],
            q: vec![0.0; q_dim],
            k: vec![0.0; kv_dim],
            v: vec![0.0; kv_dim],
            attn_out: vec![0.0; q_dim],
            proj_out: vec![0.0; cfg.hidden_size],
            gate: vec![0.0; cfg.intermediate_size],
            up: vec![0.0; cfg.intermediate_size],
            scores: Vec::with_capacity(2048),
            logits: vec![0.0; cfg.vocab_size],
        }
    }
}

impl Qwen2Model {
    /// Loads all layers of a Qwen2 / DeepSeek-R1-Distill-Qwen model in `BF16`.
    pub fn load_from_dir(dir: impl AsRef<Path>) -> Result<Self, String> {
        Self::load_from_dir_with_quant(dir, QuantMode::Bf16)
    }

    /// Loads all layers with the requested quantization mode (`bf16`, `q8`, `q4`).
    pub fn load_from_dir_with_quant(dir: impl AsRef<Path>, quant: QuantMode) -> Result<Self, String> {
        let config = ModelConfig::from_file(dir.as_ref().join("config.json"))?;
        Self::load_layer_range_with_quant(dir, 0, config.num_hidden_layers, true, true, quant)
    }

    /// Loads only layers `[start_layer..end_layer)` in `BF16`.
    pub fn load_layer_range(
        dir: impl AsRef<Path>,
        start_layer: usize,
        end_layer: usize,
        load_embed: bool,
        load_head: bool,
    ) -> Result<Self, String> {
        Self::load_layer_range_with_quant(
            dir,
            start_layer,
            end_layer,
            load_embed,
            load_head,
            QuantMode::Bf16,
        )
    }

    /// Loads only layers `[start_layer..end_layer)` with optional quantization (`bf16` / `q8` / `q4`).
    pub fn load_layer_range_with_quant(
        dir: impl AsRef<Path>,
        start_layer: usize,
        end_layer: usize,
        load_embed: bool,
        load_head: bool,
        quant: QuantMode,
    ) -> Result<Self, String> {
        let dir = dir.as_ref();
        let config = ModelConfig::from_file(dir.join("config.json"))?;
        if start_layer > end_layer || end_layer > config.num_hidden_layers {
            return Err(format!(
                "invalid layer range {start_layer}..{end_layer} for model with {} layers",
                config.num_hidden_layers
            ));
        }

        let num_threads = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);

        let mut store = SafetensorsStore::open_dir(dir)?;

        let load_bf16 = |store: &mut SafetensorsStore, name: &str| -> Result<Bf16Matrix, String> {
            let (shape, data) = store.load_tensor_bf16(name)?;
            if shape.len() != 2 {
                return Err(format!("expected 2D weight for '{name}', got {:?}", shape));
            }
            Bf16Matrix::new(shape[0], shape[1], data)
        };

        let load_mat = |store: &mut SafetensorsStore, name: &str| -> Result<WeightMatrix, String> {
            let (shape, data) = store.load_tensor_bf16(name)?;
            if shape.len() != 2 {
                return Err(format!("expected 2D weight for '{name}', got {:?}", shape));
            }
            WeightMatrix::from_bf16(shape[0], shape[1], data, quant, num_threads)
        };

        let load_vec = |store: &mut SafetensorsStore, name: &str| -> Result<Vec<f32>, String> {
            Ok(store.load_tensor_f32(name)?.data)
        };

        let load_opt_vec =
            |store: &mut SafetensorsStore, name: &str| -> Result<Option<Vec<f32>>, String> {
                if store.contains(name) {
                    Ok(Some(store.load_tensor_f32(name)?.data))
                } else {
                    Ok(None)
                }
            };

        let embed_tokens = if load_embed || (load_head && config.tie_word_embeddings) {
            Some(load_bf16(&mut store, "model.embed_tokens.weight")?)
        } else {
            None
        };
        let final_norm = if load_head {
            Some(load_vec(&mut store, "model.norm.weight")?)
        } else {
            None
        };
        let lm_head =
            if load_head && !config.tie_word_embeddings && store.contains("lm_head.weight") {
                Some(load_mat(&mut store, "lm_head.weight")?)
            } else {
                None
            };

        let mut layers = Vec::with_capacity(end_layer - start_layer);
        for i in start_layer..end_layer {
            let p = format!("model.layers.{i}");
            layers.push(TransformerLayer {
                input_layernorm: load_vec(&mut store, &format!("{p}.input_layernorm.weight"))?,
                q_proj: load_mat(&mut store, &format!("{p}.self_attn.q_proj.weight"))?,
                q_bias: load_opt_vec(&mut store, &format!("{p}.self_attn.q_proj.bias"))?,
                k_proj: load_mat(&mut store, &format!("{p}.self_attn.k_proj.weight"))?,
                k_bias: load_opt_vec(&mut store, &format!("{p}.self_attn.k_proj.bias"))?,
                v_proj: load_mat(&mut store, &format!("{p}.self_attn.v_proj.weight"))?,
                v_bias: load_opt_vec(&mut store, &format!("{p}.self_attn.v_proj.bias"))?,
                o_proj: load_mat(&mut store, &format!("{p}.self_attn.o_proj.weight"))?,
                post_attention_layernorm: load_vec(
                    &mut store,
                    &format!("{p}.post_attention_layernorm.weight"),
                )?,
                gate_proj: load_mat(&mut store, &format!("{p}.mlp.gate_proj.weight"))?,
                up_proj: load_mat(&mut store, &format!("{p}.mlp.up_proj.weight"))?,
                down_proj: load_mat(&mut store, &format!("{p}.mlp.down_proj.weight"))?,
            });
        }

        let head_dim = config.head_dim();
        let half = head_dim / 2;
        let rope_inv_freq: Vec<f32> = (0..half)
            .map(|i| 1.0 / config.rope_theta.powf((2 * i) as f32 / head_dim as f32))
            .collect();

        Ok(Self {
            config,
            quant,
            start_layer,
            end_layer,
            embed_tokens,
            layers,
            final_norm,
            lm_head,
            rope_inv_freq,
            num_threads,
        })
    }

    /// Approximate RAM footprint of loaded weights on this node (in MiB).
    pub fn weight_memory_mib(&self) -> f64 {
        let mut bytes = 0usize;
        if let Some(e) = &self.embed_tokens {
            bytes += e.data.len() * 2;
        }
        if let Some(h) = &self.lm_head {
            bytes += h.memory_bytes();
        }
        for l in &self.layers {
            bytes += l.q_proj.memory_bytes()
                + l.k_proj.memory_bytes()
                + l.v_proj.memory_bytes()
                + l.o_proj.memory_bytes()
                + l.gate_proj.memory_bytes()
                + l.up_proj.memory_bytes()
                + l.down_proj.memory_bytes();
        }
        bytes as f64 / (1024.0 * 1024.0)
    }

    /// Embeds `token_id` into `buf.x`.
    pub fn embed_token(&self, token_id: u32, buf: &mut ScratchBuffers) -> Result<(), String> {
        let embed = self
            .embed_tokens
            .as_ref()
            .ok_or("embed_tokens not loaded on this node")?;
        let tok = token_id as usize;
        if tok >= embed.rows {
            return Err(format!(
                "token_id {tok} out of range (vocab_size={})",
                embed.rows
            ));
        }
        embed.copy_row_f32(tok, &mut buf.x);
        Ok(())
    }

    /// Runs `buf.x` through all locally held Transformer layers at sequence position `pos`.
    pub fn forward_local_layers(
        &self,
        pos: usize,
        cache: &mut KvCache,
        buf: &mut ScratchBuffers,
    ) -> Result<(), String> {
        let cfg = &self.config;
        let head_dim = cfg.head_dim();
        let n_heads = cfg.num_attention_heads;
        let n_kv_heads = cfg.num_key_value_heads;
        let gqa_group = cfg.gqa_group_size();
        let inv_sqrt_d = 1.0 / (head_dim as f32).sqrt();

        // Precompute cos/sin once for this sequence position.
        let pos_f = pos as f32;
        let half = self.rope_inv_freq.len();
        let mut cos_tab = [0.0f32; 128];
        let mut sin_tab = [0.0f32; 128];
        for i in 0..half {
            let (s, c) = (pos_f * self.rope_inv_freq[i]).sin_cos();
            sin_tab[i] = s;
            cos_tab[i] = c;
        }

        for (local_idx, layer) in self.layers.iter().enumerate() {
            rms_norm(&buf.x, &layer.input_layernorm, cfg.rms_norm_eps, &mut buf.x_norm);

            matvec(
                &layer.q_proj,
                layer.q_bias.as_deref(),
                &buf.x_norm,
                &mut buf.q,
                self.num_threads,
            );
            matvec(
                &layer.k_proj,
                layer.k_bias.as_deref(),
                &buf.x_norm,
                &mut buf.k,
                self.num_threads,
            );
            matvec(
                &layer.v_proj,
                layer.v_bias.as_deref(),
                &buf.x_norm,
                &mut buf.v,
                self.num_threads,
            );

            apply_rope_cached(&mut buf.q, n_heads, head_dim, &cos_tab[..half], &sin_tab[..half]);
            apply_rope_cached(&mut buf.k, n_kv_heads, head_dim, &cos_tab[..half], &sin_tab[..half]);

            cache.k[local_idx].extend_from_slice(&buf.k);
            cache.v[local_idx].extend_from_slice(&buf.v);

            let seq_len = pos + 1;
            buf.scores.resize(seq_len, 0.0);
            let k_cache = &cache.k[local_idx];
            let v_cache = &cache.v[local_idx];
            let kv_dim = cache.kv_dim;

            for h in 0..n_heads {
                let kv_h = h / gqa_group;
                let q_head = &buf.q[h * head_dim..(h + 1) * head_dim];
                let kv_offset = kv_h * head_dim;

                for t in 0..seq_len {
                    let k_head = &k_cache[t * kv_dim + kv_offset..t * kv_dim + kv_offset + head_dim];
                    buf.scores[t] = dot_f32(q_head, k_head) * inv_sqrt_d;
                }
                softmax_inplace(&mut buf.scores[..seq_len]);

                let out_head = &mut buf.attn_out[h * head_dim..(h + 1) * head_dim];
                out_head.fill(0.0);
                for t in 0..seq_len {
                    let p = buf.scores[t];
                    let v_head =
                        &v_cache[t * kv_dim + kv_offset..t * kv_dim + kv_offset + head_dim];
                    for (dst, &val) in out_head.iter_mut().zip(v_head.iter()) {
                        *dst += p * val;
                    }
                }
            }

            matvec(&layer.o_proj, None, &buf.attn_out, &mut buf.proj_out, self.num_threads);
            for (dst, &src) in buf.x.iter_mut().zip(buf.proj_out.iter()) {
                *dst += src;
            }

            rms_norm(
                &buf.x,
                &layer.post_attention_layernorm,
                cfg.rms_norm_eps,
                &mut buf.x_norm,
            );
            matvec(&layer.gate_proj, None, &buf.x_norm, &mut buf.gate, self.num_threads);
            matvec(&layer.up_proj, None, &buf.x_norm, &mut buf.up, self.num_threads);

            for (g, &u) in buf.gate.iter_mut().zip(buf.up.iter()) {
                let gv = *g;
                let silu = gv / (1.0 + (-gv).exp());
                *g = silu * u;
            }

            matvec(&layer.down_proj, None, &buf.gate, &mut buf.proj_out, self.num_threads);
            for (dst, &src) in buf.x.iter_mut().zip(buf.proj_out.iter()) {
                *dst += src;
            }
        }

        cache.seq_len = pos + 1;
        Ok(())
    }

    /// Applies final RMSNorm and LM Head to `buf.x`, writing vocabulary logits into `buf.logits`.
    pub fn compute_logits(&self, buf: &mut ScratchBuffers) -> Result<(), String> {
        let final_norm = self
            .final_norm
            .as_ref()
            .ok_or("final_norm not loaded on this node")?;
        rms_norm(&buf.x, final_norm, self.config.rms_norm_eps, &mut buf.x_norm);

        if let Some(head) = &self.lm_head {
            matvec(head, None, &buf.x_norm, &mut buf.logits, self.num_threads);
        } else if let Some(embed) = &self.embed_tokens {
            matvec_bf16(embed, None, &buf.x_norm, &mut buf.logits, self.num_threads);
        } else {
            return Err("lm_head / embed_tokens not loaded on this node".to_string());
        }
        Ok(())
    }

    /// Runs a single token through all Transformer layers locally (single-node convenience).
    pub fn forward_token(
        &self,
        token_id: u32,
        cache: &mut KvCache,
        buf: &mut ScratchBuffers,
        compute_logits: bool,
    ) -> Result<(), String> {
        let pos = cache.seq_len;
        self.embed_token(token_id, buf)?;
        self.forward_local_layers(pos, cache, buf)?;
        if compute_logits {
            self.compute_logits(buf)?;
        }
        Ok(())
    }
}

/// RMSNorm: `out[i] = x[i] * weight[i] / sqrt(mean(x^2) + eps)`.
#[inline]
pub fn rms_norm(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let mut ss = 0.0f32;
    for &v in x {
        ss += v * v;
    }
    let inv_rms = 1.0 / (ss / x.len() as f32 + eps).sqrt();
    for ((dst, &xv), &wv) in out.iter_mut().zip(x.iter()).zip(weight.iter()) {
        *dst = xv * inv_rms * wv;
    }
}

/// Split-half Rotary Position Embedding (direct trig computation).
pub fn apply_rope(
    vec: &mut [f32],
    num_heads: usize,
    head_dim: usize,
    pos: usize,
    rope_theta: f32,
) {
    let half = head_dim / 2;
    let pos_f = pos as f32;
    for h in 0..num_heads {
        let head = &mut vec[h * head_dim..(h + 1) * head_dim];
        for i in 0..half {
            let freq = 1.0 / rope_theta.powf((2 * i) as f32 / head_dim as f32);
            let (sin, cos) = (pos_f * freq).sin_cos();
            let x0 = head[i];
            let x1 = head[i + half];
            head[i] = x0 * cos - x1 * sin;
            head[i + half] = x1 * cos + x0 * sin;
        }
    }
}

#[inline]
fn apply_rope_cached(
    vec: &mut [f32],
    num_heads: usize,
    head_dim: usize,
    cos_tab: &[f32],
    sin_tab: &[f32],
) {
    let half = head_dim / 2;
    for h in 0..num_heads {
        let head = &mut vec[h * head_dim..(h + 1) * head_dim];
        for i in 0..half {
            let cos = cos_tab[i];
            let sin = sin_tab[i];
            let x0 = head[i];
            let x1 = head[i + half];
            head[i] = x0 * cos - x1 * sin;
            head[i + half] = x1 * cos + x0 * sin;
        }
    }
}

#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut sum0 = 0.0f32;
    let mut sum1 = 0.0f32;
    let mut sum2 = 0.0f32;
    let mut sum3 = 0.0f32;
    let (a4, a_rem) = a.as_chunks::<4>();
    let (b4, b_rem) = b.as_chunks::<4>();
    for (x, y) in a4.iter().zip(b4.iter()) {
        sum0 += x[0] * y[0];
        sum1 += x[1] * y[1];
        sum2 += x[2] * y[2];
        sum3 += x[3] * y[3];
    }
    let mut sum = (sum0 + sum1) + (sum2 + sum3);
    for (&x, &y) in a_rem.iter().zip(b_rem.iter()) {
        sum += x * y;
    }
    sum
}

#[inline]
pub fn softmax_inplace(xs: &mut [f32]) {
    let max_v = xs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for v in xs.iter_mut() {
        *v = (*v - max_v).exp();
        sum += *v;
    }
    let inv = 1.0 / sum;
    for v in xs.iter_mut() {
        *v *= inv;
    }
}

/// Dispatches parallel matrix-vector multiply for `BF16`, `Q8_0`, or `Q4_0`.
pub fn matvec(
    mat: &WeightMatrix,
    bias: Option<&[f32]>,
    x: &[f32],
    out: &mut [f32],
    num_threads: usize,
) {
    match mat {
        WeightMatrix::Bf16(m) => matvec_bf16(m, bias, x, out, num_threads),
        WeightMatrix::Q8(m) => matvec_q8(m, bias, x, out, num_threads),
        WeightMatrix::Q4(m) => matvec_q4(m, bias, x, out, num_threads),
    }
}

/// Parallel matrix-vector multiply for `BF16`.
pub fn matvec_bf16(
    mat: &Bf16Matrix,
    bias: Option<&[f32]>,
    x: &[f32],
    out: &mut [f32],
    num_threads: usize,
) {
    let rows = mat.rows;
    if num_threads <= 1 || rows < 256 {
        compute_rows_bf16(mat, bias, x, out, 0);
        return;
    }
    let threads = num_threads.min(rows);
    let chunk_rows = rows.div_ceil(threads);
    thread::scope(|s| {
        for (chunk_idx, out_chunk) in out.chunks_mut(chunk_rows).enumerate() {
            let start_row = chunk_idx * chunk_rows;
            s.spawn(move || compute_rows_bf16(mat, bias, x, out_chunk, start_row));
        }
    });
}

#[inline]
fn compute_rows_bf16(
    mat: &Bf16Matrix,
    bias: Option<&[f32]>,
    x: &[f32],
    out_chunk: &mut [f32],
    start_row: usize,
) {
    let cols = mat.cols;
    let (x4, x_rem) = x.as_chunks::<4>();
    for (local_r, dst) in out_chunk.iter_mut().enumerate() {
        let r = start_row + local_r;
        let row = &mat.data[r * cols..(r + 1) * cols];
        let (w4, w_rem) = row.as_chunks::<4>();

        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        let mut s2 = 0.0f32;
        let mut s3 = 0.0f32;
        for (wv, xv) in w4.iter().zip(x4.iter()) {
            s0 += bf16_to_f32(wv[0]) * xv[0];
            s1 += bf16_to_f32(wv[1]) * xv[1];
            s2 += bf16_to_f32(wv[2]) * xv[2];
            s3 += bf16_to_f32(wv[3]) * xv[3];
        }
        let mut sum = (s0 + s1) + (s2 + s3);
        for (&wv, &xv) in w_rem.iter().zip(x_rem.iter()) {
            sum += bf16_to_f32(wv) * xv;
        }
        if let Some(b) = bias {
            sum += b[r];
        }
        *dst = sum;
    }
}

/// Parallel matrix-vector multiply for `Q8_0`.
pub fn matvec_q8(
    mat: &Q8Matrix,
    bias: Option<&[f32]>,
    x: &[f32],
    out: &mut [f32],
    num_threads: usize,
) {
    let rows = mat.rows;
    if num_threads <= 1 || rows < 256 {
        compute_rows_q8(mat, bias, x, out, 0);
        return;
    }
    let threads = num_threads.min(rows);
    let chunk_rows = rows.div_ceil(threads);
    thread::scope(|s| {
        for (chunk_idx, out_chunk) in out.chunks_mut(chunk_rows).enumerate() {
            let start_row = chunk_idx * chunk_rows;
            s.spawn(move || compute_rows_q8(mat, bias, x, out_chunk, start_row));
        }
    });
}

#[inline]
fn compute_rows_q8(
    mat: &Q8Matrix,
    bias: Option<&[f32]>,
    x: &[f32],
    out_chunk: &mut [f32],
    start_row: usize,
) {
    let bpr = mat.blocks_per_row;
    let cols = mat.cols;
    for (local_r, dst) in out_chunk.iter_mut().enumerate() {
        let r = start_row + local_r;
        let sc_row = &mat.scales[r * bpr..(r + 1) * bpr];
        let q_row = &mat.quants[r * bpr * QUANT_BLOCK..(r + 1) * bpr * QUANT_BLOCK];
        let mut total = 0.0f32;
        for (b, &scale) in sc_row.iter().enumerate() {
            let c0 = b * QUANT_BLOCK;
            let c1 = (c0 + QUANT_BLOCK).min(cols);
            let q_blk = &q_row[c0..c1];
            let x_blk = &x[c0..c1];
            let mut acc = 0.0f32;
            for (&q, &xv) in q_blk.iter().zip(x_blk.iter()) {
                acc += (q as f32) * xv;
            }
            total += acc * scale;
        }
        if let Some(b) = bias {
            total += b[r];
        }
        *dst = total;
    }
}

/// Parallel matrix-vector multiply for `Q4_0`.
pub fn matvec_q4(
    mat: &Q4Matrix,
    bias: Option<&[f32]>,
    x: &[f32],
    out: &mut [f32],
    num_threads: usize,
) {
    let rows = mat.rows;
    if num_threads <= 1 || rows < 256 {
        compute_rows_q4(mat, bias, x, out, 0);
        return;
    }
    let threads = num_threads.min(rows);
    let chunk_rows = rows.div_ceil(threads);
    thread::scope(|s| {
        for (chunk_idx, out_chunk) in out.chunks_mut(chunk_rows).enumerate() {
            let start_row = chunk_idx * chunk_rows;
            s.spawn(move || compute_rows_q4(mat, bias, x, out_chunk, start_row));
        }
    });
}

#[inline]
fn compute_rows_q4(
    mat: &Q4Matrix,
    bias: Option<&[f32]>,
    x: &[f32],
    out_chunk: &mut [f32],
    start_row: usize,
) {
    let bpr = mat.blocks_per_row;
    let bpb = QUANT_BLOCK / 2;
    let cols = mat.cols;
    for (local_r, dst) in out_chunk.iter_mut().enumerate() {
        let r = start_row + local_r;
        let sc_row = &mat.scales[r * bpr..(r + 1) * bpr];
        let p_row = &mat.packed[r * bpr * bpb..(r + 1) * bpr * bpb];
        let mut total = 0.0f32;
        for (b, &scale) in sc_row.iter().enumerate() {
            let c0 = b * QUANT_BLOCK;
            let p_blk = &p_row[b * bpb..(b + 1) * bpb];
            let mut acc0 = 0.0f32;
            let mut acc1 = 0.0f32;
            if c0 + QUANT_BLOCK <= cols {
                let x_blk = &x[c0..c0 + QUANT_BLOCK];
                for (pair, &byte) in p_blk.iter().enumerate() {
                    let q0 = ((byte & 0x0F) as i32 - 8) as f32;
                    let q1 = ((byte >> 4) as i32 - 8) as f32;
                    acc0 += q0 * x_blk[pair * 2];
                    acc1 += q1 * x_blk[pair * 2 + 1];
                }
            } else {
                for (pair, &byte) in p_blk.iter().enumerate() {
                    let i0 = c0 + pair * 2;
                    let i1 = i0 + 1;
                    if i0 < cols {
                        acc0 += (((byte & 0x0F) as i32 - 8) as f32) * x[i0];
                    }
                    if i1 < cols {
                        acc1 += (((byte >> 4) as i32 - 8) as f32) * x[i1];
                    }
                }
            }
            total += (acc0 + acc1) * scale;
        }
        if let Some(b) = bias {
            total += b[r];
        }
        *dst = total;
    }
}

/// Simple zero-dependency sampler (Greedy or Temperature + Top-p with xorshift64* PRNG).
pub struct Sampler {
    pub temperature: f32,
    pub top_p: f32,
    rng_state: u64,
}

impl Sampler {
    pub fn new(temperature: f32, top_p: f32, seed: u64) -> Self {
        Self {
            temperature,
            top_p,
            rng_state: if seed == 0 { 0x9E3779B97F4A7C15 } else { seed },
        }
    }

    fn next_f32(&mut self) -> f32 {
        let mut x = self.rng_state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng_state = x;
        let val = x.wrapping_mul(0x2545F4914F6CDD1D);
        ((val >> 40) as f32) / ((1u32 << 24) as f32)
    }

    pub fn sample(&mut self, logits: &[f32]) -> u32 {
        if self.temperature <= 0.0 {
            let mut best_idx = 0usize;
            let mut best_val = f32::NEG_INFINITY;
            for (i, &v) in logits.iter().enumerate() {
                if v > best_val {
                    best_val = v;
                    best_idx = i;
                }
            }
            return best_idx as u32;
        }

        let inv_t = 1.0 / self.temperature;
        let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut probs: Vec<(usize, f32)> = logits
            .iter()
            .enumerate()
            .map(|(i, &v)| (i, ((v - max_v) * inv_t).exp()))
            .collect();
        let sum: f32 = probs.iter().map(|(_, p)| *p).sum();
        let inv_sum = 1.0 / sum;
        for (_, p) in &mut probs {
            *p *= inv_sum;
        }

        probs.sort_by(|a, b| b.1.total_cmp(&a.1));
        let mut cum = 0.0f32;
        let mut cutoff = probs.len();
        for (idx, (_, p)) in probs.iter().enumerate() {
            cum += *p;
            if cum >= self.top_p {
                cutoff = idx + 1;
                break;
            }
        }
        let slice = &probs[..cutoff];
        let total: f32 = slice.iter().map(|(_, p)| *p).sum();
        let mut r = self.next_f32() * total;
        for &(tok_id, p) in slice {
            r -= p;
            if r <= 0.0 {
                return tok_id as u32;
            }
        }
        slice.last().map(|&(id, _)| id as u32).unwrap_or(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f32_to_bf16(v: f32) -> u16 {
        (v.to_bits() >> 16) as u16
    }

    #[test]
    fn rms_norm_unit_weights() {
        let x = [3.0f32, 4.0];
        let w = [1.0f32, 1.0];
        let mut out = [0.0f32; 2];
        rms_norm(&x, &w, 0.0, &mut out);
        let rms = 12.5f32.sqrt();
        assert!((out[0] - 3.0 / rms).abs() < 1e-6);
        assert!((out[1] - 4.0 / rms).abs() < 1e-6);
    }

    #[test]
    fn rope_pos_zero_is_identity() {
        let mut v = vec![1.0f32, 2.0, 3.0, 4.0];
        let orig = v.clone();
        apply_rope(&mut v, 1, 4, 0, 10_000.0);
        for (a, b) in v.iter().zip(orig.iter()) {
            assert!((a - b).abs() < 1e-6);
        }
    }

    #[test]
    fn softmax_sums_to_one() {
        let mut v = vec![1.0f32, 2.0, 3.0];
        softmax_inplace(&mut v);
        let sum: f32 = v.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6);
        assert!(v[2] > v[1] && v[1] > v[0]);
    }

    #[test]
    fn q8_and_q4_matvec_approximate_bf16() {
        let rows = 4;
        let cols = 64;
        let mut bf16_data = Vec::with_capacity(rows * cols);
        for i in 0..rows * cols {
            let val = ((i as f32 * 0.13).sin()) * 1.5;
            bf16_data.push(f32_to_bf16(val));
        }
        let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.07).cos()).collect();

        let w_bf16 = WeightMatrix::from_bf16(rows, cols, bf16_data.clone(), QuantMode::Bf16, 1).unwrap();
        let w_q8 = WeightMatrix::from_bf16(rows, cols, bf16_data.clone(), QuantMode::Q8, 1).unwrap();
        let w_q4 = WeightMatrix::from_bf16(rows, cols, bf16_data, QuantMode::Q4, 1).unwrap();

        let mut out_bf16 = vec![0.0; rows];
        let mut out_q8 = vec![0.0; rows];
        let mut out_q4 = vec![0.0; rows];
        matvec(&w_bf16, None, &x, &mut out_bf16, 1);
        matvec(&w_q8, None, &x, &mut out_q8, 1);
        matvec(&w_q4, None, &x, &mut out_q4, 1);

        for r in 0..rows {
            assert!((out_bf16[r] - out_q8[r]).abs() < 0.15, "q8 row {r} diverged");
            assert!((out_bf16[r] - out_q4[r]).abs() < 1.5, "q4 row {r} diverged");
        }
        assert!(w_q4.memory_bytes() < w_q8.memory_bytes());
        assert!(w_q8.memory_bytes() < w_bf16.memory_bytes());
    }
}
