//! Full-scratch Qwen2 / DeepSeek-R1-Distill-Qwen Transformer inference engine.
//!
//! Zero external dependencies:
//! - Weights are kept in compact `BF16` (`Vec<u16>`) to fit 1.5B–3B models easily in 16 GiB RAM.
//! - Matrix-vector multiplications are parallelized across CPU cores via `std::thread::scope`.
//! - Supports split-half RoPE, RMSNorm, Grouped-Query Attention (GQA) with KV Cache,
//!   optional QKV biases (Qwen2), and SwiGLU MLP.

use std::path::Path;
use std::thread;

use crate::config::ModelConfig;
use crate::safetensors::SafetensorsFile;
use crate::tensor::bf16_to_f32;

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

/// One Transformer decoder layer (Qwen2 / DeepSeek-R1-Distill-Qwen).
pub struct TransformerLayer {
    pub input_layernorm: Vec<f32>,
    pub q_proj: Bf16Matrix,
    pub q_bias: Option<Vec<f32>>,
    pub k_proj: Bf16Matrix,
    pub k_bias: Option<Vec<f32>>,
    pub v_proj: Bf16Matrix,
    pub v_bias: Option<Vec<f32>>,
    pub o_proj: Bf16Matrix,
    pub post_attention_layernorm: Vec<f32>,
    pub gate_proj: Bf16Matrix,
    pub up_proj: Bf16Matrix,
    pub down_proj: Bf16Matrix,
}

/// Complete or layer-sharded Qwen2 / DeepSeek-R1-Distill-Qwen model loaded in memory.
pub struct Qwen2Model {
    pub config: ModelConfig,
    /// Inclusive start layer index held by this node.
    pub start_layer: usize,
    /// Exclusive end layer index held by this node.
    pub end_layer: usize,
    pub embed_tokens: Option<Bf16Matrix>,
    pub layers: Vec<TransformerLayer>,
    pub final_norm: Option<Vec<f32>>,
    /// Separate `lm_head` weight when `tie_word_embeddings` is `false`.
    pub lm_head: Option<Bf16Matrix>,
    pub num_threads: usize,
}

/// Incremental Key-Value cache for autoregressive decoding (scoped to locally held layers).
pub struct KvCache {
    /// Per-local-layer cached keys: `k[local_layer]` has length `seq_len * kv_dim`.
    pub k: Vec<Vec<f32>>,
    /// Per-local-layer cached values: `v[local_layer]` has length `seq_len * kv_dim`.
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
    /// Loads all layers of a Qwen2 / DeepSeek-R1-Distill-Qwen model from a directory.
    pub fn load_from_dir(dir: impl AsRef<Path>) -> Result<Self, String> {
        let config = ModelConfig::from_file(dir.as_ref().join("config.json"))?;
        Self::load_layer_range(dir, 0, config.num_hidden_layers, true, true)
    }

    /// Loads only layers `[start_layer..end_layer)` (and optionally embeddings / lm_head)
    /// for distributed Pipeline Parallelism across multiple machines.
    pub fn load_layer_range(
        dir: impl AsRef<Path>,
        start_layer: usize,
        end_layer: usize,
        load_embed: bool,
        load_head: bool,
    ) -> Result<Self, String> {
        let dir = dir.as_ref();
        let config = ModelConfig::from_file(dir.join("config.json"))?;
        if start_layer > end_layer || end_layer > config.num_hidden_layers {
            return Err(format!(
                "invalid layer range {start_layer}..{end_layer} for model with {} layers",
                config.num_hidden_layers
            ));
        }

        let sf = SafetensorsFile::open(dir.join("model.safetensors"))?;
        let mut file = sf.open_file()?;

        let load_mat = |file: &mut std::fs::File, name: &str| -> Result<Bf16Matrix, String> {
            let (shape, data) = sf.load_tensor_bf16_with(file, name)?;
            if shape.len() != 2 {
                return Err(format!("expected 2D weight for '{name}', got {:?}", shape));
            }
            Bf16Matrix::new(shape[0], shape[1], data)
        };

        let load_vec = |file: &mut std::fs::File, name: &str| -> Result<Vec<f32>, String> {
            Ok(sf.load_tensor_f32_with(file, name)?.data)
        };

        let load_opt_vec =
            |file: &mut std::fs::File, name: &str| -> Result<Option<Vec<f32>>, String> {
                if sf.contains(name) {
                    Ok(Some(sf.load_tensor_f32_with(file, name)?.data))
                } else {
                    Ok(None)
                }
            };

        let embed_tokens = if load_embed || (load_head && config.tie_word_embeddings) {
            Some(load_mat(&mut file, "model.embed_tokens.weight")?)
        } else {
            None
        };
        let final_norm = if load_head {
            Some(load_vec(&mut file, "model.norm.weight")?)
        } else {
            None
        };
        let lm_head = if load_head && !config.tie_word_embeddings && sf.contains("lm_head.weight") {
            Some(load_mat(&mut file, "lm_head.weight")?)
        } else {
            None
        };

        let mut layers = Vec::with_capacity(end_layer - start_layer);
        for i in start_layer..end_layer {
            let p = format!("model.layers.{i}");
            layers.push(TransformerLayer {
                input_layernorm: load_vec(&mut file, &format!("{p}.input_layernorm.weight"))?,
                q_proj: load_mat(&mut file, &format!("{p}.self_attn.q_proj.weight"))?,
                q_bias: load_opt_vec(&mut file, &format!("{p}.self_attn.q_proj.bias"))?,
                k_proj: load_mat(&mut file, &format!("{p}.self_attn.k_proj.weight"))?,
                k_bias: load_opt_vec(&mut file, &format!("{p}.self_attn.k_proj.bias"))?,
                v_proj: load_mat(&mut file, &format!("{p}.self_attn.v_proj.weight"))?,
                v_bias: load_opt_vec(&mut file, &format!("{p}.self_attn.v_proj.bias"))?,
                o_proj: load_mat(&mut file, &format!("{p}.self_attn.o_proj.weight"))?,
                post_attention_layernorm: load_vec(
                    &mut file,
                    &format!("{p}.post_attention_layernorm.weight"),
                )?,
                gate_proj: load_mat(&mut file, &format!("{p}.mlp.gate_proj.weight"))?,
                up_proj: load_mat(&mut file, &format!("{p}.mlp.up_proj.weight"))?,
                down_proj: load_mat(&mut file, &format!("{p}.mlp.down_proj.weight"))?,
            });
        }

        let num_threads = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);

        Ok(Self {
            config,
            start_layer,
            end_layer,
            embed_tokens,
            layers,
            final_norm,
            lm_head,
            num_threads,
        })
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

    /// Runs `buf.x` through all locally held Transformer layers at sequence position `pos`,
    /// updating `cache` in-place.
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

        for (local_idx, layer) in self.layers.iter().enumerate() {
            // Pre-attention RMSNorm
            rms_norm(&buf.x, &layer.input_layernorm, cfg.rms_norm_eps, &mut buf.x_norm);

            // Q, K, V projections
            matvec_bf16(
                &layer.q_proj,
                layer.q_bias.as_deref(),
                &buf.x_norm,
                &mut buf.q,
                self.num_threads,
            );
            matvec_bf16(
                &layer.k_proj,
                layer.k_bias.as_deref(),
                &buf.x_norm,
                &mut buf.k,
                self.num_threads,
            );
            matvec_bf16(
                &layer.v_proj,
                layer.v_bias.as_deref(),
                &buf.x_norm,
                &mut buf.v,
                self.num_threads,
            );

            // Split-half RoPE
            apply_rope(&mut buf.q, n_heads, head_dim, pos, cfg.rope_theta);
            apply_rope(&mut buf.k, n_kv_heads, head_dim, pos, cfg.rope_theta);

            // Append K, V to local cache
            cache.k[local_idx].extend_from_slice(&buf.k);
            cache.v[local_idx].extend_from_slice(&buf.v);

            // Grouped-Query Attention (GQA)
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

            // Output projection + residual add
            matvec_bf16(&layer.o_proj, None, &buf.attn_out, &mut buf.proj_out, self.num_threads);
            for (dst, &src) in buf.x.iter_mut().zip(buf.proj_out.iter()) {
                *dst += src;
            }

            // Post-attention RMSNorm + SwiGLU MLP
            rms_norm(
                &buf.x,
                &layer.post_attention_layernorm,
                cfg.rms_norm_eps,
                &mut buf.x_norm,
            );
            matvec_bf16(&layer.gate_proj, None, &buf.x_norm, &mut buf.gate, self.num_threads);
            matvec_bf16(&layer.up_proj, None, &buf.x_norm, &mut buf.up, self.num_threads);

            for (g, &u) in buf.gate.iter_mut().zip(buf.up.iter()) {
                let gv = *g;
                let silu = gv / (1.0 + (-gv).exp());
                *g = silu * u;
            }

            matvec_bf16(&layer.down_proj, None, &buf.gate, &mut buf.proj_out, self.num_threads);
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
        let head = self
            .lm_head
            .as_ref()
            .or(self.embed_tokens.as_ref())
            .ok_or("lm_head / embed_tokens not loaded on this node")?;

        rms_norm(&buf.x, final_norm, self.config.rms_norm_eps, &mut buf.x_norm);
        matvec_bf16(head, None, &buf.x_norm, &mut buf.logits, self.num_threads);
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

/// Split-half Rotary Position Embedding (HuggingFace Qwen2 / Llama convention).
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
            let angle = pos_f * freq;
            let (sin, cos) = angle.sin_cos();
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

/// Parallel matrix-vector multiply: `out[r] = dot(W_bf16[r], x) + bias[r]`.
pub fn matvec_bf16(
    mat: &Bf16Matrix,
    bias: Option<&[f32]>,
    x: &[f32],
    out: &mut [f32],
    num_threads: usize,
) {
    let rows = mat.rows;
    let cols = mat.cols;
    debug_assert_eq!(x.len(), cols);
    debug_assert_eq!(out.len(), rows);

    // For small matrices, avoid thread spawn overhead.
    if num_threads <= 1 || rows < 256 {
        compute_rows(mat, bias, x, out, 0);
        return;
    }

    let threads = num_threads.min(rows);
    let chunk_rows = rows.div_ceil(threads);

    thread::scope(|s| {
        for (chunk_idx, out_chunk) in out.chunks_mut(chunk_rows).enumerate() {
            let start_row = chunk_idx * chunk_rows;
            s.spawn(move || {
                compute_rows(mat, bias, x, out_chunk, start_row);
            });
        }
    });
}

#[inline]
fn compute_rows(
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
        // xorshift64*
        let mut x = self.rng_state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng_state = x;
        let val = x.wrapping_mul(0x2545F4914F6CDD1D);
        ((val >> 40) as f32) / ((1u32 << 24) as f32)
    }

    /// Selects the next token ID from `logits`.
    pub fn sample(&mut self, logits: &[f32]) -> u32 {
        if self.temperature <= 0.0 {
            // Greedy argmax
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

        // Top-p (nucleus) filtering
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

    #[test]
    fn rms_norm_unit_weights() {
        let x = [3.0f32, 4.0];
        let w = [1.0f32, 1.0];
        let mut out = [0.0f32; 2];
        rms_norm(&x, &w, 0.0, &mut out);
        // rms = sqrt((9 + 16) / 2) = sqrt(12.5)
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
}
