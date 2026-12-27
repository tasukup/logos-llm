//! Model configuration (`config.json`) compatible with Qwen2 / Qwen2.5 and
//! DeepSeek-R1-Distill-Qwen architectures.

use std::fs;
use std::path::Path;

use crate::json::{self, JsonValue};

/// Core hyperparameters for Qwen2 / DeepSeek-R1-Distill-Qwen decoder-only Transformers.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelConfig {
    pub model_type: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub tie_word_embeddings: bool,
    pub bos_token_id: Option<u32>,
    pub eos_token_id: Option<u32>,
}

impl ModelConfig {
    /// Parses a `ModelConfig` from a JSON string.
    pub fn from_json_str(input: &str) -> Result<Self, String> {
        let root = json::parse(input)?;
        let req_usize = |k: &str| -> Result<usize, String> {
            root.get(k)
                .and_then(JsonValue::as_usize)
                .ok_or_else(|| format!("missing or invalid integer field '{k}'"))
        };

        let model_type = root
            .get("model_type")
            .and_then(JsonValue::as_str)
            .unwrap_or("qwen2")
            .to_string();

        let num_attention_heads = req_usize("num_attention_heads")?;
        let num_key_value_heads = root
            .get("num_key_value_heads")
            .and_then(JsonValue::as_usize)
            .unwrap_or(num_attention_heads);

        let rms_norm_eps = root
            .get("rms_norm_eps")
            .and_then(JsonValue::as_f64)
            .unwrap_or(1e-6) as f32;

        let rope_theta = root
            .get("rope_theta")
            .and_then(JsonValue::as_f64)
            .unwrap_or(10_000.0) as f32;

        let tie_word_embeddings = root
            .get("tie_word_embeddings")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false);

        let bos_token_id = extract_token_id(root.get("bos_token_id"));
        let eos_token_id = extract_token_id(root.get("eos_token_id"));

        let cfg = Self {
            model_type,
            vocab_size: req_usize("vocab_size")?,
            hidden_size: req_usize("hidden_size")?,
            intermediate_size: req_usize("intermediate_size")?,
            num_hidden_layers: req_usize("num_hidden_layers")?,
            num_attention_heads,
            num_key_value_heads,
            max_position_embeddings: req_usize("max_position_embeddings")?,
            rms_norm_eps,
            rope_theta,
            tie_word_embeddings,
            bos_token_id,
            eos_token_id,
        };

        if cfg.num_attention_heads == 0 || !cfg.hidden_size.is_multiple_of(cfg.num_attention_heads)
        {
            return Err(format!(
                "hidden_size ({}) must be divisible by num_attention_heads ({})",
                cfg.hidden_size, cfg.num_attention_heads
            ));
        }
        if cfg.num_key_value_heads == 0
            || !cfg
                .num_attention_heads
                .is_multiple_of(cfg.num_key_value_heads)
        {
            return Err(format!(
                "num_attention_heads ({}) must be divisible by num_key_value_heads ({})",
                cfg.num_attention_heads, cfg.num_key_value_heads
            ));
        }

        Ok(cfg)
    }

    /// Loads a `ModelConfig` from a `config.json` file path.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, String> {
        let text = fs::read_to_string(path.as_ref())
            .map_err(|e| format!("failed to read config '{}': {e}", path.as_ref().display()))?;
        Self::from_json_str(&text)
    }

    /// Per-head dimension (`hidden_size / num_attention_heads`).
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }

    /// Number of query heads per KV head (GQA group size).
    pub fn gqa_group_size(&self) -> usize {
        self.num_attention_heads / self.num_key_value_heads
    }
}

fn extract_token_id(val: Option<&JsonValue>) -> Option<u32> {
    let v = val?;
    if let Some(id) = v.as_u64() {
        return u32::try_from(id).ok();
    }
    if let Some(arr) = v.as_array() {
        return arr
            .first()
            .and_then(JsonValue::as_u64)
            .and_then(|id| u32::try_from(id).ok());
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_deepseek_r1_distill_qwen_1_5b_config() {
        let json_str = r#"{
            "architectures": ["Qwen2ForCausalLM"],
            "bos_token_id": 151646,
            "eos_token_id": 151643,
            "hidden_act": "silu",
            "hidden_size": 1536,
            "intermediate_size": 8960,
            "max_position_embeddings": 131072,
            "model_type": "qwen2",
            "num_attention_heads": 12,
            "num_hidden_layers": 28,
            "num_key_value_heads": 2,
            "rms_norm_eps": 1e-06,
            "rope_theta": 10000.0,
            "tie_word_embeddings": false,
            "vocab_size": 151936
        }"#;
        let cfg = ModelConfig::from_json_str(json_str).unwrap();
        assert_eq!(cfg.model_type, "qwen2");
        assert_eq!(cfg.hidden_size, 1536);
        assert_eq!(cfg.num_hidden_layers, 28);
        assert_eq!(cfg.head_dim(), 128);
        assert_eq!(cfg.gqa_group_size(), 6);
        assert_eq!(cfg.bos_token_id, Some(151646));
        assert_eq!(cfg.eos_token_id, Some(151643));
    }
}
