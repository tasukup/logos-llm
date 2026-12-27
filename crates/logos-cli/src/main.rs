use std::io::{self, Read};
use std::path::Path;

use logos_core::config::ModelConfig;
use logos_core::safetensors::SafetensorsFile;
use logos_core::tokenizer::Tokenizer;

fn main() {
    let args: Vec<String> = std::env::args().collect();

    if args.iter().any(|a| a == "--info" || a == "-i") {
        println!("{}", logos_core::runtime_info());
        return;
    }

    if args.iter().any(|a| a == "--stdin") {
        let mut input = String::new();
        if let Err(err) = io::stdin().read_to_string(&mut input) {
            eprintln!("error reading stdin: {err}");
            std::process::exit(1);
        }
        println!("[logos-llm] received {} bytes from stdin", input.len());
        return;
    }

    if args.get(1).map(String::as_str) == Some("inspect") {
        let Some(target) = args.get(2) else {
            eprintln!("Usage: logos inspect <model.safetensors | config.json>");
            std::process::exit(1);
        };
        if let Err(err) = cmd_inspect(Path::new(target)) {
            eprintln!("inspect failed: {err}");
            std::process::exit(1);
        }
        return;
    }

    if args.get(1).map(String::as_str) == Some("tokenize") {
        let (Some(tok_path), Some(text)) = (args.get(2), args.get(3)) else {
            eprintln!("Usage: logos tokenize <tokenizer.json> <text>");
            std::process::exit(1);
        };
        let tok = match Tokenizer::from_file(tok_path) {
            Ok(t) => t,
            Err(err) => {
                eprintln!("failed to load tokenizer: {err}");
                std::process::exit(1);
            }
        };
        let ids = tok.encode(text);
        let decoded = tok.decode(&ids);
        println!("vocab_size: {}", tok.vocab_size());
        println!("token_ids ({}): {:?}", ids.len(), ids);
        println!("decoded:    {decoded:?}");
        return;
    }

    println!("{}", logos_core::runtime_info());
    println!("Usage: logos [--info | --stdin | inspect <file> | tokenize <tokenizer.json> <text>]");
}

fn cmd_inspect(path: &Path) -> Result<(), String> {
    let ext = path.extension().and_then(|s| s.to_str()).unwrap_or("");
    match ext {
        "json" => {
            let cfg = ModelConfig::from_file(path)?;
            println!("ModelConfig ({}):", path.display());
            println!("  model_type:              {}", cfg.model_type);
            println!("  vocab_size:              {}", cfg.vocab_size);
            println!("  hidden_size:             {}", cfg.hidden_size);
            println!("  intermediate_size:       {}", cfg.intermediate_size);
            println!("  num_hidden_layers:       {}", cfg.num_hidden_layers);
            println!(
                "  attention_heads / kv:    {} / {} (head_dim={}, gqa_group={})",
                cfg.num_attention_heads,
                cfg.num_key_value_heads,
                cfg.head_dim(),
                cfg.gqa_group_size()
            );
            println!("  max_position_embeddings: {}", cfg.max_position_embeddings);
            println!("  rms_norm_eps:            {}", cfg.rms_norm_eps);
            println!("  rope_theta:              {}", cfg.rope_theta);
            println!("  tie_word_embeddings:     {}", cfg.tie_word_embeddings);
            Ok(())
        }
        "safetensors" => {
            let sf = SafetensorsFile::open(path)?;
            let h = &sf.header;
            println!("Safetensors ({}):", path.display());
            println!("  tensors:          {}", h.tensors.len());
            println!(
                "  total_parameters: {} ({:.2}M)",
                h.total_parameters(),
                h.total_parameters() as f64 / 1e6
            );
            println!(
                "  payload_bytes:    {} ({:.2} MiB)",
                h.total_data_bytes(),
                h.total_data_bytes() as f64 / (1024.0 * 1024.0)
            );
            if !h.metadata.is_empty() {
                println!("  metadata:         {:?}", h.metadata);
            }
            println!("  first 10 tensors:");
            for (name, info) in h.tensors.iter().take(10) {
                println!("    - {name}: {:?} {:?}", info.dtype, info.shape);
            }
            Ok(())
        }
        _ => Err(format!(
            "unsupported file extension for '{}'; expected .safetensors or .json",
            path.display()
        )),
    }
}
