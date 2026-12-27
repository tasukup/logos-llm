mod server;

use std::io::{self, Read, Write};
use std::path::Path;
use std::time::Instant;

use logos_core::config::ModelConfig;
use logos_core::model::{KvCache, Qwen2Model, Sampler, ScratchBuffers};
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

    match args.get(1).map(String::as_str) {
        Some("inspect") => {
            let Some(target) = args.get(2) else {
                eprintln!("Usage: logos inspect <model.safetensors | config.json>");
                std::process::exit(1);
            };
            if let Err(err) = cmd_inspect(Path::new(target)) {
                eprintln!("inspect failed: {err}");
                std::process::exit(1);
            }
        }
        Some("tokenize") => {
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
        }
        Some("generate") => {
            if let Err(err) = cmd_generate(&args[2..]) {
                eprintln!("generate failed: {err}");
                std::process::exit(1);
            }
        }
        Some("serve") => {
            if let Err(err) = cmd_serve(&args[2..]) {
                eprintln!("serve failed: {err}");
                std::process::exit(1);
            }
        }
        _ => {
            println!("{}", logos_core::runtime_info());
            println!("Usage:");
            println!("  logos --info");
            println!("  logos --stdin");
            println!("  logos inspect <model.safetensors | config.json>");
            println!("  logos tokenize <tokenizer.json> <text>");
            println!("  logos generate <model_dir> <prompt> [--max-tokens N] [--temp T] [--raw]");
            println!("  logos serve <model_dir> [--bind 127.0.0.1] [--port 8080]");
        }
    }
}

fn cmd_serve(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("Usage: logos serve <model_dir> [--bind 127.0.0.1] [--port 8080]".to_string());
    }
    let model_dir = Path::new(&args[0]);
    let mut bind = "127.0.0.1".to_string();
    let mut port: u16 = 8080;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--bind" => {
                i += 1;
                bind = args.get(i).ok_or("missing value for --bind")?.clone();
            }
            "--port" => {
                i += 1;
                port = args
                    .get(i)
                    .ok_or("missing value for --port")?
                    .parse()
                    .map_err(|_| "invalid --port")?;
            }
            other => return Err(format!("unknown option '{other}'")),
        }
        i += 1;
    }

    server::run_server(model_dir, &bind, port)
}

fn cmd_generate(args: &[String]) -> Result<(), String> {
    if args.len() < 2 {
        return Err(
            "Usage: logos generate <model_dir> <prompt> [--max-tokens N] [--temp T] [--raw]"
                .to_string(),
        );
    }
    let model_dir = Path::new(&args[0]);
    let prompt_arg = &args[1];

    let mut max_tokens: usize = 128;
    let mut temperature: f32 = 0.0;
    let mut top_p: f32 = 0.95;
    let mut raw_prompt = false;

    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--max-tokens" => {
                i += 1;
                max_tokens = args
                    .get(i)
                    .ok_or("missing value for --max-tokens")?
                    .parse()
                    .map_err(|_| "invalid --max-tokens")?;
            }
            "--temp" => {
                i += 1;
                temperature = args
                    .get(i)
                    .ok_or("missing value for --temp")?
                    .parse()
                    .map_err(|_| "invalid --temp")?;
            }
            "--top-p" => {
                i += 1;
                top_p = args
                    .get(i)
                    .ok_or("missing value for --top-p")?
                    .parse()
                    .map_err(|_| "invalid --top-p")?;
            }
            "--raw" => {
                raw_prompt = true;
            }
            other => return Err(format!("unknown option '{other}'")),
        }
        i += 1;
    }

    let t0 = Instant::now();
    eprintln!("[logos] loading tokenizer & model from {}...", model_dir.display());
    let tokenizer = Tokenizer::from_file(model_dir.join("tokenizer.json"))?;
    let model = Qwen2Model::load_from_dir(model_dir)?;
    let load_secs = t0.elapsed().as_secs_f64();
    eprintln!(
        "[logos] loaded {} layers ({} threads) in {:.2}s",
        model.config.num_hidden_layers, model.num_threads, load_secs
    );

    let full_prompt = if raw_prompt {
        prompt_arg.clone()
    } else {
        Tokenizer::format_deepseek_r1_prompt(None, prompt_arg)
    };
    let prompt_ids = tokenizer.encode(&full_prompt);
    if prompt_ids.is_empty() {
        return Err("prompt encoded to 0 tokens".to_string());
    }

    let mut cache = KvCache::new(&model.config);
    let mut buf = ScratchBuffers::new(&model.config);
    let mut sampler = Sampler::new(temperature, top_p, 42);
    let eos_id = model.config.eos_token_id.unwrap_or(151643);

    // Prefill
    let t_prefill = Instant::now();
    for (idx, &tok) in prompt_ids.iter().enumerate() {
        let is_last = idx + 1 == prompt_ids.len();
        model.forward_token(tok, &mut cache, &mut buf, is_last)?;
    }
    let prefill_secs = t_prefill.elapsed().as_secs_f64();
    let prefill_tps = prompt_ids.len() as f64 / prefill_secs.max(1e-6);

    // Decode loop (streaming)
    let t_decode = Instant::now();
    let mut next_tok = sampler.sample(&buf.logits);
    let mut decoder = tokenizer.stream_decoder();
    let mut generated = 0usize;
    let mut stdout = io::stdout();

    if !raw_prompt {
        println!("<think>");
        let _ = stdout.flush();
    }

    while generated < max_tokens {
        if next_tok == eos_id {
            break;
        }
        let piece = decoder.push(next_tok);
        if !piece.is_empty() {
            print!("{piece}");
            let _ = stdout.flush();
        }
        generated += 1;
        if generated >= max_tokens {
            break;
        }
        model.forward_token(next_tok, &mut cache, &mut buf, true)?;
        next_tok = sampler.sample(&buf.logits);
    }

    let tail = decoder.finish();
    if !tail.is_empty() {
        print!("{tail}");
    }
    println!();

    let decode_secs = t_decode.elapsed().as_secs_f64();
    let decode_tps = generated as f64 / decode_secs.max(1e-6);
    eprintln!(
        "[logos] prefill: {} tok ({:.2} tok/s) | decode: {} tok ({:.2} tok/s)",
        prompt_ids.len(),
        prefill_tps,
        generated,
        decode_tps
    );

    Ok(())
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
