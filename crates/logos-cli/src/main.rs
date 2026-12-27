mod server;

use std::io::{self, Read, Write};
use std::path::Path;
use std::time::Instant;

use logos_core::config::ModelConfig;
use logos_core::distributed::{self, WorkerClient};
use logos_core::model::{KvCache, QuantMode, Qwen2Model, Sampler, ScratchBuffers};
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
        Some("worker") => {
            if let Err(err) = cmd_worker(&args[2..]) {
                eprintln!("worker failed: {err}");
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
            println!("  logos generate <model_dir> <prompt> [--max-tokens N] [--temp T] [--worker host:port --split K]");
            println!("  logos serve <model_dir> [--bind 127.0.0.1] [--port 8080] [--worker host:port --split K]");
            println!("  logos worker <model_dir> --layers START..END [--bind 0.0.0.0] [--port 9000]");
        }
    }
}

fn cmd_serve(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err(
            "Usage: logos serve <model_dir> [--bind 127.0.0.1] [--port 8080] [--worker host:port --split K]"
                .to_string(),
        );
    }
    let model_dir = Path::new(&args[0]);
    let mut bind = "127.0.0.1".to_string();
    let mut port: u16 = 8080;
    let mut worker: Option<String> = None;
    let mut split: Option<usize> = None;
    let mut quant = QuantMode::Bf16;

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
            "--worker" => {
                i += 1;
                worker = Some(args.get(i).ok_or("missing value for --worker")?.clone());
            }
            "--split" => {
                i += 1;
                split = Some(
                    args.get(i)
                        .ok_or("missing value for --split")?
                        .parse()
                        .map_err(|_| "invalid --split")?,
                );
            }
            "--quant" => {
                i += 1;
                quant = QuantMode::parse(args.get(i).ok_or("missing value for --quant")?)?;
            }
            other => return Err(format!("unknown option '{other}'")),
        }
        i += 1;
    }

    server::run_server(model_dir, &bind, port, worker.as_deref(), split, quant)
}

fn cmd_worker(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err(
            "Usage: logos worker <model_dir> --layers START..END [--bind 0.0.0.0] [--port 9000]"
                .to_string(),
        );
    }
    let model_dir = Path::new(&args[0]);
    let mut bind = "0.0.0.0".to_string();
    let mut port: u16 = 9000;
    let mut layers_spec: Option<String> = None;
    let mut quant = QuantMode::Bf16;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--layers" => {
                i += 1;
                layers_spec = Some(args.get(i).ok_or("missing value for --layers")?.clone());
            }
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
            "--quant" => {
                i += 1;
                quant = QuantMode::parse(args.get(i).ok_or("missing value for --quant")?)?;
            }
            other => return Err(format!("unknown option '{other}'")),
        }
        i += 1;
    }

    let cfg = ModelConfig::from_file(model_dir.join("config.json"))?;
    let (start, end) = if let Some(spec) = layers_spec {
        let (s, e) = spec
            .split_once("..")
            .ok_or("invalid --layers format, expected START..END")?;
        (
            s.parse::<usize>().map_err(|_| "invalid start layer")?,
            e.parse::<usize>().map_err(|_| "invalid end layer")?,
        )
    } else {
        (cfg.num_hidden_layers / 2, cfg.num_hidden_layers)
    };

    let t0 = Instant::now();
    eprintln!(
        "[logos-worker] loading layers {start}..{end} ({}) from {}...",
        quant.as_str(),
        model_dir.display()
    );
    let model = Qwen2Model::load_layer_range_with_quant(model_dir, start, end, false, false, quant)?;
    eprintln!(
        "[logos-worker] loaded {} layers ({}, {:.0} MiB, {} threads) in {:.2}s",
        model.layers.len(),
        model.quant.as_str(),
        model.weight_memory_mib(),
        model.num_threads,
        t0.elapsed().as_secs_f64()
    );
    distributed::run_worker_server(&model, &bind, port)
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
    let mut worker_addr: Option<String> = None;
    let mut split_layer: Option<usize> = None;
    let mut quant = QuantMode::Bf16;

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
            "--worker" => {
                i += 1;
                worker_addr = Some(args.get(i).ok_or("missing value for --worker")?.clone());
            }
            "--split" => {
                i += 1;
                split_layer = Some(
                    args.get(i)
                        .ok_or("missing value for --split")?
                        .parse()
                        .map_err(|_| "invalid --split")?,
                );
            }
            "--quant" => {
                i += 1;
                quant = QuantMode::parse(args.get(i).ok_or("missing value for --quant")?)?;
            }
            other => return Err(format!("unknown option '{other}'")),
        }
        i += 1;
    }

    let t0 = Instant::now();
    eprintln!(
        "[logos] loading tokenizer & model ({}) from {}...",
        quant.as_str(),
        model_dir.display()
    );
    let tokenizer = Tokenizer::from_file(model_dir.join("tokenizer.json"))?;
    let (model, mut worker) = if let Some(w_addr) = worker_addr.as_deref() {
        let cfg = ModelConfig::from_file(model_dir.join("config.json"))?;
        let split = split_layer.unwrap_or(cfg.num_hidden_layers / 2);
        let w = WorkerClient::connect(w_addr)?;
        eprintln!("[logos] connected to worker {w_addr}: {}", w.info);
        let m = Qwen2Model::load_layer_range_with_quant(model_dir, 0, split, true, true, quant)?;
        (m, Some(w))
    } else {
        (Qwen2Model::load_from_dir_with_quant(model_dir, quant)?, None)
    };
    let load_secs = t0.elapsed().as_secs_f64();
    eprintln!(
        "[logos] loaded local layers {}..{} ({}, {:.0} MiB, {} threads) in {:.2}s",
        model.start_layer,
        model.end_layer,
        model.quant.as_str(),
        model.weight_memory_mib(),
        model.num_threads,
        load_secs
    );

    let full_prompt = if raw_prompt {
        prompt_arg.clone()
    } else {
        tokenizer.format_chat_prompt(None, prompt_arg)
    };
    let prompt_ids = tokenizer.encode(&full_prompt);
    if prompt_ids.is_empty() {
        return Err("prompt encoded to 0 tokens".to_string());
    }

    let mut cache = KvCache::for_layers(&model.config, model.layers.len());
    let mut buf = ScratchBuffers::new(&model.config);
    if let Some(w) = worker.as_mut() {
        w.clear_cache()?;
    }
    let mut sampler = Sampler::new(temperature, top_p, 42);
    let eos_id = model.config.eos_token_id.unwrap_or(151643);

    // Prefill
    let t_prefill = Instant::now();
    for (idx, &tok) in prompt_ids.iter().enumerate() {
        let is_last = idx + 1 == prompt_ids.len();
        let pos = cache.seq_len;
        model.embed_token(tok, &mut buf)?;
        model.forward_local_layers(pos, &mut cache, &mut buf)?;
        if let Some(w) = worker.as_mut() {
            w.forward(pos, &mut buf.x)?;
        }
        if is_last {
            model.compute_logits(&mut buf)?;
        }
    }
    let prefill_secs = t_prefill.elapsed().as_secs_f64();
    let prefill_tps = prompt_ids.len() as f64 / prefill_secs.max(1e-6);

    // Decode loop (streaming)
    let t_decode = Instant::now();
    let mut next_tok = sampler.sample(&buf.logits);
    let mut decoder = tokenizer.stream_decoder();
    let mut generated = 0usize;
    let mut stdout = io::stdout();

    if !raw_prompt
        && tokenizer.detect_chat_format() == logos_core::tokenizer::ChatFormat::DeepSeekR1
    {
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
        let pos = cache.seq_len;
        model.embed_token(next_tok, &mut buf)?;
        model.forward_local_layers(pos, &mut cache, &mut buf)?;
        if let Some(w) = worker.as_mut() {
            w.forward(pos, &mut buf.x)?;
        }
        model.compute_logits(&mut buf)?;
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
