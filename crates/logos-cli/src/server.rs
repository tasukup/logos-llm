//! Zero-dependency local HTTP/1.1 & SSE server for `logos serve`.
//!
//! Endpoints:
//! - `GET /`                    — Embedded single-file Web Cockpit UI
//! - `GET /api/info`            — Runtime & model metadata JSON
//! - `POST /api/generate`       — SSE token streaming (`data: {"type":"token","text":...}`)
//! - `POST /v1/chat/completions` — OpenAI-compatible JSON endpoint (for Gemini & external tools)

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::time::Instant;

use logos_core::config::ModelConfig;
use logos_core::distributed::WorkerClient;
use logos_core::json::{self, JsonValue};
use logos_core::model::{KvCache, QuantMode, Qwen2Model, Sampler, ScratchBuffers};
use logos_core::tokenizer::Tokenizer;

const COCKPIT_HTML: &str = include_str!("cockpit.html");

struct ServerState {
    model: Qwen2Model,
    tokenizer: Tokenizer,
    cache: KvCache,
    buf: ScratchBuffers,
    worker: Option<WorkerClient>,
}

pub fn run_server(
    model_dir: &Path,
    bind: &str,
    port: u16,
    worker_addr: Option<&str>,
    split_layer: Option<usize>,
    quant: QuantMode,
) -> Result<(), String> {
    let t0 = Instant::now();
    eprintln!(
        "[logos] loading tokenizer & model ({}) from {}...",
        quant.as_str(),
        model_dir.display()
    );
    let tokenizer = Tokenizer::from_file(model_dir.join("tokenizer.json"))?;

    let (model, worker) = if let Some(w_addr) = worker_addr {
        let cfg = ModelConfig::from_file(model_dir.join("config.json"))?;
        let split = split_layer.unwrap_or(cfg.num_hidden_layers / 2);
        let worker = WorkerClient::connect(w_addr)?;
        eprintln!("[logos] connected to worker {w_addr}: {}", worker.info);
        let model = Qwen2Model::load_layer_range_with_quant(model_dir, 0, split, true, true, quant)?;
        (model, Some(worker))
    } else {
        (Qwen2Model::load_from_dir_with_quant(model_dir, quant)?, None)
    };

    let cache = KvCache::for_layers(&model.config, model.layers.len());
    let buf = ScratchBuffers::new(&model.config);
    eprintln!(
        "[logos] loaded local layers {}..{} ({}, {:.0} MiB, {} threads) in {:.2}s",
        model.start_layer,
        model.end_layer,
        model.quant.as_str(),
        model.weight_memory_mib(),
        model.num_threads,
        t0.elapsed().as_secs_f64()
    );

    let mut state = ServerState {
        model,
        tokenizer,
        cache,
        buf,
        worker,
    };

    let addr = format!("{bind}:{port}");
    let listener =
        TcpListener::bind(&addr).map_err(|e| format!("failed to bind '{addr}': {e}"))?;
    eprintln!("[logos] Web Cockpit & API ready at http://{addr}");
    eprintln!("[logos] Endpoints: GET /, GET /api/info, POST /api/generate, POST /v1/chat/completions");

    for incoming in listener.incoming() {
        match incoming {
            Ok(stream) => {
                if let Err(err) = handle_connection(stream, &mut state) {
                    eprintln!("[logos] request error: {err}");
                }
            }
            Err(err) => eprintln!("[logos] accept error: {err}"),
        }
    }
    Ok(())
}

fn handle_connection(mut stream: TcpStream, state: &mut ServerState) -> Result<(), String> {
    let mut reader = BufReader::new(
        stream
            .try_clone()
            .map_err(|e| format!("clone stream failed: {e}"))?,
    );

    let mut request_line = String::new();
    let n = reader
        .read_line(&mut request_line)
        .map_err(|e| format!("read request line failed: {e}"))?;
    if n == 0 {
        return Ok(());
    }

    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("");
    let path = parts.next().unwrap_or("/");

    let mut content_length: usize = 0;
    loop {
        let mut line = String::new();
        reader
            .read_line(&mut line)
            .map_err(|e| format!("read header failed: {e}"))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                content_length = v.trim().parse().unwrap_or(0);
            }
        }
    }

    let mut body = vec![0u8; content_length];
    if content_length > 0 {
        reader
            .read_exact(&mut body)
            .map_err(|e| format!("read body failed: {e}"))?;
    }
    let body_str = String::from_utf8_lossy(&body);

    match (method, path) {
        ("OPTIONS", _) => write_http_response(&mut stream, "204 No Content", "text/plain", ""),
        ("GET", "/") | ("GET", "/index.html") => {
            write_http_response(&mut stream, "200 OK", "text/html; charset=utf-8", COCKPIT_HTML)
        }
        ("GET", "/api/info") => {
            let cfg = &state.model.config;
            let worker_field = match &state.worker {
                Some(w) => format!("\"{}\"", json_escape(&format!("{} ({})", w.addr, w.info))),
                None => "null".to_string(),
            };
            let json = format!(
                "{{\"runtime\":\"{}\",\"model_type\":\"{}\",\"quant\":\"{}\",\"weight_mib\":{:.0},\"chat_format\":\"{}\",\"local_layers\":\"{}..{}\",\"num_hidden_layers\":{},\"hidden_size\":{},\"num_attention_heads\":{},\"num_key_value_heads\":{},\"vocab_size\":{},\"num_threads\":{},\"worker\":{}}}",
                json_escape(&logos_core::runtime_info()),
                json_escape(&cfg.model_type),
                state.model.quant.as_str(),
                state.model.weight_memory_mib(),
                state.tokenizer.detect_chat_format().as_str(),
                state.model.start_layer,
                state.model.end_layer,
                cfg.num_hidden_layers,
                cfg.hidden_size,
                cfg.num_attention_heads,
                cfg.num_key_value_heads,
                cfg.vocab_size,
                state.model.num_threads,
                worker_field,
            );
            write_http_response(&mut stream, "200 OK", "application/json", &json)
        }
        ("POST", "/api/generate") => handle_sse_generate(&mut stream, &body_str, state),
        ("POST", "/v1/chat/completions") => handle_chat_completions(&mut stream, &body_str, state),
        _ => write_http_response(
            &mut stream,
            "404 Not Found",
            "application/json",
            "{\"error\":\"not found\"}",
        ),
    }
}

fn handle_sse_generate(
    stream: &mut TcpStream,
    body_str: &str,
    state: &mut ServerState,
) -> Result<(), String> {
    let req = json::parse(body_str)?;
    let prompt = req
        .get("prompt")
        .and_then(JsonValue::as_str)
        .ok_or("missing 'prompt'")?;
    let system = req
        .get("system")
        .and_then(JsonValue::as_str)
        .filter(|s| !s.is_empty());
    let max_tokens = req
        .get("max_tokens")
        .and_then(JsonValue::as_usize)
        .unwrap_or(256)
        .min(2048);
    let temperature = req
        .get("temperature")
        .and_then(JsonValue::as_f64)
        .unwrap_or(0.0) as f32;
    let top_p = req
        .get("top_p")
        .and_then(JsonValue::as_f64)
        .unwrap_or(0.95) as f32;

    let headers = "HTTP/1.1 200 OK\r\n\
                   Content-Type: text/event-stream; charset=utf-8\r\n\
                   Cache-Control: no-cache\r\n\
                   Access-Control-Allow-Origin: *\r\n\
                   Connection: close\r\n\r\n";
    stream
        .write_all(headers.as_bytes())
        .map_err(|e| format!("write SSE headers failed: {e}"))?;

    let full_prompt = state.tokenizer.format_chat_prompt(system, prompt);
    let prompt_ids = state.tokenizer.encode(&full_prompt);
    clear_all_caches(state)?;

    let t_prefill = Instant::now();
    for (idx, &tok) in prompt_ids.iter().enumerate() {
        let is_last = idx + 1 == prompt_ids.len();
        forward_step(
            &state.model,
            &mut state.cache,
            &mut state.buf,
            state.worker.as_mut(),
            tok,
            is_last,
        )?;
    }
    let prefill_tps = prompt_ids.len() as f64 / t_prefill.elapsed().as_secs_f64().max(1e-6);

    let t_decode = Instant::now();
    let mut sampler = Sampler::new(temperature, top_p, 42);
    let mut next_tok = sampler.sample(&state.buf.logits);
    let mut decoder = state.tokenizer.stream_decoder();
    let eos_id = state.model.config.eos_token_id.unwrap_or(151643);
    let mut generated = 0usize;

    while generated < max_tokens {
        if next_tok == eos_id {
            break;
        }
        let piece = decoder.push(next_tok);
        if !piece.is_empty() {
            let line = format!(
                "data: {{\"type\":\"token\",\"text\":\"{}\"}}\n\n",
                json_escape(&piece)
            );
            if stream.write_all(line.as_bytes()).is_err() {
                return Ok(()); // Client disconnected / aborted
            }
            let _ = stream.flush();
        }
        generated += 1;
        if generated >= max_tokens {
            break;
        }
        forward_step(
            &state.model,
            &mut state.cache,
            &mut state.buf,
            state.worker.as_mut(),
            next_tok,
            true,
        )?;
        next_tok = sampler.sample(&state.buf.logits);
    }

    let tail = decoder.finish();
    if !tail.is_empty() {
        let line = format!(
            "data: {{\"type\":\"token\",\"text\":\"{}\"}}\n\n",
            json_escape(&tail)
        );
        let _ = stream.write_all(line.as_bytes());
    }

    let decode_tps = generated as f64 / t_decode.elapsed().as_secs_f64().max(1e-6);
    let done_evt = format!(
        "data: {{\"type\":\"done\",\"prefill_tokens\":{},\"prefill_tps\":{:.2},\"decode_tokens\":{},\"decode_tps\":{:.2}}}\n\n",
        prompt_ids.len(),
        prefill_tps,
        generated,
        decode_tps
    );
    let _ = stream.write_all(done_evt.as_bytes());
    let _ = stream.flush();
    Ok(())
}

fn handle_chat_completions(
    stream: &mut TcpStream,
    body_str: &str,
    state: &mut ServerState,
) -> Result<(), String> {
    let req = json::parse(body_str)?;
    let messages = req
        .get("messages")
        .and_then(JsonValue::as_array)
        .ok_or("missing 'messages' array")?;

    let mut system_parts = Vec::new();
    let mut user_parts = Vec::new();
    for msg in messages {
        let role = msg.get("role").and_then(JsonValue::as_str).unwrap_or("");
        let content = msg.get("content").and_then(JsonValue::as_str).unwrap_or("");
        match role {
            "system" => system_parts.push(content),
            "user" => user_parts.push(content),
            _ => {}
        }
    }
    let system_joined = system_parts.join("\n");
    let user_joined = user_parts.join("\n");
    let max_tokens = req
        .get("max_tokens")
        .and_then(JsonValue::as_usize)
        .unwrap_or(256)
        .min(2048);
    let temperature = req
        .get("temperature")
        .and_then(JsonValue::as_f64)
        .unwrap_or(0.0) as f32;
    let top_p = req
        .get("top_p")
        .and_then(JsonValue::as_f64)
        .unwrap_or(0.95) as f32;

    let full_prompt = state.tokenizer.format_chat_prompt(
        if system_joined.is_empty() {
            None
        } else {
            Some(&system_joined)
        },
        &user_joined,
    );
    let prompt_ids = state.tokenizer.encode(&full_prompt);
    clear_all_caches(state)?;

    for (idx, &tok) in prompt_ids.iter().enumerate() {
        let is_last = idx + 1 == prompt_ids.len();
        forward_step(
            &state.model,
            &mut state.cache,
            &mut state.buf,
            state.worker.as_mut(),
            tok,
            is_last,
        )?;
    }

    let mut sampler = Sampler::new(temperature, top_p, 42);
    let mut next_tok = sampler.sample(&state.buf.logits);
    let mut decoder = state.tokenizer.stream_decoder();
    let eos_id = state.model.config.eos_token_id.unwrap_or(151643);
    let mut generated = 0usize;
    let mut out = if state.tokenizer.detect_chat_format() == logos_core::tokenizer::ChatFormat::DeepSeekR1 {
        String::from("<think>\n")
    } else {
        String::new()
    };

    while generated < max_tokens {
        if next_tok == eos_id {
            break;
        }
        out.push_str(&decoder.push(next_tok));
        generated += 1;
        if generated >= max_tokens {
            break;
        }
        forward_step(
            &state.model,
            &mut state.cache,
            &mut state.buf,
            state.worker.as_mut(),
            next_tok,
            true,
        )?;
        next_tok = sampler.sample(&state.buf.logits);
    }
    out.push_str(&decoder.finish());

    let resp = format!(
        "{{\"id\":\"logos-1\",\"object\":\"chat.completion\",\"model\":\"logos-llm\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":\"{}\"}},\"finish_reason\":\"stop\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}}}",
        json_escape(&out),
        prompt_ids.len(),
        generated,
        prompt_ids.len() + generated
    );
    write_http_response(stream, "200 OK", "application/json", &resp)
}

fn clear_all_caches(state: &mut ServerState) -> Result<(), String> {
    state.cache.clear();
    if let Some(worker) = state.worker.as_mut() {
        worker.clear_cache()?;
    }
    Ok(())
}

fn forward_step(
    model: &Qwen2Model,
    cache: &mut KvCache,
    buf: &mut ScratchBuffers,
    worker: Option<&mut WorkerClient>,
    token_id: u32,
    compute_logits: bool,
) -> Result<(), String> {
    let pos = cache.seq_len;
    model.embed_token(token_id, buf)?;
    model.forward_local_layers(pos, cache, buf)?;
    if let Some(w) = worker {
        w.forward(pos, &mut buf.x)?;
    }
    if compute_logits {
        model.compute_logits(buf)?;
    }
    Ok(())
}

fn write_http_response(
    stream: &mut TcpStream,
    status: &str,
    content_type: &str,
    body: &str,
) -> Result<(), String> {
    let header = format!(
        "HTTP/1.1 {status}\r\n\
         Content-Type: {content_type}\r\n\
         Content-Length: {}\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Access-Control-Allow-Headers: Content-Type\r\n\
         Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
         Connection: close\r\n\r\n",
        body.len()
    );
    stream
        .write_all(header.as_bytes())
        .and_then(|_| stream.write_all(body.as_bytes()))
        .and_then(|_| stream.flush())
        .map_err(|e| format!("write response failed: {e}"))
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out
}
