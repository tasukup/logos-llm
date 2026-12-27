//! Zero-dependency TCP binary protocol for distributed Pipeline Parallelism
//! across heterogeneous machines (e.g., Apple M4 macOS + Intel Mac mini Debian Linux).
//!
//! Protocol opcodes:
//! - `0x01` PING        -> `[0x81][len: u32 LE][utf8 info]`
//! - `0x02` CLEAR_CACHE -> `[0x82]`
//! - `0x03` FORWARD     -> Request: `[0x03][pos: u32 LE][len: u32 LE][f32 * len LE]`,
//!   Response: `[0x83][len: u32 LE][f32 * len LE]`

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};

use crate::model::{KvCache, Qwen2Model, ScratchBuffers};

const CMD_PING: u8 = 0x01;
const CMD_CLEAR_CACHE: u8 = 0x02;
const CMD_FORWARD: u8 = 0x03;

const RESP_PING: u8 = 0x81;
const RESP_CLEAR_CACHE: u8 = 0x82;
const RESP_FORWARD: u8 = 0x83;

/// Runs a Pipeline Parallelism worker node serving `model.start_layer..model.end_layer`.
pub fn run_worker_server(model: &Qwen2Model, bind: &str, port: u16) -> Result<(), String> {
    let addr = format!("{bind}:{port}");
    let listener =
        TcpListener::bind(&addr).map_err(|e| format!("worker failed to bind '{addr}': {e}"))?;
    let info = format!(
        "{} layers={}..{}",
        crate::runtime_info(),
        model.start_layer,
        model.end_layer
    );
    eprintln!("[logos-worker] ready on tcp://{addr} ({info})");

    let mut cache = KvCache::for_layers(&model.config, model.layers.len());
    let mut buf = ScratchBuffers::new(&model.config);

    for incoming in listener.incoming() {
        let mut stream = match incoming {
            Ok(s) => s,
            Err(e) => {
                eprintln!("[logos-worker] accept error: {e}");
                continue;
            }
        };
        let _ = stream.set_nodelay(true);
        let peer = stream
            .peer_addr()
            .map(|a| a.to_string())
            .unwrap_or_else(|_| "unknown".to_string());
        eprintln!("[logos-worker] master connected from {peer}");

        if let Err(err) = handle_worker_session(&mut stream, model, &mut cache, &mut buf, &info) {
            eprintln!("[logos-worker] session {peer} ended: {err}");
        }
    }
    Ok(())
}

fn handle_worker_session(
    stream: &mut TcpStream,
    model: &Qwen2Model,
    cache: &mut KvCache,
    buf: &mut ScratchBuffers,
    info: &str,
) -> Result<(), String> {
    let mut op = [0u8; 1];
    loop {
        if let Err(e) = stream.read_exact(&mut op) {
            if e.kind() == std::io::ErrorKind::UnexpectedEof {
                return Ok(());
            }
            return Err(format!("read opcode failed: {e}"));
        }

        match op[0] {
            CMD_PING => {
                let bytes = info.as_bytes();
                stream
                    .write_all(&[RESP_PING])
                    .and_then(|_| stream.write_all(&(bytes.len() as u32).to_le_bytes()))
                    .and_then(|_| stream.write_all(bytes))
                    .and_then(|_| stream.flush())
                    .map_err(|e| format!("write PING resp failed: {e}"))?;
            }
            CMD_CLEAR_CACHE => {
                cache.clear();
                stream
                    .write_all(&[RESP_CLEAR_CACHE])
                    .and_then(|_| stream.flush())
                    .map_err(|e| format!("write CLEAR_CACHE resp failed: {e}"))?;
            }
            CMD_FORWARD => {
                let mut hdr = [0u8; 8];
                stream
                    .read_exact(&mut hdr)
                    .map_err(|e| format!("read FORWARD header failed: {e}"))?;
                let pos = u32::from_le_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]) as usize;
                let len = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) as usize;
                if len != buf.x.len() {
                    return Err(format!(
                        "hidden_size mismatch: worker expects {}, got {len}",
                        buf.x.len()
                    ));
                }

                let mut raw = vec![0u8; len * 4];
                stream
                    .read_exact(&mut raw)
                    .map_err(|e| format!("read FORWARD payload failed: {e}"))?;
                for (dst, &chunk) in buf.x.iter_mut().zip(raw.as_chunks::<4>().0) {
                    *dst = f32::from_le_bytes(chunk);
                }

                model.forward_local_layers(pos, cache, buf)?;

                let mut out_raw = Vec::with_capacity(5 + len * 4);
                out_raw.push(RESP_FORWARD);
                out_raw.extend_from_slice(&(len as u32).to_le_bytes());
                for &v in &buf.x {
                    out_raw.extend_from_slice(&v.to_le_bytes());
                }
                stream
                    .write_all(&out_raw)
                    .and_then(|_| stream.flush())
                    .map_err(|e| format!("write FORWARD resp failed: {e}"))?;
            }
            other => return Err(format!("unknown opcode 0x{other:02x}")),
        }
    }
}

/// Client handle on the Master node talking to a remote Pipeline Parallelism worker.
pub struct WorkerClient {
    stream: TcpStream,
    pub info: String,
    pub addr: String,
}

impl WorkerClient {
    /// Connects to a remote worker at `host:port` and validates connectivity via PING.
    pub fn connect(addr: &str) -> Result<Self, String> {
        let mut stream =
            TcpStream::connect(addr).map_err(|e| format!("failed to connect to worker '{addr}': {e}"))?;
        let _ = stream.set_nodelay(true);

        stream
            .write_all(&[CMD_PING])
            .and_then(|_| stream.flush())
            .map_err(|e| format!("send PING failed: {e}"))?;

        let mut hdr = [0u8; 5];
        stream
            .read_exact(&mut hdr)
            .map_err(|e| format!("read PING resp failed: {e}"))?;
        if hdr[0] != RESP_PING {
            return Err(format!("unexpected PING resp opcode 0x{:02x}", hdr[0]));
        }
        let len = u32::from_le_bytes([hdr[1], hdr[2], hdr[3], hdr[4]]) as usize;
        let mut info_bytes = vec![0u8; len];
        stream
            .read_exact(&mut info_bytes)
            .map_err(|e| format!("read PING info failed: {e}"))?;
        let info = String::from_utf8_lossy(&info_bytes).into_owned();

        Ok(Self {
            stream,
            info,
            addr: addr.to_string(),
        })
    }

    /// Instructs the worker to clear its local KV Cache for a new sequence.
    pub fn clear_cache(&mut self) -> Result<(), String> {
        self.stream
            .write_all(&[CMD_CLEAR_CACHE])
            .and_then(|_| self.stream.flush())
            .map_err(|e| format!("send CLEAR_CACHE failed: {e}"))?;
        let mut ack = [0u8; 1];
        self.stream
            .read_exact(&mut ack)
            .map_err(|e| format!("read CLEAR_CACHE ack failed: {e}"))?;
        if ack[0] != RESP_CLEAR_CACHE {
            return Err(format!("unexpected CLEAR_CACHE ack 0x{:02x}", ack[0]));
        }
        Ok(())
    }

    /// Sends hidden state `x` at `pos` to the worker, receives the transformed hidden state in-place.
    pub fn forward(&mut self, pos: usize, x: &mut [f32]) -> Result<(), String> {
        let len = x.len();
        let mut pkt = Vec::with_capacity(9 + len * 4);
        pkt.push(CMD_FORWARD);
        pkt.extend_from_slice(&(pos as u32).to_le_bytes());
        pkt.extend_from_slice(&(len as u32).to_le_bytes());
        for &v in x.iter() {
            pkt.extend_from_slice(&v.to_le_bytes());
        }
        self.stream
            .write_all(&pkt)
            .and_then(|_| self.stream.flush())
            .map_err(|e| format!("send FORWARD failed: {e}"))?;

        let mut hdr = [0u8; 5];
        self.stream
            .read_exact(&mut hdr)
            .map_err(|e| format!("read FORWARD resp header failed: {e}"))?;
        if hdr[0] != RESP_FORWARD {
            return Err(format!("unexpected FORWARD resp opcode 0x{:02x}", hdr[0]));
        }
        let resp_len = u32::from_le_bytes([hdr[1], hdr[2], hdr[3], hdr[4]]) as usize;
        if resp_len != len {
            return Err(format!(
                "FORWARD resp len mismatch: expected {len}, got {resp_len}"
            ));
        }

        let mut raw = vec![0u8; resp_len * 4];
        self.stream
            .read_exact(&mut raw)
            .map_err(|e| format!("read FORWARD resp payload failed: {e}"))?;
        for (dst, &chunk) in x.iter_mut().zip(raw.as_chunks::<4>().0) {
            *dst = f32::from_le_bytes(chunk);
        }
        Ok(())
    }
}
