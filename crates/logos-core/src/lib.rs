//! `logos-core`: Full-scratch Rust LLM engine with zero external ML framework dependencies.

pub mod config;
pub mod distributed;
pub mod json;
pub mod model;
pub mod safetensors;
pub mod simd;
pub mod tensor;
pub mod tokenizer;

/// Returns basic runtime environment info for diagnostics and benchmarking.
pub fn runtime_info() -> String {
    let arch = std::env::consts::ARCH;
    let os = std::env::consts::OS;
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    format!(
        "logos-core v{} ({os}/{arch}, logical_cpus={threads})",
        env!("CARGO_PKG_VERSION")
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runtime_info_contains_version() {
        let info = runtime_info();
        assert!(info.contains("logos-core v"));
    }
}
