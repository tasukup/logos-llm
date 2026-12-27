//! Full-scratch `.safetensors` binary format reader.
//!
//! Format specification:
//! - Bytes `[0..8]`: little-endian `u64` header length `N`
//! - Bytes `[8..8+N]`: UTF-8 JSON header mapping tensor names to
//!   `{ "dtype": "...", "shape": [...], "data_offsets": [start, end] }`
//!   (plus optional `"__metadata__"` object)
//! - Bytes `[8+N..]`: raw contiguous tensor payload
//!
//! This reader parses only the header on open, allowing selective on-demand
//! tensor loading without mapping or buffering the entire file in RAM.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use crate::json::{self, JsonValue};
use crate::tensor::{bf16_to_f32, f16_to_f32, Tensor};

/// Supported tensor data types in `.safetensors`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    F32,
    BF16,
    F16,
    F64,
    I64,
    I32,
    I16,
    I8,
    U8,
    Bool,
}

impl DType {
    pub fn from_str_tag(s: &str) -> Result<Self, String> {
        match s {
            "F32" => Ok(DType::F32),
            "BF16" => Ok(DType::BF16),
            "F16" => Ok(DType::F16),
            "F64" => Ok(DType::F64),
            "I64" => Ok(DType::I64),
            "I32" => Ok(DType::I32),
            "I16" => Ok(DType::I16),
            "I8" => Ok(DType::I8),
            "U8" => Ok(DType::U8),
            "BOOL" => Ok(DType::Bool),
            other => Err(format!("unsupported safetensors dtype '{other}'")),
        }
    }

    pub fn byte_size(self) -> usize {
        match self {
            DType::F64 | DType::I64 => 8,
            DType::F32 | DType::I32 => 4,
            DType::BF16 | DType::F16 | DType::I16 => 2,
            DType::I8 | DType::U8 | DType::Bool => 1,
        }
    }
}

/// Metadata for a single tensor entry inside a `.safetensors` file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo {
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub data_offsets: (usize, usize),
}

impl TensorInfo {
    pub fn num_elements(&self) -> usize {
        self.shape.iter().product()
    }

    pub fn byte_len(&self) -> usize {
        self.data_offsets.1.saturating_sub(self.data_offsets.0)
    }
}

/// Parsed `.safetensors` header plus file reference for lazy tensor loading.
#[derive(Debug, Clone)]
pub struct SafetensorsHeader {
    pub data_start: u64,
    pub metadata: BTreeMap<String, String>,
    pub tensors: BTreeMap<String, TensorInfo>,
}

impl SafetensorsHeader {
    /// Parses the binary header from any `Read` stream (advancing it to `data_start`).
    pub fn read_from<R: Read>(reader: &mut R) -> Result<Self, String> {
        let mut len_buf = [0u8; 8];
        reader
            .read_exact(&mut len_buf)
            .map_err(|e| format!("failed to read safetensors header length: {e}"))?;
        let header_len = u64::from_le_bytes(len_buf);
        if header_len == 0 || header_len > 100 * 1024 * 1024 {
            return Err(format!("invalid safetensors header length: {header_len}"));
        }

        let mut header_bytes = vec![0u8; header_len as usize];
        reader
            .read_exact(&mut header_bytes)
            .map_err(|e| format!("failed to read safetensors header body: {e}"))?;

        let header_str = std::str::from_utf8(&header_bytes)
            .map_err(|e| format!("safetensors header is not valid UTF-8: {e}"))?;
        let root = json::parse(header_str)?;
        let obj = root
            .as_object()
            .ok_or_else(|| "safetensors header root must be a JSON object".to_string())?;

        let mut metadata = BTreeMap::new();
        let mut tensors = BTreeMap::new();

        for (name, value) in obj {
            if name == "__metadata__" {
                if let Some(meta_obj) = value.as_object() {
                    for (mk, mv) in meta_obj {
                        if let Some(ms) = mv.as_str() {
                            metadata.insert(mk.clone(), ms.to_string());
                        }
                    }
                }
                continue;
            }

            let dtype_str = value
                .get("dtype")
                .and_then(JsonValue::as_str)
                .ok_or_else(|| format!("tensor '{name}' missing 'dtype'"))?;
            let dtype = DType::from_str_tag(dtype_str)?;

            let shape_arr = value
                .get("shape")
                .and_then(JsonValue::as_array)
                .ok_or_else(|| format!("tensor '{name}' missing 'shape'"))?;
            let mut shape = Vec::with_capacity(shape_arr.len());
            for dim in shape_arr {
                shape.push(
                    dim.as_usize()
                        .ok_or_else(|| format!("tensor '{name}' has invalid shape dimension"))?,
                );
            }

            let offsets_arr = value
                .get("data_offsets")
                .and_then(JsonValue::as_array)
                .ok_or_else(|| format!("tensor '{name}' missing 'data_offsets'"))?;
            if offsets_arr.len() != 2 {
                return Err(format!("tensor '{name}' data_offsets must have length 2"));
            }
            let start = offsets_arr[0]
                .as_usize()
                .ok_or_else(|| format!("tensor '{name}' invalid start offset"))?;
            let end = offsets_arr[1]
                .as_usize()
                .ok_or_else(|| format!("tensor '{name}' invalid end offset"))?;
            if end < start {
                return Err(format!("tensor '{name}' has end offset < start offset"));
            }

            let expected_bytes = shape.iter().product::<usize>() * dtype.byte_size();
            if end - start != expected_bytes {
                return Err(format!(
                    "tensor '{name}' byte length mismatch: offsets give {}, expected {}",
                    end - start,
                    expected_bytes
                ));
            }

            tensors.insert(
                name.clone(),
                TensorInfo {
                    dtype,
                    shape,
                    data_offsets: (start, end),
                },
            );
        }

        Ok(Self {
            data_start: 8 + header_len,
            metadata,
            tensors,
        })
    }

    /// Total parameter count across all tensors in the header.
    pub fn total_parameters(&self) -> usize {
        self.tensors.values().map(TensorInfo::num_elements).sum()
    }

    /// Total raw payload bytes across all tensors.
    pub fn total_data_bytes(&self) -> usize {
        self.tensors.values().map(TensorInfo::byte_len).sum()
    }
}

/// Handle to a `.safetensors` file on disk for lazy tensor loading.
#[derive(Debug, Clone)]
pub struct SafetensorsFile {
    path: PathBuf,
    pub header: SafetensorsHeader,
}

impl SafetensorsFile {
    /// Opens a `.safetensors` file and parses its header.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, String> {
        let path_buf = path.as_ref().to_path_buf();
        let mut file = File::open(&path_buf)
            .map_err(|e| format!("failed to open '{}': {e}", path_buf.display()))?;
        let header = SafetensorsHeader::read_from(&mut file)?;
        Ok(Self {
            path: path_buf,
            header,
        })
    }

    /// Opens the underlying file handle for batched sequential tensor reads.
    pub fn open_file(&self) -> Result<File, String> {
        File::open(&self.path)
            .map_err(|e| format!("failed to open '{}': {e}", self.path.display()))
    }

    /// Returns whether a tensor with the given name exists in the header.
    pub fn contains(&self, name: &str) -> bool {
        self.header.tensors.contains_key(name)
    }

    /// Loads a single tensor by name and converts `F32` / `BF16` / `F16` to dense `f32`.
    pub fn load_tensor_f32(&self, name: &str) -> Result<Tensor, String> {
        let mut file = self.open_file()?;
        self.load_tensor_f32_with(&mut file, name)
    }

    /// Loads a single tensor as dense `f32` using an already-open file handle.
    pub fn load_tensor_f32_with(&self, file: &mut File, name: &str) -> Result<Tensor, String> {
        let info = self
            .header
            .tensors
            .get(name)
            .ok_or_else(|| format!("tensor '{name}' not found in '{}'", self.path.display()))?;

        let offset = self.header.data_start + info.data_offsets.0 as u64;
        file.seek(SeekFrom::Start(offset))
            .map_err(|e| format!("failed to seek to tensor '{name}': {e}"))?;

        let mut raw = vec![0u8; info.byte_len()];
        file.read_exact(&mut raw)
            .map_err(|e| format!("failed to read tensor '{name}': {e}"))?;

        decode_raw_to_f32(info, &raw)
    }

    /// Loads a single `BF16` tensor directly into `Vec<u16>` (half the RAM of `f32`).
    pub fn load_tensor_bf16_with(
        &self,
        file: &mut File,
        name: &str,
    ) -> Result<(Vec<usize>, Vec<u16>), String> {
        let info = self
            .header
            .tensors
            .get(name)
            .ok_or_else(|| format!("tensor '{name}' not found in '{}'", self.path.display()))?;
        if info.dtype != DType::BF16 {
            return Err(format!(
                "expected BF16 for tensor '{name}', got {:?}",
                info.dtype
            ));
        }

        let offset = self.header.data_start + info.data_offsets.0 as u64;
        file.seek(SeekFrom::Start(offset))
            .map_err(|e| format!("failed to seek to tensor '{name}': {e}"))?;

        let mut raw = vec![0u8; info.byte_len()];
        file.read_exact(&mut raw)
            .map_err(|e| format!("failed to read tensor '{name}': {e}"))?;

        let mut data = Vec::with_capacity(info.num_elements());
        for &chunk in raw.as_chunks::<2>().0 {
            data.push(u16::from_le_bytes(chunk));
        }
        Ok((info.shape.clone(), data))
    }
}

/// Multi-shard or single-file `.safetensors` store backed by a model directory.
///
/// Opens shard files lazily on demand so that Pipeline Parallelism nodes only
/// touch the shard files containing their assigned layers.
pub struct SafetensorsStore {
    dir: PathBuf,
    /// Optional mapping `tensor_name -> shard_filename` when loaded from `model.safetensors.index.json`.
    weight_map: Option<BTreeMap<String, String>>,
    /// Lazily opened shard handles (`filename -> (SafetensorsFile, File)`).
    shards: BTreeMap<String, (SafetensorsFile, File)>,
}

impl SafetensorsStore {
    /// Opens a model directory containing either `model.safetensors` or `model.safetensors.index.json`.
    pub fn open_dir(dir: impl AsRef<Path>) -> Result<Self, String> {
        let dir = dir.as_ref().to_path_buf();
        let single = dir.join("model.safetensors");
        if single.exists() {
            let sf = SafetensorsFile::open(&single)?;
            let file = sf.open_file()?;
            let mut shards = BTreeMap::new();
            shards.insert("model.safetensors".to_string(), (sf, file));
            return Ok(Self {
                dir,
                weight_map: None,
                shards,
            });
        }

        let index_path = dir.join("model.safetensors.index.json");
        if index_path.exists() {
            let text = std::fs::read_to_string(&index_path)
                .map_err(|e| format!("failed to read '{}': {e}", index_path.display()))?;
            let root = json::parse(&text)?;
            let wm_obj = root
                .get("weight_map")
                .and_then(JsonValue::as_object)
                .ok_or("model.safetensors.index.json missing 'weight_map'")?;
            let mut weight_map = BTreeMap::new();
            for (k, v) in wm_obj {
                let shard = v
                    .as_str()
                    .ok_or_else(|| format!("invalid shard filename for tensor '{k}'"))?;
                weight_map.insert(k.clone(), shard.to_string());
            }
            return Ok(Self {
                dir,
                weight_map: Some(weight_map),
                shards: BTreeMap::new(),
            });
        }

        Err(format!(
            "neither model.safetensors nor model.safetensors.index.json found in '{}'",
            dir.display()
        ))
    }

    /// Returns whether the store declares a tensor with `name`.
    pub fn contains(&self, name: &str) -> bool {
        if let Some(wm) = &self.weight_map {
            wm.contains_key(name)
        } else {
            self.shards
                .get("model.safetensors")
                .is_some_and(|(sf, _)| sf.contains(name))
        }
    }

    fn get_shard_mut(&mut self, tensor_name: &str) -> Result<&mut (SafetensorsFile, File), String> {
        let shard_name = if let Some(wm) = &self.weight_map {
            wm.get(tensor_name)
                .cloned()
                .ok_or_else(|| format!("tensor '{tensor_name}' not found in weight_map"))?
        } else {
            "model.safetensors".to_string()
        };

        if !self.shards.contains_key(&shard_name) {
            let full_path = self.dir.join(&shard_name);
            let sf = SafetensorsFile::open(&full_path)?;
            let file = sf.open_file()?;
            self.shards.insert(shard_name.clone(), (sf, file));
        }

        Ok(self.shards.get_mut(&shard_name).unwrap())
    }

    /// Loads a tensor as dense `f32` from whichever shard holds it.
    pub fn load_tensor_f32(&mut self, name: &str) -> Result<Tensor, String> {
        let (sf, file) = self.get_shard_mut(name)?;
        sf.load_tensor_f32_with(file, name)
    }

    /// Loads a `BF16` tensor directly into `Vec<u16>` from whichever shard holds it.
    pub fn load_tensor_bf16(&mut self, name: &str) -> Result<(Vec<usize>, Vec<u16>), String> {
        let (sf, file) = self.get_shard_mut(name)?;
        sf.load_tensor_bf16_with(file, name)
    }
}

/// Decodes raw tensor payload bytes into an `f32` [`Tensor`].
pub fn decode_raw_to_f32(info: &TensorInfo, raw: &[u8]) -> Result<Tensor, String> {
    let n = info.num_elements();
    let mut data = Vec::with_capacity(n);

    match info.dtype {
        DType::F32 => {
            for &chunk in raw.as_chunks::<4>().0 {
                data.push(f32::from_le_bytes(chunk));
            }
        }
        DType::BF16 => {
            for &chunk in raw.as_chunks::<2>().0 {
                data.push(bf16_to_f32(u16::from_le_bytes(chunk)));
            }
        }
        DType::F16 => {
            for &chunk in raw.as_chunks::<2>().0 {
                data.push(f16_to_f32(u16::from_le_bytes(chunk)));
            }
        }
        other => {
            return Err(format!(
                "cannot decode dtype {:?} directly to f32 yet",
                other
            ));
        }
    }

    Tensor::new(info.shape.clone(), data)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn roundtrip_in_memory_safetensors() {
        // Build a synthetic .safetensors buffer with one F32 tensor and one BF16 tensor.
        let header_json = r#"{"__metadata__":{"format":"pt"},"w_f32":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"w_bf16":{"dtype":"BF16","shape":[2],"data_offsets":[8,12]}}"#;
        let header_bytes = header_json.as_bytes();
        let mut buf = Vec::new();
        buf.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        buf.extend_from_slice(header_bytes);
        // F32: [1.5, -2.0]
        buf.extend_from_slice(&1.5f32.to_le_bytes());
        buf.extend_from_slice(&(-2.0f32).to_le_bytes());
        // BF16: [1.0 (0x3f80), 2.0 (0x4000)]
        buf.extend_from_slice(&0x3f80u16.to_le_bytes());
        buf.extend_from_slice(&0x4000u16.to_le_bytes());

        let mut cursor = Cursor::new(&buf);
        let header = SafetensorsHeader::read_from(&mut cursor).unwrap();
        assert_eq!(header.metadata.get("format").map(String::as_str), Some("pt"));
        assert_eq!(header.tensors.len(), 2);
        assert_eq!(header.total_parameters(), 4);

        let payload = &buf[header.data_start as usize..];
        let info_f32 = &header.tensors["w_f32"];
        let t_f32 = decode_raw_to_f32(
            info_f32,
            &payload[info_f32.data_offsets.0..info_f32.data_offsets.1],
        )
        .unwrap();
        assert_eq!(t_f32.data, vec![1.5, -2.0]);

        let info_bf16 = &header.tensors["w_bf16"];
        let t_bf16 = decode_raw_to_f32(
            info_bf16,
            &payload[info_bf16.data_offsets.0..info_bf16.data_offsets.1],
        )
        .unwrap();
        assert_eq!(t_bf16.data, vec![1.0, 2.0]);
    }
}
