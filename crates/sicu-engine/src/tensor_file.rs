//! Tensor-by-tensor `safetensors` reader.
//!
//! Memory-mapping the checkpoint leaves its pages resident next to the device copy, which doubled
//! the footprint of a 4.4 GB model. Here each tensor is read with positioned reads into one reused
//! buffer, and the token embedding table is never loaded: only the rows of the prompt are read.

use anyhow::{Context, Result};
use candle_core::{DType, Device, Shape, Tensor};
use candle_nn::var_builder::SimpleBackend;
use candle_nn::Init;
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

/// A safetensors header larger than this is not something any exporter writes.
const MAX_HEADER_BYTES: u64 = 100 * 1024 * 1024;

#[derive(Debug, Clone)]
struct Entry {
    dtype: DType,
    shape: Vec<usize>,
    offset: u64,
    len: usize,
}

#[derive(Debug)]
struct Inner {
    path: PathBuf,
    file: File,
    entries: HashMap<String, Entry>,
    scratch: Mutex<Vec<u8>>,
}

/// An open `.safetensors` file with a validated header.
#[derive(Debug, Clone)]
pub struct TensorFile(Arc<Inner>);

#[cfg(unix)]
fn read_exact_at(file: &File, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
    std::os::unix::fs::FileExt::read_exact_at(file, buf, offset)
}

#[cfg(windows)]
fn read_exact_at(file: &File, mut buf: &mut [u8], mut offset: u64) -> std::io::Result<()> {
    use std::os::windows::fs::FileExt;
    while !buf.is_empty() {
        let n = file.seek_read(buf, offset)?;
        if n == 0 {
            return Err(std::io::ErrorKind::UnexpectedEof.into());
        }
        buf = &mut buf[n..];
        offset += n as u64;
    }
    Ok(())
}

fn parse_dtype(name: &str) -> Option<DType> {
    Some(match name {
        "BF16" => DType::BF16,
        "F16" => DType::F16,
        "F32" => DType::F32,
        "F64" => DType::F64,
        "I64" => DType::I64,
        "U32" => DType::U32,
        "U8" => DType::U8,
        _ => return None,
    })
}

impl TensorFile {
    pub fn contains(&self, name: &str) -> bool {
        self.0.entries.contains_key(name)
    }

    pub fn open(path: &Path) -> Result<Self> {
        Self::open_inner(path).with_context(|| format!("failed to open {}", path.display()))
    }

    fn open_inner(path: &Path) -> Result<Self> {
        let file = File::open(path)?;
        let file_len = file.metadata()?.len();
        let mut prefix = [0u8; 8];
        read_exact_at(&file, &mut prefix, 0)?;
        let header_len = u64::from_le_bytes(prefix);
        anyhow::ensure!(
            header_len <= MAX_HEADER_BYTES && header_len + 8 <= file_len,
            "invalid safetensors header length {header_len}"
        );
        let mut header = vec![0u8; header_len as usize];
        read_exact_at(&file, &mut header, 8)?;
        let header: serde_json::Map<String, serde_json::Value> = serde_json::from_slice(&header)?;
        let data_start = 8 + header_len;
        let data_len = file_len - data_start;

        #[derive(serde::Deserialize)]
        struct RawEntry {
            dtype: String,
            shape: Vec<usize>,
            data_offsets: (u64, u64),
        }
        let mut entries = HashMap::with_capacity(header.len());
        for (name, value) in header {
            if name == "__metadata__" {
                continue;
            }
            let raw: RawEntry = serde_json::from_value(value)
                .with_context(|| format!("bad header entry for tensor {name}"))?;
            let dtype = parse_dtype(&raw.dtype)
                .with_context(|| format!("tensor {name} has unsupported dtype {}", raw.dtype))?;
            let (start, end) = raw.data_offsets;
            let expected = raw
                .shape
                .iter()
                .try_fold(dtype.size_in_bytes(), |acc, &d| acc.checked_mul(d));
            anyhow::ensure!(
                start <= end && end <= data_len && expected == Some((end - start) as usize),
                "tensor {name}: data range {start}..{end} does not match its shape and the file"
            );
            entries.insert(
                name,
                Entry {
                    dtype,
                    shape: raw.shape,
                    offset: data_start + start,
                    len: (end - start) as usize,
                },
            );
        }
        Ok(Self(Arc::new(Inner {
            path: path.to_path_buf(),
            file,
            entries,
            scratch: Mutex::new(Vec::new()),
        })))
    }

    fn entry(&self, name: &str) -> Result<&Entry> {
        self.0
            .entries
            .get(name)
            .with_context(|| format!("tensor {name} not found in {}", self.0.path.display()))
    }

    /// Read one tensor onto `device`, converting to `dtype` when the file stores another one.
    pub fn read(&self, name: &str, dtype: DType, device: &Device) -> Result<Tensor> {
        let e = self.entry(name)?;
        let mut scratch = self.0.scratch.lock().unwrap_or_else(|p| p.into_inner());
        if scratch.len() < e.len {
            scratch.resize(e.len, 0);
        }
        let buf = &mut scratch[..e.len];
        read_exact_at(&self.0.file, buf, e.offset)
            .with_context(|| format!("failed to read tensor {name}"))?;
        Ok(Tensor::from_raw_buffer(buf, e.dtype, &e.shape, device)?.to_dtype(dtype)?)
    }

    /// Release the read buffer once loading is finished.
    pub fn release_scratch(&self) {
        *self.0.scratch.lock().unwrap_or_else(|p| p.into_inner()) = Vec::new();
    }

    /// Backend for `candle_nn::VarBuilder`.
    pub fn backend(&self) -> Box<dyn SimpleBackend> {
        Box::new(self.clone())
    }
}

impl SimpleBackend for TensorFile {
    fn get(
        &self,
        shape: Shape,
        name: &str,
        _init: Init,
        dtype: DType,
        device: &Device,
    ) -> candle_core::Result<Tensor> {
        let t = self.get_unchecked(name, dtype, device)?;
        if t.shape() != &shape {
            candle_core::bail!(
                "tensor {name} has shape {:?}, the config expects {shape:?}",
                t.shape()
            );
        }
        Ok(t)
    }

    fn get_unchecked(
        &self,
        name: &str,
        dtype: DType,
        device: &Device,
    ) -> candle_core::Result<Tensor> {
        self.read(name, dtype, device)
            .map_err(|e| candle_core::Error::Msg(format!("{e:#}")))
    }

    fn contains_tensor(&self, name: &str) -> bool {
        self.0.entries.contains_key(name)
    }
}

/// Token embedding table that stays on disk.
#[derive(Debug)]
pub struct EmbeddingRows {
    file: TensorFile,
    entry: Entry,
    hidden: usize,
    vocab: usize,
}

impl EmbeddingRows {
    pub fn open(file: &TensorFile, name: &str, vocab: usize, hidden: usize) -> Result<Self> {
        let entry = file.entry(name)?.clone();
        anyhow::ensure!(
            entry.shape == [vocab, hidden],
            "tensor {name} has shape {:?}, the config expects [{vocab}, {hidden}]",
            entry.shape
        );
        Ok(Self {
            file: file.clone(),
            entry,
            hidden,
            vocab,
        })
    }

    /// Embeddings of `ids` as `[1, len, hidden]`.
    pub fn lookup(&self, ids: &[u32], dtype: DType, device: &Device) -> Result<Tensor> {
        let row_bytes = self.hidden * self.entry.dtype.size_in_bytes();
        let mut bytes = vec![0u8; ids.len() * row_bytes];
        let mut first_seen: HashMap<u32, usize> = HashMap::new();
        for (i, &id) in ids.iter().enumerate() {
            anyhow::ensure!((id as usize) < self.vocab, "token id {id} is out of range");
            if let Some(&j) = first_seen.get(&id) {
                bytes.copy_within(j * row_bytes..(j + 1) * row_bytes, i * row_bytes);
            } else {
                first_seen.insert(id, i);
                read_exact_at(
                    &self.file.0.file,
                    &mut bytes[i * row_bytes..(i + 1) * row_bytes],
                    self.entry.offset + (id as usize * row_bytes) as u64,
                )
                .context("failed to read token embeddings")?;
            }
        }
        let shape = [1, ids.len(), self.hidden];
        Ok(Tensor::from_raw_buffer(&bytes, self.entry.dtype, &shape, device)?.to_dtype(dtype)?)
    }
}
