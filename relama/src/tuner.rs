//! Smart parameter recommendation (one-click startup optimization).
//!
//! Parses the GGUF header / tensor directory to get model architecture
//! parameters and exact weight byte counts. Combined with machine hardware
//! (RAM / CPU cores / VRAM), computes llama-server startup flags that fit
//! in VRAM without sacrificing too much context.
//!
//! Estimation model (community-standard, compatible with llama.cpp):
//!   - KV per token = block_count x head_count_kv x (key_length + value_length) x bytes-per-element
//!   - Weights = per-tensor byte sum from the tensor directory (quant types computed exactly by block size)
//!   - MoE expert tensors (*_exps) tracked separately; paired with --n-cpu-moe to estimate CPU-side footprint
//!   - Compute buffer cannot be derived from graph structure; empirical constant (ubatch 512 ~= 0.5-0.7G).
//!
//! Measured-feedback loop: the static estimate's denominators (VRAM reserve / compute buffer)
//! are empirical constants and always conservative. Every successful model load (health check
//! passes) records an entry in relama-tuner.json under "_loads"; a completed generation
//! (decode speed log parsed) confirms it as served. If a record exists showing a config that
//! used MORE VRAM than the current parameters and actually ran successfully, the conservative
//! denominators are disproven on this machine -> suppress critical -c/-ngl/-ncmoe shrink
//! suggestions (measurement trumps formula).
//!
//! P2 (estimate calibration, crate::calibration): the archive is read back per model —
//! the empirical overhead term is calibrated from measured peaks once >= 3 samples exist
//! (cold start keeps the static constants), the measured headroom ledger feeds the red line,
//! and the _loads proof is upgraded to a bidirectional frontier: an archive event that ran
//! a config at least as demanding suppresses critical shrinks just like a served _loads
//! record, while a measured peak closer to the wall than predicted tightens the output
//! (red line + trade-offs).

use std::io::{BufReader, Read, Write};
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};

use crate::calibration::{Calibration, REDLINE_MIB, TIGHT_MIB};
use crate::config::Config;

// ───────────────────────── GGUF parsing ─────────────────────────

/// GGUF metadata value types (gguf spec)
const T_U8: u32 = 0;
const T_I8: u32 = 1;
const T_U16: u32 = 2;
const T_I16: u32 = 3;
const T_U32: u32 = 4;
const T_I32: u32 = 5;
const T_F32: u32 = 6;
const T_STR: u32 = 8;
const T_ARRAY: u32 = 9;
const T_U64: u32 = 10;
const T_I64: u32 = 11;
const T_F64: u32 = 12;
const T_BOOL: u32 = 7;

#[derive(Debug, Serialize)]
pub struct GgufInfo {
    pub version: u32,
    pub architecture: String,
    /// general.file_type (quant type enum; display fallback when the filename reveals no quant name)
    pub file_type: u32,
    pub block_count: u64,
    pub context_length: u64,
    pub head_count: u64,
    pub head_count_kv: u64,
    pub key_length: u64,
    pub value_length: u64,
    pub expert_count: Option<u64>,
    pub tensor_count: u64,
    /// Total weight bytes
    pub weight_bytes: u64,
    /// Layer weight bytes (blk.* / layers.*)
    pub layer_bytes: u64,
    /// Non-layer tensor bytes (token_embd / output etc.; usually stay on the GPU when -ngl > 0)
    pub tail_bytes: u64,
    /// MoE expert tensor bytes (*_exps)
    pub expert_bytes: u64,
    /// Display quant name: the marker in the filename wins; general.file_type is the fallback.
    /// Display only — weight bytes are computed per tensor from the real type, so this is independent.
    pub quant_name: String,
    /// Tensor name + byte count (for -ot/--override-tensor CPU offload matching; not sent to the frontend)
    #[serde(skip)]
    pub tensor_list: Vec<(String, u64)>,
}

/// ggml tensor type → (block element count, block bytes).
/// Values from the upstream ggml type traits.
fn ggml_type_block(ty: u32) -> Result<(u64, u64)> {
    Ok(match ty {
        0 => (1, 4),      // F32
        1 => (1, 2),      // F16
        2 => (32, 18),    // Q4_0
        3 => (32, 20),    // Q4_1
        6 => (32, 22),    // Q5_0
        7 => (32, 24),    // Q5_1
        8 => (32, 34),    // Q8_0
        9 => (32, 36),    // Q8_1
        10 => (256, 84),  // Q2_K
        11 => (256, 110), // Q3_K
        12 => (256, 144), // Q4_K
        13 => (256, 176), // Q5_K
        14 => (256, 210), // Q6_K
        15 => (256, 292), // Q8_K
        16 => (256, 66),  // IQ2_XXS
        17 => (256, 74),  // IQ2_XS
        18 => (256, 98),  // IQ3_XXS
        19 => (256, 50),  // IQ1_S
        20 => (32, 18),   // IQ4_NL
        21 => (256, 110), // IQ3_S
        22 => (256, 82),  // IQ2_S
        23 => (256, 136), // IQ4_XS
        24 => (1, 1),     // I8
        25 => (1, 2),     // I16
        26 => (1, 4),     // I32
        27 => (1, 8),     // I64
        28 => (1, 8),     // F64
        29 => (256, 56),  // IQ1_M
        30 => (1, 2),     // BF16
        34 => (256, 54),  // TQ1_0
        35 => (256, 66),  // TQ2_0
        39 => (32, 17),   // MXFP4
        40 => (64, 36),   // NVFP4
        41 => (128, 18),  // Q1_0
        42 => (64, 18),   // Q2_0
        other => bail!("unsupported ggml tensor type {other} (llama.cpp too new?)"),
    })
}

/// KV cache type → bytes per element (llama.cpp allocates per block)
pub fn kv_cache_bytes(kind: &str) -> Result<f64> {
    match kind.to_ascii_lowercase().as_str() {
        "f16" | "bf16" => Ok(2.0),
        "q8_0" => Ok(34.0 / 32.0),
        "q4_0" => Ok(18.0 / 32.0),
        "q4_1" => Ok(20.0 / 32.0),
        "q5_0" => Ok(22.0 / 32.0),
        "q5_1" => Ok(24.0 / 32.0),
        _ => bail!("unsupported KV cache type: {kind}"),
    }
}

/// Lightweight GGUF reader: reads header + metadata + tensor directory only; never touches tensor data.
struct GgufReader {
    r: BufReader<std::fs::File>,
    version: u32,
}

impl GgufReader {
    fn u8v(&mut self) -> Result<u8> {
        let mut b = [0u8; 1];
        self.r.read_exact(&mut b)?;
        Ok(b[0])
    }
    fn u32v(&mut self) -> Result<u32> {
        let mut b = [0u8; 4];
        self.r.read_exact(&mut b)?;
        Ok(u32::from_le_bytes(b))
    }
    fn u64v(&mut self) -> Result<u64> {
        let mut b = [0u8; 8];
        self.r.read_exact(&mut b)?;
        Ok(u64::from_le_bytes(b))
    }
    fn u16v(&mut self) -> Result<u16> {
        let mut b = [0u8; 2];
        self.r.read_exact(&mut b)?;
        Ok(u16::from_le_bytes(b))
    }
    fn f32v(&mut self) -> Result<f32> {
        let mut b = [0u8; 4];
        self.r.read_exact(&mut b)?;
        Ok(f32::from_le_bytes(b))
    }
    /// v1 uses a u8 length prefix; v2/v3 use u64
    fn string(&mut self) -> Result<String> {
        let len: u64 = if self.version <= 1 {
            self.u8v()? as u64
        } else {
            self.u64v()?
        };
        if len > 64 * 1024 * 1024 {
            bail!("suspicious GGUF string length: {len}");
        }
        let mut buf = vec![0u8; len as usize];
        self.r.read_exact(&mut buf)?;
        Ok(String::from_utf8_lossy(&buf).to_string())
    }
    /// Skip a value of any type (array elements / metadata we don't care about)
    fn skip_value(&mut self, ty: u32) -> Result<()> {
        match ty {
            T_U8 | T_I8 | T_BOOL => {
                self.u8v()?;
            }
            T_U16 | T_I16 => {
                self.u16v()?;
            }
            T_U32 | T_I32 | T_F32 => {
                self.u32v()?;
            }
            T_U64 | T_I64 | T_F64 => {
                self.u64v()?;
            }
            T_STR => {
                self.string()?;
            }
            T_ARRAY => {
                let ety = self.u32v()?;
                let n = if self.version <= 1 {
                    self.u32v()? as u64
                } else {
                    self.u64v()?
                };
                for _ in 0..n {
                    self.skip_value(ety)?;
                }
            }
            other => bail!("unknown GGUF value type {other}"),
        }
        Ok(())
    }
    fn value_u64(&mut self, ty: u32) -> Result<u64> {
        match ty {
            T_U8 | T_I8 | T_BOOL => Ok(self.u8v()? as u64),
            T_U16 | T_I16 => Ok(self.u16v()? as u64),
            T_U32 | T_I32 => Ok(self.u32v()? as u64),
            T_F32 => Ok(self.f32v()?.floor().max(0.0) as u64),
            T_U64 | T_I64 => Ok(self.u64v()?),
            T_F64 => {
                let mut b = [0u8; 8];
                self.r.read_exact(&mut b)?;
                Ok(f64::from_le_bytes(b).floor().max(0.0) as u64)
            }
            // A few models write scalars as single-element arrays (e.g. the Inkling family);
            // multi-element arrays are rejected outright so we never silently take the wrong value
            T_ARRAY => {
                let ety = self.u32v()?;
                let n = if self.version <= 1 {
                    self.u32v()? as u64
                } else {
                    self.u64v()?
                };
                if n != 1 {
                    bail!("expected scalar metadata, got a {n}-element array");
                }
                self.value_u64(ety)
            }
            other => bail!("expected numeric metadata, got type {other}"),
        }
    }
}

/// Parse a GGUF file: structural parameters + per-tensor byte sum from the tensor directory
pub fn parse_gguf(path: &str) -> Result<GgufInfo> {
    let f = std::fs::File::open(path).with_context(|| format!("cannot open model file: {path}"))?;
    let mut r = GgufReader {
        r: BufReader::with_capacity(1 << 16, f),
        version: 0,
    };
    let mut magic = [0u8; 4];
    r.r.read_exact(&mut magic)?;
    if &magic != b"GGUF" {
        bail!("{path} is not a GGUF file");
    }
    r.version = r.u32v()?;
    if r.version > 3 {
        bail!("unsupported GGUF version {}", r.version);
    }
    let tensor_count = if r.version <= 1 {
        r.u32v()? as u64
    } else {
        r.u64v()?
    };
    let kv_count = if r.version <= 1 {
        r.u32v()? as u64
    } else {
        r.u64v()?
    };

    // ── Metadata KV ──
    let mut arch = String::new();
    let mut file_type = 0u64;
    let mut block_count = None;
    let mut context_length = None;
    let mut head_count = None;
    let mut head_count_kv = None;
    let mut key_length = None;
    let mut value_length = None;
    let mut expert_count = None;
    let mut embedding_length = 0u64;

    for _ in 0..kv_count {
        let key = r.string()?;
        let ty = r.u32v()?;
        if key == "general.architecture" {
            arch = r.string()?;
        } else if key == "general.file_type" {
            file_type = r.value_u64(ty)?;
        } else if key.ends_with(".block_count") {
            block_count = Some(r.value_u64(ty)?);
        } else if key.ends_with(".context_length") {
            context_length = Some(r.value_u64(ty)?);
        } else if key.ends_with(".embedding_length") {
            embedding_length = r.value_u64(ty)?;
        } else if key.ends_with(".attention.head_count") {
            head_count = Some(r.value_u64(ty)?);
        } else if key.ends_with(".attention.head_count_kv") {
            head_count_kv = Some(r.value_u64(ty)?);
        } else if key.ends_with(".attention.key_length") {
            key_length = Some(r.value_u64(ty)?);
        } else if key.ends_with(".attention.value_length") {
            value_length = Some(r.value_u64(ty)?);
        } else if key.ends_with(".expert_count") {
            expert_count = Some(r.value_u64(ty)?);
        } else {
            r.skip_value(ty)?;
        }
    }

    let block_count = block_count.context("missing block_count metadata")?;
    let context_length = context_length.unwrap_or(4096);
    let head_count = head_count.context("missing attention.head_count metadata")?;
    let head_count_kv = head_count_kv.unwrap_or(head_count);
    // when key/value_length are absent, llama.cpp infers them from head_dim
    let head_dim = if head_count > 0 {
        embedding_length.div_ceil(head_count)
    } else {
        0
    };
    let key_length = key_length.unwrap_or(head_dim);
    let value_length = value_length.unwrap_or(head_dim);

    // ── Tensor directory ──
    let mut weight_bytes = 0u64;
    let mut layer_bytes = 0u64;
    let mut expert_bytes = 0u64;
    let mut tensor_list = Vec::new();
    for _ in 0..tensor_count {
        let name = r.string()?;
        let nd = r.u32v()?;
        if nd == 0 || nd > 8 {
            bail!("tensor {name} has an abnormal dimension count: {nd}");
        }
        let mut elements = 1u64;
        for _ in 0..nd {
            let d = if r.version <= 1 {
                r.u32v()? as u64
            } else {
                r.u64v()?
            };
            elements = elements.saturating_mul(d.max(1));
        }
        let ty = r.u32v()?;
        let (block, tsize) = ggml_type_block(ty)?;
        let offset = r.u64v()?;
        let _ = offset; // the data offset is only for validation; we don't need it here
        let bytes = if block == 1 {
            elements.saturating_mul(tsize)
        } else {
            elements.div_ceil(block).saturating_mul(tsize)
        };
        weight_bytes += bytes;
        // llama.cpp-written layer tensor names start with blk.N. / layers.N.
        if name.starts_with("blk.") || name.starts_with("layers.") {
            layer_bytes += bytes;
        }
        if name.contains("_exps") {
            expert_bytes += bytes;
        }
        tensor_list.push((name, bytes));
    }
    let tail_bytes = weight_bytes.saturating_sub(layer_bytes);

    Ok(GgufInfo {
        version: r.version,
        architecture: arch,
        file_type: file_type as u32,
        block_count,
        context_length,
        head_count,
        head_count_kv,
        key_length,
        value_length,
        expert_count,
        tensor_count,
        weight_bytes,
        layer_bytes,
        tail_bytes,
        expert_bytes,
        quant_name: quant_from_file_name(path)
            .unwrap_or_else(|| quant_name(file_type as u32).to_string()),
        tensor_list,
    })
}

/// Recognize the quant name from the model filename; None when unrecognized
/// (the caller falls back to general.file_type).
///
/// Why general.file_type alone can't be trusted: dynamic quants (UD / AD style)
/// store different tensor types in different layers, and the header's
/// general.file_type often doesn't match the actually dominant type. Measured on
/// a UD-IQ3_XXS model: file_type reads back as 23 (IQ4_XS), so the "quant" in
/// the UI would contradict the filename that -m points at. The filename is
/// written by the uploader for humans and is more reliable, so the filename wins
/// and file_type is only the fallback.
///
/// Only the filename is scanned, never the directory (a directory may be named
/// e.g. "Q8_0 experiments"). Mixed quants can match several markers (attention
/// IQ3_S + experts IQ3_XXS), joined with '+'.
fn quant_from_file_name(path: &str) -> Option<String> {
    static RE: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    let re = RE.get_or_init(|| {
        regex::Regex::new(
            r"IQ[0-9]+_(?:XXS|XS|S|NL|M)|TQ[12]_0|Q[0-9]+_K(?:_[SML]|_XL)?|Q[0-9]+_[01]|MXFP4|NVFP4|BF16|F16|F32",
        )
        .expect("quant name regex literal should compile")
    });
    let name = path
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(path)
        .to_ascii_uppercase();
    // find_iter never returns overlapping hits: BF16 is consumed first, so the F16 inside it is not counted twice
    let mut found: Vec<&str> = Vec::new();
    for m in re.find_iter(&name) {
        if !found.contains(&m.as_str()) {
            found.push(m.as_str());
            if found.len() == 3 {
                break; // more quant markers than this aren't worth filling a whole line
            }
        }
    }
    if found.is_empty() {
        None
    } else {
        Some(found.join("+"))
    }
}

/// general.file_type enum → display name (gguf spec table, enough for display).
/// Must stay consistent with the numbering in `ggml_type_block`
/// (llama.cpp ggml-types.h: 16=IQ2_XXS … 23=IQ4_XS, 29=IQ1_M, 30=BF16).
fn quant_name(ty: u32) -> &'static str {
    match ty {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        6 => "Q5_0",
        7 => "Q5_1",
        8 => "Q8_0",
        9 => "Q8_1",
        10 => "Q2_K",
        11 => "Q3_K",
        12 => "Q4_K",
        13 => "Q5_K",
        14 => "Q6_K",
        15 => "Q8_K",
        16 => "IQ2_XXS",
        17 => "IQ2_XS",
        18 => "IQ3_XXS",
        19 => "IQ1_S",
        20 => "IQ4_NL",
        21 => "IQ3_S",
        22 => "IQ2_S",
        23 => "IQ4_XS",
        24 => "I8",
        25 => "I16",
        26 => "I32",
        27 => "I64",
        28 => "F64",
        29 => "IQ1_M",
        30 => "BF16",
        34 => "TQ1_0",
        35 => "TQ2_0",
        39 => "MXFP4",
        40 => "NVFP4",
        41 => "Q1_0",
        42 => "Q2_0",
        _ => "unknown",
    }
}
// ───────────────────────── Hardware probing ─────────────────────────

#[derive(Debug, Serialize)]
pub struct Hardware {
    pub ram_total_mb: u64,
    pub ram_free_mb: u64,
    pub phys_cores: u32,
    pub vram_total_mb: Option<u64>,
    pub vram_free_mb: Option<u64>,
}

/// Probed on demand (called once per suggest; nvidia-smi is only polled in the
/// background while a model runs, and this queries independently, so it works
/// even with no model running)
pub async fn probe_hardware() -> Hardware {
    let (ram_total, ram_free, cores) = tokio::task::spawn_blocking(|| {
        let mut sys = sysinfo::System::new();
        sys.refresh_memory();
        sys.refresh_cpu();
        let total = sys.total_memory() / 1024; // KiB → MiB
        let free = sys.available_memory() / 1024;
        let cores: usize = sys
            .physical_core_count()
            .unwrap_or_else(|| sys.cpus().len());
        (total, free, cores)
    })
    .await
    .unwrap_or((0, 0, 4));

    let (vram_total, vram_free) = match crate::manager::query_nvidia_smi().await {
        Some(g) if g.mem_total_mb.unwrap_or(0) > 0 => {
            let used = g.mem_used_mb.unwrap_or(0);
            (g.mem_total_mb, Some(g.mem_total_mb.unwrap() - used))
        }
        _ => (None, None),
    };

    Hardware {
        ram_total_mb: ram_total,
        ram_free_mb: ram_free,
        phys_cores: cores as u32,
        vram_total_mb: vram_total,
        vram_free_mb: vram_free,
    }
}

// ───────────────────────── Suggestion engine ─────────────────────────

#[derive(Debug, Serialize, Clone)]
pub struct Suggestion {
    /// Canonical flag name (-c / -ngl / -fa ...), used to locate and replace it when applied
    pub flag: String,
    /// Current value in cmd (None when the flag is absent)
    pub current: Option<String>,
    /// Recommended value (token written back into cmd; a flag-style switch like -fa uses "on")
    pub recommended: String,
    /// Whether anything needs changing (false when current == recommended; display only)
    pub changed: bool,
    pub reason: String,
    /// critical = affects whether it starts / VRAM blowup; advice = performance suggestion; info = note
    pub impact: &'static str,
    /// Quality-gate status (P4), set only on KV-quantization suggestions:
    /// "verified" / "drift" / "unverified" from archive canary evidence; None elsewhere
    #[serde(skip_serializing_if = "Option::is_none")]
    pub quality: Option<&'static str>,
}

#[derive(Debug, Serialize)]
pub struct Estimate {
    pub weight_gib: f64,
    pub kv_per_token_kib: f64,
    /// Effective overhead term (MiB): calibrated from measured peaks once >= 3 archive
    /// samples exist ([`crate::calibration`]), otherwise the static COMPUTE_MIB constant.
    pub compute_mib: u64,
    /// Archive samples behind compute_mib (0 / below the calibration threshold = static constant)
    pub overhead_samples: usize,
    pub reserve_mib: u64,
    pub avail_mib: Option<u64>,
    /// Estimated maximum supported context (constrained by VRAM)
    pub max_ctx: u64,
    pub fits: bool,
    /// Highest measured VRAM peak (MiB) for this model on this GPU (archive; None when empty)
    pub measured_peak_mib: Option<u64>,
    /// vram_total − measured_peak (MiB); None until the archive has a peak or the GPU is unknown
    pub headroom_mib: Option<u64>,
    /// Measured headroom below the red line — demand-increasing suggestions get held back
    pub redline: bool,
    /// Measured-feedback closed loop: unix seconds of the time this parameter combination
    /// successfully loaded and served a generation (a served _loads record OR an archive
    /// event of an equally demanding config). When Some, the static estimate's critical
    /// shrink suggestions (-c/-ngl/-ncmoe) are suppressed.
    pub proven_at: Option<u64>,
}

/// Compute buffer empirical value: llama.cpp's compute buffer depends on the graph
/// structure and cannot be derived precisely from the GGUF; with ubatch 512
/// (including KV transfer buffers) it empirically lands around 0.5–0.7G.
/// Public: the calibration layer's peak prediction falls back to it when no calibrated
/// overhead exists yet (cold start).
pub const COMPUTE_MIB: u64 = 640;

/// Quality-gate threshold (P4): canary token consistency below this = quality drift.
/// Starting value — to be calibrated from real tuning runs. Greedy decoding amplifies
/// tiny numerical differences into early divergence, so consistency is a drift
/// indicator, not a quality score. Used by the tuner's gate (tune) and by the suggest
/// engine's KV-quantization quality status (below).
pub const QUALITY_MIN_CONSISTENCY: f64 = 0.85;

/// Quality-gate status for a KV-quantization suggestion (P4), from the archive's best
/// measured canary consistency on quantized-KV runs: at/above the threshold →
/// "verified"; measured but below → "drift"; nothing measured yet → "unverified".
pub fn quality_status(kv_quality: Option<f64>) -> &'static str {
    match kv_quality {
        None => "unverified",
        Some(q) if q >= QUALITY_MIN_CONSISTENCY => "verified",
        Some(_) => "drift",
    }
}

/// Flag alias table: any alias appearing in cmd counts as that parameter
pub const FLAG_ALIASES: &[(&str, &[&str])] = &[
    ("c", &["-c", "--ctx-size"]),
    ("ngl", &["-ngl", "--n-gpu-layers"]),
    ("fa", &["-fa", "--flash-attn"]),
    ("ctk", &["-ctk", "--cache-type-k"]),
    ("ctv", &["-ctv", "--cache-type-v"]),
    ("t", &["-t", "--threads"]),
    ("tb", &["-tb", "--threads-batch"]),
    ("ncmoe", &["-ncmoe", "--n-cpu-moe"]),
    ("lm", &["-lm", "--loading-mode", "--load-mode"]),
    ("b", &["-b", "--batch-size"]),
    ("ub", &["-ub", "--ubatch-size"]),
    // -ot is a knob like any other (its value is a PATTERN=CPU list): recording it in the
    // param map lets the archive prediction subtract the CPU-offloaded bytes, so -ot models
    // (e.g. qwen4's per_layer_token_embd) can calibrate instead of being dropped as
    // overpredicted.
    ("ot", &["-ot", "--override-tensor"]),
    // P3 search knobs (qwen4 spec-decode / MoE cache): canonical names double as the
    // param-map keys and the --tune spec names
    ("spec-draft-n-max", &["--spec-draft-n-max"]),
    ("spec-type", &["--spec-type"]),
    ("moe-cache-mib", &["--moe-cache-mib"]),
];

/// Find a flag (aliases included) in a token list; return the token that follows it
pub fn find_flag_value(tokens: &[String], flag: &str) -> Option<String> {
    let aliases = FLAG_ALIASES.iter().find(|(f, _)| *f == flag)?.1;
    let pos = tokens.iter().position(|t| aliases.contains(&t.as_str()))?;
    let next = tokens.get(pos + 1)?;
    if next.starts_with('-') {
        Some(String::new()) // flag-style switch (e.g. the missing "on" in -fa on)
    } else {
        Some(next.clone())
    }
}

/// Set a flag value: replace when present, append at the end when absent (${PORT} etc. stay untouched)
pub fn set_flag(tokens: &mut Vec<String>, flag: &str, value: &str) {
    let aliases = match FLAG_ALIASES.iter().find(|(f, _)| *f == flag) {
        Some(a) => a.1.to_vec(),
        None => return,
    };
    for (i, t) in tokens.iter().enumerate() {
        if aliases.contains(&t.as_str()) {
            // if the next token is a value (not a flag), replace it; otherwise insert
            if let Some(nxt) = tokens.get(i + 1) {
                if !nxt.starts_with('-') {
                    tokens[i + 1] = value.to_string();
                    return;
                }
            }
            tokens.insert(i + 1, value.to_string());
            return;
        }
    }
    tokens.push(aliases[0].to_string());
    tokens.push(value.to_string());
}

/// Parse one -ot / --override-tensor value (`PATTERN=CPU,PATTERN2=CPU`) and return the
/// (layer tensor bytes, non-layer tensor bytes) it moves to the CPU. PATTERN is matched
/// against tensor names as a regex per llama.cpp semantics; invalid regexes degrade to
/// substring matching. Public: the calibration layer parses the recorded "ot" param value.
pub fn ot_cpu_bytes(info: &GgufInfo, ot_value: &str) -> (u64, u64) {
    let mut pats: Vec<String> = Vec::new();
    for part in ot_value.split(',') {
        if let Some((p, val)) = part.split_once('=') {
            let (p, val) = (p.trim(), val.trim());
            if !p.is_empty() && val.eq_ignore_ascii_case("cpu") {
                pats.push(p.to_string());
            }
        }
    }
    if pats.is_empty() {
        return (0, 0);
    }
    let mut layer = 0u64;
    let mut tail = 0u64;
    for (name, bytes) in &info.tensor_list {
        let hit = pats.iter().any(|p| match regex::Regex::new(p) {
            Ok(re) => re.is_match(name),
            Err(_) => name.contains(p.as_str()),
        });
        if hit {
            if name.starts_with("blk.") || name.starts_with("layers.") {
                layer += *bytes;
            } else {
                tail += *bytes;
            }
        }
    }
    (layer, tail)
}

/// Same, scanning a token list for -ot / --override-tensor occurrences (repeated flags
/// are concatenated — llama.cpp treats them as one comma-separated list).
fn ot_cpu_offsets(info: &GgufInfo, tokens: &[String]) -> (u64, u64) {
    let mut vals: Vec<&str> = Vec::new();
    let mut i = 0;
    while i < tokens.len() {
        if matches!(tokens[i].as_str(), "-ot" | "--override-tensor") {
            if let Some(v) = tokens.get(i + 1) {
                vals.push(v);
            }
            i += 2;
        } else {
            i += 1;
        }
    }
    if vals.is_empty() {
        return (0, 0);
    }
    ot_cpu_bytes(info, &vals.join(","))
}

/// Recommend a set of startup parameters (without measured history). tokens is the current cmd token list.
#[cfg(test)]
pub fn recommend(
    model_id: &str,
    info: &GgufInfo,
    hw: &Hardware,
    tokens: &[String],
) -> Result<(Vec<Suggestion>, Estimate)> {
    recommend_with(
        model_id,
        info,
        hw,
        tokens,
        &[],
        &Calibration::default(),
        None,
    )
}

/// Recommendation with measured feedback: hist holds this model's successful load records on this machine.
/// If a record exists that used MORE VRAM than the current parameters and actually ran successfully
/// (larger ctx, more expert offload, more offloaded layers, same model file), the static estimate's
/// conservative denominators are disproven on this machine → suppress critical -c/-ngl/-ncmoe shrink suggestions.
/// calib is the archive-calibrated state (crate::calibration): the empirical overhead term, the
/// measured headroom ledger (red line), and the bidirectional frontier. Its default value is a
/// cold start: the static constants apply and behavior is unchanged.
/// envelope_min is the workload envelope (P5, from the model's yaml `envelope.minCtx`): the
/// minimum context the workload needs at runtime; ctx suggestions must not eat into it.
/// None = unconstrained (old configs keep their behavior).
pub fn recommend_with(
    model_id: &str,
    info: &GgufInfo,
    hw: &Hardware,
    tokens: &[String],
    hist: &[LoadRecord],
    calib: &Calibration,
    envelope_min: Option<u64>,
) -> Result<(Vec<Suggestion>, Estimate)> {
    let gib = |b: u64| b as f64 / (1024.0 * 1024.0 * 1024.0);
    let mib = |b: u64| b / (1024 * 1024);

    // ── Current parameters ──
    let cur_ctx = find_flag_value(tokens, "c").and_then(|v| v.parse::<u64>().ok());
    let kv_kind = find_flag_value(tokens, "ctk").unwrap_or_else(|| "f16".into());
    let kv_bpe = kv_cache_bytes(&kv_kind)?;
    let cur_ncmoe = find_flag_value(tokens, "ncmoe")
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(0);
    let cur_ngl = find_flag_value(tokens, "ngl");

    // ── Measured feedback: this machine already ran a heavier config successfully → the static estimate yields ──
    let model_path = tokens
        .iter()
        .position(|t| t == "-m" || t == "--model")
        .and_then(|i| tokens.get(i + 1).cloned());
    let proven = model_path
        .as_deref()
        .and_then(|mp| proven_success(hist, mp, cur_ctx, cur_ncmoe, cur_ngl.as_deref()));
    // Bidirectional frontier (P2): an archive event that ran an equally demanding config is the
    // same proof as a served _loads record — the estimate yields to measurement either way
    let frontier_at = calib.ran(
        cur_ctx.unwrap_or(4096),
        cur_ncmoe,
        ngl_pressure(cur_ngl.as_deref()),
    );
    let measured_proof = proven.is_some() || frontier_at.is_some();

    // ── Memory estimate (standard formula) ──
    // KV bytes per token = layers × KV heads × (K dim + V dim) × bytes per element
    let kv_per_token = (info.block_count as f64)
        * (info.head_count_kv as f64)
        * ((info.key_length + info.value_length) as f64)
        * kv_bpe;

    // MoE: --n-cpu-moe N puts N layers' expert weights on the CPU; expert tensors are estimated evenly per layer
    let expert_layer = info.expert_bytes.checked_div(info.block_count).unwrap_or(0);
    let cpu_expert = cur_ncmoe.saturating_mul(expert_layer);
    // tensors matched by -ot PATTERN=CPU don't occupy VRAM either
    let (ot_layer_cpu, ot_tail_cpu) = ot_cpu_offsets(info, tokens);
    let layer_gpu = info
        .layer_bytes
        .saturating_sub(cpu_expert)
        .saturating_sub(ot_layer_cpu);
    // with -ngl > 0, non-layer tensors like token_embd/output usually stay on the GPU (except what -ot moves away)
    let tail_gpu = info.tail_bytes.saturating_sub(ot_tail_cpu);
    let weights_gpu = (tail_gpu + layer_gpu) as f64;

    // Overhead term: calibrated from measured peaks once enough samples exist, else the
    // static constant (cold start) — see crate::calibration
    let overhead_mib = calib.overhead_mib.unwrap_or(COMPUTE_MIB);
    let reserve_mib = hw.vram_total_mb.map(|t| (t / 10).max(1536)).unwrap_or(0);
    let avail_mib = hw
        .vram_free_mb
        .map(|f| f.saturating_sub(reserve_mib + overhead_mib));

    let mut suggestions: Vec<Suggestion> = Vec::new();
    // Tight measured headroom → the output also shows VRAM-retreat trade-offs ("what to trade,
    // what it costs"); set further when a demand-increasing suggestion would cross the red line
    let mut show_tradeoffs = calib.headroom_mib.map(|h| h < TIGHT_MIB).unwrap_or(false);
    #[allow(unused_assignments)]
    let mut est_max_ctx = info.context_length;
    let mut est_fits = true;

    if let Some(avail) = avail_mib {
        let avail_b = avail * 1024 * 1024;
        // ① can all-layer offload + target ctx fit?
        let kv_target = kv_per_token * (info.context_length as f64);
        if weights_gpu + kv_target <= avail_b as f64 {
            est_max_ctx = info.context_length;
        } else {
            // ② doesn't fit: shrink ctx first (keep all layers offloaded; decode speed first)
            let room = (avail_b as f64 - weights_gpu).max(0.0);
            let mut ctx = (room / kv_per_token).floor() as u64;
            ctx = (ctx / 256) * 256; // round down to a multiple of 256
            if ctx < 4096 {
                // ③a MoE models: prefer -ncmoe to move experts into RAM, keeping every layer on the GPU.
                // Measured rule (stable configs across several MoE models): shaving expert layers to keep
                // attention at full speed is far cheaper than reducing the number of offloaded layers.
                let mut moe_handled = false;
                if info.expert_bytes > 0
                    && info.block_count > 0
                    && expert_layer > 0
                    && cur_ncmoe < info.block_count
                {
                    let kv4096 = kv_per_token * 4096.0;
                    let need_save = (weights_gpu + kv4096 - avail_b as f64).max(0.0);
                    if need_save > 0.0 {
                        let needed = (need_save / expert_layer as f64).ceil() as u64;
                        // +1 margin against repeated borderline OOM
                        let total = (cur_ncmoe + needed + 1).min(info.block_count);
                        let new_weights = (weights_gpu
                            - (total - cur_ncmoe) as f64 * expert_layer as f64)
                            .max(0.0);
                        let room3 = (avail_b as f64 - new_weights - kv4096).max(0.0);
                        let mut ctx3 = (room3 / kv_per_token).floor() as u64;
                        ctx3 = (ctx3 / 256) * 256;
                        if ctx3 >= 4096 {
                            est_max_ctx = ctx3;
                            moe_handled = true;
                            if !measured_proof {
                                suggestions.push(Suggestion {
                                    flag: "ncmoe".into(),
                                    current: if cur_ncmoe == 0 {
                                        None
                                    } else {
                                        Some(cur_ncmoe.to_string())
                                    },
                                    recommended: total.to_string(),
                                    changed: true,
                                    reason: format!(
                                        "weights + KV don't fit in VRAM: move {total} expert layers into RAM\
                                         (~{:.2}G per layer; all layers stay on the GPU), supporting context {ctx3}.\
                                         Faster than offloading fewer layers",
                                        gib(expert_layer)
                                    ),
                                    impact: "critical",
                                    quality: None,
                                });
                            }
                        }
                    }
                }
                if !moe_handled {
                    // ③b non-MoE (or expert offload still insufficient): reduce offloaded layers
                    let per_layer = if info.block_count > 0 {
                        layer_gpu as f64 / info.block_count as f64
                    } else {
                        0.0
                    };
                    let room2 = (avail_b as f64 - tail_gpu as f64 - kv_per_token * 4096.0).max(0.0);
                    let ngl_fit = if per_layer > 0.0 && room2 > 0.0 {
                        ((room2 / per_layer).floor() as u64).min(info.block_count)
                    } else {
                        0
                    };
                    if ngl_fit == 0 {
                        // not even one layer fits: shrinking layers is pointless; point to a lower quant or MoE offload
                        est_fits = false;
                        est_max_ctx = 0;
                        if !measured_proof {
                            suggestions.push(Suggestion {
                            flag: "ngl".into(),
                            current: cur_ngl.clone(),
                            recommended: String::new(), // empty value = info only, never auto-written
                            changed: false,
                            reason: format!(
                                "Not enough VRAM: all weights need {:.1}G; after the VRAM reserve and compute buffer only ~{}M is left,\
                                 so reducing offloaded layers won't help. Switch to a lower quant (e.g. IQ3_XXS / Q3_K),\
                                 or add --n-cpu-moe to keep some MoE experts in RAM",
                                gib(weights_gpu as u64), avail
                            ),
                            impact: "critical",
                            quality: None,
                        });
                        }
                    } else {
                        // partial offload: re-estimate the supportable ctx from the remaining VRAM
                        let ctx_room =
                            (avail_b as f64 - tail_gpu as f64 - (ngl_fit as f64) * per_layer)
                                .max(0.0);
                        let mut ctx2 = (ctx_room / kv_per_token).floor() as u64;
                        ctx2 = (ctx2 / 256) * 256;
                        est_max_ctx = ctx2.max(1024);
                        let want = ngl_fit.to_string();
                        let changed = cur_ngl.as_deref() != Some(want.as_str());
                        if !measured_proof {
                            suggestions.push(Suggestion {
                            flag: "ngl".into(),
                            current: cur_ngl.clone(),
                            recommended: want,
                            changed,
                            reason: format!(
                                "weights don't fit in VRAM (need {:.1}G): at most {ngl_fit}/{} layers offloaded,\
                                 the rest run from RAM (decode speed drops noticeably).\
                                 For full speed, switch to a lower quant",
                                gib(weights_gpu as u64), info.block_count
                            ),
                            impact: "critical",
                            quality: None,
                        });
                        }
                    }
                } // end if !moe_handled
            } else {
                est_max_ctx = ctx.max(1024);
            }
        }
    } else {
        // no NVIDIA GPU: no VRAM-side suggestions, CPU-side advice only
        est_max_ctx = info.context_length;
    }

    // ── -c: clamp down when above the supportable ceiling (est_max_ctx = 0 means the weights themselves
    //    don't fit, so clamping ctx is pointless — no suggestion; and never clamp when this machine already
    //    proved a heavier config runs — measurement beats the static conservative estimate) ──
    if let Some(cur) = cur_ctx {
        if est_max_ctx >= 1024 && cur > est_max_ctx && !measured_proof {
            let v = (est_max_ctx / 256) * 256;
            // Workload envelope (P5): when the clamp target still falls below the
            // envelope, the clamp is VRAM-correct but breaks the workload — say so
            // explicitly instead of silently eating into it (12-14 compaction lesson).
            let envelope_note = match envelope_min {
                Some(m) if v < m => format!(
                    "; NOTE: the workload envelope requires ctx >= {m} — clamping to {v} breaks the workload \
(compaction / large requests will fail), free VRAM instead (offload / quantize)"
                ),
                _ => String::new(),
            };
            suggestions.push(Suggestion {
                flag: "c".into(),
                current: Some(cur.to_string()),
                recommended: v.to_string(),
                changed: v != cur,
                reason: format!(
                    "current context {cur} exceeds what VRAM can afford (estimated ceiling {est_max_ctx});\
                     KV cache costs ~{:.1}K per token and won't fit — startup will fail or OOM{envelope_note}",
                    kv_per_token / 1024.0
                ),
                impact: "critical",
                quality: None,
            });
        }
    } else if let Some(_vram) = hw.vram_total_mb {
        // -c not set: suggest a value derived from VRAM (skipped when the weights themselves don't fit or a measured record exists).
        // Red line (P2): adding KV is a VRAM demand increase — when measured headroom is tight
        // the suggestion is held back and VRAM-retreat trade-offs are shown instead, unless the
        // archive proves exactly this config already ran here (measurement wins).
        if est_max_ctx >= 1024 && !measured_proof {
            let v = est_max_ctx.min(info.context_length);
            let kv_mib = kv_per_token * (v as f64) / (1024.0 * 1024.0);
            let over_redline = calib
                .headroom_mib
                .map(|h| h < REDLINE_MIB || kv_mib + REDLINE_MIB as f64 > h as f64)
                .unwrap_or(false);
            let ran_v = calib
                .ran(v, cur_ncmoe, ngl_pressure(cur_ngl.as_deref()))
                .is_some();
            // Workload envelope (P5): a derived ctx below the envelope would eat into
            // the workload (the 12-14 compaction lesson) → hold the suggestion back,
            // show the retreat trade-offs, and state the shortfall (info-only entry,
            // empty recommended → never auto-written).
            let envelope_short = envelope_min.map(|m| v < m).unwrap_or(false);
            if (over_redline || envelope_short) && !ran_v {
                show_tradeoffs = true;
                if envelope_short {
                    let m = envelope_min.unwrap_or(0);
                    suggestions.push(Suggestion {
                        flag: "c".into(),
                        current: None,
                        recommended: String::new(),
                        changed: false,
                        reason: format!(
                            "the workload envelope requires ctx >= {m}, but VRAM only affords {v} \
— not suggesting a ctx below the envelope; retreat VRAM (trade-offs below) or raise the card's free memory"
                        ),
                        impact: "info",
                        quality: None,
                    });
                }
            } else {
                suggestions.push(Suggestion {
                    flag: "c".into(),
                    current: None,
                    recommended: v.to_string(),
                    changed: true,
                    reason: "no context size set; recommending a value from the remaining VRAM"
                        .into(),
                    impact: "advice",
                    quality: None,
                });
            }
        }
    }

    // ── -fa: flash attention saves VRAM and speeds things up ──
    let fa_val = find_flag_value(tokens, "fa").unwrap_or_default();
    if fa_val != "on" {
        suggestions.push(Suggestion {
            flag: "fa".into(),
            current: if fa_val.is_empty() {
                find_flag_value(tokens, "fa")
            } else {
                Some(fa_val)
            },
            recommended: "on".into(),
            changed: true,
            reason: "flash attention significantly cuts long-context VRAM use and speeds up decoding (needs GPU support)".into(),
            impact: "advice",
            quality: None,
        });
    }

    // ── KV cache quantization: suggest q8_0 at f16 (tiny quality loss, half the KV) ──
    // P4: the suggestion carries the quality-gate status from archive evidence
    // (verified / drift / unverified) — KV quantization changes numerical behavior.
    if kv_kind == "f16" && info.context_length >= 32768 {
        let quality = quality_status(calib.kv_quality);
        for f in ["ctk", "ctv"] {
            suggestions.push(Suggestion {
                flag: f.into(),
                current: find_flag_value(tokens, f),
                recommended: "q8_0".into(),
                changed: true,
                reason: format!(
                    "q8_0 KV cache halves VRAM/RAM use with negligible quality loss on long contexts (quality gate: {quality})"
                ),
                impact: "advice",
                quality: Some(quality),
            });
        }
    }

    // ── CPU threads ──
    if hw.phys_cores > 0 {
        let cur_t = find_flag_value(tokens, "t");
        let want = hw.phys_cores.to_string();
        if cur_t.as_deref() != Some(want.as_str()) {
            suggestions.push(Suggestion {
                flag: "t".into(),
                current: cur_t,
                recommended: want.clone(),
                changed: true,
                reason: format!(
                    "prompt processing is fastest with threads set to the physical core count ({})",
                    hw.phys_cores
                ),
                impact: "advice",
                quality: None,
            });
        }
    }

    // ── MoE note ──
    let ncmoe_already = suggestions.iter().any(|s| s.flag == "ncmoe");
    if (info.expert_count.unwrap_or(0) > 0 || info.expert_bytes > 0)
        && cur_ncmoe == 0
        && !ncmoe_already
    {
        suggestions.push(Suggestion {
            flag: "ncmoe".into(),
            current: None,
            recommended: String::new(), // empty value = info only, never auto-written
            changed: false,
            reason: format!(
                "MoE architecture detected ({} experts). When VRAM is tight, try -ncmoe N \
                 to keep some layers' expert weights in RAM (~{:.1}G per layer) in exchange for offloading more layers",
                info.expert_count.unwrap_or(0),
                gib(expert_layer)
            ),
            impact: "info",
            quality: None,
        });
    }

    // ── mlock: lock the model in RAM when memory allows, avoiding page-outs ──
    // never push mlock when the user explicitly set `--load-mode none` (mmap loading off)
    let lm_val = find_flag_value(tokens, "lm").unwrap_or_default();
    if lm_val != "none" && !lm_val.contains("mlock") && hw.ram_free_mb > 0 {
        let need = mib(info.weight_bytes);
        if hw.ram_free_mb > need + 4096 {
            let cur = if lm_val.is_empty() {
                find_flag_value(tokens, "lm")
            } else {
                Some(lm_val.clone())
            };
            let want = if lm_val.is_empty() {
                "mmap+mlock".to_string()
            } else {
                lm_val + "+mlock"
            };
            suggestions.push(Suggestion {
                flag: "lm".into(),
                current: cur,
                recommended: want,
                changed: true,
                reason: format!(
                    "RAM is sufficient ({}M free > {}M model); mlock keeps weights pinned so they can't be paged out at runtime",
                    hw.ram_free_mb, need
                ),
                impact: "info",
                quality: None,
            });
        }
    }

    // ── VRAM-retreat trade-offs (P2): measured headroom tight → what to trade, what it costs ──
    // Info-only (empty recommended → build_new_cmd never auto-writes): taking a trade-off changes
    // the goal from "more context" to "free VRAM", which is the operator's call.
    if show_tradeoffs {
        if let Some(h) = calib.headroom_mib {
            suggestions.extend(headroom_tradeoffs(info, cur_ncmoe, h, kv_per_token, calib));
        }
    }

    let _ = model_id;
    let est = Estimate {
        weight_gib: gib(info.weight_bytes),
        kv_per_token_kib: kv_per_token / 1024.0,
        compute_mib: overhead_mib,
        overhead_samples: calib.samples,
        reserve_mib,
        avail_mib,
        max_ctx: est_max_ctx,
        fits: est_fits,
        measured_peak_mib: calib.measured_peak_mib,
        headroom_mib: calib.headroom_mib,
        redline: calib.redline,
        proven_at: proven.map(|r| r.served_at.unwrap_or(r.at)).or(frontier_at),
    };
    Ok((suggestions, est))
}

/// VRAM-retreat trade-offs for tight measured headroom (P2): how much VRAM a retreat frees and
/// what it costs, with measured numbers from the archive frontier where they exist. Info-only:
/// every entry carries an empty recommended value, so build_new_cmd never auto-writes one.
fn headroom_tradeoffs(
    info: &GgufInfo,
    cur_ncmoe: u64,
    headroom_mib: u64,
    kv_per_token: f64,
    calib: &Calibration,
) -> Vec<Suggestion> {
    let mut out: Vec<Suggestion> = Vec::new();
    let mib = |b: u64| b / (1024 * 1024);
    let expert_layer = info.expert_bytes.checked_div(info.block_count).unwrap_or(0);

    if info.expert_bytes > 0 && expert_layer > 0 && cur_ncmoe < info.block_count {
        // MoE: raising -ncmoe moves expert weights to RAM — the cheapest VRAM retreat here
        // (attention stays on the GPU at full speed; steps of 2 and 4 layers)
        let mut last: Option<u64> = None;
        for step in [2u64, 4] {
            let delta = step.min(info.block_count - cur_ncmoe);
            let target = cur_ncmoe + delta;
            if last == Some(target) {
                continue; // the remaining headroom is smaller than both steps → one entry only
            }
            last = Some(target);
            let freed = mib(delta * expert_layer);
            let combined = headroom_mib.saturating_add(freed);
            let cost = match (calib.frontier.get(&cur_ncmoe), calib.frontier.get(&target)) {
                (Some(a), Some(b)) if *a > 0.0 => format!(
                    "measured cost: decode {a:.1} -> {b:.1} t/s ({:+.1}%)",
                    (b - a) / a * 100.0
                ),
                (_, Some(b)) => format!("measured decode at ncmoe {target}: {b:.1} t/s"),
                _ => "speed cost not measured yet (run tune to measure)".to_string(),
            };
            out.push(Suggestion {
                flag: "ncmoe".into(),
                current: Some(cur_ncmoe.to_string()),
                recommended: String::new(), // info-only, never auto-written
                changed: false,
                reason: format!(
                    "measured headroom is tight ({headroom_mib} MiB); raising -ncmoe \
                     {cur_ncmoe} -> {target} frees ~{freed} MiB (headroom -> ~{combined} MiB); {cost}",
                ),
                impact: "info",
                quality: None,
            });
        }
    } else {
        // Non-MoE: the VRAM levers are the KV cache — cap -c, or halve KV with q8_0
        out.push(Suggestion {
            flag: "c".into(),
            current: None,
            recommended: String::new(), // info-only, never auto-written
            changed: false,
            reason: format!(
                "measured headroom is tight ({headroom_mib} MiB); KV costs ~{:.0} KiB/token — \
                 retreat by capping -c or switching -ctk/-ctv to q8_0 (halves KV at negligible quality loss)",
                kv_per_token / 1024.0
            ),
            impact: "info",
            quality: None,
        });
    }
    out
}

/// Build the new cmd token list from the suggestions (skipping info-only items with empty recommended values)
pub fn build_new_cmd(tokens: &[String], suggestions: &[Suggestion]) -> Vec<String> {
    let mut out = tokens.to_vec();
    for s in suggestions {
        if s.recommended.is_empty() {
            continue;
        }
        set_flag(&mut out, &s.flag, &s.recommended);
    }
    out
}
// ───────────────────────── Apply: write back to relama.yaml ─────────────────────────

/// Write the new cmd back into the model's cmd block in the config file (preserving YAML structure and
/// indentation; hot reload picks it up automatically — a running model is stopped by apply_config
/// and the new cmd takes effect on its next start).
pub fn rewrite_model_cmd(config_path: &str, model_id: &str, new_tokens: &[String]) -> Result<()> {
    let text = std::fs::read_to_string(config_path)
        .with_context(|| format!("cannot read config: {config_path}"))?;
    let lines: Vec<&str> = text.lines().collect();

    // find the model block: a line that is exactly "  {id}:" (two leading spaces)
    let head = format!("  {model_id}:");
    let start = lines
        .iter()
        .position(|l| *l == head)
        .with_context(|| format!("model {model_id} not found in config"))?;

    // find "cmd: |" inside the block
    let mut cmd_line = None;
    let mut i = start + 1;
    while i < lines.len() {
        let l = lines[i];
        if !l.starts_with("    ") && !l.trim().is_empty() {
            break; // left this model's block
        }
        if l.trim_start().starts_with("cmd:") {
            cmd_line = Some(i);
            break;
        }
        i += 1;
    }
    let cmd_line = cmd_line.context("this model has no cmd block")?;

    // end of the cmd block: the first non-empty line indented by 4 or less
    let mut end = cmd_line + 1;
    while end < lines.len() {
        let l = lines[end];
        if !l.trim().is_empty() && !l.starts_with("      ") {
            break;
        }
        end += 1;
    }

    // assemble the new block: cmd as a | literal, one flag per line for readability
    let mut out_lines: Vec<String> = Vec::new();
    out_lines.extend(lines[..cmd_line].iter().map(|l| l.to_string()));
    out_lines.push("    cmd: |".to_string());
    for t in new_tokens {
        out_lines.push(format!("      {t}"));
    }
    out_lines.extend(lines[end..].iter().map(|l| l.to_string()));

    let mut f = std::fs::File::create(config_path)?;
    f.write_all(out_lines.join("\n").as_bytes())?;
    f.write_all(b"\n")?;
    Ok(())
}

// ───────────────── Phase 3: post-apply baseline (relama-tuner.json) ─────────────────

fn tuner_db_path(config_path: &str) -> std::path::PathBuf {
    let p = Path::new(config_path);
    let dir = p.parent().unwrap_or(Path::new("."));
    dir.join("relama-tuner.json")
}

#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct TunerBaseline {
    pub applied_at: u64,
    pub decode_tps: Option<f64>,
    pub prompt_tps: Option<f64>,
    pub new_cmd: String,
    /// P6 closed loop: the cmd in place just before this apply — the rollback target.
    /// Baselines written before P6 lack the field → None → no regression check, and
    /// rollback reports "no target" instead of guessing.
    #[serde(default)]
    pub prev_cmd: Option<String>,
    /// P6: measured decode speed of that previous cmd (post-apply verification reference)
    #[serde(default)]
    pub prev_decode_tps: Option<f64>,
    /// P6: measured prefill speed of that previous cmd
    #[serde(default)]
    pub prev_prompt_tps: Option<f64>,
}

pub fn load_tuner_db(config_path: &str) -> serde_json::Map<String, serde_json::Value> {
    std::fs::read_to_string(tuner_db_path(config_path))
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
        .unwrap_or_default()
}

pub fn save_tuner_baseline(config_path: &str, model_id: &str, b: &TunerBaseline) -> Result<()> {
    let path = tuner_db_path(config_path);
    let mut db: serde_json::Map<String, serde_json::Value> = std::fs::read_to_string(&path)
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
        .unwrap_or_default();
    db.insert(model_id.to_string(), serde_json::to_value(b)?);
    std::fs::write(path, serde_json::to_string_pretty(&db)?)?;
    Ok(())
}

// ───────────────── Phase 6: post-apply verification (alert) and rollback ─────────────────

/// Post-apply verification threshold: when the currently measured decode speed sits more
/// than this fraction below the pre-apply baseline, the suggest view raises an alert.
/// 5% is the redesign doc's figure ("regression > 5% triggers the alert"); the EMA across
/// requests is what gets compared, so single-request jitter does not fire it.
pub const REGRESSION_THRESHOLD: f64 = 0.05;

/// The alert payload: what regressed, by how much, and what to restore.
#[derive(Debug, Serialize, Clone)]
pub struct RegressionAlert {
    pub current_decode_tps: f64,
    pub baseline_decode_tps: f64,
    /// drop relative to the baseline, in percent (12.3 = 12.3% slower)
    pub drop_pct: f64,
    pub threshold_pct: f64,
    /// cmd to restore; empty when the baseline predates rollback support
    pub prev_cmd: String,
}

/// Compare a current decode speed (usually the EMA) against the baseline recorded at apply.
/// Alerts only when the baseline carries a pre-apply measurement and the current speed fell
/// more than `threshold` (fraction) below it — improvements, noise, and unverifiable old
/// baselines all return None.
pub fn regression_check(
    b: &TunerBaseline,
    current_decode: Option<f64>,
    threshold: f64,
) -> Option<RegressionAlert> {
    let base = b.prev_decode_tps?;
    let cur = current_decode?;
    if base <= 0.0 || cur <= 0.0 || cur >= base * (1.0 - threshold) {
        return None;
    }
    Some(RegressionAlert {
        current_decode_tps: cur,
        baseline_decode_tps: base,
        drop_pct: (base - cur) / base * 100.0,
        threshold_pct: threshold * 100.0,
        prev_cmd: b.prev_cmd.clone().unwrap_or_default(),
    })
}

/// Outcome of a rollback (for CLI/API reporting).
#[derive(Debug)]
pub struct RollbackResult {
    /// true when relama.yaml was rewritten; false when it already held the previous cmd
    pub restored: bool,
    /// the cmd the config now holds (the pre-apply one)
    pub cmd: String,
    pub prev_decode_tps: Option<f64>,
    pub prev_prompt_tps: Option<f64>,
}

/// Restore the cmd that was in place before the last apply (relama-tuner.json baseline).
/// This never runs on its own — it exists to be called by an explicit user action
/// (`relama rollback <model>` or POST /api/models/{id}/rollback), which is how the
/// redesign doc's "rollback needs user confirmation" is enforced. Hot reload picks the
/// change up within 3 seconds; a running model is stopped and restarts with the old cmd.
pub fn rollback_model(config_path: &str, model_id: &str) -> Result<RollbackResult> {
    let db = load_tuner_db(config_path);
    let b: TunerBaseline = db
        .get(model_id)
        .and_then(|v| serde_json::from_value(v.clone()).ok())
        .with_context(|| format!("no baseline recorded for '{model_id}' — nothing to roll back"))?;
    let prev = b.prev_cmd.filter(|s| !s.trim().is_empty()).with_context(|| {
        format!(
            "the baseline for '{model_id}' has no previous command recorded (written before rollback support); restore the old cmd manually"
        )
    })?;
    let cfg = Config::load(config_path)?;
    let cur_cmd = model_cmd(&cfg, model_id)?;
    let outcome = |restored| RollbackResult {
        restored,
        cmd: prev.clone(),
        prev_decode_tps: b.prev_decode_tps,
        prev_prompt_tps: b.prev_prompt_tps,
    };
    // rewrite writes one token per line, so the config's cmd is multi-line while prev_cmd is
    // space-joined — compare token lists, not raw text (whitespace-normalized equality)
    if tokenize_cmd(cur_cmd) == tokenize_cmd(&prev) {
        return Ok(outcome(false)); // already rolled back (or never applied); nothing to do
    }
    rewrite_model_cmd(config_path, model_id, &tokenize_cmd(&prev))?;
    Ok(outcome(true))
}

/// reserved key in relama-tuner.json holding tuning history (model ids never start with _)
const TUNE_KEY: &str = "_tune";
/// keep at most the last N tuning runs per model
const TUNE_CAP: usize = 5;

/// Append one tuning result to _tune[model_id], keeping the last TUNE_CAP runs.
pub fn save_tune_run(config_path: &str, model_id: &str, run: serde_json::Value) -> Result<()> {
    let _lock = DB_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let path = tuner_db_path(config_path);
    let mut db: serde_json::Map<String, serde_json::Value> = std::fs::read_to_string(&path)
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
        .unwrap_or_default();
    let obj = db
        .entry(TUNE_KEY.to_string())
        .or_insert_with(|| serde_json::json!({}))
        .as_object_mut()
        .context("_tune node is corrupt")?;
    let arr = obj
        .entry(model_id.to_string())
        .or_insert_with(|| serde_json::json!([]));
    if !arr.is_array() {
        *arr = serde_json::json!([]);
    }
    let a = arr.as_array_mut().unwrap();
    a.push(run);
    if a.len() > TUNE_CAP {
        a.drain(..a.len() - TUNE_CAP);
    }
    std::fs::write(path, serde_json::to_string_pretty(&db)?)?;
    Ok(())
}

/// Read the tuning history of a model (oldest → newest)
pub fn load_tune_history(config_path: &str, model_id: &str) -> Vec<serde_json::Value> {
    load_tuner_db(config_path)
        .get(TUNE_KEY)
        .and_then(|t| t.get(model_id))
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default()
}

// ───────────────── Phase 3.5: measured-feedback closed loop ("_loads" in relama-tuner.json) ─────────────────

/// Record of one successful load. served = a generation actually completed after loading
/// (only counted once a "tokens per second" line is parsed from llama-server's logs).
#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct LoadRecord {
    pub at: u64,
    /// model file path at load time (-m): a different GGUF invalidates old measurements
    pub model: String,
    pub ctx: Option<u64>,
    pub ncmoe: u64,
    pub ngl: Option<String>,
    pub served: bool,
    pub served_at: Option<u64>,
}

/// reserved key in relama-tuner.json holding load history (model ids never start with _)
const LOADS_KEY: &str = "_loads";
/// keep at most the last N records per model
const LOADS_CAP: usize = 20;
/// db read/write mutex (manager and api both write this file concurrently)
static DB_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Record one successful load (called when the health check passes); pulls -c/-ncmoe/-ngl/-m from cmd.
/// peak_vram_mib / gpu_total_mib / load_secs are the caller's measurements (NVML at
/// health-check time); None when unavailable. Besides the `_loads` feedback record,
/// this appends one event to the append-only archive (P1 data layer).
pub fn record_load(
    config_path: &str,
    model_id: &str,
    cmd: &str,
    peak_vram_mib: Option<u64>,
    gpu_total_mib: Option<u64>,
    load_secs: Option<f64>,
) {
    let _lock = DB_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let tokens = tokenize_cmd(cmd);
    let rec = LoadRecord {
        at: now_unix(),
        model: extract_model_path(cmd).unwrap_or_default(),
        ctx: find_flag_value(&tokens, "c").and_then(|v| v.parse().ok()),
        ncmoe: find_flag_value(&tokens, "ncmoe")
            .and_then(|v| v.parse().ok())
            .unwrap_or(0),
        ngl: find_flag_value(&tokens, "ngl"),
        served: false,
        served_at: None,
    };
    let path = tuner_db_path(config_path);
    let mut db: serde_json::Map<String, serde_json::Value> = std::fs::read_to_string(&path)
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
        .unwrap_or_default();
    db.entry(LOADS_KEY.to_string())
        .or_insert_with(|| serde_json::json!({}));
    let loads = db.get_mut(LOADS_KEY).unwrap();
    if !loads.is_object() {
        *loads = serde_json::json!({});
    }
    let arr = loads
        .as_object_mut()
        .unwrap()
        .entry(model_id.to_string())
        .or_insert_with(|| serde_json::json!([]));
    if let Some(list) = arr.as_array_mut() {
        list.push(serde_json::to_value(&rec).unwrap_or_default());
        let over = list.len().saturating_sub(LOADS_CAP);
        if over > 0 {
            list.drain(..over);
        }
    }
    if let Ok(text) = serde_json::to_string_pretty(&db) {
        let _ = std::fs::write(&path, text);
    }
    // archive: append-only event log (measured data layer; recording never breaks the load)
    crate::archive::record(
        config_path,
        crate::archive::EventKind::Load,
        model_id,
        cmd,
        crate::archive::Outcome::Ok,
        crate::archive::Measured {
            peak_vram_mib,
            load_secs,
            ..Default::default()
        },
        crate::archive::Env {
            gpu_total_mib,
            ..Default::default()
        },
        None,
    );
}

/// Mark the model's newest unconfirmed record as "served a generation".
/// Called whenever a decode-speed log line is parsed; a no-op when there is nothing pending.
pub fn mark_served(config_path: &str, model_id: &str) {
    let _lock = DB_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let path = tuner_db_path(config_path);
    let Ok(text) = std::fs::read_to_string(&path) else {
        return;
    };
    let Ok(mut db) = serde_json::from_str::<serde_json::Map<String, serde_json::Value>>(&text)
    else {
        return;
    };
    let Some(arr) = db
        .get_mut(LOADS_KEY)
        .and_then(|l| l.get_mut(model_id))
        .and_then(|v| v.as_array_mut())
    else {
        return;
    };
    // scan newest → oldest for the first unconfirmed record (records are appended in time order)
    for rec in arr.iter_mut().rev() {
        if rec.get("served").and_then(|s| s.as_bool()) == Some(false) {
            rec["served"] = serde_json::Value::Bool(true);
            rec["served_at"] = serde_json::Value::from(now_unix());
            if let Ok(text) = serde_json::to_string_pretty(&db) {
                let _ = std::fs::write(&path, text);
            }
            return;
        }
    }
}

/// Read the load history of a model (in append order)
pub fn load_success_history(config_path: &str, model_id: &str) -> Vec<LoadRecord> {
    load_tuner_db(config_path)
        .get(LOADS_KEY)
        .and_then(|l| l.get(model_id))
        .and_then(|v| serde_json::from_value::<Vec<LoadRecord>>(v.clone()).ok())
        .unwrap_or_default()
}

/// The "VRAM pressure" of -ngl: layer count; "all" means maximum; absent means 0 (pure CPU)
pub fn ngl_pressure(v: Option<&str>) -> u64 {
    match v {
        None => 0,
        Some("all") => u64::MAX,
        Some(s) => s.parse().unwrap_or(0),
    }
}

/// Is there a load record on this machine that used MORE VRAM than the current parameters
/// and actually ran successfully? Rules (all must hold; a history that is lighter than the
/// current config in any direction cannot serve as proof):
///   - same model file (a different GGUF voids old measurements)
///   - historical ctx ≥ current ctx (at least as generous a KV budget)
///   - historical ncmoe ≤ current ncmoe (fewer experts in RAM = heavier on the GPU)
///   - historical ngl ≥ current ngl (more layers on the GPU = heavier in VRAM)
///   - the record served at least one generation (served)
pub fn proven_success<'a>(
    hist: &'a [LoadRecord],
    model_path: &str,
    cur_ctx: Option<u64>,
    cur_ncmoe: u64,
    cur_ngl: Option<&str>,
) -> Option<&'a LoadRecord> {
    hist.iter().rev().find(|r| {
        r.served
            && r.model == model_path
            && r.ctx.unwrap_or(0) >= cur_ctx.unwrap_or(4096)
            && r.ncmoe <= cur_ncmoe
            && ngl_pressure(r.ngl.as_deref()) >= ngl_pressure(cur_ngl)
    })
}

/// Extract the main model path from cmd text (the value of -m / --model)
pub fn extract_model_path(cmd: &str) -> Option<String> {
    let toks: Vec<&str> = cmd.split_whitespace().collect();
    for (i, t) in toks.iter().enumerate() {
        if (*t == "-m" || *t == "--model") && i + 1 < toks.len() {
            return Some(toks[i + 1].to_string());
        }
    }
    None
}

/// cmd text → token list (for use by recommend)
pub fn tokenize_cmd(cmd: &str) -> Vec<String> {
    cmd.split_whitespace().map(|s| s.to_string()).collect()
}

/// Get a model's cmd text from the Config
pub fn model_cmd<'a>(cfg: &'a Config, id: &str) -> Result<&'a str> {
    cfg.models
        .get(id)
        .map(|mc| mc.cmd.as_str())
        .with_context(|| format!("unknown model: {id}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fake_info(weight_bytes: u64, tail_bytes: u64, ctx: u64) -> GgufInfo {
        GgufInfo {
            version: 3,
            architecture: "test".into(),
            file_type: 23,
            block_count: 40,
            context_length: ctx,
            head_count: 32,
            head_count_kv: 8,
            key_length: 128,
            value_length: 128,
            expert_count: None,
            tensor_count: 200,
            weight_bytes,
            layer_bytes: weight_bytes - tail_bytes,
            tail_bytes,
            expert_bytes: 0,
            quant_name: "IQ4_XS".into(),
            tensor_list: Vec::new(),
        }
    }

    fn hw16g() -> Hardware {
        Hardware {
            ram_total_mb: 32768,
            ram_free_mb: 16384,
            phys_cores: 14,
            vram_total_mb: Some(16384),
            // nvidia-smi's free would normally be total - used; here free is set to total directly
            vram_free_mb: Some(16384),
        }
    }

    /// 16G card with 14.4G weights: ngl=0 must not be suggested, and no meaningless -c suggestion
    #[test]
    fn weights_exceed_vram_no_ngl_zero() {
        let info = fake_info(
            (14.4 * 1024.0 * 1024.0 * 1024.0) as u64,
            500 * 1024 * 1024,
            131072,
        );
        let tokens = tokenize_cmd("llama-server -m x.gguf -ngl 99 -c 131072");
        let (sug, _est) = recommend("t", &info, &hw16g(), &tokens).unwrap();

        let ngl = sug
            .iter()
            .find(|s| s.flag == "ngl")
            .expect("expected an ngl suggestion");
        let v: u64 = ngl
            .recommended
            .parse()
            .expect("a concrete layer count when it partially fits");
        assert!(
            v > 0 && v < 40,
            "expected a layer count in 1..block_count-1, got {v}"
        );
        // a -c suggestion (if present) must be a usable value, never 0
        if let Some(c) = sug.iter().find(|s| s.flag == "c") {
            let cv: u64 = c.recommended.parse().unwrap();
            assert!((1024..131072).contains(&cv));
        }
    }

    /// Tail tensors (embd+output) alone eat almost all VRAM: fewer layers saves nothing —
    /// only the "switch quant" note is emitted; no ngl value, no -c suggestion
    #[test]
    fn weights_hopelessly_exceed_vram() {
        let info = fake_info(
            (14.4 * 1024.0 * 1024.0 * 1024.0) as u64,
            13800u64 * 1024 * 1024,
            131072,
        );
        let tokens = tokenize_cmd("llama-server -m x.gguf -ngl 99 -c 131072");
        let (sug, est) = recommend("t", &info, &hw16g(), &tokens).unwrap();

        let ngl = sug
            .iter()
            .find(|s| s.flag == "ngl")
            .expect("expected a note");
        assert_eq!(
            ngl.recommended, "",
            "no solution means info only, never a written value"
        );
        assert!(
            sug.iter().all(|s| s.flag != "c"),
            "no -c suggestion when there is no solution"
        );
        assert!(!est.fits);
        assert_eq!(est.max_ctx, 0);
    }

    /// 16G card with 10G weights: full offload is feasible; shrink ctx to what VRAM can support
    #[test]
    fn shrink_ctx_when_kv_exceeds() {
        let info = fake_info(10 * 1024 * 1024 * 1024, 500 * 1024 * 1024, 131072);
        let tokens = tokenize_cmd("llama-server -m x.gguf -ngl 99 -c 131072");
        let (sug, est) = recommend("t", &info, &hw16g(), &tokens).unwrap();

        // weights fit → no ngl suggestion
        assert!(sug.iter().all(|s| s.flag != "ngl"));
        let c = sug
            .iter()
            .find(|s| s.flag == "c")
            .expect("expected a -c suggestion");
        let v: u64 = c.recommended.parse().unwrap();
        assert!(
            v > 0 && v < 131072 && v.is_multiple_of(256),
            "ctx should be a positive multiple of 256: {v}"
        );
        assert_eq!(est.max_ctx, v);
        assert!(est.fits);
    }

    /// Tensors moved to RAM by -ot PATTERN=CPU leave the VRAM budget: with the same weights,
    /// the -ot estimate should support a noticeably larger context
    #[test]
    fn ot_cpu_tensor_frees_vram() {
        let tail = 4 * 1024 * 1024 * 1024; // embd+output together 4G
        let mut info = fake_info(10 * 1024 * 1024 * 1024, tail, 131072);
        info.tensor_list = vec![
            ("token_embd.weight".into(), 2 * 1024 * 1024 * 1024),
            ("output.weight".into(), 2 * 1024 * 1024 * 1024),
        ];

        let base = tokenize_cmd("llama-server -m x.gguf -ngl 99 -c 131072");
        let (_, est0) = recommend("t", &info, &hw16g(), &base).unwrap();

        let ot = tokenize_cmd("llama-server -m x.gguf -ngl 99 -c 131072 -ot token_embd,output=CPU");
        let (_, est1) = recommend("t", &info, &hw16g(), &ot).unwrap();

        assert!(
            est1.max_ctx > est0.max_ctx,
            "-ot moving 4G away should leave more room: {} vs {}",
            est1.max_ctx,
            est0.max_ctx
        );
    }

    /// MoE that doesn't fit: prefer -ncmoe (all layers stay on GPU); no -ngl suggestion
    #[test]
    fn moe_prefers_ncmoe_over_ngl() {
        let g = 1024.0 * 1024.0 * 1024.0;
        let mut info = fake_info((13.5 * g) as u64, 500 * 1024 * 1024, 131072);
        info.expert_bytes = (12.0 * g) as u64; // experts dominate the weights
        info.expert_count = Some(128);
        let tokens = tokenize_cmd("llama-server -m x.gguf -ngl all -c 131072 -ctk q8_0 -ctv q8_0");
        let (sug, est) = recommend("t", &info, &hw16g(), &tokens).unwrap();

        let ncmoe = sug
            .iter()
            .find(|s| s.flag == "ncmoe")
            .expect("MoE should suggest -ncmoe");
        let v: u64 = ncmoe.recommended.parse().unwrap();
        assert!(v > 0 && v <= 40, "ncmoe should be a valid layer count: {v}");
        assert!(
            sug.iter().all(|s| s.flag != "ngl"),
            "-ngl shouldn't be suggested when -ncmoe suffices"
        );
        assert!(
            est.max_ctx >= 4096,
            "ctx should be usable after expert offload: {}",
            est.max_ctx
        );
        assert!(est.fits);
    }

    fn rec(
        model: &str,
        ctx: Option<u64>,
        ncmoe: u64,
        ngl: Option<&str>,
        served: bool,
    ) -> LoadRecord {
        LoadRecord {
            at: 900,
            model: model.into(),
            ctx,
            ncmoe,
            ngl: ngl.map(|s| s.to_string()),
            served,
            served_at: if served { Some(1000) } else { None },
        }
    }

    /// A measured history of an equally VRAM-heavy config → -c shrink suppressed, proven_at set
    #[test]
    fn proven_history_suppresses_ctx_shrink() {
        let info = fake_info(10 * 1024 * 1024 * 1024, 500 * 1024 * 1024, 131072);
        let tokens = tokenize_cmd("llama-server -m x.gguf -ngl 99 -c 131072");

        // control: with no history, a -c shrink must be suggested
        let (sug0, est0) = recommend_with(
            "t",
            &info,
            &hw16g(),
            &tokens,
            &[],
            &Calibration::default(),
            None,
        )
        .unwrap();
        assert!(sug0.iter().any(|s| s.flag == "c"));
        assert_eq!(est0.proven_at, None);

        // with a successful same-config record → suppressed
        let hist = vec![rec("x.gguf", Some(131072), 0, Some("99"), true)];
        let (sug, est) = recommend_with(
            "t",
            &info,
            &hw16g(),
            &tokens,
            &hist,
            &Calibration::default(),
            None,
        )
        .unwrap();
        assert!(
            sug.iter().all(|s| s.flag != "c"),
            "no -c shrink suggestion once 131072 was proven to run"
        );
        assert_eq!(est.proven_at, Some(1000));
    }

    /// Weak evidence must not suppress: smaller ctx / no generation served / different model file
    #[test]
    fn proven_requires_strictly_no_lighter_config() {
        let info = fake_info(10 * 1024 * 1024 * 1024, 500 * 1024 * 1024, 131072);
        let tokens = tokenize_cmd("llama-server -m x.gguf -ngl 99 -c 131072");

        // smaller ctx (tighter historical KV budget) → not proof
        let h1 = vec![rec("x.gguf", Some(65536), 0, Some("99"), true)];
        let (sug, est) = recommend_with(
            "t",
            &info,
            &hw16g(),
            &tokens,
            &h1,
            &Calibration::default(),
            None,
        )
        .unwrap();
        assert!(
            sug.iter().any(|s| s.flag == "c"),
            "-c should still be suggested when historical ctx is smaller"
        );
        assert_eq!(est.proven_at, None);

        // loaded but never served a generation → not proof
        let h2 = vec![rec("x.gguf", Some(131072), 0, Some("99"), false)];
        let (sug, _) = recommend_with(
            "t",
            &info,
            &hw16g(),
            &tokens,
            &h2,
            &Calibration::default(),
            None,
        )
        .unwrap();
        assert!(
            sug.iter().any(|s| s.flag == "c"),
            "a record that never served cannot be proof"
        );

        // different model file → old measurements void
        let h3 = vec![rec("other.gguf", Some(131072), 0, Some("99"), true)];
        let (sug, _) = recommend_with(
            "t",
            &info,
            &hw16g(),
            &tokens,
            &h3,
            &Calibration::default(),
            None,
        )
        .unwrap();
        assert!(
            sug.iter().any(|s| s.flag == "c"),
            "measurements of a different model file cannot be proof"
        );
    }

    /// Direction rules for measured evidence: the history must not be lighter than current on any dimension
    #[test]
    fn proven_direction_rules() {
        let h = vec![rec("x.gguf", Some(131072), 20, Some("all"), true)];
        // history at least as demanding (ncmoe 20 ≤ 20, ngl all ≥ 99, ctx equal) → proof
        assert!(proven_success(&h, "x.gguf", Some(131072), 20, Some("99")).is_some());
        // current ctx larger → historical KV budget tighter, not proof
        assert!(proven_success(&h, "x.gguf", Some(262144), 20, Some("99")).is_none());
        // current offloads fewer experts (ncmoe 10 < 20 → GPU heavier than history) → not proof
        assert!(proven_success(&h, "x.gguf", Some(131072), 10, Some("99")).is_none());
        // current offloads more experts (ncmoe 25 > 20 → GPU lighter than history) → proof
        assert!(proven_success(&h, "x.gguf", Some(131072), 25, Some("99")).is_some());
        // historical ngl above current (GPU heavier than history) → proof; the reverse is not
        let h2 = vec![rec("x.gguf", Some(131072), 0, Some("10"), true)];
        assert!(proven_success(&h2, "x.gguf", Some(131072), 0, Some("5")).is_some());
        assert!(proven_success(&h2, "x.gguf", Some(131072), 0, Some("20")).is_none());
        // different model file → void
        assert!(proven_success(&h, "y.gguf", Some(131072), 20, Some("99")).is_none());
    }

    /// MoE branch ③ (weights don't fit): a proven same-config record suppresses the critical -ncmoe suggestion
    #[test]
    fn proven_suppresses_moe_critical() {
        let mut info = fake_info(
            (13.5 * 1024.0 * 1024.0 * 1024.0) as u64,
            500 * 1024 * 1024,
            131072,
        );
        info.expert_bytes = (12.0 * 1024.0 * 1024.0 * 1024.0) as u64;
        info.expert_count = Some(128);
        let tokens = tokenize_cmd("llama-server -m x.gguf -ngl all -c 131072 -ctk q8_0 -ctv q8_0");

        // control: no history → the critical -ncmoe suggestion is present
        let (sug0, _) = recommend_with(
            "t",
            &info,
            &hw16g(),
            &tokens,
            &[],
            &Calibration::default(),
            None,
        )
        .unwrap();
        assert!(sug0
            .iter()
            .any(|s| s.flag == "ncmoe" && s.impact == "critical"));

        // history: the same config ran successfully (ncmoe 0 = all experts on the GPU, same as
        // the current config which has no -ncmoe) → suppressed
        let hist = vec![rec("x.gguf", Some(131072), 0, Some("all"), true)];
        let (sug, est) = recommend_with(
            "t",
            &info,
            &hw16g(),
            &tokens,
            &hist,
            &Calibration::default(),
            None,
        )
        .unwrap();
        assert!(
            sug.iter()
                .all(|s| !(s.flag == "ncmoe" && s.impact == "critical")),
            "no critical -ncmoe suggestion once the config was proven to run"
        );
        assert_eq!(est.proven_at, Some(1000));
    }

    // ── P2: archive calibration (crate::calibration) ─────────────────────────

    fn tmp_cfg(tag: &str) -> (std::path::PathBuf, String) {
        static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "relama-tuner-p2-test-{}-{tag}-{n}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let cfgp = dir.join("relama.yaml");
        (dir, cfgp.to_str().unwrap().to_string())
    }

    /// Append one Ok load event straight to the archive (test-only; decode_tps feeds the
    /// frontier, which tuner::record_load does not carry)
    fn record_evt(cfgp: &str, cmd: &str, peak: Option<u64>, decode: Option<f64>) {
        crate::archive::record(
            cfgp,
            crate::archive::EventKind::Load,
            "t",
            cmd,
            crate::archive::Outcome::Ok,
            crate::archive::Measured {
                peak_vram_mib: peak,
                decode_tps: decode,
                ..Default::default()
            },
            crate::archive::Env::default(),
            None,
        );
    }

    /// qwen4-like MoE: 40 layers, experts 11480 MiB (287 MiB/layer), tail 100 MiB,
    /// f16 KV = 160 KiB/token
    fn fake_moe_info() -> GgufInfo {
        let mib = 1024u64 * 1024;
        GgufInfo {
            version: 3,
            architecture: "test".into(),
            file_type: 23,
            block_count: 40,
            context_length: 131072,
            head_count: 32,
            head_count_kv: 8,
            key_length: 128,
            value_length: 128,
            expert_count: Some(128),
            tensor_count: 200,
            weight_bytes: 16480 * mib,
            layer_bytes: 16380 * mib,
            tail_bytes: 100 * mib,
            expert_bytes: 11480 * mib,
            quant_name: "IQ4_XS".into(),
            tensor_list: Vec::new(),
        }
    }

    /// P2 acceptance: measured headroom 524 MiB (above the red line, below the comfort line)
    /// → the demand-increasing -c advice is held back, and VRAM-retreat trade-offs with
    /// measured cost are shown instead (ncmoe 14→16: frees ~574 MiB, decode 96.6→92.7 t/s).
    #[test]
    fn redline_holds_ctx_advice_and_shows_measured_tradeoff() {
        let (dir, cfgp) = tmp_cfg("redline");
        record_evt(
            &cfgp,
            "llama-server -m /m/q4.gguf -ncmoe 14",
            Some(15860),
            Some(96.6),
        );
        record_evt(
            &cfgp,
            "llama-server -m /m/q4.gguf -ncmoe 16",
            Some(15286),
            Some(92.7),
        );
        record_evt(
            &cfgp,
            "llama-server -m /m/q4.gguf -ncmoe 14",
            Some(15852),
            Some(96.4),
        );

        let info = fake_moe_info();
        let hw = hw16g();
        let calib = crate::calibration::calibrate(&cfgp, "t", "/m/q4.gguf", &info, &hw);
        // -c unset: the engine derives a ctx from the remaining VRAM — the KV for it
        // (~1640 MiB) far exceeds the 524 MiB headroom → held back, trade-offs instead
        let tokens = tokenize_cmd("llama-server -m /m/q4.gguf -ncmoe 14 -ngl all");
        let (sug, est) = recommend_with("t", &info, &hw, &tokens, &[], &calib, None).unwrap();

        assert!(
            sug.iter().all(|s| s.flag != "c"),
            "demand-increasing -c advice must not cross the red line"
        );

        let t16 = sug
            .iter()
            .find(|s| s.flag == "ncmoe" && s.reason.contains("14 -> 16"))
            .expect("trade-off ncmoe 14 -> 16");
        assert!(t16.reason.contains("frees ~574 MiB"), "{}", t16.reason);
        assert!(
            t16.reason.contains("decode 96.6 -> 92.7 t/s"),
            "{}",
            t16.reason
        );
        assert!(t16.reason.contains("-4.0%"), "{}", t16.reason);
        assert!(t16.recommended.is_empty() && !t16.changed && t16.impact == "info");

        let t18 = sug
            .iter()
            .find(|s| s.flag == "ncmoe" && s.reason.contains("14 -> 18"))
            .expect("trade-off ncmoe 14 -> 18");
        assert!(t18.reason.contains("frees ~1148 MiB"), "{}", t18.reason);
        assert!(t18.reason.contains("not measured yet"), "{}", t18.reason);

        assert_eq!(est.headroom_mib, Some(524));
        assert_eq!(est.measured_peak_mib, Some(15860));
        assert!(!est.redline);
        assert_eq!(est.overhead_samples, 0); // events carry no -c → no overhead samples
        assert_eq!(est.compute_mib, 640); // static constant applies (cold overhead)
        assert_eq!(est.proven_at, None); // events lack -c → no ctx demand proof
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// P2: archive proof — a load event that ran an equally demanding config suppresses the
    /// -c clamp just like a served _loads record (the bidirectional frontier).
    #[test]
    fn archive_frontier_suppresses_critical_shrink() {
        let (dir, cfgp) = tmp_cfg("frontier");
        record_evt(
            &cfgp,
            "llama-server -m x.gguf -c 131072 -ncmoe 14 -ngl all",
            Some(15860),
            Some(96.6),
        );
        let info = fake_info(10 * 1024 * 1024 * 1024, 500 * 1024 * 1024, 131072);
        let hw = hw16g();
        let calib = crate::calibration::calibrate(&cfgp, "t", "x.gguf", &info, &hw);
        let tokens = tokenize_cmd("llama-server -m x.gguf -c 131072 -ncmoe 14 -ngl all");
        let (sug, est) = recommend_with("t", &info, &hw, &tokens, &[], &calib, None).unwrap();

        // the clamp (critical, concrete value) must be suppressed; only the info-only
        // KV-retreat note may remain under flag "c"
        assert!(
            sug.iter()
                .all(|s| s.flag != "c" || s.recommended.is_empty()),
            "an archive event that ran this config must suppress the -c clamp"
        );
        assert!(est.proven_at.is_some());
        assert_eq!(est.headroom_mib, Some(524));
        assert!(!est.redline);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// P2: ≥3 usable samples → the calibrated overhead term replaces COMPUTE_MIB, and the
    /// wider avail window flows into the -c advice (headroom comfortable → no hold-back).
    #[test]
    fn calibrated_overhead_replaces_static_constant() {
        let (dir, cfgp) = tmp_cfg("calibrated");
        // predicted for -c 2048: weights 10240 MiB + KV 320 MiB = 10560 MiB; ctx below the
        // 4096 floor keeps these events from proving the (unset) current config
        let cmd = "llama-server -m x.gguf -c 2048";
        record_evt(&cfgp, cmd, Some(10680), None); // overhead 120
        record_evt(&cfgp, cmd, Some(10660), None); // overhead 100
        record_evt(&cfgp, cmd, Some(10700), None); // overhead 140

        let info = fake_info(10 * 1024 * 1024 * 1024, 500 * 1024 * 1024, 131072);
        let hw = hw16g();
        let tokens = tokenize_cmd("llama-server -m x.gguf");
        let calib = crate::calibration::calibrate(&cfgp, "t", "x.gguf", &info, &hw);
        let (sug, est) = recommend_with("t", &info, &hw, &tokens, &[], &calib, None).unwrap();

        assert_eq!(est.compute_mib, 120);
        assert_eq!(est.overhead_samples, 3);
        assert_eq!(est.headroom_mib, Some(5684)); // 16384 − 10700: comfortable
        assert!(!est.redline);
        // avail 14626 → room 4386 → ceiling 27904; KV(27904) = 4360 MiB stays within
        // headroom − 256 → the advice is allowed with the calibrated ceiling
        assert!(
            sug.iter()
                .any(|s| s.flag == "c" && s.recommended == "27904"),
            "advice must carry the calibrated ceiling: {:?}",
            sug.iter()
                .map(|s| (&s.flag, &s.recommended))
                .collect::<Vec<_>>()
        );

        // control: the same call with a cold-start calibration keeps the static constant
        let (_, est0) =
            recommend_with("t", &info, &hw, &tokens, &[], &Calibration::default(), None).unwrap();
        assert_eq!(est0.compute_mib, 640);
        assert_eq!(est0.overhead_samples, 0);
        assert_eq!(est0.max_ctx, 24576);
        assert!(est0.headroom_mib.is_none());
        assert!(!est0.redline);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// record_load / mark_served / load_success_history persistence round-trip
    #[test]
    fn record_and_mark_served_roundtrip() {
        static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("relama-tuner-test-{}-{n}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let cfgp = dir.join("relama.yaml");
        let cfgp_s = cfgp.to_str().unwrap();

        let cmd1 = "llama-server -m /m/a.gguf -ngl all -ncmoe 20 -c 131072";
        record_load(cfgp_s, "q4", cmd1, Some(15000), Some(16384), Some(27.0));
        record_load(cfgp_s, "q4", cmd1, None, None, None);
        let hist = load_success_history(cfgp_s, "q4");
        assert_eq!(hist.len(), 2);
        assert!(hist.iter().all(|r| !r.served));
        assert_eq!(hist[0].ctx, Some(131072));
        assert_eq!(hist[0].ncmoe, 20);

        mark_served(cfgp_s, "q4");
        let hist = load_success_history(cfgp_s, "q4");
        assert!(
            !hist[0].served,
            "mark_served should only mark the newest record"
        );
        assert!(hist[1].served && hist[1].served_at.is_some());

        // baseline writing is unaffected (old format coexists)
        save_tuner_baseline(
            cfgp_s,
            "q4",
            &TunerBaseline {
                applied_at: 1,
                decode_tps: Some(50.0),
                prompt_tps: None,
                new_cmd: "x".into(),
                prev_cmd: None,
                prev_decode_tps: None,
                prev_prompt_tps: None,
            },
        )
        .unwrap();
        let db = load_tuner_db(cfgp_s);
        assert!(db.contains_key("_loads") && db.contains_key("q4"));

        // archive: one event per load, measurements carried through, both hashes equal
        let evs = crate::archive::load_events(cfgp_s);
        assert_eq!(evs.len(), 2);
        assert!(evs.iter().all(|e| {
            e.kind == crate::archive::EventKind::Load && e.outcome == crate::archive::Outcome::Ok
        }));
        assert_eq!(evs[0].measured.peak_vram_mib, Some(15000));
        assert_eq!(evs[0].measured.load_secs, Some(27.0));
        assert_eq!(evs[0].env.gpu_total_mib, Some(16384));
        assert_eq!(evs[0].model_path, "/m/a.gguf");
        assert_eq!(evs[0].hash, evs[1].hash);

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// P6: baselines written before the prev_* fields still parse (fields default to None)
    #[test]
    fn baseline_prev_fields_are_backward_compatible() {
        // pre-P6 row: no prev_* keys at all
        let old: TunerBaseline = serde_json::from_str(
            r#"{"applied_at":1,"decode_tps":50.0,"prompt_tps":null,"new_cmd":"x"}"#,
        )
        .unwrap();
        assert_eq!(old.prev_cmd, None);
        assert_eq!(old.prev_decode_tps, None);
        assert_eq!(old.prev_prompt_tps, None);
        // round-trip with the fields set
        let b = TunerBaseline {
            applied_at: 2,
            decode_tps: Some(60.0),
            prompt_tps: Some(800.0),
            new_cmd: "new".into(),
            prev_cmd: Some("old".into()),
            prev_decode_tps: Some(50.0),
            prev_prompt_tps: Some(700.0),
        };
        let v = serde_json::to_value(&b).unwrap();
        let back: TunerBaseline = serde_json::from_value(v).unwrap();
        assert_eq!(back.prev_cmd.as_deref(), Some("old"));
        assert_eq!(back.prev_decode_tps, Some(50.0));
    }

    /// P6: the regression check fires only on real drops below the threshold
    #[test]
    fn regression_check_flags_only_real_drops() {
        let b = |prev: Option<f64>| TunerBaseline {
            applied_at: 0,
            decode_tps: None,
            prompt_tps: None,
            new_cmd: String::new(),
            prev_cmd: Some("old cmd".into()),
            prev_decode_tps: prev,
            prev_prompt_tps: None,
        };
        // 100 → 94: 6% drop over the 5% threshold → alert carrying the old cmd
        let a = regression_check(&b(Some(100.0)), Some(94.0), REGRESSION_THRESHOLD)
            .expect("6% drop must alert");
        assert!((a.drop_pct - 6.0).abs() < 1e-9);
        assert_eq!(a.threshold_pct, 5.0);
        assert_eq!(a.prev_cmd, "old cmd");
        // 100 → 96: 4% drop, inside the threshold → quiet
        assert!(regression_check(&b(Some(100.0)), Some(96.0), REGRESSION_THRESHOLD).is_none());
        // faster than baseline → quiet; exactly at the threshold edge → quiet (>= check)
        assert!(regression_check(&b(Some(100.0)), Some(105.0), REGRESSION_THRESHOLD).is_none());
        assert!(regression_check(&b(Some(100.0)), Some(95.0), REGRESSION_THRESHOLD).is_none());
        // unverifiable inputs → quiet: no baseline measurement, no current sample, non-positive
        assert!(regression_check(&b(None), Some(94.0), REGRESSION_THRESHOLD).is_none());
        assert!(regression_check(&b(Some(100.0)), None, REGRESSION_THRESHOLD).is_none());
        assert!(regression_check(&b(Some(0.0)), Some(94.0), REGRESSION_THRESHOLD).is_none());
        // custom threshold: a 6% drop stays quiet at 10%
        assert!(regression_check(&b(Some(100.0)), Some(94.0), 0.10).is_none());
    }

    /// P6: rollback restores the pre-apply cmd, is idempotent, and refuses when there is no target
    #[test]
    fn rollback_restores_prev_cmd() {
        static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("relama-rollback-test-{}-{n}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let cfgp = dir.join("relama.yaml");
        let cfgp_s = cfgp.to_str().unwrap();
        let old_cmd = "llama-server -m /m/a.gguf -ngl 99 -c 32768";
        std::fs::write(
            cfgp_s,
            format!("models:\n  q4:\n    cmd: |\n      {old_cmd}\n"),
        )
        .unwrap();

        // simulate an apply: rewrite to a new cmd, record the baseline with the rollback pair
        rewrite_model_cmd(cfgp_s, "q4", &tokenize_cmd(&format!("{old_cmd} -ncmoe 14"))).unwrap();
        save_tuner_baseline(
            cfgp_s,
            "q4",
            &TunerBaseline {
                applied_at: 1,
                decode_tps: Some(60.0),
                prompt_tps: None,
                new_cmd: format!("{old_cmd} -ncmoe 14"),
                prev_cmd: Some(old_cmd.into()),
                prev_decode_tps: Some(50.0),
                prev_prompt_tps: Some(700.0),
            },
        )
        .unwrap();

        let r = rollback_model(cfgp_s, "q4").unwrap();
        assert!(r.restored);
        assert_eq!(r.cmd, old_cmd);
        assert_eq!(r.prev_decode_tps, Some(50.0));
        assert_eq!(r.prev_prompt_tps, Some(700.0));
        let cfg = Config::load(cfgp_s).unwrap();
        // the restored cmd matches token-for-token (rewrite stores one token per line)
        assert_eq!(tokenize_cmd(&cfg.models["q4"].cmd), tokenize_cmd(old_cmd));

        // second rollback: already at the previous cmd → no write, still reported as the target
        let r2 = rollback_model(cfgp_s, "q4").unwrap();
        assert!(!r2.restored);
        assert_eq!(
            tokenize_cmd(&Config::load(cfgp_s).unwrap().models["q4"].cmd),
            tokenize_cmd(old_cmd)
        );

        // no baseline at all → clear error, nothing written
        let err = rollback_model(cfgp_s, "nosuch").unwrap_err().to_string();
        assert!(err.contains("nothing to roll back"), "{err}");

        // baseline without prev_cmd (pre-P6 row) → refuses instead of guessing
        save_tuner_baseline(
            cfgp_s,
            "q5",
            &TunerBaseline {
                applied_at: 2,
                decode_tps: None,
                prompt_tps: None,
                new_cmd: "x".into(),
                prev_cmd: None,
                prev_decode_tps: None,
                prev_prompt_tps: None,
            },
        )
        .unwrap();
        std::fs::write(
            cfgp_s,
            format!(
                "models:\n  q4:\n    cmd: |\n      {old_cmd}\n  q5:\n    cmd: |\n      llama-server -m /m/b.gguf\n"
            ),
        )
        .unwrap();
        let err = rollback_model(cfgp_s, "q5").unwrap_err().to_string();
        assert!(err.contains("no previous command"), "{err}");
        assert_eq!(
            Config::load(cfgp_s).unwrap().models["q5"].cmd.trim(),
            "llama-server -m /m/b.gguf"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Explicit --load-mode none suppresses mlock (both spellings must be recognized)
    #[test]
    fn load_mode_none_suppresses_mlock() {
        let info = fake_info(2 * 1024 * 1024 * 1024, 200 * 1024 * 1024, 32768);
        for spelling in ["--load-mode none", "--loading-mode none", "-lm none"] {
            let tokens = tokenize_cmd(&format!("llama-server -m x.gguf {spelling}"));
            let (sug, _) = recommend("t", &info, &hw16g(), &tokens).unwrap();
            assert!(
                sug.iter().all(|s| s.flag != "lm"),
                "mlock must not be suggested with {spelling}"
            );
        }
        // only suggested when no lm flag is present
        let tokens = tokenize_cmd("llama-server -m x.gguf");
        let (sug, _) = recommend("t", &info, &hw16g(), &tokens).unwrap();
        assert!(
            sug.iter().any(|s| s.flag == "lm"),
            "mlock should be suggested without an lm flag"
        );
    }

    #[test]
    fn quant_name_matches_type_enum() {
        // The display-name table and the weight table (ggml_type_block) must share the same
        // numbering — there was once an off-by-one bug: 23 is really IQ4_XS but displayed as
        // IQ1_M, and 1 is really F16 but displayed as Q4_0.
        for ty in [
            0, 1, 2, 3, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 29,
            30, 39,
        ] {
            assert!(
                ggml_type_block(ty).is_ok(),
                "type {ty} must be supported by the weight table"
            );
            assert_ne!(
                quant_name(ty),
                "unknown",
                "type {ty} must have a display name"
            );
        }
        assert_eq!(quant_name(1), "F16");
        assert_eq!(quant_name(15), "Q8_K");
        assert_eq!(quant_name(19), "IQ1_S");
        assert_eq!(quant_name(23), "IQ4_XS");
        assert_eq!(quant_name(29), "IQ1_M");
        assert_eq!(quant_name(30), "BF16");
    }

    #[test]
    fn quant_from_file_name_recognizes_common_names() {
        let cases = [
            // dynamic quants (UD suffix in the file name)
            ("Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf", "IQ3_XXS"),
            ("Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf", "IQ3_XXS"),
            ("Inkling-2-Mini-UD-IQ3_XXS.gguf", "IQ3_XXS"),
            // mixed quant: attention + experts, both must show up
            ("Ornith-1.5-35B-A3B-AD-IQ3_S-IQ3_XXS.gguf", "IQ3_S+IQ3_XXS"),
            // regular quants
            ("llama-3.2-1b-instruct-q4_k_m.gguf", "Q4_K_M"),
            ("Mixtral-8x7B-Instruct-v0.1-Q8_0.gguf", "Q8_0"),
            ("Qwen2.5-32B-UD-Q4_K_XL.gguf", "Q4_K_XL"),
            ("mmproj-BF16.gguf", "BF16"),
            ("model-IQ1_M.gguf", "IQ1_M"),
            ("gpt-oss-20b-MXFP4.gguf", "MXFP4"),
            ("deepseek-TQ1_0.gguf", "TQ1_0"),
            // Windows path / backslash: only the file name part counts, not directory names
            (
                r"D:\models\qwen4\UD-IQ3_XXS\Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf",
                "IQ3_XXS",
            ),
        ];
        for (name, want) in cases {
            assert_eq!(
                quant_from_file_name(name).as_deref(),
                Some(want),
                "{name} should be recognized as {want}"
            );
        }
    }

    #[test]
    fn quant_from_file_name_ignores_model_family_words() {
        // Q/F letters in model names must not be mistaken for quant markers
        for name in [
            "Qwen4-35B-A3B.gguf",
            "Qwen3.6-35B-A3B-Instruct.gguf",
            "gemma-3-27b-it-FP16.gguf",
            "Phi-4-mini-instruct.gguf",
            "Q1-model.gguf",
        ] {
            assert_eq!(
                quant_from_file_name(name),
                None,
                "{name} carries no quant marker; file_type is the fallback"
            );
        }
    }

    /// Build a minimal GGUF v3 stub: writes only the fields parse_gguf reads (header + metadata + one tensor)
    fn write_gguf_stub(path: &Path, file_type: u32) {
        let mut out: Vec<u8> = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes()); // version
        out.extend_from_slice(&1u64.to_le_bytes()); // tensor_count
        out.extend_from_slice(&6u64.to_le_bytes()); // kv_count (exactly 6 KV entries below)

        fn kv_u32(out: &mut Vec<u8>, key: &str, val: u32) {
            out.extend_from_slice(&(key.len() as u64).to_le_bytes());
            out.extend_from_slice(key.as_bytes());
            out.extend_from_slice(&T_U32.to_le_bytes());
            out.extend_from_slice(&val.to_le_bytes());
        }
        fn kv_str(out: &mut Vec<u8>, key: &str, val: &str) {
            out.extend_from_slice(&(key.len() as u64).to_le_bytes());
            out.extend_from_slice(key.as_bytes());
            out.extend_from_slice(&T_STR.to_le_bytes());
            out.extend_from_slice(&(val.len() as u64).to_le_bytes());
            out.extend_from_slice(val.as_bytes());
        }
        kv_str(&mut out, "general.architecture", "qwen4");
        kv_u32(&mut out, "general.file_type", file_type);
        kv_u32(&mut out, "qwen4.block_count", 41);
        kv_u32(&mut out, "qwen4.attention.head_count", 16);
        kv_u32(&mut out, "qwen4.attention.head_count_kv", 2);
        kv_u32(&mut out, "qwen4.expert_count", 256);

        // tensor directory entry: blk.0.attn_q.weight, 2 dims, IQ3_XXS (18)
        let tname = "blk.0.attn_q.weight";
        out.extend_from_slice(&(tname.len() as u64).to_le_bytes());
        out.extend_from_slice(tname.as_bytes());
        out.extend_from_slice(&2u32.to_le_bytes()); // n_dims
        out.extend_from_slice(&4096u64.to_le_bytes());
        out.extend_from_slice(&4096u64.to_le_bytes());
        out.extend_from_slice(&18u32.to_le_bytes()); // ggml type = IQ3_XXS
        out.extend_from_slice(&0u64.to_le_bytes()); // offset
        std::fs::write(path, out).expect("failed to write the GGUF stub");
    }

    /// The "quant" shown in the UI must match the filename -m points at: a dynamic quant's
    /// general.file_type is untrustworthy (a UD-IQ3_XXS file reads back as 23 = IQ4_XS)
    #[test]
    fn quant_display_follows_file_name_over_file_type() {
        let dir = std::env::temp_dir().join(format!("relama-quant-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf");
        write_gguf_stub(&p, 23); // metadata falsely claims IQ4_XS
        let info = parse_gguf(p.to_str().unwrap()).unwrap();
        assert_eq!(info.quant_name, "IQ3_XXS");
        assert_eq!(
            info.file_type, 23,
            "the raw metadata value is preserved; only the display changes"
        );
        // the stub must parse fully (a miscounted kv_count would desync the tensor directory)
        assert_eq!(info.block_count, 41);
        assert_eq!(info.head_count_kv, 2);
        assert_eq!(info.expert_count, Some(256));

        // with no quant marker in the filename, fall back to file_type (the old behavior)
        let p2 = dir.join("Qwen4-35B-A3B.gguf");
        write_gguf_stub(&p2, 23);
        let info2 = parse_gguf(p2.to_str().unwrap()).unwrap();
        assert_eq!(info2.quant_name, "IQ4_XS");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn quality_status_maps_archive_evidence() {
        // None = no measured evidence → unverified
        assert_eq!(quality_status(None), "unverified");
        // ≥ threshold → verified (boundary inclusive)
        assert_eq!(quality_status(Some(QUALITY_MIN_CONSISTENCY)), "verified");
        assert_eq!(quality_status(Some(0.94)), "verified");
        // below threshold → drift
        assert_eq!(quality_status(Some(0.55)), "drift");
    }

    /// P4 acceptance: KV-quantization suggestions carry the quality-gate status derived
    /// from the archive; non-KV suggestions leave the field None (JSON unchanged).
    #[test]
    fn kv_suggestions_carry_quality_status() {
        let info = fake_info(8 * 1024 * 1024 * 1024, 500 * 1024 * 1024, 131072);
        let hw = hw16g();
        let tokens = tokenize_cmd("llama-server -m /m/x.gguf -ngl all -c 131072");

        // archive evidence: a quantized-KV run measured at consistency 0.94 → verified
        let (dir, cfgp) = tmp_cfg("kvq-sug");
        crate::archive::record(
            &cfgp,
            crate::archive::EventKind::Trial,
            "t",
            "llama-server -m /m/x.gguf -ctk q8_0 -ctv q8_0",
            crate::archive::Outcome::Ok,
            crate::archive::Measured {
                quality_consistency: Some(0.94),
                ..Default::default()
            },
            crate::archive::Env::default(),
            None,
        );
        let calib = crate::calibration::calibrate(&cfgp, "t", "/m/x.gguf", &info, &hw);
        let (sug, _) =
            recommend_with("t", &info, &hw, &tokens, &[], &calib, None).expect("suggestions");
        let ctk = sug
            .iter()
            .find(|s| s.flag == "ctk")
            .expect("expected a ctk suggestion for f16 KV at long ctx");
        assert_eq!(ctk.quality, Some("verified"));
        assert!(
            ctk.reason.contains("(quality gate: verified)"),
            "{}",
            ctk.reason
        );
        // the gate status only rides KV-quantization suggestions
        assert!(
            sug.iter()
                .filter(|s| s.quality.is_some())
                .all(|s| s.flag == "ctk" || s.flag == "ctv"),
            "only ctk/ctv may carry a quality status"
        );
        let _ = std::fs::remove_dir_all(&dir);

        // no archive → no evidence → unverified, but the suggestion still appears
        let (_, cold) = tmp_cfg("kvq-cold");
        let calib = crate::calibration::calibrate(&cold, "t", "/m/x.gguf", &info, &hw);
        let (sug, _) =
            recommend_with("t", &info, &hw, &tokens, &[], &calib, None).expect("suggestions");
        let ctk = sug
            .iter()
            .find(|s| s.flag == "ctk")
            .expect("expected a ctk suggestion");
        assert_eq!(ctk.quality, Some("unverified"));
    }

    /// P5: the workload envelope must not be silently eaten — the clamp path warns
    /// when its target falls below the envelope, the derive path holds back.
    #[test]
    fn envelope_constrains_ctx_suggestions() {
        let info = fake_info(10 * 1024 * 1024 * 1024, 500 * 1024 * 1024, 131072);

        // Clamp path: -c 131072 with no history → critical shrink suggestion exists.
        // An envelope above the clamp target → the reason must say the clamp breaks the workload.
        let tokens = tokenize_cmd("llama-server -m x.gguf -ngl 99 -c 131072");
        let (sug, _) = recommend_with(
            "t",
            &info,
            &hw16g(),
            &tokens,
            &[],
            &Calibration::default(),
            Some(1_000_000),
        )
        .unwrap();
        let c = sug
            .iter()
            .find(|s| s.flag == "c")
            .expect("clamp suggestion");
        assert_eq!(c.impact, "critical");
        assert!(
            c.reason
                .contains("workload envelope requires ctx >= 1000000"),
            "{}",
            c.reason
        );
        assert!(c.reason.contains("compaction / large requests will fail"));
        // No envelope → the reason is untouched (backward compatible)
        let (sug0, _) = recommend_with(
            "t",
            &info,
            &hw16g(),
            &tokens,
            &[],
            &Calibration::default(),
            None,
        )
        .unwrap();
        let c0 = sug0
            .iter()
            .find(|s| s.flag == "c")
            .expect("clamp suggestion");
        assert!(!c0.reason.contains("workload envelope"));
        // Envelope below the clamp target → the clamp doesn't eat into it → no warning
        let (sug2, _) = recommend_with(
            "t",
            &info,
            &hw16g(),
            &tokens,
            &[],
            &Calibration::default(),
            Some(512),
        )
        .unwrap();
        let c2 = sug2
            .iter()
            .find(|s| s.flag == "c")
            .expect("clamp suggestion");
        assert!(!c2.reason.contains("workload envelope"));

        // Derive path: no -c set → cold start derives a ceiling (24576 here). An envelope
        // above it holds the suggestion back; the held-back entry is info-only (empty
        // recommended → never auto-written) and explains the shortfall.
        let tokens_no_c = tokenize_cmd("llama-server -m x.gguf");
        let (sug3, _) = recommend_with(
            "t",
            &info,
            &hw16g(),
            &tokens_no_c,
            &[],
            &Calibration::default(),
            None,
        )
        .unwrap();
        let c3 = sug3
            .iter()
            .find(|s| s.flag == "c" && !s.recommended.is_empty())
            .expect("derived ctx suggestion");
        assert_eq!(c3.impact, "advice");
        let (sug4, _) = recommend_with(
            "t",
            &info,
            &hw16g(),
            &tokens_no_c,
            &[],
            &Calibration::default(),
            Some(40000),
        )
        .unwrap();
        let c4 = sug4
            .iter()
            .find(|s| s.flag == "c")
            .expect("envelope info entry");
        assert_eq!(c4.recommended, "");
        assert_eq!(c4.impact, "info");
        assert!(
            c4.reason
                .contains("workload envelope requires ctx >= 40000"),
            "{}",
            c4.reason
        );
        // envelope below the derived value → the suggestion stands
        let (sug5, _) = recommend_with(
            "t",
            &info,
            &hw16g(),
            &tokens_no_c,
            &[],
            &Calibration::default(),
            Some(1024),
        )
        .unwrap();
        let c5 = sug5
            .iter()
            .find(|s| s.flag == "c" && !s.recommended.is_empty())
            .expect("derived ctx suggestion stands");
        assert_eq!(c5.impact, "advice");
    }
}
