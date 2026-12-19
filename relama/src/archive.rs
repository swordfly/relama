//! Append-only event archive — the measured-data layer (P1 of the tuner redesign).
//!
//! One JSONL file (`relama-archive.jsonl`, next to relama-tuner.json): every line
//! is one event, either a successful model load (`kind=load`, written by
//! [`crate::tuner::record_load`]) or one tuning trial (`kind=trial`, written by
//! the `relama tune` loop). Events are never rewritten — the file only grows, so
//! a corrupted line can never damage the rest (see ADR 0001).
//!
//! The parameter fingerprint ([`fingerprint`]) is the join key: a load and a trial
//! of the same effective parameters hash identically even though their commands
//! differ in volatile tokens (host/port/metrics). That is what lets later phases
//! build one calibrated history per configuration instead of per command string.
//!
//! P1 is pure recording: nothing reads this file back yet (besides tests), so no
//! behavior changes — the existing relama-tuner.json `_loads` feedback stays as-is.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::tuner;

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// What produced the event: a serving load or a tuning trial
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum EventKind {
    Load,
    Trial,
}

/// How the event ended. `Oom` is for loads/trials whose process died on out-of-memory;
/// a VRAM-wall hit (ran, but peak within the guard margin) is `Fail` with a note.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Outcome {
    Ok,
    Oom,
    Fail,
    Pruned,
}

/// Per-case breakdown of a trial's suite measurement (one entry per scored case).
/// Lets later rounds compare case-by-case across days instead of only the pooled
/// decode number.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CaseMeasured {
    pub name: String,
    /// Weight this case carried in the pooled decode (0 = excluded from the score)
    pub weight: f64,
    pub decode_tps: f64,
    pub decode_sd: f64,
    pub decode_n: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefill_tps: Option<f64>,
}

/// Measured values of the event; None where the source couldn't measure
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Measured {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub peak_vram_mib: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub load_secs: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decode_tps: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefill_tps: Option<f64>,
    /// Ambient GPU memory used before the trial's process spawned; `peak − idle`
    /// is the incremental footprint of the trial itself
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub idle_vram_mib: Option<u64>,
    /// Per-case decode breakdown (empty for pre-per-case events and load events)
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub per_case: Vec<CaseMeasured>,
    /// Canary token consistency vs the baseline outputs (0..1; P4 quality layer).
    /// None = not measured (pruned trials, canary failure, or pre-P4 events)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quality_consistency: Option<f64>,
    /// Speculative-decoding draft acceptance rate 0..1 (design §3.4: quality proxy
    /// for spec-draft-n-max candidates). None = no draft model ran, or the log line
    /// wasn't in the trial's log tail; load events don't carry it (no generation yet)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draft_accept: Option<f64>,
}

/// Machine context the numbers were measured under (calibration needs it: the same
/// parameters behave differently on a different card)
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct Env {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_total_mib: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ram_total_mb: Option<u64>,
}

/// One archive line
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArchiveEvent {
    /// Schema version, for future migrations
    pub v: u32,
    pub kind: EventKind,
    /// Unix seconds of the event
    pub at: u64,
    /// Model id (the yaml key)
    pub model: String,
    /// Model file path (from -m/--model)
    pub model_path: String,
    /// Parameter fingerprint (see [`fingerprint`])
    pub hash: String,
    /// Canonical knob map (FLAG_ALIASES names → values) for readable queries
    pub params: BTreeMap<String, String>,
    pub measured: Measured,
    pub outcome: Outcome,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
    pub env: Env,
}

/// Parameter fingerprint: sha256 over all non-volatile tokens of cmd, sorted —
/// so flag order doesn't matter and the same effective parameters hash the same.
/// Volatile tokens are excluded: `--host`/`--port`/`-H` (+ their values) and
/// `--metrics`, which differ between a serving load and a tuning trial on a
/// temporary port while the parameters under comparison are identical.
pub fn fingerprint(cmd: &str) -> String {
    let tokens = tuner::tokenize_cmd(cmd);
    let mut kept: Vec<&str> = Vec::new();
    let mut i = 0;
    while i < tokens.len() {
        match tokens[i].as_str() {
            "--host" | "--port" | "-H" => i += 2, // flag + value
            "--metrics" => i += 1,                // bare flag
            _ => {
                kept.push(&tokens[i]);
                i += 1;
            }
        }
    }
    kept.sort_unstable();
    let mut h = Sha256::new();
    for t in kept {
        h.update(t.as_bytes());
        h.update([0xff]); // separator: token boundaries can't shift the hash
    }
    format!("{:x}", h.finalize())
}

/// Readable parameter map: every canonical FLAG_ALIASES knob found in cmd → its value
pub fn param_map(cmd: &str) -> BTreeMap<String, String> {
    let tokens = tuner::tokenize_cmd(cmd);
    let mut m = BTreeMap::new();
    for (canon, _) in tuner::FLAG_ALIASES {
        if let Some(v) = tuner::find_flag_value(&tokens, canon) {
            if !v.is_empty() {
                m.insert(canon.to_string(), v);
            }
        }
    }
    m
}

/// Build one event from a cmd and append it to the archive. Derives model_path,
/// fingerprint and param map from cmd, so loads and trials of the same parameters
/// stay joinable. Append failures are swallowed: recording must never break a load.
#[allow(clippy::too_many_arguments)]
pub fn record(
    config_path: &str,
    kind: EventKind,
    model: &str,
    cmd: &str,
    outcome: Outcome,
    measured: Measured,
    env: Env,
    note: Option<&str>,
) {
    let ev = ArchiveEvent {
        v: 1,
        kind,
        at: now_unix(),
        model: model.to_string(),
        model_path: tuner::extract_model_path(cmd).unwrap_or_default(),
        hash: fingerprint(cmd),
        params: param_map(cmd),
        measured,
        outcome,
        note: note.map(|s| s.to_string()),
        env,
    };
    let Ok(line) = serde_json::to_string(&ev) else {
        return;
    };
    let _lock = lock();
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(archive_path(config_path))
    {
        use std::io::Write;
        let _ = writeln!(f, "{line}");
    }
}

/// Read all events in append order. Malformed lines are skipped; a missing file
/// reads as empty. (P1 has no in-product reader; this serves tests and later phases.)
pub fn load_events(config_path: &str) -> Vec<ArchiveEvent> {
    std::fs::read_to_string(archive_path(config_path))
        .ok()
        .map(|t| {
            t.lines()
                .filter_map(|l| serde_json::from_str(l).ok())
                .collect()
        })
        .unwrap_or_default()
}

fn archive_path(config_path: &str) -> PathBuf {
    Path::new(config_path)
        .parent()
        .unwrap_or(Path::new("."))
        .join("relama-archive.jsonl")
}

/// Serialize appends across threads (loads happen on several model activations).
/// Poisoned locks are recovered: a panicked writer left no partial line (writes
/// are one `writeln!` under this lock).
fn lock() -> MutexGuard<'static, ()> {
    static APPEND_LOCK: Mutex<()> = Mutex::new(());
    APPEND_LOCK.lock().unwrap_or_else(|p| p.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn tmp_cfg(tag: &str) -> (std::path::PathBuf, String) {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "relama-archive-test-{}-{tag}-{n}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let cfgp = dir.join("relama.yaml");
        (dir, cfgp.to_str().unwrap().to_string())
    }

    #[test]
    fn fingerprint_ignores_volatile_tokens() {
        let a = fingerprint("llama-server -m /m/x.gguf -c 32768 --host 0.0.0.0 --port 8081");
        // same parameters, different port/host binding + --metrics → same hash
        let b = fingerprint(
            "llama-server -m /m/x.gguf --port 18081 --host 127.0.0.1 -c 32768 --metrics",
        );
        assert_eq!(a, b);
        // a real parameter change → different hash
        let c = fingerprint("llama-server -m /m/x.gguf -c 16384 --host 0.0.0.0 --port 8081");
        assert_ne!(a, c);
    }

    #[test]
    fn fingerprint_is_order_insensitive() {
        let a = fingerprint("llama-server -m /m/x.gguf -c 32768 -ncmoe 14");
        let b = fingerprint("llama-server -ncmoe 14 -c 32768 -m /m/x.gguf");
        assert_eq!(a, b);
    }

    #[test]
    fn param_map_extracts_canonical_knobs() {
        let m = param_map("llama-server -m x.gguf -ncmoe 14 --ctx-size 131072 -fa on");
        assert_eq!(m.get("ncmoe").map(String::as_str), Some("14"));
        assert_eq!(m.get("c").map(String::as_str), Some("131072"));
        assert_eq!(m.get("fa").map(String::as_str), Some("on"));
        // knobs not present are absent, not empty
        assert!(!m.contains_key("ub"));
    }

    #[test]
    fn append_and_read_roundtrip() {
        let (dir, cfgp) = tmp_cfg("roundtrip");

        record(
            &cfgp,
            EventKind::Load,
            "q4",
            "llama-server -m /m/x.gguf -c 32768 -ncmoe 14",
            Outcome::Ok,
            Measured {
                peak_vram_mib: Some(15000),
                load_secs: Some(27.3),
                ..Default::default()
            },
            Env {
                gpu_total_mib: Some(16384),
                ram_total_mb: None,
            },
            None,
        );
        record(
            &cfgp,
            EventKind::Trial,
            "q4",
            "llama-server -m /m/x.gguf -c 32768 -ncmoe 8 --port 18081 --host 127.0.0.1",
            Outcome::Pruned,
            Measured::default(),
            Env::default(),
            Some("pruned: quick decode ratio 0.61"),
        );
        // a trial of the load's exact parameters (modulo volatile tokens) joins by hash
        record(
            &cfgp,
            EventKind::Trial,
            "q4",
            "llama-server -m /m/x.gguf -c 32768 -ncmoe 14 --port 18082",
            Outcome::Ok,
            Measured {
                decode_tps: Some(96.6),
                ..Default::default()
            },
            Env::default(),
            None,
        );

        let evs = load_events(&cfgp);
        assert_eq!(evs.len(), 3);
        assert_eq!(evs[0].kind, EventKind::Load);
        assert_eq!(evs[0].outcome, Outcome::Ok);
        assert_eq!(evs[0].model_path, "/m/x.gguf");
        assert_eq!(evs[0].measured.peak_vram_mib, Some(15000));
        assert_eq!(evs[0].env.gpu_total_mib, Some(16384));
        assert_eq!(evs[1].kind, EventKind::Trial);
        assert_eq!(evs[1].outcome, Outcome::Pruned);
        assert_eq!(
            evs[1].note.as_deref(),
            Some("pruned: quick decode ratio 0.61")
        );
        // join key: load event and same-parameter trial share a hash despite the port
        assert_eq!(evs[0].hash, evs[2].hash);
        // different ncmoe → different hash
        assert_ne!(evs[0].hash, evs[1].hash);

        // a malformed line is skipped, the rest still parses
        use std::io::Write;
        let mut f = std::fs::OpenOptions::new()
            .append(true)
            .open(archive_path(&cfgp))
            .unwrap();
        let _ = writeln!(f, "{{not json");
        assert_eq!(load_events(&cfgp).len(), 3);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn draft_accept_roundtrip_and_backward_compat() {
        let (dir, cfgp) = tmp_cfg("draft");
        record(
            &cfgp,
            EventKind::Trial,
            "q4",
            "llama-server -m /m/x.gguf -c 32768 --spec-draft-n-max 3",
            Outcome::Ok,
            Measured {
                decode_tps: Some(96.0),
                draft_accept: Some(0.578),
                ..Default::default()
            },
            Env::default(),
            None,
        );
        let evs = load_events(&cfgp);
        assert_eq!(evs.len(), 1);
        assert_eq!(evs[0].measured.draft_accept, Some(0.578));
        // legacy events: field absent from the line → serde default → None,
        // and serialization skips None so old consumers see unchanged JSON
        let json = serde_json::to_string(&Measured::default()).unwrap();
        assert!(!json.contains("draft_accept"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn quality_consistency_roundtrip_and_backward_compat() {
        let (dir, cfgp) = tmp_cfg("quality");
        record(
            &cfgp,
            EventKind::Trial,
            "q4",
            "llama-server -m /m/x.gguf -c 32768 -ctk q8_0 -ctv q8_0",
            Outcome::Ok,
            Measured {
                decode_tps: Some(96.0),
                quality_consistency: Some(0.94),
                ..Default::default()
            },
            Env::default(),
            None,
        );
        // pre-P4 event: the field is absent from the line → serde default → None
        record(
            &cfgp,
            EventKind::Load,
            "q4",
            "llama-server -m /m/x.gguf -c 32768",
            Outcome::Ok,
            Measured {
                decode_tps: Some(90.0),
                ..Default::default()
            },
            Env::default(),
            None,
        );

        let evs = load_events(&cfgp);
        assert_eq!(evs.len(), 2);
        let trial = evs.iter().find(|e| e.kind == EventKind::Trial).unwrap();
        assert_eq!(trial.measured.quality_consistency, Some(0.94));
        let load = evs.iter().find(|e| e.kind == EventKind::Load).unwrap();
        assert_eq!(load.measured.quality_consistency, None);
        // serialization skips None so old consumers see unchanged JSON for legacy events
        let json = serde_json::to_string(&load.measured).unwrap();
        assert!(!json.contains("quality_consistency"));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
