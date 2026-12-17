//! Estimate calibration — the first in-product reader of the append-only archive (P2 of the
//! tuner redesign; P1 only recorded).
//!
//! Three things come out of the archive, per model on this machine:
//!
//! 1. **Calibrated overhead term** — for every successful event, `measured_peak − predicted
//!    (weights_gpu + KV)` is one empirical sample of the compute-buffer + desktop overhead the
//!    static estimate guesses as `crate::tuner::COMPUTE_MIB`. With at least [`MIN_SAMPLES`]
//!    usable samples the average replaces the constant; fewer samples keep the static constant
//!    (cold start = current behavior, unchanged).
//!
//! 2. **Headroom ledger** — `headroom = vram_total − highest measured peak` (measured, not
//!    predicted). Below [`REDLINE_MIB`] the machine is at the wall: the suggest engine holds
//!    back any suggestion that would increase VRAM demand. Below [`TIGHT_MIB`] it shows
//!    VRAM-retreat trade-offs (what to trade, with the measured cost).
//!
//! 3. **Bidirectional frontier** — a proof list of configs that actually ran here
//!    ([`Calibration::ran`]): the estimate may say "doesn't fit" while the archive says it ran
//!    (→ suppress the critical shrink), or say "fits" while the measured peak sits closer to
//!    the wall than predicted (→ the red line tightens the output).
//!
//! Sample filtering keeps calibration honest — only `Outcome::Ok` events for the same model id,
//! same path and same GPU count. An event whose prediction overshoots the measurement yields a
//! negative overhead and is dropped — overprediction is the safe direction, underprediction is
//! not. The prediction sees everything `param_map` records, `-ot` CPU offload included (P3).

use std::collections::BTreeMap;

use crate::archive::{self, ArchiveEvent, Outcome};
use crate::tuner::{self, GgufInfo, Hardware};

/// Red line (MiB): measured headroom below this = the machine is at the wall; suggestions that
/// would increase VRAM demand are held back by the suggest engine.
pub const REDLINE_MIB: u64 = 256;

/// Comfort line (MiB): measured headroom below this → the suggest output shows VRAM-retreat
/// trade-offs. qwen4 anchor: headroom 524 MiB shows ncmoe 14→16 (frees ~574 MiB → ~1098 MiB,
/// above this line → the trade-off stops showing).
pub const TIGHT_MIB: u64 = 1024;

/// Minimum number of usable samples before the calibrated overhead replaces the static
/// constant; below this the estimator behaves exactly as before (cold start).
pub const MIN_SAMPLES: usize = 3;

#[derive(Debug, Clone, Default)]
pub struct Calibration {
    /// Usable overhead samples in the archive (Ok, same model+GPU, prediction ≤ measured peak)
    pub samples: usize,
    /// Calibrated overhead (MiB): mean of the samples. None when samples < MIN_SAMPLES —
    /// the suggest engine falls back to its static constant.
    pub overhead_mib: Option<u64>,
    /// Largest absolute deviation from the mean (dispersion; None alongside overhead_mib)
    pub overhead_spread_mib: Option<u64>,
    /// Highest measured VRAM peak (MiB) among this model's successful events on this GPU
    pub measured_peak_mib: Option<u64>,
    /// vram_total − measured_peak (MiB); None until the archive has a peak or the GPU is unknown
    pub headroom_mib: Option<u64>,
    /// Measured headroom below the red line — demand-increasing suggestions get held back
    pub redline: bool,
    /// Archive frontier: ncmoe value → highest measured decode tps (trade-off cost source)
    pub frontier: BTreeMap<u64, f64>,
    /// Best canary quality-consistency (0..1) among this model's runs with quantized KV
    /// (ctk/ctv ≠ f16) on this GPU, across ANY outcome — quality-drifted Fail events carry
    /// valid evidence too. None = no measured evidence → KV suggestions read "unverified" (P4)
    pub kv_quality: Option<f64>,
    /// Proof list for [`Calibration::ran`]: (ctx, ncmoe, ngl_pressure, at) of Ok events
    ran_events: Vec<(u64, u64, u64, u64)>,
}

impl Calibration {
    /// Bidirectional-frontier proof: did this machine already run a config at least as
    /// VRAM-demanding as (ctx, ncmoe, ngl_pressure)? Returns the event time of one such proof.
    /// Demand direction: higher ctx and higher ngl are heavier; ncmoe is INVERSE — a lower
    /// ncmoe keeps more expert weights on the GPU (heavier), so the proof requires
    /// ran_ncmoe ≤ ncmoe (a heavier ran config covers this lighter candidate).
    pub fn ran(&self, ctx: u64, ncmoe: u64, ngl: u64) -> Option<u64> {
        self.ran_events
            .iter()
            .find(|(c, n, g, _)| *c >= ctx && *n <= ncmoe && *g >= ngl)
            .map(|&(_, _, _, at)| at)
    }
}

/// Read the archive and calibrate for one model on this machine. A missing/empty archive (or
/// nothing matching) yields the default — every field None/false: cold start, behavior unchanged.
pub fn calibrate(
    config_path: &str,
    model_id: &str,
    model_path: &str,
    info: &GgufInfo,
    hw: &Hardware,
) -> Calibration {
    let mut calib = Calibration::default();
    // same model, same GPU, ended Ok — a different card's numbers don't calibrate this one
    let same_gpu = |e: &ArchiveEvent| match (e.env.gpu_total_mib, hw.vram_total_mb) {
        (Some(g), Some(t)) => g == t,
        _ => true,
    };
    let events = archive::load_events(config_path);
    let mine: Vec<&ArchiveEvent> = events
        .iter()
        .filter(|e| {
            e.outcome == Outcome::Ok
                && e.model == model_id
                && e.model_path == model_path
                && same_gpu(e)
        })
        .collect();

    // kv_quality (P4): evidence for KV-quantization suggestions, from ANY outcome — a
    // quality-drifted Fail still carries a valid canary consistency. Quantized KV = ctk/ctv
    // present and not f16. Computed before the cold-start early return on purpose.
    let quantized = |v: Option<&String>| matches!(v.map(String::as_str), Some(s) if !s.is_empty() && s != "f16");
    calib.kv_quality = events
        .iter()
        .filter(|e| {
            e.model == model_id
                && e.model_path == model_path
                && same_gpu(e)
                && (quantized(e.params.get("ctk")) || quantized(e.params.get("ctv")))
        })
        .filter_map(|e| e.measured.quality_consistency)
        .reduce(f64::max);

    if mine.is_empty() {
        return calib;
    }

    for e in &mine {
        // frontier: best measured decode per ncmoe value
        if let (Some(tps), Some(nc)) = (e.measured.decode_tps, e.params.get("ncmoe")) {
            if let Ok(n) = nc.parse::<u64>() {
                let slot = calib.frontier.entry(n).or_insert(f64::NEG_INFINITY);
                if tps > *slot {
                    *slot = tps;
                }
            }
        }
        // ran-proof list: an event without -c carries no ctx → proves no ctx demand
        if let Some(ctx) = e.params.get("c").and_then(|v| v.parse::<u64>().ok()) {
            let ncmoe = e
                .params
                .get("ncmoe")
                .and_then(|v| v.parse::<u64>().ok())
                .unwrap_or(0);
            let ngl = tuner::ngl_pressure(e.params.get("ngl").map(String::as_str));
            calib.ran_events.push((ctx, ncmoe, ngl, e.at));
        }
    }

    // headroom ledger: measured peak vs the card's total
    calib.measured_peak_mib = mine.iter().filter_map(|e| e.measured.peak_vram_mib).max();
    if let (Some(total), Some(peak)) = (hw.vram_total_mb, calib.measured_peak_mib) {
        let h = total.saturating_sub(peak);
        calib.headroom_mib = Some(h);
        calib.redline = h < REDLINE_MIB;
    }

    // calibrated overhead term: peak − predicted(weights_gpu + KV), kept when ≥ 0. The samples
    // ARE the overhead term, so the static constant must not be subtracted here (that would
    // fold it in twice and drop every sample below it).
    let mut samples: Vec<u64> = Vec::new();
    for e in &mine {
        let (Some(peak), Some(predicted)) =
            (e.measured.peak_vram_mib, predict_gpu_bytes(info, &e.params))
        else {
            continue;
        };
        let overhead = peak as f64 - predicted / (1024.0 * 1024.0);
        if overhead >= 0.0 {
            samples.push(overhead.round() as u64);
        }
    }
    calib.samples = samples.len();
    if samples.len() >= MIN_SAMPLES {
        let mean = samples.iter().sum::<u64>() as f64 / samples.len() as f64;
        calib.overhead_mib = Some(mean.round() as u64);
        let spread = samples
            .iter()
            .map(|s| (*s as f64 - mean).abs())
            .fold(0.0f64, f64::max);
        calib.overhead_spread_mib = Some(spread.round() as u64);
    }
    calib
}

/// Predicted VRAM peak (MiB) for a candidate parameter map: weights_gpu + KV + the overhead
/// term (calibrated when available, else the static constant). Mirrors the suggest engine's
/// memory model. P3: the tuning search uses it as a feasibility pre-check before spawning —
/// a candidate predicted at/over the wall is skipped without a ~20s load + probe round.
pub fn predict_peak_mib(
    info: &GgufInfo,
    params: &BTreeMap<String, String>,
    calib: &Calibration,
) -> Option<u64> {
    let base = predict_gpu_bytes(info, params)?;
    let oh = calib.overhead_mib.unwrap_or(tuner::COMPUTE_MIB) as f64 * 1024.0 * 1024.0;
    Some(((base + oh) / (1024.0 * 1024.0)).round() as u64)
}

/// Predict the GPU bytes a recorded run would use, from GGUF + the event's params. Mirrors the
/// suggest engine's static model (weights_gpu + KV, without the overhead term — that is what
/// the samples measure) and sees everything `param_map` captures: the recorded "ot" value
/// subtracts the CPU-offloaded bytes too, so -ot models (e.g. qwen4's per_layer_token_embd)
/// calibrate instead of being dropped as overpredicted. A missing -ngl assumes all layers on
/// GPU — overprediction only, never underprediction.
fn predict_gpu_bytes(info: &GgufInfo, params: &BTreeMap<String, String>) -> Option<f64> {
    let ctx = params.get("c")?.parse::<u64>().ok()? as f64;
    let ncmoe = params
        .get("ncmoe")
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(0);
    let kv_kind = params.get("ctk").map(String::as_str).unwrap_or("f16");
    let kv_bpe = tuner::kv_cache_bytes(kv_kind).ok()?;

    let expert_layer = info.expert_bytes.checked_div(info.block_count).unwrap_or(0);
    let mut layer_gpu = info
        .layer_bytes
        .saturating_sub(ncmoe.saturating_mul(expert_layer));
    match params.get("ngl").map(String::as_str) {
        None | Some("all") => {}
        Some(n) => {
            if let Ok(k) = n.parse::<u64>() {
                if info.block_count > 0 && k < info.block_count {
                    layer_gpu = layer_gpu.saturating_mul(k) / info.block_count;
                }
            }
        }
    }
    let (ot_layer, ot_tail) = match params.get("ot") {
        Some(v) => tuner::ot_cpu_bytes(info, v),
        None => (0, 0),
    };
    let layer_gpu = layer_gpu.saturating_sub(ot_layer);
    let tail_gpu = info.tail_bytes.saturating_sub(ot_tail);
    let kv_per_token = (info.block_count as f64)
        * (info.head_count_kv as f64)
        * ((info.key_length + info.value_length) as f64)
        * kv_bpe;
    Some(layer_gpu as f64 + tail_gpu as f64 + kv_per_token * ctx)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::archive::{Env, EventKind, Measured};
    use std::sync::atomic::{AtomicU64, Ordering};

    fn tmp_cfg(tag: &str) -> (std::path::PathBuf, String) {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "relama-calib-test-{}-{tag}-{n}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let cfgp = dir.join("relama.yaml");
        (dir, cfgp.to_str().unwrap().to_string())
    }

    /// 40 blocks, 8 KV heads × (128+128) dims, f16 → 160 KiB/token;
    /// layers 8000 MiB of which 4000 MiB experts (100 MiB/layer), no tail
    fn info() -> GgufInfo {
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
            expert_count: Some(512),
            tensor_count: 200,
            weight_bytes: 12000 * 1024 * 1024,
            layer_bytes: 8000 * 1024 * 1024,
            tail_bytes: 0,
            expert_bytes: 4000 * 1024 * 1024,
            quant_name: "IQ4_XS".into(),
            tensor_list: Vec::new(),
        }
    }

    fn hw(total: u64) -> Hardware {
        Hardware {
            ram_total_mb: 32768,
            ram_free_mb: 16384,
            phys_cores: 14,
            vram_total_mb: Some(total),
            vram_free_mb: Some(total),
        }
    }

    fn record_load(cfgp: &str, cmd: &str, peak: Option<u64>, decode: Option<f64>) {
        archive::record(
            cfgp,
            EventKind::Load,
            "m",
            cmd,
            Outcome::Ok,
            Measured {
                peak_vram_mib: peak,
                decode_tps: decode,
                ..Default::default()
            },
            Env::default(),
            None,
        );
    }

    /// Cold start: missing archive → every field default, nothing gates, nothing calibrates.
    #[test]
    fn cold_start_is_empty() {
        let (dir, cfgp) = tmp_cfg("cold");
        let calib = calibrate(&cfgp, "m", "/m/x.gguf", &info(), &hw(16384));
        assert_eq!(calib.samples, 0);
        assert!(calib.overhead_mib.is_none());
        assert!(calib.measured_peak_mib.is_none());
        assert!(calib.headroom_mib.is_none());
        assert!(!calib.redline);
        assert!(calib.frontier.is_empty());
        assert!(calib.ran(4096, 0, 0).is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The calibrated term activates exactly at MIN_SAMPLES: mean + spread of the samples.
    #[test]
    fn overhead_calibrates_at_three_samples() {
        let (dir, cfgp) = tmp_cfg("overhead");
        // predicted for -c 4096 -ncmoe 10: layers 8000 − 10×100 experts = 7000 MiB
        // + KV 160 KiB × 4096 = 640 MiB → 7640 MiB
        let cmd = "llama-server -m /m/x.gguf -c 4096 -ncmoe 10";
        record_load(&cfgp, cmd, Some(8140), None); // overhead 500
        record_load(&cfgp, cmd, Some(8120), None); // overhead 480
        let calib = calibrate(&cfgp, "m", "/m/x.gguf", &info(), &hw(16384));
        assert_eq!(calib.samples, 2);
        assert!(calib.overhead_mib.is_none(), "2 samples must not calibrate");
        record_load(&cfgp, cmd, Some(8160), None); // overhead 520
        let calib = calibrate(&cfgp, "m", "/m/x.gguf", &info(), &hw(16384));
        assert_eq!(calib.samples, 3);
        assert_eq!(calib.overhead_mib, Some(500));
        assert_eq!(calib.overhead_spread_mib, Some(20));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Only Ok events of the same model id/path count — Oom and other models are filtered.
    #[test]
    fn only_ok_same_model_samples_count() {
        let (dir, cfgp) = tmp_cfg("filter");
        let cmd = "llama-server -m /m/x.gguf -c 4096 -ncmoe 10";
        archive::record(
            &cfgp,
            EventKind::Load,
            "m",
            cmd,
            Outcome::Oom,
            Measured {
                peak_vram_mib: Some(9000),
                ..Default::default()
            },
            Env::default(),
            None,
        );
        archive::record(
            &cfgp,
            EventKind::Load,
            "other",
            cmd,
            Outcome::Ok,
            Measured {
                peak_vram_mib: Some(8140),
                ..Default::default()
            },
            Env::default(),
            None,
        );
        let calib = calibrate(&cfgp, "m", "/m/x.gguf", &info(), &hw(16384));
        assert_eq!(calib.samples, 0);
        assert!(calib.measured_peak_mib.is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A prediction that overshoots the measurement yields negative overhead → dropped; the
    /// peak still feeds the ledger. (P3: -ot is seen by the prediction now, so overshoot only
    /// comes from noise or knobs the map cannot see.)
    #[test]
    fn negative_overhead_samples_are_dropped() {
        let (dir, cfgp) = tmp_cfg("neg");
        let cmd = "llama-server -m /m/x.gguf -c 4096 -ncmoe 10";
        record_load(&cfgp, cmd, Some(7000), None); // predicted 7640 → overhead −640 → dropped
        record_load(&cfgp, cmd, Some(7000), None);
        let calib = calibrate(&cfgp, "m", "/m/x.gguf", &info(), &hw(16384));
        assert_eq!(calib.samples, 0);
        assert_eq!(calib.measured_peak_mib, Some(7000));
        assert_eq!(calib.headroom_mib, Some(16384 - 7000));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The recorded "ot" value subtracts CPU-offloaded bytes from the prediction (P3): an
    /// -ot model calibrates from real peaks instead of being dropped as overpredicted.
    #[test]
    fn ot_param_subtracts_cpu_offloaded_bytes() {
        let (dir, cfgp) = tmp_cfg("ot");
        let mut info_ot = info();
        // one layer tensor the -ot pattern moves to the CPU (500 MiB)
        info_ot
            .tensor_list
            .push(("blk.0.ffn_gate_exps".into(), 500 * 1024 * 1024));
        let cmd = "llama-server -m /m/x.gguf -c 4096 -ncmoe 10 -ot blk.0.ffn_gate_exps=CPU";
        // predicted 7640 − 500 (ot) = 7140; peak 7640 → overhead 500 → usable sample
        record_load(&cfgp, cmd, Some(7640), None);
        record_load(&cfgp, cmd, Some(7640), None);
        record_load(&cfgp, cmd, Some(7640), None);
        let calib = calibrate(&cfgp, "m", "/m/x.gguf", &info_ot, &hw(16384));
        assert_eq!(calib.samples, 3);
        assert_eq!(calib.overhead_mib, Some(500));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The headroom ledger and the red line: 524 MiB is above the line, 184 MiB is below.
    #[test]
    fn headroom_and_redline() {
        let (dir, cfgp) = tmp_cfg("redline");
        let cmd = "llama-server -m /m/x.gguf -c 4096 -ncmoe 10";
        record_load(&cfgp, cmd, Some(15860), None);
        let calib = calibrate(&cfgp, "m", "/m/x.gguf", &info(), &hw(16384));
        assert_eq!(calib.headroom_mib, Some(524));
        assert!(!calib.redline, "524 MiB is above the 256 MiB red line");
        record_load(&cfgp, cmd, Some(16200), None);
        let calib = calibrate(&cfgp, "m", "/m/x.gguf", &info(), &hw(16384));
        assert_eq!(calib.measured_peak_mib, Some(16200));
        assert_eq!(calib.headroom_mib, Some(184));
        assert!(calib.redline);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The frontier keeps the best decode per ncmoe; the ran-proof dominates on all dimensions.
    #[test]
    fn frontier_and_ran_ledger() {
        let (dir, cfgp) = tmp_cfg("frontier");
        record_load(
            &cfgp,
            "llama-server -m /m/x.gguf -c 131072 -ncmoe 14 -ngl all",
            Some(15860),
            Some(96.6),
        );
        record_load(
            &cfgp,
            "llama-server -m /m/x.gguf -c 131072 -ncmoe 14",
            Some(15852),
            Some(90.0),
        );
        record_load(
            &cfgp,
            "llama-server -m /m/x.gguf -c 65536 -ncmoe 16 -ngl all",
            Some(15286),
            Some(92.7),
        );
        let calib = calibrate(&cfgp, "m", "/m/x.gguf", &info(), &hw(16384));
        assert_eq!(calib.frontier.get(&14), Some(&96.6));
        assert_eq!(calib.frontier.get(&16), Some(&92.7));
        // dominated on every dimension → proof (ran ncmoe 14 ≤ 14 = at least as demanding)
        assert!(calib.ran(131072, 14, u64::MAX).is_some());
        assert!(calib.ran(65536, 14, 0).is_some());
        // a lighter candidate is covered by the heavier ran config (ran ncmoe 14 ≤ 15)
        assert!(calib.ran(131072, 15, u64::MAX).is_some());
        // heavier demand → no proof: ctx over the ran budget, or ncmoe below every ran value
        assert!(calib.ran(131073, 14, u64::MAX).is_none());
        assert!(calib.ran(131072, 13, u64::MAX).is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// kv_quality (P4): best canary consistency among quantized-KV runs of this model,
    /// across ANY outcome; f16 runs and unmeasured events don't count.
    #[test]
    fn kv_quality_from_quantized_events_any_outcome() {
        let (dir, cfgp) = tmp_cfg("kvq");
        // quantized-KV trial, Ok, consistency 0.94
        archive::record(
            &cfgp,
            EventKind::Trial,
            "m",
            "llama-server -m /m/x.gguf -c 4096 -ctk q8_0 -ctv q8_0",
            Outcome::Ok,
            Measured {
                quality_consistency: Some(0.94),
                ..Default::default()
            },
            Env::default(),
            None,
        );
        // quality-drift Fail still carries evidence → counts
        archive::record(
            &cfgp,
            EventKind::Trial,
            "m",
            "llama-server -m /m/x.gguf -c 4096 -ctk q4_0",
            Outcome::Fail,
            Measured {
                quality_consistency: Some(0.55),
                ..Default::default()
            },
            Env::default(),
            Some("quality drift"),
        );
        // f16 KV run with a consistency reading → not quantized, must not count
        archive::record(
            &cfgp,
            EventKind::Trial,
            "m",
            "llama-server -m /m/x.gguf -c 4096",
            Outcome::Ok,
            Measured {
                quality_consistency: Some(0.99),
                ..Default::default()
            },
            Env::default(),
            None,
        );
        // quantized but unmeasured (canary failure / pre-P4) → contributes nothing
        archive::record(
            &cfgp,
            EventKind::Trial,
            "m",
            "llama-server -m /m/x.gguf -c 4096 -ctv q8_0",
            Outcome::Pruned,
            Measured::default(),
            Env::default(),
            None,
        );
        let calib = calibrate(&cfgp, "m", "/m/x.gguf", &info(), &hw(16384));
        assert_eq!(calib.kv_quality, Some(0.94));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// No archive at all → kv_quality stays None (cold start: KV advice reads "unverified").
    #[test]
    fn kv_quality_none_on_cold_start() {
        let (dir, cfgp) = tmp_cfg("kvq-cold");
        let calib = calibrate(&cfgp, "m", "/m/x.gguf", &info(), &hw(16384));
        assert!(calib.kv_quality.is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
