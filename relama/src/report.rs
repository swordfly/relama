//! `relama report` — a self-contained HTML report over a model's measured history.
//!
//! Reads the two data layers that already exist next to the config — the append-only
//! trial archive (relama-archive.jsonl, via [`archive::load_events`]) and the tuner
//! DB (relama-tuner.json `_tune` runs, via [`tuner::load_tune_history`]) — and renders
//! one offline-safe HTML file: conclusions, the per-case comparison table over the
//! sample distribution, interactive charts, and the full detail tables. No CDN and no
//! external requests: the file opens from any disk on a machine with no internet (the
//! tuning box has none).
//!
//! Verdicts follow the 2026-12-19 discipline: a direction counts only when the 95% CIs
//! do not overlap; fewer than 2 ok samples on either side is "unknown", never a verdict.

use std::collections::{BTreeMap, HashMap};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use serde_json::{json, Value};

use crate::{archive, config, tuner};

/// The HTML shell (CSS + JS) with a single `__DATA__` placeholder for the payload
const TEMPLATE: &str = include_str!("report_template.html");

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// One decimal place (decode t/s, prefill t/s, deltas)
fn r1(x: f64) -> f64 {
    (x * 10.0).round() / 10.0
}

/// Two decimal places (CI, quality ratios)
fn r2(x: f64) -> f64 {
    (x * 100.0).round() / 100.0
}

/// One parameter-combo group: every archive event sharing a fingerprint hash
struct Group {
    hash: String,
    params: BTreeMap<String, String>,
    label: String,
    /// first-seen order → palette slot; color follows the entity, never its rank
    slot: usize,
    is_current: bool,
    n_events: usize,
    n_ok: usize,
    decode: Option<f64>,
    ci: f64,
    n_decode: usize,
    prefill: Option<f64>,
    peak: Option<u64>,
    idle: Option<u64>,
    quality: Option<f64>,
    dates: Vec<String>,
    per_case: Vec<CaseAgg>,
}

/// One scored case aggregated across a group's events: n-weighted mean, sd pooled
/// within-event (cycles don't double-count their spread), CI = 1.96·sd/√n
struct CaseAgg {
    name: String,
    weight: f64,
    decode: f64,
    sd: f64,
    n: usize,
    prefill: Option<f64>,
}

fn case_ci(sd: f64, n: usize) -> f64 {
    if n >= 2 {
        1.96 * sd / (n as f64).sqrt()
    } else {
        0.0
    }
}

/// Mean and 95% CI of a list of values (same formula as `relama history`)
fn mean_ci(vals: &[f64]) -> (f64, f64) {
    if vals.is_empty() {
        return (0.0, 0.0);
    }
    let n = vals.len() as f64;
    let mean = vals.iter().sum::<f64>() / n;
    let ci = if vals.len() >= 2 {
        let var = vals.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0);
        1.96 * var.sqrt() / n.sqrt()
    } else {
        0.0
    };
    (mean, ci)
}

/// Readable combo label: the canonical param map, else a hash prefix
fn params_label(params: &BTreeMap<String, String>, hash: &str) -> String {
    if params.is_empty() {
        return hash.chars().take(8).collect();
    }
    params
        .iter()
        .map(|(k, v)| format!("{k}={v}"))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Aggregate a group's per-case entries: first-seen case order, n-weighted mean,
/// pooled within-event sd (falls back to the between-event sd of the entry means
/// when no entry carries within-event variance — all single-rep — instead of a
/// degenerate zero), n-weighted prefill (cases without prefill are excluded)
fn aggregate_cases(cases: &[archive::CaseMeasured]) -> Vec<CaseAgg> {
    let mut names: Vec<String> = Vec::new();
    let mut sum_nd: BTreeMap<String, f64> = BTreeMap::new();
    let mut sum_n: BTreeMap<String, usize> = BTreeMap::new();
    let mut sum_ss: BTreeMap<String, f64> = BTreeMap::new();
    let mut entry_vals: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    let mut weights: BTreeMap<String, f64> = BTreeMap::new();
    let mut pre_num: BTreeMap<String, f64> = BTreeMap::new();
    let mut pre_den: BTreeMap<String, usize> = BTreeMap::new();
    for c in cases {
        if !names.contains(&c.name) {
            names.push(c.name.clone());
        }
        let n = c.decode_n.max(1);
        *sum_nd.entry(c.name.clone()).or_insert(0.0) += n as f64 * c.decode_tps;
        *sum_n.entry(c.name.clone()).or_insert(0) += n;
        entry_vals
            .entry(c.name.clone())
            .or_default()
            .push(c.decode_tps);
        if c.decode_n >= 2 {
            *sum_ss.entry(c.name.clone()).or_insert(0.0) +=
                (c.decode_n as f64 - 1.0) * c.decode_sd * c.decode_sd;
        }
        if c.weight > 0.0 {
            weights.entry(c.name.clone()).or_insert(c.weight);
        }
        if let Some(p) = c.prefill_tps {
            if p > 0.0 {
                *pre_num.entry(c.name.clone()).or_insert(0.0) += n as f64 * p;
                *pre_den.entry(c.name.clone()).or_insert(0) += n;
            }
        }
    }
    names
        .into_iter()
        .map(|name| {
            let n = sum_n.get(&name).copied().unwrap_or(0);
            let decode = sum_nd.get(&name).copied().unwrap_or(0.0) / n.max(1) as f64;
            let ss = sum_ss.get(&name).copied().unwrap_or(0.0);
            let sd = if n >= 2 && ss > 0.0 {
                (ss / (n as f64 - 1.0)).sqrt()
            } else if let Some(vals) = entry_vals.get(&name).filter(|v| v.len() >= 2) {
                // every entry is single-rep (or its reps are identical): no
                // within-event variance exists, so use the between-entry spread of
                // the entry means — the same event-level discipline as the group
                // CI, instead of a degenerate zero that would fake confidence.
                let m = vals.iter().sum::<f64>() / vals.len() as f64;
                let var =
                    vals.iter().map(|v| (v - m).powi(2)).sum::<f64>() / (vals.len() as f64 - 1.0);
                var.sqrt()
            } else {
                0.0
            };
            let prefill = match (pre_num.get(&name), pre_den.get(&name)) {
                (Some(num), Some(den)) if *den > 0 => Some(num / *den as f64),
                _ => None,
            };
            let weight = weights.get(&name).copied().unwrap_or(0.0);
            CaseAgg {
                name,
                weight,
                decode,
                sd,
                n,
                prefill,
            }
        })
        .collect()
}

/// Group trial events by fingerprint hash in first-seen order, with pooled stats.
/// Ok events contribute measurements; every event counts toward n_events.
fn build_groups(events: &[archive::ArchiveEvent]) -> Vec<Group> {
    let mut groups: Vec<Group> = Vec::new();
    let mut by_hash: HashMap<&str, usize> = HashMap::new();
    // per-group accumulators, indexed like `groups`
    let mut decodes: Vec<Vec<f64>> = Vec::new();
    let mut prefills: Vec<Vec<f64>> = Vec::new();
    let mut peaks: Vec<Vec<u64>> = Vec::new();
    let mut idles: Vec<Vec<u64>> = Vec::new();
    let mut quals: Vec<Vec<f64>> = Vec::new();
    let mut case_acc: Vec<Vec<archive::CaseMeasured>> = Vec::new();
    for e in events {
        if e.kind != archive::EventKind::Trial {
            continue;
        }
        let idx = match by_hash.get(e.hash.as_str()) {
            Some(i) => *i,
            None => {
                by_hash.insert(e.hash.as_str(), groups.len());
                groups.push(Group {
                    hash: e.hash.clone(),
                    params: e.params.clone(),
                    label: params_label(&e.params, &e.hash),
                    slot: groups.len(),
                    is_current: false,
                    n_events: 0,
                    n_ok: 0,
                    decode: None,
                    ci: 0.0,
                    n_decode: 0,
                    prefill: None,
                    peak: None,
                    idle: None,
                    quality: None,
                    dates: Vec::new(),
                    per_case: Vec::new(),
                });
                decodes.push(Vec::new());
                prefills.push(Vec::new());
                peaks.push(Vec::new());
                idles.push(Vec::new());
                quals.push(Vec::new());
                case_acc.push(Vec::new());
                groups.len() - 1
            }
        };
        let g = &mut groups[idx];
        g.n_events += 1;
        if e.outcome != archive::Outcome::Ok {
            continue;
        }
        g.n_ok += 1;
        if let Some(d) = e.measured.decode_tps {
            decodes[idx].push(d);
        }
        if let Some(p) = e.measured.prefill_tps {
            prefills[idx].push(p);
        }
        if let Some(pk) = e.measured.peak_vram_mib {
            peaks[idx].push(pk);
        }
        if let Some(id) = e.measured.idle_vram_mib {
            idles[idx].push(id);
        }
        if let Some(q) = e.measured.quality_consistency {
            quals[idx].push(q);
        }
        case_acc[idx].extend(e.measured.per_case.iter().cloned());
        if e.at > 0 {
            let date = crate::slog::utc_date(e.at);
            if !g.dates.contains(&date) {
                g.dates.push(date);
            }
        }
    }
    for (i, g) in groups.iter_mut().enumerate() {
        if !decodes[i].is_empty() {
            let (mean, ci) = mean_ci(&decodes[i]);
            g.decode = Some(mean);
            g.ci = ci;
            g.n_decode = decodes[i].len();
        }
        if !prefills[i].is_empty() {
            g.prefill = Some(prefills[i].iter().sum::<f64>() / prefills[i].len() as f64);
        }
        if !peaks[i].is_empty() {
            g.peak = Some(peaks[i].iter().sum::<u64>() / peaks[i].len() as u64);
        }
        if !idles[i].is_empty() {
            g.idle = Some(idles[i].iter().sum::<u64>() / idles[i].len() as u64);
        }
        if !quals[i].is_empty() {
            g.quality = Some(quals[i].iter().sum::<f64>() / quals[i].len() as f64);
        }
        g.dates.sort();
        g.per_case = aggregate_cases(&case_acc[i]);
    }
    groups
}

/// Does a group's param map agree with the current config's param map? Every key
/// present in both must carry the same value, and at least one key must be shared.
/// (Trial cmds carry the same knob set as the serving cmd in practice; the overlap
/// rule keeps a reduced trial map matching the fuller config map.)
fn params_match(group: &BTreeMap<String, String>, cur: &BTreeMap<String, String>) -> bool {
    let mut shared = 0;
    for (k, v) in group {
        if let Some(cv) = cur.get(k) {
            if cv != v {
                return false;
            }
            shared += 1;
        }
    }
    shared > 0
}

/// Baseline = the group matching the current config; fallback = the group with the
/// most events (first-seen order breaks ties).
fn pick_baseline(groups: &[Group], cur: Option<&BTreeMap<String, String>>) -> Option<usize> {
    if let Some(c) = cur {
        if let Some(i) = groups.iter().position(|g| params_match(&g.params, c)) {
            return Some(i);
        }
    }
    let mut best: Option<usize> = None;
    for (i, g) in groups.iter().enumerate() {
        if best.is_none() || g.n_events > groups[best.unwrap()].n_events {
            best = Some(i);
        }
    }
    best
}

/// Best = highest pooled decode mean among groups with at least one ok measurement.
fn pick_best(groups: &[Group]) -> Option<usize> {
    let mut best: Option<usize> = None;
    for (i, g) in groups.iter().enumerate() {
        if g.decode.is_none() {
            continue;
        }
        if best.is_none() || g.decode.unwrap() > groups[best.unwrap()].decode.unwrap() {
            best = Some(i);
        }
    }
    best
}

fn pick_runner_up(groups: &[Group], exclude: usize) -> Option<usize> {
    let mut best: Option<usize> = None;
    for (i, g) in groups.iter().enumerate() {
        if i == exclude || g.decode.is_none() {
            continue;
        }
        if best.is_none() || g.decode.unwrap() > groups[best.unwrap()].decode.unwrap() {
            best = Some(i);
        }
    }
    best
}

/// CI-overlap verdict from `base`'s perspective on `best`: "win" | "loss" | "tie" |
/// "unknown" (n < 2 on either side).
fn overlap_verdict(bm: f64, bc: f64, bn: usize, dm: f64, dc: f64, dn: usize) -> &'static str {
    if bn < 2 || dn < 2 {
        return "unknown";
    }
    if dm - dc > bm + bc {
        "win"
    } else if dm + dc < bm - bc {
        "loss"
    } else {
        "tie"
    }
}

fn case_json(c: &CaseAgg) -> Value {
    json!({
        "decode": r1(c.decode),
        "ci": r2(case_ci(c.sd, c.n)),
        "n": c.n,
        "prefill": c.prefill.map(r1),
    })
}

fn group_net(g: &Group) -> Option<u64> {
    g.peak.zip(g.idle).map(|(p, i)| p.saturating_sub(i))
}

fn side_json(g: &Group) -> Value {
    json!({
        "label": g.label,
        "slot": g.slot,
        "is_current": g.is_current,
        "decode": g.decode.map(r1),
        "ci": r2(g.ci),
        "n": g.n_decode,
        "net": group_net(g),
    })
}

/// The base-vs-best comparison block, including the per-case table data.
/// `is_runner_up` marks that the current config IS the archive best, so the
/// compared "best" side is actually the runner-up.
fn build_compare(groups: &[Group], base_i: usize, best_i: usize, is_runner_up: bool) -> Value {
    let base = &groups[base_i];
    let best = &groups[best_i];
    let verdict = match (base.decode, best.decode) {
        (Some(bm), Some(dm)) => {
            overlap_verdict(bm, base.ci, base.n_decode, dm, best.ci, best.n_decode)
        }
        _ => "unknown",
    };
    let mut cases = Vec::new();
    for c in &base.per_case {
        let other = best.per_case.iter().find(|o| o.name == c.name);
        let (delta_pct, cv) = match other {
            Some(o) => {
                let v = overlap_verdict(
                    c.decode,
                    case_ci(c.sd, c.n),
                    c.n,
                    o.decode,
                    case_ci(o.sd, o.n),
                    o.n,
                );
                let d = if c.decode > 0.0 {
                    (o.decode - c.decode) / c.decode * 100.0
                } else {
                    0.0
                };
                (Some(r1(d)), v)
            }
            None => (None, "missing"),
        };
        cases.push(json!({
            "name": c.name,
            "weight": c.weight,
            "base": case_json(c),
            "best": other.map(case_json),
            "delta_pct": delta_pct,
            "verdict": cv,
        }));
    }
    json!({
        "base": side_json(base),
        "best": side_json(best),
        "best_is_runner_up": is_runner_up,
        "verdict": verdict,
        "cases": cases,
    })
}

fn val_str(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

/// Trim each tuner-DB run to what the report shows (no trials[] dump — the events
/// table carries per-trial detail from the archive)
fn runs_json(runs: &[Value]) -> Vec<Value> {
    runs.iter()
        .rev()
        .take(10)
        .map(|r| {
            let best = r.get("best");
            let base_label = r
                .get("base_cmd")
                .and_then(|c| c.as_str())
                .map(|c| params_label(&archive::param_map(c), ""));
            let best_label = best
                .and_then(|b| b.get("params"))
                .and_then(|p| p.as_object())
                .map(|obj| {
                    obj.iter()
                        .map(|(k, v)| format!("{k}={}", val_str(v)))
                        .collect::<Vec<_>>()
                        .join(" ")
                });
            let at = r.get("at").and_then(|a| a.as_u64());
            json!({
                "date": at.filter(|&t| t > 0).map(crate::slog::utc_date),
                "profile": r.get("profile"),
                "base_label": base_label,
                "base_decode": r.get("base_decode_tps"),
                "best_label": best_label,
                "best_decode": best.and_then(|b| b.get("decode_tps")),
                "best_ci": best.and_then(|b| b.get("decode_ci95")),
                "net_mem": best.and_then(|b| b.get("net_mem_mb")),
                "n_trials": r.get("trials").and_then(|t| t.as_array()).map(|a| a.len()),
            })
        })
        .collect()
}

/// Build the full payload; pure over (events, runs, current params)
fn build_payload(
    model: &str,
    config_path: &str,
    events: &[archive::ArchiveEvent],
    runs: &[Value],
    current: Option<&BTreeMap<String, String>>,
) -> Value {
    let mut groups = build_groups(events);
    if let Some(c) = current {
        for g in &mut groups {
            g.is_current = params_match(&g.params, c);
        }
    }
    let base_i = pick_baseline(&groups, current);
    let mut best_i = pick_best(&groups);
    // when the current config IS the archive best, compare it against the runner-up
    let best_is_runner_up = match (base_i, best_i) {
        (Some(b), Some(x)) if b == x => {
            best_i = pick_runner_up(&groups, b);
            true
        }
        _ => false,
    };
    let compare = match (base_i, best_i) {
        (Some(b), Some(x)) if b != x => Some(build_compare(&groups, b, x, best_is_runner_up)),
        _ => None,
    };
    let slot_by_hash: HashMap<&str, usize> =
        groups.iter().map(|g| (g.hash.as_str(), g.slot)).collect();

    let dates: Vec<String> = events
        .iter()
        .filter(|e| e.at > 0)
        .map(|e| crate::slog::utc_date(e.at))
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect();
    let gpu_total = events.iter().find_map(|e| e.env.gpu_total_mib);
    let model_path = events
        .first()
        .map(|e| e.model_path.clone())
        .unwrap_or_default();

    json!({
        "meta": {
            "model": model,
            "model_path": model_path,
            "config": config_path,
            "generated": crate::slog::utc_date(now_unix()),
            "gpu_total_mib": gpu_total,
            "n_events": events.len(),
            "n_ok": events.iter().filter(|e| e.outcome == archive::Outcome::Ok).count(),
            "n_groups": groups.len(),
            "n_runs": runs.len(),
            "has_timestamps": events.iter().any(|e| e.at > 0),
        },
        "groups": groups
            .iter()
            .map(|g| {
                let mut gj = json!({
                    "label": g.label,
                    "slot": g.slot,
                    "is_current": g.is_current,
                    "n_events": g.n_events,
                    "n_ok": g.n_ok,
                    "decode": g.decode.map(r1),
                    "ci": r2(g.ci),
                    "n": g.n_decode,
                    "prefill": g.prefill.map(r1),
                    "peak": g.peak,
                    "idle": g.idle,
                    "net": group_net(g),
                    "quality": g.quality.map(r2),
                    "dates": g.dates,
                    "per_case": g.per_case.iter().map(case_json).collect::<Vec<_>>(),
                });
                if let Some(c) = compare.as_ref() {
                    let side =
                        c["base"]["label"] == gj["label"] || c["best"]["label"] == gj["label"];
                    gj["in_compare"] = json!(side);
                }
                gj
            })
            .collect::<Vec<_>>(),
        "compare": compare,
        "events": events.iter().enumerate().map(|(i, e)| json!({
            "idx": i + 1,
            "at": e.at,
            "date": if e.at > 0 { Value::String(crate::slog::utc_date(e.at)) } else { Value::Null },
            "label": params_label(&e.params, &e.hash),
            "slot": slot_by_hash.get(e.hash.as_str()).copied().unwrap_or(0),
            "outcome": e.outcome,
            "decode": e.measured.decode_tps.map(r1),
            "prefill": e.measured.prefill_tps.map(r1),
            "load_secs": e.measured.load_secs.map(r1),
            "peak": e.measured.peak_vram_mib,
            "idle": e.measured.idle_vram_mib,
            "note": e.note,
        })).collect::<Vec<_>>(),
        "runs": runs_json(runs),
        "dates": dates,
    })
}

/// `relama report <model> [--out PATH]`: render the HTML report, print a console
/// summary. An empty archive is not an error — the report renders empty states.
pub fn run_report(config_path: &str, model: &str, out: &str) -> Result<()> {
    let events: Vec<archive::ArchiveEvent> = archive::load_events(config_path)
        .into_iter()
        .filter(|e| e.model == model && e.kind == archive::EventKind::Trial)
        .collect();
    let runs = tuner::load_tune_history(config_path, model);
    let current = config::Config::load(config_path)
        .ok()
        .and_then(|c| c.models.get(model).map(|m| archive::param_map(&m.cmd)));

    let payload = build_payload(model, config_path, &events, &runs, current.as_ref());
    // Escape "</" so no payload string can close the <script type="application/json"> block
    let data = serde_json::to_string(&payload)
        .context("failed to serialize report payload")?
        .replace("</", "<\\/");
    let html = TEMPLATE.replace("__DATA__", &data);
    std::fs::write(out, html).with_context(|| format!("failed to write report: {out}"))?;

    let meta = &payload["meta"];
    println!(
        "report: {} trial events, {} param groups, {} tune runs",
        meta["n_events"], meta["n_groups"], meta["n_runs"]
    );
    if events.is_empty() {
        println!("no trial events for '{model}' in the archive — the report renders empty states.");
    }
    if let Some(c) = payload["compare"].as_object() {
        let delta = match (c["base"]["decode"].as_f64(), c["best"]["decode"].as_f64()) {
            (Some(b), Some(d)) if b > 0.0 => format!("{:+.1}%", (d - b) / b * 100.0),
            _ => String::new(),
        };
        let best_word = if c["best_is_runner_up"].as_bool() == Some(true) {
            "runner-up"
        } else {
            "best"
        };
        println!(
            "baseline {} vs {} {} → decode {}/{} t/s {delta} [{}]",
            c["base"]["label"],
            best_word,
            c["best"]["label"],
            c["base"]["decode"],
            c["best"]["decode"],
            c["verdict"],
        );
    }
    println!("written: {out}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use archive::{CaseMeasured, Env, EventKind, Measured, Outcome};

    fn ev(
        hash: &str,
        params: &[(&str, &str)],
        decode: Option<f64>,
        outcome: Outcome,
        at: u64,
        cases: &[(&str, f64, f64, usize)],
    ) -> archive::ArchiveEvent {
        archive::ArchiveEvent {
            v: 1,
            kind: EventKind::Trial,
            at,
            model: "m".into(),
            model_path: "/tmp/f.gguf".into(),
            hash: hash.into(),
            params: params
                .iter()
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .collect(),
            measured: Measured {
                decode_tps: decode,
                per_case: cases
                    .iter()
                    .map(|(n, d, sd, cnt)| CaseMeasured {
                        name: (*n).to_string(),
                        weight: 1.0,
                        decode_tps: *d,
                        decode_sd: *sd,
                        decode_n: *cnt,
                        prefill_tps: None,
                    })
                    .collect(),
                ..Default::default()
            },
            outcome,
            note: None,
            env: Env {
                gpu_total_mib: Some(16376),
                ..Default::default()
            },
        }
    }

    #[test]
    fn params_match_requires_shared_key_and_equal_values() {
        let cur: BTreeMap<String, String> = [
            ("ncmoe".to_string(), "14".to_string()),
            ("ub".to_string(), "1024".to_string()),
        ]
        .into_iter()
        .collect();
        let same: BTreeMap<String, String> = [("ncmoe".to_string(), "14".to_string())]
            .into_iter()
            .collect();
        assert!(params_match(&same, &cur));
        let diff: BTreeMap<String, String> = [("ncmoe".to_string(), "16".to_string())]
            .into_iter()
            .collect();
        assert!(!params_match(&diff, &cur));
        let disjoint: BTreeMap<String, String> =
            [("fa".to_string(), "1".to_string())].into_iter().collect();
        assert!(!params_match(&disjoint, &cur));
        let conflict: BTreeMap<String, String> = [
            ("ncmoe".to_string(), "14".to_string()),
            ("ub".to_string(), "512".to_string()),
        ]
        .into_iter()
        .collect();
        assert!(!params_match(&conflict, &cur));
    }

    #[test]
    fn aggregate_cases_pools_weighted_means_and_sds() {
        let cases = vec![
            CaseMeasured {
                name: "a".into(),
                weight: 2.0,
                decode_tps: 100.0,
                decode_sd: 4.0,
                decode_n: 4,
                prefill_tps: Some(500.0),
            },
            CaseMeasured {
                name: "b".into(),
                weight: 1.0,
                decode_tps: 80.0,
                decode_sd: 2.0,
                decode_n: 2,
                prefill_tps: None,
            },
            CaseMeasured {
                name: "a".into(),
                weight: 2.0,
                decode_tps: 110.0,
                decode_sd: 6.0,
                decode_n: 6,
                prefill_tps: Some(510.0),
            },
        ];
        let agg = aggregate_cases(&cases);
        assert_eq!(agg.len(), 2);
        assert_eq!(agg[0].name, "a");
        // n-weighted: (4*100 + 6*110) / 10 = 106
        assert!((agg[0].decode - 106.0).abs() < 1e-9);
        // pooled within-event sd: sqrt((3*16 + 5*36) / 9) = sqrt(228/9)
        assert!((agg[0].sd - (228.0f64 / 9.0).sqrt()).abs() < 1e-9);
        assert_eq!(agg[0].n, 10);
        assert_eq!(agg[0].weight, 2.0);
        assert!((agg[0].prefill.unwrap() - (4.0 * 500.0 + 6.0 * 510.0) / 10.0).abs() < 1e-9);
        assert_eq!(agg[1].name, "b");
        assert_eq!(agg[1].n, 2);
        assert!(agg[1].prefill.is_none());
    }

    #[test]
    fn aggregate_cases_falls_back_to_between_event_sd() {
        // all entries single-rep: within-event variance is unavailable, so the
        // case sd falls back to the between-entry spread of the entry means
        let cases = vec![
            CaseMeasured {
                name: "x".into(),
                weight: 1.0,
                decode_tps: 90.0,
                decode_sd: 0.0,
                decode_n: 1,
                prefill_tps: None,
            },
            CaseMeasured {
                name: "x".into(),
                weight: 1.0,
                decode_tps: 100.0,
                decode_sd: 0.0,
                decode_n: 1,
                prefill_tps: None,
            },
            CaseMeasured {
                name: "x".into(),
                weight: 1.0,
                decode_tps: 110.0,
                decode_sd: 0.0,
                decode_n: 1,
                prefill_tps: None,
            },
        ];
        let agg = aggregate_cases(&cases);
        assert_eq!(agg.len(), 1);
        assert!((agg[0].decode - 100.0).abs() < 1e-9);
        assert_eq!(agg[0].n, 3);
        // sqrt(((90-100)^2 + (100-100)^2 + (110-100)^2) / 2) = 10
        assert!((agg[0].sd - 10.0).abs() < 1e-9);
    }

    #[test]
    fn overlap_verdict_directions() {
        // non-overlapping CIs: best (4th..6th args) below base → loss, above → win
        assert_eq!(overlap_verdict(100.0, 2.0, 5, 90.0, 2.0, 5), "loss");
        assert_eq!(overlap_verdict(100.0, 2.0, 5, 110.0, 2.0, 5), "win");
        // overlapping CIs
        assert_eq!(overlap_verdict(100.0, 3.0, 5, 102.0, 3.0, 5), "tie");
        // single samples are never a verdict
        assert_eq!(overlap_verdict(100.0, 0.0, 1, 110.0, 0.0, 1), "unknown");
        assert_eq!(overlap_verdict(100.0, 2.0, 5, 110.0, 0.0, 1), "unknown");
    }

    #[test]
    fn group_picks_and_first_seen_slots() {
        let events = vec![
            ev("h16", &[("ncmoe", "16")], Some(94.0), Outcome::Ok, 0, &[]),
            ev("h15", &[("ncmoe", "15")], Some(92.0), Outcome::Ok, 0, &[]),
            ev("h16", &[("ncmoe", "16")], Some(95.0), Outcome::Ok, 0, &[]),
            ev("h14", &[("ncmoe", "14")], None, Outcome::Oom, 0, &[]),
        ];
        let groups = build_groups(&events);
        assert_eq!(groups.len(), 3);
        assert_eq!(groups[0].label, "ncmoe=16");
        assert_eq!(groups[0].slot, 0);
        assert_eq!(groups[0].n_events, 2);
        assert_eq!(groups[0].n_ok, 2);
        assert!((groups[0].decode.unwrap() - 94.5).abs() < 1e-9);
        assert_eq!(groups[2].label, "ncmoe=14");
        assert_eq!(groups[2].decode, None);
        assert_eq!(pick_best(&groups), Some(0));
        // no current config → fallback = most events (h16 has 2)
        assert_eq!(pick_baseline(&groups, None), Some(0));
        // current = 16 → baseline is the 16 group; best == baseline → runner-up
        let cur: BTreeMap<String, String> = [("ncmoe".to_string(), "16".to_string())]
            .into_iter()
            .collect();
        assert_eq!(pick_baseline(&groups, Some(&cur)), Some(0));
        assert_eq!(pick_runner_up(&groups, 0), Some(1));
        assert_eq!(pick_runner_up(&groups, 1), Some(0));
    }

    #[test]
    fn payload_marks_current_and_compares_base_vs_best() {
        let events = vec![
            ev(
                "h14",
                &[("ncmoe", "14")],
                Some(92.0),
                Outcome::Ok,
                1735000000,
                &[],
            ),
            ev(
                "h16",
                &[("ncmoe", "16")],
                Some(95.0),
                Outcome::Ok,
                1735000000,
                &[],
            ),
        ];
        let cur: BTreeMap<String, String> = [("ncmoe".to_string(), "14".to_string())]
            .into_iter()
            .collect();
        let p = build_payload("m", "cfg.yaml", &events, &[], Some(&cur));
        assert_eq!(p["meta"]["n_groups"], 2);
        assert_eq!(p["meta"]["has_timestamps"], json!(true));
        let compare = p["compare"].as_object().expect("compare present");
        assert_eq!(compare["base"]["label"], json!("ncmoe=14"));
        assert_eq!(compare["best"]["label"], json!("ncmoe=16"));
        assert_eq!(compare["best_is_runner_up"], json!(false));
        // n=1 per side → never a verdict
        assert_eq!(compare["verdict"], json!("unknown"));
        assert_eq!(p["groups"][0]["label"], json!("ncmoe=14"));
        assert_eq!(p["groups"][0]["is_current"], json!(true));
    }

    #[test]
    fn report_writes_html_end_to_end() {
        let dir = std::env::temp_dir().join(format!("relama-report-e2e-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let cfg = dir.join("relama.yaml").to_string_lossy().into_owned();
        let out = dir.join("report.html").to_string_lossy().into_owned();
        // empty archive: not an error, renders empty states
        run_report(&cfg, "qwen4", &out).unwrap();
        let html = std::fs::read_to_string(&out).unwrap();
        assert!(html.contains("\"events\":[]"));
        // record two trials via the real archive writer (real fingerprints, param maps)
        let measured = Measured {
            decode_tps: Some(90.0),
            ..Default::default()
        };
        let better = Measured {
            decode_tps: Some(95.0),
            ..Default::default()
        };
        archive::record(
            &cfg,
            EventKind::Trial,
            "qwen4",
            "llama-server -m /tmp/f.gguf -ncmoe 14",
            Outcome::Ok,
            measured,
            Env {
                gpu_total_mib: Some(16376),
                ..Default::default()
            },
            None,
        );
        archive::record(
            &cfg,
            EventKind::Trial,
            "qwen4",
            "llama-server -m /tmp/f.gguf -ncmoe 16",
            Outcome::Ok,
            better,
            Env {
                gpu_total_mib: Some(16376),
                ..Default::default()
            },
            None,
        );
        run_report(&cfg, "qwen4", &out).unwrap();
        let html = std::fs::read_to_string(&out).unwrap();
        assert!(!html.contains("__DATA__"));
        assert!(html.contains("ncmoe=14"));
        assert!(html.contains("ncmoe=16"));
        assert!(html.contains("\"n_groups\":2"));
        std::fs::remove_dir_all(&dir).ok();
    }
}
