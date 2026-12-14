//! `relama tune`: automatic startup-parameter search loop.
//!
//! tuner.rs's static estimate only answers "what fits"; which parameters are
//! actually fastest has to be measured. This module is the search loop: each
//! round fully restarts llama-server on a temporary port with candidate
//! parameters, runs the same fixed probe suite (nonce prefix defeats
//! prefix-cache reuse), scores by ratio against the baseline (current cmd
//! as-is), prunes bad candidates early, records the winner in the
//! relama-tuner.json measurement store, and on `--apply` writes it back to
//! relama.yaml (takes effect via hot reload).
//!
//! Scoring basis (comparable across tools):
//!   score = 0.6 × decode speed/baseline + 0.4 × prefill speed/baseline, baseline = 1.0
//!   decode = mean decode speed of the scored probes (short-512/short-1024/long-32k)
//!   prefill = prefill speed of the long-32k probe
//!
//! Search algorithm: random search + early stop (ASHA-style). The first
//! FULL_WARMUP_TRIALS rounds run the full probe suite to establish a trusted
//! best; later candidates first run a "quick probe" (warm-up + short-512, one
//! rep) and are dropped outright when the decode ratio falls below
//! PRUNE_RATIO, saving the long-context probe time.
//!
//! Failure handling: load timeout / early process exit / probe error → the
//! candidate scores 0.01 and the search continues; when nvidia-smi is
//! available, peak VRAM during the probes is sampled in the background: a
//! peak within 256 MiB of the card limit is "at the wall" and eliminated
//! (an OOM exits the process early, which counts as a loss naturally).
//!
//! Baseline calibration (2026-12-09 lesson: warm-up and first-load effects
//! understated the baseline by ~40%):
//! ① Run the baseline twice in a row: discard the first (warm-up), score the second;
//! ② Force-insert a control round of the baseline parameters at the midpoint; its
//!    measured score is the environment drift factor, and every later score is
//!    divided by it for normalization.
//!
//! Measurement archive (P1 data layer): every round — warm-up, baseline, and each
//! search trial — appends one event to relama-archive.jsonl (see [`crate::archive`]),
//! recording the parameters that actually ran plus their measurements. Pure
//! recording; no search behavior depends on it yet.

use std::collections::{BTreeSet, HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{anyhow, bail, Context, Result};
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::{Child, Command};

use crate::archive;
use crate::config::{parse_cmd, Config, ServerPeek};
use crate::tuner;

/// Subcommand arguments (parsed from clap in main.rs and passed in)
pub struct TuneArgs {
    pub model: String,
    pub trials: usize,
    pub reps: usize,
    /// --tune flag=value-list / flag=lo..hi[:step]; flag is the canonical name or the original token from cmd
    pub knobs: Vec<String>,
    pub apply: bool,
    pub port_start: u16,
    pub force: bool,
}

const W_DECODE: f64 = 0.6;
const W_PREFILL: f64 = 0.4;
/// Quick-probe pruning line: decode ratio below this → dropped outright (after the baseline is set)
const PRUNE_RATIO: f64 = 0.85;
/// No pruning for the first N rounds; full probes establish a trustworthy best
const FULL_WARMUP_TRIALS: usize = 3;
/// Score for failed candidates (below any feasible result; a deliberately losing score)
const BAD_SCORE: f64 = 0.01;
/// Cooldown between rounds (counteracts thermal throttling)
const COOLDOWN: Duration = Duration::from_secs(5);
/// Gap between the two baseline runs (the first is discarded as warm-up)
const BASE_WARMUP_GAP: Duration = Duration::from_secs(15);
/// VRAM guard: peak within this many MiB of the card limit → "at the wall", eliminated
const VRAM_WALL_MARGIN_MIB: u64 = 256;
/// Line count of the log ring buffer (its tail is printed on failure to aid diagnosis)
const LOG_TAIL_CAP: usize = 200;

// ───────────────────────── Fixed probes ─────────────────────────

const CODE_PROMPT: &str =
    "Write a Python function `merge_intervals(list[list[int]]) -> list[list[int]]` \
that sorts and merges overlapping intervals, with type hints and 3 pytest cases. Return code only.";

/// Long-context probe prompt: the nonce goes first; llama.cpp only reuses the
/// longest common prefix, so changing the head guarantees a full prefill every time.
fn long_prompt() -> String {
    let nonce: u64 = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.subsec_nanos() as u64)
        .unwrap_or(0)
        ^ std::process::id() as u64;
    let mut s = format!("[probe-nonce {nonce:x}] The log below is unrelated to the question; context padding only.\n\n");
    for i in 0..1200 {
        s.push_str(&format!(
            "Record {i}: the workstation scheduler moved job {i} to node {} \
after retry {} with latency {} ms and status pending.\n",
            i % 7,
            i % 3,
            i % 97
        ));
    }
    s.push_str(CODE_PROMPT);
    s
}

/// Probe cases: (name, prompt, max_tokens, scored)
fn probe_cases() -> Vec<(String, String, u32, bool)> {
    vec![
        ("warmup".to_string(), CODE_PROMPT.to_string(), 64, false),
        ("short-512".to_string(), CODE_PROMPT.to_string(), 512, true),
        (
            "short-1024".to_string(),
            CODE_PROMPT.to_string(),
            1024,
            true,
        ),
        ("long-32k".to_string(), long_prompt(), 256, true),
    ]
}

#[derive(Debug, Clone, Copy)]
struct ProbeRow {
    decode: Option<f64>,
    prefill: Option<f64>,
}

/// Aggregated result of one probe round
struct Suite {
    decode: f64,
    prefill: f64,
}

impl Suite {
    fn score(&self, base: &Suite) -> f64 {
        let dr = self.decode / base.decode;
        let pr = if base.prefill > 0.0 {
            self.prefill / base.prefill
        } else {
            1.0
        };
        W_DECODE * dr + W_PREFILL * pr
    }
}

// ───────────────────────── /metrics and a single probe ─────────────────────────

fn parse_metrics(text: &str) -> HashMap<String, f64> {
    let re = regex::Regex::new(r"(llamacpp:[A-Za-z0-9_:]+)(?:\{[^}]*\})?\s+([0-9.eE+-]+)").unwrap();
    let mut out = HashMap::new();
    for line in text.lines() {
        if let Some(c) = re.captures(line) {
            if let Ok(v) = c[2].parse::<f64>() {
                out.insert(c[1].to_string(), v);
            }
        }
    }
    out
}

async fn get_metrics(http: &reqwest::Client, base: &str) -> Result<HashMap<String, f64>> {
    let text = http
        .get(format!("{base}/metrics"))
        .timeout(Duration::from_secs(10))
        .send()
        .await
        .context("failed to read /metrics")?
        .text()
        .await?;
    Ok(parse_metrics(&text))
}

/// Run one generation and derive decode/prefill speed from the /metrics deltas
async fn probe(
    http: &reqwest::Client,
    base: &str,
    prompt: &str,
    max_tokens: u32,
    timeout_secs: u64,
) -> Result<ProbeRow> {
    let before = get_metrics(http, base).await.unwrap_or_default();
    let payload = serde_json::json!({
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "top_p": 0.8,
        "top_k": 20,
        "min_p": 0.0,
        "stream": false,
    });
    let resp = http
        .post(format!("{base}/v1/chat/completions"))
        .header(reqwest::header::CONTENT_TYPE, "application/json")
        .body(payload.to_string())
        .timeout(Duration::from_secs(timeout_secs))
        .send()
        .await
        .context("generation request failed")?
        .error_for_status()
        .context("generation request returned non-2xx")?;
    // Drain the response body so the connection is released (speed comes only from /metrics deltas; content is not parsed)
    let _ = resp.text().await;
    let after = get_metrics(http, base).await.unwrap_or_default();

    let delta =
        |k: &str| after.get(k).copied().unwrap_or(0.0) - before.get(k).copied().unwrap_or(0.0);
    let pred = delta("llamacpp:tokens_predicted_total");
    let pred_s = delta("llamacpp:tokens_predicted_seconds_total");
    let ptok = delta("llamacpp:prompt_tokens_total");
    let pt_s = delta("llamacpp:prompt_seconds_total");
    Ok(ProbeRow {
        decode: if pred_s > 0.0 {
            Some(pred / pred_s)
        } else {
            None
        },
        prefill: if pt_s > 0.0 { Some(ptok / pt_s) } else { None },
    })
}

/// Run one probe suite. quick=true runs only warm-up + short-512 (one rep each); used for pruning.
async fn run_suite(http: &reqwest::Client, base: &str, reps: usize, quick: bool) -> Result<Suite> {
    let cases = probe_cases();
    // Warm-up (unscored): mmap page faults and graph compilation on the first generation would pollute the measurements
    if let Some((_, p, mt, _)) = cases.first() {
        probe(http, base, p, *mt, 600).await?;
    }
    let mut rows: Vec<(String, ProbeRow)> = Vec::new();
    let mut scored_decode: Vec<f64> = Vec::new();
    let mut long_prefill: Option<f64> = None;
    let rounds = if quick { 1 } else { reps.max(1) };
    for _ in 0..rounds {
        for (name, prompt, max_tokens, scored) in &cases {
            if quick && *name != "short-512" {
                continue;
            }
            // long-32k's ~40k-token prefill runs at only ~50-70 t/s under the ncmoe baseline:
            // a full pass takes 600-830s, and thermal throttling makes it slower — 1800s leaves a 2-3x margin
            let tmo = if *name == "long-32k" { 1800 } else { 600 };
            let row = probe(http, base, prompt, *max_tokens, tmo).await?;
            if let Some(d) = row.decode {
                if *scored {
                    scored_decode.push(d);
                }
                if *name == "long-32k" {
                    long_prefill = row.prefill;
                }
                rows.push((name.clone(), row));
            }
        }
    }
    if scored_decode.is_empty() {
        bail!("all probes failed (no valid decode)");
    }
    // Aggregate: decode = mean of the scored rows; prefill = long-32k's prefill (quick mode approximates it with short-512)
    let decode = scored_decode.iter().sum::<f64>() / scored_decode.len() as f64;
    let prefill = if quick {
        rows.iter()
            .find(|(n, _)| n == "short-512")
            .and_then(|(_, r)| r.prefill)
            .unwrap_or(0.0)
    } else {
        long_prefill.unwrap_or(0.0)
    };
    Ok(Suite { decode, prefill })
}

// ───────────────────────── Trial server ─────────────────────────

/// Full lifecycle of one candidate: spawn on a temporary port → probe → kill.
struct Trial {
    child: Child,
    log: Arc<Mutex<VecDeque<String>>>,
}

/// Child output → log ring buffer (keeps only the last LOG_TAIL_CAP lines; printed on failure)
fn spawn_log_reader<R>(r: R, log: Arc<Mutex<VecDeque<String>>>)
where
    R: tokio::io::AsyncRead + Unpin + Send + 'static,
{
    tokio::spawn(async move {
        let mut lines = BufReader::new(r).lines();
        while let Ok(Some(line)) = lines.next_line().await {
            if line.trim().is_empty() {
                continue;
            }
            let mut g = log.lock().unwrap_or_else(|p| p.into_inner());
            if g.len() >= LOG_TAIL_CAP {
                g.pop_front();
            }
            g.push_back(line);
        }
    });
}

/// Last few lines of the log ring buffer (printed on failure to aid diagnosis)
fn log_tail(log: &Arc<Mutex<VecDeque<String>>>) -> String {
    let g = log.lock().unwrap_or_else(|p| p.into_inner());
    let start = g.len().saturating_sub(10);
    g.iter().skip(start).cloned().collect::<Vec<_>>().join("\n")
}

/// Poll nvidia-smi until VRAM usage drops below the threshold (max 180s).
/// On Windows the driver does not reclaim memory right after a large process is
/// force-killed, so the next trial would fight for VRAM and hang generation
/// (2026-12-10 lesson: a scored baseline run's generation request timed out at 600s).
/// Skipped outright when nvidia-smi is unavailable.
async fn wait_vram_freed(threshold_mib: u64) {
    for _ in 0..60 {
        match crate::manager::query_nvidia_smi().await {
            Some(g) if g.mem_used_mb.unwrap_or(u64::MAX) < threshold_mib => return,
            None => return,
            _ => tokio::time::sleep(Duration::from_secs(3)).await,
        }
    }
}

impl Trial {
    async fn start(prog: &str, args: &[String], port: u16, health_timeout: u64) -> Result<Trial> {
        let log: Arc<Mutex<VecDeque<String>>> = Arc::new(Mutex::new(VecDeque::new()));
        let mut cmd = Command::new(prog);
        cmd.args(args)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .kill_on_drop(true)
            .current_dir(
                std::env::var("RELAMA_HOME")
                    .ok()
                    .map(std::path::PathBuf::from)
                    .unwrap_or_else(|| std::env::current_dir().unwrap_or_default()),
            );
        #[cfg(unix)]
        {
            cmd.process_group(0);
        }
        let mut child = cmd
            .spawn()
            .with_context(|| format!("failed to start {prog}"))?;

        if let Some(r) = child.stdout.take() {
            spawn_log_reader(r, log.clone());
        }
        if let Some(r) = child.stderr.take() {
            spawn_log_reader(r, log.clone());
        }

        // Health check: fail immediately with the log tail if the process exits early
        let http = reqwest::Client::new();
        let url = format!("http://127.0.0.1:{port}/health");
        let deadline = tokio::time::Instant::now() + Duration::from_secs(health_timeout.max(30));
        loop {
            if let Some(_status) = child.try_wait()? {
                let tail = log_tail(&log);
                bail!("process exited before becoming ready (possible OOM / bad parameters)\nlog tail:\n{tail}");
            }
            if tokio::time::Instant::now() >= deadline {
                let tail = log_tail(&log);
                bail!(
                    "load timeout ({}s)\nlog tail:\n{tail}",
                    health_timeout.max(30)
                );
            }
            match http.get(&url).timeout(Duration::from_secs(3)).send().await {
                Ok(r) if r.status().is_success() => break,
                _ => tokio::time::sleep(Duration::from_millis(800)).await,
            }
        }
        Ok(Trial { child, log })
    }

    async fn stop(&mut self) {
        let _ = self.child.kill().await;
        let _ = tokio::time::timeout(Duration::from_secs(10), self.child.wait()).await;
        wait_vram_freed(2000).await;
    }
}

/// cmd text → trial token list: substitute ${PORT}, strip the original
/// --host/--port/-H, ensure --metrics (the probes read metrics from it), and
/// bind uniformly to 127.0.0.1.
fn prepare_tokens(cmd_raw: &str, port: u16) -> Result<(String, Vec<String>)> {
    let (prog, mut args) = parse_cmd(cmd_raw, port);
    if prog.is_empty() {
        bail!("failed to parse cmd (no executable found)");
    }
    let mut i = 0;
    while i < args.len() {
        if matches!(args[i].as_str(), "--host" | "--port" | "-H") {
            args.drain(i..std::cmp::min(i + 2, args.len()));
        } else {
            i += 1;
        }
    }
    if !args.iter().any(|a| a == "--metrics") {
        args.push("--metrics".to_string());
    }
    args.push("--host".to_string());
    args.push("127.0.0.1".to_string());
    args.push("--port".to_string());
    args.push(port.to_string());
    Ok((prog, args))
}

fn alloc_free_port(start: u16) -> Result<u16> {
    for p in start..std::cmp::min(start.saturating_add(300), 65000) {
        if std::net::TcpListener::bind(("127.0.0.1", p)).is_ok() {
            return Ok(p);
        }
    }
    bail!("no free port found from {start}")
}

/// Result of one trial. pruned=true means it was cut during the quick-probe stage (only the quick suite ran).
struct TrialResult {
    suite: Suite,
    load_wall_secs: f64,
    peak_mib: u64,
    pruned: bool,
}

/// One trial: spawn → (with a gate set, run the quick probes first and prune on
/// a miss) → kill. The server process is always stopped before the result or
/// error is returned, win or lose.
async fn run_trial(
    cmd_raw: &str,
    port: u16,
    health_timeout: u64,
    reps: usize,
    gate: Option<f64>,
    base_decode: f64,
) -> Result<TrialResult> {
    let t_load = std::time::Instant::now();
    let (prog, args) = prepare_tokens(cmd_raw, port)?;
    let mut trial = match Trial::start(&prog, &args, port, health_timeout).await {
        Ok(t) => t,
        Err(e) => {
            wait_vram_freed(2000).await;
            return Err(e);
        }
    };
    let (stop, peak) = spawn_gpu_peak_sampler();
    let http = reqwest::Client::new();
    let base = format!("http://127.0.0.1:{port}");

    let res: Result<(Suite, bool), anyhow::Error> = async {
        if let Some(threshold) = gate {
            let q = run_suite(&http, &base, reps, true).await?;
            if q.decode < base_decode * threshold {
                return Ok((q, true));
            }
            let full = run_suite(&http, &base, reps, false).await?;
            Ok((full, false))
        } else {
            let full = run_suite(&http, &base, reps, false).await?;
            Ok((full, false))
        }
    }
    .await;

    stop.store(true, Ordering::Relaxed);
    trial.stop().await;
    let peak_mib = peak.load(Ordering::Relaxed);
    let (suite, pruned) =
        res.map_err(|e| e.context(format!("probe failed\nlog tail:\n{}", log_tail(&trial.log))))?;
    Ok(TrialResult {
        suite,
        load_wall_secs: t_load.elapsed().as_secs_f64(),
        peak_mib,
        pruned,
    })
}

// ───────────────────────── Knob space ─────────────────────────

struct Knob {
    name: String,
    choices: Vec<String>,
}

impl Knob {
    fn label(&self) -> String {
        format!("{}=[{}]", self.name, self.choices.join(","))
    }
}

/// Canonical name or any alias → canonical name (ncmoe/ub/...).
fn canonical_knob(name: &str) -> Option<String> {
    for (canon, aliases) in tuner::FLAG_ALIASES {
        if *canon == name || aliases.contains(&name) {
            return Some(canon.to_string());
        }
    }
    None
}

/// Parse a --tune spec: `flag=v1,v2` or `flag=lo..hi[:step]`
fn parse_knob_spec(spec: &str) -> Result<Knob> {
    let (name, values) = spec.split_once('=').ok_or_else(|| {
        anyhow!("bad --tune spec (expected flag=value-list or flag=lo..hi[:step]): {spec}")
    })?;
    let canon = canonical_knob(name.trim()).ok_or_else(|| {
        anyhow!(
            "unknown knob '{}'; use a canonical name (ncmoe/ub/...) or a flag already in cmd",
            name.trim()
        )
    })?;
    let values = values.trim();
    let mut choices: Vec<String> = Vec::new();
    if let Some((lo, rest)) = values.split_once("..") {
        let (hi, step) = match rest.split_once(':') {
            Some((h, s)) => (
                h.trim(),
                s.trim()
                    .parse::<i64>()
                    .context("--tune step must be an integer")?,
            ),
            None => (rest.trim(), 1),
        };
        let lo: i64 = lo
            .trim()
            .parse()
            .context("--tune range start must be an integer")?;
        let hi: i64 = hi.parse().context("--tune range end must be an integer")?;
        if step <= 0 {
            bail!("--tune step must be a positive integer");
        }
        let mut v = lo;
        while v <= hi {
            choices.push(v.to_string());
            v += step;
        }
    } else {
        for v in values.split(',') {
            let v = v.trim();
            if !v.is_empty() {
                choices.push(v.to_string());
            }
        }
    }
    if choices.is_empty() {
        bail!("--tune has no candidate values: {spec}");
    }
    Ok(Knob {
        name: canon,
        choices,
    })
}

/// Automatic candidates when no --tune is given: only knobs already present in cmd
/// get values near their current setting (ncmoe/ub are the two biggest wins); if
/// neither is present, error out and ask for explicit specs.
fn auto_knobs(tokens: &[String]) -> Vec<Knob> {
    let mut knobs = Vec::new();
    // Dedupe candidates with BTreeSet<i64> and sort numerically
    if let Some(v) = tuner::find_flag_value(tokens, "ncmoe").and_then(|s| s.parse::<i64>().ok()) {
        let mut set = BTreeSet::new();
        for d in [-8i64, -4, 0, 4, 8] {
            if v + d >= 0 {
                set.insert(v + d);
            }
        }
        knobs.push(Knob {
            name: "ncmoe".into(),
            choices: set.iter().map(|n| n.to_string()).collect(),
        });
    }
    if let Some(v) = tuner::find_flag_value(tokens, "ub").and_then(|s| s.parse::<i64>().ok()) {
        let mut set = BTreeSet::new();
        for p in [128i64, 256, 512, 1024, 2048] {
            if p >= v / 4 && p <= v * 2 {
                set.insert(p);
            }
        }
        set.insert(v);
        knobs.push(Knob {
            name: "ub".into(),
            choices: set.iter().map(|n| n.to_string()).collect(),
        });
    }
    knobs
}

// ───────────────────────── RNG / VRAM sampling / idle check ─────────────────────────

/// xorshift64*: seeded with nanos ^ pid — plenty for search, no rand crate needed.
struct Rng(u64);

impl Rng {
    fn new() -> Rng {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0x1234_5678);
        Rng(nanos ^ (std::process::id() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, n: usize) -> usize {
        if n <= 1 {
            0
        } else {
            (self.next_u64() % n as u64) as usize
        }
    }
}

/// Sample nvidia-smi peak VRAM in the background during probes (display only, no
/// interception; an OOM naturally counts as a loss via the early process exit).
/// Returns (stop flag, peak MiB).
fn spawn_gpu_peak_sampler() -> (Arc<AtomicBool>, Arc<AtomicU64>) {
    let stop = Arc::new(AtomicBool::new(false));
    let peak = Arc::new(AtomicU64::new(0));
    let (s2, p2) = (stop.clone(), peak.clone());
    tokio::spawn(async move {
        while !s2.load(Ordering::Relaxed) {
            if let Some(g) = crate::manager::query_nvidia_smi().await {
                if let Some(m) = g.mem_used_mb {
                    p2.fetch_max(m, Ordering::Relaxed);
                }
            }
            tokio::time::sleep(Duration::from_secs(2)).await;
        }
    });
    (stop, peak)
}

/// Idle check: tuning while a model runs under Relama would inevitably fight for VRAM.
/// If Relama is not running (/api/state unreachable), pass through; --force skips all checks.
async fn check_idle(config_path: &str, model: &str) -> Result<()> {
    let listen = std::fs::read_to_string(config_path)
        .ok()
        .and_then(|t| serde_yaml::from_str::<ServerPeek>(&t).ok())
        .and_then(|p| p.server)
        .and_then(|s| s.listen)
        .unwrap_or_else(|| "0.0.0.0:8081".to_string());
    let probe = listen.replace("0.0.0.0", "127.0.0.1");
    let client = reqwest::Client::new();
    let state: serde_json::Value = match client
        .get(format!("http://{probe}/api/state"))
        .timeout(Duration::from_secs(3))
        .send()
        .await
    {
        Ok(r) => {
            let t = r.text().await.context("failed to read /api/state")?;
            serde_json::from_str(&t).context("failed to parse /api/state")?
        }
        Err(_) => return Ok(()), // Relama not running, no conflict
    };
    if let Some(a) = state.get("active").and_then(|v| v.as_str()) {
        if a == model {
            bail!("model {model} is running under Relama; unload it in the Web UI first (or add --force to tune anyway — OOM risk)");
        }
        bail!("Relama is running model '{a}' and holding VRAM; unload it before tuning (or add --force to force)");
    }
    Ok(())
}

// ───────────────────────── Main flow ─────────────────────────

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// VRAM guard: peak within the margin of the card limit counts as "at the wall". Without nvidia-smi the guard is inert.
fn at_vram_wall(peak_mib: u64, total_mib: Option<u64>) -> bool {
    total_mib.is_some_and(|t| peak_mib + VRAM_WALL_MARGIN_MIB >= t)
}

/// Current value of each knob in the baseline cmd → the baseline parameter combo (for the control round). None if any is missing.
fn baseline_combo(knobs: &[Knob], base_args: &[String]) -> Option<Vec<(String, String)>> {
    let mut combo = Vec::with_capacity(knobs.len());
    for k in knobs {
        combo.push((k.name.clone(), tuner::find_flag_value(base_args, &k.name)?));
    }
    combo.sort();
    Some(combo)
}

/// Space-joined "k=v" key (shared by dedup and control comparison)
fn key_of(combo: &[(String, String)]) -> String {
    combo
        .iter()
        .map(|(a, b)| format!("{a}={b}"))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Apply a candidate combo to the baseline cmd text (set_flag semantics: replace an
/// existing value in place, append the canonical flag when absent). Every trial runs
/// this command — the search only measures anything if each round actually runs its
/// own candidate. A control round's combo equals the baseline values, so this
/// reproduces cmd_raw as-is.
fn apply_combo(cmd_raw: &str, combo: &[(String, String)]) -> String {
    let mut tokens = tuner::tokenize_cmd(cmd_raw);
    for (k, v) in combo {
        tuner::set_flag(&mut tokens, k, v);
    }
    tokens.join(" ")
}

/// One tuning round → archive event (append-only JSONL; the P1 measured-data layer).
/// Pure recording: nothing reads it back yet. `tr` is None for rounds that never
/// produced a TrialResult (start/probe failure).
fn record_trial(
    config_path: &str,
    model: &str,
    cmd: &str,
    outcome: archive::Outcome,
    tr: Option<&TrialResult>,
    gpu_total: Option<u64>,
    note: Option<&str>,
) {
    let measured = match tr {
        Some(t) => archive::Measured {
            peak_vram_mib: Some(t.peak_mib),
            load_secs: Some(t.load_wall_secs),
            decode_tps: Some(t.suite.decode),
            prefill_tps: Some(t.suite.prefill),
        },
        None => archive::Measured::default(),
    };
    archive::record(
        config_path,
        archive::EventKind::Trial,
        model,
        cmd,
        outcome,
        measured,
        archive::Env {
            gpu_total_mib: gpu_total,
            ..Default::default()
        },
        note,
    );
}

pub async fn run_tune(config_path: &str, args: &TuneArgs) -> Result<()> {
    let cfg = Config::load(config_path)?;
    let cmd_raw = tuner::model_cmd(&cfg, &args.model)?.to_string();
    let model_path = tuner::extract_model_path(&cmd_raw)
        .ok_or_else(|| anyhow!("cmd has no model file (-m); cannot tune"))?;
    let hist = tuner::load_tune_history(config_path, &args.model);
    if !hist.is_empty() {
        println!("[relama tune] this model already has {} past tuning runs on record (relama-tuner.json _tune)", hist.len());
    }

    // 1) Idle check: don't fight for VRAM while a model runs under Relama
    if !args.force {
        check_idle(config_path, &args.model).await?;
    }

    // 2) Knob space: explicit --tune wins; otherwise neighbor values of ncmoe/ub already in cmd
    let (_, base_args) = prepare_tokens(&cmd_raw, args.port_start)?;
    let knobs = if args.knobs.is_empty() {
        let k = auto_knobs(&base_args);
        if k.is_empty() {
            bail!(
                "no auto-searchable knobs in cmd (only neighbor values of -ncmoe / -ub are supported).\n\
                 Specify explicitly, e.g.: relama tune <model> --tune ncmoe=4,8,12,16 --tune ub=256,512,1024"
            );
        }
        k
    } else {
        let mut ks: Vec<Knob> = Vec::new();
        for spec in &args.knobs {
            let k = parse_knob_spec(spec)?;
            if !ks.iter().any(|x| x.name == k.name) {
                ks.push(k);
            }
        }
        ks
    };
    let health_timeout = cfg.health_check_timeout;
    println!("[relama tune] model  : {} ({model_path})", args.model);
    println!(
        "[relama tune] knobs  : {}",
        knobs
            .iter()
            .map(|k| k.label())
            .collect::<Vec<_>>()
            .join("  ")
    );
    println!(
        "[relama tune] trials : {} (reps={}, health-check timeout {}s)",
        args.trials, args.reps, health_timeout
    );
    println!(
        "[relama tune] scoring: 0.6 x decode ratio + 0.4 x prefill ratio (vs baseline; failed candidates score {BAD_SCORE})\n"
    );

    // Card total VRAM for the guard and the archive env (inert without nvidia-smi)
    let gpu_total = crate::manager::query_nvidia_smi()
        .await
        .and_then(|g| g.mem_total_mb);

    // 3) Baseline: run twice; discard the first (warm-up), score against the second
    print!("[baseline] warm-up round (discarded)... ");
    std::io::Write::flush(&mut std::io::stdout()).ok();
    let base_port = alloc_free_port(args.port_start)?;
    let warm = run_trial(&cmd_raw, base_port, health_timeout, args.reps, None, 0.0)
        .await
        .map_err(|e| {
            println!("failed");
            e.context("baseline failed to start; fix the current parameters before tuning")
        })?;
    record_trial(
        config_path,
        &args.model,
        &cmd_raw,
        archive::Outcome::Ok,
        Some(&warm),
        gpu_total,
        Some("warmup (discarded)"),
    );
    println!("done; cooling down, then re-measuring the baseline (scoring reference)... ");
    tokio::time::sleep(BASE_WARMUP_GAP).await;
    let port2 = alloc_free_port(args.port_start)?;
    let base = run_trial(&cmd_raw, port2, health_timeout, args.reps, None, 0.0)
        .await
        .map_err(|e| {
            println!("failed");
            e.context("baseline failed to start; fix the current parameters before tuning")
        })?;
    record_trial(
        config_path,
        &args.model,
        &cmd_raw,
        archive::Outcome::Ok,
        Some(&base),
        gpu_total,
        Some("baseline (scoring reference)"),
    );
    println!(
        "done ({:.0}s) decode={:.1} t/s  prefill={:.0} t/s  peak VRAM={} MiB\n",
        base.load_wall_secs, base.suite.decode, base.suite.prefill, base.peak_mib
    );

    if let Some(t) = gpu_total {
        if at_vram_wall(base.peak_mib, Some(t)) {
            println!(
                "[guard] ⚠ baseline peak VRAM is already at the wall ({} / {t} MiB)",
                base.peak_mib
            );
        }
    }

    // 4) Search loop: random combos; full probes for the first FULL_WARMUP_TRIALS rounds, quick-probe pruning after
    type Best = (f64, Vec<(String, String)>, TrialResult);
    let mut rng = Rng::new();
    let mut tried: BTreeSet<String> = BTreeSet::new();
    let mut best: Option<Best> = None;
    let mut records: Vec<serde_json::Value> = Vec::new();

    // Drift calibration: force a control round at the midpoint (trials>=4) or when the
    // baseline combo is drawn at random; its measured score is the environment drift
    // factor, and every later score is divided by it
    let ctrl_combo = baseline_combo(&knobs, &base_args);
    let ctrl_key = ctrl_combo.as_ref().map(|bc| key_of(bc));
    let force_control_at = if args.trials >= 4 {
        Some(args.trials / 2)
    } else {
        None
    };
    let mut drift: Option<f64> = None;
    let mut control_done = false;

    for i in 0..args.trials {
        // Draw a random candidate combo (dedup; 30 straight duplicates means the space is nearly exhausted — stop early)
        let mut combo: Vec<(String, String)> = Vec::new();
        let mut fresh = false;
        let mut key = String::new();
        for _ in 0..30 {
            combo.clear();
            for k in &knobs {
                combo.push((
                    k.name.clone(),
                    k.choices[rng.below(k.choices.len())].clone(),
                ));
            }
            combo.sort();
            key = combo
                .iter()
                .map(|(a, b)| format!("{a}={b}"))
                .collect::<Vec<_>>()
                .join(" ");
            fresh = tried.insert(key.clone());
            if fresh {
                break;
            }
        }
        if !fresh {
            println!("[search] all candidate combos exhausted; finishing early");
            break;
        }
        let mut is_control = false;
        if let (Some(bc), Some(ck)) = (&ctrl_combo, &ctrl_key) {
            if *bc == combo {
                is_control = true;
            } else if force_control_at == Some(i) && !control_done && !tried.contains(ck) {
                combo.clear();
                combo.extend_from_slice(bc);
                key = ck.clone();
                tried.insert(key.clone());
                is_control = true;
            }
        }
        let params: HashMap<String, String> = combo.iter().cloned().collect();
        // The trial must actually run its own candidate: apply the combo to the
        // baseline cmd here. Previously the drawn combo was only printed and
        // scored — every round launched the baseline. The control round's combo
        // equals the baseline values, so this reproduces cmd_raw unchanged.
        let trial_cmd = apply_combo(&cmd_raw, &combo);
        if is_control {
            print!(
                "[control {:>2}/{}] {key} (baseline control round)... ",
                i + 1,
                args.trials
            );
        } else {
            print!("[trial {:>2}/{}] {key} ... ", i + 1, args.trials);
        }
        std::io::Write::flush(&mut std::io::stdout()).ok();

        let gate = if is_control {
            None
        } else if i >= FULL_WARMUP_TRIALS && best.is_some() {
            Some(PRUNE_RATIO)
        } else {
            None
        };
        let t0 = std::time::Instant::now();
        let port = alloc_free_port(args.port_start)?;
        match run_trial(
            &trial_cmd,
            port,
            health_timeout,
            args.reps,
            gate,
            base.suite.decode,
        )
        .await
        {
            Ok(tr) if tr.pruned => {
                let ratio = tr.suite.decode / base.suite.decode;
                println!("✗ pruned (quick decode ratio {ratio:.2} < {PRUNE_RATIO})");
                record_trial(
                    config_path,
                    &args.model,
                    &trial_cmd,
                    archive::Outcome::Pruned,
                    Some(&tr),
                    gpu_total,
                    Some(&format!(
                        "pruned: quick decode ratio {ratio:.2} < {PRUNE_RATIO}"
                    )),
                );
                records.push(serde_json::json!({
                    "i": i + 1, "params": params, "outcome": "pruned",
                    "score": BAD_SCORE, "quick_decode_ratio": ratio,
                    "secs": (t0.elapsed().as_secs_f64() * 10.0).round() / 10.0,
                }));
            }
            Ok(tr) if at_vram_wall(tr.peak_mib, gpu_total) => {
                println!(
                    "✗ peak VRAM {} MiB at the wall (limit {} MiB); scored as a loss",
                    tr.peak_mib,
                    gpu_total.unwrap_or(0)
                );
                record_trial(
                    config_path,
                    &args.model,
                    &trial_cmd,
                    archive::Outcome::Fail,
                    Some(&tr),
                    gpu_total,
                    Some(&format!(
                        "vram wall: peak {} MiB within {} MiB of {} MiB total",
                        tr.peak_mib,
                        VRAM_WALL_MARGIN_MIB,
                        gpu_total.unwrap_or(0)
                    )),
                );
                records.push(serde_json::json!({
                    "i": i + 1, "params": params, "outcome": "vram_wall", "score": BAD_SCORE,
                    "peak_mem_mb": tr.peak_mib,
                    "secs": (t0.elapsed().as_secs_f64() * 10.0).round() / 10.0,
                }));
            }
            Ok(tr) if is_control => {
                let d = tr.suite.score(&base.suite);
                drift = Some(d);
                control_done = true;
                println!("✓ control round: score={d:.3} = environment drift factor; later scores are divided by it");
                record_trial(
                    config_path,
                    &args.model,
                    &trial_cmd,
                    archive::Outcome::Ok,
                    Some(&tr),
                    gpu_total,
                    Some("control round (drift factor)"),
                );
                records.push(serde_json::json!({"i": i + 1, "params": params, "outcome": "control", "score": d, "peak_mem_mb": tr.peak_mib}));
            }
            Ok(tr) => {
                let raw = tr.suite.score(&base.suite);
                let score = raw / drift.unwrap_or(1.0);
                // Grab display values first; best moves tr later
                let decode_tps = (tr.suite.decode * 10.0).round() / 10.0;
                let prefill_tps = (tr.suite.prefill * 10.0).round() / 10.0;
                let peak_mib = tr.peak_mib;
                println!(
                    "✓ score={score:.3}  decode={decode_tps} t/s ({:.2}x)  prefill={prefill_tps} t/s ({:.2}x)  peak VRAM={} MiB  {:.0}s",
                    tr.suite.decode / base.suite.decode,
                    tr.suite.prefill / base.suite.prefill,
                    peak_mib,
                    t0.elapsed().as_secs_f64(),
                );
                record_trial(
                    config_path,
                    &args.model,
                    &trial_cmd,
                    archive::Outcome::Ok,
                    Some(&tr),
                    gpu_total,
                    None,
                );
                let better = best.as_ref().map(|(bs, _, _)| score > *bs).unwrap_or(true);
                if better {
                    println!("       ↑ new best");
                    best = Some((score, combo, tr));
                }
                records.push(serde_json::json!({
                    "i": i + 1, "params": params, "outcome": "ok", "score": score,
                    "raw_score": raw,
                    "decode_tps": decode_tps,
                    "prefill_tps": prefill_tps,
                    "peak_mem_mb": peak_mib,
                    "secs": (t0.elapsed().as_secs_f64() * 10.0).round() / 10.0,
                }));
            }
            Err(e) => {
                let msg = format!("{e:#}");
                let first_line = msg.lines().next().unwrap_or("unknown error").to_string();
                println!("✗ failed: {first_line}");
                let outcome = if msg.to_lowercase().contains("out of memory") {
                    archive::Outcome::Oom
                } else {
                    archive::Outcome::Fail
                };
                record_trial(
                    config_path,
                    &args.model,
                    &trial_cmd,
                    outcome,
                    None,
                    gpu_total,
                    Some(&first_line),
                );
                records.push(serde_json::json!({
                    "i": i + 1, "params": params, "outcome": "failed",
                    "score": BAD_SCORE, "error": first_line,
                }));
            }
        }
        // Inter-round cooldown against thermal throttling
        if i + 1 < args.trials {
            tokio::time::sleep(COOLDOWN).await;
        }
    }

    // 5) Summary: persist regardless of a winner (failure records help debugging)
    let (n_ok, n_bad, n_pruned, n_wall, n_ctrl) = {
        let ok = records.iter().filter(|r| r["outcome"] == "ok").count();
        let bad = records.iter().filter(|r| r["outcome"] == "failed").count();
        let pr = records.iter().filter(|r| r["outcome"] == "pruned").count();
        let wall = records
            .iter()
            .filter(|r| r["outcome"] == "vram_wall")
            .count();
        let ctrl = records.iter().filter(|r| r["outcome"] == "control").count();
        (ok, bad, pr, wall, ctrl)
    };
    let run = serde_json::json!({
        "at": now_unix(),
        "model": args.model,
        "model_path": model_path,
        "base_cmd": cmd_raw,
        "base_decode_tps": (base.suite.decode * 10.0).round() / 10.0,
        "base_prefill_tps": (base.suite.prefill * 10.0).round() / 10.0,
        "base_peak_mem_mb": base.peak_mib,
        "base_warmup": serde_json::json!({"decode_tps": (warm.suite.decode * 10.0).round() / 10.0, "prefill_tps": (warm.suite.prefill * 10.0).round() / 10.0, "peak_mem_mb": warm.peak_mib}),
        "gpu_total_mem_mb": gpu_total,
        "drift": drift,
        "knobs": knobs.iter().map(|k| (k.name.clone(), k.choices.clone())).collect::<HashMap<_, _>>(),
        "trials": records,
        "best": best.as_ref().map(|(s, c, tr)| serde_json::json!({
            "score": s, "params": c,
            "decode_tps": (tr.suite.decode * 10.0).round() / 10.0,
            "prefill_tps": (tr.suite.prefill * 10.0).round() / 10.0,
            "peak_mem_mb": tr.peak_mib,
        })),
    });
    if let Err(e) = tuner::save_tune_run(config_path, &args.model, run) {
        eprintln!("[relama tune] warning: failed to write tuning history: {e}");
    }

    println!("\n════════ tuning complete ════════");
    println!(
        "baseline  : decode {:.1} t/s, prefill {:.0} t/s",
        base.suite.decode, base.suite.prefill
    );
    println!(
        "results   : {n_ok} valid / {n_bad} failed / {n_pruned} pruned / {n_wall} vram-wall / {n_ctrl} control (history saved to relama-tuner.json)"
    );
    if let Some(d) = drift {
        println!(
            "drift calibration: control round measured {d:.3}; valid scores were divided by it"
        );
    }
    let Some((best_score, best_combo, best_tr)) = best else {
        bail!("no round produced a valid result; check the model and parameters (failure reasons in the output above and relama-tuner.json)");
    };
    println!(
        "best      : score={best_score:.3}  {}  decode {:.1} t/s ({:.2}x)  prefill {:.0} t/s ({:.2}x)  peak VRAM={} MiB",
        best_combo.iter().map(|(a, b)| format!("{a}={b}")).collect::<Vec<_>>().join(" "),
        best_tr.suite.decode,
        best_tr.suite.decode / base.suite.decode,
        best_tr.suite.prefill,
        best_tr.suite.prefill / base.suite.prefill,
        best_tr.peak_mib,
    );

    // 6) Build the new cmd (same application as every trial round; ${PORT} etc. stay untouched) and print it
    let new_tokens = tuner::tokenize_cmd(&apply_combo(&cmd_raw, &best_combo));
    println!("new cmd   :\n  {}", new_tokens.join(" "));

    // 7) --apply: write back only if not worse than baseline; also store the best result in the measurement store
    if args.apply {
        if best_score <= 1.0 {
            println!("\nbest is not better than baseline; skipping the write-back to relama.yaml.");
        } else {
            tuner::rewrite_model_cmd(config_path, &args.model, &new_tokens)?;
            tuner::save_tuner_baseline(
                config_path,
                &args.model,
                &tuner::TunerBaseline {
                    applied_at: now_unix(),
                    decode_tps: Some(best_tr.suite.decode),
                    prompt_tps: Some(best_tr.suite.prefill),
                    new_cmd: new_tokens.join(" "),
                },
            )?;
            println!("\n✓ wrote back to relama.yaml and updated the relama-tuner.json baseline");
            println!("  Relama hot-reloads it automatically while running; otherwise it takes effect on the next start.");
        }
    } else {
        println!("\nRe-run with --apply to write the best parameters back to relama.yaml (or paste the command above into the config manually).");
    }
    Ok(())
}

// ───────────────────────── Unit tests ─────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn knob_spec_list_and_alias() {
        let k = parse_knob_spec("ncmoe=4,8,16").unwrap();
        assert_eq!(k.name, "ncmoe");
        assert_eq!(k.choices, vec!["4", "8", "16"]);
        // alias → canonical name
        let k = parse_knob_spec("--n-cpu-moe=12").unwrap();
        assert_eq!(k.name, "ncmoe");
        assert_eq!(k.choices, vec!["12"]);
        // unknown knob errors
        assert!(parse_knob_spec("nonsense=1").is_err());
        assert!(parse_knob_spec("ncmoe").is_err());
        assert!(parse_knob_spec("ub=").is_err());
    }

    #[test]
    fn knob_spec_range_with_step() {
        let k = parse_knob_spec("ub=256..1024:256").unwrap();
        assert_eq!(k.choices, vec!["256", "512", "768", "1024"]);
        let k = parse_knob_spec("ngl=10..13").unwrap();
        assert_eq!(k.choices, vec!["10", "11", "12", "13"]);
        assert!(parse_knob_spec("ngl=10..4:2").is_err()); // start > end → empty range
        assert!(parse_knob_spec("ngl=0..5:0").is_err()); // non-positive step
    }

    #[test]
    fn auto_knobs_only_tunes_present_flags() {
        let toks: Vec<String> = ["a", "-ncmoe", "4", "-ub", "1024"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let knobs = auto_knobs(&toks);
        assert_eq!(knobs.len(), 2);
        // ncmoe neighbors: 4±4/8, negatives dropped
        let ncmoe = knobs.iter().find(|k| k.name == "ncmoe").unwrap();
        assert_eq!(ncmoe.choices, vec!["0", "4", "8", "12"]);
        // ub neighbors: [cur/4, cur*2] ∩ {128..2048}, must include the current value
        let ub = knobs.iter().find(|k| k.name == "ub").unwrap();
        assert!(ub.choices.contains(&"1024".to_string()));
        // no knobs → empty
        let toks2: Vec<String> = ["-c", "32768"].iter().map(|s| s.to_string()).collect();
        assert!(auto_knobs(&toks2).is_empty());
    }

    #[test]
    fn prepare_tokens_strips_and_appends() {
        let cmd =
            "D:\\llama-server.exe -m D:\\models\\x.gguf --port ${PORT} --host 0.0.0.0 -c 32768";
        let (prog, args) = prepare_tokens(cmd, 18081).unwrap();
        assert!(prog.ends_with("llama-server.exe"));
        // original --host/--port stripped; the trial port pair is appended at the end
        assert_eq!(args.iter().filter(|a| *a == "--host").count(), 1);
        assert_eq!(args.iter().filter(|a| *a == "--port").count(), 1);
        assert!(args.iter().any(|a| a == "-c"));
        assert!(args.contains(&"--metrics".to_string()));
        assert_eq!(&args[args.len() - 3..], &["127.0.0.1", "--port", "18081"]);
        // ${PORT} replaced
        assert!(!args.iter().any(|a| a.contains("${PORT}")));
    }

    #[test]
    fn suite_score_matches_weighted_ratio() {
        let base = Suite {
            decode: 50.0,
            prefill: 2000.0,
        };
        let s = Suite {
            decode: 100.0,
            prefill: 1000.0,
        };
        // 0.6 × (100/50) + 0.4 × (1000/2000) = 1.4
        assert!((s.score(&base) - 1.4).abs() < 1e-9);
    }

    #[test]
    fn parse_metrics_extracts_counters() {
        let text = "# HELP llamacpp:tokens_predicted_total bla\n\
                    llamacpp:tokens_predicted_total{model=\"x\"} 1234\n\
                    llamacpp:prompt_seconds_total 5.5\n";
        let m = parse_metrics(text);
        assert_eq!(m.get("llamacpp:tokens_predicted_total"), Some(&1234.0));
        assert_eq!(m.get("llamacpp:prompt_seconds_total"), Some(&5.5));
    }

    #[test]
    fn rng_below_in_bounds() {
        let mut r = Rng::new();
        for _ in 0..1000 {
            let v = r.below(5);
            assert!(v < 5);
        }
        assert_eq!(r.below(1), 0);
        assert_eq!(r.below(0), 0);
    }

    #[test]
    fn baseline_combo_from_current_values() {
        let knobs = vec![
            Knob {
                name: "ncmoe".into(),
                choices: vec![],
            },
            Knob {
                name: "ub".into(),
                choices: vec![],
            },
        ];
        let args: Vec<String> = ["-ncmoe", "20", "-ub", "1024"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let bc = baseline_combo(&knobs, &args).unwrap();
        assert_eq!(
            bc,
            vec![
                ("ncmoe".to_string(), "20".to_string()),
                ("ub".to_string(), "1024".to_string())
            ]
        );
        // current value missing → None
        let args2: Vec<String> = ["-ncmoe", "20"].iter().map(|s| s.to_string()).collect();
        assert!(baseline_combo(&knobs, &args2).is_none());
    }

    #[test]
    fn vram_wall_guard() {
        assert!(at_vram_wall(16120, Some(16376))); // margin exactly 256 → at the wall
        assert!(!at_vram_wall(15979, Some(16376))); // margin 397 → safe
        assert!(!at_vram_wall(99999, None)); // no nvidia-smi → inert
    }

    #[test]
    fn apply_combo_replaces_in_place_and_appends() {
        let cmd = "llama-server -m x.gguf -ncmoe 14 -ub 1024";
        // existing flag: value replaced in place, token order untouched
        assert_eq!(
            apply_combo(cmd, &[("ncmoe".to_string(), "8".to_string())]),
            "llama-server -m x.gguf -ncmoe 8 -ub 1024"
        );
        // absent flag: canonical spelling appended at the end
        assert_eq!(
            apply_combo(cmd, &[("fa".to_string(), "on".to_string())]),
            "llama-server -m x.gguf -ncmoe 14 -ub 1024 -fa on"
        );
        // baseline combo reproduces the cmd as-is (the control round is a true no-op)
        let base_combo = vec![
            ("ncmoe".to_string(), "14".to_string()),
            ("ub".to_string(), "1024".to_string()),
        ];
        assert_eq!(apply_combo(cmd, &base_combo), cmd);
    }
}
