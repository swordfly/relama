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
//!   score = Σ weight × ratio vs baseline (baseline = 1.0); weights come from the
//!   Profile, or from a suite config's "weights" ([`SuiteConfig`] via --suite) —
//!   both go through [`Weights::normalized`], so they always sum to 1.0.
//!   decode = mean decode speed of the scored probes (short-512/short-1024/long-32k)
//!   prefill = prefill speed of the prefill-anchor case (long-32k by default; the
//!   cold first-request probe when --cold)
//!   ttft = wall time of the anchor probe minus the server-side generation time
//!          (queue + prefill + overhead), anchored on the same row as prefill.
//!   Only the interactive profile weights it (§3.4 of the redesign: interactive
//!   score = TTFT + decode).
//!
//! Search algorithm (P3): structure-aware search, not random draws.
//! ① Warm start — when the archive holds this model's past trials, the best one
//!    (by decode ratio vs the baseline) is the first candidate, not a random draw.
//! ② ncmoe monotonic scan — decode speed rises as ncmoe falls (fewer experts on
//!    the CPU) while feasibility falls with it, so the optimum is the smallest
//!    ncmoe that still runs. With a calibrated estimate the boundary is predicted
//!    and confirmed by 2-3 probes; without one, a binary search over the values
//!    (~log2 probes) finds it. A ±1 refinement chain then walks below the smallest
//!    feasible probed value, so the coarse grid's stride never hides the optimum.
//! ③ Coordinate descent — the remaining knobs are swept in leverage order
//!    (ncmoe > ub > spec-draft-n-max > ctk/ctv > -t > ngl > b/moe-cache-mib/
//!    spec-type) from the best point found so far.
//! Before a candidate spawns, a feasibility pre-check predicts its VRAM peak
//! (GGUF + params + calibrated overhead); a candidate predicted at/over the wall
//! is skipped without a ~20s load + probe round, unless the archive proves an
//! equally demanding config already ran here.
//! The first FULL_WARMUP_TRIALS rounds run the full probe suite to establish a
//! trusted best; later candidates first run a quick gate (warm-up + the quick-anchor
//! case, sampled up to QUICK_GATE_MAX_REPS times) and are dropped only when the
//! decode is decisively below PRUNE_RATIO — its CI95 upper bound under the line —
//! so noise alone never kills a candidate (a borderline one pays for the full
//! suite instead), saving the long-context probe time for clear losers.
//! Case order zig-zags across probe rounds (forward / reversed alternating), so a
//! monotonic drift gradient (thermal soak) cancels in the mean instead of loading
//! onto whichever cases run late; with --ci-target, rounds continue past --reps
//! until the relative decode CI95 reaches the target (extra rounds hit the prefix
//! cache, so they are cheap).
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

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::{Child, Command};

use crate::archive;
use crate::calibration::{self, Calibration};
use crate::config::{parse_cmd, Config, ServerPeek};
use crate::tuner::{self, GgufInfo};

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
    /// --profile: workload profile for scoring; overrides the yaml model profile
    pub profile: Option<String>,
    /// --suite: path to a JSON suite config (custom probe cases + scoring weights);
    /// absent = the built-in coding-agent suite
    pub suite: Option<String>,
    /// --cold: score prefill/TTFT from the cold first-request probe (the server's
    /// very first generation after start, before warm-up)
    pub cold: bool,
    /// --ci-target: adaptive-rounds target for the relative decode CI95 (0.0 = off,
    /// fixed --reps rounds as before)
    pub ci_target: f64,
    /// --confirm [CYCLES]: after the search, re-measure the best and the runner-up
    /// combo in interleaved cycles (arm order alternates) and report the paired diff.
    /// None = off; Some(n) = n cycles (3 when the flag carries no number)
    pub confirm: Option<usize>,
    /// --vram-margin: MiB guard band under the card limit (VRAM_WALL_MARGIN_MIB default)
    pub vram_margin: u64,
}

/// Workload profile (P5): which half of the score curve matters for this model's
/// traffic. Weights are initial values — revisit once observed runs say which mix
/// matches the pain (same posture as QUALITY_MIN_CONSISTENCY). Balanced keeps the
/// historical 0.6/0.4 default, so existing runs keep their behavior.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Profile {
    /// Chat / coding agent: response latency dominates → first-token latency + decode
    Interactive,
    /// Batch / offline work: prompt processing dominates
    Bulk,
    /// General mix (default)
    Balanced,
}

impl Profile {
    /// (ttft weight, decode weight, prefill weight); always sums to 1.0.
    /// Interactive trades the old 0.8/0.2 decode/prefill split for TTFT + decode:
    /// prompt-processing latency is already inside the measured TTFT, so a separate
    /// prefill term would double-count it (§3.4 of the redesign). 0.5/0.5 is an
    /// initial value pending calibration, like the P5 profile weights were.
    pub fn weights(self) -> (f64, f64, f64) {
        match self {
            Profile::Interactive => (0.5, 0.5, 0.0),
            Profile::Bulk => (0.0, 0.2, 0.8),
            Profile::Balanced => (0.0, 0.6, 0.4),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Profile::Interactive => "interactive",
            Profile::Bulk => "bulk",
            Profile::Balanced => "balanced",
        }
    }

    /// Case-insensitive parse; unknown values are a hard error listing the valid ones
    /// (a silent fallback would hide typos that skew every score).
    pub fn parse(s: &str) -> Result<Profile> {
        match s.trim().to_ascii_lowercase().as_str() {
            "interactive" => Ok(Profile::Interactive),
            "bulk" => Ok(Profile::Bulk),
            "balanced" => Ok(Profile::Balanced),
            _ => bail!("unknown profile '{s}' (expected: interactive | bulk | balanced)"),
        }
    }
}

/// Normalized scoring weights (ttft, decode, prefill). The sum-to-1.0 guarantee
/// lives here and nowhere else: [`Weights::normalized`] divides by the sum and
/// rejects negative / non-finite / zero-sum input, so neither a profile nor a
/// suite config's "weights" can silently skew every score.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Weights {
    pub ttft: f64,
    pub decode: f64,
    pub prefill: f64,
}

impl Weights {
    /// Divide by the sum; reject inputs that would produce a meaningless weight
    /// vector (hard error, same posture as [`Profile::parse`] — a typo must not
    /// silently change every score).
    pub fn normalized(ttft: f64, decode: f64, prefill: f64) -> Result<Weights> {
        for (name, w) in [("ttft", ttft), ("decode", decode), ("prefill", prefill)] {
            if !w.is_finite() || w < 0.0 {
                bail!("weight {name}={w} is not a finite non-negative number");
            }
        }
        let sum = ttft + decode + prefill;
        if sum <= 0.0 {
            bail!("weights sum to zero — nothing would be scored");
        }
        Ok(Weights {
            ttft: ttft / sum,
            decode: decode / sum,
            prefill: prefill / sum,
        })
    }

    /// Built-in profile weights (already sum to 1.0, but routed through
    /// `normalized` so the guarantee has a single home).
    pub fn from_profile(p: Profile) -> Weights {
        let (t, d, pr) = p.weights();
        Weights::normalized(t, d, pr).expect("built-in profile weights must normalize")
    }
}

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
/// VRAM guard default: peak within this many MiB of the card limit → "at the wall",
/// eliminated. Overridable with --vram-margin (tune and precheck).
pub const VRAM_WALL_MARGIN_MIB: u64 = 256;
/// Line count of the log ring buffer (its tail is printed on failure to aid diagnosis)
const LOG_TAIL_CAP: usize = 200;
/// Quick-gate probe cap: the pruning path samples the quick-anchor case at most
/// this many times, stopping early once the verdict is decided (decisively below
/// the line → prune; point estimate already at/above it → survive).
const QUICK_GATE_MAX_REPS: usize = 3;
/// Extra probe rounds allowed beyond --reps when --ci-target is set. Extra rounds
/// are cheap: identical prompts hit the prefix cache (decode-only, no re-prefill).
const MAX_EXTRA_ROUNDS: usize = 3;
/// Filler-record count of the --cold probe case (same scale as long-32k).
const COLD_FILLER_RECORDS: u32 = 1200;

// ───────────────────────── Probe suite config ─────────────────────────

/// One chat message (role, content) — the probe input format since P5 generalized
/// probes from a single prompt to multi-turn message lists
type Msg = (String, String);

const CODE_PROMPT: &str =
    "Write a Python function `merge_intervals(list[list[int]]) -> list[list[int]]` \
that sorts and merges overlapping intervals, with type hints and 3 pytest cases. Return code only.";

/// Per-run nonce (hex): differs from past runs so llama.cpp's prefix cache cannot
/// serve a stale hit — it only reuses the longest common prefix, so a changed head
/// guarantees a full prefill. All cases of one suite run share the nonce (their
/// bodies differ anyway).
fn run_nonce() -> String {
    let nonce: u64 = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.subsec_nanos() as u64)
        .unwrap_or(0)
        ^ std::process::id() as u64;
    format!("{nonce:x}")
}

/// Long-context prompt shape: nonce head + `records` filler log lines + the
/// question as the closing user content. Filler text is fixed; `records` sets the scale.
fn build_long(records: u32, question: &str, nonce: &str) -> Vec<Msg> {
    let mut s = format!("[probe-nonce {nonce}] The log below is unrelated to the question; context padding only.\n\n");
    for i in 0..records {
        s.push_str(&format!(
            "Record {i}: the workstation scheduler moved job {i} to node {} \
after retry {} with latency {} ms and status pending.\n",
            i % 7,
            i % 3,
            i % 97
        ));
    }
    s.push_str(question);
    vec![("user".to_string(), s)]
}

/// Tool definitions for the realistic-shape probe (P5): a coding agent's system
/// prompt carries its tool schemas; the shape (not the exact text) is what matters.
const CHAT_TOOLS: &str = r#"Available tools (JSON):
[{"name":"read_file","description":"Read a UTF-8 file from the workspace","parameters":{"type":"object","properties":{"path":{"type":"string","description":"workspace-relative path"}},"required":["path"]}},
{"name":"write_file","description":"Create or overwrite a file in the workspace","parameters":{"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"}},"required":["path","content"]}},
{"name":"run_bash","description":"Run a shell command and return stdout and stderr","parameters":{"type":"object","properties":{"command":{"type":"string"},"timeout_ms":{"type":"integer"}},"required":["command"]}},
{"name":"search","description":"Search the workspace for a regex pattern and list matching files","parameters":{"type":"object","properties":{"pattern":{"type":"string"},"glob":{"type":"string"}},"required":["pattern"]}}]"#;

/// Built-in chat system prompt template with the `{nonce}` placeholder.
/// CHAT_TOOLS' JSON braces are untouched by the substitution because it is a
/// literal `.replace()`, not `format!` — the placeholder can never collide with
/// JSON structure.
fn builtin_chat_system() -> String {
    format!(
        "[probe-nonce {{nonce}}] You are a coding assistant working in a repository. \
You can call the tools below; when done, answer the user's question directly.\n\n{CHAT_TOOLS}\n\n\
Your past tool turns this session (context only, unrelated to the question):\n"
    )
}

/// Multi-turn chat shape (P5): what a coding agent actually sends — system prompt +
/// `turns` filler tool-turn lines + the trailing messages. The system prompt's
/// `{nonce}` placeholder is substituted; max_tokens stays small because the point
/// is the prompt shape/scale real workloads stress, not generation length.
fn build_chat(system: &str, turns: u32, messages: &[ChatMsg], nonce: &str) -> Vec<Msg> {
    let mut system = system.replace("{nonce}", nonce);
    for i in 0..turns {
        system.push_str(&format!(
            "Turn {i}: read_file path=src/mod{i}.rs  run_bash command=\"cargo test mod{i}\"  result=ok ({i} assertions passed)\n"
        ));
    }
    let mut msgs = vec![("system".to_string(), system)];
    for m in messages {
        msgs.push((m.role.clone(), m.content.clone()));
    }
    msgs
}

fn build_single(prompt: &str, nonce: &str) -> Vec<Msg> {
    vec![("user".to_string(), prompt.replace("{nonce}", nonce))]
}

/// How a case's prompt is built. Every form carries a per-run nonce head
/// (prefix-cache defense, see [`run_nonce`]).
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum CasePrompt {
    /// Single user message; the literal `{nonce}` placeholder is substituted
    Single { prompt: String },
    /// Long-context shape: nonce head + `records` filler log lines + `question`
    Long { records: u32, question: String },
    /// Multi-turn chat shape: `system` (with `{nonce}` placeholder) + `turns`
    /// filler tool-turn lines appended to it + the trailing `messages`
    Chat {
        system: String,
        turns: u32,
        messages: Vec<ChatMsg>,
    },
}

/// One chat message in a [`CasePrompt::Chat`] case
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
pub struct ChatMsg {
    pub role: String,
    pub content: String,
}

/// One probe case in a [`SuiteConfig`]; the defaults keep hand-written configs small
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
pub struct CaseSpec {
    /// Case name — the ptok sanity rule groups rows by it, so names must be unique
    pub name: String,
    pub prompt: CasePrompt,
    /// Generation cap for the probe request
    #[serde(default = "case_defaults::max_tokens")]
    pub max_tokens: u32,
    /// Whether this case's decode feeds the scored decode aggregate
    #[serde(default = "case_defaults::scored")]
    pub scored: bool,
    /// Per-probe timeout in seconds (a 32k-class prefill needs ~1800)
    #[serde(default = "case_defaults::timeout")]
    pub timeout: u64,
    /// Run once before the scored rounds, unscored (mmap/page-fault warm-up)
    #[serde(default)]
    pub warmup: bool,
    /// Case whose row supplies prefill + ttft for scoring. Default: the first
    /// scored non-warmup case. At most one may claim it.
    #[serde(default)]
    pub prefill_anchor: bool,
    /// Case the quick pruning gate samples. Default: the first scored non-warmup
    /// case. At most one may claim it.
    #[serde(default)]
    pub quick_anchor: bool,
    /// Relative weight of this case's decode in the scored aggregate: the pooled
    /// decode is the weighted mean of per-case means (Σ wᵢ·meanᵢ / Σ wᵢ). 0 = the
    /// case still runs and reports, but never moves the score. Default 1.0.
    #[serde(default = "case_defaults::weight")]
    pub weight: f64,
}

mod case_defaults {
    pub fn max_tokens() -> u32 {
        256
    }
    pub fn scored() -> bool {
        true
    }
    pub fn timeout() -> u64 {
        600
    }
    pub fn weight() -> f64 {
        1.0
    }
}

/// The probe suite definition: which cases to run, and optionally custom scoring
/// weights. Built-in default = the coding-agent suite ([`SuiteConfig::builtin`]);
/// `--suite <path>` loads a JSON file so a deployment can reshape the workload
/// without a rebuild.
///
/// ```json
/// {
///   "weights": [0.5, 0.3, 0.2],
///   "cases": [
///     { "name": "warmup", "prompt": { "kind": "single", "prompt": "hi" },
///       "max_tokens": 64, "scored": false, "warmup": true },
///     { "name": "code", "prompt": { "kind": "single", "prompt": "Write a function…" },
///       "max_tokens": 512, "quick_anchor": true },
///     { "name": "ctx-16k", "prompt": { "kind": "long", "records": 600,
///       "question": "Summarize the log." }, "max_tokens": 256,
///       "timeout": 1800, "prefill_anchor": true }
///   ]
/// }
/// ```
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
pub struct SuiteConfig {
    /// Custom scoring weights [ttft, decode, prefill], normalized to sum 1.0.
    /// Absent = the run's profile weights apply.
    #[serde(default)]
    pub weights: Option<[f64; 3]>,
    /// Probe cases. Absent or empty = the built-in suite.
    #[serde(default)]
    pub cases: Vec<CaseSpec>,
}

/// A case with its prompt materialized (nonce substituted) — one suite run
pub struct PreparedCase {
    pub name: String,
    pub msgs: Vec<(String, String)>,
    pub max_tokens: u32,
    pub timeout: u64,
    pub scored: bool,
    pub warmup: bool,
    pub prefill_anchor: bool,
    pub quick_anchor: bool,
    pub weight: f64,
}

/// One suite run's materialized cases plus the optional cold probe case
pub struct Materialized {
    pub cases: Vec<PreparedCase>,
    /// The built-in long-context case probed first (before warm-up), when the run
    /// asked for cold mode: the server's first generation carries the cold-start
    /// effects (--cold). Its prefill + ttft become the scoring anchor.
    pub cold: Option<PreparedCase>,
}

impl SuiteConfig {
    /// The built-in coding-agent suite (the historical fixed probes, byte-identical
    /// prompts: warmup, short-512, short-1024, long-32k, chat-8k).
    pub fn builtin() -> SuiteConfig {
        SuiteConfig {
            weights: None,
            cases: vec![
                CaseSpec {
                    name: "warmup".to_string(),
                    weight: 1.0,
                    prompt: CasePrompt::Single {
                        prompt: CODE_PROMPT.to_string(),
                    },
                    max_tokens: 64,
                    scored: false,
                    timeout: 600,
                    warmup: true,
                    prefill_anchor: false,
                    quick_anchor: false,
                },
                CaseSpec {
                    name: "short-512".to_string(),
                    weight: 1.0,
                    prompt: CasePrompt::Single {
                        prompt: CODE_PROMPT.to_string(),
                    },
                    max_tokens: 512,
                    scored: true,
                    timeout: 600,
                    warmup: false,
                    prefill_anchor: false,
                    quick_anchor: true,
                },
                CaseSpec {
                    name: "short-1024".to_string(),
                    weight: 1.0,
                    prompt: CasePrompt::Single {
                        prompt: CODE_PROMPT.to_string(),
                    },
                    max_tokens: 1024,
                    scored: true,
                    timeout: 600,
                    warmup: false,
                    prefill_anchor: false,
                    quick_anchor: false,
                },
                CaseSpec {
                    name: "long-32k".to_string(),
                    weight: 1.0,
                    prompt: CasePrompt::Long {
                        records: 1200,
                        question: CODE_PROMPT.to_string(),
                    },
                    max_tokens: 256,
                    scored: true,
                    // ~40k-token prefill at ~50-70 t/s under the ncmoe baseline takes
                    // 600-830s, and thermal throttling makes it slower — 1800s leaves
                    // a 2-3x margin; chat-8k's ~8k-token prefill is ~20x cheaper.
                    timeout: 1800,
                    warmup: false,
                    prefill_anchor: true,
                    quick_anchor: false,
                },
                CaseSpec {
                    name: "chat-8k".to_string(),
                    weight: 1.0,
                    prompt: CasePrompt::Chat {
                        system: builtin_chat_system(),
                        turns: 340,
                        messages: vec![
                            ChatMsg {
                                role: "user".to_string(),
                                content: "The tests in src/mod7.rs are failing after the refactor."
                                    .to_string(),
                            },
                            ChatMsg {
                                role: "assistant".to_string(),
                                content: "I'll look at the failing module first.".to_string(),
                            },
                            ChatMsg {
                                role: "user".to_string(),
                                content: "Run the failing tests and suggest the minimal fix. \
Answer in one short paragraph."
                                    .to_string(),
                            },
                        ],
                    },
                    max_tokens: 64,
                    scored: true,
                    timeout: 600,
                    warmup: false,
                    prefill_anchor: false,
                    quick_anchor: false,
                },
            ],
        }
    }

    pub fn load(path: &str) -> Result<SuiteConfig> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("failed to read suite config '{path}'"))?;
        serde_json::from_str(&text).with_context(|| {
            format!("suite config '{path}' is not valid JSON (schema: doc/tune-suite-config.md)")
        })
    }

    /// The configured cases, or the built-in suite when none are given
    fn cases_or_builtin(&self) -> Vec<CaseSpec> {
        if self.cases.is_empty() {
            SuiteConfig::builtin().cases
        } else {
            self.cases.clone()
        }
    }

    /// Case count of the effective suite (built-in when none are configured)
    pub fn case_count(&self) -> usize {
        self.cases_or_builtin().len()
    }

    /// Scoring weights: the config's "weights" (normalized) when present, else the
    /// profile's built-in weights.
    pub fn effective_weights(&self, profile: Profile) -> Result<Weights> {
        match self.weights {
            Some([t, d, p]) => Weights::normalized(t, d, p).with_context(|| {
                format!(
                    "suite config weights [{t}, {d}, {p}] — expected [ttft, decode, prefill], non-negative, sum > 0"
                )
            }),
            None => Ok(Weights::from_profile(profile)),
        }
    }

    /// Structural validation — run before any measurement so a broken config fails
    /// fast instead of after an hour of baseline runs.
    pub fn validate(&self) -> Result<()> {
        let cases = self.cases_or_builtin();
        let mut names: BTreeSet<&str> = BTreeSet::new();
        for c in &cases {
            if !names.insert(c.name.as_str()) {
                bail!("suite config: duplicate case name '{}'", c.name);
            }
            if c.warmup && (c.prefill_anchor || c.quick_anchor) {
                bail!(
                    "suite config: warm-up case '{}' cannot be an anchor",
                    c.name
                );
            }
            if !c.weight.is_finite() || c.weight < 0.0 {
                bail!(
                    "suite config: case '{}' weight {} is not a finite non-negative number",
                    c.name,
                    c.weight
                );
            }
            if let CasePrompt::Chat { messages, .. } = &c.prompt {
                if messages.is_empty() {
                    bail!("suite config: chat case '{}' has no messages", c.name);
                }
            }
        }
        if cases.iter().filter(|c| c.prefill_anchor).count() > 1 {
            bail!("suite config: more than one case claims prefill_anchor");
        }
        if cases.iter().filter(|c| c.quick_anchor).count() > 1 {
            bail!("suite config: more than one case claims quick_anchor");
        }
        if cases.iter().all(|c| !c.scored || c.warmup) {
            bail!("suite config: no scored non-warm-up case — nothing would be measured");
        }
        let scored_weight: f64 = cases
            .iter()
            .filter(|c| c.scored && !c.warmup)
            .map(|c| c.weight)
            .sum();
        if scored_weight <= 0.0 {
            bail!("suite config: scored cases' weights sum to zero — nothing would be scored");
        }
        Ok(())
    }

    /// Materialize the suite for one run: substitute the nonce, resolve anchor
    /// defaults, and optionally append the built-in cold probe case (`with_cold`).
    pub fn materialize(&self, with_cold: bool) -> Result<Materialized> {
        self.validate()?;
        let cases = self.cases_or_builtin();
        let nonce = run_nonce();
        let mut prepared: Vec<PreparedCase> = Vec::with_capacity(cases.len());
        for c in &cases {
            let msgs = match &c.prompt {
                CasePrompt::Single { prompt } => build_single(prompt, &nonce),
                CasePrompt::Long { records, question } => build_long(*records, question, &nonce),
                CasePrompt::Chat {
                    system,
                    turns,
                    messages,
                } => build_chat(system, *turns, messages, &nonce),
            };
            prepared.push(PreparedCase {
                name: c.name.clone(),
                msgs,
                max_tokens: c.max_tokens,
                timeout: c.timeout,
                scored: c.scored,
                warmup: c.warmup,
                prefill_anchor: c.prefill_anchor,
                quick_anchor: c.quick_anchor,
                weight: c.weight,
            });
        }
        // Anchor defaults: the first scored non-warm-up case serves both roles when
        // the config claims none (the built-in suite claims them explicitly).
        if let Some(i) = prepared.iter().position(|c| c.scored && !c.warmup) {
            if !prepared.iter().any(|c| c.prefill_anchor) {
                prepared[i].prefill_anchor = true;
            }
            if !prepared.iter().any(|c| c.quick_anchor) {
                prepared[i].quick_anchor = true;
            }
        }
        let cold = if with_cold {
            Some(PreparedCase {
                name: "cold".to_string(),
                msgs: build_long(COLD_FILLER_RECORDS, CODE_PROMPT, &nonce),
                max_tokens: 256,
                timeout: 1800,
                scored: false,
                warmup: false,
                prefill_anchor: false,
                quick_anchor: false,
                weight: 1.0,
            })
        } else {
            None
        };
        Ok(Materialized {
            cases: prepared,
            cold,
        })
    }
}

#[derive(Debug, Clone, Copy)]
struct ProbeRow {
    decode: Option<f64>,
    prefill: Option<f64>,
    /// First-token latency estimate: request wall time minus the server-side
    /// generation time (queue + prefill + overhead). None when no tokens were generated.
    ttft: Option<f64>,
    /// Prompt tokens the row's metrics window counted — the sanity key for
    /// [`filter_ptok_rows`]: contamination inflates it, a prefix-cache hit collapses it
    ptok: u64,
}

/// One scored case's decode numbers inside a suite run — the per-case breakdown
/// that lands in the report, the run JSON and the archive
#[derive(Debug, Clone, PartialEq)]
struct CaseMetrics {
    name: String,
    /// Weight this case carries in the pooled decode
    weight: f64,
    /// Mean decode of this case's valid rows
    decode: f64,
    /// Sample sd of this case's rows (0.0 when a single row)
    decode_sd: f64,
    decode_n: usize,
    /// Prefill/TTFT of the case's last row that processed a prompt (None when no
    /// row did — later identical-prompt reps are prefix-cache hits)
    prefill: Option<f64>,
    ttft: Option<f64>,
}

/// Aggregated result of one probe round
#[derive(Debug, Clone)]
struct Suite {
    decode: f64,
    prefill: f64,
    /// First-token latency on the anchor row (the prefill-anchor case; 0.0 =
    /// unavailable, treated as a neutral 1.0 ratio when scoring)
    ttft: f64,
    /// Pooled sample sd of all scored decode rows (spread reference; the CI is
    /// computed from [`Suite::per_case`] when present)
    decode_sd: f64,
    /// Number of scored decode samples behind decode / decode_sd
    decode_n: usize,
    /// Probe rows dropped by the ptok sanity rule while this suite ran
    ptok_dropped: usize,
    /// True when prefill/ttft came from the cold first-request probe (--cold)
    cold: bool,
    /// One entry per scored non-warm-up case that produced valid decode rows,
    /// in suite order. decode is the weighted mean of these entries' decodes.
    per_case: Vec<CaseMetrics>,
}

impl Suite {
    /// 95% confidence half-width of the decode mean. With a per-case breakdown:
    /// var = Σ (wᵢ/Σw)²·σᵢ²/nᵢ over the weighted mean, CI = 1.96·√var. Without
    /// one: the pooled 1.96·σ/√n — the significance rule the Python bench tool
    /// used to call non-overlapping CIs. 0.0 without samples.
    fn decode_ci95(&self) -> f64 {
        if !self.per_case.is_empty() {
            let wsum: f64 = self.per_case.iter().map(|c| c.weight).sum();
            if wsum > 0.0 {
                let var: f64 = self
                    .per_case
                    .iter()
                    .filter(|c| c.decode_n > 0)
                    .map(|c| {
                        let r = c.weight / wsum;
                        r * r * c.decode_sd * c.decode_sd / (c.decode_n as f64)
                    })
                    .sum();
                return 1.96 * var.sqrt();
            }
        }
        if self.decode_n == 0 {
            0.0
        } else {
            1.96 * self.decode_sd / (self.decode_n as f64).sqrt()
        }
    }

    fn score(&self, base: &Suite, w: &Weights) -> f64 {
        let dr = self.decode / base.decode;
        let pr = if base.prefill > 0.0 {
            self.prefill / base.prefill
        } else {
            1.0
        };
        // TTFT ratio is inverted — lower latency scores higher — and neutral
        // (1.0) when either side was not measured
        let tr = if self.ttft > 0.0 && base.ttft > 0.0 {
            base.ttft / self.ttft
        } else {
            1.0
        };
        w.ttft * tr + w.decode * dr + w.prefill * pr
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
    messages: &[Msg],
    max_tokens: u32,
    timeout_secs: u64,
) -> Result<ProbeRow> {
    let before = get_metrics(http, base).await.unwrap_or_default();
    let msgs: Vec<serde_json::Value> = messages
        .iter()
        .map(|(role, content)| serde_json::json!({"role": role, "content": content}))
        .collect();
    let payload = serde_json::json!({
        "messages": msgs,
        "max_tokens": max_tokens,
        "temperature": 0,
        "top_p": 0.8,
        "top_k": 20,
        "min_p": 0.0,
        "stream": false,
    });
    let t0 = std::time::Instant::now();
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
    // Wall time covers queue + prefill + generation + HTTP overhead (the /metrics fetches above/below are outside it)
    let wall = t0.elapsed().as_secs_f64();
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
        // TTFT estimate = wall − generation time: what remained before the first token
        ttft: if pred_s > 0.0 {
            Some((wall - pred_s).max(0.0))
        } else {
            None
        },
        ptok: ptok.max(0.0) as u64,
    })
}

/// Sample mean and sample standard deviation (n−1 denominator). sd = 0.0 when n < 2
/// (a single sample carries no spread information); (0.0, 0.0) when empty.
fn mean_sd(values: &[f64]) -> (f64, f64) {
    if values.is_empty() {
        return (0.0, 0.0);
    }
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    if values.len() < 2 {
        return (mean, 0.0);
    }
    let var = values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / (n - 1.0);
    (mean, var.sqrt())
}

/// Row-drop rule (ported from the Python cold-probe methodology): every probe of the
/// same case carries a near-identical prompt-token count (the nonce head changes a
/// few tokens at most), so a row whose ptok falls outside a 2× factor band around its
/// case's median caught something else in the metrics window — a concurrent request
/// (contamination inflates ptok) or a prefix-cache hit (ptok collapses). The median
/// is robust to a minority of bad rows; with a single round per case there is no
/// reference, so nothing is dropped. Returns the surviving rows (original order) and
/// the dropped count.
fn filter_ptok_rows(rows: &[(String, ProbeRow, bool)]) -> (Vec<(String, ProbeRow, bool)>, usize) {
    let mut by_case: HashMap<&str, Vec<u64>> = HashMap::new();
    for (name, row, _) in rows {
        by_case.entry(name.as_str()).or_default().push(row.ptok);
    }
    let mut medians: HashMap<&str, f64> = HashMap::new();
    for (name, pts) in &by_case {
        if pts.len() < 2 {
            continue;
        }
        let mut s = pts.clone();
        s.sort_unstable();
        let m = if s.len() % 2 == 1 {
            s[s.len() / 2] as f64
        } else {
            (s[s.len() / 2 - 1] + s[s.len() / 2]) as f64 / 2.0
        };
        medians.insert(name, m);
    }
    let mut kept = Vec::with_capacity(rows.len());
    let mut dropped = 0usize;
    for (name, row, scored) in rows {
        let med = medians.get(name.as_str()).copied().unwrap_or(0.0);
        let inside = med <= 0.0 || (row.ptok as f64 >= med / 2.0 && row.ptok as f64 <= med * 2.0);
        if inside {
            kept.push((name.clone(), *row, *scored));
        } else {
            dropped += 1;
        }
    }
    (kept, dropped)
}

/// Measurement settings for one tune run: which suite definition, cold-anchor mode,
/// and the adaptive-rounds CI95 target (0.0 = off). Threaded from run_tune through
/// Search into every trial.
#[derive(Debug, Clone)]
pub struct MeasurePlan {
    pub suite: SuiteConfig,
    pub cold: bool,
    pub ci_target: f64,
}

/// Probe order within a suite: forward on even rounds, reversed on odd rounds.
/// Alternating cancels a monotonic drift gradient (thermal soak) across consecutive
/// rounds — a within-suite analogue of the bench tool's A/B alternation — instead
/// of loading it onto whichever cases happen to run late. Aggregation is
/// order-insensitive, so only probe order changes.
fn case_order(round: usize, n: usize) -> Vec<usize> {
    if round % 2 == 1 {
        (0..n).rev().collect()
    } else {
        (0..n).collect()
    }
}

/// Relative CI95 half-width of the mean (CI95 / mean) — the adaptive-rounds stopping
/// signal. INFINITY without ≥2 samples or a non-positive mean (never "good enough",
/// so rounds run to the cap).
fn rel_ci95(values: &[f64]) -> f64 {
    if values.len() < 2 {
        return f64::INFINITY;
    }
    let (m, sd) = mean_sd(values);
    if m <= 0.0 {
        return f64::INFINITY;
    }
    1.96 * sd / m / (values.len() as f64).sqrt()
}

/// Statistical prune rule: a candidate is cut only when its quick decode is
/// decisively below the line — the CI95 upper bound under it. One sample carries no
/// spread (sd = 0), so the first probe falls back to the point estimate; from the
/// second on, a borderline candidate survives to the full suite instead of being
/// killed by noise. The asymmetry is deliberate: a false kill destroys a good
/// candidate's evidence, a false survival only costs probe time.
fn decisively_below(mean: f64, sd: f64, n: usize, line: f64) -> bool {
    let ci = if n >= 2 {
        1.96 * sd / (n as f64).sqrt()
    } else {
        0.0
    };
    mean + ci < line
}

/// Run the full probe suite against a live trial server. With plan.ci_target > 0,
/// rounds continue past reps until the pooled relative decode CI95 is within the
/// target (capped at +MAX_EXTRA_ROUNDS); extra rounds are cheap because identical
/// prompts hit the prefix cache (decode-only, no re-prefill). 0.0 = fixed-reps,
/// the historical behavior.
///
/// Rows whose ptok disagrees with its case's median by more than 2× are dropped
/// before aggregation ([`filter_ptok_rows`]); the decode aggregate carries its
/// sample sd and n for CI95 reporting. The prefill/ttft anchor is the prefill-
/// anchor case's last row that actually processed a prompt (prefill Some): later
/// identical-prompt reps are prefix-cache hits and must not overwrite a real
/// measurement with zeros.
async fn run_suite(
    http: &reqwest::Client,
    base: &str,
    plan: &MeasurePlan,
    reps: usize,
) -> Result<Suite> {
    let mat = plan.suite.materialize(plan.cold)?;
    // Cold probe (full runs only): the server's first generation — mmap page faults
    // and graph compilation land inside it. When it yields a prefill, it becomes
    // the prefill/ttft anchor; its decode stays out of the scored pool (the warm
    // decode aggregate is the scoring reference).
    let mut cold_row: Option<ProbeRow> = None;
    if let Some(c) = &mat.cold {
        let row = probe(http, base, &c.msgs, c.max_tokens, c.timeout).await?;
        if row.prefill.is_some() {
            cold_row = Some(row);
        }
    }
    // Warm-up (unscored): mmap page faults and graph compilation on the first generation would pollute the measurements
    if let Some(w) = mat.cases.iter().find(|c| c.warmup) {
        probe(http, base, &w.msgs, w.max_tokens, w.timeout).await?;
    }
    // Collect every row first (round-major, zig-zag order); the ptok sanity pass
    // then drops contaminated / cache-hit rows before anything is aggregated.
    let mut collected: Vec<(String, ProbeRow, bool)> = Vec::new();
    let min_rounds = reps.max(1);
    let cap = min_rounds
        + if plan.ci_target > 0.0 {
            MAX_EXTRA_ROUNDS
        } else {
            0
        };
    let mut round = 0usize;
    loop {
        for idx in case_order(round, mat.cases.len()) {
            let c = &mat.cases[idx];
            let row = probe(http, base, &c.msgs, c.max_tokens, c.timeout).await?;
            collected.push((c.name.clone(), row, c.scored));
        }
        round += 1;
        if round >= cap || plan.ci_target <= 0.0 {
            break;
        }
        let vals: Vec<f64> = collected
            .iter()
            .filter(|(_, _, scored)| *scored)
            .filter_map(|(_, r, _)| r.decode)
            .collect();
        if rel_ci95(&vals) <= plan.ci_target {
            break;
        }
    }
    let (collected, dropped) = filter_ptok_rows(&collected);
    let mut scored_decode: Vec<f64> = Vec::new();
    let mut anchor_prefill: Option<f64> = None;
    let mut anchor_ttft: Option<f64> = None;
    let anchor_name = mat
        .cases
        .iter()
        .find(|c| c.prefill_anchor)
        .map(|c| c.name.clone())
        .unwrap_or_default();
    for (name, row, scored) in &collected {
        if let Some(d) = row.decode {
            if *scored {
                scored_decode.push(d);
            }
            if name == &anchor_name && row.prefill.is_some() {
                anchor_prefill = row.prefill;
                anchor_ttft = row.ttft;
            }
        }
    }
    if scored_decode.is_empty() {
        bail!("all probes failed (no valid decode)");
    }
    // Per-case breakdown: one entry per scored non-warm-up case with valid rows,
    // in suite order. Prefill/TTFT per case = its last row that processed a prompt.
    let mut per_case: Vec<CaseMetrics> = Vec::new();
    for c in mat.cases.iter().filter(|c| c.scored && !c.warmup) {
        let vals: Vec<f64> = collected
            .iter()
            .filter(|(n, _, _)| n == &c.name)
            .filter_map(|(_, r, _)| r.decode)
            .collect();
        if vals.is_empty() {
            continue;
        }
        let (mean, sd) = mean_sd(&vals);
        let last = collected
            .iter()
            .filter(|(n, _, _)| n == &c.name)
            .rev()
            .find(|(_, r, _)| r.prefill.is_some())
            .map(|(_, r, _)| (r.prefill, r.ttft));
        per_case.push(CaseMetrics {
            name: c.name.clone(),
            weight: c.weight,
            decode: mean,
            decode_sd: sd,
            decode_n: vals.len(),
            prefill: last.map(|(p, _)| p.unwrap_or(0.0)),
            ttft: last.map(|(_, t)| t.unwrap_or(0.0)),
        });
    }
    if per_case.is_empty() {
        bail!("all probes failed (no valid decode)");
    }
    // Aggregate: decode = weighted mean of the per-case means (weights sum to 0 →
    // plain mean); decode_sd stays pooled as the spread reference; prefill and ttft
    // come from the cold probe's row when cold mode produced one, else the anchor
    let wsum: f64 = per_case.iter().map(|c| c.weight).sum();
    let decode = if wsum > 0.0 {
        per_case.iter().map(|c| c.weight * c.decode).sum::<f64>() / wsum
    } else {
        per_case.iter().map(|c| c.decode).sum::<f64>() / (per_case.len() as f64)
    };
    let (_, decode_sd) = mean_sd(&scored_decode);
    let (prefill, ttft, cold) = match cold_row {
        Some(r) => (r.prefill.unwrap_or(0.0), r.ttft.unwrap_or(0.0), true),
        None => (
            anchor_prefill.unwrap_or(0.0),
            anchor_ttft.unwrap_or(0.0),
            false,
        ),
    };
    Ok(Suite {
        decode,
        prefill,
        ttft,
        decode_sd,
        decode_n: scored_decode.len(),
        ptok_dropped: dropped,
        cold,
        per_case,
    })
}

/// The quick pruning gate: warm-up once, then sample the quick-anchor case up to
/// QUICK_GATE_MAX_REPS times, stopping early when the verdict is decided (decisively
/// below the line → prune; point estimate already at/above it → survive). Returns
/// the gate's Suite (decode mean ± spread of the samples; prefill/ttft from the
/// last row — quick rows are prefix-cache hits after the warm-up, so those fields
/// are ~zero and unused for scoring) and the prune flag. The ptok sanity rule does
/// not apply here: every sample is the same prompt (median ≈ 0 → the rule would
/// stand down anyway).
async fn run_quick_gate(
    http: &reqwest::Client,
    base: &str,
    plan: &MeasurePlan,
    base_decode: f64,
    threshold: f64,
) -> Result<(Suite, bool)> {
    let mat = plan.suite.materialize(false)?;
    let line = base_decode * threshold;
    if let Some(w) = mat.cases.iter().find(|c| c.warmup) {
        probe(http, base, &w.msgs, w.max_tokens, w.timeout).await?;
    }
    let anchor = mat
        .cases
        .iter()
        .find(|c| c.quick_anchor)
        .ok_or_else(|| anyhow!("suite config has no quick-anchor case"))?;
    let mut samples: Vec<f64> = Vec::new();
    let mut last = ProbeRow {
        decode: None,
        prefill: None,
        ttft: None,
        ptok: 0,
    };
    let mut pruned = false;
    for _ in 0..QUICK_GATE_MAX_REPS {
        let row = probe(http, base, &anchor.msgs, anchor.max_tokens, anchor.timeout).await?;
        last = row;
        if let Some(d) = row.decode {
            samples.push(d);
        }
        if samples.is_empty() {
            continue; // metrics missing so far — keep sampling
        }
        let (mean, sd) = mean_sd(&samples);
        if decisively_below(mean, sd, samples.len(), line) {
            pruned = true;
            break;
        }
        if mean >= line {
            break; // point estimate already clears the line → cannot be pruned
        }
    }
    if samples.is_empty() {
        bail!("all quick probes failed (no valid decode)");
    }
    let (decode, decode_sd) = mean_sd(&samples);
    Ok((
        Suite {
            decode,
            prefill: last.prefill.unwrap_or(0.0),
            ttft: last.ttft.unwrap_or(0.0),
            decode_sd,
            decode_n: samples.len(),
            ptok_dropped: 0,
            cold: false,
            // Single-entry breakdown so the gate's Suite keeps the same shape as a
            // full run's (CI formula reduces to 1.96·σ/√n either way)
            per_case: vec![CaseMetrics {
                name: anchor.name.clone(),
                weight: anchor.weight,
                decode,
                decode_sd,
                decode_n: samples.len(),
                prefill: last.prefill,
                ttft: last.ttft,
            }],
        },
        pruned,
    ))
}

// ───────────────────────── Canary probes (P4 quality layer) ─────────────────────────

/// Fixed canary prompts: temp 0, fixed seed; the output text is compared against the
/// baseline outputs for quality drift. Short prompts and short generations keep the
/// per-trial cost to a few seconds (the suite's 32k prefill is the expensive part).
const CANARY_PROMPTS: &[&str] = &[
    "Count from 1 to 20, one number per line, nothing else.",
    "Write a one-line Python function that returns the sum of a list of integers. Code only.",
    "List the seven days of the week in order as a JSON array. Output only the array.",
];

/// Fixed generation length for canaries — long enough to expose drift, short to stay cheap.
const CANARY_MAX_TOKENS: u32 = 128;

/// One canary generation: the probe() counterpart that parses the assistant text.
async fn canary_generate(http: &reqwest::Client, base: &str, prompt: &str) -> Result<String> {
    let payload = serde_json::json!({
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": CANARY_MAX_TOKENS,
        "temperature": 0,
        "seed": 1234,
        "stream": false,
    });
    let resp = http
        .post(format!("{base}/v1/chat/completions"))
        .header(reqwest::header::CONTENT_TYPE, "application/json")
        .body(payload.to_string())
        .timeout(Duration::from_secs(300))
        .send()
        .await
        .context("canary generation failed")?
        .error_for_status()
        .context("canary generation returned non-2xx")?;
    let body = resp
        .text()
        .await
        .context("failed to read canary response")?;
    let v: serde_json::Value =
        serde_json::from_str(&body).context("canary response is not JSON")?;
    v["choices"][0]["message"]["content"]
        .as_str()
        .map(str::to_string)
        .context("canary response has no message content")
}

/// Run all canaries; the first failure aborts the rest (an empty vec = no quality
/// evidence, which degrades the gate to inactive rather than failing the trial).
async fn run_canaries(http: &reqwest::Client, base: &str) -> Vec<String> {
    let mut out = Vec::new();
    for p in CANARY_PROMPTS {
        match canary_generate(http, base, p).await {
            Ok(t) => out.push(t),
            Err(_) => break,
        }
    }
    out
}

/// Token consistency: longest common prefix of whitespace tokens over the shorter
/// output; 1.0 = identical prefix, 0.0 = diverge at the first token (or one side empty).
/// Greedy decoding amplifies tiny numerical differences into early divergence, so this
/// is a drift indicator, not a quality score — see QUALITY_MIN_CONSISTENCY.
fn token_consistency(a: &str, b: &str) -> f64 {
    let ta: Vec<&str> = a.split_whitespace().collect();
    let tb: Vec<&str> = b.split_whitespace().collect();
    if ta.is_empty() && tb.is_empty() {
        return 1.0;
    }
    if ta.is_empty() || tb.is_empty() {
        return 0.0;
    }
    let n = ta.len().min(tb.len());
    let mut i = 0;
    while i < n && ta[i] == tb[i] {
        i += 1;
    }
    i as f64 / n as f64
}

/// Mean canary consistency vs the baseline outputs; None when either side has no
/// output (canary failure or baseline not captured) → quality unmeasured.
fn canary_consistency(trial: &[String], base_outputs: &[String]) -> Option<f64> {
    let n = trial.len().min(base_outputs.len());
    if n == 0 {
        return None;
    }
    let sum: f64 = (0..n)
        .map(|i| token_consistency(&trial[i], &base_outputs[i]))
        .sum();
    Some(sum / n as f64)
}

/// Whether the combo changes a knob that alters numerical behavior vs the baseline —
/// KV quantization (ctk/ctv) or the expert-offload boundary (ncmoe). Those two must
/// pass the quality gate (design doc §3.4); other knobs only get the drift mark.
fn touches_quality_sensitive(
    combo: &[(String, String)],
    base_params: &BTreeMap<String, String>,
) -> bool {
    ["ctk", "ctv", "ncmoe"].iter().any(|k| {
        combo
            .iter()
            .any(|(ck, cv)| ck == k && base_params.get(*k).map(String::as_str) != Some(cv.as_str()))
    })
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

// Same line shape manager.rs parses from serving logs:
// speculative decoding: draft acceptance = 0.578 (  519 accepted /   898 generated), mean len =  2.16
static RE_DRAFT: OnceLock<regex::Regex> = OnceLock::new();

/// Last draft acceptance rate (0..1) in the trial's log ring — llama-server prints
/// the line after each generation, so the tail holds the most recent probe's rate.
/// None when no draft model ran or no matching line survived the ring buffer.
fn last_draft_acceptance(log: &Arc<Mutex<VecDeque<String>>>) -> Option<f64> {
    let re = RE_DRAFT.get_or_init(|| {
        regex::Regex::new(
            r"draft acceptance =\s*([\d.]+)\s*\(\s*\d+\s*accepted\s*/\s*\d+\s*generated\)",
        )
        .unwrap()
    });
    let g = log.lock().unwrap_or_else(|p| p.into_inner());
    g.iter()
        .rev()
        .find_map(|l| re.captures(l).and_then(|c| c[1].parse::<f64>().ok()))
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

/// Result of one trial. pruned=true means it was cut during the quick-probe stage (only the quick suite ran, no canaries).
#[derive(Debug, Clone)]
struct TrialResult {
    suite: Suite,
    load_wall_secs: f64,
    peak_mib: u64,
    /// Ambient GPU memory used right before this trial spawned (None without
    /// nvidia-smi). `peak − idle` is the trial's incremental footprint; the raw
    /// peak alone carries whatever was resident before it.
    idle_mib: Option<u64>,
    pruned: bool,
    /// Canary outputs at temp 0 (P4); empty = no quality evidence (pruned or canary failure)
    canary: Vec<String>,
    /// Draft acceptance rate from the server log (§3.4 quality proxy); None without a draft model
    draft_accept: Option<f64>,
}

/// One trial: spawn → (with a gate set, run the quick gate first and prune on a
/// decisive miss) → kill. The server process is always stopped before the result
/// or error is returned, win or lose.
async fn run_trial(
    cmd_raw: &str,
    port: u16,
    health_timeout: u64,
    reps: usize,
    gate: Option<f64>,
    base_decode: f64,
    plan: &MeasurePlan,
) -> Result<TrialResult> {
    let t_load = std::time::Instant::now();
    let (prog, args) = prepare_tokens(cmd_raw, port)?;
    // Idle baseline before the spawn: peak alone conflates ambient residency with
    // the trial's own footprint (see TrialResult::idle_mib)
    let idle_mib = crate::manager::query_nvidia_smi()
        .await
        .and_then(|g| g.mem_used_mb);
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
            let (q, pruned) = run_quick_gate(&http, &base, plan, base_decode, threshold).await?;
            if pruned {
                return Ok((q, true));
            }
            let full = run_suite(&http, &base, plan, reps).await?;
            Ok((full, false))
        } else {
            let full = run_suite(&http, &base, plan, reps).await?;
            Ok((full, false))
        }
    }
    .await;

    // Canaries only when the suite succeeded and the trial wasn't pruned — a pruned
    // candidate never reaches scoring, so its quality evidence would be wasted time.
    // Must run before stop(): the server has to be alive.
    let canary = match &res {
        Ok((_, false)) => run_canaries(&http, &base).await,
        _ => Vec::new(),
    };

    stop.store(true, Ordering::Relaxed);
    trial.stop().await;
    let peak_mib = peak.load(Ordering::Relaxed);
    let (suite, pruned) =
        res.map_err(|e| e.context(format!("probe failed\nlog tail:\n{}", log_tail(&trial.log))))?;
    Ok(TrialResult {
        suite,
        load_wall_secs: t_load.elapsed().as_secs_f64(),
        peak_mib,
        idle_mib,
        pruned,
        canary,
        // The log ring survives stop(); the reader task ends when the pipes close
        draft_accept: last_draft_acceptance(&trial.log),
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

/// Search leverage order (P3): knobs whose change moves the score most are swept
/// first by the coordinate descent. Knobs outside this list sort last (alphabetically).
const KNOB_LEVERAGE: &[&str] = &[
    "ncmoe",
    "ub",
    "spec-draft-n-max",
    "ctk",
    "ctv",
    "t",
    "ngl",
    "b",
    "moe-cache-mib",
    "spec-type",
    "fa",
    "lm",
    "tb",
    "c",
    "ot",
];

/// Sort position of a knob: its leverage rank, unknown knobs last (then by name).
fn leverage_rank(name: &str) -> (usize, String) {
    (
        KNOB_LEVERAGE
            .iter()
            .position(|&n| n == name)
            .unwrap_or(usize::MAX),
        name.to_string(),
    )
}

/// Automatic candidates when no --tune is given: only knobs already present in cmd
/// get values near their current setting, in leverage order (ncmoe first — the
/// biggest win); if none of the auto-searchable knobs is present, error out and
/// ask for explicit specs.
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
    // spec-draft-n-max: −1 / current / +1 (0 disables the draft model)
    if let Some(v) =
        tuner::find_flag_value(tokens, "spec-draft-n-max").and_then(|s| s.parse::<i64>().ok())
    {
        let mut set = BTreeSet::new();
        for d in [-1i64, 0, 1] {
            if v + d >= 0 {
                set.insert(v + d);
            }
        }
        knobs.push(Knob {
            name: "spec-draft-n-max".into(),
            choices: set.iter().map(|n| n.to_string()).collect(),
        });
    }
    // t: thread count ± 2/4 (decode speed follows the core count on a loaded box)
    if let Some(v) = tuner::find_flag_value(tokens, "t").and_then(|s| s.parse::<i64>().ok()) {
        let mut set = BTreeSet::new();
        for d in [-4i64, -2, 0, 2, 4] {
            if v + d >= 1 {
                set.insert(v + d);
            }
        }
        knobs.push(Knob {
            name: "t".into(),
            choices: set.iter().map(|n| n.to_string()).collect(),
        });
    }
    // ngl: GPU layers ± 4/8 (the VRAM/speed trade-off axis)
    if let Some(v) = tuner::find_flag_value(tokens, "ngl").and_then(|s| s.parse::<i64>().ok()) {
        let mut set = BTreeSet::new();
        for d in [-8i64, -4, 0, 4, 8] {
            if v + d >= 0 {
                set.insert(v + d);
            }
        }
        knobs.push(Knob {
            name: "ngl".into(),
            choices: set.iter().map(|n| n.to_string()).collect(),
        });
    }
    knobs.sort_by_key(|k| leverage_rank(&k.name));
    knobs
}

// ───────────────────────── VRAM sampling / idle check ─────────────────────────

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

// ───────────────────────── Structured search (P3) ─────────────────────────

/// Feasibility pre-check inputs: the GGUF, the archive calibration, and the card total.
/// Built once per tune run; without any of them the pre-check is inert.
struct Precheck {
    info: GgufInfo,
    calib: Calibration,
    gpu_total: u64,
    /// VRAM guard band under the card limit (--vram-margin)
    margin: u64,
}

/// Outcome of one search round. consumed=false → no trial slot was used (dedup or
/// pre-check skip); feasible=true → the candidate ran and produced a valid suite.
#[derive(Debug, Clone, Copy)]
struct RoundRes {
    consumed: bool,
    feasible: bool,
}

type Best = (f64, Vec<(String, String)>, TrialResult);

/// Search state shared across the warm-start / ncmoe-scan / descent phases: the
/// dedup set, the best-so-far, the archive records, the drift factor and the round
/// counter live here so every phase drives the same trial runner.
struct Search {
    config_path: String,
    model: String,
    cmd_raw: String,
    base: Suite,
    /// Normalized scoring weights (profile or suite-config override): every score
    /// uses these
    weights: Weights,
    /// Measurement settings (suite definition, cold mode, CI target) for every trial
    plan: MeasurePlan,
    gpu_total: Option<u64>,
    /// VRAM guard band under the card limit (--vram-margin)
    vram_margin: u64,
    health_timeout: u64,
    reps: usize,
    port_start: u16,
    budget: usize,
    precheck: Option<Precheck>,
    /// Canonical params of the baseline cmd (the pre-check overlays combo values on it)
    base_params: BTreeMap<String, String>,
    tried: BTreeSet<String>,
    best: Option<Best>,
    records: Vec<serde_json::Value>,
    drift: Option<f64>,
    control_done: bool,
    /// Consumed trial slots (dedup hits and pre-check skips don't count)
    round: usize,
    /// Baseline knob combo (the control round's combo); None when a knob has no
    /// current value in cmd → no control round is inserted
    ctrl_combo: Option<Vec<(String, String)>>,
    force_control_at: Option<usize>,
    /// Baseline canary outputs (from the scoring-reference run, P4); empty =
    /// quality unmeasured → the gate is inactive and consistency stays None
    base_outputs: Vec<String>,
}

impl Search {
    /// Predicted VRAM peak (MiB) of a candidate combo, ignoring the ran-proof (pure
    /// prediction). None when no prediction is possible (no GGUF / no -c / no GPU total).
    fn predict_only(&self, combo: &[(String, String)]) -> Option<u64> {
        let pc = self.precheck.as_ref()?;
        let mut params = self.base_params.clone();
        for (k, v) in combo {
            params.insert(k.clone(), v.clone());
        }
        calibration::predict_peak_mib(&pc.info, &params, &pc.calib)
    }

    /// Whether the pre-check lets this combo through: no prediction, an archive event
    /// that ran an equally demanding config (ran-proof), or a predicted peak under
    /// the wall. The ran-proof overrides the prediction — measurement beats estimate.
    fn precheck_ok(&self, combo: &[(String, String)]) -> bool {
        match self.precheck.as_ref() {
            Some(pc) => precheck_ok(pc, &self.base_params, combo),
            None => true,
        }
    }

    /// Run one search round: dedup, control substitution, pre-check skip, the trial
    /// itself, archive recording, best tracking. This is the old random-loop body,
    /// now driven by structured candidates instead of random draws.
    async fn run(&mut self, combo: Vec<(String, String)>, is_control: bool) -> Result<RoundRes> {
        let mut combo = combo;
        let mut is_control = is_control;
        // Control substitution: a combo equal to the baseline is the control round;
        // otherwise force one at the midpoint (drift calibration).
        if let Some(ctrl) = &self.ctrl_combo {
            if !is_control && &combo == ctrl {
                is_control = true;
            } else if self.force_control_at == Some(self.round)
                && !self.control_done
                && !self.tried.contains(&key_of(ctrl))
            {
                combo = ctrl.clone();
                is_control = true;
            }
        }
        let key = key_of(&combo);
        if !self.tried.insert(key.clone()) {
            return Ok(RoundRes {
                consumed: false,
                feasible: false,
            });
        }
        let params: HashMap<String, String> = combo.iter().cloned().collect();
        // Feasibility pre-check (P3): predicted at/over the wall → skip the spawn
        // entirely (saves the ~20s load + probe round); the ran-proof overrides.
        if !is_control && !self.precheck_ok(&combo) {
            let predicted = self
                .predict_only(&combo)
                .unwrap_or_else(|| self.gpu_total.unwrap_or(0));
            println!(
                "[skip {:>2}] {key} predicted peak {predicted} MiB at the wall ({} MiB); not spawned",
                self.round + 1,
                self.gpu_total.unwrap_or(0)
            );
            record_trial(
                &self.config_path,
                &self.model,
                &apply_combo(&self.cmd_raw, &combo),
                archive::Outcome::Fail,
                None,
                None,
                self.gpu_total,
                Some(&format!(
                    "pre-check: predicted peak {predicted} MiB within {} MiB of the wall; not spawned",
                    self.vram_margin
                )),
            );
            self.records.push(serde_json::json!({
                "i": self.round + 1, "params": params, "outcome": "skipped",
                "score": BAD_SCORE, "predicted_peak_mib": predicted,
            }));
            return Ok(RoundRes {
                consumed: false,
                feasible: false,
            });
        }
        // The trial must actually run its own candidate: apply the combo to the
        // baseline cmd here. A control round's combo equals the baseline values,
        // so this reproduces cmd_raw unchanged.
        let trial_cmd = apply_combo(&self.cmd_raw, &combo);
        let i = self.round;
        if is_control {
            print!(
                "[control {:>2}/{}] {key} (baseline control round)... ",
                i + 1,
                self.budget
            );
        } else {
            print!("[trial {:>2}/{}] {key} ... ", i + 1, self.budget);
        }
        std::io::Write::flush(&mut std::io::stdout()).ok();

        let gate = if is_control {
            None
        } else if self.round >= FULL_WARMUP_TRIALS && self.best.is_some() {
            Some(PRUNE_RATIO)
        } else {
            None
        };
        let t0 = std::time::Instant::now();
        let port = alloc_free_port(self.port_start)?;
        let res = match run_trial(
            &trial_cmd,
            port,
            self.health_timeout,
            self.reps,
            gate,
            self.base.decode,
            &self.plan,
        )
        .await
        {
            Ok(tr) if tr.pruned => {
                let ratio = tr.suite.decode / self.base.decode;
                let ci = if tr.suite.decode_n >= 2 {
                    1.96 * tr.suite.decode_sd / (tr.suite.decode_n as f64).sqrt()
                } else {
                    0.0
                };
                let upper_ratio = (tr.suite.decode + ci) / self.base.decode;
                println!(
                    "✗ pruned (quick decode ratio {ratio:.2}, CI95 upper {upper_ratio:.2} < {PRUNE_RATIO})"
                );
                record_trial(
                    &self.config_path,
                    &self.model,
                    &trial_cmd,
                    archive::Outcome::Pruned,
                    Some(&tr),
                    None,
                    self.gpu_total,
                    Some(&format!(
                        "pruned: quick decode CI95 upper {upper_ratio:.2} < {PRUNE_RATIO} (mean ratio {ratio:.2}, n={})",
                        tr.suite.decode_n
                    )),
                );
                self.records.push(serde_json::json!({
                    "i": i + 1, "params": params, "outcome": "pruned",
                    "score": BAD_SCORE, "quick_decode_ratio": ratio,
                    "quick_decode_ci_upper": upper_ratio,
                    "secs": (t0.elapsed().as_secs_f64() * 10.0).round() / 10.0,
                }));
                RoundRes {
                    consumed: true,
                    feasible: true,
                }
            }
            Ok(tr) if at_vram_wall(tr.peak_mib, self.gpu_total, self.vram_margin) => {
                println!(
                    "✗ peak VRAM {} MiB at the wall (limit {} MiB); scored as a loss",
                    tr.peak_mib,
                    self.gpu_total.unwrap_or(0)
                );
                record_trial(
                    &self.config_path,
                    &self.model,
                    &trial_cmd,
                    archive::Outcome::Fail,
                    Some(&tr),
                    canary_consistency(&tr.canary, &self.base_outputs),
                    self.gpu_total,
                    Some(&format!(
                        "vram wall: peak {} MiB within {} MiB of {} MiB total",
                        tr.peak_mib,
                        self.vram_margin,
                        self.gpu_total.unwrap_or(0)
                    )),
                );
                self.records.push(serde_json::json!({
                    "i": i + 1, "params": params, "outcome": "vram_wall", "score": BAD_SCORE,
                    "peak_mem_mb": tr.peak_mib,
                    "secs": (t0.elapsed().as_secs_f64() * 10.0).round() / 10.0,
                }));
                RoundRes {
                    consumed: true,
                    feasible: false,
                }
            }
            Ok(tr) if is_control => {
                let d = tr.suite.score(&self.base, &self.weights);
                self.drift = Some(d);
                self.control_done = true;
                println!("✓ control round: score={d:.3} = environment drift factor; later scores are divided by it");
                record_trial(
                    &self.config_path,
                    &self.model,
                    &trial_cmd,
                    archive::Outcome::Ok,
                    Some(&tr),
                    canary_consistency(&tr.canary, &self.base_outputs),
                    self.gpu_total,
                    Some("control round (drift factor)"),
                );
                self.records.push(serde_json::json!({"i": i + 1, "params": params, "outcome": "control", "score": d, "peak_mem_mb": tr.peak_mib}));
                RoundRes {
                    consumed: true,
                    feasible: true,
                }
            }
            Ok(tr) => {
                let raw = tr.suite.score(&self.base, &self.weights);
                let score = raw / self.drift.unwrap_or(1.0);
                // Grab display values first; best moves tr later
                let decode_tps = (tr.suite.decode * 10.0).round() / 10.0;
                let prefill_tps = (tr.suite.prefill * 10.0).round() / 10.0;
                let ttft_secs = (tr.suite.ttft * 10.0).round() / 10.0;
                let draft_accept = tr.draft_accept;
                let peak_mib = tr.peak_mib;
                // P4 quality gate: canary consistency vs the baseline outputs. KV
                // quantization / ncmoe-boundary changes alter numerical behavior —
                // drift past the threshold makes the candidate ineligible for best
                // (the measurement is still archived; it is just never applied).
                let consistency = canary_consistency(&tr.canary, &self.base_outputs);
                let drift_q = consistency.filter(|&q| q < tuner::QUALITY_MIN_CONSISTENCY);
                let gated =
                    drift_q.is_some() && touches_quality_sensitive(&combo, &self.base_params);
                let quality_note = match (consistency, gated) {
                    (Some(q), true) => format!("  quality={q:.2} DRIFT"),
                    (Some(q), false) => format!("  quality={q:.2}"),
                    (None, _) => String::new(),
                };
                let draft_note = draft_accept
                    .map(|a| format!("  draft={a:.2}"))
                    .unwrap_or_default();
                println!(
                    "✓ score={score:.3}  decode={decode_tps} t/s ({:.2}x)  prefill={prefill_tps} t/s ({:.2}x)  ttft={ttft_secs}s{draft_note}  peak VRAM={} MiB  {:.0}s{quality_note}",
                    tr.suite.decode / self.base.decode,
                    tr.suite.prefill / self.base.prefill,
                    peak_mib,
                    t0.elapsed().as_secs_f64(),
                );
                if tr.suite.ptok_dropped > 0 {
                    println!(
                        "       (dropped {} probe rows: ptok outside 2x of its case median — contaminated window or cache hit)",
                        tr.suite.ptok_dropped
                    );
                }
                if gated {
                    let q = drift_q.unwrap_or(0.0);
                    println!(
                        "       ✗ quality drift {q:.2} < {} — ineligible for best (KV quantization / ncmoe boundary changed)",
                        tuner::QUALITY_MIN_CONSISTENCY
                    );
                    record_trial(
                        &self.config_path,
                        &self.model,
                        &trial_cmd,
                        archive::Outcome::Fail,
                        Some(&tr),
                        consistency,
                        self.gpu_total,
                        Some(&format!(
                            "quality drift: canary consistency {q:.2} < {} (KV quantization / ncmoe boundary changed)",
                            tuner::QUALITY_MIN_CONSISTENCY
                        )),
                    );
                    self.records.push(serde_json::json!({
                        "i": i + 1, "params": params, "outcome": "quality_drift",
                        "score": score, "consistency": q,
                        "decode_tps": decode_tps,
                        "prefill_tps": prefill_tps,
                        "ttft_secs": ttft_secs,
                        "draft_accept": draft_accept,
                        "peak_mem_mb": peak_mib,
                        "secs": (t0.elapsed().as_secs_f64() * 10.0).round() / 10.0,
                    }));
                } else {
                    record_trial(
                        &self.config_path,
                        &self.model,
                        &trial_cmd,
                        archive::Outcome::Ok,
                        Some(&tr),
                        consistency,
                        self.gpu_total,
                        None,
                    );
                    let better = self
                        .best
                        .as_ref()
                        .map(|(bs, _, _)| score > *bs)
                        .unwrap_or(true);
                    if better {
                        println!("       ↑ new best");
                        self.best = Some((score, combo, tr));
                    }
                    self.records.push(serde_json::json!({
                        "i": i + 1, "params": params, "outcome": "ok", "score": score,
                        "raw_score": raw,
                        "decode_tps": decode_tps,
                        "prefill_tps": prefill_tps,
                        "ttft_secs": ttft_secs,
                        "draft_accept": draft_accept,
                        "consistency": consistency,
                        "peak_mem_mb": peak_mib,
                        "secs": (t0.elapsed().as_secs_f64() * 10.0).round() / 10.0,
                    }));
                }
                RoundRes {
                    consumed: true,
                    feasible: true,
                }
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
                    &self.config_path,
                    &self.model,
                    &trial_cmd,
                    outcome,
                    None,
                    None,
                    self.gpu_total,
                    Some(&first_line),
                );
                self.records.push(serde_json::json!({
                    "i": i + 1, "params": params, "outcome": "failed",
                    "score": BAD_SCORE, "error": first_line,
                }));
                RoundRes {
                    consumed: true,
                    feasible: false,
                }
            }
        };
        self.round += 1;
        // Inter-round cooldown against thermal throttling
        if self.round < self.budget {
            tokio::time::sleep(COOLDOWN).await;
        }
        Ok(res)
    }
}

/// Warm start (P3): the archive's best past trial for this model (by decode ratio vs
/// the current baseline) mapped onto the knob space. None when the archive is empty
/// or a knob's past value is missing / outside the candidate set.
fn warm_start_combo(
    knobs: &[Knob],
    base_decode: f64,
    config_path: &str,
    model: &str,
    model_path: &str,
    gpu_total: Option<u64>,
) -> Option<Vec<(String, String)>> {
    let mut best: Option<(f64, BTreeMap<String, String>)> = None;
    for e in archive::load_events(config_path) {
        if e.kind != archive::EventKind::Trial || e.outcome != archive::Outcome::Ok {
            continue;
        }
        if e.model != model || e.model_path != model_path {
            continue;
        }
        if let (Some(g), Some(t)) = (e.env.gpu_total_mib, gpu_total) {
            if g != t {
                continue;
            }
        }
        let d = e.measured.decode_tps.unwrap_or(0.0);
        if d <= 0.0 || base_decode <= 0.0 {
            continue;
        }
        let ratio = d / base_decode;
        if best.as_ref().map(|(b, _)| ratio > *b).unwrap_or(true) {
            best = Some((ratio, e.params.clone()));
        }
    }
    let (_, params) = best?;
    let mut combo = Vec::with_capacity(knobs.len());
    for k in knobs {
        let v = params.get(&k.name)?;
        if !k.choices.iter().any(|c| c == v) {
            return None;
        }
        combo.push((k.name.clone(), v.clone()));
    }
    combo.sort();
    Some(combo)
}

/// Knob values ordered by proximity to the current value (numeric knobs), so the
/// nearest candidates are tried first; non-numeric knobs keep declaration order.
fn ordered_choices(k: &Knob, cur: Option<&str>) -> Vec<String> {
    let cur_v = cur.and_then(|c| c.parse::<i64>().ok());
    let vals: Option<Vec<i64>> = k.choices.iter().map(|c| c.parse::<i64>().ok()).collect();
    match (cur_v, vals) {
        (Some(c), Some(cs)) => {
            let mut pairs: Vec<(i64, String)> = cs
                .iter()
                .zip(k.choices.iter())
                .map(|(v, s)| ((v - c).abs(), s.clone()))
                .collect();
            pairs.sort_by_key(|(d, _)| *d);
            pairs.into_iter().map(|(_, s)| s).collect()
        }
        _ => k.choices.clone(),
    }
}

/// Phase ②: ncmoe monotonic scan. Decode speed rises as ncmoe falls (fewer experts
/// on the CPU) while feasibility falls with it, so the optimum is the smallest ncmoe
/// that still runs. With a trusted prediction the boundary is probed directly (2-3
/// probes); otherwise a binary search over the values (~log2 probes) finds it. Both
/// paths settle on the smallest feasible *grid* value, then a ±1 refinement chain
/// walks below it — the coarse auto grid (±4/±8) can straddle the true boundary by
/// several integers (the isolation benchmark found ncmoe=14 where the auto grid
/// around 16 held only {8,12,16,20,24}).
async fn ncmoe_scan(s: &mut Search, knob: &Knob, base_combo: &[(String, String)]) -> Result<()> {
    let mut vals: Vec<i64> = knob.choices.iter().filter_map(|c| c.parse().ok()).collect();
    vals.sort_unstable();
    vals.dedup();
    if vals.is_empty() {
        return Ok(());
    }
    let mk = |v: i64| -> Vec<(String, String)> {
        let mut c = base_combo.to_vec();
        match c.iter_mut().find(|(k, _)| k == "ncmoe") {
            Some(slot) => slot.1 = v.to_string(),
            None => c.push(("ncmoe".to_string(), v.to_string())),
        }
        c.sort();
        c
    };
    // The baseline ran, so a prediction that puts the baseline itself over the wall
    // is unreliable → fall back to measurement.
    let gpu_total = s.gpu_total.unwrap_or(0);
    let baseline_fits = s
        .predict_only(base_combo)
        .map(|p| p + s.vram_margin < gpu_total)
        .unwrap_or(false);
    // Predicted boundary: smallest value whose predicted peak stays under the wall
    let boundary = if baseline_fits {
        vals.iter().position(|v| {
            s.predict_only(&mk(*v))
                .map(|p| p + s.vram_margin < gpu_total)
                .unwrap_or(false)
        })
    } else {
        None
    };
    // Smallest feasible value probed on the grid (None when nothing was feasible)
    let settled: Option<i64> = match boundary {
        Some(b) => {
            // probe the predicted boundary; if it runs, step down while it keeps running
            if s.run(mk(vals[b]), false).await?.feasible {
                let mut feas = b;
                let mut i = b;
                while i > 0 && s.round < s.budget {
                    i -= 1;
                    if !s.run(mk(vals[i]), false).await?.feasible {
                        break;
                    }
                    feas = i;
                }
                Some(vals[feas])
            } else {
                // prediction said it fits but it didn't → binary search from scratch
                binary_scan(s, &vals, &mk).await?
            }
        }
        // No trusted prediction → binary search by measurement. (A trusted prediction
        // with no feasible boundary means every candidate is predicted over the wall —
        // nothing worth probing.)
        None if !baseline_fits || !s.precheck.is_some() => binary_scan(s, &vals, &mk).await?,
        None => None,
    };
    // ±1 refinement: step one below the smallest feasible probed value while it keeps
    // running; the first miss ends the chain (feasibility is monotonic in ncmoe, so
    // everything below an infeasible value is infeasible too). No refinement upward —
    // monotonicity already makes every value above the boundary feasible, and larger
    // ncmoe is slower, so +1 probes would add cost, not information. Dedup hits and
    // pre-check skips end the chain like infeasibility.
    if let Some(mut cur) = settled {
        while cur > 0 && s.round < s.budget {
            let res = s.run(mk(cur - 1), false).await?;
            if !res.consumed || !res.feasible {
                break;
            }
            cur -= 1;
        }
    }
    Ok(())
}

/// Binary search for the smallest feasible ncmoe (monotonic: smaller = faster but
/// heavier). Returns the smallest feasible *probed* value (None when no probe was
/// feasible); on a budget cutoff it returns the last feasible probe, never an
/// unprobed index. The probed-feasible minimum is also tracked by the caller through
/// `best`.
async fn binary_scan(
    s: &mut Search,
    vals: &[i64],
    mk: &dyn Fn(i64) -> Vec<(String, String)>,
) -> Result<Option<i64>> {
    let mut lo = 0usize;
    let mut hi = vals.len();
    // Feasible probes strictly decrease (hi only moves down to a probed-feasible mid),
    // so the last feasible probe is the smallest one found.
    let mut feas: Option<i64> = None;
    while lo < hi && s.round < s.budget {
        let mid = (lo + hi) / 2;
        let res = s.run(mk(vals[mid]), false).await?;
        // A pre-check skip counts as infeasible: the prediction says over the wall
        // and no ran-proof contradicted it. (It also guarantees progress — a skipped
        // probe can never leave lo/hi unchanged and spin.)
        if !res.consumed || !res.feasible {
            lo = mid + 1;
        } else {
            hi = mid;
            feas = Some(vals[mid]);
        }
    }
    Ok(feas)
}

/// Phase ③: coordinate descent over the remaining knobs in leverage order, from the
/// best point found so far. One sweep tries each knob's other values (nearest first);
/// sweeps repeat while a sweep improves the best (max 3 sweeps, budget-capped).
async fn descent(s: &mut Search, knobs: &[Knob]) -> Result<()> {
    let mut point = s
        .best
        .as_ref()
        .map(|(_, c, _)| c.clone())
        .unwrap_or_else(|| s.ctrl_combo.clone().unwrap_or_default());
    let mut sweep = 0;
    let mut improved = true;
    while improved && sweep < 3 && s.round < s.budget {
        improved = false;
        sweep += 1;
        for k in knobs {
            if k.name == "ncmoe" {
                continue; // the monotonic scan settled it
            }
            if s.round >= s.budget {
                break;
            }
            let cur = point
                .iter()
                .find(|(n, _)| *n == k.name)
                .map(|(_, v)| v.clone());
            for cand in ordered_choices(k, cur.as_deref()) {
                if Some(cand.as_str()) == cur.as_deref() {
                    continue;
                }
                if s.round >= s.budget {
                    break;
                }
                let mut combo = point.clone();
                match combo.iter_mut().find(|(n, _)| *n == k.name) {
                    Some(slot) => slot.1 = cand.clone(),
                    None => combo.push((k.name.clone(), cand.clone())),
                }
                combo.sort();
                let before = s
                    .best
                    .as_ref()
                    .map(|(bs, _, _)| *bs)
                    .unwrap_or(f64::NEG_INFINITY);
                s.run(combo, false).await?;
                let after = s
                    .best
                    .as_ref()
                    .map(|(bs, _, _)| *bs)
                    .unwrap_or(f64::NEG_INFINITY);
                if after > before {
                    point = s.best.as_ref().map(|(_, c, _)| c.clone()).unwrap_or(point);
                    improved = true;
                }
            }
        }
    }
    Ok(())
}

/// Build the pre-check inputs once per tune run (P3). Any missing piece → None:
/// without a GGUF, without a GPU total, or without a probe the pre-check stays inert
/// and every candidate gets spawned (fail-open, like everything else here). The
/// calibration is read after the baseline ran, so the ran-proof list covers the
/// baseline configuration itself.
async fn build_precheck(
    config_path: &str,
    model_id: &str,
    model_path: &str,
    gpu_total: Option<u64>,
    margin: u64,
) -> Option<Precheck> {
    let gpu_total = gpu_total?;
    let info = tuner::parse_gguf(model_path).ok()?;
    let hw = tuner::probe_hardware().await;
    let calib = calibration::calibrate(config_path, model_id, model_path, &info, &hw);
    Some(Precheck {
        info,
        calib,
        gpu_total,
        margin,
    })
}

/// The pre-check decision for one candidate combo: no prediction possible → pass;
/// an archive event that ran an equally demanding config (ran-proof) → pass,
/// overriding the prediction; otherwise the predicted peak must stay under
/// `gpu_total − margin`. Shared by [`Search::precheck_ok`] and `relama precheck`.
fn precheck_ok(
    pc: &Precheck,
    base_params: &BTreeMap<String, String>,
    combo: &[(String, String)],
) -> bool {
    let mut params = base_params.clone();
    for (k, v) in combo {
        params.insert(k.clone(), v.clone());
    }
    let ctx = match params.get("c").and_then(|v| v.parse::<u64>().ok()) {
        Some(c) => c,
        None => return true, // no ctx in the params → no prediction → pass through
    };
    let ncmoe = params
        .get("ncmoe")
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(0);
    let ngl = tuner::ngl_pressure(params.get("ngl").map(String::as_str));
    if pc.calib.ran(ctx, ncmoe, ngl).is_some() {
        return true;
    }
    match calibration::predict_peak_mib(&pc.info, &params, &pc.calib) {
        Some(peak) => peak + pc.margin < pc.gpu_total,
        None => true,
    }
}

// ───────────────────────── Main flow ─────────────────────────

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// VRAM guard: peak within the margin of the card limit counts as "at the wall". Without nvidia-smi the guard is inert.
fn at_vram_wall(peak_mib: u64, total_mib: Option<u64>, margin_mib: u64) -> bool {
    total_mib.is_some_and(|t| peak_mib + margin_mib >= t)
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

/// Optional interleaved confirmation (--confirm): re-measure the best combo and the
/// runner-up (highest-scoring "ok" record with a different combo) in alternating
/// cycles, swapping arm order each cycle so thermal/drift effects hit both arms
/// equally. A ranking only counts when it survives interleaved re-measurement on
/// the same day. Returns JSON for the run record; None when there is nothing to
/// confirm or fewer than 2 cycles completed per arm.
async fn run_confirm(s: &Search, cycles: usize) -> Option<serde_json::Value> {
    let (best_score, best_combo, _) = s.best.as_ref()?;
    let mut ranked: Vec<(f64, Vec<(String, String)>)> = Vec::new();
    for r in &s.records {
        if r["outcome"] != "ok" {
            continue;
        }
        let Some(obj) = r["params"].as_object() else {
            continue;
        };
        let mut combo: Vec<(String, String)> = obj
            .iter()
            .map(|(k, v)| (k.clone(), v.as_str().unwrap_or_default().to_string()))
            .collect();
        combo.sort();
        ranked.push((r["score"].as_f64().unwrap_or(BAD_SCORE), combo));
    }
    ranked.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    let Some((_, runner)) = ranked.iter().find(|(_, c)| c != best_combo) else {
        println!("\n[confirm] no runner-up combo to confirm against — skipping");
        return None;
    };
    let label = |c: &[(String, String)]| {
        c.iter()
            .map(|(a, b)| format!("{a}={b}"))
            .collect::<Vec<_>>()
            .join(" ")
    };
    let best_label = label(best_combo);
    let runner_label = label(runner);
    println!(
        "\n[confirm] best ({best_label}, score {best_score:.3}) vs runner-up ({runner_label}) — {cycles} interleaved cycles, each cycle = 2 full suite runs, arm order alternates"
    );
    let mut a_vals: Vec<f64> = Vec::new(); // best
    let mut b_vals: Vec<f64> = Vec::new(); // runner-up
    for cycle in 1..=cycles {
        let mut aborted = false;
        let arms: Vec<(&str, &[(String, String)])> = if cycle % 2 == 1 {
            vec![
                ("best", best_combo.as_slice()),
                ("runner-up", runner.as_slice()),
            ]
        } else {
            vec![
                ("runner-up", runner.as_slice()),
                ("best", best_combo.as_slice()),
            ]
        };
        for (name, combo) in arms {
            let combo_label = label(combo);
            print!("[confirm {cycle}/{cycles}] {name} ({combo_label}) ... ");
            std::io::Write::flush(&mut std::io::stdout()).ok();
            let trial_cmd = apply_combo(&s.cmd_raw, combo);
            let port = match alloc_free_port(s.port_start) {
                Ok(p) => p,
                Err(e) => {
                    println!("✗ no free port: {e:#}");
                    aborted = true;
                    break;
                }
            };
            match run_trial(
                &trial_cmd,
                port,
                s.health_timeout,
                s.reps,
                None,
                s.base.decode,
                &s.plan,
            )
            .await
            {
                Ok(tr) => {
                    println!(
                        "✓ decode {:.1} t/s (peak {} MiB)",
                        tr.suite.decode, tr.peak_mib
                    );
                    record_trial(
                        &s.config_path,
                        &s.model,
                        &trial_cmd,
                        archive::Outcome::Ok,
                        Some(&tr),
                        None,
                        s.gpu_total,
                        Some(&format!("confirm cycle {cycle}/{cycles} arm {name}")),
                    );
                    if name == "best" {
                        a_vals.push(tr.suite.decode);
                    } else {
                        b_vals.push(tr.suite.decode);
                    }
                }
                Err(e) => {
                    let msg = format!("{e:#}");
                    println!(
                        "✗ failed: {}",
                        msg.lines().next().unwrap_or("unknown error")
                    );
                    aborted = true;
                    break;
                }
            }
            // Inter-arm cooldown against thermal throttling (mirrors the search loop)
            if !aborted {
                tokio::time::sleep(COOLDOWN).await;
            }
        }
        if aborted {
            println!("[confirm] stopping early — reporting the completed cycles");
            break;
        }
    }
    let n = a_vals.len().min(b_vals.len());
    if n < 2 {
        println!("[confirm] fewer than 2 completed cycles per arm — no comparison");
        return None;
    }
    let (a_mean, a_sd) = mean_sd(&a_vals[..n]);
    let (b_mean, b_sd) = mean_sd(&b_vals[..n]);
    let a_ci = 1.96 * a_sd / (n as f64).sqrt();
    let b_ci = 1.96 * b_sd / (n as f64).sqrt();
    let diffs: Vec<f64> = a_vals[..n]
        .iter()
        .zip(&b_vals[..n])
        .filter(|(_, b)| **b > 0.0)
        .map(|(a, b)| (a - b) / b * 100.0)
        .collect();
    let (d_mean, d_sd) = mean_sd(&diffs);
    let d_ci = if diffs.len() >= 2 {
        1.96 * d_sd / (diffs.len() as f64).sqrt()
    } else {
        0.0
    };
    let overlap = a_mean - a_ci < b_mean + b_ci && b_mean - b_ci < a_mean + a_ci;
    let decisive = d_mean.abs() > d_ci;
    for (i, (a, b)) in a_vals[..n].iter().zip(&b_vals[..n]).enumerate() {
        let d = if *b > 0.0 { (a - b) / b * 100.0 } else { 0.0 };
        println!(
            "[confirm] cycle {}: best={a:.1}  runner-up={b:.1}  ({d:+.1}%)",
            i + 1
        );
    }
    println!(
        "[confirm] means (n={n}): best={a_mean:.1} ±{a_ci:.1}  runner-up={b_mean:.1} ±{b_ci:.1} t/s"
    );
    println!("[confirm] paired diff (best vs runner-up): {d_mean:+.1}% ±{d_ci:.1} CI95");
    let verdict = if !overlap {
        "arm CIs do not overlap — the ranking holds"
    } else if decisive {
        "best leads on average (paired CI excludes 0) but the arm CIs overlap — probable, not settled"
    } else {
        "inconclusive — arm CIs overlap and the paired diff CI spans 0"
    };
    println!("[confirm] verdict: {verdict}");
    let r1 = |v: f64| (v * 10.0).round() / 10.0;
    Some(serde_json::json!({
        "cycles_requested": cycles,
        "cycles_completed": n,
        "best": {
            "params": best_combo,
            "decode_per_cycle": a_vals[..n].iter().map(|v| r1(*v)).collect::<Vec<_>>(),
            "decode_mean": r1(a_mean),
            "decode_ci95": r1(a_ci),
        },
        "runner_up": {
            "params": runner,
            "decode_per_cycle": b_vals[..n].iter().map(|v| r1(*v)).collect::<Vec<_>>(),
            "decode_mean": r1(b_mean),
            "decode_ci95": r1(b_ci),
        },
        "paired_diff_pct": {
            "per_cycle": diffs.iter().map(|v| r1(*v)).collect::<Vec<_>>(),
            "mean": r1(d_mean),
            "ci95": r1(d_ci),
        },
        "arm_ci_overlap": overlap,
        "verdict": verdict,
    }))
}

/// One per-case entry as a JSON object (run JSON's best.per_case / base_per_case)
fn case_metrics_json(c: &CaseMetrics) -> serde_json::Value {
    serde_json::json!({
        "name": c.name,
        "weight": c.weight,
        "decode_tps": (c.decode * 10.0).round() / 10.0,
        "decode_sd": (c.decode_sd * 10.0).round() / 10.0,
        "decode_n": c.decode_n,
        "prefill_tps": c.prefill.map(|p| (p * 10.0).round() / 10.0),
    })
}

/// One tuning round → archive event (append-only JSONL; the P1 measured-data layer).
/// `tr` is None for rounds that never produced a TrialResult (start/probe failure);
/// `quality` is the canary consistency vs the baseline outputs (P4), None when unmeasured.
#[allow(clippy::too_many_arguments)] // one archive event = one (params, outcome, measurements) tuple
fn record_trial(
    config_path: &str,
    model: &str,
    cmd: &str,
    outcome: archive::Outcome,
    tr: Option<&TrialResult>,
    quality: Option<f64>,
    gpu_total: Option<u64>,
    note: Option<&str>,
) {
    let measured = match tr {
        Some(t) => archive::Measured {
            peak_vram_mib: Some(t.peak_mib),
            load_secs: Some(t.load_wall_secs),
            decode_tps: Some(t.suite.decode),
            prefill_tps: Some(t.suite.prefill),
            quality_consistency: quality,
            draft_accept: t.draft_accept,
            idle_vram_mib: t.idle_mib,
            per_case: t
                .suite
                .per_case
                .iter()
                .map(|c| archive::CaseMeasured {
                    name: c.name.clone(),
                    weight: c.weight,
                    decode_tps: c.decode,
                    decode_sd: c.decode_sd,
                    decode_n: c.decode_n,
                    prefill_tps: c.prefill,
                })
                .collect(),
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
    // a tune run is 30+ minutes of continuous measurement; an idle sleep mid-run invalidates
    // it. Any non-off keepAwake mode holds for the whole run — a tune IS one continuous task
    // (idle mode would wrongly release mid-tune, since no requests flow during measurement).
    let _awake = match cfg.keep_awake {
        crate::config::KeepAwakeMode::Off => None,
        _ => crate::power::acquire_lifetime(),
    };
    // Profile resolution (P5): --profile wins, else the model's yaml profile, else
    // balanced. An unknown value is a hard error — a typo must not silently change weights.
    let profile = match args.profile.as_deref().or_else(|| {
        cfg.models
            .get(&args.model)
            .and_then(|m| m.profile.as_deref())
    }) {
        Some(v) => Profile::parse(v)
            .with_context(|| format!("invalid profile '{v}' for '{}'", args.model))?,
        None => Profile::Balanced,
    };
    // Suite config: --suite wins; absent = the built-in coding-agent suite.
    // Validate before any measurement — a broken config must fail fast, not after
    // an hour of baseline runs.
    let suite_cfg = match args.suite.as_deref() {
        Some(p) => SuiteConfig::load(p).with_context(|| format!("invalid suite config '{p}'"))?,
        None => SuiteConfig::builtin(),
    };
    suite_cfg.validate()?;
    // Scoring weights: the suite config's "weights" override the profile's
    let weights = suite_cfg.effective_weights(profile)?;
    let plan = MeasurePlan {
        suite: suite_cfg.clone(),
        cold: args.cold,
        ci_target: args.ci_target,
    };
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
        // Search in leverage order (P3): the biggest-win knobs first
        ks.sort_by_key(|k| leverage_rank(&k.name));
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
        "[relama tune] trials : {} (reps={}, health-check timeout {}s{})",
        args.trials,
        args.reps,
        health_timeout,
        if args.ci_target > 0.0 {
            format!(
                ", adaptive rounds until decode CI95 ≤ {:.1}% of mean",
                args.ci_target * 100.0
            )
        } else {
            String::new()
        }
    );
    println!(
        "[relama tune] suite  : {} — {} cases, cold={} ({})",
        args.suite.as_deref().unwrap_or("built-in coding-agent"),
        suite_cfg.case_count(),
        args.cold,
        if args.cold {
            "prefill/TTFT anchored on the cold first-request probe"
        } else {
            "prefill/TTFT anchored on the prefill-anchor case"
        }
    );
    println!(
        "[relama tune] scoring: profile {}{} — {:.2} x ttft ratio + {:.2} x decode ratio + {:.2} x prefill ratio (vs baseline; failed candidates score {BAD_SCORE})\n",
        profile.label(),
        if suite_cfg.weights.is_some() {
            " + suite-config weights"
        } else {
            ""
        },
        weights.ttft,
        weights.decode,
        weights.prefill
    );

    // Card total VRAM for the guard and the archive env (inert without nvidia-smi)
    let gpu_total = crate::manager::query_nvidia_smi()
        .await
        .and_then(|g| g.mem_total_mb);

    // 3) Baseline: run twice; discard the first (warm-up), score against the second
    print!("[baseline] warm-up round (discarded)... ");
    std::io::Write::flush(&mut std::io::stdout()).ok();
    let base_port = alloc_free_port(args.port_start)?;
    let warm = run_trial(
        &cmd_raw,
        base_port,
        health_timeout,
        args.reps,
        None,
        0.0,
        &plan,
    )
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
        None,
        gpu_total,
        Some("warmup (discarded)"),
    );
    println!("done; cooling down, then re-measuring the baseline (scoring reference)... ");
    tokio::time::sleep(BASE_WARMUP_GAP).await;
    let port2 = alloc_free_port(args.port_start)?;
    let base = run_trial(&cmd_raw, port2, health_timeout, args.reps, None, 0.0, &plan)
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
        None,
        gpu_total,
        Some("baseline (scoring reference)"),
    );
    let base_ci = if base.suite.decode_n >= 2 {
        format!(" ±{:.1}", base.suite.decode_ci95())
    } else {
        String::new()
    };
    let base_net = base
        .idle_mib
        .map(|i| format!(", net {} MiB", base.peak_mib.saturating_sub(i)))
        .unwrap_or_default();
    println!(
        "done ({:.0}s) decode={:.1}{base_ci} t/s  prefill={:.0} t/s  ttft={:.1}s  peak VRAM={} MiB{base_net}\n",
        base.load_wall_secs, base.suite.decode, base.suite.prefill, base.suite.ttft, base.peak_mib
    );

    if let Some(t) = gpu_total {
        if at_vram_wall(base.peak_mib, Some(t), args.vram_margin) {
            println!(
                "[guard] ⚠ baseline peak VRAM is already at the wall ({} / {t} MiB)",
                base.peak_mib
            );
        }
    }

    // 4) Structured search (P3): warm start from the archive, then the ncmoe
    // monotonic scan, then coordinate descent in leverage order. Skipped rounds
    // (predicted over the wall) do not consume trial budget. The pre-check reads
    // the archive after the baseline ran, so the ran-proof covers the baseline.
    let precheck = build_precheck(
        config_path,
        &args.model,
        &model_path,
        gpu_total,
        args.vram_margin,
    )
    .await;
    let base_decode = base.suite.decode;
    let base_prefill = base.suite.prefill;
    let base_peak = base.peak_mib;
    // P4: the baseline canary outputs are the quality-gate reference (empty when the
    // baseline canaries failed → the gate stays inactive, consistency stays None)
    let base_outputs = base.canary.clone();
    let ctrl_combo = baseline_combo(&knobs, &base_args);
    let mut search = Search {
        config_path: config_path.to_string(),
        model: args.model.clone(),
        cmd_raw: cmd_raw.clone(),
        base: base.suite.clone(),
        weights,
        plan: plan.clone(),
        gpu_total,
        vram_margin: args.vram_margin,
        health_timeout,
        reps: args.reps,
        port_start: args.port_start,
        budget: args.trials,
        precheck,
        base_params: archive::param_map(&cmd_raw),
        tried: BTreeSet::new(),
        best: None,
        records: Vec::new(),
        drift: None,
        control_done: false,
        round: 0,
        ctrl_combo,
        force_control_at: if args.trials >= 4 {
            Some(args.trials / 2)
        } else {
            None
        },
        base_outputs,
    };

    // 4a) Warm start: the archive's best past trial for this model, mapped onto the
    // current knob space. When it equals the baseline combo it runs as the control
    // round (drift factor) — the old forced-control behavior, without re-drawing.
    if let Some(warm) = warm_start_combo(
        &knobs,
        base_decode,
        config_path,
        &args.model,
        &model_path,
        gpu_total,
    ) {
        let is_ctrl = search
            .ctrl_combo
            .as_ref()
            .map(|c| *c == warm)
            .unwrap_or(false);
        search.run(warm, is_ctrl).await?;
    }

    // 4b) ncmoe monotonic scan: decode speed rises as ncmoe falls (fewer experts on
    // the CPU) while feasibility falls with it, so the optimum is the smallest
    // ncmoe that still runs. Trusted prediction → probe the boundary (2-3 rounds);
    // otherwise binary search (~log2 rounds).
    if let Some(k) = knobs.iter().find(|k| k.name == "ncmoe") {
        let base_combo = search.ctrl_combo.clone().unwrap_or_default();
        ncmoe_scan(&mut search, k, &base_combo).await?;
    }

    // 4c) Coordinate descent over the remaining knobs in leverage order, from the
    // best point found so far; sweeps repeat while a sweep improves it.
    descent(&mut search, &knobs).await?;

    // 4d) Optional interleaved confirmation (--confirm): re-measure the best combo
    // and the runner-up in alternating cycles. The 2026-12-19 lesson — a ranking
    // only counts when it survives interleaved re-measurement on the same day.
    // Runs after the search so the search budget is untouched; each cycle-arm is
    // one full suite run.
    let confirm = match args.confirm {
        Some(cycles) => run_confirm(&search, cycles.max(1)).await,
        None => None,
    };

    // 5) Summary: persist regardless of a winner (failure records help debugging)
    let (n_ok, n_bad, n_pruned, n_wall, n_drift, n_ctrl, n_skip) = {
        let ok = search
            .records
            .iter()
            .filter(|r| r["outcome"] == "ok")
            .count();
        let bad = search
            .records
            .iter()
            .filter(|r| r["outcome"] == "failed")
            .count();
        let pr = search
            .records
            .iter()
            .filter(|r| r["outcome"] == "pruned")
            .count();
        let wall = search
            .records
            .iter()
            .filter(|r| r["outcome"] == "vram_wall")
            .count();
        let drift = search
            .records
            .iter()
            .filter(|r| r["outcome"] == "quality_drift")
            .count();
        let ctrl = search
            .records
            .iter()
            .filter(|r| r["outcome"] == "control")
            .count();
        let skip = search
            .records
            .iter()
            .filter(|r| r["outcome"] == "skipped")
            .count();
        (ok, bad, pr, wall, drift, ctrl, skip)
    };
    let run = serde_json::json!({
        "at": now_unix(),
        "model": args.model,
        "model_path": model_path,
        "profile": profile.label(),
        "weights": serde_json::json!([weights.ttft, weights.decode, weights.prefill]),
        "cold": args.cold,
        "suite": args.suite,
        "ci_target": args.ci_target,
        "vram_margin": args.vram_margin,
        "confirm": confirm,
        "base_cmd": cmd_raw,
        "base_decode_tps": (base_decode * 10.0).round() / 10.0,
        "base_prefill_tps": (base_prefill * 10.0).round() / 10.0,
        "base_ttft_secs": (base.suite.ttft * 10.0).round() / 10.0,
        "base_peak_mem_mb": base_peak,
        "base_idle_mem_mb": base.idle_mib,
        "base_per_case": base.suite.per_case.iter().map(case_metrics_json).collect::<Vec<_>>(),
        "base_warmup": serde_json::json!({"decode_tps": (warm.suite.decode * 10.0).round() / 10.0, "prefill_tps": (warm.suite.prefill * 10.0).round() / 10.0, "peak_mem_mb": warm.peak_mib}),
        "gpu_total_mem_mb": gpu_total,
        "drift": search.drift,
        "knobs": knobs.iter().map(|k| (k.name.clone(), k.choices.clone())).collect::<HashMap<_, _>>(),
        "trials": search.records,
        "best": search.best.as_ref().map(|(s, c, tr)| serde_json::json!({
            "score": s, "params": c,
            "decode_tps": (tr.suite.decode * 10.0).round() / 10.0,
            "decode_ci95": (tr.suite.decode_ci95() * 100.0).round() / 100.0,
            "prefill_tps": (tr.suite.prefill * 10.0).round() / 10.0,
            "ttft_secs": (tr.suite.ttft * 10.0).round() / 10.0,
            "cold_anchor": tr.suite.cold,
            "draft_accept": tr.draft_accept,
            "peak_mem_mb": tr.peak_mib,
            "idle_mem_mb": tr.idle_mib,
            "net_mem_mb": tr.idle_mib.map(|i| tr.peak_mib.saturating_sub(i)),
            "per_case": tr.suite.per_case.iter().map(case_metrics_json).collect::<Vec<_>>(),
            "consistency": canary_consistency(&tr.canary, &search.base_outputs),
        })),
    });
    if let Err(e) = tuner::save_tune_run(config_path, &args.model, run) {
        eprintln!("[relama tune] warning: failed to write tuning history: {e}");
    }

    println!("\n════════ tuning complete ════════");
    println!(
        "baseline  : decode {:.1} t/s, prefill {:.0} t/s, ttft {:.1}s",
        base_decode, base_prefill, base.suite.ttft
    );
    println!(
        "results   : {n_ok} valid / {n_bad} failed / {n_pruned} pruned / {n_wall} vram-wall / {n_drift} quality-drift / {n_ctrl} control / {n_skip} skipped (history saved to relama-tuner.json)"
    );
    if let Some(d) = search.drift {
        println!(
            "drift calibration: control round measured {d:.3}; valid scores were divided by it"
        );
    }
    let Some((best_score, best_combo, best_tr)) = search.best else {
        bail!("no round produced a valid result; check the model and parameters (failure reasons in the output above and relama-tuner.json)");
    };
    // Neutral 1.00x when either side's TTFT was not measured (same semantics as scoring)
    let best_ttft_ratio = if best_tr.suite.ttft > 0.0 && base.suite.ttft > 0.0 {
        base.suite.ttft / best_tr.suite.ttft
    } else {
        1.0
    };
    let best_ci = if best_tr.suite.decode_n >= 2 {
        format!(" ±{:.1}", best_tr.suite.decode_ci95())
    } else {
        String::new()
    };
    let best_net = best_tr
        .idle_mib
        .map(|i| format!(" (net {} MiB)", best_tr.peak_mib.saturating_sub(i)))
        .unwrap_or_default();
    println!(
        "best      : score={best_score:.3}  {}  decode {:.1}{best_ci} t/s ({:.2}x)  prefill {:.0} t/s ({:.2}x)  ttft {:.1}s ({:.2}x)  peak VRAM={} MiB{best_net}",
        best_combo.iter().map(|(a, b)| format!("{a}={b}")).collect::<Vec<_>>().join(" "),
        best_tr.suite.decode,
        best_tr.suite.decode / base_decode,
        best_tr.suite.prefill,
        best_tr.suite.prefill / base_prefill,
        best_tr.suite.ttft,
        best_ttft_ratio,
        best_tr.peak_mib,
    );

    // Per-case decode breakdown: best vs baseline, so a pooled win that hides a
    // per-case loss (or the reverse) is visible without opening the JSON
    if !best_tr.suite.per_case.is_empty() {
        println!("\nper-case decode (best vs baseline):");
        for bc in &best_tr.suite.per_case {
            match base.suite.per_case.iter().find(|c| c.name == bc.name) {
                Some(base_c) if base_c.decode > 0.0 => println!(
                    "  {:<12} w={:<4.1} best {:>7.1} (n={:>2})   base {:>7.1} (n={:>2})   {:.2}x",
                    bc.name,
                    bc.weight,
                    bc.decode,
                    bc.decode_n,
                    base_c.decode,
                    base_c.decode_n,
                    bc.decode / base_c.decode
                ),
                _ => println!(
                    "  {:<12} w={:<4.1} best {:>7.1} (n={:>2})   base      —",
                    bc.name, bc.weight, bc.decode, bc.decode_n
                ),
            }
        }
    }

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
                    // P6 closed loop: remember what we replaced, with its measured speeds,
                    // so the post-apply check can alert and `relama rollback` can restore it
                    prev_cmd: Some(tuner::tokenize_cmd(&cmd_raw).join(" ")),
                    prev_decode_tps: Some(base_decode),
                    prev_prompt_tps: Some(base_prefill),
                },
            )?;
            println!("\n✓ wrote back to relama.yaml and updated the relama-tuner.json baseline");
            println!("  Relama hot-reloads it automatically while running; otherwise it takes effect on the next start.");
            println!(
                "  Verification: the suggest view alerts if measured decode drops >{:.0}% below the pre-apply {:.1} t/s; undo with `relama rollback {}`.",
                tuner::REGRESSION_THRESHOLD * 100.0,
                base_decode,
                args.model
            );
        }
    } else {
        println!("\nRe-run with --apply to write the best parameters back to relama.yaml (or paste the command above into the config manually).");
    }
    Ok(())
}

// ───────────────────────── Pre-check verification (zero side effects) ─────────────────────────

/// `relama precheck <model> [--tune flag=v1,v2 ...]`: verify the feasibility
/// pre-check against real data without touching anything — no server spawn, no
/// service stop, no VRAM write. Reads the archive (ran-proof + calibration),
/// parses the GGUF, and probes the card; then prints the verdict for every
/// candidate combo the tune search would consider. The ran-proof is reported
/// separately from the prediction, so a wrong direction is visible: a candidate
/// must show "ran-proof" only when the archive holds a config at least as
/// VRAM-demanding (ran_ncmoe ≤ candidate ncmoe).
pub async fn run_precheck(
    config_path: &str,
    model: &str,
    knobs_spec: &[String],
    vram_margin: u64,
) -> Result<()> {
    let cfg = Config::load(config_path)?;
    let cmd_raw = tuner::model_cmd(&cfg, model)?.to_string();
    let model_path = tuner::extract_model_path(&cmd_raw)
        .ok_or_else(|| anyhow!("cmd has no model file (-m); cannot precheck"))?;
    let gpu_total = crate::manager::query_nvidia_smi()
        .await
        .and_then(|g| g.mem_total_mb);

    println!("[relama precheck] model  : {} ({model_path})", model);
    let Some(gpu_total) = gpu_total else {
        println!("[relama precheck] gpu total: unknown (nvidia-smi unreachable) → pre-check inert, nothing to verify");
        return Ok(());
    };
    println!("[relama precheck] gpu total: {gpu_total} MiB");

    // Knob space: explicit --tune wins; otherwise the same auto candidates as tune
    let (_, base_args) = prepare_tokens(&cmd_raw, 0)?;
    let knobs = if knobs_spec.is_empty() {
        let k = auto_knobs(&base_args);
        if k.is_empty() {
            bail!(
                "no auto-searchable knobs in cmd.\n\
                 Specify explicitly, e.g.: relama precheck <model> --tune ncmoe=14,16,18,20"
            );
        }
        k
    } else {
        let mut ks: Vec<Knob> = Vec::new();
        for spec in knobs_spec {
            let k = parse_knob_spec(spec)?;
            if !ks.iter().any(|x| x.name == k.name) {
                ks.push(k);
            }
        }
        ks.sort_by_key(|k| leverage_rank(&k.name));
        ks
    };
    println!(
        "[relama precheck] knobs  : {}",
        knobs
            .iter()
            .map(|k| k.label())
            .collect::<Vec<_>>()
            .join("  ")
    );

    let pc = match build_precheck(
        config_path,
        model,
        &model_path,
        Some(gpu_total),
        vram_margin,
    )
    .await
    {
        Some(pc) => pc,
        None => {
            println!("[relama precheck] pre-check INERT (GGUF parse failed) — nothing to verify");
            return Ok(());
        }
    };

    // Calibration summary: what the prediction is built on
    match pc.calib.overhead_mib {
        Some(o) => println!(
            "[relama precheck] calibration: overhead {o} MiB ±{} from {} samples; measured peak {}; headroom {}; redline={}",
            pc.calib.overhead_spread_mib.unwrap_or(0),
            pc.calib.samples,
            pc.calib.measured_peak_mib.map_or_else(|| "—".into(), |p| format!("{p} MiB")),
            pc.calib.headroom_mib.map_or_else(|| "—".into(), |h| format!("{h} MiB")),
            pc.calib.redline,
        ),
        None => println!(
            "[relama precheck] calibration: cold start ({} samples) → static overhead {} MiB",
            pc.calib.samples, tuner::COMPUTE_MIB
        ),
    }

    // Candidates: the baseline combo first, then every single-knob value (dedup).
    // Single-knob granularity matches the ncmoe scan; descent combos build from these.
    let base_params = archive::param_map(&cmd_raw);
    let mut combos: Vec<(String, Vec<(String, String)>)> = Vec::new();
    if let Some(b) = baseline_combo(&knobs, &base_args) {
        combos.push(("baseline (current cmd)".into(), b));
    }
    for k in &knobs {
        for v in &k.choices {
            let combo = vec![(k.name.clone(), v.clone())];
            if combos.iter().all(|(_, c)| *c != combo) {
                combos.push((format!("{}={}", k.name, v), combo));
            }
        }
    }

    let wall = gpu_total.saturating_sub(vram_margin);
    println!(
        "\n[relama precheck] verdict per candidate (wall = gpu_total − {vram_margin} MiB margin):"
    );
    for (label, combo) in &combos {
        // Overlay combo values on the baseline params — the same overlay precheck_ok uses
        let mut params = base_params.clone();
        for (k, v) in combo {
            params.insert(k.clone(), v.clone());
        }
        let ctx = params.get("c").and_then(|v| v.parse::<u64>().ok());
        let ncmoe = params
            .get("ncmoe")
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(0);
        let ngl = tuner::ngl_pressure(params.get("ngl").map(String::as_str));
        let ran = ctx.and_then(|c| pc.calib.ran(c, ncmoe, ngl));
        let predicted = calibration::predict_peak_mib(&pc.info, &params, &pc.calib);
        let ok = precheck_ok(&pc, &base_params, combo);
        let why = match (ran, predicted) {
            (Some(at), _) => format!(
                "ran-proof: archive ran a ≥-demanding config on {}",
                crate::slog::utc_date(at)
            ),
            (None, Some(p)) if p + vram_margin < gpu_total => {
                format!("predicted {p} MiB < wall {wall} MiB")
            }
            (None, Some(p)) => {
                format!("predicted {p} MiB ≥ wall {wall} MiB → tune would SKIP this candidate")
            }
            (None, None) => "no prediction (no -c) → pass through".to_string(),
        };
        println!("  {} {label:<24} {why}", if ok { "✓" } else { "✗" });
    }
    Ok(())
}

// ───────────────────────── Cross-round history (`relama history`) ─────────────────────────

/// `relama history <model> [--knob ncmoe]`: cross-round view over the measurement
/// archive (relama-archive.jsonl next to the config). Groups every trial event by
/// parameter fingerprint and prints each group's measurements with dates; with
/// --knob, compares combos that differ in exactly that knob, per date — so a
/// direction only counts when it reproduces across ≥2 dates (the 2026-12-19
/// discipline: single-round margins under ~5% flipped between rounds).
pub fn run_history(config_path: &str, model: &str, knob: Option<&str>) -> Result<()> {
    let events: Vec<archive::ArchiveEvent> = archive::load_events(config_path)
        .into_iter()
        .filter(|e| e.kind == archive::EventKind::Trial && e.model == model)
        .collect();
    if events.is_empty() {
        println!("no archived tune trials for '{model}' (relama-archive.jsonl next to the config)");
        return Ok(());
    }
    // Group by parameter fingerprint; groups in first-seen (oldest-first) order
    let mut groups: Vec<(&str, Vec<&archive::ArchiveEvent>)> = Vec::new();
    for e in &events {
        match groups.iter_mut().find(|(h, _)| *h == e.hash) {
            Some(g) => g.1.push(e),
            None => groups.push((e.hash.as_str(), vec![e])),
        }
    }
    println!(
        "[relama history] model '{model}': {} archived trials in {} parameter combos",
        events.len(),
        groups.len()
    );
    println!("\ncombos (decode pooled over all valid events in the group):");
    for (_, evs) in &groups {
        let params: Vec<String> = evs[0]
            .params
            .iter()
            .map(|(k, v)| format!("{k}={v}"))
            .collect();
        let ok: Vec<f64> = evs
            .iter()
            .filter(|e| e.outcome == archive::Outcome::Ok)
            .filter_map(|e| e.measured.decode_tps)
            .collect();
        let prefills: Vec<f64> = evs
            .iter()
            .filter(|e| e.outcome == archive::Outcome::Ok)
            .filter_map(|e| e.measured.prefill_tps)
            .collect();
        let peaks: Vec<u64> = evs
            .iter()
            .filter_map(|e| e.measured.peak_vram_mib)
            .collect();
        let (mean, sd) = mean_sd(&ok);
        let ci = if ok.len() >= 2 {
            1.96 * sd / (ok.len() as f64).sqrt()
        } else {
            0.0
        };
        let (pmean, _) = mean_sd(&prefills);
        let mut dates: Vec<String> = evs.iter().map(|e| crate::slog::utc_date(e.at)).collect();
        dates.sort();
        dates.dedup();
        println!(
            "  [{}] n={}  dates={}",
            params.join(" "),
            evs.len(),
            dates.join(",")
        );
        if ok.is_empty() {
            println!("      no valid decode (all events failed)");
        } else {
            println!(
                "      decode {mean:.1} ±{ci:.1} t/s (n={})  prefill {}  peak {} MiB",
                ok.len(),
                if prefills.is_empty() {
                    "—".to_string()
                } else {
                    format!("{pmean:.0} t/s")
                },
                peaks
                    .iter()
                    .max()
                    .map_or_else(|| "—".to_string(), |p| format!("{p}"))
            );
        }
    }
    let Some(knob) = knob else {
        println!(
            "\nhint: add --knob <name> (e.g. --knob ncmoe) for a single-knob cross-date comparison"
        );
        return Ok(());
    };
    println!(
        "\nsingle-knob comparison '{knob}' (combos differing in exactly this knob, per date):"
    );
    // (other params) → knob value → date → mean decode over that day's valid events
    type ValueDates = BTreeMap<String, f64>; // knob value → date → mean decode
    let mut by_other: BTreeMap<Vec<(String, String)>, BTreeMap<String, ValueDates>> =
        BTreeMap::new();
    for e in &events {
        if e.outcome != archive::Outcome::Ok {
            continue;
        }
        let Some(d) = e.measured.decode_tps else {
            continue;
        };
        let Some(val) = e.params.get(knob) else {
            continue;
        };
        let day = by_other
            .entry(
                e.params
                    .iter()
                    .filter(|(k, _)| k.as_str() != knob)
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect(),
            )
            .or_default();
        day.entry(val.clone())
            .or_default()
            .entry(crate::slog::utc_date(e.at))
            .and_modify(|m| *m = (*m + d) / 2.0)
            .or_insert(d);
    }
    let mut found = false;
    for (other, values) in &by_other {
        if values.len() < 2 {
            continue;
        }
        found = true;
        let other_s: Vec<String> = other.iter().map(|(k, v)| format!("{k}={v}")).collect();
        println!("  other params: [{}]", other_s.join(" "));
        let mut names: Vec<&String> = values.keys().collect();
        names.sort_by(|a, b| {
            a.parse::<i64>()
                .ok()
                .cmp(&b.parse::<i64>().ok())
                .then_with(|| a.cmp(b))
        });
        for i in 0..names.len() {
            for j in (i + 1)..names.len() {
                let (a, b) = (names[i], names[j]);
                let mut shared = 0;
                let mut wins_a = 0;
                let mut rel_sum = 0.0;
                for (date, ma) in &values[a] {
                    if let Some(mb) = values[b].get(date) {
                        shared += 1;
                        if ma > mb {
                            wins_a += 1;
                        }
                        if *mb > 0.0 {
                            rel_sum += (ma - mb) / mb * 100.0;
                        }
                    }
                }
                if shared == 0 {
                    continue;
                }
                let mean_rel = rel_sum / shared as f64;
                let tag = if shared >= 2 && (wins_a == shared || wins_a == 0) {
                    format!(" — consistent on all {shared} shared dates")
                } else if shared >= 2 {
                    format!(" — mixed across {shared} shared dates")
                } else {
                    " — single shared date, not yet reproduced".to_string()
                };
                println!(
                    "    {a} vs {b}: {a} faster on {wins_a}/{shared} dates, mean {mean_rel:+.1}%{tag}"
                );
            }
        }
    }
    if !found {
        println!("  no two combos differ only in '{knob}' — nothing to compare");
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
            ttft: 40.0,
            decode_sd: 0.0,
            decode_n: 0,
            ptok_dropped: 0,
            cold: false,
            per_case: Vec::new(),
        };
        let s = Suite {
            decode: 100.0,
            prefill: 1000.0,
            ttft: 20.0,
            decode_sd: 0.0,
            decode_n: 0,
            ptok_dropped: 0,
            cold: false,
            per_case: Vec::new(),
        };
        // balanced (historical default, no ttft weight): 0.6 × (100/50) + 0.4 × (1000/2000) = 1.4
        assert!((s.score(&base, &Weights::from_profile(Profile::Balanced)) - 1.4).abs() < 1e-9);
        // bulk has no ttft weight either: 0.2×2 + 0.8×0.5 = 0.8
        assert!((s.score(&base, &Weights::from_profile(Profile::Bulk)) - 0.8).abs() < 1e-9);
        // Same suite, same base — the profile changes the score (P5 acceptance):
        // interactive 0.5 ttft / 0.5 decode → ttft ratio inverted (40s vs 20s = 2.0)
        // → 0.5×2 + 0.5×2 = 2.0
        assert!((s.score(&base, &Weights::from_profile(Profile::Interactive)) - 2.0).abs() < 1e-9);
    }

    #[test]
    fn ttft_score_is_neutral_when_unavailable() {
        let base = Suite {
            decode: 50.0,
            prefill: 2000.0,
            ttft: 0.0,
            decode_sd: 0.0,
            decode_n: 0,
            ptok_dropped: 0,
            cold: false,
            per_case: Vec::new(),
        };
        let s = Suite {
            decode: 100.0,
            prefill: 1000.0,
            ttft: 0.0,
            decode_sd: 0.0,
            decode_n: 0,
            ptok_dropped: 0,
            cold: false,
            per_case: Vec::new(),
        };
        // both sides unmeasured → neutral 1.0: 0.5×1 + 0.5×2 = 1.5
        assert!((s.score(&base, &Weights::from_profile(Profile::Interactive)) - 1.5).abs() < 1e-9);
        // one-sided unavailability is neutral too
        let base2 = Suite {
            decode: 50.0,
            prefill: 2000.0,
            ttft: 40.0,
            decode_sd: 0.0,
            decode_n: 0,
            ptok_dropped: 0,
            cold: false,
            per_case: Vec::new(),
        };
        let s2 = Suite {
            decode: 100.0,
            prefill: 1000.0,
            ttft: 0.0,
            decode_sd: 0.0,
            decode_n: 0,
            ptok_dropped: 0,
            cold: false,
            per_case: Vec::new(),
        };
        assert!(
            (s2.score(&base2, &Weights::from_profile(Profile::Interactive)) - 1.5).abs() < 1e-9
        );
        // with both measured, lower TTFT scores higher: 0.5×(40/10) + 0.5×2 = 3.0
        let s3 = Suite {
            decode: 100.0,
            prefill: 1000.0,
            ttft: 10.0,
            decode_sd: 0.0,
            decode_n: 0,
            ptok_dropped: 0,
            cold: false,
            per_case: Vec::new(),
        };
        assert!(
            (s3.score(&base2, &Weights::from_profile(Profile::Interactive)) - 3.0).abs() < 1e-9
        );
    }

    #[test]
    fn mean_sd_and_ci95() {
        let (m, sd) = mean_sd(&[2.0, 4.0, 4.0, 6.0]);
        assert!((m - 4.0).abs() < 1e-9);
        // var = (4+0+0+4)/3 = 8/3 → sd ≈ 1.632993
        assert!((sd - (8.0f64 / 3.0).sqrt()).abs() < 1e-9);
        // a single sample: mean only, no spread
        let (m1, sd1) = mean_sd(&[5.0]);
        assert!((m1 - 5.0).abs() < 1e-9);
        assert_eq!(sd1, 0.0);
        assert_eq!(mean_sd(&[]), (0.0, 0.0));
        // CI95 = 1.96·σ/√n → 1.96×1/√4 = 0.98
        let s = Suite {
            decode: 10.0,
            prefill: 0.0,
            ttft: 0.0,
            decode_sd: 1.0,
            decode_n: 4,
            ptok_dropped: 0,
            cold: false,
            per_case: Vec::new(),
        };
        assert!((s.decode_ci95() - 0.98).abs() < 1e-9);
        // no samples → neutral 0.0, never a division by zero
        let s0 = Suite {
            decode: 0.0,
            prefill: 0.0,
            ttft: 0.0,
            decode_sd: 0.0,
            decode_n: 0,
            ptok_dropped: 0,
            cold: false,
            per_case: Vec::new(),
        };
        assert_eq!(s0.decode_ci95(), 0.0);
    }

    #[test]
    fn ptok_rows_outside_the_median_band_are_dropped() {
        let mk = |name: &str, ptok: u64| {
            (
                name.to_string(),
                ProbeRow {
                    decode: Some(50.0),
                    prefill: Some(1000.0),
                    ttft: Some(1.0),
                    ptok,
                },
                true,
            )
        };
        // contamination: one row 22x the median → dropped, the two clean rows stay
        let rows = vec![
            mk("long-32k", 2915),
            mk("long-32k", 64095),
            mk("long-32k", 2915),
        ];
        let (kept, dropped) = filter_ptok_rows(&rows);
        assert_eq!(dropped, 1);
        assert_eq!(kept.len(), 2);
        assert!(kept.iter().all(|(_, r, _)| r.ptok == 2915));
        // prefix-cache collapse → dropped
        let rows = vec![mk("short-512", 48), mk("short-512", 4), mk("short-512", 48)];
        let (kept, dropped) = filter_ptok_rows(&rows);
        assert_eq!((kept.len(), dropped), (2, 1));
        // nonce jitter (±2 tokens) stays inside the band
        let rows = vec![mk("c", 2913), mk("c", 2915), mk("c", 2917)];
        let (kept, dropped) = filter_ptok_rows(&rows);
        assert_eq!((kept.len(), dropped), (3, 0));
        // one round per case: no reference → nothing is dropped (quick mode)
        let rows = vec![mk("c", 4)];
        let (kept, dropped) = filter_ptok_rows(&rows);
        assert_eq!((kept.len(), dropped), (1, 0));
        // median 0 (metrics missing) → the rule stands down
        let rows = vec![mk("c", 0), mk("c", 0)];
        let (kept, dropped) = filter_ptok_rows(&rows);
        assert_eq!((kept.len(), dropped), (2, 0));
        // cases are independent: a contaminated case does not touch a clean one
        let rows = vec![
            mk("a", 100),
            mk("b", 100),
            mk("b", 9999),
            mk("a", 100),
            mk("b", 100),
        ];
        let (kept, dropped) = filter_ptok_rows(&rows);
        assert_eq!(dropped, 1);
        assert_eq!(kept.iter().filter(|(n, _, _)| n == "a").count(), 2);
        assert_eq!(kept.iter().filter(|(n, _, _)| n == "b").count(), 2);
    }

    #[test]
    fn profile_parse_case_insensitive_and_validated() {
        assert_eq!(Profile::parse("Interactive").unwrap(), Profile::Interactive);
        assert_eq!(Profile::parse("BULK").unwrap(), Profile::Bulk);
        assert_eq!(Profile::parse("  balanced ").unwrap(), Profile::Balanced);
        // unknown values are a hard error (a typo must not silently change weights)
        let e = Profile::parse("fast").unwrap_err();
        assert!(format!("{e:#}").contains("interactive | bulk | balanced"));
    }

    #[test]
    fn builtin_suite_materializes_to_the_historical_probes() {
        let cfg = SuiteConfig::builtin();
        let mat = cfg.materialize(false).unwrap();
        assert!(mat.cold.is_none());
        let names: Vec<&str> = mat.cases.iter().map(|c| c.name.as_str()).collect();
        assert_eq!(
            names,
            vec!["warmup", "short-512", "short-1024", "long-32k", "chat-8k"]
        );
        // Flags mirror the historical hard-coded run: warm-up unscored, long is the
        // prefill anchor with the 1800s timeout, short-512 is the quick-gate anchor
        let warmup = &mat.cases[0];
        assert!(warmup.warmup && !warmup.scored && warmup.max_tokens == 64);
        let long = &mat.cases[3];
        assert!(long.prefill_anchor && long.timeout == 1800 && long.scored);
        assert!(mat.cases[1].quick_anchor && mat.cases[1].max_tokens == 512);

        // Chat case: real chat shape, nonce first, tool schemas present, ~8k tokens
        let chat = &mat.cases[4];
        let roles: Vec<&str> = chat.msgs.iter().map(|(r, _)| r.as_str()).collect();
        assert_eq!(roles, vec!["system", "user", "assistant", "user"]);
        let system = &chat.msgs[0].1;
        assert!(system.starts_with("[probe-nonce "));
        assert!(system.contains("read_file"));
        assert!(system.contains("run_bash"));
        let chars: usize = chat.msgs.iter().map(|(_, c)| c.len()).sum();
        assert!(
            (20_000..48_000).contains(&chars),
            "chat prompt is {chars} chars (target ~8k tokens)"
        );

        // Long case: nonce head, filler records, question at the tail
        let long_msgs = &long.msgs;
        assert!(long_msgs[0].1.starts_with("[probe-nonce "));
        assert!(long_msgs[0].1.contains("Record 1199:"));
        assert!(long_msgs.last().unwrap().1.contains(CODE_PROMPT));

        // Cold mode appends the unscored cold probe case
        let mat_cold = cfg.materialize(true).unwrap();
        let cold = mat_cold.cold.unwrap();
        assert_eq!(cold.name, "cold");
        assert!(!cold.scored && cold.timeout == 1800 && cold.max_tokens == 256);
        // The scored suite is untouched by cold mode
        assert_eq!(mat_cold.cases.len(), mat.cases.len());
    }

    #[test]
    fn weights_normalize_and_reject_bad_input() {
        // Balanced weights already sum to 1.0 → unchanged
        let w = Weights::normalized(0.0, 0.6, 0.4).unwrap();
        assert_eq!(
            w,
            Weights {
                ttft: 0.0,
                decode: 0.6,
                prefill: 0.4
            }
        );
        // [3, 1, 0] → 0.75 / 0.25 / 0.0
        let w = Weights::normalized(3.0, 1.0, 0.0).unwrap();
        assert!((w.ttft - 0.75).abs() < 1e-12);
        assert!((w.decode - 0.25).abs() < 1e-12);
        assert_eq!(w.prefill, 0.0);
        // Rejections: negative, zero-sum, NaN, infinity
        assert!(Weights::normalized(0.5, -0.5, 0.5).is_err());
        assert!(Weights::normalized(0.0, 0.0, 0.0).is_err());
        assert!(Weights::normalized(f64::NAN, 1.0, 0.0).is_err());
        assert!(Weights::normalized(f64::INFINITY, 1.0, 0.0).is_err());
        // Profile routing reproduces the historical built-in weights
        assert_eq!(
            Weights::from_profile(Profile::Interactive),
            Weights {
                ttft: 0.5,
                decode: 0.5,
                prefill: 0.0
            }
        );
        assert_eq!(
            Weights::from_profile(Profile::Bulk),
            Weights {
                ttft: 0.0,
                decode: 0.2,
                prefill: 0.8
            }
        );
        assert_eq!(
            Weights::from_profile(Profile::Balanced),
            Weights {
                ttft: 0.0,
                decode: 0.6,
                prefill: 0.4
            }
        );
    }

    #[test]
    fn suite_config_parses_weights_and_cases_with_validation() {
        // Parse: custom weights + a minimal two-case suite with serde defaults
        // (prompt is the tagged enum — kind inside the object)
        let json = r#"{
            "weights": [2, 2, 0],
            "cases": [
                { "name": "a", "prompt": { "kind": "single", "prompt": "hello" } },
                { "name": "b", "prompt": { "kind": "long", "records": 10, "question": "summarize" },
                  "prefill_anchor": true }
            ]
        }"#;
        let cfg: SuiteConfig = serde_json::from_str(json).unwrap();
        // [2,2,0] normalizes to 0.5/0.5/0 — overrides the profile entirely
        let w = cfg.effective_weights(Profile::Bulk).unwrap();
        assert!((w.ttft - 0.5).abs() < 1e-12 && (w.decode - 0.5).abs() < 1e-12 && w.prefill == 0.0);
        // Serde defaults fill in max_tokens/scored/timeout/flags
        assert_eq!(cfg.cases[0].max_tokens, 256);
        assert!(cfg.cases[0].scored && !cfg.cases[0].quick_anchor);
        assert_eq!(cfg.cases[0].timeout, 600);
        assert_eq!(cfg.case_count(), 2);
        cfg.validate().unwrap();

        // Absent cases → built-in suite; absent weights → profile weights
        let empty: SuiteConfig = serde_json::from_str("{}").unwrap();
        assert_eq!(empty.case_count(), 5);
        assert_eq!(
            empty.effective_weights(Profile::Interactive).unwrap(),
            Weights::from_profile(Profile::Interactive)
        );

        // Validation errors each fire with a distinct message
        let dup = r#"{"cases": [
            { "name": "x", "prompt": { "kind": "single", "prompt": "a" } },
            { "name": "x", "prompt": { "kind": "single", "prompt": "b" } }]}"#;
        let e = serde_json::from_str::<SuiteConfig>(dup)
            .unwrap()
            .validate()
            .unwrap_err();
        assert!(format!("{e:#}").contains("duplicate case name"));

        let no_scored = r#"{"cases": [
            { "name": "w", "prompt": { "kind": "single", "prompt": "a" }, "scored": false, "warmup": true }]}"#;
        let e = serde_json::from_str::<SuiteConfig>(no_scored)
            .unwrap()
            .validate()
            .unwrap_err();
        assert!(format!("{e:#}").contains("no scored non-warm-up case"));

        let two_anchors = r#"{"cases": [
            { "name": "a", "prompt": { "kind": "single", "prompt": "a" }, "prefill_anchor": true },
            { "name": "b", "prompt": { "kind": "single", "prompt": "b" }, "prefill_anchor": true }]}"#;
        let e = serde_json::from_str::<SuiteConfig>(two_anchors)
            .unwrap()
            .validate()
            .unwrap_err();
        assert!(format!("{e:#}").contains("prefill_anchor"));

        let empty_chat = r#"{"cases": [
            { "name": "c", "prompt": { "kind": "chat", "system": "sys {nonce}", "turns": 0, "messages": [] } }]}"#;
        let e = serde_json::from_str::<SuiteConfig>(empty_chat)
            .unwrap()
            .validate()
            .unwrap_err();
        assert!(format!("{e:#}").contains("no messages"));

        let warmup_anchor = r#"{"cases": [
            { "name": "w", "prompt": { "kind": "single", "prompt": "a" }, "warmup": true, "quick_anchor": true },
            { "name": "b", "prompt": { "kind": "single", "prompt": "b" } }]}"#;
        let e = serde_json::from_str::<SuiteConfig>(warmup_anchor)
            .unwrap()
            .validate()
            .unwrap_err();
        assert!(format!("{e:#}").contains("cannot be an anchor"));
    }

    #[test]
    fn case_order_alternates_direction_per_round() {
        // Even rounds run forward, odd rounds reversed — zig-zag cancels monotonic drift
        assert_eq!(case_order(0, 3), vec![0, 1, 2]);
        assert_eq!(case_order(1, 3), vec![2, 1, 0]);
        assert_eq!(case_order(2, 3), vec![0, 1, 2]);
        // Single case: order is trivially the same either way
        assert_eq!(case_order(5, 1), vec![0]);
    }

    #[test]
    fn pruning_requires_a_decisive_ci_miss() {
        // n=1 has no CI → point estimate decides
        assert!(decisively_below(70.0, 0.0, 1, 85.0));
        assert!(!decisively_below(90.0, 0.0, 1, 85.0));
        // n=2, noisy: mean below the line but the CI95 upper bound crosses it → survive
        // (sd 2.83 → 1.96×2.83/√2 ≈ 3.93; upper ≈ 85.93 > 85)
        assert!(!decisively_below(82.0, 2.83, 2, 85.0));
        // n=2, tight: mean far below with a narrow CI → prune
        assert!(decisively_below(60.0, 1.0, 2, 85.0));
    }

    #[test]
    fn rel_ci95_stopping_signal() {
        // No usable sample → infinite CI (keep measuring, never stop on noise)
        assert_eq!(rel_ci95(&[]), f64::INFINITY);
        assert_eq!(rel_ci95(&[100.0]), f64::INFINITY);
        assert_eq!(rel_ci95(&[0.0, 0.0]), f64::INFINITY);
        // Tight repeats → tiny relative CI
        let tight = [100.0, 100.5, 99.8, 100.2];
        assert!(rel_ci95(&tight) < 0.02);
        // Wild spread → large relative CI (sd ≈ 27.1 on mean 80)
        let noisy = [100.0, 60.0, 110.0, 50.0];
        assert!(rel_ci95(&noisy) > 0.2);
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
    fn last_draft_acceptance_reads_newest_log_line() {
        let log: Arc<Mutex<VecDeque<String>>> = Arc::new(Mutex::new(VecDeque::new()));
        // no draft model ran → no line → None
        assert_eq!(last_draft_acceptance(&log), None);
        {
            let mut g = log.lock().unwrap();
            g.push_back(
                "speculative decoding: draft acceptance = 0.510 (  100 accepted /   196 generated), mean len =  1.51"
                    .to_string(),
            );
            g.push_back("eval time =   11155.39 ms /   528 tokens".to_string());
            g.push_back(
                "speculative decoding: draft acceptance = 0.578 (  519 accepted /   898 generated), mean len =  2.16"
                    .to_string(),
            );
        }
        // newest matching line wins, not the first
        assert!((last_draft_acceptance(&log).unwrap() - 0.578).abs() < 1e-9);
    }

    #[test]
    fn ordered_choices_numeric_nearest_first() {
        let k = Knob {
            name: "ncmoe".into(),
            choices: vec![
                "4".into(),
                "8".into(),
                "12".into(),
                "16".into(),
                "20".into(),
            ],
        };
        // cur=10 → |v−10| order; ties keep declaration order (stable sort)
        assert_eq!(
            ordered_choices(&k, Some("10")),
            vec![
                "8".to_string(),
                "12".to_string(),
                "4".to_string(),
                "16".to_string(),
                "20".to_string()
            ]
        );
        // non-numeric current (e.g. ctk=q8_0) → declaration order untouched
        let kv = Knob {
            name: "ctk".into(),
            choices: vec!["f16".into(), "q8_0".into()],
        };
        assert_eq!(
            ordered_choices(&kv, Some("q8_0")),
            vec!["f16".to_string(), "q8_0".to_string()]
        );
        // no current value → declaration order
        assert_eq!(ordered_choices(&k, None), k.choices);
    }

    #[test]
    fn auto_knobs_sorted_by_leverage() {
        let toks: Vec<String> = [
            "llama-server",
            "-m",
            "x.gguf",
            "-ncmoe",
            "14",
            "-ub",
            "1024",
            "-t",
            "14",
            "-ngl",
            "40",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let knobs = auto_knobs(&toks);
        let names: Vec<&str> = knobs.iter().map(|k| k.name.as_str()).collect();
        // ncmoe first (biggest win), then ub, spec-draft-n-max (absent here), t, ngl
        assert_eq!(names, vec!["ncmoe", "ub", "t", "ngl"]);
    }

    #[test]
    fn leverage_rank_unknown_knobs_sort_last() {
        assert!(leverage_rank("ncmoe") < leverage_rank("ub"));
        assert!(leverage_rank("ub") < leverage_rank("zzz"));
        assert!(leverage_rank("aaa") < leverage_rank("zzz")); // alphabetical within unknowns
    }

    #[test]
    fn warm_start_combo_picks_best_decode_ratio() {
        let dir = std::env::temp_dir().join(format!(
            "relama-warm-test-{}-{}",
            std::process::id(),
            "warm"
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let cfgp = dir.join("relama.yaml");
        let cfg = cfgp.to_str().unwrap().to_string();
        let knobs = vec![
            Knob {
                name: "ncmoe".into(),
                choices: vec!["6".into(), "10".into(), "14".into(), "18".into()],
            },
            Knob {
                name: "ub".into(),
                choices: vec!["512".into(), "1024".into()],
            },
        ];
        // Past trials for model "m" on the same GPU: ncmoe=18 slower, ncmoe=14 faster
        for (cmd, tps) in [
            ("llama-server -m /x.gguf -ncmoe 18 -ub 1024", 80.0),
            ("llama-server -m /x.gguf -ncmoe 14 -ub 1024", 95.0),
        ] {
            archive::record(
                &cfg,
                archive::EventKind::Trial,
                "m",
                cmd,
                archive::Outcome::Ok,
                archive::Measured {
                    decode_tps: Some(tps),
                    ..Default::default()
                },
                archive::Env {
                    gpu_total_mib: Some(16384),
                    ..Default::default()
                },
                None,
            );
        }
        // A different model's trial must not leak in (higher tps would win otherwise)
        archive::record(
            &cfg,
            archive::EventKind::Trial,
            "other",
            "llama-server -m /x.gguf -ncmoe 10 -ub 512",
            archive::Outcome::Ok,
            archive::Measured {
                decode_tps: Some(200.0),
                ..Default::default()
            },
            archive::Env {
                gpu_total_mib: Some(16384),
                ..Default::default()
            },
            None,
        );
        let combo = warm_start_combo(&knobs, 90.0, &cfg, "m", "/x.gguf", Some(16384)).unwrap();
        // Best = ncmoe=14 (95/90 = 1.056 ratio beats 80/90 = 0.889)
        assert_eq!(
            combo,
            vec![
                ("ncmoe".to_string(), "14".to_string()),
                ("ub".to_string(), "1024".to_string()),
            ]
        );
        // A past value outside the candidate set → no warm start (fall through to scan)
        let knobs2 = vec![
            Knob {
                name: "ncmoe".into(),
                choices: vec!["6".into(), "10".into()],
            },
            Knob {
                name: "ub".into(),
                choices: vec!["512".into(), "1024".into()],
            },
        ];
        assert!(warm_start_combo(&knobs2, 90.0, &cfg, "m", "/x.gguf", Some(16384)).is_none());
        // Empty archive → None
        let empty = std::env::temp_dir().join(format!(
            "relama-warm-empty-{}-{}",
            std::process::id(),
            "empty"
        ));
        std::fs::create_dir_all(&empty).unwrap();
        let empty_cfg = empty.join("relama.yaml");
        assert!(warm_start_combo(
            &knobs,
            90.0,
            empty_cfg.to_str().unwrap(),
            "m",
            "/x.gguf",
            Some(16384)
        )
        .is_none());
    }

    /// Synthetic 40-block model: 8000 MiB layers, 4000 MiB experts (100 MiB/layer),
    /// 8 KV heads × 256 dims, f16 → 160 KiB/token. Overhead: static COMPUTE_MIB.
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

    fn search_with_precheck(cfg: &str, gpu_total: u64, calib: Calibration) -> Search {
        let cmd = "llama-server -m /x.gguf -c 4096 -ncmoe 18";
        Search {
            config_path: cfg.to_string(),
            model: "m".into(),
            cmd_raw: cmd.into(),
            base: Suite {
                decode: 90.0,
                prefill: 1000.0,
                ttft: 100.0,
                decode_sd: 0.0,
                decode_n: 0,
                ptok_dropped: 0,
                cold: false,
                per_case: Vec::new(),
            },
            weights: Weights::from_profile(Profile::Balanced),
            plan: MeasurePlan {
                suite: SuiteConfig::builtin(),
                cold: false,
                ci_target: 0.0,
            },
            gpu_total: Some(gpu_total),
            vram_margin: VRAM_WALL_MARGIN_MIB,
            health_timeout: 60,
            reps: 3,
            port_start: 18081,
            budget: 6,
            precheck: Some(Precheck {
                info: info(),
                calib,
                gpu_total,
                margin: VRAM_WALL_MARGIN_MIB,
            }),
            base_params: archive::param_map(cmd),
            tried: BTreeSet::new(),
            best: None,
            records: Vec::new(),
            drift: None,
            control_done: false,
            round: 0,
            ctrl_combo: None,
            force_control_at: None,
            base_outputs: Vec::new(),
        }
    }

    #[test]
    fn precheck_predicts_and_honors_ran_proof() {
        let dir =
            std::env::temp_dir().join(format!("relama-precheck-{}-{}", std::process::id(), "pc"));
        std::fs::create_dir_all(&dir).unwrap();
        let cfgp = dir.join("relama.yaml");
        let cfg = cfgp.to_str().unwrap().to_string();
        // The archive proves ctx=4096 / ncmoe=4 ran OK on an 8000 MiB card (ncmoe=4 keeps
        // more experts on the GPU than ncmoe=14/16 → heavier demand)
        archive::record(
            &cfg,
            archive::EventKind::Trial,
            "m",
            "llama-server -m /x.gguf -c 4096 -ncmoe 4",
            archive::Outcome::Ok,
            archive::Measured {
                peak_vram_mib: Some(7000),
                ..Default::default()
            },
            archive::Env {
                gpu_total_mib: Some(8000),
                ..Default::default()
            },
            None,
        );
        let hw = tuner::Hardware {
            ram_total_mb: 32768,
            ram_free_mb: 16384,
            phys_cores: 16,
            vram_total_mb: Some(8000),
            vram_free_mb: Some(7000),
        };
        let calib = calibration::calibrate(&cfg, "m", "/x.gguf", &info(), &hw);
        // Calibration sees ≥1 ran-proof (ctx=4096, ncmoe=4); overhead needs ≥3 samples → static
        assert!(calib.ran(4096, 14, 0).is_some());
        assert!(calib.ran(4096, 2, 0).is_none());
        assert!(calib.ran(131072, 6, 0).is_none());
        let s = search_with_precheck(&cfg, 8000, calib);
        // ncmoe=16 @ ctx=4096: predicted 6400+640+640=7680 < 8000−256 → pass (prediction and
        // ran-proof ncmoe 4 ≤ 16 both hold)
        assert!(s.precheck_ok(&[("ncmoe".to_string(), "16".to_string())]));
        // ncmoe=6 @ ctx=4096: predicted 7400+640+640=8680 over the wall, but the archive
        // ran ncmoe=4 (heavier demand) → ran-proof overrides → pass
        assert!(s.precheck_ok(&[("ncmoe".to_string(), "6".to_string())]));
        // ncmoe=6 @ ctx=131072: predicted 7400+20480+640=28520 over the wall, no proof
        // (ran-proof needs ctx ≥ 131072) → skip
        assert!(!s.precheck_ok(&[
            ("ncmoe".to_string(), "6".to_string()),
            ("c".to_string(), "131072".to_string())
        ]));
        // Pure prediction (no ran-proof involved) matches the static-overhead estimate
        assert_eq!(
            s.predict_only(&[("ncmoe".to_string(), "16".to_string())]),
            Some(7680)
        );
        // No precheck → everything passes (inert)
        let mut s2 = search_with_precheck(&cfg, 8000, Calibration::default());
        s2.precheck = None;
        assert!(s2.precheck_ok(&[("ncmoe".to_string(), "0".to_string())]));
        assert!(s2
            .predict_only(&[("ncmoe".to_string(), "0".to_string())])
            .is_none());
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
        assert!(at_vram_wall(16120, Some(16376), 256)); // margin exactly 256 → at the wall
        assert!(!at_vram_wall(15979, Some(16376), 256)); // margin 397 → safe
        assert!(!at_vram_wall(99999, None, 256)); // no nvidia-smi → inert
                                                  // a wider guard band flips the boundary
        assert!(at_vram_wall(15979, Some(16376), 512)); // margin 397 < 512 → at the wall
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

    #[test]
    fn token_consistency_prefix_ratio() {
        assert!((token_consistency("1 2 3 4 5", "1 2 3 4 5") - 1.0).abs() < 1e-9);
        // 3 of 5 tokens share the prefix
        assert!((token_consistency("1 2 3 4 5", "1 2 3 x y") - 0.6).abs() < 1e-9);
        // diverge at the first token
        assert!((token_consistency("a b", "x y") - 0.0).abs() < 1e-9);
        // denominator is the shorter side: extra tokens don't lower the ratio
        assert!((token_consistency("1 2 3 4 5 6 7 8", "1 2 3 4") - 1.0).abs() < 1e-9);
        // empty handling: both empty → 1.0, one empty → 0.0
        assert!((token_consistency("", "") - 1.0).abs() < 1e-9);
        assert!((token_consistency("1 2", "") - 0.0).abs() < 1e-9);
    }

    #[test]
    fn canary_consistency_mean_and_none() {
        let base: Vec<String> = vec!["1 2 3 4".into(), "a b c d".into(), "x y".into()];
        // trial matches canaries 1 and 3, diverges on 2 → (1 + 0 + 1)/3
        let trial: Vec<String> = vec!["1 2 3 4".into(), "z z".into(), "x y".into()];
        assert!((canary_consistency(&trial, &base).unwrap() - 2.0 / 3.0).abs() < 1e-9);
        // no trial outputs (canary failure) or no baseline → unmeasured
        assert!(canary_consistency(&[], &base).is_none());
        assert!(canary_consistency(&trial, &[]).is_none());
    }

    #[test]
    fn touches_quality_sensitive_only_gated_knobs() {
        let cmd = "llama-server -m /x.gguf -ncmoe 14";
        let base_params = archive::param_map(cmd);
        // ctk changed → gated
        assert!(touches_quality_sensitive(
            &[("ctk".to_string(), "q8_0".to_string())],
            &base_params
        ));
        // ncmoe set to the same value as the baseline → not a change
        assert!(!touches_quality_sensitive(
            &[("ncmoe".to_string(), "14".to_string())],
            &base_params
        ));
        // ncmoe changed → gated
        assert!(touches_quality_sensitive(
            &[("ncmoe".to_string(), "8".to_string())],
            &base_params
        ));
        // a knob outside the gated set → not gated, even when changed
        assert!(!touches_quality_sensitive(
            &[("ub".to_string(), "512".to_string())],
            &base_params
        ));
    }
}
