use anyhow::{bail, Context, Result};
use indexmap::IndexMap;
use serde::Deserialize;

/// Relama config file (YAML)
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Config {
    /// Model health-check timeout (seconds), default 120
    #[serde(default = "default_health_timeout")]
    pub health_check_timeout: u64,
    /// Idle auto-unload seconds; 0 = never
    #[serde(default)]
    pub global_ttl: u64,
    /// Optional API key list (no auth when empty)
    #[serde(default)]
    pub api_keys: Vec<String>,
    #[serde(default)]
    pub port_start: u16,
    pub models: IndexMap<String, ModelCfg>,
    #[serde(default)]
    pub hooks: Option<Hooks>,
    /// Sleep-prevention mode (opt-in, default "off"):
    /// - "off": relama never holds a sleep prevention.
    /// - "always": idle-sleep prevention held for the process lifetime — insurance against
    ///   unexpected idle sleep (timer resets, other apps' non-forced requests).
    /// - "idle": activity-aware — hold while a request is in flight or one arrived within
    ///   keepAwakeIdleMinutes; release afterwards and let the OS standby timer decide when
    ///   the machine sleeps (the timer must be > 0 for auto-sleep to happen).
    ///
    /// Manual forced sleeps are never blocked; acquisition failure only warns. Established
    /// at startup; yaml edits need a restart. See power.rs.
    #[serde(default)]
    pub keep_awake: KeepAwakeMode,
    /// Grace period (minutes) for "idle" mode: release the hold after this long with no
    /// request in flight and none arrived. Default 30. In-flight requests always hold
    /// regardless of this value.
    #[serde(default = "default_keep_awake_idle_minutes")]
    pub keep_awake_idle_minutes: u64,
}

/// Values of the yaml `keepAwake` knob (string enum; absent = "off").
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
pub enum KeepAwakeMode {
    /// No hold (default) — old configs keep their behavior.
    #[default]
    #[serde(rename = "off")]
    Off,
    /// Hold for the process lifetime.
    #[serde(rename = "always")]
    Always,
    /// Activity-aware hold: release after keepAwakeIdleMinutes without requests.
    #[serde(rename = "idle")]
    Idle,
}

/// The yaml server: section — relama's own settings (precedence: CLI > yaml > built-in defaults,
/// changes need a restart). Not part of Config: log init runs before Config::load,
/// so the early pre-scan here is what makes it work; duplicating it in Config would be a dead field.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ServerCfg {
    /// Listen address, default 0.0.0.0:8081
    #[serde(default)]
    pub listen: Option<String>,
    /// Path to relama's own log file, or "off"; default relama.log next to the exe (relative paths are relative to the working directory)
    #[serde(default)]
    pub log_file: Option<String>,
    /// Open the browser automatically at startup, default true
    #[serde(default)]
    pub open_browser: Option<bool>,
}

/// For the pre-scan: only cares about the yaml server section; other parse errors are ignored
/// (log init runs before Config::load, but the log path itself may be set in the yaml)
#[derive(Debug, Default, Deserialize)]
pub struct ServerPeek {
    #[serde(default)]
    pub server: Option<ServerCfg>,
}

fn default_health_timeout() -> u64 {
    120
}

fn default_keep_awake_idle_minutes() -> u64 {
    30
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Hooks {
    #[serde(default)]
    pub on_startup: Option<OnStartup>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct OnStartup {
    /// Model ids to preload at startup (activated in order; the last stays running)
    #[serde(default)]
    pub preload: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelCfg {
    #[serde(default)]
    pub name: Option<String>,
    pub cmd: String,
    /// Model aliases: clients requesting these names get this model
    #[serde(default)]
    pub aliases: Vec<String>,
    /// Environment variables injected at startup, format ["KEY=VALUE", ...]
    #[serde(default)]
    pub env: Vec<String>,
    /// This model's idle-unload seconds, overriding globalTTL:
    /// 0 = never unload; -1 or absent = follow globalTTL; positive = use this value
    #[serde(default)]
    pub ttl: Option<i64>,
    #[serde(default)]
    pub filters: Option<Filters>,
    /// Workload profile for the tuner's scoring weights (P5): "interactive" | "bulk" |
    /// "balanced"; absent = balanced (the historical behavior). CLI --profile overrides.
    #[serde(default)]
    pub profile: Option<String>,
    /// Workload envelope (P5): what the client needs at runtime — e.g. a coding agent
    /// needs its working context plus an output cap plus compaction headroom. Absent =
    /// unconstrained (old configs keep their behavior).
    #[serde(default)]
    pub envelope: Option<Envelope>,
}

/// The workload envelope (P5): the minimum context the workload needs. Suggest-engine
/// advice must not eat into it (the 2026-12-14 compaction lesson: running ctx with zero
/// margin under the working set broke compaction with empty responses).
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Envelope {
    /// Minimum context size the workload requires; ctx suggestions stay at or above it
    #[serde(default)]
    pub min_ctx: Option<u64>,
}

/// Request-body parameter rewriting before forwarding
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Filters {
    /// Parameters to strip, comma-separated string: "temperature, top_p" (model is never stripped)
    #[serde(default)]
    pub strip_params: Option<String>,
    /// Parameters to set/override. A key ending with `?` = set only when the request didn't provide it
    #[serde(default)]
    pub set_params: Option<indexmap::IndexMap<String, serde_json::Value>>,
}

impl Config {
    pub fn load(path: &str) -> Result<Config> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("failed to read config: {path}"))?;
        let cfg: Config = serde_yaml::from_str(&text)
            .with_context(|| format!("failed to parse config: {path}"))?;
        if cfg.models.is_empty() {
            bail!("the config contains no models (models:)");
        }
        for (id, m) in &cfg.models {
            if m.cmd.trim().is_empty() {
                bail!("model {id} has an empty cmd");
            }
        }
        Ok(cfg)
    }

    pub fn port_start(&self) -> u16 {
        if self.port_start >= 1024 {
            self.port_start
        } else {
            5800
        }
    }

    pub fn display_name<'a>(id: &'a str, cfg: &'a ModelCfg) -> &'a str {
        cfg.name.as_deref().unwrap_or(id)
    }
}

/// Substitute ${PORT} in the cmd string with the actual port, then split into
/// program + args with shell semantics (double quotes, single quotes, backslash escapes; Windows-path compatible).
pub fn parse_cmd(cmd_raw: &str, port: u16) -> (String, Vec<String>) {
    let substituted = cmd_raw.replace("${PORT}", &port.to_string());
    // on Windows backslashes are path separators (D:\models\...); they must not be eaten as shell escapes
    let tokens = tokenize_impl(&substituted, cfg!(windows));
    let mut it = tokens.into_iter();
    match it.next() {
        Some(prog) => (prog, it.collect()),
        None => (String::new(), vec![]),
    }
}

#[cfg(test)]
fn tokenize(s: &str) -> Vec<String> {
    tokenize_impl(s, false)
}

/// windows=true: backslashes are ordinary characters (Windows paths), no escaping outside quotes;
/// windows=false: escapes follow Unix shell semantics.
fn tokenize_impl(s: &str, windows: bool) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    let mut has = false;
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            ' ' | '\t' | '\n' | '\r' => {
                if has {
                    tokens.push(std::mem::take(&mut cur));
                    has = false;
                }
            }
            '\'' => {
                has = true;
                for c2 in chars.by_ref() {
                    if c2 == '\'' {
                        break;
                    }
                    cur.push(c2);
                }
            }
            '"' => {
                has = true;
                loop {
                    match chars.next() {
                        // on Unix a backslash inside double quotes escapes the next character; on Windows it's kept literally
                        Some('\\') if !windows => match chars.next() {
                            Some(esc) => cur.push(esc),
                            None => break,
                        },
                        Some('"') => break,
                        Some(c2) => cur.push(c2),
                        None => break,
                    }
                }
            }
            '\\' => {
                has = true;
                if windows {
                    cur.push(c);
                } else if let Some(esc) = chars.next() {
                    cur.push(esc);
                }
            }
            _ => {
                cur.push(c);
                has = true;
            }
        }
    }
    if has {
        tokens.push(cur);
    }
    tokens
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_cmd_simple() {
        let (prog, args) = parse_cmd("llama-server\n-m a.gguf --port ${PORT}\n-c 131072", 5801);
        assert_eq!(prog, "llama-server");
        assert!(args.contains(&"a.gguf".to_string()));
        assert!(args.contains(&"--port".to_string()));
        assert!(args.contains(&"5801".to_string()));
    }

    #[test]
    fn test_tokenize_quotes() {
        let t = tokenize(r#"a "b c" 'd e' f"#);
        assert_eq!(t, vec!["a", "b c", "d e", "f"]);
    }

    /// Windows mode: path backslashes must be kept as-is (that's exactly what real user configs look like)
    #[test]
    fn test_windows_paths_kept() {
        let s = "llama-server -m D:\\models\\qwen4\\UD-IQ3_XXS\\Qwen4-35B-00001-of-00002.gguf --port 5801";
        let t = tokenize_impl(s, true);
        assert_eq!(t[0], "llama-server");
        assert!(
            t.contains(&"D:\\models\\qwen4\\UD-IQ3_XXS\\Qwen4-35B-00001-of-00002.gguf".to_string())
        );
        assert!(t.contains(&"5801".to_string()));
    }

    #[test]
    fn test_windows_quoted_path_with_spaces() {
        let t = tokenize_impl(r#"prog "D:\My Models\a.gguf" -c 4096"#, true);
        assert_eq!(t, vec!["prog", "D:\\My Models\\a.gguf", "-c", "4096"]);
    }

    /// P5: per-model profile + envelope parse; old configs (no keys) stay None
    #[test]
    fn test_model_profile_and_envelope() {
        let m: ModelCfg = serde_yaml::from_str(
            "cmd: llama-server -m x.gguf\nprofile: interactive\nenvelope:\n  minCtx: 40000\n",
        )
        .unwrap();
        assert_eq!(m.profile.as_deref(), Some("interactive"));
        assert_eq!(m.envelope.unwrap().min_ctx, Some(40000));
        // backward compat: neither key → None (old configs keep their behavior)
        let m2: ModelCfg = serde_yaml::from_str("cmd: llama-server -m x.gguf\n").unwrap();
        assert!(m2.profile.is_none());
        assert!(m2.envelope.is_none());
        // envelope with only minCtx absent → Some(Envelope) with min_ctx None
        let m3: ModelCfg = serde_yaml::from_str("cmd: x\nenvelope: {}\n").unwrap();
        assert!(m3.envelope.unwrap().min_ctx.is_none());
    }

    #[test]
    fn test_server_section_peek() {
        // no server section → None; all fields fall back to defaults
        let p: ServerPeek = serde_yaml::from_str("models: {}\n").unwrap();
        assert!(p.server.is_none());
        // only the keys we care about; unknown keys are ignored
        let p: ServerPeek = serde_yaml::from_str(
            "server:\n  listen: 127.0.0.1:9\n  openBrowser: false\n  logFile: x.log\nwhatever: 1\n",
        )
        .unwrap();
        let s = p.server.unwrap();
        assert_eq!(s.listen.as_deref(), Some("127.0.0.1:9"));
        assert_eq!(s.open_browser, Some(false));
        assert_eq!(s.log_file.as_deref(), Some("x.log"));
    }

    /// keepAwake knob: absent → Off (old configs keep their behavior); string enum parses;
    /// bad values are parse errors; idleMinutes defaults to 30 and can be overridden
    #[test]
    fn test_keep_awake_knob() {
        let c: Config = serde_yaml::from_str("models:\n  m:\n    cmd: x\n").unwrap();
        assert_eq!(c.keep_awake, KeepAwakeMode::Off);
        assert_eq!(c.keep_awake_idle_minutes, 30);
        let c: Config =
            serde_yaml::from_str("keepAwake: always\nmodels:\n  m:\n    cmd: x\n").unwrap();
        assert_eq!(c.keep_awake, KeepAwakeMode::Always);
        let c: Config = serde_yaml::from_str(
            "keepAwake: idle\nkeepAwakeIdleMinutes: 5\nmodels:\n  m:\n    cmd: x\n",
        )
        .unwrap();
        assert_eq!(c.keep_awake, KeepAwakeMode::Idle);
        assert_eq!(c.keep_awake_idle_minutes, 5);
        // the knob was never shipped as a bool: old bool/unknown values are parse errors
        assert!(
            serde_yaml::from_str::<Config>("keepAwake: true\nmodels:\n  m:\n    cmd: x\n").is_err()
        );
        assert!(
            serde_yaml::from_str::<Config>("keepAwake: bogus\nmodels:\n  m:\n    cmd: x\n")
                .is_err()
        );
    }
}
