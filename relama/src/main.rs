mod api;
mod archive;
mod calibration;
mod config;
mod manager;
mod nvml;
mod power;
mod proxy;
mod report;
mod slog;
mod state;
mod tune;
mod tuner;
mod web;

use std::sync::Arc;

use anyhow::Result;
use axum::routing::{get, post};
use axum::Router;
use clap::Parser;

use crate::config::Config;
use crate::manager::{sweep_orphan_llama_servers, Manager};
use crate::state::AppState;

/// Probe whether the HTTP service is usable: ready only once GET /ping reads pong.
/// When TCP connects but axum hasn't started serving yet, the read times out — which drives the retry.
async fn http_ping(addr: &str) -> bool {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let Ok(stream) = tokio::time::timeout(
        tokio::time::Duration::from_millis(300),
        tokio::net::TcpStream::connect(addr),
    )
    .await
    else {
        return false;
    };
    let Ok(mut stream) = stream else { return false };
    let req = b"GET /ping HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n";
    if tokio::time::timeout(
        tokio::time::Duration::from_millis(500),
        stream.write_all(req),
    )
    .await
    .is_err()
    {
        return false;
    }
    let mut buf = [0u8; 128];
    match tokio::time::timeout(
        tokio::time::Duration::from_millis(500),
        stream.read(&mut buf),
    )
    .await
    {
        Ok(Ok(n)) => String::from_utf8_lossy(&buf[..n]).contains("pong"),
        _ => false,
    }
}

/// Probe address for the listen address: 0.0.0.0 isn't routable, so probe the loopback instead.
fn probe_addr(listen: &str) -> String {
    listen
        .rsplit_once(':')
        .map(|(h, p)| {
            let h = if h == "0.0.0.0" {
                "127.0.0.1".to_string()
            } else {
                h.to_string()
            };
            format!("{h}:{p}")
        })
        .unwrap_or_else(|| listen.to_string())
}

#[tokio::main]
async fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    // The defaults are the "double-click and go" setup (LAN listen + auto-open browser); arguments only override explicitly;
    // when a bare launch fails, the console window would flash past too quickly — hold it so the error can be read
    let bare = args.is_empty();
    if let Err(e) = run(args).await {
        slog::err(format!("[relama] startup failed: {e:#}"));
        if bare {
            // on double-click the console flashes past before anything can be read; pause so the error can be read
            eprint!("Press Enter to exit... ");
            let _ = std::io::Write::flush(&mut std::io::stderr());
            let mut line = String::new();
            let _ = std::io::stdin().read_line(&mut line);
        }
        std::process::exit(1);
    }
    Ok(())
}

async fn run(args: Vec<String>) -> Result<()> {
    let cli = Cli::parse_from(std::iter::once("relama".to_string()).chain(args.clone()));
    let config_path = resolve_config_path(cli.effective_config());

    // subcommand branches: offline tools; they don't start the proxy service
    match cli.command {
        Some(Command::Tune {
            model,
            trials,
            reps,
            knobs,
            apply,
            port_start,
            force,
            profile,
            suite,
            cold,
            ci_target,
            confirm,
            vram_margin,
        }) => {
            return tune::run_tune(
                &config_path,
                &tune::TuneArgs {
                    model,
                    trials,
                    reps,
                    knobs,
                    apply,
                    port_start,
                    force,
                    profile,
                    suite,
                    cold,
                    ci_target,
                    confirm,
                    vram_margin,
                },
            )
            .await;
        }
        Some(Command::Rollback { model }) => {
            // P6: explicit user action — relama never rolls back on its own; this is the
            // "rollback needs user confirmation" half of the apply-verification loop
            return match tuner::rollback_model(&config_path, &model) {
                Ok(r) => {
                    if r.restored {
                        println!("✓ restored the pre-apply cmd for '{model}':\n  {}", r.cmd);
                        println!("  hot reload picks it up within 3 seconds; a running model restarts with the restored parameters.");
                    } else {
                        println!("'{model}' already runs the pre-apply cmd; nothing changed.");
                    }
                    if let (Some(d), Some(p)) = (r.prev_decode_tps, r.prev_prompt_tps) {
                        println!(
                            "  measured before the apply: decode {d:.1} t/s, prefill {p:.0} t/s"
                        );
                    }
                    Ok(())
                }
                Err(e) => {
                    eprintln!("rollback failed: {e:#}");
                    Err(e)
                }
            };
        }
        Some(Command::Precheck {
            model,
            knobs,
            vram_margin,
        }) => {
            return tune::run_precheck(&config_path, &model, &knobs, vram_margin).await;
        }
        Some(Command::History { model, knob }) => {
            return tune::run_history(&config_path, &model, knob.as_deref());
        }
        Some(Command::Report { model, out }) => {
            return report::run_report(&config_path, &model, &out);
        }
        None => {}
    }

    // Pre-scan the yaml's server: section (fall back to defaults on parse failure). Log init must
    // come before Config::load so config-write failures get recorded; the log path itself may be set in the yaml.
    let server = std::fs::read_to_string(&config_path)
        .ok()
        .and_then(|t| serde_yaml::from_str::<config::ServerPeek>(&t).ok())
        .and_then(|p| p.server)
        .unwrap_or_default();

    // precedence: CLI > yaml server section > built-in defaults
    let listen = cli
        .listen
        .or(server.listen)
        .unwrap_or_else(|| "0.0.0.0:8081".to_string());
    let open_flag = if cli.no_open {
        Some(false)
    } else if cli.open {
        Some(true)
    } else {
        None
    };
    let open_ui = open_flag.or(server.open_browser).unwrap_or(true);

    // Log file: --log / yaml logFile → path or off; when neither is set, default to relama.log next to the exe.
    let log_path: Option<std::path::PathBuf> = match cli.log.or(server.log_file).as_deref() {
        None | Some("") => exe_dir().map(|d| d.join("relama.log")),
        Some("off") => None,
        Some(p) => Some(std::path::PathBuf::from(p)),
    };
    let log_shown = match &log_path {
        Some(p) => match slog::init(p) {
            Ok(()) => p.display().to_string(),
            Err(e) => {
                eprintln!("[relama] can't open the log file (console output only): {p:?}: {e}");
                String::from("(open failed; console only)")
            }
        },
        None => String::from("off"),
    };

    let cfg = Config::load(&config_path)?;
    // sleep prevention (yaml keepAwake: off|always|idle):
    // - always: hold for the service lifetime
    // - idle: hold while requests are in flight or recent, release after
    //   keepAwakeIdleMinutes without requests — the OS standby timer then owns sleep
    let awake = power::start(cfg.keep_awake, cfg.keep_awake_idle_minutes);
    let awake_state = match &awake {
        Some(power::Hold::Idle(st)) => Some(Arc::clone(st)),
        _ => None,
    };
    // the lifetime guard drops when run() returns; the idle state is kept alive by its
    // watchdog task and AppState; acquisition failures are warn-only
    let _awake = awake;
    let mgr = Arc::new(Manager::new(cfg, config_path.clone())?);

    slog::out(format!("[relama] relama started, args: {args:?}"));
    slog::out(format!(
        "[relama] config: {config_path} ({} models)",
        mgr.cfg().models.len()
    ));
    slog::out(format!(
        "[relama] listening: {listen}  →  Web UI: http://{}/ui",
        listen.replace("0.0.0.0", "127.0.0.1")
    ));
    slog::out(format!("[relama] log: {log_shown}"));

    let state = AppState {
        manager: mgr.clone(),
        listen_addr: listen.clone(),
        config_path: config_path.clone(),
        awake: awake_state,
    };

    let app = Router::new()
        .route("/", get(web::index))
        .route("/ui", get(web::index))
        .route("/ui/", get(web::index))
        .route("/ping", get(api::ping))
        .route("/metrics", get(api::metrics))
        .route("/api/state", get(api::get_state))
        .route("/api/logs/{id}", get(api::get_logs))
        .route("/api/logs/stream/{id}", get(api::stream_logs))
        .route("/api/models/{id}/activate", post(api::activate_model))
        .route("/api/models/{id}/stop", post(api::stop_model))
        .route("/api/models/{id}/suggest", get(api::suggest))
        .route("/api/models/{id}/apply-suggest", post(api::apply_suggest))
        .route("/api/models/{id}/rollback", post(api::rollback_model))
        .fallback(proxy::proxy_handler)
        .with_state(state);

    let listener = match tokio::net::TcpListener::bind(&listen).await {
        Ok(l) => l,
        Err(e) if e.kind() == std::io::ErrorKind::AddrInUse => {
            // The port is held by another process — most often a previous relama instance that
            // survived (or a zombie whose listener never died). Probe it so the message says what
            // to do instead of only printing the OS error.
            let probe = probe_addr(&listen);
            if http_ping(&probe).await {
                anyhow::bail!(
                    "port {listen} is already in use and an instance is answering on it: another relama is running — use it (Web UI: http://{probe}/ui) instead of starting a second one"
                );
            }
            let port = listen.rsplit(':').next().unwrap_or("");
            anyhow::bail!(
                "port {listen} is already in use but nothing answers on it: a stale process holds it — find the PID (Windows: netstat -ano | findstr :{port}) and kill it, or start with --listen on a free port (bind failed: {e})"
            );
        }
        Err(e) => return Err(e.into()),
    };

    // Orphan sweep: when relama was hard-killed last time (console closed / taskkill /F), its
    // kill_on_drop never ran and leftover llama-server.exe processes still hold VRAM — the first
    // load would die with CUDA OOM. The bind above succeeded, so this instance owns the port and
    // has spawned no children yet: everything found is a leftover. (Windows only; no-op elsewhere.)
    let killed = sweep_orphan_llama_servers().await;
    if !killed.is_empty() {
        let pids: Vec<String> = killed.iter().map(|p| p.to_string()).collect();
        slog::out(format!(
            "[relama] startup sweep: killed leftover llama-server.exe (PIDs: {})",
            pids.join(", ")
        ));
    }

    // -open: wait until the HTTP service is truly up (/ping returns pong) before opening the default browser
    if open_ui {
        let url = format!("http://{}/ui", listen.replace("0.0.0.0", "127.0.0.1"));
        let probe = probe_addr(&listen);
        tokio::spawn(async move {
            // probe every 500ms, wait at most 30s; a browser opened before the service is up just shows a blank page
            for _ in 0..60 {
                if http_ping(&probe).await {
                    break;
                }
                tokio::time::sleep(tokio::time::Duration::from_millis(500)).await;
            }
            #[cfg(windows)]
            let _ = std::process::Command::new("cmd")
                .args(["/C", "start", "", &url])
                .spawn();
            #[cfg(target_os = "macos")]
            let _ = std::process::Command::new("open").arg(&url).spawn();
            #[cfg(all(unix, not(target_os = "macos")))]
            let _ = std::process::Command::new("xdg-open").arg(&url).spawn();
        });
    }

    // background: GPU stats polling (temperature/VRAM/utilization, NVIDIA)
    let gpu_mgr = mgr.clone();
    tokio::spawn(async move {
        crate::manager::gpu_poll_loop(gpu_mgr).await;
    });

    // background: active-model health watchdog — probes the running backend's /health so a zombie
    // left by sleep/resume is reaped and the next request reloads it (see health_watch_loop)
    let hw_mgr = mgr.clone();
    tokio::spawn(async move {
        crate::manager::health_watch_loop(hw_mgr).await;
    });

    // background: idle TTL check
    let ttl_mgr = mgr.clone();
    tokio::spawn(async move {
        loop {
            tokio::time::sleep(tokio::time::Duration::from_secs(10)).await;
            ttl_mgr.tick_ttl().await;
        }
    });

    // background: config hot reload (poll file contents roughly every 3s; yaml edits take effect immediately,
    // running models aren't disturbed, and added/removed models apply right away)
    let watch_mgr = mgr.clone();
    let watch_path = config_path.clone();
    tokio::spawn(async move {
        let mut last_text = std::fs::read_to_string(&watch_path).unwrap_or_default();
        loop {
            tokio::time::sleep(tokio::time::Duration::from_secs(3)).await;
            let text = match std::fs::read_to_string(&watch_path) {
                Ok(t) => t,
                Err(_) => continue, // file briefly moved or locked; retry next round
            };
            if text == last_text {
                continue;
            }
            match Config::load(&watch_path) {
                Ok(new_cfg) => {
                    last_text = text;
                    let msg = watch_mgr.apply_config(new_cfg).await;
                    slog::out(format!("[relama] {msg}"));
                }
                Err(e) => {
                    // broken config: keep running on the old config, just warn
                    slog::err(format!(
                        "[relama] config hot reload failed (keeping the old config): {e}"
                    ));
                    last_text = text; // without updating, retries would spam the log
                }
            }
        }
    });

    // background: startup preload (hooks.on_startup.preload); activate in order, the last stays running
    if let Some(preload) = mgr.cfg().hooks.as_ref().and_then(|h| h.on_startup.as_ref()) {
        if !preload.preload.is_empty() {
            let p_mgr = mgr.clone();
            let ids = preload.preload.clone();
            tokio::spawn(async move {
                p_mgr.preload(&ids).await;
            });
        }
    }

    // ctrl-c / SIGTERM → stop running models, then exit
    // note: tokio's ctrl_c() only catches SIGINT on Unix; SIGTERM (kill, systemd stop)
    // must be hooked separately, or a killed relama leaves the model processes as orphans.
    let shutdown_mgr = mgr.clone();
    tokio::spawn(async move {
        #[cfg(unix)]
        let term = async {
            match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
                Ok(mut s) => {
                    s.recv().await;
                }
                Err(_) => std::future::pending::<()>().await,
            }
        };
        #[cfg(unix)]
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {}
            _ = term => {}
        }
        #[cfg(not(unix))]
        let _ = tokio::signal::ctrl_c().await;
        slog::err("[relama] shutdown signal received, stopping models...".to_string());
        shutdown_mgr.shutdown_all().await;
        std::process::exit(0);
    });

    axum::serve(listener, app).await?;
    Ok(())
}

/// Command-line interface (clap derive; --help/-h, --version/-V and usage errors come from clap's standard).
/// RELAMA_VERSION is stamped by build.rs: crate version plus the short git hash of the build commit.
#[derive(Parser, Debug)]
#[command(
    name = "relama",
    version = env!("RELAMA_VERSION"),
    about = "Multi-model hot-swap proxy: switches llama-server based on the model each client request names"
)]
struct Cli {
    /// Config file path (same as --config; default relama.yaml: looked for in the working directory first, then the exe directory)
    #[arg(value_name = "CONFIG")]
    config: Option<String>,

    /// Config file path
    #[arg(short = 'c', long = "config", value_name = "PATH")]
    config_path: Option<String>,

    /// Listen address (default 0.0.0.0:8081; also settable via yaml server.listen)
    #[arg(short = 'l', long = "listen", value_name = "ADDR")]
    listen: Option<String>,

    /// Open the browser automatically after startup (on by default)
    #[arg(long = "open")]
    open: bool,

    /// Don't open the browser (overrides the default)
    #[arg(long = "no-open", conflicts_with = "open")]
    no_open: bool,

    /// Path to relama's own log file; off = console only (default relama.log next to the exe; also settable via yaml server.logFile)
    #[arg(long = "log", value_name = "PATH|OFF")]
    log: Option<String>,

    #[command(subcommand)]
    command: Option<Command>,
}

/// Subcommands
#[derive(clap::Subcommand, Debug)]
enum Command {
    /// Automatic launch-parameter tuning: repeatedly starts llama-server on a temporary port, measures and scores it, writes the best back to the config
    Tune {
        /// Model id (the key under models: in the yaml)
        model: String,

        /// Number of search trials (default 12; the first 3 use full probes to establish the baseline comparison, later ones use quick probes for pruning)
        #[arg(long, default_value_t = 12)]
        trials: usize,

        /// Repetitions per scoring probe (default 2, averaged to resist jitter)
        #[arg(long, default_value_t = 2)]
        reps: usize,

        /// Explicit knob search space, repeatable: --tune ncmoe=4,8,16 --tune ub=256..2048:256
        /// When omitted, only -ncmoe / -ub already in cmd get neighbor values around the current one
        #[arg(long = "tune", value_name = "FLAG=VALUES")]
        knobs: Vec<String>,

        /// Write the best parameters back to relama.yaml (skipped when no better than the baseline) and update the measured database
        #[arg(long)]
        apply: bool,

        /// Starting port for the temporary trial ports (default 18081, avoiding commonly used service ports)
        #[arg(long = "port-start", value_name = "PORT", default_value_t = 18081)]
        port_start: u16,

        /// Skip the "a Relama model is running" conflict check (OOM risk)
        #[arg(long)]
        force: bool,

        /// Workload profile for scoring: interactive | bulk | balanced
        /// (default: the model's yaml `profile`, else balanced)
        #[arg(long, value_name = "PROFILE")]
        profile: Option<String>,

        /// Probe-suite config JSON (default: the built-in coding-agent suite;
        /// schema: doc/tune-suite-config.md)
        #[arg(long, value_name = "PATH")]
        suite: Option<String>,

        /// Probe the server's very first generation (before warm-up) as the
        /// prefill/ttft anchor — measures cold-start cost, not the warm steady state
        #[arg(long)]
        cold: bool,

        /// Adaptive reps: keep adding rounds until the pooled decode CI95 is within
        /// this relative target (default 0 = fixed --reps; e.g. 0.05 = ±5% CI)
        #[arg(long = "ci-target", value_name = "RATIO", default_value_t = 0.0)]
        ci_target: f64,

        /// After the search, re-measure the best combo and the runner-up in
        /// interleaved cycles (arm order alternates each cycle) and report the
        /// paired diff — a ranking only counts when it survives re-measurement.
        /// Bare `--confirm` = 3 cycles; `--confirm 5` = 5 cycles
        #[arg(long, value_name = "CYCLES", default_missing_value = "3", num_args = 0..=1)]
        confirm: Option<usize>,

        /// VRAM guard band: a peak within this many MiB of the card limit counts
        /// as "at the wall" (default 256)
        #[arg(long = "vram-margin", value_name = "MIB", default_value_t = tune::VRAM_WALL_MARGIN_MIB)]
        vram_margin: u64,
    },

    /// Restore a model's launch command to what it was before the last tuner apply
    /// (the baseline in relama-tuner.json records the replaced cmd and its measured speeds)
    Rollback {
        /// Model id (the key under models: in the yaml)
        model: String,
    },

    /// Pre-flight feasibility check for a tune run (no side effects): reads the archive +
    /// GGUF and prints what the search's VRAM pre-check would decide for every candidate
    /// in the knob space. Nothing is spawned, no VRAM is touched — safe to run while the
    /// model serves, and cheap enough to run before committing to a multi-hour tune.
    Precheck {
        /// Model id (the key under models: in the yaml)
        model: String,

        /// Explicit knob search space, repeatable (same syntax as tune: --tune ncmoe=16,18,20)
        #[arg(long = "tune", value_name = "FLAG=VALUES")]
        knobs: Vec<String>,

        /// VRAM guard band in MiB (same as tune's --vram-margin, default 256)
        #[arg(long = "vram-margin", value_name = "MIB", default_value_t = tune::VRAM_WALL_MARGIN_MIB)]
        vram_margin: u64,
    },

    /// Cross-round tuning history for one model, read from the measurement archive
    /// (relama-archive.jsonl): per-parameter-combo summaries with dates, plus — with
    /// --knob — single-knob comparisons across dates so a direction needs ≥2 reproductions
    History {
        /// Model id (the key under models: in the yaml)
        model: String,

        /// Single-knob cross-date comparison for this knob (e.g. --knob ncmoe)
        #[arg(long, value_name = "NAME")]
        knob: Option<String>,
    },

    /// Render a self-contained HTML report for one model: conclusions, per-case
    /// comparison over the sample distribution, interactive charts, and detail
    /// tables. Reads relama-archive.jsonl + relama-tuner.json next to the config;
    /// the output file works offline with no external requests.
    Report {
        /// Model id (the key under models: in the yaml)
        model: String,

        /// Output HTML path (default: tune-report.html in the current directory)
        #[arg(long, value_name = "PATH", default_value = "tune-report.html")]
        out: String,
    },
}

impl Cli {
    /// Config path: --config/-c takes precedence over the positional argument, then defaults to relama.yaml
    fn effective_config(&self) -> &str {
        self.config_path
            .as_deref()
            .or(self.config.as_deref())
            .unwrap_or("relama.yaml")
    }
}

/// Directory containing the exe (the log defaults to a file next to it)
fn exe_dir() -> Option<std::path::PathBuf> {
    std::env::current_exe()
        .ok()
        .and_then(|e| e.parent().map(|p| p.to_path_buf()))
}

/// When a relative path isn't found in the current working directory, look again in the exe directory:
/// double-clicking the exe makes the working directory the exe directory, but shortcuts and scheduled
/// tasks may run elsewhere; keeping relama.yaml next to the exe is the reliable choice. If neither
/// location has it, return as-is so the load error explains clearly.
fn resolve_config_path(p: &str) -> String {
    let path = std::path::Path::new(p);
    if path.is_absolute() || path.exists() {
        return p.to_string();
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let alt = dir.join(path);
            if alt.exists() {
                return alt.to_string_lossy().into_owned();
            }
        }
    }
    p.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cli(argv: &[&str]) -> Cli {
        Cli::try_parse_from(std::iter::once("relama").chain(argv.iter().copied())).unwrap()
    }

    #[test]
    fn no_args_all_none() {
        // no arguments → all None; defaults fall to the yaml server section / built-in defaults
        let c = cli(&[]);
        assert_eq!(c.effective_config(), "relama.yaml");
        assert_eq!(c.listen, None);
        assert!(!c.open && !c.no_open);
        assert_eq!(c.log, None);
    }

    #[test]
    fn explicit_flags_recorded() {
        let c = cli(&[
            "--config",
            "x.yaml",
            "--listen",
            "1.2.3.4:9",
            "--no-open",
            "--log",
            "off",
        ]);
        assert_eq!(c.effective_config(), "x.yaml");
        assert_eq!(c.listen.as_deref(), Some("1.2.3.4:9"));
        assert!(c.no_open);
        assert_eq!(c.log.as_deref(), Some("off"));
        // the positional argument acts as config; --config takes precedence over the positional argument
        assert_eq!(cli(&["y.yaml"]).effective_config(), "y.yaml");
        assert_eq!(
            cli(&["y.yaml", "--config", "x.yaml"]).effective_config(),
            "x.yaml"
        );
        // short options
        assert_eq!(
            cli(&["-c", "z.yaml", "-l", "1.2.3.4:9"]).listen.as_deref(),
            Some("1.2.3.4:9")
        );
    }

    #[test]
    fn help_and_version_are_standard() {
        use clap::error::ErrorKind;
        for h in ["-h", "--help"] {
            let e = Cli::try_parse_from(["relama", h]).unwrap_err();
            assert_eq!(e.kind(), ErrorKind::DisplayHelp, "{h} should show help");
        }
        for v in ["-V", "--version"] {
            let e = Cli::try_parse_from(["relama", v]).unwrap_err();
            assert_eq!(
                e.kind(),
                ErrorKind::DisplayVersion,
                "{v} should show the version"
            );
        }
    }

    #[test]
    fn unknown_arg_rejected() {
        let e = Cli::try_parse_from(["relama", "-nope"]).unwrap_err();
        assert_eq!(e.kind(), clap::error::ErrorKind::UnknownArgument);
        // --open and --no-open are mutually exclusive
        let e = Cli::try_parse_from(["relama", "--open", "--no-open"]).unwrap_err();
        assert_eq!(e.kind(), clap::error::ErrorKind::ArgumentConflict);
    }

    #[test]
    fn tune_subcommand_parsed() {
        let c = cli(&[
            "tune",
            "qwen3",
            "--trials",
            "5",
            "--reps",
            "1",
            "--tune",
            "ncmoe=4,8",
            "--apply",
            "--port-start",
            "19000",
            "--force",
            "--profile",
            "interactive",
            "--suite",
            "suite.json",
            "--cold",
            "--ci-target",
            "0.05",
            "--confirm",
            "5",
            "--vram-margin",
            "512",
        ]);
        match c.command {
            Some(Command::Tune {
                model,
                trials,
                reps,
                knobs,
                apply,
                port_start,
                force,
                profile,
                suite,
                cold,
                ci_target,
                confirm,
                vram_margin,
            }) => {
                assert_eq!(model, "qwen3");
                assert_eq!((trials, reps), (5, 1));
                assert_eq!(knobs, vec!["ncmoe=4,8".to_string()]);
                assert!(apply && force);
                assert_eq!(port_start, 19000);
                assert_eq!(profile.as_deref(), Some("interactive"));
                assert_eq!(suite.as_deref(), Some("suite.json"));
                assert!(cold);
                assert!((ci_target - 0.05).abs() < 1e-12);
                assert_eq!(confirm, Some(5));
                assert_eq!(vram_margin, 512);
            }
            _ => panic!("expected the Tune subcommand"),
        }
        // bare --confirm takes its default cycle count
        let c = cli(&["tune", "m", "--confirm"]);
        match c.command {
            Some(Command::Tune { confirm, .. }) => assert_eq!(confirm, Some(3)),
            _ => panic!("expected the Tune subcommand"),
        }
        // defaults
        let c = cli(&["tune", "m"]);
        match c.command {
            Some(Command::Tune {
                trials,
                reps,
                knobs,
                apply,
                port_start,
                force,
                profile,
                suite,
                cold,
                ci_target,
                confirm,
                vram_margin,
                ..
            }) => {
                assert_eq!((trials, reps), (12, 2));
                assert!(knobs.is_empty() && !apply && !force);
                assert_eq!(port_start, 18081);
                assert!(profile.is_none());
                assert!(suite.is_none() && !cold);
                assert_eq!(ci_target, 0.0);
                assert!(confirm.is_none());
                assert_eq!(vram_margin, 256);
            }
            _ => panic!("expected the Tune subcommand"),
        }
        // without a subcommand, command is None and the normal proxy flow runs
        assert!(cli(&[]).command.is_none());
    }

    #[test]
    fn rollback_subcommand_parsed() {
        let c = cli(&["rollback", "qwen4"]);
        match c.command {
            Some(Command::Rollback { model }) => assert_eq!(model, "qwen4"),
            _ => panic!("expected the Rollback subcommand"),
        }
        // rollback without a model id is a usage error
        let e = Cli::try_parse_from(["relama", "rollback"]).unwrap_err();
        assert_eq!(e.kind(), clap::error::ErrorKind::MissingRequiredArgument);
    }

    #[test]
    fn precheck_subcommand_parsed() {
        let c = cli(&["precheck", "qwen4", "--tune", "ncmoe=16,18,20"]);
        match c.command {
            Some(Command::Precheck {
                model,
                knobs,
                vram_margin,
            }) => {
                assert_eq!(model, "qwen4");
                assert_eq!(knobs, vec!["ncmoe=16,18,20".to_string()]);
                assert_eq!(vram_margin, 256);
            }
            _ => panic!("expected the Precheck subcommand"),
        }
        // a custom guard band flows through
        let c = cli(&["precheck", "qwen4", "--vram-margin", "384"]);
        match c.command {
            Some(Command::Precheck { vram_margin, .. }) => assert_eq!(vram_margin, 384),
            _ => panic!("expected the Precheck subcommand"),
        }
        // knobs are optional (falls back to the cmd's neighbor values)
        let c = cli(&["precheck", "qwen4"]);
        match c.command {
            Some(Command::Precheck { knobs, .. }) => assert!(knobs.is_empty()),
            _ => panic!("expected the Precheck subcommand"),
        }
    }

    #[test]
    fn history_subcommand_parsed() {
        let c = cli(&["history", "qwen4", "--knob", "ncmoe"]);
        match c.command {
            Some(Command::History { model, knob }) => {
                assert_eq!(model, "qwen4");
                assert_eq!(knob.as_deref(), Some("ncmoe"));
            }
            _ => panic!("expected the History subcommand"),
        }
        // --knob is optional
        let c = cli(&["history", "qwen4"]);
        match c.command {
            Some(Command::History { knob, .. }) => assert!(knob.is_none()),
            _ => panic!("expected the History subcommand"),
        }
    }

    #[test]
    fn resolve_config_path_untouched_when_usable() {
        assert_eq!(resolve_config_path("/abs/relama.yaml"), "/abs/relama.yaml");
        // the test cwd is the crate root and Cargo.toml exists → returned as-is
        assert_eq!(resolve_config_path("Cargo.toml"), "Cargo.toml");
        // not found in either location → returned as-is so the load error explains clearly
        assert_eq!(
            resolve_config_path("no-such-file.yaml"),
            "no-such-file.yaml"
        );
    }
}
