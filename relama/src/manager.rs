use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{anyhow, Result};
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::{Child, Command};
use tokio::sync::Mutex as AsyncMutex;

use crate::config::{parse_cmd, Config, ModelCfg};

#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ModelState {
    Stopped,
    Starting,
    Running,
    Failed,
}

/// Speed statistics of the most recent generation (server-side measured values from llama-server logs)
#[derive(Debug, Clone, Copy, serde::Serialize)]
pub struct PerfSample {
    pub prompt_tps: Option<f64>,     // prompt processing speed tok/s
    pub decode_tps: Option<f64>,     // generation speed tok/s
    pub prompt_tps_ema: Option<f64>, // moving average (alpha=0.3, smoothed across requests)
    pub decode_tps_ema: Option<f64>,
    pub prompt_tokens: Option<u64>,
    pub completion_tokens: Option<u64>,
    // speculative-decoding stats; None when not in speculative mode
    pub draft_acceptance: Option<f64>, // acceptance rate 0–1
    pub draft_accepted: Option<u64>,
    pub draft_generated: Option<u64>,
    pub draft_mean_len: Option<f64>,
    pub at: u64, // unix seconds of the last update
}

/// GPU stats (NVIDIA, via nvidia-smi; None when unavailable)
#[derive(Debug, Clone, Copy, serde::Serialize)]
pub struct GpuStats {
    pub temp_c: Option<f64>,
    pub util_pct: Option<u64>,
    pub mem_used_mb: Option<u64>,
    pub mem_total_mb: Option<u64>,
    pub power_draw_w: Option<f64>,
    pub power_limit_w: Option<f64>,
    pub peak_temp_c: Option<f64>, // peak since this run began
    pub peak_mem_used_mb: Option<u64>,
    pub at: u64,
}

/// CPU + RAM stats (sysinfo — zero process spawn, cross-platform; always available)
#[derive(Debug, Clone, Copy, serde::Serialize)]
pub struct CpuStats {
    /// Overall CPU usage, 0-100 (average across all logical cores)
    pub cpu_pct: f64,
    /// Busiest single logical core, 0-100
    pub cpu_core_max_pct: f64,
    pub cpu_count: u32,
    pub ram_used_mb: u64,
    pub ram_total_mb: u64,
    pub at: u64,
}

#[derive(Debug)]
struct LogBuf {
    lines: VecDeque<(u64, String)>, // (unix seconds, text)
    cap: usize,
}

impl LogBuf {
    fn new(cap: usize) -> Self {
        LogBuf {
            lines: VecDeque::new(),
            cap,
        }
    }
    fn push(&mut self, line: String) {
        let t = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        if self.lines.len() >= self.cap {
            self.lines.pop_front();
        }
        self.lines.push_back((t, line));
    }
}

pub struct Model {
    pub id: String,
    pub name: String,
    /// Live log push (SSE subscription for the Web UI)
    pub log_tx: tokio::sync::broadcast::Sender<(u64, String)>,
    pub state: Mutex<ModelState>,
    pub port: Mutex<Option<u16>>,
    child: Mutex<Option<Child>>,
    /// (cmd, env) the current process was spawned with — reconcile_config_drift compares
    /// this against the live config to catch a running process holding stale parameters
    spawn_params: Mutex<Option<(String, Vec<String>)>>,
    expected_stop: AtomicBool,
    pub started_at: Mutex<Option<Instant>>,
    pub last_error: Mutex<Option<String>>,
    pub perf: Mutex<Option<PerfSample>>,
    pub load_secs: Mutex<Option<f64>>, // last load time (spawn → health check passed)
    log: Arc<Mutex<LogBuf>>,
}

impl Model {
    fn new(id: &str, cfg: &ModelCfg) -> Arc<Model> {
        let (log_tx, _) = tokio::sync::broadcast::channel::<(u64, String)>(256);
        Arc::new(Model {
            id: id.to_string(),
            name: Config::display_name(id, cfg).to_string(),
            log_tx,
            state: Mutex::new(ModelState::Stopped),
            port: Mutex::new(None),
            child: Mutex::new(None),
            spawn_params: Mutex::new(None),
            expected_stop: AtomicBool::new(false),
            started_at: Mutex::new(None),
            last_error: Mutex::new(None),
            perf: Mutex::new(None),
            load_secs: Mutex::new(None),
            log: Arc::new(Mutex::new(LogBuf::new(3000))),
        })
    }

    pub fn get_state(&self) -> ModelState {
        *self.state.lock().unwrap()
    }

    /// Append a log line and broadcast it to SSE subscribers
    pub fn push_log(&self, line: String) {
        self.log.lock().unwrap().push(line.clone());
        // send returns Err when there are no subscribers; ignoring it is fine
        let _ = self.log_tx.send((
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0),
            line,
        ));
    }

    pub fn log_tail(&self, n: usize) -> Vec<(u64, String)> {
        let buf = self.log.lock().unwrap();
        let start = buf.lines.len().saturating_sub(n);
        buf.lines.iter().skip(start).cloned().collect()
    }
}

#[derive(Clone)]
pub struct Active {
    pub id: String,
    pub port: u16,
    pub last_req: Arc<AtomicU64>,
}

pub struct Manager {
    cfg: RwLock<Config>,
    models: RwLock<Vec<Arc<Model>>>,
    pub active: Arc<RwLock<Option<Active>>>,
    switch_lock: AsyncMutex<()>,
    next_port: AtomicU32,
    pub http: reqwest::Client,
    pub gpu: Arc<RwLock<Option<GpuStats>>>,
    pub cpu: Arc<RwLock<Option<CpuStats>>>,
    /// Path to relama.yaml: the smart-param measured feedback (relama-tuner.json) lives next to it
    config_path: String,
    /// Consecutive 5xx responses from the current backend, keyed by model id — zombie detection
    /// for "the HTTP server answers but every completion 500s" (CUDA broken after sleep/resume)
    bad_responses: Mutex<(String, u32)>,
}

impl Manager {
    pub fn new(cfg: Config, config_path: String) -> Result<Manager> {
        let http = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .build()?;
        let start_port = cfg.port_start();
        let models: Vec<Arc<Model>> = cfg.models.iter().map(|(id, m)| Model::new(id, m)).collect();
        Ok(Manager {
            cfg: RwLock::new(cfg),
            models: RwLock::new(models),
            active: Arc::new(RwLock::new(None)),
            switch_lock: AsyncMutex::new(()),
            next_port: AtomicU32::new(start_port as u32),
            http,
            gpu: Arc::new(RwLock::new(None)),
            cpu: Arc::new(RwLock::new(None)),
            config_path,
            bad_responses: Mutex::new((String::new(), 0)),
        })
    }

    /// Config snapshot (small object; cloning is cheap)
    pub fn cfg(&self) -> Config {
        self.cfg.read().unwrap().clone()
    }

    /// Model list snapshot
    pub fn model_list(&self) -> Vec<Arc<Model>> {
        self.models.read().unwrap().clone()
    }

    /// Find a model by id / display name / alias (names and aliases are read from the current cfg, so hot reload takes effect immediately)
    pub fn resolve(&self, name: &str) -> Option<Arc<Model>> {
        let cfg = self.cfg();
        self.model_list().into_iter().find(|m| {
            m.id == name
                || cfg.models.get(&m.id).is_some_and(|c| {
                    c.name.as_deref() == Some(name) || c.aliases.iter().any(|a| a == name)
                })
        })
    }

    pub fn get(&self, id: &str) -> Option<Arc<Model>> {
        self.model_list().into_iter().find(|m| m.id == id)
    }

    pub fn active_info(&self) -> Option<Active> {
        self.active.read().unwrap().clone()
    }

    pub fn gpu_stats(&self) -> Option<GpuStats> {
        *self.gpu.read().unwrap()
    }

    pub fn cpu_stats(&self) -> Option<CpuStats> {
        *self.cpu.read().unwrap()
    }

    fn alloc_port(&self) -> Result<u16> {
        for _ in 0..200 {
            let p = self.next_port.load(Ordering::Relaxed);
            if p >= 65530 {
                return Err(anyhow!("port pool exhausted"));
            }
            // probe bind to confirm the port is free (released right after the probe)
            match std::net::TcpListener::bind(("127.0.0.1", p as u16)) {
                Ok(l) => {
                    drop(l);
                    self.next_port.store(p + 1, Ordering::Relaxed);
                    return Ok(p as u16);
                }
                Err(_) => {
                    self.next_port.store(p + 1, Ordering::Relaxed);
                }
            }
        }
        Err(anyhow!("no free port found"))
    }

    /// Start the model and wait for the health check to pass. The caller must hold switch_lock.
    async fn start_locked(&self, m: Arc<Model>) -> Result<(), String> {
        let st = m.get_state();
        if st == ModelState::Running || st == ModelState::Starting {
            return Ok(());
        }
        let port = self.alloc_port().map_err(|e| e.to_string())?;
        *m.port.lock().unwrap() = Some(port);
        *m.started_at.lock().unwrap() = None;
        *m.last_error.lock().unwrap() = None;
        m.expected_stop.store(false, Ordering::Relaxed);
        *m.state.lock().unwrap() = ModelState::Starting;

        m.push_log(format!("[relama] starting {} (port {})", m.id, port));

        // cmd/env are read from the current cfg (no Model rebuild needed after hot reload)
        let mc = self.cfg().models.get(&m.id).cloned();
        let cmd_raw = mc.as_ref().map(|c| c.cmd.clone()).unwrap_or_default();
        let (prog, args) = parse_cmd(&cmd_raw, port);
        if prog.is_empty() {
            *m.state.lock().unwrap() = ModelState::Failed;
            return Err("cmd parse failed".into());
        }
        // record what this process actually runs with: reconcile_config_drift compares
        // this against the live config and restarts models whose parameters went stale
        *m.spawn_params.lock().unwrap() = Some((
            cmd_raw.clone(),
            mc.as_ref().map(|c| c.env.clone()).unwrap_or_default(),
        ));

        let t_spawn = Instant::now();

        let mut cmd = Command::new(&prog);
        cmd.args(&args)
            .env("PORT", port.to_string())
            .env("MODEL", &m.id);
        // per-model environment variables (yaml: env: ["KEY=VALUE"])
        if let Some(mc) = &mc {
            for kv in &mc.env {
                if let Some((k, v)) = kv.split_once('=') {
                    cmd.env(k, v);
                }
            }
        }
        cmd.stdin(std::process::Stdio::null())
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

        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(e) => {
                let msg = format!("start failed: {e}");
                *m.state.lock().unwrap() = ModelState::Failed;
                *m.last_error.lock().unwrap() = Some(msg.clone());
                m.push_log(format!("[relama] {msg}"));
                return Err(msg);
            }
        };

        self.spawn_log_readers(
            &m,
            child.stdout.take(),
            child.stderr.take(),
            &self.config_path,
        );
        *m.child.lock().unwrap() = Some(child);

        // watch for process exit in the background
        self.spawn_exit_monitor(m.clone(), self.active.clone());

        // health-check polling
        let hct = self.cfg().health_check_timeout;
        let timeout = Duration::from_secs(hct.max(5));
        let deadline = tokio::time::Instant::now() + timeout;
        let url = format!("http://127.0.0.1:{port}/health");
        loop {
            // a concurrent stop (apply_config stopping a cmd-changed model, or an explicit
            // stop) sets expected_stop and reaps the child: abort here instead of polling a
            // dead port until the health timeout — stop_inner already left the model
            // Stopped, and marking it Failed would clobber that while holding switch_lock
            // for the whole timeout. The next request starts it with the current config.
            if m.expected_stop.load(Ordering::Relaxed) {
                return Err(self.abort_superseded(&m).await);
            }
            if tokio::time::Instant::now() >= deadline {
                self.stop_inner(&m).await;
                let msg = oom_self_heal(
                    &m,
                    &format!(
                        "health check timed out after {hct}s; model {} not ready",
                        m.id
                    ),
                )
                .await;
                *m.state.lock().unwrap() = ModelState::Failed;
                *m.last_error.lock().unwrap() = Some(msg.clone());
                m.push_log(format!("[relama] {msg}"));
                return Err(msg);
            }
            // fail immediately if the process exited; don't wait out the full timeout
            let exited_early = {
                let mut guard = m.child.lock().unwrap();
                match guard.as_mut() {
                    Some(c) => matches!(c.try_wait(), Ok(Some(_))),
                    None => false,
                }
            };
            if exited_early {
                self.stop_inner(&m).await;
                let msg =
                    oom_self_heal(&m, "process exited before becoming ready; see the logs").await;
                *m.state.lock().unwrap() = ModelState::Failed;
                *m.last_error.lock().unwrap() = Some(msg.clone());
                m.push_log(format!("[relama] {msg}"));
                return Err(msg);
            }
            match self.http.get(&url).send().await {
                Ok(resp) if resp.status().is_success() => break,
                _ => tokio::time::sleep(Duration::from_millis(800)).await,
            }
        }

        // final guard before committing Running: a stop that landed during the last health
        // probe must not be clobbered back to Running — that would leave a "Running" model
        // whose process stop_inner already killed.
        if m.expected_stop.load(Ordering::Relaxed) {
            return Err(self.abort_superseded(&m).await);
        }
        *m.state.lock().unwrap() = ModelState::Running;
        *m.started_at.lock().unwrap() = Some(Instant::now());
        *m.load_secs.lock().unwrap() = Some(t_spawn.elapsed().as_secs_f64());
        m.push_log(format!(
            "[relama] {} ready (loaded in {:.1}s)",
            m.id,
            t_spawn.elapsed().as_secs_f64()
        ));
        // measured-feedback loop: record this successful load (served is confirmed by the first
        // generation log). NVML gives the resident VRAM at health-check time and the card total;
        // both are None without an NVIDIA driver (the archive event still gets written).
        let gpu = crate::nvml::query_nvml().await;
        crate::tuner::record_load(
            &self.config_path,
            &m.id,
            &cmd_raw,
            gpu.as_ref().and_then(|g| g.mem_used_mb),
            gpu.and_then(|g| g.mem_total_mb),
            *m.load_secs.lock().unwrap(),
        );

        // set as the active model
        let act = Active {
            id: m.id.clone(),
            port,
            last_req: Arc::new(AtomicU64::new(now_secs())),
        };
        *self.active.write().unwrap() = Some(act);
        Ok(())
    }

    /// Abort an in-progress start after a concurrent stop: reap the child (it may still be
    /// held if the stop landed before the spawn), leave the model Stopped as stop_inner set
    /// it — never Failed — and return the message to log and hand back as the start error.
    async fn abort_superseded(&self, m: &Arc<Model>) -> String {
        self.stop_inner(m).await;
        let msg = format!(
            "{} start superseded by a concurrent stop; the next request will load the current config",
            m.id
        );
        m.push_log(format!("[relama] {msg}"));
        msg
    }

    fn spawn_log_reader<R>(&self, m: &Arc<Model>, r: R, prefix: &'static str, cfg_path: String)
    where
        R: tokio::io::AsyncRead + Unpin + Send + 'static,
    {
        let m = m.clone();
        tokio::spawn(async move {
            let mut lines = BufReader::new(r).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                if line.trim().is_empty() {
                    continue;
                }
                m.push_log(format!("{prefix}{line}"));
                extract_perf(&m, &cfg_path, &line);
                extract_draft(&m, &line);
            }
        });
    }

    fn spawn_log_readers(
        &self,
        m: &Arc<Model>,
        out: Option<tokio::process::ChildStdout>,
        err: Option<tokio::process::ChildStderr>,
        cfg_path: &str,
    ) {
        if let Some(r) = out {
            self.spawn_log_reader(m, r, "", cfg_path.to_string());
        }
        if let Some(r) = err {
            self.spawn_log_reader(m, r, "[err] ", cfg_path.to_string());
        }
    }

    fn spawn_exit_monitor(&self, m: Arc<Model>, active: Arc<RwLock<Option<Active>>>) {
        // poll try_wait: avoids holding a std MutexGuard across an await (the future must be Send)
        tokio::spawn(async move {
            loop {
                let exited = {
                    let mut guard = m.child.lock().unwrap();
                    match guard.as_mut() {
                        Some(c) => matches!(c.try_wait(), Ok(Some(_))),
                        // child was taken by stop_inner → exit the monitor
                        None => true,
                    }
                };
                if exited {
                    break;
                }
                tokio::time::sleep(Duration::from_secs(2)).await;
            }
            if m.expected_stop.load(Ordering::Relaxed) {
                return; // intentional stop; nothing to do
            }
            let msg = "process exited unexpectedly (see the logs)".to_string();
            m.push_log(format!("[relama] {msg}"));
            *m.state.lock().unwrap() = ModelState::Failed;
            *m.last_error.lock().unwrap() = Some(msg);
            // if it is the active model, clear the active state
            let mut act = active.write().unwrap();
            if act.as_ref().map(|a| a.id == m.id).unwrap_or(false) {
                *act = None;
            }
        });
    }

    /// Stop the model process (internal implementation without locking)
    async fn stop_inner(&self, m: &Arc<Model>) {
        m.expected_stop.store(true, Ordering::Relaxed);
        let pid = {
            let mut guard = m.child.lock().unwrap();
            guard.as_mut().and_then(|c| c.id())
        };
        if let Some(pid) = pid {
            #[cfg(windows)]
            {
                // kill the process tree so a lingering llama-server doesn't hold VRAM
                let _ = Command::new("taskkill")
                    .args(["/PID", &pid.to_string(), "/T", "/F"])
                    .stdout(std::process::Stdio::null())
                    .stderr(std::process::Stdio::null())
                    .status()
                    .await;
            }
            #[cfg(not(windows))]
            let _ = pid;
        }
        // kill the child handle directly (take it out of the lock before awaiting; a guard held across an await makes the future non-Send)
        let c_opt: Option<tokio::process::Child> = m.child.lock().unwrap().take();
        if let Some(mut c) = c_opt {
            let _ = c.start_kill();
            let _ = c.wait().await;
        }
        *m.port.lock().unwrap() = None;
        *m.started_at.lock().unwrap() = None;
        {
            let mut st = m.state.lock().unwrap();
            if *st != ModelState::Failed {
                *st = ModelState::Stopped;
            }
        }
        m.push_log(format!("[relama] {} stopped", m.id));
        // clear the active state
        let mut act = self.active.write().unwrap();
        if act.as_ref().map(|a| a.id == m.id).unwrap_or(false) {
            *act = None;
        }
    }

    /// Stop the model (public)
    pub async fn stop(&self, id: &str) -> Result<()> {
        let _lock = self.switch_lock.lock().await;
        let m = self.get(id).ok_or_else(|| anyhow!("unknown model: {id}"))?;
        self.stop_inner(&m).await;
        Ok(())
    }

    /// Activate (hot-swap) the model: stop the others, start the target and wait until ready
    pub async fn activate(&self, id: &str) -> Result<()> {
        let _lock = self.switch_lock.lock().await;
        let m = self.get(id).ok_or_else(|| anyhow!("unknown model: {id}"))?;
        // already the current model and running → nothing to do
        {
            let act = self.active.read().unwrap();
            if act.as_ref().map(|a| a.id == id).unwrap_or(false)
                && m.get_state() == ModelState::Running
            {
                return Ok(());
            }
        }
        // stop other running models (VRAM hosts only one model at a time)
        let other_id = {
            let act = self.active.read().unwrap();
            act.as_ref().filter(|a| a.id != id).map(|a| a.id.clone())
        };
        if let Some(oid) = other_id {
            if let Some(other) = self.get(&oid) {
                self.stop_inner(&other).await;
            }
        }
        self.start_locked(m).await.map_err(|e| anyhow!(e))?;
        Ok(())
    }

    /// Force-restart a model even while it reports Running. The proxy calls this when forwarding
    /// fails at the connect phase: a backend that answers nothing is treated as dead even though
    /// its state still says Running — the zombie case after sleep/resume (the process lives, its
    /// listener is gone). stop_inner kills the process tree, then start_locked loads it again.
    pub async fn restart(&self, id: &str) -> Result<(), String> {
        let _lock = self.switch_lock.lock().await;
        let m = self.get(id).ok_or_else(|| format!("unknown model: {id}"))?;
        self.stop_inner(&m).await;
        self.start_locked(m).await
    }

    /// Mark a model failed and drop it from active without restarting — the next request starts it
    /// fresh. The zombie detectors (health watchdog, 5xx strikes) use this so a sick backend stops
    /// receiving traffic instead of failing every request.
    pub async fn reap_active(&self, id: &str, reason: &str) {
        let _lock = self.switch_lock.lock().await;
        let still_active = self
            .active
            .read()
            .unwrap()
            .as_ref()
            .map(|a| a.id == id)
            .unwrap_or(false);
        if !still_active {
            return; // already replaced or stopped meanwhile; nothing to reap
        }
        let Some(m) = self.get(id) else { return };
        self.stop_inner(&m).await;
        *m.state.lock().unwrap() = ModelState::Failed;
        *m.last_error.lock().unwrap() = Some(reason.to_string());
        m.push_log(format!("[relama] {reason}"));
    }

    /// Record a forwarded response for zombie detection: 3 consecutive 5xx (503 excluded — it can
    /// mean transient overload) marks the backend dead and returns true so the caller reaps it;
    /// any other status resets the count. The response itself is passed through either way — the
    /// reaped model is restarted by the next request.
    pub fn note_response(&self, id: &str, status: u16) -> bool {
        let mut g = self.bad_responses.lock().unwrap();
        if status >= 500 && status != 503 {
            if g.0 == id {
                g.1 += 1;
            } else {
                g.0 = id.to_string();
                g.1 = 1;
            }
            if g.1 >= 3 {
                g.0.clear();
                g.1 = 0;
                return true;
            }
            return false;
        }
        g.0.clear();
        g.1 = 0;
        false
    }

    /// Idle-TTL check (called periodically in the background).
    /// Per-model ttl takes priority: 0 = never unload, -1/absent = follow globalTTL.
    pub async fn tick_ttl(&self) {
        let act = self.active_info();
        let Some(a) = act else { return };
        let effective = {
            let cfg = self.cfg();
            let model_ttl = self
                .model_list()
                .into_iter()
                .find(|m| m.id == a.id)
                .and_then(|m| cfg.models.get(&m.id).and_then(|mc| mc.ttl));
            match model_ttl {
                Some(t) if t >= 0 => t as u64,
                _ => cfg.global_ttl,
            }
        };
        if effective == 0 {
            return;
        }
        let idle = now_secs().saturating_sub(a.last_req.load(Ordering::Relaxed));
        if idle >= effective {
            let _ = self.stop(a.id.as_str()).await;
        }
    }

    /// Cleanup before process exit
    pub async fn shutdown_all(&self) {
        let act = self.active_info();
        if let Some(a) = act {
            if let Some(m) = self.get(&a.id) {
                self.stop_inner(&m).await;
            }
        }
        for m in self.model_list() {
            if m.get_state() == ModelState::Running {
                self.stop_inner(&m).await;
            }
        }
    }

    /// Startup preload (hooks.on_startup.preload): activate in order; each previous one is
    /// displaced (a single card hosts one model at a time), the last stays running.
    /// Called in the background; failures don't affect the service.
    pub async fn preload(&self, ids: &[String]) {
        for id in ids {
            if self.resolve(id).is_none() {
                crate::slog::err(format!("[relama] preload: unknown model {id}, skipping"));
                continue;
            }
            match self.activate(id).await {
                Ok(()) => crate::slog::out(format!("[relama] preload: {id} ready")),
                Err(e) => crate::slog::err(format!("[relama] preload: {id} failed: {e}")),
            }
        }
    }

    /// Config hot reload: per-model runtime parameters (cmd/env/aliases/ttl/filters) are always
    /// read from cfg; all that's needed here is: stop removed models, add new ones to the list,
    /// replace cfg. The run state of same-named models is preserved as-is. Returns a log message.
    pub async fn apply_config(&self, new_cfg: Config) -> String {
        let (removed, added, cmd_changed) = {
            // block scope: the read-lock guard is released before any await
            let old = self.cfg.read().unwrap();
            let removed: Vec<String> = old
                .models
                .keys()
                .filter(|k| !new_cfg.models.contains_key(*k))
                .cloned()
                .collect();
            let added: Vec<String> = new_cfg
                .models
                .keys()
                .filter(|k| !old.models.contains_key(*k))
                .cloned()
                .collect();
            let cmd_changed: Vec<String> = new_cfg
                .models
                .iter()
                .filter(|(k, v)| old.models.get(*k).map(|o| o.cmd != v.cmd).unwrap_or(false))
                .map(|(k, _)| k.clone())
                .collect();
            (removed, added, cmd_changed)
        };

        // removed models: stop them if still running
        for id in &removed {
            if let Some(m) = self.get(id) {
                if m.get_state() != ModelState::Stopped {
                    self.stop_inner(&m).await;
                }
            }
        }
        // models with a changed cmd: the process still runs the old cmd → stop it, so the
        // next request loads the new one. The guard matches the removed-model loop above:
        // a Starting model must be stopped too, or it finishes loading with the old params
        // and keeps running them (a config switch racing an in-flight start would otherwise
        // leave a stale process alive). start_locked aborts promptly on the expected_stop
        // flag (see the health-loop guard), so stopping mid-start is cheap.
        for id in &cmd_changed {
            if let Some(m) = self.get(id) {
                if m.get_state() != ModelState::Stopped {
                    self.stop_inner(&m).await;
                }
            }
        }

        // update the model table: existing ids reuse the original Arc (preserving run state); new ids get new models
        let old_list = self.model_list();
        let mut next: Vec<Arc<Model>> = Vec::new();
        for (id, mc) in &new_cfg.models {
            match old_list.iter().find(|m| m.id == *id) {
                Some(m) => next.push(m.clone()),
                None => next.push(Model::new(id, mc)),
            }
        }
        *self.models.write().unwrap() = next;
        let count = new_cfg.models.len();
        *self.cfg.write().unwrap() = new_cfg;

        let mut msg = format!("config hot-reloaded ({count} models)");
        if !added.is_empty() {
            msg.push_str(&format!(", added: {}", added.join(", ")));
        }
        if !removed.is_empty() {
            msg.push_str(&format!(", removed: {}", removed.join(", ")));
        }
        if !cmd_changed.is_empty() {
            msg.push_str(&format!(
                ", cmd changed (effective on next start): {}",
                cmd_changed.join(", ")
            ));
        }
        msg
    }
}

/// Background: health watchdog for the active model. Even with no incoming request, its /health is
/// probed every 10s, so a backend that survived sleep/resume as a zombie (process alive, listener
/// dead or CUDA broken) is noticed proactively instead of failing every client request. After
/// 3 consecutive failed probes the model is reaped (marked Failed, active cleared) and the next
/// request starts it fresh. A passing probe, a model switch, or a non-Running state resets the
/// strike count; Starting is left to start_locked's own health polling. Each tick also runs the
/// config-drift backstop (reconcile_config_drift) over every model, active or not.
pub async fn health_watch_loop(mgr: Arc<Manager>) {
    const STRIKES: u32 = 3;
    let mut strikes: u32 = 0;
    let mut watched = String::new();
    loop {
        tokio::time::sleep(Duration::from_secs(10)).await;
        // config-drift backstop: checks every model, not just the active one, and runs
        // even when nothing is active
        reconcile_config_drift(&mgr).await;
        let Some(act) = mgr.active_info() else {
            strikes = 0;
            watched.clear();
            continue;
        };
        if act.id != watched {
            watched = act.id.clone();
            strikes = 0;
        }
        let Some(m) = mgr.get(&act.id) else {
            continue;
        };
        if m.get_state() != ModelState::Running {
            strikes = 0;
            continue;
        }
        let url = format!("http://127.0.0.1:{}/health", act.port);
        let ok = match tokio::time::timeout(Duration::from_secs(5), mgr.http.get(&url).send()).await
        {
            Ok(Ok(resp)) => resp.status().is_success(),
            _ => false,
        };
        if ok {
            strikes = 0;
            continue;
        }
        strikes += 1;
        if strikes < STRIKES {
            continue;
        }
        strikes = 0;
        let reason = format!(
            "health check failed {STRIKES} times in a row; marked failed, the next request will restart it"
        );
        crate::slog::err(format!(
            "[relama] model {}: {reason} (zombie backend? — e.g. left over from sleep/resume)",
            act.id
        ));
        mgr.reap_active(&act.id, &reason).await;
    }
}

/// Do the model's recorded spawn (cmd, env) differ from its current config entry?
/// Never spawned (None) → no drift; a model missing from cfg (removed) is the removal
/// loop in apply_config's case, not drift.
fn params_drifted(m: &Model, mc: &ModelCfg) -> bool {
    m.spawn_params
        .lock()
        .unwrap()
        .as_ref()
        .is_some_and(|(cmd, env)| *cmd != mc.cmd || *env != mc.env)
}

/// Config-drift backstop, run from health_watch_loop every tick: a Running model whose
/// recorded spawn params no longer match the live config gets restarted so it picks up
/// the current cmd/env. apply_config stops models whose cmd changed, but a stop racing an
/// in-flight start can miss — the old process finishes loading and is marked Running with
/// stale params — and this pass catches that plus any other path that leaves a process
/// running parameters the config no longer describes. Only Running models are considered:
/// a Starting model reads cmd from cfg at spawn time, and if cfg moved mid-start the next
/// tick catches it once it reaches Running. Returns the ids acted on (the restart itself
/// may still fail — e.g. the new params don't fit VRAM — which is logged, not returned).
pub async fn reconcile_config_drift(mgr: &Manager) -> Vec<String> {
    let cfg = mgr.cfg();
    let mut acted = Vec::new();
    for m in mgr.model_list() {
        if m.get_state() != ModelState::Running {
            continue;
        }
        let Some(mc) = cfg.models.get(&m.id) else {
            continue;
        };
        if !params_drifted(&m, mc) {
            continue;
        }
        crate::slog::out(format!(
            "[relama] model {} is running with stale params (config drifted); restarting to apply the current cmd/env",
            m.id
        ));
        m.push_log(
            "[relama] config drift detected — restarting with the current cmd/env".to_string(),
        );
        acted.push(m.id.clone());
        if let Err(e) = mgr.restart(&m.id).await {
            crate::slog::err(format!("[relama] drift restart failed for {}: {e}", m.id));
        }
    }
    acted
}

/// Kill leftover llama-server.exe processes (Windows only; a no-op elsewhere).
///
/// relama stops its children via kill_on_drop + taskkill, but when relama itself is hard-killed
/// (console window closed, taskkill /F) neither runs: the spawned llama-server.exe stays alive
/// holding ~15GB of VRAM, and the next start dies with CUDA OOM — client retries then repeat the
/// ~80s load → crash loop.
///
/// Both call sites guarantee safety: at startup the port bind has already succeeded (this instance
/// owns the service and has spawned no children yet — anything found is a leftover), and after a
/// failed start relama's own child has already been stopped. Returns the killed PIDs.
#[cfg(windows)]
pub async fn sweep_orphan_llama_servers() -> Vec<u32> {
    use std::os::windows::process::CommandExt;
    // tasklist is a fast native query; PowerShell would cost about a second
    let out = tokio::task::spawn_blocking(|| {
        let mut cmd = std::process::Command::new("tasklist");
        cmd.args(["/FI", "IMAGENAME eq llama-server.exe", "/FO", "CSV", "/NH"]);
        cmd.stdout(std::process::Stdio::piped());
        cmd.stderr(std::process::Stdio::null());
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
        cmd.output()
    })
    .await;
    let Ok(Ok(out)) = out else {
        return Vec::new();
    };
    if !out.status.success() {
        return Vec::new();
    }
    // CSV rows: "llama-server.exe","21564","Console","1","2,150,840 K";
    // when nothing matches, tasklist prints an "INFO: No tasks..." notice instead — skipped below
    let text = String::from_utf8_lossy(&out.stdout);
    let mut pids: Vec<u32> = Vec::new();
    for line in text.lines() {
        let mut cols = line.split(',');
        cols.next(); // image name
        if let Some(pid) = cols.next().map(|s| s.trim_matches('"').trim()) {
            if let Ok(pid) = pid.parse::<u32>() {
                pids.push(pid);
            }
        }
    }
    for pid in &pids {
        let _ = tokio::task::spawn_blocking({
            let pid = *pid;
            move || {
                let mut cmd = std::process::Command::new("taskkill");
                cmd.args(["/PID", &pid.to_string(), "/T", "/F"]);
                cmd.stdout(std::process::Stdio::null());
                cmd.stderr(std::process::Stdio::null());
                cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
                cmd.status()
            }
        })
        .await;
    }
    pids
}

/// Non-Windows: no sweep — a dev machine may run its own llama-server; killing it would surprise.
#[cfg(not(windows))]
pub async fn sweep_orphan_llama_servers() -> Vec<u32> {
    Vec::new()
}

/// Do the model's recent log lines show a CUDA out-of-memory failure? llama-server prints
/// "CUDA error: out of memory" — or "failed to fit params to free device memory" when it refuses
/// to fit — right before aborting.
fn log_indicates_oom(m: &Arc<Model>) -> bool {
    m.log_tail(300).iter().any(|(_, line)| {
        let l = line.to_lowercase();
        l.contains("out of memory") || l.contains("failed to fit params to free device memory")
    })
}

/// After a failed start: when the logs show CUDA OOM, VRAM is almost certainly held by a leftover
/// llama-server.exe (see sweep_orphan_llama_servers) → sweep it so the next request can load, and
/// turn the generic failure message into a diagnosis. Non-OOM failures pass through unchanged.
async fn oom_self_heal(m: &Arc<Model>, base: &str) -> String {
    if !log_indicates_oom(m) {
        return base.to_string();
    }
    let killed = sweep_orphan_llama_servers().await;
    let msg = if killed.is_empty() {
        format!("{base} (CUDA OOM: no leftover llama-server.exe found — check the model parameters against free VRAM)")
    } else {
        let pids: Vec<String> = killed.iter().map(|p| p.to_string()).collect();
        format!("{base} (CUDA OOM: leftover llama-server.exe PID {} killed; the next request will load again)", pids.join(", "))
    };
    crate::slog::err(format!("[relama] {msg}"));
    msg
}

// llama-server logs after each generation (server-side measured speed, independent of the client):
//   prompt eval time =     175.68 ms /    58 tokens (    3.03 ms per token,   329.03 tokens per second)
//          eval time =   11155.39 ms /   528 tokens (   21.13 ms per token,    47.33 tokens per second)
static RE_PROMPT: OnceLock<regex::Regex> = OnceLock::new();
static RE_DECODE: OnceLock<regex::Regex> = OnceLock::new();
// speculative decoding: draft acceptance = 0.578 (  519 accepted /   898 generated), mean len =  2.16
static RE_DRAFT: OnceLock<regex::Regex> = OnceLock::new();

fn extract_draft(m: &Arc<Model>, line: &str) {
    if !line.contains("draft acceptance") {
        return;
    }
    let re = RE_DRAFT.get_or_init(|| {
        regex::Regex::new(
            r"draft acceptance =\s*([\d.]+)\s*\(\s*(\d+)\s*accepted\s*/\s*(\d+)\s*generated\),\s*mean len =\s*([\d.]+)",
        )
        .unwrap()
    });
    let Some(caps) = re.captures(line) else {
        return;
    };
    let (acc, acc_n, gen_n, len) = match (
        caps[1].parse().ok(),
        caps[2].parse().ok(),
        caps[3].parse().ok(),
        caps[4].parse().ok(),
    ) {
        (Some(a), Some(x), Some(g), Some(l)) => (a, x, g, l),
        _ => return,
    };
    let mut guard = m.perf.lock().unwrap();
    let prev = guard.take();
    let p = prev.unwrap_or(PerfSample {
        prompt_tps: None,
        decode_tps: None,
        prompt_tps_ema: None,
        decode_tps_ema: None,
        prompt_tokens: None,
        completion_tokens: None,
        draft_acceptance: None,
        draft_accepted: None,
        draft_generated: None,
        draft_mean_len: None,
        at: 0,
    });
    *guard = Some(PerfSample {
        draft_acceptance: Some(acc),
        draft_accepted: Some(acc_n),
        draft_generated: Some(gen_n),
        draft_mean_len: Some(len),
        ..p
    });
}

fn extract_perf(m: &Arc<Model>, cfg_path: &str, line: &str) {
    if !line.contains("tokens per second") {
        return;
    }
    let is_prompt = line.contains("prompt eval time");
    let re = if is_prompt {
        RE_PROMPT.get_or_init(|| {
            regex::Regex::new(
                r"prompt eval time =\s*[\d.]+\s*ms\s*/\s*(\d+)\s*tokens\s*\([^)]*?([\d.]+)\s*tokens per second",
            )
            .unwrap()
        })
    } else {
        RE_DECODE.get_or_init(|| {
            regex::Regex::new(
                r"(?:^|\s)eval time =\s*[\d.]+\s*ms\s*/\s*(\d+)\s*tokens\s*\([^)]*?([\d.]+)\s*tokens per second",
            )
            .unwrap()
        })
    };
    let Some(caps) = re.captures(line) else {
        return;
    };
    let Some(tokens) = caps[1].parse::<u64>().ok() else {
        return;
    };
    let Some(tps) = caps[2].parse::<f64>().ok() else {
        return;
    };
    // merge into the previous sample (prompt and decode arrive as two log lines)
    const ALPHA: f64 = 0.3;
    let mut guard = m.perf.lock().unwrap();
    let prev = guard.take();
    let (
        mut prompt_tps,
        mut decode_tps,
        mut prompt_tps_ema,
        mut decode_tps_ema,
        mut prompt_tokens,
        mut completion_tokens,
    ) = match prev {
        Some(ref p) => (
            p.prompt_tps,
            p.decode_tps,
            p.prompt_tps_ema,
            p.decode_tps_ema,
            p.prompt_tokens,
            p.completion_tokens,
        ),
        None => (None, None, None, None, None, None),
    };
    if is_prompt {
        prompt_tps = Some(tps);
        prompt_tokens = Some(tokens);
        prompt_tps_ema = Some(match prompt_tps_ema {
            Some(e) => e * (1.0 - ALPHA) + tps * ALPHA,
            None => tps,
        });
    } else {
        decode_tps = Some(tps);
        completion_tokens = Some(tokens);
        decode_tps_ema = Some(match decode_tps_ema {
            Some(e) => e * (1.0 - ALPHA) + tps * ALPHA,
            None => tps,
        });
        // a generation completed = this load is measured as usable; confirm the smart-param feedback loop
        crate::tuner::mark_served(cfg_path, &m.id);
    }
    *guard = Some(PerfSample {
        prompt_tps,
        decode_tps,
        prompt_tps_ema,
        decode_tps_ema,
        prompt_tokens,
        completion_tokens,
        draft_acceptance: prev.as_ref().and_then(|p| p.draft_acceptance),
        draft_accepted: prev.as_ref().and_then(|p| p.draft_accepted),
        draft_generated: prev.as_ref().and_then(|p| p.draft_generated),
        draft_mean_len: prev.as_ref().and_then(|p| p.draft_mean_len),
        at: now_secs(),
    });
}

/// Background: periodically poll CPU/RAM (sysinfo, zero spawn, cross-platform) and GPU
/// (NVIDIA via NVML — zero process spawn, runtime-loaded nvml.dll/libnvidia-ml.so; falls back
/// to the nvidia-smi subprocess when NVML is unavailable). CPU/RAM refresh every tick
/// regardless of model state; GPU is only queried when a model is running.
pub async fn gpu_poll_loop(mgr: Arc<Manager>) {
    // sysinfo: refresh_cpu() populates the logical-core list once; usage is diff-based, so
    // the first in-loop refresh (5s later) already yields a real value.
    let mut sys = sysinfo::System::new();
    sys.refresh_cpu();
    let mut gpu_notice = false;
    loop {
        tokio::time::sleep(Duration::from_secs(5)).await;
        // CPU + RAM: always (sysinfo — no process spawn, works on Linux/macOS/Windows alike)
        sys.refresh_cpu_usage();
        sys.refresh_memory();
        *mgr.cpu.write().unwrap() = cpu_stats_from(&sys);
        // GPU: only when a model is running
        let any_running = mgr
            .model_list()
            .iter()
            .any(|m| m.get_state() == ModelState::Running);
        if !any_running {
            *mgr.gpu.write().unwrap() = None;
            continue;
        }
        // Prefer NVML (zero spawn); fall back to the nvidia-smi subprocess when NVML is absent.
        let mut stats = crate::nvml::query_nvml().await;
        if stats.is_none() && nvidia_smi_present() {
            stats = query_nvidia_smi().await;
        }
        if stats.is_none() && !gpu_notice {
            eprintln!(
                "[relama] GPU stats unavailable (NVML absent; nvidia-smi not found or failed)"
            );
            gpu_notice = true;
        }
        if let Some(mut stats) = stats {
            // peak = maximum since any model has been running this round (reset after all stop)
            let mut g = mgr.gpu.write().unwrap();
            match g.as_ref() {
                Some(prev) => {
                    stats.peak_temp_c =
                        max_opt(max_opt(prev.peak_temp_c, prev.temp_c), stats.temp_c);
                    stats.peak_mem_used_mb = max_opt(
                        max_opt(prev.peak_mem_used_mb, prev.mem_used_mb),
                        stats.mem_used_mb,
                    );
                }
                None => {
                    stats.peak_temp_c = stats.temp_c;
                    stats.peak_mem_used_mb = stats.mem_used_mb;
                }
            }
            *g = Some(stats);
        }
    }
}

/// Build a CpuStats snapshot from a refreshed sysinfo::System. Returns None only if there
/// are no logical cores (never in practice).
fn cpu_stats_from(sys: &sysinfo::System) -> Option<CpuStats> {
    let cpus = sys.cpus();
    let n = cpus.len();
    if n == 0 {
        return None;
    }
    let (sum, max) = cpus.iter().fold((0.0f32, 0.0f32), |(s, mx), c| {
        let u = c.cpu_usage();
        (s + u, if u > mx { u } else { mx })
    });
    Some(CpuStats {
        cpu_pct: (sum / n as f32) as f64,
        cpu_core_max_pct: max as f64,
        cpu_count: n as u32,
        ram_used_mb: sys.used_memory() / (1024 * 1024), // bytes → MiB
        ram_total_mb: sys.total_memory() / (1024 * 1024),
        at: now_secs(),
    })
}

/// One-time cached probe: is the nvidia-smi binary present? On non-NVIDIA boxes the spawn
/// fails instantly (ENOENT); the result is cached so gpu_poll_loop never retries. Returns
/// true if the binary spawns at all (even if it later errors), false if it is absent.
pub(crate) fn nvidia_smi_present() -> bool {
    static PRESENT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *PRESENT.get_or_init(|| {
        let mut cmd = std::process::Command::new("nvidia-smi");
        cmd.args(["--query-gpu=name", "--format=csv,noheader"])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
        }
        cmd.output().is_ok()
    })
}

fn max_opt<T: PartialOrd>(a: Option<T>, b: Option<T>) -> Option<T> {
    match (a, b) {
        (Some(x), Some(y)) => Some(if x >= y { x } else { y }),
        (Some(x), None) => Some(x),
        (None, Some(y)) => Some(y),
        (None, None) => None,
    }
}

pub(crate) async fn query_nvidia_smi() -> Option<GpuStats> {
    // spawn_blocking: std::process::Command supports Windows creation_flags (no console flash)
    tokio::task::spawn_blocking(|| {
        let mut cmd = std::process::Command::new("nvidia-smi");
        cmd.args([
            "--query-gpu=temperature.gpu,utilization.gpu,memory.used,memory.total,power.draw,power.limit",
            "--format=csv,noheader,nounits",
        ])
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
        }
        let out = cmd.output().ok()?;
        if !out.status.success() {
            return None;
        }
        let text = String::from_utf8_lossy(&out.stdout);
        let first = text.lines().find(|l| !l.trim().is_empty())?;
        let f: Vec<&str> = first.split(',').map(|s| s.trim()).collect();
        if f.len() < 4 {
            return None;
        }
        // power.draw/limit return "[N/A]" on some older GPUs → a parse failure yields None
        Some(GpuStats {
            temp_c: f[0].parse().ok(),
            util_pct: f[1].parse().ok(),
            mem_used_mb: f[2].parse().ok(),
            mem_total_mb: f[3].parse().ok(),
            power_draw_w: f.get(4).and_then(|s| s.parse().ok()),
            power_limit_w: f.get(5).and_then(|s| s.parse().ok()),
            peak_temp_c: None, // historical peak merged in by gpu_poll_loop
            peak_mem_used_mb: None,
            at: now_secs(),
        })
    })
    .await
    .ok()?
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_manager() -> Manager {
        let cfg: Config = serde_yaml::from_str("models: {}\n").unwrap();
        Manager::new(cfg, "test.yaml".to_string()).unwrap()
    }

    fn mgr_with_cmd(cmd: &str) -> Manager {
        let cfg: Config =
            serde_yaml::from_str(&format!("models:\n  qwen4:\n    cmd: {cmd}\n")).unwrap();
        Manager::new(cfg, "test.yaml".to_string()).unwrap()
    }

    #[test]
    fn note_response_reaps_after_three_consecutive_5xx() {
        let m = test_manager();
        assert!(!m.note_response("qwen4", 500));
        assert!(!m.note_response("qwen4", 500));
        assert!(
            m.note_response("qwen4", 500),
            "the third consecutive 5xx should reap"
        );
        assert!(!m.note_response("qwen4", 200), "a success resets the count");
        assert!(!m.note_response("qwen4", 500));
        assert!(!m.note_response("qwen4", 500));
        assert!(m.note_response("qwen4", 500));
    }

    #[test]
    fn note_response_switches_reset_the_count() {
        let m = test_manager();
        assert!(!m.note_response("qwen4", 500));
        assert!(!m.note_response("qwen4", 500));
        assert!(
            !m.note_response("qwen36", 500),
            "a different model restarts the count"
        );
        assert!(!m.note_response("qwen36", 500));
        assert!(m.note_response("qwen36", 500));
    }

    #[test]
    fn note_response_ignores_overload_and_client_errors() {
        let m = test_manager();
        // 503 can mean transient overload; 4xx are client errors — neither should reap the backend
        for _ in 0..5 {
            assert!(!m.note_response("qwen4", 503));
            assert!(!m.note_response("qwen4", 400));
        }
    }

    // --- apply_config: cmd change must stop non-Stopped models (A) ---

    #[tokio::test]
    async fn apply_config_stops_non_stopped_models_on_cmd_change() {
        // Starting and Running both get stopped: a Starting model left alone would finish
        // loading with the old params and keep running them.
        for state in [ModelState::Starting, ModelState::Running] {
            let mgr = mgr_with_cmd("llama-server -m old.gguf");
            let m = mgr.get("qwen4").unwrap();
            *m.state.lock().unwrap() = state;
            let mut new_cfg = mgr.cfg();
            new_cfg.models.get_mut("qwen4").unwrap().cmd = "llama-server -m new.gguf".into();
            let msg = mgr.apply_config(new_cfg).await;
            assert!(msg.contains("cmd changed"), "report the change: {msg}");
            assert_eq!(
                m.get_state(),
                ModelState::Stopped,
                "{state:?} model must be stopped on cmd change"
            );
            assert!(m.expected_stop.load(Ordering::Relaxed));
        }
    }

    #[tokio::test]
    async fn apply_config_leaves_stopped_models_alone_on_cmd_change() {
        let mgr = mgr_with_cmd("llama-server -m old.gguf");
        let m = mgr.get("qwen4").unwrap();
        // state stays Stopped (Model::new default)
        let mut new_cfg = mgr.cfg();
        new_cfg.models.get_mut("qwen4").unwrap().cmd = "llama-server -m new.gguf".into();
        let msg = mgr.apply_config(new_cfg).await;
        assert!(msg.contains("cmd changed"));
        assert_eq!(m.get_state(), ModelState::Stopped);
        assert!(
            !m.expected_stop.load(Ordering::Relaxed),
            "a stopped model needs no stop call"
        );
    }

    // --- start_locked: a stop racing the start aborts without Failed (A) ---

    #[cfg(unix)]
    #[tokio::test]
    async fn start_locked_aborts_when_a_stop_races_the_start() {
        let mgr = Arc::new(mgr_with_cmd("sleep 30"));
        let m = mgr.get("qwen4").unwrap();
        let handle = tokio::spawn({
            let mgr = mgr.clone();
            let m = m.clone();
            async move { mgr.start_locked(m).await }
        });
        // wait until the child is spawned and the health loop is polling
        for _ in 0..200 {
            if m.child.lock().unwrap().is_some() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        assert!(
            m.child.lock().unwrap().is_some(),
            "the process should have spawned"
        );
        assert_eq!(m.get_state(), ModelState::Starting);
        assert_eq!(
            m.spawn_params.lock().unwrap().as_ref().map(|s| s.0.clone()),
            Some("sleep 30".to_string()),
            "the spawn params must be recorded for the drift backstop"
        );
        // the race: a concurrent stop (config change / explicit stop) lands mid-start
        mgr.stop_inner(&m).await;
        // the health loop must notice the flag promptly — not wait out the health timeout.
        // Two layers: the timeout (no elapsed) and the join (the task must not panic);
        // the inner Result is start_locked's own return value.
        let joined = tokio::time::timeout(Duration::from_secs(10), handle)
            .await
            .expect("start_locked should abort promptly after the stop");
        let res = joined.expect("the start task should not panic");
        assert!(
            res.is_err(),
            "the superseded start must return Err, got {res:?}"
        );
        assert_eq!(
            m.get_state(),
            ModelState::Stopped,
            "the abort must leave Stopped, not Failed"
        );
        assert!(
            m.child.lock().unwrap().is_none(),
            "the spawned process must be reaped"
        );
        assert!(m.expected_stop.load(Ordering::Relaxed));
    }

    // --- reconcile_config_drift: backstop against stale running params (C) ---

    #[test]
    fn params_drift_compares_cmd_and_env() {
        let mc: ModelCfg = serde_yaml::from_str("cmd: llama-server -m a.gguf\n").unwrap();
        let m = Model::new("qwen4", &mc);
        assert!(!params_drifted(&m, &mc), "never spawned → no drift");
        *m.spawn_params.lock().unwrap() = Some((mc.cmd.clone(), mc.env.clone()));
        assert!(!params_drifted(&m, &mc), "identical params → no drift");
        let mut cmd_changed = mc.clone();
        cmd_changed.cmd = "llama-server -m b.gguf".into();
        assert!(
            params_drifted(&m, &cmd_changed),
            "cmd drift must be detected"
        );
        let mut env_changed = mc.clone();
        env_changed.env = vec!["GGUF=x".to_string()];
        assert!(
            params_drifted(&m, &env_changed),
            "env drift must be detected"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn reconcile_config_drift_restarts_a_stale_running_model() {
        let mgr = Arc::new(mgr_with_cmd("sleep 30"));
        let m = mgr.get("qwen4").unwrap();
        // simulate the race apply_config can miss: the process is Running with old params
        // while the config already says something else (cfg written directly, no apply_config)
        *m.spawn_params.lock().unwrap() = Some(("sleep 30".to_string(), vec![]));
        *m.state.lock().unwrap() = ModelState::Running;
        let mut new_cfg = mgr.cfg();
        new_cfg.models.get_mut("qwen4").unwrap().cmd = "true".into();
        *mgr.cfg.write().unwrap() = new_cfg;

        let acted = reconcile_config_drift(&mgr).await;
        assert_eq!(
            acted,
            vec!["qwen4".to_string()],
            "the stale model must be acted on"
        );
        assert_eq!(
            m.spawn_params.lock().unwrap().as_ref().map(|s| s.0.clone()),
            Some("true".to_string()),
            "the restart must record the new params"
        );
        // `true` exits immediately, so the restart ends Failed — but the drift is gone and
        // no stale process may remain Running
        assert!(!params_drifted(&m, mgr.cfg().models.get("qwen4").unwrap()));
        assert_ne!(m.get_state(), ModelState::Running);
    }
}
