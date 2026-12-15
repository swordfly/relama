use axum::extract::{Path, Query, State};
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::{Deserialize, Serialize};

use crate::calibration;
use crate::manager::{CpuStats, GpuStats, ModelState, PerfSample};
use crate::state::AppState;
use crate::tuner;

#[derive(Serialize)]
pub struct ModelInfo {
    id: String,
    name: String,
    state: ModelState,
    port: Option<u16>,
    active: bool,
    uptime_secs: Option<u64>,
    last_error: Option<String>,
    perf: Option<PerfSample>,
    load_secs: Option<f64>,
}

#[derive(Serialize)]
pub struct StateOut {
    proxy: String,
    active: Option<String>,
    global_ttl: u64,
    health_check_timeout: u64,
    gpu: Option<GpuStats>,
    cpu: Option<CpuStats>,
    models: Vec<ModelInfo>,
}

pub async fn get_state(State(st): State<AppState>, Query(q): Query<EmptyQuery>) -> Response {
    let _ = q;
    let m = &st.manager;
    let cfg = m.cfg();
    let act = m.active_info();
    let active_id = act.as_ref().map(|a| a.id.clone());
    let models = m
        .model_list()
        .iter()
        .map(|mo| {
            let st = mo.get_state();
            let uptime = mo.started_at.lock().unwrap().map(|t| t.elapsed().as_secs());
            ModelInfo {
                id: mo.id.clone(),
                name: mo.name.clone(),
                state: st,
                port: *mo.port.lock().unwrap(),
                active: active_id.as_deref() == Some(mo.id.as_str()),
                uptime_secs: uptime,
                last_error: mo.last_error.lock().unwrap().clone(),
                perf: *mo.perf.lock().unwrap(),
                load_secs: *mo.load_secs.lock().unwrap(),
            }
        })
        .collect();
    let gpu = m.gpu_stats();
    let cpu = m.cpu_stats();
    Json(StateOut {
        proxy: st.listen_addr.clone(),
        active: active_id,
        global_ttl: cfg.global_ttl,
        health_check_timeout: cfg.health_check_timeout,
        gpu,
        cpu,
        models,
    })
    .into_response()
}

#[derive(Serialize)]
pub struct LogLine {
    t: u64,
    line: String,
}

#[derive(Serialize)]
pub struct LogOut {
    model: String,
    lines: Vec<LogLine>,
}

#[derive(Deserialize)]
pub struct LogQuery {
    tail: Option<usize>,
}

pub async fn get_logs(
    State(st): State<AppState>,
    Path(id): Path<String>,
    Query(q): Query<LogQuery>,
) -> Response {
    let tail = q.tail.unwrap_or(400).clamp(1, 3000);
    match st.manager.get(&id) {
        Some(m) => {
            let lines = m
                .log_tail(tail)
                .into_iter()
                .map(|(t, line)| LogLine { t, line })
                .collect();
            Json(LogOut { model: id, lines }).into_response()
        }
        None => (
            StatusCode::NOT_FOUND,
            Json(serde_json::json!({ "error": format!("unknown model: {id}") })),
        )
            .into_response(),
    }
}

/// Live log push (SSE): sends history first (skip with ?no-history=true),
/// then keeps pushing new log lines — replaces the UI's 2s polling.
pub async fn stream_logs(
    State(st): State<AppState>,
    Path(id): Path<String>,
    Query(q): Query<LogStreamQuery>,
) -> Response {
    let no_history = q.no_history.unwrap_or(false);
    let Some(m) = st.manager.get(&id) else {
        return (
            StatusCode::NOT_FOUND,
            axum::Json(serde_json::json!({ "error": format!("unknown model: {id}") })),
        )
            .into_response();
    };
    let mut rx = m.log_tx.subscribe();
    let (body_tx, _body_rx) = tokio::sync::broadcast::channel::<axum::body::Bytes>(256);
    let body_sub = body_tx.subscribe();

    tokio::spawn(async move {
        let send_line = |t: u64, line: &str| {
            let payload = serde_json::json!({ "t": t, "line": line }).to_string();
            let _ = body_tx.send(axum::body::Bytes::from(format!("data: {payload}\n\n")));
        };
        if !no_history {
            for (t, line) in m.log_tail(500) {
                send_line(t, &line);
            }
        }
        loop {
            match rx.recv().await {
                Ok((t, line)) => send_line(t, &line),
                // subscriber too slow and lagging: skip the backlog, keep chasing the latest
                Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
            }
        }
    });

    let stream = async_stream_body(body_sub);
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "text/event-stream")
        .header(header::CACHE_CONTROL, "no-cache")
        .header("X-Accel-Buffering", "no")
        .body(axum::body::Body::from_stream(stream))
        .unwrap()
        .into_response()
}

/// Turn a broadcast::Receiver into the Result<Bytes, IoError> stream the http body needs
fn async_stream_body(
    rx: tokio::sync::broadcast::Receiver<axum::body::Bytes>,
) -> impl futures::Stream<Item = Result<axum::body::Bytes, std::io::Error>> {
    futures::stream::unfold(rx, |mut rx| async move {
        loop {
            match rx.recv().await {
                Ok(b) => return Some((Ok(b), rx)),
                // subscriber too slow and lagging: skip the backlog and continue
                Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                Err(tokio::sync::broadcast::error::RecvError::Closed) => return None,
            }
        }
    })
}

#[derive(Deserialize)]
pub struct LogStreamQuery {
    #[serde(rename = "no-history")]
    no_history: Option<bool>,
}

#[axum::debug_handler]
pub async fn activate_model(State(st): State<AppState>, Path(id): Path<String>) -> Response {
    match st.manager.activate(&id).await {
        Ok(()) => Json(serde_json::json!({ "ok": true, "active": id })).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "ok": false, "error": e.to_string() })),
        )
            .into_response(),
    }
}

#[axum::debug_handler]
pub async fn stop_model(State(st): State<AppState>, Path(id): Path<String>) -> Response {
    match st.manager.stop(&id).await {
        Ok(()) => Json(serde_json::json!({ "ok": true, "stopped": id })).into_response(),
        Err(e) => (
            StatusCode::NOT_FOUND,
            Json(serde_json::json!({ "ok": false, "error": e.to_string() })),
        )
            .into_response(),
    }
}

/// POST /api/models/{id}/rollback — P6: restore the cmd from before the last tuner apply.
/// Explicit by design (alert-only policy: relama never rolls back on its own); hot reload
/// takes effect within 3 seconds, a running model is stopped and restarts with the old cmd.
pub async fn rollback_model(State(st): State<AppState>, Path(id): Path<String>) -> Response {
    match tuner::rollback_model(&st.config_path, &id) {
        Ok(r) => Json(serde_json::json!({
            "ok": true,
            "restored": r.restored,
            "cmd": r.cmd,
            "prev_decode_tps": r.prev_decode_tps,
            "prev_prompt_tps": r.prev_prompt_tps,
            "message": if r.restored {
                "previous cmd written to the config; hot reload takes effect within 3 seconds (a running model is stopped; the next start uses it)"
            } else {
                "the config already holds the previous cmd; nothing changed"
            },
        }))
        .into_response(),
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "ok": false, "error": e.to_string() })),
        )
            .into_response(),
    }
}

pub async fn ping() -> Response {
    ([(header::CONTENT_TYPE, "text/plain")], "pong").into_response()
}

/// If the active backend has --metrics enabled, merge and return its raw llamacpp:* metrics too,
/// so consumers (statusline / Prometheus / Grafana) only need to scrape this one stable address.
pub async fn metrics(State(st): State<AppState>) -> Response {
    let m = &st.manager;
    let mut out = String::new();
    let act = m.active_info();

    // ── Active state and live speed (parsed from llama-server logs, independent of the backend's --metrics) ──
    out.push_str("# HELP relama_model_active whether a model is currently running\n# TYPE relama_model_active gauge\n");
    out.push_str(if act.is_some() {
        "relama_model_active 1\n"
    } else {
        "relama_model_active 0\n"
    });

    if let Some(a) = &act {
        let models = m.model_list();
        let info = models.iter().find(|mo| mo.id == a.id);
        let uptime = info
            .and_then(|mo| {
                mo.started_at
                    .lock()
                    .unwrap()
                    .map(|t| t.elapsed().as_secs_f64())
            })
            .unwrap_or(0.0);
        out.push_str("# HELP relama_uptime_seconds seconds the current model has been running\n# TYPE relama_uptime_seconds gauge\n");
        out.push_str(&format!(
            "relama_uptime_seconds{{model=\"{}\"}} {uptime}\n",
            a.id
        ));

        let perf = info.and_then(|mo| *mo.perf.lock().unwrap());
        out.push_str("# HELP relama_prompt_tokens_seconds prompt processing speed of the most recent generation, tok/s\n# TYPE relama_prompt_tokens_seconds gauge\n");
        if let Some(v) = perf.as_ref().and_then(|p| p.prompt_tps) {
            out.push_str(&format!(
                "relama_prompt_tokens_seconds{{model=\"{}\"}} {v}\n",
                a.id
            ));
        }
        out.push_str("# HELP relama_tokens_predicted_seconds generation speed of the most recent generation, tok/s\n# TYPE relama_tokens_predicted_seconds gauge\n");
        if let Some(v) = perf.as_ref().and_then(|p| p.decode_tps) {
            out.push_str(&format!(
                "relama_tokens_predicted_seconds{{model=\"{}\"}} {v}\n",
                a.id
            ));
        }
    }

    // ── GPU metrics (NVIDIA; the whole section is omitted when unavailable) ──
    if let Some(g) = m.gpu_stats() {
        out.push_str("# HELP relama_gpu_temperature_celsius GPU temperature\n# TYPE relama_gpu_temperature_celsius gauge\n");
        if let Some(v) = g.temp_c {
            out.push_str(&format!("relama_gpu_temperature_celsius {v}\n"));
        }
        out.push_str("# HELP relama_gpu_util_percent GPU utilization\n# TYPE relama_gpu_util_percent gauge\n");
        if let Some(v) = g.util_pct {
            out.push_str(&format!("relama_gpu_util_percent {v}\n"));
        }
        out.push_str("# HELP relama_gpu_memory_used_bytes VRAM used\n# TYPE relama_gpu_memory_used_bytes gauge\n");
        if let Some(v) = g.mem_used_mb {
            out.push_str(&format!(
                "relama_gpu_memory_used_bytes {}\n",
                v * 1024 * 1024
            ));
        }
        out.push_str("# HELP relama_gpu_memory_total_bytes VRAM total\n# TYPE relama_gpu_memory_total_bytes gauge\n");
        if let Some(v) = g.mem_total_mb {
            out.push_str(&format!(
                "relama_gpu_memory_total_bytes {}\n",
                v * 1024 * 1024
            ));
        }
        if let (Some(u), Some(t)) = (g.mem_used_mb, g.mem_total_mb) {
            if t > 0 {
                out.push_str("# HELP relama_gpu_memory_util_percent VRAM utilization\n# TYPE relama_gpu_memory_util_percent gauge\n");
                out.push_str(&format!(
                    "relama_gpu_memory_util_percent {:.1}\n",
                    u as f64 / t as f64 * 100.0
                ));
            }
        }
        out.push_str("# HELP relama_gpu_power_draw_watts GPU power draw\n# TYPE relama_gpu_power_draw_watts gauge\n");
        if let Some(v) = g.power_draw_w {
            out.push_str(&format!("relama_gpu_power_draw_watts {v}\n"));
        }
        out.push_str("# HELP relama_gpu_power_limit_watts GPU power limit\n# TYPE relama_gpu_power_limit_watts gauge\n");
        if let Some(v) = g.power_limit_w {
            out.push_str(&format!("relama_gpu_power_limit_watts {v}\n"));
        }
    }

    // ── CPU + RAM metrics (sysinfo; always available, cross-platform) ──
    if let Some(c) = m.cpu_stats() {
        out.push_str("# HELP relama_cpu_percent Overall CPU usage (average across logical cores)\n# TYPE relama_cpu_percent gauge\n");
        out.push_str(&format!("relama_cpu_percent {:.1}\n", c.cpu_pct));
        out.push_str("# HELP relama_cpu_core_max_percent Busiest single logical core usage\n# TYPE relama_cpu_core_max_percent gauge\n");
        out.push_str(&format!(
            "relama_cpu_core_max_percent {:.1}\n",
            c.cpu_core_max_pct
        ));
        out.push_str("# HELP relama_cpu_logical_count Number of logical cores\n# TYPE relama_cpu_logical_count gauge\n");
        out.push_str(&format!("relama_cpu_logical_count {}\n", c.cpu_count));
        out.push_str("# HELP relama_ram_used_bytes RAM used\n# TYPE relama_ram_used_bytes gauge\n");
        out.push_str(&format!(
            "relama_ram_used_bytes {}\n",
            c.ram_used_mb * 1024 * 1024
        ));
        out.push_str(
            "# HELP relama_ram_total_bytes RAM total\n# TYPE relama_ram_total_bytes gauge\n",
        );
        out.push_str(&format!(
            "relama_ram_total_bytes {}\n",
            c.ram_total_mb * 1024 * 1024
        ));
    }

    // ── Merge the backend's raw metrics (llamacpp:*, including n_tokens_max etc.; skipped when the backend has no --metrics) ──
    if let Some(a) = &act {
        let url = format!("http://127.0.0.1:{}/metrics", a.port);
        let r = m
            .http
            .get(&url)
            .timeout(std::time::Duration::from_millis(400))
            .send()
            .await;
        if let Ok(r) = r {
            let is_text = r
                .headers()
                .get(reqwest::header::CONTENT_TYPE)
                .and_then(|v| v.to_str().ok())
                .map(|v| v.contains("text/plain") || v.contains("text/"))
                .unwrap_or(false);
            if r.status().is_success() && is_text {
                if let Ok(t) = r.text().await {
                    out.push_str(
                        "# below are the metrics shipped by the active backend (llama-server)\n",
                    );
                    out.push_str(&t);
                    if !t.ends_with('\n') {
                        out.push('\n');
                    }
                }
            }
        }
    }

    (
        [(
            header::CONTENT_TYPE,
            "text/plain; version=0.0.4; charset=utf-8",
        )],
        out,
    )
        .into_response()
}

#[derive(Deserialize)]
pub struct EmptyQuery {}

// ───────────────── Smart Params (one-click launch-parameter tuning) ─────────────────

#[derive(Serialize)]
struct SuggestOut {
    model: String,
    gguf: tuner::GgufInfo,
    hardware: tuner::Hardware,
    estimate: tuner::Estimate,
    suggestions: Vec<tuner::Suggestion>,
    /// Full launch command after applying (token list)
    new_cmd: Vec<String>,
    /// Measured-speed baseline recorded at the last "apply" (Phase 3)
    baseline: Option<tuner::TunerBaseline>,
    /// Current measured speed (has a value while running; used to compare against the baseline)
    current_perf: Option<PerfSample>,
    /// P6: set when the running model's decode is more than the threshold below the
    /// pre-apply baseline — the alert surface; prev_cmd inside is the rollback target
    regression: Option<tuner::RegressionAlert>,
}

async fn build_suggestion(st: &AppState, id: &str) -> anyhow::Result<(SuggestOut, Vec<String>)> {
    let cfg = st.manager.cfg();
    let cmd = tuner::model_cmd(&cfg, id)?;
    let model_path = tuner::extract_model_path(cmd)
        .ok_or_else(|| anyhow::anyhow!("no model file (-m) found in cmd"))?;
    let info = tuner::parse_gguf(&model_path)?;
    let hw = tuner::probe_hardware().await;
    let tokens = tuner::tokenize_cmd(cmd);
    // measured feedback: this machine has already run a more VRAM-hungry setup with the same config → suppress critical shrink suggestions
    let hist = tuner::load_success_history(&st.config_path, id);
    // archive calibration (P2): calibrated overhead term, measured headroom/red line, frontier.
    // An empty archive yields the default → cold start, behavior unchanged
    let calib = calibration::calibrate(&st.config_path, id, &model_path, &info, &hw);
    // workload envelope (P5): the model's yaml `envelope.minCtx` — ctx advice must not eat into it
    let envelope_min = cfg
        .models
        .get(id)
        .and_then(|m| m.envelope.as_ref())
        .and_then(|e| e.min_ctx);
    let (suggestions, estimate) =
        tuner::recommend_with(id, &info, &hw, &tokens, &hist, &calib, envelope_min)?;
    let new_cmd = tuner::build_new_cmd(&tokens, &suggestions);

    let baseline = tuner::load_tuner_db(&st.config_path)
        .get(id)
        .and_then(|v| serde_json::from_value(v.clone()).ok());
    let current_perf = st
        .manager
        .get(id)
        .map(|m| *m.perf.lock().unwrap())
        .unwrap_or(None);

    // P6 closed loop: post-apply verification. Compare the live decode speed (EMA — smoothed
    // across requests, so single-sample jitter cannot fire the alert) against the pre-apply
    // measurement stored at apply time; > 5% down → alert carrying the rollback target.
    let current_decode = current_perf
        .as_ref()
        .and_then(|p| p.decode_tps_ema.or(p.decode_tps));
    let regression = baseline
        .as_ref()
        .and_then(|b| tuner::regression_check(b, current_decode, tuner::REGRESSION_THRESHOLD));

    let out = SuggestOut {
        model: id.to_string(),
        gguf: info,
        hardware: hw,
        estimate,
        suggestions,
        new_cmd: new_cmd.clone(),
        baseline,
        current_perf,
        regression,
    };
    Ok((out, new_cmd))
}

/// GET /api/models/{id}/suggest — compute only, no writes
pub async fn suggest(State(st): State<AppState>, Path(id): Path<String>) -> Response {
    match build_suggestion(&st, &id).await {
        Ok((out, _)) => Json(out).into_response(),
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "ok": false, "error": e.to_string() })),
        )
            .into_response(),
    }
}

#[derive(Deserialize, Default)]
pub struct ApplyBody {
    /// Only apply these flags (e.g. ["c","fa"]); omitted = all suggestions
    #[serde(default)]
    selected: Vec<String>,
}

/// POST /api/models/{id}/apply-suggest — write the recommendations back to relama.yaml
/// (takes effect via config hot reload; a running model is stopped and the next start uses the new parameters)
pub async fn apply_suggest(
    State(st): State<AppState>,
    Path(id): Path<String>,
    body: Option<Json<ApplyBody>>,
) -> Response {
    let selected = body.map(|Json(b)| b.selected).unwrap_or_default();
    let (out, _new_tokens) = match build_suggestion(&st, &id).await {
        Ok(v) => v,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(serde_json::json!({ "ok": false, "error": e.to_string() })),
            )
                .into_response()
        }
    };

    // keep only the suggestions the user picked (empty selected = all)
    let chosen: Vec<tuner::Suggestion> = if selected.is_empty() {
        out.suggestions.clone()
    } else {
        out.suggestions
            .into_iter()
            .filter(|s| selected.iter().any(|f| f == &s.flag))
            .collect()
    };
    let tokens = tuner::tokenize_cmd(tuner::model_cmd(&st.manager.cfg(), &id).unwrap_or(""));
    let new_tokens = tuner::build_new_cmd(&tokens, &chosen);
    if new_tokens == tokens {
        return Json(serde_json::json!({
            "ok": true, "changed": false,
            "message": "parameters already match the current ones; no change needed"
        }))
        .into_response();
    }

    if let Err(e) = tuner::rewrite_model_cmd(&st.config_path, &id, &new_tokens) {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "ok": false, "error": e.to_string() })),
        )
            .into_response();
    }

    // Phase 3: store the current measured speed as the baseline so the UI can compare the optimization's effect later
    let perf = st
        .manager
        .get(&id)
        .map(|m| *m.perf.lock().unwrap())
        .unwrap_or(None);
    let decode_tps = perf
        .as_ref()
        .and_then(|p| p.decode_tps_ema.or(p.decode_tps));
    let prompt_tps = perf
        .as_ref()
        .and_then(|p| p.prompt_tps_ema.or(p.prompt_tps));
    let baseline = tuner::TunerBaseline {
        applied_at: std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0),
        decode_tps,
        prompt_tps,
        new_cmd: new_tokens.join(" "),
        // P6 closed loop: the replaced cmd + its measured speeds → post-apply alert reference
        // and the rollback target (`relama rollback <model>` / POST .../rollback)
        prev_cmd: Some(tokens.join(" ")),
        prev_decode_tps: decode_tps,
        prev_prompt_tps: prompt_tps,
    };
    let _ = tuner::save_tuner_baseline(&st.config_path, &id, &baseline);

    Json(serde_json::json!({
        "ok": true,
        "changed": true,
        "new_cmd": new_tokens.join(" "),
        "message": "written to the config; hot reload takes effect within 3 seconds (a running model is stopped; the next start uses the new parameters)"
    }))
    .into_response()
}
