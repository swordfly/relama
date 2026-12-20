use std::sync::atomic::Ordering;

use axum::body::Body;
use axum::extract::State;
use axum::http::{header, Method, StatusCode};
use axum::response::{IntoResponse, Response};
use futures::StreamExt;

use crate::state::AppState;

const MAX_BODY: usize = 128 * 1024 * 1024;

/// Reverse proxy:
/// - when the model field in the request body matches a configured model id/name → hot-swap automatically, then forward
/// - otherwise forward to the currently active model; streaming (SSE/chunked) passes through without buffering
pub async fn proxy_handler(State(st): State<AppState>, req: axum::extract::Request) -> Response {
    let cfg = st.manager.cfg();
    // auth (checked only when apiKeys are configured; /ui and /ping are not gated)
    if !cfg.api_keys.is_empty() && !check_auth(req.headers(), &cfg.api_keys) {
        return (
            StatusCode::UNAUTHORIZED,
            [(header::CONTENT_TYPE, "application/json")],
            r#"{"error":{"message":"unauthorized","type":"auth_error"}}"#,
        )
            .into_response();
    }

    // keepAwake idle mode: this request is activity — restart the idle grace clock, and hold
    // a flight guard until the handler returns (covers hot-swap model loads before the first
    // byte). UI/dashboard routes (/ping, /metrics, /api/state) are separate routes and are
    // deliberately NOT counted: a human at the keyboard suppresses the OS idle timer anyway.
    let _flight = st.awake.as_ref().map(|a| {
        a.touch();
        a.guard()
    });

    // GET /v1/models: synthesize the model list (with aliases) instead of passing it to the backend —
    // so clients can discover every switchable model name even when no model is running
    if req.method() == Method::GET && req.uri().path() == "/v1/models" {
        return list_models(&st);
    }

    // buffer the request body (to extract the model field; chat requests are small, a 128MB cap is plenty)
    let (parts, body) = req.into_parts();
    let mut body_bytes = match axum::body::to_bytes(body, MAX_BODY).await {
        Ok(b) => b,
        Err(_) => {
            return err_json(
                StatusCode::PAYLOAD_TOO_LARGE,
                "request body too large (>128MB)",
            )
        }
    };

    // try to extract the "model" field on POST + JSON
    let mut json_body =
        if parts.method == Method::POST && is_json(&parts.headers) && !body_bytes.is_empty() {
            serde_json::from_slice::<serde_json::Value>(&body_bytes).ok()
        } else {
            None
        };
    let requested_model = json_body
        .as_ref()
        .and_then(|v| v.get("model")?.as_str().map(|s| s.to_string()));

    let active_id = st.manager.active_info().map(|a| a.id);

    // model matches the config (aliases included) and isn't the active one → hot-swap first (waits for load, which can take a while)
    let mut target_filters: Option<crate::config::Filters> = None;
    if let Some(model) = &requested_model {
        let found = st.manager.resolve(model).map(|m| m.id.clone());
        if let Some(id) = found {
            if Some(id.clone()) != active_id {
                if let Err(e) = st.manager.activate(&id).await {
                    return err_json(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        &format!("failed to switch to model {id}: {e}"),
                    );
                }
            }
            target_filters = st
                .manager
                .cfg()
                .models
                .get(&id)
                .and_then(|c| c.filters.clone());
        }
        // no match in the config: forward to the current backend as-is and let it report the error
    }

    // filters parameter rewriting (stripParams / setParams), effective only for JSON request bodies
    if let (Some(filters), Some(json)) = (&target_filters, json_body.as_mut()) {
        if let Some(obj) = json.as_object_mut() {
            apply_filters(obj, filters);
            match serde_json::to_vec(&*json) {
                Ok(v) => body_bytes = v.into(),
                Err(_) => {
                    return err_json(
                        StatusCode::BAD_REQUEST,
                        "failed to rewrite the request body with filters",
                    )
                }
            }
        }
    }

    let Some(act) = st.manager.active_info() else {
        return err_json(
            StatusCode::SERVICE_UNAVAILABLE,
            "no model is running: the request didn't name a switchable model; specify one in the Web UI (/ui) or in the client",
        );
    };
    act.last_req.store(now_secs(), Ordering::Relaxed);

    // build the upstream request; rebuilt per attempt so a retry can target the new port after a
    // restart (the body is buffered, so resending it is safe)
    let raw_path = req_path(&parts);
    let build_request = |port: u16| {
        let mut builder = st.manager.http.request(
            parts.method.clone(),
            format!("http://127.0.0.1:{port}{raw_path}"),
        );
        for (name, value) in parts.headers.iter() {
            if name == header::HOST
                || name == header::CONNECTION
                || name == header::TRANSFER_ENCODING
                || name == header::CONTENT_LENGTH
            {
                continue; // the body may have been rewritten by filters; let reqwest recompute the length
            }
            builder = builder.header(name.clone(), value.clone());
        }
        builder.body(body_bytes.clone())
    };

    let mut target_port = act.port;
    let mut retried = false;
    let upstream = loop {
        match build_request(target_port).send().await {
            Ok(r) => break r,
            Err(e) => {
                if retried {
                    return err_json(
                        StatusCode::BAD_GATEWAY,
                        &format!("cannot connect to model {} ({})", act.id, e),
                    );
                }
                retried = true;
                // connect failed: the backend answers nothing. Treat it as dead even though its
                // state may still say Running — the zombie case after sleep/resume (the process
                // lives, its listener is gone). Force one restart, then retry once; the reload
                // takes as long as a normal load and the client just waits.
                crate::slog::err(format!(
                    "[relama] cannot connect to model {} ({e}); restarting it",
                    act.id
                ));
                match st.manager.restart(&act.id).await {
                    Ok(()) => match st.manager.active_info() {
                        Some(new_act) => target_port = new_act.port,
                        None => {
                            return err_json(
                                StatusCode::BAD_GATEWAY,
                                &format!(
                                    "cannot connect to model {} ({e}); the restart left no active model",
                                    act.id
                                ),
                            );
                        }
                    },
                    Err(re) => {
                        return err_json(
                            StatusCode::BAD_GATEWAY,
                            &format!(
                                "cannot connect to model {} ({e}); restart failed: {re}",
                                act.id
                            ),
                        );
                    }
                }
            }
        }
    };

    // zombie detection for the "HTTP alive but every completion 5xx" case (CUDA broken after
    // resume): 3 in a row → reap the backend in the background so the next request starts it
    // fresh; this response is streamed through as-is
    if st
        .manager
        .note_response(&act.id, upstream.status().as_u16())
    {
        let m = st.manager.clone();
        let id = act.id.clone();
        tokio::spawn(async move {
            m.reap_active(
                &id,
                "3 consecutive 5xx responses; marked failed, the next request will restart it",
            )
            .await;
        });
    }

    // stream the response body through (SSE critical path: send as received, no buffering)
    let mut resp_builder = Response::builder().status(upstream.status());
    let is_sse = upstream
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .map(|s| s.contains("text/event-stream"))
        .unwrap_or(false);
    for (name, value) in upstream.headers() {
        if name == header::TRANSFER_ENCODING || name == header::CONNECTION {
            continue;
        }
        resp_builder = resp_builder.header(name.clone(), value.clone());
    }
    if is_sse {
        // disable response buffering by intermediate proxies (nginx etc.) so tokens reach the client in real time
        resp_builder = resp_builder.header("X-Accel-Buffering", "no");
    }
    // the handler returns before axum consumes this stream, so the flight guard above drops
    // here — restart the grace clock (covers slow first tokens / big prefills) and touch per
    // chunk so generation keeps the hold until the last byte (cost ~tens of ns per chunk)
    if let Some(a) = &st.awake {
        a.touch();
    }
    let awake = st.awake.clone();
    let body = Body::from_stream(upstream.bytes_stream().map(move |r| {
        if r.is_ok() {
            if let Some(a) = &awake {
                a.touch();
            }
        }
        r.map_err(std::io::Error::other)
    }));
    resp_builder.body(body).unwrap().into_response()
}

/// Synthesize GET /v1/models: every configured model + aliases, one OpenAI model record each
fn list_models(st: &AppState) -> Response {
    let cfg = st.manager.cfg();
    let active_id = st.manager.active_info().map(|a| a.id);
    let mut data = Vec::new();
    for (id, mc) in &cfg.models {
        let mut names = vec![id.clone()];
        if let Some(n) = &mc.name {
            if !names.contains(n) {
                names.push(n.clone());
            }
        }
        for a in &mc.aliases {
            if !names.contains(a) {
                names.push(a.clone());
            }
        }
        for name in names {
            data.push(serde_json::json!({
                "id": name,
                "object": "model",
                "created": 0,
                "owned_by": "relama",
                "active": active_id.as_deref() == Some(id.as_str()),
            }));
        }
    }
    axum::Json(serde_json::json!({ "object": "list", "data": data })).into_response()
}

/// filters parameter rewriting:
/// - stripParams: comma-separated string, removed one by one ("model" is never removed)
/// - setParams: set per key; a key ending with ? = set only when the request didn't provide it
fn apply_filters(
    obj: &mut serde_json::Map<String, serde_json::Value>,
    filters: &crate::config::Filters,
) {
    if let Some(s) = &filters.strip_params {
        for key in s.split(',') {
            let key = key.trim();
            if !key.is_empty() && key != "model" {
                obj.remove(key);
            }
        }
    }
    if let Some(map) = &filters.set_params {
        for (k, v) in map {
            let key = k.trim();
            if key == "model" || key.is_empty() {
                continue;
            }
            if let Some(base) = key.strip_suffix('?') {
                obj.entry(base.to_string()).or_insert_with(|| v.clone());
            } else {
                obj.insert(key.to_string(), v.clone());
            }
        }
    }
}

fn is_json(headers: &axum::http::HeaderMap) -> bool {
    headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .map(|s| s.contains("json"))
        .unwrap_or(false)
}

fn req_path(parts: &axum::http::request::Parts) -> String {
    let mut p = parts.uri.path().to_string();
    if let Some(q) = parts.uri.query() {
        p.push('?');
        p.push_str(q);
    }
    p
}

fn err_json(status: StatusCode, msg: &str) -> Response {
    (
        status,
        [(header::CONTENT_TYPE, "application/json")],
        serde_json::json!({ "error": { "message": msg, "type": "proxy_error" } }).to_string(),
    )
        .into_response()
}

fn check_auth(headers: &axum::http::HeaderMap, keys: &[String]) -> bool {
    let candidates = [
        headers
            .get(header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
            .map(|s| s.strip_prefix("Bearer ").unwrap_or(s).to_string()),
        headers
            .get("x-api-key")
            .and_then(|v| v.to_str().ok())
            .map(|s| s.to_string()),
    ];
    candidates
        .into_iter()
        .flatten()
        .any(|c| keys.iter().any(|k| k == &c))
}

fn now_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}
