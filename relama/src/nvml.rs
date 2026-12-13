//! NVML GPU stats via the `nvml-wrapper` crate.
//!
//! The crate loads `nvml.dll` (Windows) / `libnvidia-ml.so` (Linux) **at runtime** via
//! `libloading` — no build-time linking, so it cross-compiles from macOS to a Windows target
//! without an nvml.lib present. On machines without an NVIDIA driver, `Nvml::init()` fails
//! and the caller falls back to the nvidia-smi subprocess (or skips GPU stats entirely).
//!
//! `Nvml` is `Send + Sync` (asserted by the crate via `static_assertions`); all its query
//! methods are synchronous FFI calls, so [`query_nvml`] wraps them in `spawn_blocking`.

use std::sync::OnceLock;

use crate::manager::GpuStats;

/// One-time cached NVML init. Returns the initialized `Nvml` if the driver is loaded and
/// NVML is present, or `None` if `nvml.dll`/`libnvidia-ml.so` is absent or the driver isn't
/// running. The `Result` is cached so `gpu_poll_loop` never retries `Nvml::init()` on every
/// tick — init loads function symbols from the lib and is "somewhat expensive" per the crate.
pub(crate) fn nvml_available() -> Option<&'static nvml_wrapper::Nvml> {
    static NVML: OnceLock<Option<nvml_wrapper::Nvml>> = OnceLock::new();
    NVML.get_or_init(|| nvml_wrapper::Nvml::init().ok())
        .as_ref()
}

/// Query the first GPU's stats via NVML (zero process spawn — direct FFI). Returns `None`
/// when NVML is unavailable or the query fails (older driver / GPU without a power sensor);
/// the caller then falls back to the nvidia-smi subprocess.
pub(crate) async fn query_nvml() -> Option<GpuStats> {
    let nvml = nvml_available()?;
    tokio::task::spawn_blocking(move || query_nvml_blocking(nvml))
        .await
        .ok()?
}

fn query_nvml_blocking(nvml: &nvml_wrapper::Nvml) -> Option<GpuStats> {
    let dev = nvml.device_by_index(0).ok()?;

    let temp_c = dev
        .temperature(nvml_wrapper::enum_wrappers::device::TemperatureSensor::Gpu)
        .ok()
        .map(|t| t as f64);

    let util_pct = dev.utilization_rates().ok().map(|u| u.gpu as u64);

    let mem = dev.memory_info().ok()?;
    let mem_used_mb = Some(mem.used / (1024 * 1024)); // NVML returns bytes → MiB
    let mem_total_mb = Some(mem.total / (1024 * 1024));

    let power_draw_w = dev.power_usage().ok().map(|m| m as f64 / 1000.0); // milliwatts → watts
    let power_limit_w = dev.enforced_power_limit().ok().map(|m| m as f64 / 1000.0);

    Some(GpuStats {
        temp_c,
        util_pct,
        mem_used_mb,
        mem_total_mb,
        power_draw_w,
        power_limit_w,
        peak_temp_c: None, // historical peak merged in by gpu_poll_loop
        peak_mem_used_mb: None,
        at: now_secs(),
    })
}

fn now_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}
