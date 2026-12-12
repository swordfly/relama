<div align="center">
  <img src="../relama/assets/relama.svg" alt="Relama logo" width="96">
  <h1>Relama</h1>
  <p><a href="../LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT"></a></p>
</div>

Relama is a hot-swap proxy for llama-server. It runs multiple models on one GPU.
A single YAML file defines all models. Relama switches models on demand.

The name comes from **relay** and **llama**. Like a relay race, Relama passes the
request to one model. It stops the old model and starts the new one.

<p align="center">
  <img src="screenshot-ui.png" alt="Relama Web UI" width="900">
</p>

## Table of Contents

- [Features](#features)
- [Quick Start](#quick-start)
- [Configuration](#configuration)
- [Usage](#usage)
- [Building](#building)
- [Known Limitations](#known-limitations)
- [License](#license)

## Features

### Model switching

- **Request-triggered hot-swap.** A client sends a `model` field in the request body.
  Relama stops the current model, starts the target model, and forwards the request.
  Large models load slowly. The request waits until the model is ready.
  `healthCheckTimeout` bounds the wait.
- **Aliases.** Set `aliases` on a model. Clients can use the id or any alias.
- **Synthetic `/v1/models`.** Relama answers `/v1/models` itself. It lists all models
  and marks which one is running. Clients do not need to probe each model.

### Web UI

- Open `http://<host>:8081/ui` to see model status, ports, uptime, and errors.
- The UI shows live logs with auto-scroll. Logs use SSE for timely delivery.
- Click "Activate" or "Stop" on a model card to switch or stop a model.
- Switch between dark and light themes. The UI remembers your choice.
- The interface is bilingual (English/中文). It follows the browser language by
  default; the header button switches manually and the choice is remembered.
- The GPU status bar shows temperature, utilization, memory, and power.
  It runs `nvidia-smi` every 5 seconds. Non-NVIDIA systems hide this bar.

### Streaming and metrics

- **Streaming passthrough.** Relama forwards SSE and chunked responses without buffering.
  It adds `X-Accel-Buffering: no` to block reverse-proxy buffering.
- **Speed stats.** Relama reads llama-server logs. It measures prompt-processing and
  generation speed (tok/s, token count, sliding average). It shows these on the model card.
- **Load time.** Relama measures the time from process start to health-check pass.
- **Speculative sampling stats.** Relama reads draft-acceptance log lines. It shows the
  acceptance rate and average acceptance length.

### Configuration

- **Single-file config.** One `relama.yaml` defines all models and global settings.
- **Hot reload.** Edit the YAML while Relama runs. Relama applies changes within 3 seconds.
  Adding or removing models applies immediately. Changing `cmd` applies on the next start.
  If the YAML is invalid, Relama keeps the old config and logs a warning.
- **Per-model options.** `env` injects environment variables. `ttl` overrides idle unload.
  `filters` rewrites request parameters before forwarding.

### Lifecycle

- **Startup preload.** `hooks.onStartup.preload` starts models at startup.
  The last model stays active.
- **Idle unload.** Set `globalTTL` to a number of seconds. Relama stops the model after
  the idle timeout. Set `0` to disable (default).
- **Process management.** Relama assigns ports automatically from 5800. It binds each
  model port to 127.0.0.1. It polls `/health` for readiness. If a process exits unexpectedly,
  Relama marks it as failed. On Ctrl-C, Relama stops running models. On Windows, Relama
  uses `taskkill /T /F` to stop the process tree.

### Tuning

- **Smart parameter suggestions.** The "Smart Params" button reads the GGUF header and
  hardware. It suggests startup parameters based on community practice. Click to write
  suggestions back to the YAML. Relama records the current speed as a baseline in
  `relama-tuner.json` to compare before and after optimization.
- **`relama tune` subcommand.** This runs a search loop. Each trial starts llama-server on
  a temporary port (from 18081) with candidate parameters. Relama runs fixed probes and
  scores each candidate against the baseline. The best candidate can update the YAML
  with `--apply`. See [Usage: tune](#usage-tune) for details.

## Quick Start

### Windows

1. Copy `relama.exe` to your Windows machine.
2. Put `llama-server` in your PATH, or in the same directory as `relama.exe`.
3. Copy `relama.yaml` next to `relama.exe`.
4. Double-click `relama.exe`. It reads `relama.yaml`, listens on `0.0.0.0:8081`,
   and opens the Web UI. If startup fails, the window shows the reason and waits for Enter.
5. Open `http://<host>:8081/ui` in a browser.

### Client setup

Keep the same host and port (`host:8081`). Set the `model` field in the request body to
a model id or alias from your config. Relama hot-swaps to that model on each request.
`/v1/models` returns the full model list with running status.

## Configuration

Relama reads `relama.yaml` from the working directory or the directory next to the
executable. See [relama.yaml](../relama.yaml) for a full example with all config items.

Priority: command-line args > `relama.yaml` > built-in defaults.

### Server settings (yaml `server:` section)

You can set the listen address, log file, and browser behavior in the YAML.
Restart Relama to apply changes to this section. The port cannot hot-rebind.

```yaml
server:
  listen: 0.0.0.0:8081   # Listen address
  logFile: relama.log    # Log path (relative to working directory) or "off"
  openBrowser: true      # Open the browser on startup
```

All three fields are optional. Omitted fields use built-in defaults.

### Command-line arguments

```
-c, --config <path>   Config file path (default: relama.yaml in the working directory, then the exe directory)
-l, --listen <addr>   Listen address (default: 0.0.0.0:8081)
--open                Open the browser on startup (default: on)
--no-open             Do not open the browser (overrides the default)
--log <path|off>      Relama log file (default: relama.log next to the exe; "off" = console only)
-h, --help            Show help
-V, --version         Show version
```

Relama's log file records its own output. It records startup args, config reload,
preload results, and errors with UTC timestamps. It rolls to `relama.log.1` when it
exceeds 8 MB. Model (llama-server) logs do not go to the file. They stay in the Web UI
model cards (in-memory ring buffer).

## Usage

### Route map

- `/` and `/ui` — Web UI
- `/ping` — liveness check
- `/api/state`, `/api/logs/{id}`, `/api/logs/stream/{id}` (SSE) — UI backend API
- `/api/models/{id}/activate`, `/api/models/{id}/stop` — model control
- `/api/models/{id}/suggest` (GET, compute only) — smart parameter suggestions
- `/api/models/{id}/apply-suggest` (POST, write to YAML and record baseline) — apply suggestions
- `/v1/models` — Relama answers this itself (lists all models and running status)
- All other paths — reverse proxy to the active llama-server (`/v1/*`, `/health`, `/props`, etc.)

Note: `/health` proxies to the backend model. To check Relama itself, use `/ping`.

### `relama tune` (parameter auto-tuning)

A static estimate answers "what fits in memory". Only a real test answers "what is fastest".
The `tune` subcommand runs a search loop. Each trial starts llama-server on a temporary port
(default from 18081) with candidate parameters. Relama runs the same fixed probes for each
trial. A warm-up run does not score. Probes are short-512, short-1024, and long-32k. Each
probe repeats `--reps` times. A nonce prefix blocks prefix-cache reuse.

Relama scores each candidate against the baseline. The baseline is the current `cmd` run
twice. The first run warms up. Relama discards it. The second run scores. The score formula is
`0.6 × decode ratio + 0.4 × prefill ratio`. Bad candidates get early-stop pruning. A fast
probe with decode ratio below 0.85 drops the candidate. Failed candidates score 0.01 and the
search continues.

```
relama tune <model-id>                                  # Search neighbors of -ncmoe and -ub in the cmd
relama tune <model-id> --tune ncmoe=4,8,12,16 --tune ub=256..2048:256   # Specify the search space
relama tune <model-id> --trials 12 --reps 2 --apply     # Write the best candidate back to relama.yaml
```

- `--trials` defaults to 12. The first 3 trials run full probes to build a trustworthy
  baseline comparison. Later trials run fast probes first and prune.
- Baseline calibration: the search midpoint forces a "same-parameter control" round into the
  baseline. Its measured score is the environment drift factor. Relama divides all later
  scores by the drift factor to normalize rankings. This stops warm-up and temperature
  drift from inflating scores. The control round does not compete.
- Memory guard: Relama drops a candidate when its peak memory is within 256 MiB of the GPU
  limit ("near wall"). The baseline itself near the wall only warns. The guard is off
  when nvidia-smi is unavailable.
- Each trial result (including peak memory and failure reason) appends to the `_tune` field
  in `relama-tuner.json`. Each model keeps 5 entries.
- `--apply` updates the YAML only when the best candidate beats the baseline. It also updates
  the measured baseline. Relama hot-reloads while running.
- Relama refuses to tune when a model is running. Contention would cause OOM. Use `--force`
  to override when you are sure there is no risk.

## Building

### Build on macOS or Linux

```bash
cargo build --release
```

### Build for Windows x64 (cross-compile from macOS or Linux)

Install dependencies:

```bash
brew install zig && cargo install cargo-zigbuild   # cross-compile
brew install mingw-w64                              # provides windres for the icon
```

Build:

```bash
rustup target add x86_64-pc-windows-gnu
cargo zigbuild --release --target x86_64-pc-windows-gnu
# Output: target/x86_64-pc-windows-gnu/release/relama.exe
```

### Program icon (Windows only)

`build.rs` embeds `../relama/assets/relama.ico` into the exe's resource section on the Windows
target, using the `embed-resource` crate — which picks the right resource compiler for the
toolchain (`rc.exe` on MSVC, `windres` on GNU/minGW) and links it correctly. The icon appears in
Explorer, the taskbar, and Alt-Tab.

- On native Windows (MSVC) the build needs no extra tooling — `rc.exe` ships with the Windows SDK.
- When cross-compiling to `x86_64-pc-windows-gnu`, `windres` is required (`brew install mingw-w64`).
- To change the icon: edit `../relama/assets/relama.svg`. Keep it consistent with the favicon and
  inline SVG in `src/web/index.html`. Then run `../relama/assets/build-icon.sh` to regenerate
  `../relama/assets/relama.ico`. This needs `librsvg` and `imagemagick`. The 16px version uses a
  ring without the "入" character for clarity at small sizes.

## Known Limitations

- Relama does not implement runtime hooks like `on_start` and `on_end` yet.
  `onStartup.preload` works.
- The UI does not add, remove, or edit models. Edit the YAML to change models.
  Hot reload applies changes automatically.
- `globalTTL` auto-unload uses the time of the last proxy request. It does not track
  "partial request" semantics.
- Only one model stays loaded at a time. This is a single-GPU design.

## License

Relama uses the MIT License. See [LICENSE](../LICENSE).