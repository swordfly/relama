<div align="center">
  <img src="relama/assets/relama.svg" alt="Relama logo" width="96">
  <h1>Relama</h1>
  <p>One GPU, many models. Swap, monitor, and auto-tune your llama-server setup.</p>
  <p>
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT"></a>
    <a href="https://github.com/swordfly/relama/actions/workflows/ci.yml"><img src="https://github.com/swordfly/relama/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  </p>
</div>

Relama is a hot-swap proxy for llama-server. It runs multiple models on one GPU.
A single YAML file defines all models. Relama switches models on demand, and its
Web UI plus a built-in parameter tuner help you get the most out of each model.

The name comes from **relay** and **llama**: like a relay race, Relama passes the
request to one model, stopping the old one and starting the new one.

<p align="center">
  <img src="doc/screenshot-ui.png" alt="Relama Web UI" width="900">
</p>

## Highlights

- **Request-triggered hot-swap** — a client sends a `model` field in the request
  body. Relama stops the current model, starts the target one, and forwards the
  request. Aliases and a synthetic `/v1/models` are included.
- **Web UI** — model cards with live logs (SSE), a GPU status bar (temperature,
  utilization, memory, power), speed and speculative-sampling stats, one-click
  activate/stop, dark and light themes, and a bilingual interface (English/中文).
- **Smart parameter suggestions** — reads the GGUF header and your hardware,
  suggests startup parameters, and writes them back to the YAML in one click.
- **`relama tune`** — automatic parameter search with baseline calibration,
  drift normalization, and a memory-wall guard. The best candidate can update
  the YAML with `--apply`.
- **Lifecycle** — startup preload, idle unload (TTL), hot config reload,
  per-model env/filters, API key protection.

## Quick Start

1. Download `relama.exe` from the Releases page (Windows), or build
   from source (`cargo build --release` in `relama/`).
2. Put `llama-server` in your PATH, and a `relama.yaml` next to the executable.
3. Run it and open `http://<host>:8081/ui` in a browser.

## Documentation

- Full docs (English): [doc/README.en.md](doc/README.en.md)
- 完整中文说明: [doc/README.zh.md](doc/README.zh.md)
- Example configuration: [relama.yaml](relama.yaml)

## License

MIT — see [LICENSE](LICENSE).
