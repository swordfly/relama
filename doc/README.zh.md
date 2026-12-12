<div align="center">
  <img src="../relama/assets/relama.svg" alt="Relama logo" width="96">
  <h1>Relama</h1>
  <p><a href="../LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT"></a></p>
</div>

Relama 是一个 llama-server 的热切换代理。它在一块 GPU 上运行多个模型。单个 YAML 文件定义所有模型。Relama 按需切换模型。

名字来自 **relay** 和 **llama**。像接力赛一样，Relama 把请求交给一个模型。它停掉旧模型，启动新模型。

<p align="center">
  <img src="screenshot-ui-zh.png" alt="Relama Web UI" width="900">
</p>

## 目录

- [功能](#功能)
- [快速开始](#快速开始)
- [配置](#配置)
- [用法](#用法)
- [构建](#构建)
- [已知限制](#已知限制)
- [许可证](#许可证)

## 功能

### 模型切换

- **请求触发热切换。** 客户端在请求体里发 `model` 字段。Relama 停掉当前模型，启动目标模型，转发请求。大模型加载慢。请求会等到模型就绪。`healthCheckTimeout` 限制等待时间。
- **别名。** 给模型设 `aliases`。客户端可用 id 或任一别名。
- **合成 `/v1/models`。** Relama 自己应答 `/v1/models`。它列出所有模型，标注哪个在运行。客户端不用逐个探测。

### Web UI

- 打开 `http://<host>:8081/ui` 查看模型状态、端口、运行时长、错误。
- UI 显示实时日志，自动滚动。日志走 SSE，及时推送。
- 模型卡片上点「Activate」或「Stop」来切换或停止模型。
- 深色/浅色主题切换，UI 记住选择。
- 界面中英双语。默认跟随浏览器语言；头部按钮手动切换，选择会记住。
- GPU 状态栏显示温度、利用率、显存、功耗。每 5 秒跑一次 `nvidia-smi`。非 NVIDIA 系统自动隐藏此栏。

### 流式与指标

- **流式透传。** Relama 不缓冲地转发 SSE 和 chunked 响应。它加 `X-Accel-Buffering: no` 防反向代理缓冲。
- **速度统计。** Relama 读 llama-server 日志。它测提示词处理和生成速度（tok/s、token 数、滑动平均），显示在模型卡片上。
- **加载耗时。** Relama 测从进程启动到健康检查通过的时间。
- **投机采样统计。** Relama 读 draft-acceptance 日志行。它显示接受率和平均接受长度。

### 配置

- **单文件配置。** 一个 `relama.yaml` 定义所有模型和全局设置。
- **热重载。** Relama 运行时编辑 YAML。Relama 3 秒内生效。增删模型即时生效。改 `cmd` 下次启动生效。YAML 写坏时沿用旧配置并记警告。
- **每模型选项。** `env` 注入环境变量。`ttl` 覆盖闲置卸载。`filters` 转发前改写请求参数。

### 生命周期

- **启动预加载。** `hooks.onStartup.preload` 启动时拉起模型。最后一个保持激活。
- **闲置卸载。** 设 `globalTTL` 为秒数。闲置超时后 Relama 停掉模型。设 `0` 关闭（默认）。
- **进程管理。** Relama 自动分配端口（从 5800 起）。每个模型端口绑到 127.0.0.1。轮询 `/health` 判就绪。进程意外退出时 Relama 标为失败。Ctrl-C 时 Relama 停掉运行中的模型。Windows 上用 `taskkill /T /F` 停进程树。

### 调优

- **智能参数推荐。**「Smart Params」按钮读 GGUF 头和硬件。按社区实践推荐启动参数。点击写回 YAML。Relama 在 `relama-tuner.json` 记录当前速度为基线，对比优化前后。
- **`relama tune` 子命令。** 跑搜索闭环。每轮在临时端口（从 18081 起）用候选参数拉起 llama-server。Relama 跑固定探针，对每个候选打分对比基线。最优候选可用 `--apply` 更新 YAML。详见[用法：tune](#用法tune)。

## 快速开始

### Windows

1. 把 `relama.exe` 拷到 Windows 机器。
2. 把 `llama-server` 放进 PATH，或和 `relama.exe` 同目录。
3. 把 `relama.yaml` 拷到 `relama.exe` 旁边。
4. 双击 `relama.exe`。它读 `relama.yaml`，监听 `0.0.0.0:8081`，开浏览器进 Web UI。启动失败时窗口显示原因，等回车退出。
5. 浏览器打开 `http://<host>:8081/ui`。

### 客户端

地址端口不变（`host:8081`）。请求体 `model` 字段用配置里的 id 或别名。Relama 每次请求热切到该模型。`/v1/models` 返回全部模型列表含运行状态。

## 配置

Relama 从工作目录或 exe 旁读 `relama.yaml`。完整示例见 [relama.yaml](../relama.yaml)，含全部配置项。

优先级：命令行参数 > `relama.yaml` > 内置默认。

### server 节（YAML `server:`）

监听地址、日志、开浏览器可写进 YAML。改这节要重启 Relama。端口不能热重绑。

```yaml
server:
  listen: 0.0.0.0:8081   # 监听地址
  logFile: relama.log    # 日志路径（相对工作目录）或 "off"
  openBrowser: true      # 启动时开浏览器
```

三项都可省略。没写走内置默认。

### 命令行参数

```
-c, --config <path>   配置文件路径（默认：工作目录的 relama.yaml，再找 exe 目录）
-l, --listen <addr>   监听地址（默认：0.0.0.0:8081）
--open                启动时开浏览器（默认：开）
--no-open             不开浏览器（覆盖默认）
--log <path|off>      Relama 日志文件（默认：exe 旁 relama.log；"off" = 只打控制台）
-h, --help            帮助
-V, --version         版本
```

Relama 日志记自身输出。它记启动参数、配置热重载、preload 结果、错误，带 UTC 时间戳。超 8MB 滚到 `relama.log.1`。模型（llama-server）日志不进文件。它们留在 Web UI 模型卡片（内存环形缓冲）。

## 用法

### 路由表

- `/`、`/ui` — Web UI
- `/ping` — 存活检查
- `/api/state`、`/api/logs/{id}`、`/api/logs/stream/{id}`（SSE）— UI 后端 API
- `/api/models/{id}/activate`、`/api/models/{id}/stop` — 模型控制
- `/api/models/{id}/suggest`（GET，只算不写）— 智能参数推荐
- `/api/models/{id}/apply-suggest`（POST，写回 YAML 并记基线）— 应用推荐
- `/v1/models` — Relama 自己应答（列全部模型及运行状态）
- 其余所有路径 — 反代到当前激活的 llama-server（`/v1/*`、`/health`、`/props` 等）

注意：`/health` 会代理到后端模型。探测 Relama 自身用 `/ping`。

### `relama tune`（参数自动调优）

静态估算只回答「装得下什么」。实测才回答「什么最快」。`tune` 子命令跑搜索闭环。每轮在临时端口（默认从 18081 起）用候选参数拉起 llama-server。Relama 对每轮跑同一组固定探针。预热轮不计分。探针：short-512、short-1024、long-32k。每个探针重复 `--reps` 次。nonce 前缀防前缀缓存复用。

Relama 对每个候选打分对比基线。基线是当前 `cmd` 跑两遍。第一遍热机。Relama 丢弃它。第二遍计分。打分公式 `0.6 × decode 比值 + 0.4 × prefill 比值`。坏候选早停剪枝。快速探针 decode 比值 < 0.85 直接放弃。失败候选记 0.01 分，搜索继续。

```
relama tune <模型id>                                  # 只对 cmd 里已有的 -ncmoe/-ub 取邻值搜索
relama tune <模型id> --tune ncmoe=4,8,12,16 --tune ub=256..2048:256   # 显式指定搜索空间
relama tune <模型id> --trials 12 --reps 2 --apply     # 最优写回 relama.yaml
```

- `--trials` 默认 12。前 3 轮跑全量探针建可信基线对比。之后先跑快速探针再剪枝。
- 基线校准：搜索中点对基线参数强制插入一轮「同参数对照」。其实测分数 = 环境漂移因子。Relama 把所有后续分数 ÷ 漂移因子归一化排名。这防止热机和温度漂移虚高分数。对照轮不参选。
- 显存守卫：候选峰值显存距卡上限 ≤256 MiB 判「贴墙」出局。基线自身贴墙只警告。nvidia-smi 不可用时守卫不生效。
- 每轮结果（含峰值显存、失败原因）追加到 `relama-tuner.json` 的 `_tune` 字段。每模型留 5 条。
- `--apply` 只在最优优于基线时写回 YAML。它同时更新实测基线。Relama 运行中热重载生效。
- 有模型在跑时 Relama 拒绝调优。竞争会 OOM。确认无风险可 `--force` 覆盖。

## 构建

### macOS 或 Linux 本机

```bash
cargo build --release
```

### Windows x64（从 macOS 或 Linux 交叉编译）

装依赖：

```bash
brew install zig && cargo install cargo-zigbuild   # 交叉编译
brew install mingw-w64                              # 提供 windres 编图标
```

构建：

```bash
rustup target add x86_64-pc-windows-gnu
cargo zigbuild --release --target x86_64-pc-windows-gnu
# 产物：target/x86_64-pc-windows-gnu/release/relama.exe
```

### 程序图标（仅 Windows）

`build.rs` 在 Windows 目标下用 `embed-resource` crate 把 `../relama/assets/relama.ico` 嵌入 exe 的资源段——它按工具链自动选资源编译器（MSVC 用 `rc.exe`，GNU/minGW 用 `windres`）并正确链接。图标显示在资源管理器、任务栏、Alt-Tab。

- 原生 Windows（MSVC）构建无需额外工具——`rc.exe` 随 Windows SDK 提供。
- 交叉编译到 `x86_64-pc-windows-gnu` 时需要 `windres`（`brew install mingw-w64`）。
- 换图标：改 `../relama/assets/relama.svg`。保持和 `src/web/index.html` 里的 favicon/h1 内联 SVG 一致。然后跑 `../relama/assets/build-icon.sh` 重新生成 `../relama/assets/relama.ico`。需 `librsvg` 和 `imagemagick`。16px 版用去掉「入」字的环形，小尺寸更清楚。

## 已知限制

- Relama 还没实现运行时 hooks（如 `on_start`、`on_end`）。`onStartup.preload` 已实现。
- UI 不能增删改模型。改模型直接编辑 YAML。热重载自动生效。
- `globalTTL` 自动卸载按最近一次代理请求时间算。不追踪「部分请求」语义。
- 同一时间只养一个模型。这是单卡设计。

## 许可证

Relama 使用 MIT 许可证。见 [LICENSE](../LICENSE)。