# `relama tune` suite config (`--suite`)

The probe suite defines what `relama tune` measures: which prompts are sent,
how many tokens are generated, and which case feeds the prefill/TTFT score.
By default the built-in coding-agent suite runs (see
[`SuiteConfig::builtin`](../relama/src/tune.rs)). `--suite <path>` loads a JSON
file so a deployment can reshape the workload without a rebuild.

## File schema

```json
{
  "weights": [0.5, 0.3, 0.2],
  "cases": [
    {
      "name": "warmup",
      "prompt": { "kind": "single", "prompt": "hi" },
      "max_tokens": 64,
      "scored": false,
      "warmup": true
    },
    {
      "name": "code",
      "prompt": { "kind": "single", "prompt": "Write a function that … {nonce}" },
      "max_tokens": 512,
      "quick_anchor": true
    },
    {
      "name": "ctx-16k",
      "prompt": { "kind": "long", "records": 600, "question": "Summarize the log." },
      "max_tokens": 256,
      "timeout": 1800,
      "prefill_anchor": true
    }
  ]
}
```

### Top level

| Field    | Type              | Default       | Meaning |
|----------|-------------------|---------------|---------|
| weights  | `[ttft, decode, prefill]` | omit | Custom scoring weights. Normalized to sum 1.0 (e.g. `[2, 2, 0]` → `0.5 / 0.5 / 0`). When omitted, the run's profile weights apply (`--profile interactive\|bulk\|balanced`). Negative, non-finite, or zero-sum weights are a hard error. |
| cases    | array of cases    | built-in suite | Probe cases, run in order per round. Omitted or empty = the built-in suite. |

### Case fields

| Field          | Type     | Default | Meaning |
|----------------|----------|---------|---------|
| `name`         | string   | —       | Unique case name. The ptok sanity rule groups rows by name, so duplicates are rejected. |
| `prompt`       | object   | —       | Tagged by `kind` — see prompt kinds below. |
| `max_tokens`   | number   | `256`   | Generation cap for the probe request. |
| `scored`       | bool     | `true`  | Whether this case's decode feeds the scored decode aggregate. |
| `timeout`      | seconds  | `600`   | Per-probe timeout. A 32k-class prefill needs ~1800. |
| `warmup`       | bool     | `false` | Run once before the scored rounds, unscored (mmap/page-fault warm-up). |
| `prefill_anchor` | bool   | `false` | The case whose row supplies prefill + TTFT for scoring. At most one case may claim it; default is the first scored non-warm-up case. A `--cold` run replaces the anchor with the cold probe's row when it yields a prefill. |
| `quick_anchor` | bool     | `false` | The case the quick pruning gate samples. At most one may claim it; default is the first scored non-warm-up case. |

### Prompt kinds

- **`single`** — `{ "kind": "single", "prompt": "text" }`: one user message.
- **`long`** — `{ "kind": "long", "records": 1200, "question": "…" }`: nonce head
  + `records` filler log lines + the question at the tail (long-context shape).
- **`chat`** — `{ "kind": "chat", "system": "sys text", "turns": 340,
  "messages": [ { "role": "user", "content": "…" }, … ] }`: system prompt +
  `turns` filler tool-turn lines + the trailing messages (multi-turn chat shape).
  The system text and messages must not be empty.

Any `{nonce}` placeholder inside prompt text is replaced with a per-run random
nonce — the prefix-cache defense. A nonce per `materialize()` call means reps 2+
of the same case hit the prefix cache (decode-only), which is exactly the
intended behavior; rows whose prompt was not actually processed (prefill = none)
never overwrite a real anchor measurement.

## Validation (fails before any measurement)

- duplicate case names
- more than one case claiming `prefill_anchor` (or `quick_anchor`)
- a warm-up case claiming either anchor role
- an empty chat `messages` array
- no scored non-warm-up case (nothing would be measured)

## Built-in suite (the default, byte-identical to the historical probes)

| Case       | Prompt shape | max_tokens | Flags |
|------------|--------------|------------|-------|
| `warmup`   | single (code prompt) | 64 | `warmup`, unscored |
| `short-512`| single (code prompt) | 512 | `quick_anchor` |
| `short-1024`| single (code prompt) | 1024 | — |
| `long-32k` | long, 1200 records | 256 | `prefill_anchor`, timeout 1800 |
| `chat-8k`  | chat, 340 turns, 3 messages | 64 | — |

## Interaction with other flags

- `--profile`: only applies when the config omits `weights`.
- `--cold`: probes the server's first generation (before warm-up) with the built-in
  long case shape; its prefill + TTFT become the scoring anchor (cold-start cost
  instead of warm steady state). The cold case is never scored into decode.
- `--ci-target`: adaptive reps — rounds continue past `--reps` until the pooled
  decode CI95 (relative half-width) is within the target, capped at
  `--reps` + 3 extra rounds.
- Round order zig-zags: even rounds run cases forward, odd rounds reversed, so a
  monotonic drift (thermal soak) cancels within a suite rather than landing on
  whichever case runs late.