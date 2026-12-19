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
      "prefill_anchor": true,
      "weight": 2.0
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
| `weight`       | number   | `1.0`   | Relative weight of this case's decode in the scored aggregate (see below). `0` = the case still runs and reports, but never moves the score. Negative or non-finite weights are a hard error. |

### Scoring aggregation

`decode` is the **weighted mean** of the per-case decode means,
Σ(wᵢ·meanᵢ)/Σwᵢ over the scored non-warm-up cases — the weights need not sum
to 1.0 (only ratios matter); a zero total falls back to the plain mean. The
reported decode CI95 becomes the weighted combination of the per-case CIs
(var = Σ(wᵢ/Σw)²·σᵢ²/nᵢ, CI = 1.96·√var); the adaptive-rounds stop rule and
`decode_sd` stay pooled over all scored rows. Every trial keeps its per-case
breakdown (name, weight, mean, sd, n, and the case's last prompt-processing
prefill/TTFT row) in the run JSON (`per_case` / `base_per_case`) and the tune
archive, so a ranking gap can be traced to the cases that produce it.
`prefill`/`ttft` still come from the single anchor case (or the `--cold`
probe), unchanged.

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
- a case weight that is negative or non-finite
- an empty chat `messages` array
- no scored non-warm-up case (nothing would be measured)
- scored cases whose weights sum to zero (nothing would be scored)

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
- `--confirm [CYCLES]`: after the search converges, re-measures the top two
  candidates with this same suite in interleaved cycles (arm order alternates
  each cycle: best-first, then runner-up-first; bare `--confirm` = 3 cycles).
  Reports paired per-cycle decode diffs with mean ± CI95 and an arm-CI-overlap
  verdict — the A/B protocol that settled the 2026-12-19 rankings, built in.
  Confirmation arms are full suite runs (not quick-gate samples), so budget two
  extra model loads plus one suite pass per cycle.

## Example: distribution-driven suite

[`suite-agent-distribution.json`](suite-agent-distribution.json) reshapes the
suite around a measured traffic distribution (88.2% of 4703 real requests ran
at ≥32K context; p50 = 64022 tokens): `short_qa` / `completion` / `ctx3k` /
`ctx32k` / `ctx64k` / `ctx64k_longgen` / `ctx96k` with per-case weights
proportional to the context buckets, anchors placed for cheap gating (~3s
quick anchor, ~25s prefill anchor), and long-case record counts calibrated
against the box tokenizer (all four scales within ±0.4% of target). Its
`notes` block documents the derivation, the n_ctx budget, and the timeout
rationale — read it before reusing the weights on another machine.