<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/hello-dark.svg" />
    <img src="assets/hello.svg" width="100%" alt="Hi, I'm Aki — DeepSeek inference, dynamic EPLB, and Ascend NPU kernels." />
  </picture>
</p>

<p align="center">
  <b>English</b> &nbsp;·&nbsp; <a href="README.zh-CN.md">简体中文</a>
</p>

<p align="center">
  <a href="#user-content-at-a-glance">Overview</a> &nbsp;·&nbsp;
  <a href="#user-content-eplb-work">EPLB</a> &nbsp;·&nbsp;
  <a href="#user-content-deepseek-v41">DeepSeek-V4.1</a> &nbsp;·&nbsp;
  <a href="#user-content-host-and-runtime">Host &amp; Operators</a> &nbsp;·&nbsp;
  <a href="#user-content-projects">Projects &amp; Notes</a>
</p>

I work on **DeepSeek inference on Ascend 910C and Ascend 950**, contributing across SGLang, Ascend/sglang, and sgl-kernel-npu. My engineering covers the full serving path: dynamic MoE expert placement and in-place weight migration, prefill/decode state handoff, ACL Graph and NPU kernel optimization, and long-context host bottlenecks backed by end-to-end measurement.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/metrics-en-dark.svg" />
    <img src="assets/metrics-en-light.svg" width="100%" alt="Headline measured NPU inference metrics: +36.93% Dynamic EPLB throughput, 29,553.51 tok/s 8x A5 128K serving, +29.4% auto interval controller, +25.25% A3 paged LI V2 verify." />
  </picture>
</p>

<a id="at-a-glance"></a>

## Engineering tracks

<table>
  <tr>
    <td width="50%" valign="top">
      <b><a href="#user-content-eplb-work">Dynamic EPLB on Ascend</a></b><br />
      <sub>MoE expert placement, in-place storage migration &amp; adaptive cadence</sub>
      <ul>
        <li><b>+36.93%</b> 910C W8A8 PD output throughput (<code>2,648.89 → 3,627.05 tok/s</code>)</li>
        <li><b>+29.4%</b> 8× A5 PD median tok/s with <code>auto</code> D128 controller (<code>217.65 → 281.66</code>)</li>
        <li>Async HCCL P2P migration cuts worst forward step <code>11.48 → 3.79 ms</code></li>
      </ul>
      <sub>Merged: <a href="https://github.com/sgl-project/sglang/pull/47574">#47574</a>, <a href="https://github.com/sgl-project/sglang/pull/49701">#49701</a>, <a href="https://github.com/sgl-project/sglang/pull/48751">#48751</a>* · Open: <a href="https://github.com/sgl-project/sglang/pull/53290">#53290</a>, <a href="https://github.com/sgl-project/sglang/pull/50784">#50784</a> · Draft: <a href="https://github.com/sgl-project/sglang/pull/50517">#50517</a></sub>
    </td>
    <td width="50%" valign="top">
      <b><a href="#user-content-deepseek-v41">DeepSeek-V4.1 on Ascend 950 &amp; 910C</a></b><br />
      <sub>CANNBot-DSL operators, ACL Graph capture &amp; verify optimizations</sub>
      <ul>
        <li><b>29,553.51 tok/s</b> on 8× A5 128K hot-cache (<b>+3.70%</b> via <code>Ascend #1530</code>)</li>
        <li>Engram Triton gate cuts replay <code>389.4 → 153.1 µs</code> (<code>66 → 2</code> device tasks)</li>
        <li>A3 paged LI V2 verify <b>+25.25%</b> steady tok/s/card (TPOT <code>43.85 → 34.14 ms</code>)</li>
      </ul>
      <sub>Merged: <a href="https://github.com/sgl-project/sglang/pull/47660">#47660</a>*, <a href="https://github.com/sgl-project/sgl-kernel-npu/pull/964">kernel #964</a>*, <a href="https://github.com/sgl-project/sgl-kernel-npu/pull/1012">kernel #1012</a>, <a href="https://github.com/Ascend/sglang/pull/1530">Ascend #1530</a> · 11 active A5/A3 PRs</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <b><a href="#user-content-host-and-runtime">RadixCache, API &amp; Benchmark Host Path</a></b><br />
      <sub>Long-context CPU lookup, validation &amp; warm-cache memory reuse</sub>
      <ul>
        <li>128K RadixCache lookup <code>258.7 → 146.4 µs</code> (<code>match_at</code> <code>176.2 → 73.4 µs</code>)</li>
        <li><code>/generate</code> validation <code>18.61 → 3.52 ms</code> (~5.3×) · <code>/detokenize</code> <code>24.54 → 17.40 ms</code></li>
        <li>128K GSP prefix reload memory <code>648.44 → 5.11 MiB</code> (~127× smaller)</li>
      </ul>
      <sub>Open: <a href="https://github.com/sgl-project/sglang/pull/53862">#53862</a>, <a href="https://github.com/sgl-project/sglang/pull/53718">#53718</a>, <a href="https://github.com/sgl-project/sglang/pull/53757">#53757</a>, <a href="https://github.com/sgl-project/sglang/pull/53726">#53726</a>, <a href="https://github.com/sgl-project/sglang/pull/53760">#53760</a>–<a href="https://github.com/sgl-project/sglang/pull/53762">#53762</a></sub>
    </td>
    <td width="50%" valign="top">
      <b><a href="#user-content-host-and-runtime">PD Handoff, MoE Graph &amp; NPU Kernels</a></b><br />
      <sub>Cross-ring C4 transfer, graph task trimming, Triton cache &amp; numerics</sub>
      <ul>
        <li>Fixed A3 unequal-ring C4 handoff (<code>8 vs. 16</code> rows) in <code>#47934</code></li>
        <li>TopK recorder mask skip <code>-226 µs</code> (<code>320 → 160</code> tasks) · HashTopK <code>-45 µs</code></li>
        <li>Triton <code>alloc_extend</code> cache <code>13 → 3</code> entries (<code>37.54 → 7.37 s</code>)</li>
      </ul>
      <sub>Merged: <a href="https://github.com/sgl-project/sglang/pull/47934">#47934</a> · Open: <a href="https://github.com/sgl-project/sglang/pull/53815">#53815</a>, <a href="https://github.com/sgl-project/sglang/pull/53838">#53838</a>, <a href="https://github.com/sgl-project/sgl-kernel-npu/pull/1077">kernel #1077</a> + 21 patches</sub>
    </td>
  </tr>
</table>

<sub>\* Collaborated or follow-up merged PRs incorporating my patches or integration work (details below).</sub>

<a id="eplb-work"></a>
<a id="upstream-work"></a>

## Expert parallel load balancing on Ascend

In an expert-parallel MoE, one overloaded rank can stall the entire step. Dynamic EPLB places expert replicas from recent routing counts, and only pays off when gains on slow ranks exceed planning, weight migration, and routing-table switch costs.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/eplb-storage-dark.svg" />
  <img src="assets/eplb-storage.svg" width="100%" alt="NZ and packed storage becomes writable expert-byte rows for the migration updater, retaining padding and the original model allocation." />
</picture>

### Serving benchmark (Ascend 910C W8A8 PD)

| Metric | EPLB OFF | EPLB ON | Change |
| --- | ---: | ---: | ---: |
| **Output throughput** (token/s) | 2,648.89 | **3,627.05** | **+36.93%** |
| **Mean TTFT** (s) | 41.43 | **25.63** | **-38.14%** |
| **Mean E2E** (s) | 50.49 | **36.39** | **-27.93%** |
| **Mean TPOT** (ms/token) | 8.85 | 10.52 | +18.87% *(larger observed decode batch)* |

<details>
<summary>Experiment setup, acceptance counters, and full reproducibility table</summary>

The paired run at `08865d168` used Ascend 910C: 16 physical cards / 32 chips across P+D, TP16/EP16/attention-DP16 per endpoint, DSpark gamma 5 / verify 6, 16,384 input and 1,024 output tokens, concurrency 128, prefix/index caches disabled, and matched actual KV limits. Throughput counts received generated tokens in the common **[60, 360) s** window; latencies cover successful requests started inside that window.

| Metric | EPLB OFF | EPLB ON |
| --- | ---: | ---: |
| Output throughput, token/s | 2,648.89 | 3,627.05 |
| Mean TTFT, s | 41.43 | 25.63 |
| Mean TPOT, ms/token | 8.85 | 10.52 |
| Mean E2E, s | 50.49 | 36.39 |
| Acceptance length, tokens/verify | 5.988304 | 5.988304 |
| Measured strict draft acceptance | 100% | 100% |
| Correct / proposed draft tokens, latency cohort | 658,350 / 658,350 | 908,010 / 908,010 |
| Full-run successful / failed requests | 3,072 / 0 | 3,072 / 0 |

All 3,072 paired generated texts match. For the separate comparison of old ND and physical-byte migration costs, see the [storage migration write-up](https://akiyangdev.github.io/llm-inference-notes/articles/performance/ascend-eplb-physical-storage-migration/).

</details>

### Upstream EPLB contributions

| Workstream | Mechanism &amp; measured impact | PR &amp; status |
| --- | --- | --- |
| **Initial Ascend dynamic EPLB** | First NPU support with valid sender routing statistics and address-preserving weight updates | [#47574](https://github.com/sgl-project/sglang/pull/47574)<br><sub>Merged</sub> |
| **Isolate draft from target stats** | Reported rolling-window contamination in [#48603](https://github.com/sgl-project/sglang/issues/48603) &amp; initial fix [#47922](https://github.com/sgl-project/sglang/pull/47922) (closed); core fix merged in ch-wan's PR | [#48751](https://github.com/sgl-project/sglang/pull/48751)\*<br><sub>Merged</sub> |
| **In-place physical storage migration** | Moves complete physical blocks via writable byte views; preserves FRACTAL_NZ padding, graph allocations, TP/HCCL reuse, draft isolation, and 950PR FP4 NZ format 50 | [#49701](https://github.com/sgl-project/sglang/pull/49701)<br><sub>Merged</sub> |
| **Dynamic interval controller** | `recommend` / `auto` policies over rolling windows with cost &amp; P95 guardrails; 8× A5 PD `auto` D128 lifts median throughput **+29.4%** (`217.65 → 281.66 tok/s`, check `28.15 → 13.09 ms`) | [#53290](https://github.com/sgl-project/sglang/pull/53290)<br><sub>Open</sub> |
| **Async HCCL P2P migration** | Stages layers asynchronously over a dedicated P2P group while serving continues; EP16 worst step `11.48 → 3.79 ms` (step P95 `0.61 → 2.71 ms`) | [#50784](https://github.com/sgl-project/sglang/pull/50784)<br><sub>Open</sub> |
| **Per-batch replica selection (LPLB)** | Balances tokens across existing replicas per batch with in-place solver buffer refresh for captured graphs; earlier matched long-decode P/D test showed `-6.33%` throughput | [#50517](https://github.com/sgl-project/sglang/pull/50517)<br><sub>Draft</sub> |

<details>
<summary>Additional benchmark details for #53290, #50784, and #50517</summary>

- **#53290 (Dynamic rebalance interval controller):** 53 CPU/Gloo checks pass. On 8× Ascend 950DT DeepSeek-V4.1-Flash, switching a colocated worker from fixed `64 → 128` raised output throughput **569.6 → 661.7 tok/s** (check time `75.0 → 35.8 s`); in PD disaggregated serving (`663050a65`), `auto` trialed and retained `D128` over fixed `D64`, cutting check cost **28.15 → 13.09 ms/forward**, lifting median output throughput **+29.4%** (**217.65 → 281.66 tok/s**), cutting P95 TTFT `2,743.76 → 1,648.05 ms` and P95 TPOT `32.12 → 31.56 ms` (P95 E2E `+4.9%`).
- **#50784 (Async HCCL P2P migration):** Includes Ascend 910C migration and correctness checks; in an EP16 fixed-layout test, the worst forward step dropped from **11.48 to 3.79 ms** while step P95 rose from **0.61 to 2.71 ms**.
- **#50517 (LPLB):** Preserves logical top-k choices and refreshes preallocated solver buffers in place after EPLB updates. In an earlier matched long-decode P/D test, throughput fell **6.33%** and mean TPOT rose from **19.07 to 20.87 ms**.

</details>

<sub>**Reading:** <a href="https://akiyangdev.github.io/llm-inference-notes/articles/distributed/eplb-study-guide/">EPLB study guide (34 articles)</a> · <a href="https://akiyangdev.github.io/llm-inference-notes/articles/distributed/sglang-eplb-gpu-npu-implementation/">GPU vs. NPU implementations</a> · <a href="https://akiyangdev.github.io/llm-inference-notes/articles/performance/eplb-pr49701-commit-evolution/">PR #49701 evolution</a> · <a href="https://akiyangdev.github.io/llm-inference-notes/articles/performance/ascend-dynamic-eplb-interval-tuning-design/">Dynamic interval design</a> · <a href="https://akiyangdev.github.io/llm-inference-notes/articles/performance/async-eplb-foreground-wait/">Async foreground wait</a> · <a href="https://akiyangdev.github.io/llm-inference-notes/articles/performance/eplb-prefill-decode-parameter-design/">P/D parameter design</a></sub>

<a id="deepseek-v41"></a>

## DeepSeek-V4.1 on Ascend 950 & 910C

### 8× Ascend A5 128K hot-cache benchmark

Two follow-up runs of DeepSeek-V4.1-Flash with [#53702](https://github.com/sgl-project/sglang/pull/53702) / [Ascend #1530](https://github.com/Ascend/sglang/pull/1530) served **12,288 / 12,288** requests at concurrency 768 (131,072 input, 1,024 output, 99.90% on-device prefix hits):

| Metric | Earlier baseline | With `#53702` / `Ascend #1530` | Change |
| --- | ---: | ---: | ---: |
| **Combined full-run throughput** (tok/s) | 28,500.16 | **29,553.51** | **+3.70%** |
| **Mean TPOT** (ms/token) | 22.53 | **21.50** | **-4.57%** |
| **Mean E2E** (s) | 26.48 | **25.42** | **-4.00%** |
| **Mean TTFT** (s) | — | **3.42** | 100% success |

<details>
<summary>Per-run throughput, steady-state, and DSpark acceptance counters</summary>

- **Full-run throughput:** 29,033.89 and 30,092.06 tok/s across two 6,144-request runs (Nov 28). The combined figure divides total generated tokens by total elapsed wall time across both runs.
- **Combined steady-state throughput:** 30,398.04 tok/s. Mean acceptance length across the two formal runs was 4.0373 tokens/verify (colocated serving, DSpark gamma 4, verification width 5).
- **Measured strict draft acceptance:** 76.26% (593,055 accepted / 777,688 proposed across 194,422 verifies) in a separate 768-request diagnostic. Strict acceptance counters were unavailable in the formal throughput runs.

</details>

### Ascend 950 (A5) — backend, CANNBot-DSL & serving optimizations

| Area | Engineering change &amp; measured impact | PR &amp; status |
| --- | --- | --- |
| **SGLang A5 backend** | Low-ratio KV compression, two-level indexing, mixed-quant sparse attention, graph replay &amp; DSpark; contributed operator API integration &amp; metadata validation (upstream alignment in [draft #49005](https://github.com/sgl-project/sglang/pull/49005)) | [#47660](https://github.com/sgl-project/sglang/pull/47660)\*<br><sub>Merged</sub> |
| **CANNBot-DSL operators** | 7 compute &amp; metadata APIs with ClownBin (dispatch contracts, PyTorch refs/tests, K-tail fix) in [kernel #964](https://github.com/sgl-project/sgl-kernel-npu/pull/964)\*; unified all 7 public wrappers, registry keys, tests &amp; docs under `_dsl` | [kernel #1012](https://github.com/sgl-project/sgl-kernel-npu/pull/1012)<br><sub>Merged</sub> |
| **Engram E8M0 scale decode** | Replaces `(exps << 23)` with bitwise-exact `exponent * (1 << 23)`, cutting median **4.58 ms/verify** on 8× 950DT (helper `2.415 → 0.055 ms` at `3,840×24×8`, `58.716 → 0.059 ms` at `25,728×24×8`); drove **+3.70%** 128K gain | [Ascend #1530](https://github.com/Ascend/sglang/pull/1530)<br><sub>Merged</sub><br>[#53702](https://github.com/sgl-project/sglang/pull/53702)<br><sub>Open</sub> |
| **Engram Triton gate fusion** | Reuses Triton gate for contiguous BF16 (4 HC, hidden 4096/5120, ≥256 rows); 950DT replay `389.42 → 153.12 µs` (320×5120), `538.24 → 153.50 µs` (480×5120), device tasks **66 → 2** | [#53837](https://github.com/sgl-project/sglang/pull/53837)<br><sub>Open</sub> |
| **DSpark MegaMoE fallback** | Falls back from `fused_op` to `alltoallv` / MC2 `low_latency` when draft expert geometry differs (avoiding `aclnnMegaMoe EZ0024`); 8× A5 `416399706cdc` served **1,536/1,536** 128K reqs (**14,263.63 tok/s** steady, TPOT 14.97 ms) | [#53715](https://github.com/sgl-project/sglang/pull/53715)<br>[Ascend #1535](https://github.com/Ascend/sglang/pull/1535)<br><sub>Open</sub> |
| **Draft verify CPU copy skip** | Skips blocking D2H `seq_lens_cpu_int` copies during mirrorless DSpark verify replays (`109.92 → 39.19 µs` at B=32, ~70 µs saved/call; 66/66 tests, 24/24 128K retrieval) | [#53709](https://github.com/sgl-project/sglang/pull/53709)<br>[Ascend #1536](https://github.com/Ascend/sglang/pull/1536)<br><sub>Open</sub> |
| **Unused `seqused_cmp_kv` trim** | Drops redundant `FloorDiv` + `Cast` in 950 CANNBot-DSL compressed attention (**114 → 38** device tasks across 38 calls, `-86 µs/replay`, bitwise-exact BF16 across 24 checks) | [#53835](https://github.com/sgl-project/sglang/pull/53835)<br><sub>Open</sub> |

### Ascend 910C (A3) — Engram lookup & paged verify optimizations

| Area | Engineering change &amp; measured impact | PR &amp; status |
| --- | --- | --- |
| **Owned-column Engram lookup** | Gathers/dequantizes only hash columns intersecting each TP shard (1–3 of 24 cols); `#1532` generalizes TP2/4/8/16, DP, CP &amp; ReduceScatter (360 bitwise checks; current-commit device re-test pending). Earlier 910C prototype: `3.742 → 0.316 ms` at 2,240 rows, 8-card W4A8 64K **+5.87%** (`1,474.66 → 1,561.16 tok/s/card`, TPOT `22.144 → 20.872 ms`) | [#53963](https://github.com/sgl-project/sglang/pull/53963)<br>[Ascend #1532](https://github.com/Ascend/sglang/pull/1532)<br><sub>Open</sub> |
| **Opt-in paged LI V2 rescoring** | Packs causally visible 8-token candidate blocks into pages for LightningIndexer V2 (`#53965` / `Ascend #1537` fixed-shape verify; `#53977` eager short extends). On 8× 910C W4A8 64K/1K (`1fc4f5ac4959`), `#1537` lifted steady tok/s/card **+25.25%** and cut TPOT **43.85 → 34.14 ms** (kept opt-in &amp; Draft while tie-cutoff variance is evaluated) | [#53965](https://github.com/sgl-project/sglang/pull/53965)<br>[Ascend #1537](https://github.com/Ascend/sglang/pull/1537)<br>[#53977](https://github.com/sgl-project/sglang/pull/53977)<br><sub>Draft</sub> |

<sub>**Reading:** <a href="https://akiyangdev.github.io/llm-inference-notes/articles/performance/deepseek-v41-flash-128k-launch-config/">128K launch configuration guide</a> · <a href="https://akiyangdev.github.io/llm-inference-notes/articles/performance/deepseek-v41-flash-128k-hot-decode-tuning/">128K decode tuning (to 28,500.16 tok/s)</a> · <a href="https://akiyangdev.github.io/llm-inference-notes/articles/performance/engram-e8m0-int64-leftshift-ascend-950/">Engram E8M0 int64 LeftShift analysis</a> · <a href="https://akiyangdev.github.io/llm-inference-notes/articles/performance/deepseek-v41-flash-ascend-910c-hot-prefix-tuning/">Ascend 910C hot-prefix tuning guide</a></sub>

<a id="host-and-runtime"></a>
<a id="other-upstream"></a>

## Host-path performance, runtime & operators

| Area | Engineering change &amp; measured impact | PR &amp; status |
| --- | --- | --- |
| **A3 PD C4 state handoff** | Fixes C4 compressor transfer across unequal prefill/decode ring sizes (`8 vs. 16` rows) via row-sized registration &amp; peer-local addressing | [#47934](https://github.com/sgl-project/sglang/pull/47934)<br><sub>Merged</sub> |
| **128K RadixCache &amp; API hot path** | Zero-copy NumPy `argmax()` cuts 128K `match_prefix()` `258.68 → 146.40 µs` (`match_at` `176.20 → 73.37 µs`); `/generate` validation `18.608 → 3.516 ms` (~5.3×); `/detokenize` `24.54 → 17.40 ms` | [#53862](https://github.com/sgl-project/sglang/pull/53862), [#53718](https://github.com/sgl-project/sglang/pull/53718), [#53757](https://github.com/sgl-project/sglang/pull/53757)<br><sub>Open</sub> |
| **Prefix-only benchmark reuse** | Eliminates per-request token-ID &amp; prompt copies across GSP, one-batch &amp; HiCache; 128 × 128K GSP reload private memory **648.44 → 5.11 MiB** (`61.9 MB → 490 KB` cache) | [#53726](https://github.com/sgl-project/sglang/pull/53726), [#53760](https://github.com/sgl-project/sglang/pull/53760), [#53761](https://github.com/sgl-project/sglang/pull/53761), [#53762](https://github.com/sgl-project/sglang/pull/53762)<br><sub>Open</sub> |
| **MoE ACL Graph task elimination** | Defers `-1` TopK recorder masks when inactive (`674.15 → 448.43 µs` at 320 rows, **320 → 160** tasks; `757.60 → 528.25 µs` at 480 rows); removes duplicate HashTopK padding masks (`516.8 → 471.8 µs`) | [#53815](https://github.com/sgl-project/sglang/pull/53815), [#53838](https://github.com/sgl-project/sglang/pull/53838)<br><sub>Open</sub> |
| **Triton allocator cache dedup** | Keys `alloc_extend` on 2,048-token loop block count; across 15 fixed batches on 910C, Triton cache entries **13 → 3**, cold compile + replay **37.54 → 7.37 s** (removes ~2.13 s EP16 stalls) | [kernel #1077](https://github.com/sgl-project/sgl-kernel-npu/pull/1077)<br><sub>Open</sub> |

<details>
<summary>RadixCache, API &amp; long-context benchmark host-path catalog (7 Open PRs)</summary>

| Area | Engineering change &amp; measured impact | PR &amp; status |
| --- | --- | --- |
| RadixCache lookup | Zero-copy NumPy view + single-pass `argmax()` in `RadixKey.match_at()` for windows ≥ 8K (AArch64 128K `match_prefix` `258.68 → 146.40 µs`, `match_at` `176.20 → 73.37 µs`) | [#53862](https://github.com/sgl-project/sglang/pull/53862)<br><sub>Open</sub> |
| API contract decoder | Exact-`int` fast path for generated `TokenIds` / `Int64List` / `MatchedTokens` decoders (`18.608 → 3.516 ms` for 128K IDs on Linux aarch64) | [#53718](https://github.com/sgl-project/sglang/pull/53718)<br><sub>Open</sub> |
| Detokenize API | Reuse Pydantic-validated token IDs without extra scan/copy (`24.54 → 17.40 ms` for 1 × 128K; `22.80 → 16.49 ms` for 8 × 16K) | [#53757](https://github.com/sgl-project/sglang/pull/53757)<br><sub>Open</sub> |
| GSP token-ID dataset | Share group prefix token list when `question_len=0` (128 × 128K generate `138.21 → 10.75 MiB`, reload `648.44 → 5.11 MiB`, pickle `61.9 MB → 490 KB`) | [#53726](https://github.com/sgl-project/sglang/pull/53726)<br><sub>Open</sub> |
| GSP text dataset | Reuse rendered first-turn text prompt &amp; length per group (32 × 32K encode calls `32 → 1`, pickle `4.09 MB → 129 KB`; 512-row sampler `5.59 → 1.10 ms`) | [#53760](https://github.com/sgl-project/sglang/pull/53760)<br><sub>Open</sub> |
| One-batch benchmark | Share fixed prompt IDs across generation and warmup batches (32 × 32K at 100% warmup `16.78 MB → 262 KB`) | [#53761](https://github.com/sgl-project/sglang/pull/53761)<br><sub>Open</sub> |
| HiCache benchmark | Reuse full shared prefix list at `--pcts 100` and release temporary 99% warmup slice (64 × 70K lists `64 → 1`, `35.84 MB → 562 KB`) | [#53762](https://github.com/sgl-project/sglang/pull/53762)<br><sub>Open</sub> |

</details>

<details>
<summary>SGLang MoE, PD/gateway, memory, attention &amp; quantization patches (14 PRs: 13 Open, 1 Draft)</summary>

| Area | Engineering change | PR &amp; status |
| --- | --- | --- |
| MoE graph | Skip unused TopK recorder masks when recording is inactive (`674.15 → 448.43 µs`, `320 → 160` tasks) | [#53815](https://github.com/sgl-project/sglang/pull/53815)<br><sub>Open</sub> |
| MoE graph | Avoid masking HashTopK padding twice without Waterfill (`516.8 → 471.8 µs`, `-3` tasks/call) | [#53838](https://github.com/sgl-project/sglang/pull/53838)<br><sub>Open</sub> |
| Gateway lifecycle | Cancel pending prefill on early decode failures | [#49792](https://github.com/sgl-project/sglang/pull/49792)<br><sub>Open</sub> |
| Benchmark timing | Record PD decode handoff time for non-streaming metrics | [#47772](https://github.com/sgl-project/sglang/pull/47772)<br><sub>Open</sub> |
| Context memory | Bound DeepSeek-V4 RoPE tables by serving context | [#47721](https://github.com/sgl-project/sglang/pull/47721)<br><sub>Draft</sub> |
| Memory cleanup | Release temporary DeepSeek-V4 RoPE tables | [#47718](https://github.com/sgl-project/sglang/pull/47718)<br><sub>Open</sub> |
| Metadata reuse | Reuse CPU query lengths for prefill metadata | [#47663](https://github.com/sgl-project/sglang/pull/47663)<br><sub>Open</sub> |
| MLA / KV cache | Preserve NZ cache data during CPU retraction | [#47659](https://github.com/sgl-project/sglang/pull/47659)<br><sub>Open</sub> |
| Sparse KV | Preserve shared prefixes in physical host slots | [#47654](https://github.com/sgl-project/sglang/pull/47654)<br><sub>Open</sub> |
| MLA attention | Slice MLA latent K after TP all-gather | [#47634](https://github.com/sgl-project/sglang/pull/47634)<br><sub>Open</sub> |
| MoE | Honor SwiGLU clamp for BF16 and INT8 experts | [#47656](https://github.com/sgl-project/sglang/pull/47656)<br><sub>Open</sub> |
| MoE routing | Honor simple TopK scoring and routing scale | [#47629](https://github.com/sgl-project/sglang/pull/47629)<br><sub>Open</sub> |
| Quantization | Preserve AWQ weight dtype in linear fallback | [#47639](https://github.com/sgl-project/sglang/pull/47639)<br><sub>Open</sub> |
| Quantization | Correct GPTQ linear zero-point offset sign | [#47637](https://github.com/sgl-project/sglang/pull/47637)<br><sub>Open</sub> |

</details>

<details>
<summary>NPU operator precision, tiling &amp; graph replay in sgl-kernel-npu (9 Open PRs)</summary>

| Area | Engineering change | PR &amp; status |
| --- | --- | --- |
| GDN numerics | Preserve Softplus accuracy in GDN gating and decode | [#933](https://github.com/sgl-project/sgl-kernel-npu/pull/933)<br><sub>Open</sub> |
| GDN layout | Normalize strided GDN gating inputs | [#932](https://github.com/sgl-project/sgl-kernel-npu/pull/932)<br><sub>Open</sub> |
| Sparse indexer | Exclude padded lanes from non-power-of-two decode TopK minimum | [#935](https://github.com/sgl-project/sgl-kernel-npu/pull/935)<br><sub>Open</sub> |
| Indexer cache | Include sparse attributes in the indexer tiling cache key | [#926](https://github.com/sgl-project/sgl-kernel-npu/pull/926)<br><sub>Open</sub> |
| RMSNorm | Compute weightless RMSNorm in float32 | [#934](https://github.com/sgl-project/sgl-kernel-npu/pull/934)<br><sub>Open</sub> |
| Graph replay | Preserve matmul tiling configurations across graph replays | [#930](https://github.com/sgl-project/sgl-kernel-npu/pull/930)<br><sub>Open</sub> |
| KV cache | Handle cache-location windows larger than 16 tokens | [#925](https://github.com/sgl-project/sgl-kernel-npu/pull/925)<br><sub>Open</sub> |
| Sampling | Handle fully masked leading tiles in argmax probability | [#924](https://github.com/sgl-project/sgl-kernel-npu/pull/924)<br><sub>Open</sub> |
| Compressor | Preserve arch22 accumulation order across batch sizes | [#922](https://github.com/sgl-project/sgl-kernel-npu/pull/922)<br><sub>Open</sub> |

</details>

<a id="projects"></a>

## Projects & engineering notes

<table>
  <tr>
    <td width="50%" valign="top">
      <b><a href="https://github.com/AkiYangDev/mini-deepinfer">mini-DeepInfer</a></b><br />
      <sub>14 runnable lessons · CPU walkthroughs &amp; Ascend 910C</sub>
      <p>A teaching inference engine tracing DeepInfer's execution design — scheduling, continuous batching, chunked prefill, KV-slot reclamation, and speculative decoding — with Qwen3.5 (0.8B draft / 2B target) generation on Ascend 910C.</p>
      <a href="https://github.com/AkiYangDev/mini-deepinfer">Explore repository</a>
    </td>
    <td width="50%" valign="top">
      <b><a href="https://akiyangdev.github.io/llm-inference-notes/">LLM Inference Notes</a></b><br />
      <sub>124 articles · 9 runnable labs · 34-article EPLB track</sub>
      <p>My Chinese-language technical blog and engineering archive covering GPU/NPU architecture, collective communication, operator fusion, SGLang internals, speculative decoding, and serving performance diagnostics.</p>
      <a href="https://akiyangdev.github.io/llm-inference-notes/">Read blog</a> &nbsp;·&nbsp; <a href="https://akiyangdev.github.io/llm-inference-notes/series/">4-stage reading atlas</a>
    </td>
  </tr>
</table>

<br />

<p align="center"><b>Inference, kernels, and a well-reproduced bug. Let's talk 🐋</b></p>
