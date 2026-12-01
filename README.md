<p align="center">
  <img src="assets/hello.svg" width="100%" alt="Hi, I'm Aki! LLM inference systems, Ascend operators and measured performance." />
</p>

<p align="center"><b>English</b> · <a href="README.zh-CN.md">简体中文</a></p>

<p align="center">
  <a href="#user-content-at-a-glance">Overview</a> &nbsp; · &nbsp;
  <a href="#user-content-eplb-work">EPLB</a> &nbsp; · &nbsp;
  <a href="#user-content-deepseek-v41">DeepSeek-V4.1</a> &nbsp; · &nbsp;
  <a href="#user-content-host-and-runtime">Host Path &amp; Upstream PRs</a> &nbsp; · &nbsp;
  <a href="https://github.com/AkiYangDev/mini-deepinfer">🐋 mini-DeepInfer</a> &nbsp; · &nbsp;
  <a href="https://akiyangdev.github.io/llm-inference-notes/">📚 Engineering notes</a>
</p>

## 👋 I'm Aki

**DeepSeek inference & Ascend NPU engineering**

`SGLang` `Ascend/sglang` `sgl-kernel-npu` `DeepSeek` `Ascend 910C` `Ascend 950` `CANNBot-DSL` `Triton`

I work on **DeepSeek inference on Ascend 910C and Ascend 950**, contributing across SGLang, Ascend/sglang, and sgl-kernel-npu. My work spans the full serving path: MoE expert placement and weight migration, prefill/decode state handoff, NPU kernels and ACL Graph optimization, RadixCache/API/benchmark host bottlenecks, and end-to-end performance measurement.

<a id="at-a-glance"></a>

### Engineering tracks at a glance

| Track | Key upstream PRs | Verified outcome / scope |
| --- | --- | --- |
| **Dynamic EPLB on Ascend** | Merged [#47574](https://github.com/sgl-project/sglang/pull/47574), [#49701](https://github.com/sgl-project/sglang/pull/49701), [#48751](https://github.com/sgl-project/sglang/pull/48751)\* · Open [#53290](https://github.com/sgl-project/sglang/pull/53290), [#50784](https://github.com/sgl-project/sglang/pull/50784) · Draft [#50517](https://github.com/sgl-project/sglang/pull/50517) | **+36.93%** 910C W8A8 PD throughput (`2,648.89 → 3,627.05 tok/s`); `#53290` `auto` D128 **+29.4%** median PD tok/s on 8× A5 (`217.65 → 281.66`); async HCCL worst step `11.48 → 3.79 ms` |
| **DeepSeek-V4.1 on Ascend 950 & 910C** | Merged [#47660](https://github.com/sgl-project/sglang/pull/47660)\*, [kernel #964](https://github.com/sgl-project/sgl-kernel-npu/pull/964)\*, [kernel #1012](https://github.com/sgl-project/sgl-kernel-npu/pull/1012), [Ascend #1530](https://github.com/Ascend/sglang/pull/1530) · Open [#53702](https://github.com/sgl-project/sglang/pull/53702), [#53837](https://github.com/sgl-project/sglang/pull/53837), [#53835](https://github.com/sgl-project/sglang/pull/53835), [#53709](https://github.com/sgl-project/sglang/pull/53709)/[Ascend #1536](https://github.com/Ascend/sglang/pull/1536), [#53715](https://github.com/sgl-project/sglang/pull/53715)/[Ascend #1535](https://github.com/Ascend/sglang/pull/1535), [#53963](https://github.com/sgl-project/sglang/pull/53963)/[Ascend #1532](https://github.com/Ascend/sglang/pull/1532) · Draft [#53965](https://github.com/sgl-project/sglang/pull/53965)/[Ascend #1537](https://github.com/Ascend/sglang/pull/1537), [#53977](https://github.com/sgl-project/sglang/pull/53977) | 7 CANNBot-DSL APIs; **29,553.51 tok/s** on 8× A5 128K (`+3.70%` via `#53702` / `Ascend #1530`); Engram gate `389.4 → 153.1 µs` (`66 → 2` tasks); A3 paged LI V2 verify **+25.25%** steady tok/s per card (`43.85 → 34.14 ms` TPOT, `Ascend #1537`) |
| **RadixCache, API & benchmark host path** | Open [#53862](https://github.com/sgl-project/sglang/pull/53862), [#53718](https://github.com/sgl-project/sglang/pull/53718), [#53757](https://github.com/sgl-project/sglang/pull/53757), [#53726](https://github.com/sgl-project/sglang/pull/53726), [#53760](https://github.com/sgl-project/sglang/pull/53760), [#53761](https://github.com/sgl-project/sglang/pull/53761), [#53762](https://github.com/sgl-project/sglang/pull/53762) | 128K RadixCache lookup `258.7 → 146.4 µs` (`match_at` `176.2 → 73.4 µs`); `/generate` validation `18.61 → 3.52 ms` (~5.3×); `/detokenize` `24.54 → 17.40 ms`; 128K prefix-only reload `648.44 → 5.11 MiB` |
| **PD handoff, MoE graph & NPU kernels** | Merged [#47934](https://github.com/sgl-project/sglang/pull/47934) · Open [#53815](https://github.com/sgl-project/sglang/pull/53815), [#53838](https://github.com/sgl-project/sglang/pull/53838), [kernel #1077](https://github.com/sgl-project/sgl-kernel-npu/pull/1077) + 21 targeted SGLang / kernel patches | Fixed A3 unequal-ring C4 handoff; TopK recorder mask skip `-226 µs` (`320 → 160` tasks); HashTopK `-45 µs`; Triton allocator `13 → 3` cache entries (`37.54 → 7.37 s`) |

<sub>\* Collaborated or follow-up merged PRs incorporating my patches or integration work (details below).</sub>

<a id="eplb-work"></a>
<a id="upstream-work"></a>

## Expert parallel load balancing on Ascend

In an expert-parallel MoE, one overloaded rank can hold up the rest. Dynamic EPLB uses recent routing counts to decide where expert replicas should live, and only pays off when the reduction on slow ranks outweighs planning, weight migration, and routing-table switch costs.

**[EPLB study guide (34 articles)](https://akiyangdev.github.io/llm-inference-notes/articles/distributed/eplb-study-guide/)** · [GPU and NPU implementations](https://akiyangdev.github.io/llm-inference-notes/articles/distributed/sglang-eplb-gpu-npu-implementation/) · [How the storage PR evolved](https://akiyangdev.github.io/llm-inference-notes/articles/performance/eplb-pr49701-commit-evolution/) · [Dynamic interval tuning design](https://akiyangdev.github.io/llm-inference-notes/articles/performance/ascend-dynamic-eplb-interval-tuning-design/) · [Foreground wait in async EPLB](https://akiyangdev.github.io/llm-inference-notes/articles/performance/async-eplb-foreground-wait/)

### Merged in SGLang

- **Initial Ascend dynamic EPLB.** [#47574](https://github.com/sgl-project/sglang/pull/47574) added the first NPU support using valid sender routing statistics and address-preserving weight updates.
- **Isolate draft forwards from target statistics.** I reported the rolling-window contamination in [#48603](https://github.com/sgl-project/sglang/issues/48603) and opened the initial fix in [#47922](https://github.com/sgl-project/sglang/pull/47922) (closed); ch-wan's merged [#48751](https://github.com/sgl-project/sglang/pull/48751) incorporates the core fix.
- **In-place physical expert storage migration.** [#49701](https://github.com/sgl-project/sglang/pull/49701) moves complete physical blocks through writable byte views, retaining FRACTAL_NZ padding and captured-graph allocations, reusing compatible TP/HCCL groups, isolating draft warmup/capture, and covering FP4 NZ format 50 on Ascend 950PR.

### Adaptive update cadence, async migration, and replica selection

- **Dynamic rebalance interval controller · Open.** [#53290](https://github.com/sgl-project/sglang/pull/53290) adds `recommend` and `auto` interval policies over rolling routing windows, evaluating check/migration costs, routing overlap, and colocated/per-rank P95 guardrails (53 CPU/Gloo checks pass). On 8× Ascend 950DT DeepSeek-V4.1-Flash, switching a colocated worker from fixed `64 → 128` raised output throughput **569.6 → 661.7 tok/s** (check time `75.0 → 35.8 s`); in PD disaggregated serving (`663050a65`), `auto` trialed and retained `D128` over fixed `D64`, cutting check cost **28.15 → 13.09 ms/forward** and lifting median output throughput **+29.4%** (**217.65 → 281.66 tok/s**, P95 TTFT `2,743.76 → 1,648.05 ms`, P95 TPOT `32.12 → 31.56 ms`, P95 E2E `+4.9%`). [Design doc](https://akiyangdev.github.io/llm-inference-notes/articles/performance/ascend-dynamic-eplb-interval-tuning-design/)
- **Async HCCL P2P migration · Open.** [#50784](https://github.com/sgl-project/sglang/pull/50784) stages one layer at a time over a dedicated HCCL P2P group while serving continues on the current layout, then installs weights and routing rows in place once all ranks finish. Includes Ascend 910C migration and correctness checks; in an EP16 fixed-layout test, the worst forward step dropped from **11.48 to 3.79 ms** while step P95 rose from **0.61 to 2.71 ms**.
- **Per-batch replica selection (LPLB) · Draft.** [#50517](https://github.com/sgl-project/sglang/pull/50517) distributes tokens across existing expert replicas per batch while preserving logical top-k choices, refreshing preallocated solver buffers in place after EPLB updates for captured graphs. In an earlier matched long-decode P/D test, throughput fell **6.33%** and mean TPOT rose from **19.07 to 20.87 ms**.

[Choosing prefill and decode sampling windows and update intervals](https://akiyangdev.github.io/llm-inference-notes/articles/performance/eplb-prefill-decode-parameter-design/)

### Dynamic EPLB serving benchmark

<picture>
  <source media="(max-width: 600px)" srcset="assets/eplb-storage-mobile.svg" />
  <img src="assets/eplb-storage.svg" width="100%" alt="NZ and packed storage becomes writable expert-byte rows for the migration updater, retaining padding and the original model allocation." />
</picture>

**Measured EPLB OFF → ON:** output throughput **2,648.89 → 3,627.05 token/s (+36.93%)** and mean E2E **50.49 → 36.39 s** in the documented DeepSeek-V4-Flash W8A8 PD copying workload. Mean TPOT rose from **8.85 to 10.52 ms/token** alongside the larger observed decode batch.

<details>
<summary>🔬 Experiment setup, acceptance counters & latency</summary>

The paired run at `08865d168` used Ascend 910C: 16 physical cards / 32 chips across P+D, TP16/EP16/attention-DP16 per endpoint, DSpark gamma 5 / verify 6, 16,384 input and 1,024 output tokens, concurrency 128, prefix/index caches disabled, and matched actual KV limits.

Throughput counts received generated tokens in the common **[60, 360) s** window. Latencies use successful requests started inside that window.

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

<a id="deepseek-v41"></a>

## DeepSeek-V4.1 on Ascend 950 & 910C

### Merged backend, CANNBot-DSL operators & release fixes

- **SGLang backend.** [#47660](https://github.com/sgl-project/sglang/pull/47660) adds low-ratio KV compression, two-level indexing, mixed-quantization sparse attention, graph replay, and DSpark on Ascend A5. I contributed the migrated operator API integration and metadata validation; related upstream alignment is tracked in [draft #49005](https://github.com/sgl-project/sglang/pull/49005).
- **NPU CANNBot-DSL operators.** Worked with ClownBin on seven CANNBot-DSL compute and metadata APIs in [sgl-kernel-npu #964](https://github.com/sgl-project/sgl-kernel-npu/pull/964) (dispatch contracts, PyTorch references/tests, and a K-tail storage fix). My merged [#1012](https://github.com/sgl-project/sgl-kernel-npu/pull/1012) unified all seven public wrappers, registry keys, tests, and docs under explicit `_dsl` names.
- **Remove `int64 LeftShift` in Engram E8M0 scale decoding · Merged in Ascend/sglang, Open upstream.** [Ascend/sglang #1530](https://github.com/Ascend/sglang/pull/1530) (merged to `release/20261215`) and [SGLang #53702](https://github.com/sgl-project/sglang/pull/53702) (Open) replace `(exps << 23)` with `exponent * (1 << 23)` (bitwise-exact across all 256 byte values), eliminating an `int64 LeftShift` kernel that accounted for a median **4.58 ms per target-verify replay** on 8× Ascend 950DT (isolated helper dropped **2.415 → 0.055 ms** at `(3,840, 24, 8)` and **58.716 → 0.059 ms** at `(25,728, 24, 8)`). Delivered the **+3.70%** 128K hot-cache throughput gain below. [Write-up](https://akiyangdev.github.io/llm-inference-notes/articles/performance/engram-e8m0-int64-leftshift-ascend-950/)

### Ascend 950 serving optimizations & capture fixes

- **Fuse the Engram gate on Ascend 950 · Open.** [#53837](https://github.com/sgl-project/sglang/pull/53837) reuses the Triton gate for contiguous BF16 activations (4 HC copies, hidden 4096/5120, ≥256 rows) with FP32 reductions and bitwise-exact image-token residual pass-through. On Ascend 950DT (two calls/graph), replay dropped **389.42 → 153.12 µs** at 320×5120 and **538.24 → 153.50 µs** at 480×5120 (10/10 pairs faster), cutting device tasks **66 → 2** (`383.4 → 103.0 µs`).
- **Avoid MegaMoE for incompatible DSpark draft expert geometry · Open.** [#53715](https://github.com/sgl-project/sglang/pull/53715) and [Ascend/sglang #1535](https://github.com/Ascend/sglang/pull/1535) resolve draft phase modes before AscendOps dispatcher construction on Ascend 950 when draft expert count or top-k differs from the target (e.g., 128/top-3 vs. 384/top-6), falling back from `fused_op` to `alltoallv` (prefill) and MC2 `low_latency` (decode) to prevent `aclnnMegaMoe EZ0024`. Validated on 8× Ascend 950DT (`416399706cdc`): all 8 ranks captured both graphs and served **1,536/1,536** 128K requests at concurrency 256 (**13,258.43 tok/s** full-run, **14,263.63 tok/s** steady-state, mean TPOT 14.97 ms).
- **Cut graph-replay length & metadata overhead · Open.** [#53709](https://github.com/sgl-project/sglang/pull/53709) and [Ascend/sglang #1536](https://github.com/Ascend/sglang/pull/1536) skip blocking device-to-host `seq_lens_cpu_int` copies during mirrorless DSpark draft verify replays (**109.92 → 39.19 µs** at B=32, saving ~70 µs/call; 66/66 tests, 24/24 128K retrieval). [#53835](https://github.com/sgl-project/sglang/pull/53835) drops redundant `FloorDiv` + `Cast` for unused `seqused_cmp_kv` in Ascend 950 CANNBot-DSL compressed attention (**114 → 38** device tasks across 38 calls, `-86 µs/replay`, bitwise-exact BF16 across 24 eager/graph checks).

### Ascend 910C (A3) verify & extend optimizations

- **Restrict Engram INT8 hash lookups to owned columns · Open.** [#53963](https://github.com/sgl-project/sglang/pull/53963) and the generalized release backport [Ascend/sglang #1532](https://github.com/Ascend/sglang/pull/1532) gather and dequantize only the hash columns intersecting each TP rank's local shard (e.g., 1–3 of 24 columns) while keeping the full-width BF16 collective input (`#1532` covers TP2/4/8/16, DP, CP, and ReduceScatter across 360 bitwise checks; current-commit device re-validation pending). On an earlier Ascend 910C prototype, synthetic graph replay fell **3.742 → 0.316 ms** at 2,240 rows and 8-card W4A8 64K steady-state throughput rose **1,474.66 → 1,561.16 tok/s per card (+5.87%)** (steady TPOT `22.144 → 20.872 ms`).
- **Opt-in paged candidate rescoring (LI V2) for A3 verify & short extends · Draft.** [#53965](https://github.com/sgl-project/sglang/pull/53965), [Ascend/sglang #1537](https://github.com/Ascend/sglang/pull/1537) (fixed-shape target verify), and [#53977](https://github.com/sgl-project/sglang/pull/53977) (eager short extends with score-based native fallback) pack causally visible 8-token candidate blocks into pages for LightningIndexer V2. On 8× Ascend 910C W4A8 64K/1K hot-cache (`1fc4f5ac4959`), `#1537` delivered **+25.25% steady-state output per card** and cut steady mean TPOT **43.85 → 34.14 ms** (earlier graph probe: `10.437 → 1.120 ms` at 10×6, `26.048 → 2.644 ms` at 20×10). Kept opt-in and Draft while tie-cutoff behavior and greedy output variance are evaluated.

[Ascend 910C hot-prefix tuning guide](https://akiyangdev.github.io/llm-inference-notes/articles/performance/deepseek-v41-flash-ascend-910c-hot-prefix-tuning/)

### 128K hot-cache serving on eight Ascend A5 devices

On November 28, two follow-up runs of DeepSeek-V4.1-Flash with [#53702](https://github.com/sgl-project/sglang/pull/53702) / [Ascend #1530](https://github.com/Ascend/sglang/pull/1530) reached **29,553.51 output tok/s across the full runs**, up **3.70%** from the earlier 28,500.16 tok/s on the same workload. Each run served 6,144 requests at concurrency 768 (131,072 input, 1,024 output, 99.90% on-device prefix hits). All 12,288 requests succeeded, with mean **TTFT 3.42 s**, **TPOT 21.50 ms/token** (down from 22.53 ms), and **E2E 25.42 s** (down from 26.48 s).

**[128K launch configuration guide](https://akiyangdev.github.io/llm-inference-notes/articles/performance/deepseek-v41-flash-128k-launch-config/)** · [128K decode tuning report up to 28,500.16 tok/s](https://akiyangdev.github.io/llm-inference-notes/articles/performance/deepseek-v41-flash-128k-hot-decode-tuning/) · [Engram E8M0 `int64 LeftShift` analysis](https://akiyangdev.github.io/llm-inference-notes/articles/performance/engram-e8m0-int64-leftshift-ascend-950/)

<details>
<summary>📊 Per-run throughput and DSpark counters</summary>

- **Full-run throughput:** 29,033.89 and 30,092.06 tok/s. The combined figure divides total generated tokens by total elapsed wall time across both runs.
- **Combined steady-state throughput:** 30,398.04 tok/s. Mean acceptance length across the two formal runs was 4.0373 tokens/verify (colocated serving, DSpark gamma 4, verification width 5).
- **Measured strict draft acceptance:** 76.26% (593,055 accepted / 777,688 proposed across 194,422 verifies) in a separate 768-request diagnostic. Strict acceptance counters were unavailable in the formal throughput runs.

</details>

<a id="host-and-runtime"></a>
<a id="other-upstream"></a>

## Host-path performance, runtime & operator contributions

- **Merged · A3 prefill/decode C4 state handoff.** [SGLang #47934](https://github.com/sgl-project/sglang/pull/47934) fixes C4 compressor state transfer across unequal prefill and decode ring sizes (8 vs. 16 rows) via row-sized registration and peer-local addressing.
- **Open · Long-context RadixCache, API validation & detokenize hot path.** [#53862](https://github.com/sgl-project/sglang/pull/53862) compares zero-copy NumPy views with single-pass `argmax()` in `RadixKey.match_at()` for windows ≥ 8,192 tokens (avoiding 1.875 MiB of copies on a 128K match), cutting AArch64 128K single-edge `match_prefix()` from **258.68 → 146.40 µs** and `match_at()` from **176.20 → 73.37 µs**. [#53718](https://github.com/sgl-project/sglang/pull/53718) cuts 128K `/generate` validation **18.608 → 3.516 ms** (~5.3×), and [#53757](https://github.com/sgl-project/sglang/pull/53757) cuts 128K `/detokenize` **24.54 → 17.40 ms**.
- **Open · Prefix-only benchmark & warm-cache host memory reuse.** [#53726](https://github.com/sgl-project/sglang/pull/53726), [#53760](https://github.com/sgl-project/sglang/pull/53760), [#53761](https://github.com/sgl-project/sglang/pull/53761), and [#53762](https://github.com/sgl-project/sglang/pull/53762) eliminate redundant per-request token-ID and prompt-string copies across GSP, one-batch, and HiCache benchmarks—cutting 128 × 128K GSP reload private memory **648.44 → 5.11 MiB** (cache `61.9 MB → 490 KB`), one-batch 100% warmup lists **16.78 MB → 262 KB**, and HiCache 100% prefix lists **35.84 MB → 562 KB**.
- **Open · MoE ACL Graph task elimination.** [#53815](https://github.com/sgl-project/sglang/pull/53815) defers building `-1`-masked TopK recorder copies until an active gatherer is selected, cutting 40-call TopK replay on Ascend 950DT from **674.15 → 448.43 µs** at 320 rows (**-225.84 µs**, device tasks **320 → 160**) and **757.60 → 528.25 µs** at 480 rows. [#53838](https://github.com/sgl-project/sglang/pull/53838) removes duplicate HashTopK padding masking without Waterfill (**516.8 → 471.8 µs** across 12 calls, dropping 3 tasks/call).
- **Open · Deduplicate Ascend Triton allocator compilations.** [sgl-kernel-npu #1077](https://github.com/sgl-project/sgl-kernel-npu/pull/1077) keys `alloc_extend` on the number of 2,048-token loop blocks instead of raw batch bounds. Across 15 fixed-batch inputs on Ascend 910C, Triton cache entries dropped **13 → 3**, first compile + replay fell **37.54 → 7.37 s**, and ~2.13 s stream-wide compile stalls observed in EP16 replay disappeared.

<details>
<summary>⚡ RadixCache, API & long-context benchmark host-path optimizations (7 Open PRs)</summary>

| Area | Engineering change & measured impact | PR | Status |
| --- | --- | --- | --- |
| RadixCache lookup | Zero-copy NumPy view + single-pass `argmax()` in `RadixKey.match_at()` for windows ≥ 8K (AArch64 128K `match_prefix` `258.68 → 146.40 µs`, `match_at` `176.20 → 73.37 µs`) | [#53862](https://github.com/sgl-project/sglang/pull/53862) | Open |
| API contract decoder | Exact-`int` fast path for generated `TokenIds` / `Int64List` / `MatchedTokens` decoders (`18.608 → 3.516 ms` for 128K IDs on Linux aarch64) | [#53718](https://github.com/sgl-project/sglang/pull/53718) | Open |
| Detokenize API | Reuse Pydantic-validated token IDs without extra scan/copy (`24.54 → 17.40 ms` for 1 × 128K; `22.80 → 16.49 ms` for 8 × 16K) | [#53757](https://github.com/sgl-project/sglang/pull/53757) | Open |
| GSP token-ID dataset | Share group prefix token list when `question_len=0` (128 × 128K generate `138.21 → 10.75 MiB`, reload `648.44 → 5.11 MiB`, pickle `61.9 MB → 490 KB`) | [#53726](https://github.com/sgl-project/sglang/pull/53726) | Open |
| GSP text dataset | Reuse rendered first-turn text prompt & length per group (32 × 32K encode calls `32 → 1`, pickle `4.09 MB → 129 KB`; 512-row sampler `5.59 → 1.10 ms`) | [#53760](https://github.com/sgl-project/sglang/pull/53760) | Open |
| One-batch benchmark | Share fixed prompt IDs across generation and warmup batches (32 × 32K at 100% warmup `16.78 MB → 262 KB`) | [#53761](https://github.com/sgl-project/sglang/pull/53761) | Open |
| HiCache benchmark | Reuse full shared prefix list at `--pcts 100` and release temporary 99% warmup slice (64 × 70K lists `64 → 1`, `35.84 MB → 562 KB`) | [#53762](https://github.com/sgl-project/sglang/pull/53762) | Open |

</details>

<details>
<summary>📦 SGLang MoE, PD/gateway, memory, attention & quantization patches (14 PRs: 13 Open, 1 Draft)</summary>

| Area | Engineering change | PR | Status |
| --- | --- | --- | --- |
| MoE graph | Skip unused TopK recorder masks when recording is inactive (`674.15 → 448.43 µs`, `320 → 160` tasks) | [#53815](https://github.com/sgl-project/sglang/pull/53815) | Open |
| MoE graph | Avoid masking HashTopK padding twice without Waterfill (`516.8 → 471.8 µs`, `-3` tasks/call) | [#53838](https://github.com/sgl-project/sglang/pull/53838) | Open |
| Gateway lifecycle | Cancel pending prefill on early decode failures | [#49792](https://github.com/sgl-project/sglang/pull/49792) | Open |
| Benchmark timing | Record PD decode handoff time for non-streaming metrics | [#47772](https://github.com/sgl-project/sglang/pull/47772) | Open |
| Context memory | Bound DeepSeek-V4 RoPE tables by serving context | [#47721](https://github.com/sgl-project/sglang/pull/47721) | Draft |
| Memory cleanup | Release temporary DeepSeek-V4 RoPE tables | [#47718](https://github.com/sgl-project/sglang/pull/47718) | Open |
| Metadata reuse | Reuse CPU query lengths for prefill metadata | [#47663](https://github.com/sgl-project/sglang/pull/47663) | Open |
| MLA / KV cache | Preserve NZ cache data during CPU retraction | [#47659](https://github.com/sgl-project/sglang/pull/47659) | Open |
| Sparse KV | Preserve shared prefixes in physical host slots | [#47654](https://github.com/sgl-project/sglang/pull/47654) | Open |
| MLA attention | Slice MLA latent K after TP all-gather | [#47634](https://github.com/sgl-project/sglang/pull/47634) | Open |
| MoE | Honor SwiGLU clamp for BF16 and INT8 experts | [#47656](https://github.com/sgl-project/sglang/pull/47656) | Open |
| MoE routing | Honor simple TopK scoring and routing scale | [#47629](https://github.com/sgl-project/sglang/pull/47629) | Open |
| Quantization | Preserve AWQ weight dtype in linear fallback | [#47639](https://github.com/sgl-project/sglang/pull/47639) | Open |
| Quantization | Correct GPTQ linear zero-point offset sign | [#47637](https://github.com/sgl-project/sglang/pull/47637) | Open |

</details>

<details>
<summary>⚙️ NPU operator precision, tiling & graph replay in sgl-kernel-npu (9 Open PRs)</summary>

| Area | Engineering change | PR | Status |
| --- | --- | --- | --- |
| GDN numerics | Preserve Softplus accuracy in GDN gating and decode | [#933](https://github.com/sgl-project/sgl-kernel-npu/pull/933) | Open |
| GDN layout | Normalize strided GDN gating inputs | [#932](https://github.com/sgl-project/sgl-kernel-npu/pull/932) | Open |
| Sparse indexer | Exclude padded lanes from non-power-of-two decode TopK minimum | [#935](https://github.com/sgl-project/sgl-kernel-npu/pull/935) | Open |
| Indexer cache | Include sparse attributes in the indexer tiling cache key | [#926](https://github.com/sgl-project/sgl-kernel-npu/pull/926) | Open |
| RMSNorm | Compute weightless RMSNorm in float32 | [#934](https://github.com/sgl-project/sgl-kernel-npu/pull/934) | Open |
| Graph replay | Preserve matmul tiling configurations across graph replays | [#930](https://github.com/sgl-project/sgl-kernel-npu/pull/930) | Open |
| KV cache | Handle cache-location windows larger than 16 tokens | [#925](https://github.com/sgl-project/sgl-kernel-npu/pull/925) | Open |
| Sampling | Handle fully masked leading tiles in argmax probability | [#924](https://github.com/sgl-project/sgl-kernel-npu/pull/924) | Open |
| Compressor | Preserve arch22 accumulation order across batch sizes | [#922](https://github.com/sgl-project/sgl-kernel-npu/pull/922) | Open |

</details>

<a id="projects"></a>

## Projects & engineering notes

- **mini-DeepInfer** — A runnable 14-lesson teaching inference engine tracing DeepInfer's execution design (scheduling, continuous batching, chunked prefill, KV-slot reclamation, and speculative decoding), with CPU walkthroughs and Qwen3.5 (0.8B draft / 2B target) generation on Ascend 910C. [Repository](https://github.com/AkiYangDev/mini-deepinfer)
- **LLM Inference Notes** — My Chinese-language technical blog and engineering archive (**124 articles** and **9 runnable labs**), covering GPU/NPU architecture, collective communication, operator fusion, SGLang internals, a 34-article EPLB track, speculative decoding, and serving performance diagnostics. [Blog](https://akiyangdev.github.io/llm-inference-notes/) · [4-stage reading atlas](https://akiyangdev.github.io/llm-inference-notes/series/)

<p align="center"><b>Inference, kernels, and a well-reproduced bug. Let's talk 🐋</b></p>
