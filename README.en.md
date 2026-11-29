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

<img align="right" src="assets/whale-girl.png" width="92" alt="Community fan art of DeepSeek's whale girl" />

**DeepSeek inference & Ascend NPU engineering**

`SGLang` `sgl-kernel-npu` `DeepSeek` `Ascend 910C` `Ascend 950` `CANNBot-DSL` `Triton`

I work on **DeepSeek inference on Ascend 910C and Ascend 950**, contributing across SGLang and sgl-kernel-npu. My work spans the full serving path: MoE expert placement and weight migration, prefill/decode state handoff, NPU kernels and graph replay, long-context API/benchmark host bottlenecks, and end-to-end performance measurement.

<br clear="both" />

<a id="at-a-glance"></a>

### Engineering tracks at a glance

| Track | Key upstream PRs | Verified outcome / scope |
| --- | --- | --- |
| **Dynamic EPLB on Ascend** | Merged [#47574](https://github.com/sgl-project/sglang/pull/47574), [#49701](https://github.com/sgl-project/sglang/pull/49701), [#48751](https://github.com/sgl-project/sglang/pull/48751)\* · Open [#50784](https://github.com/sgl-project/sglang/pull/50784), [#53290](https://github.com/sgl-project/sglang/pull/53290) · Draft [#50517](https://github.com/sgl-project/sglang/pull/50517) | **+36.93%** output throughput (`2,648.89 → 3,627.05 tok/s`) & E2E `50.49 → 36.39 s` on 910C W8A8 PD; async HCCL worst step `11.48 → 3.79 ms` |
| **DeepSeek-V4.1 on Ascend 950** | Merged [#47660](https://github.com/sgl-project/sglang/pull/47660)\*, [kernel #964](https://github.com/sgl-project/sgl-kernel-npu/pull/964)\*, [kernel #1012](https://github.com/sgl-project/sgl-kernel-npu/pull/1012) · Open [#53702](https://github.com/sgl-project/sglang/pull/53702), [#53709](https://github.com/sgl-project/sglang/pull/53709), [#53715](https://github.com/sgl-project/sglang/pull/53715) | 7 CANNBot-DSL APIs integrated; **29,553.51 tok/s** on 8× A5 128K hot-cache (`+3.70%` via `#53702`); draft metadata refresh `-70 µs/call` via `#53709`; MegaMoE mismatch fallback verified on 8× A5 (`#53715`) |
| **API & benchmark host path** | Open [#53718](https://github.com/sgl-project/sglang/pull/53718), [#53757](https://github.com/sgl-project/sglang/pull/53757), [#53726](https://github.com/sgl-project/sglang/pull/53726), [#53760](https://github.com/sgl-project/sglang/pull/53760), [#53761](https://github.com/sgl-project/sglang/pull/53761), [#53762](https://github.com/sgl-project/sglang/pull/53762) | 128K `/generate` validation `18.61 → 3.52 ms` (~5.3×) & `/detokenize` `24.54 → 17.40 ms`; 128K prefix-only client reload `648.44 → 5.11 MiB` (~127× smaller) |
| **PD disaggregation & runtime** | Merged [#47934](https://github.com/sgl-project/sglang/pull/47934) · Open [#47937](https://github.com/sgl-project/sglang/pull/47937), [#47938](https://github.com/sgl-project/sglang/pull/47938), [#49792](https://github.com/sgl-project/sglang/pull/49792), [#47772](https://github.com/sgl-project/sglang/pull/47772) | Fixed A3 unequal-ring C4 handoff; early decode-failure prefill cancellation, PP/AMD state & handoff timing fixes |
| **NPU kernels, memory & numerics** | Open [kernel #1077](https://github.com/sgl-project/sgl-kernel-npu/pull/1077) + 25 targeted SGLang / kernel patches | Triton allocator cache entries `13 → 3` & cold compile+replay `37.54 → 7.37 s`; memory bounds, Softplus/RMSNorm precision & graph tiling fixes |

<sub>\* Collaborated or follow-up merged PRs incorporating my patches or integration work (details below).</sub>

<a id="eplb-work"></a>
<a id="upstream-work"></a>

## Expert parallel load balancing on Ascend

In an expert-parallel MoE, one overloaded rank can hold up the rest. Dynamic EPLB uses recent routing counts to decide where expert replicas should live, and only pays off when the reduction on slow ranks outweighs planning, weight migration, and routing-table switch costs.

**[EPLB study guide](https://akiyangdev.github.io/llm-inference-notes/articles/distributed/eplb-study-guide/)** · [GPU and NPU implementations](https://akiyangdev.github.io/llm-inference-notes/articles/distributed/sglang-eplb-gpu-npu-implementation/) · [How the storage PR evolved](https://akiyangdev.github.io/llm-inference-notes/articles/performance/eplb-pr49701-commit-evolution/) · [Foreground wait in async EPLB](https://akiyangdev.github.io/llm-inference-notes/articles/performance/async-eplb-foreground-wait/)

### Merged in SGLang

- **Initial Ascend dynamic EPLB.** [#47574](https://github.com/sgl-project/sglang/pull/47574) added the first NPU support using valid sender routing statistics and address-preserving weight updates.
- **Isolate draft forwards from target statistics.** I reported the rolling-window contamination in [#48603](https://github.com/sgl-project/sglang/issues/48603) and opened the initial fix in [#47922](https://github.com/sgl-project/sglang/pull/47922); ch-wan's merged [#48751](https://github.com/sgl-project/sglang/pull/48751) incorporates the core fix.
- **In-place physical expert storage migration.** [#49701](https://github.com/sgl-project/sglang/pull/49701) moves complete physical blocks through writable byte views, retaining FRACTAL_NZ padding and captured-graph allocations, reusing compatible TP/HCCL groups, isolating draft warmup/capture, and covering FP4 NZ format 50 on Ascend 950PR.

### Async migration, update cadence, and replica selection

- **Async HCCL P2P migration · Open.** [#50784](https://github.com/sgl-project/sglang/pull/50784) stages one layer at a time over a dedicated HCCL P2P group while serving continues on the current layout, then installs weights and routing rows in place once all ranks finish. Includes Ascend 910C migration and correctness checks; in an EP16 fixed-layout test, the worst forward step dropped from **11.48 to 3.79 ms** while step P95 rose from **0.61 to 2.71 ms**.
- **Dynamic rebalance interval · Open.** [#53290](https://github.com/sgl-project/sglang/pull/53290) recommends or auto-trials target-forward rebalance intervals from rolling routing counts (`recommend` / `auto`), accounting for check and migration cost. Colocated workers veto trials on prefill, decode, or mixed-batch P95 regressions; PD endpoints tune independently with role-specific defaults on supported Ascend 910C DeepSeek-V4-Flash configs. CPU and Gloo checks pass; end-to-end Ascend performance is still unmeasured.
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

## DeepSeek-V4.1 on Ascend 950

### Merged backend & CANNBot-DSL operators

- **SGLang backend.** [#47660](https://github.com/sgl-project/sglang/pull/47660) adds low-ratio KV compression, two-level indexing, mixed-quantization sparse attention, graph replay, and DSpark on Ascend A5. I contributed the migrated operator API integration and metadata validation; related upstream alignment is tracked in [draft #49005](https://github.com/sgl-project/sglang/pull/49005).
- **NPU CANNBot-DSL operators.** Worked with ClownBin on seven CANNBot-DSL compute and metadata APIs in [sgl-kernel-npu #964](https://github.com/sgl-project/sgl-kernel-npu/pull/964) (dispatch contracts, PyTorch references/tests, and a K-tail storage fix). My merged [#1012](https://github.com/sgl-project/sgl-kernel-npu/pull/1012) unified all seven public wrappers, registry keys, tests, and docs under explicit `_dsl` names.

### Serving optimizations & capture fixes

- **Remove `int64 LeftShift` in Engram E8M0 scale decoding · Open.** [#53702](https://github.com/sgl-project/sglang/pull/53702) replaces `(exps << 23)` with `exponent * (1 << 23)` (bitwise-exact across all 256 byte values), eliminating an `int64 LeftShift` kernel that accounted for a median **4.58 ms per target-verify replay** on 8× Ascend 950DT (isolated helper dropped **2.415 → 0.055 ms** at `(3,840, 24, 8)` and **58.716 → 0.059 ms** at `(25,728, 24, 8)`). Delivered the **+3.70%** 128K hot-cache throughput gain below. [Write-up](https://akiyangdev.github.io/llm-inference-notes/articles/performance/engram-e8m0-int64-leftshift-ascend-950/)
- **Skip unused CPU length copy during DSpark draft verify replay · Open.** [#53709](https://github.com/sgl-project/sglang/pull/53709) skips the blocking device-to-host `seq_lens_cpu_int` copy on mirrorless Ascend 950 draft verify replays when the attention backend reads lengths on device. On one Ascend 950DT, draft metadata refresh fell **109.92 → 39.19 µs** at B=32 (**-70.7 µs/call**) and **108.61 → 39.57 µs** at B=96 (**-69.0 µs/call**); 66/66 Ascend DeepSeek-V4 tests pass, and an 8× A5 128K serving check passed 24/24 exact retrieval and 53/64 GSM8K (`13,165.17 → 13,347.15 tok/s`, with acceptance length varying `4.11 → 4.29`).
- **Avoid MegaMoE for incompatible DSpark draft expert geometry · Open.** [#53715](https://github.com/sgl-project/sglang/pull/53715) resolves draft phase modes before AscendOps dispatcher construction on Ascend 950 when draft expert count or top-k differs from the target (e.g., 128/top-3 vs. 384/top-6), falling back from `fused_op` to `alltoallv` (prefill) and MC2 `low_latency` (decode) so graph capture avoids `aclnnMegaMoe EZ0024`. Validated on 8× Ascend 950DT (`416399706cdc`): all 8 ranks captured both target and draft verify graphs and served **1,536/1,536** 128K requests at concurrency 256 (**13,258.43 tok/s** full-run, **14,263.63 tok/s** steady-state, mean TPOT 14.97 ms).

### 128K hot-cache serving on eight Ascend A5 devices

On November 28, two follow-up runs of DeepSeek-V4.1-Flash with [#53702](https://github.com/sgl-project/sglang/pull/53702) reached **29,553.51 output tok/s across the full runs**, up **3.70%** from the earlier 28,500.16 tok/s on the same workload. Each run served 6,144 requests at concurrency 768 (131,072 input, 1,024 output, 99.90% on-device prefix hits). All 12,288 requests succeeded, with mean **TTFT 3.42 s**, **TPOT 21.50 ms/token** (down from 22.53 ms), and **E2E 25.42 s** (down from 26.48 s).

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
- **Open · Long-context API validation & detokenize hot path.** [#53718](https://github.com/sgl-project/sglang/pull/53718) emits an exact-`int` fast path in generated Python `int64`-list decoders while preserving strict bool/subclass rejection, cutting 128K `/generate` validation from **18.608 → 3.516 ms** on Linux aarch64 (~5.3×, saving ~15.1 ms before scheduling). [#53757](https://github.com/sgl-project/sglang/pull/53757) removes redundant type-check and list-copy passes after Pydantic validation, cutting 128K `/detokenize` from **24.54 → 17.40 ms**.
- **Open · Prefix-only benchmark & warm-cache host memory reuse.** [#53726](https://github.com/sgl-project/sglang/pull/53726), [#53760](https://github.com/sgl-project/sglang/pull/53760), [#53761](https://github.com/sgl-project/sglang/pull/53761), and [#53762](https://github.com/sgl-project/sglang/pull/53762) eliminate redundant per-request token-ID and prompt-string copies across the GSP, one-batch, and HiCache benchmarks—cutting 128 × 128K GSP reload private memory **648.44 → 5.11 MiB** (cache `61.9 MB → 490 KB`), one-batch 100% warmup lists **16.78 MB → 262 KB**, and HiCache 100% prefix lists **35.84 MB → 562 KB**.
- **Open · Deduplicate Ascend Triton allocator compilations.** [sgl-kernel-npu #1077](https://github.com/sgl-project/sgl-kernel-npu/pull/1077) keys `alloc_extend` on the number of 2,048-token loop blocks instead of raw batch bounds. Across 15 fixed-batch inputs on Ascend 910C, Triton cache entries dropped **13 → 3**, first compile + replay fell **37.54 → 7.37 s**, and ~2.13 s stream-wide compile stalls observed in EP16 replay disappeared.

<details>
<summary>⚡ API entrypoint & long-context benchmark host-path optimizations (6 Open PRs)</summary>

| Area | Engineering change & measured impact | PR | Status |
| --- | --- | --- | --- |
| API contract decoder | Exact-`int` fast path for generated `TokenIds` / `Int64List` / `MatchedTokens` decoders (`18.608 → 3.516 ms` for 128K IDs on Linux aarch64) | [#53718](https://github.com/sgl-project/sglang/pull/53718) | Open |
| Detokenize API | Reuse Pydantic-validated token IDs without extra scan/copy (`24.54 → 17.40 ms` for 1 × 128K; `22.80 → 16.49 ms` for 8 × 16K) | [#53757](https://github.com/sgl-project/sglang/pull/53757) | Open |
| GSP token-ID dataset | Share group prefix token list when `question_len=0` (128 × 128K generate `138.21 → 10.75 MiB`, reload `648.44 → 5.11 MiB`, pickle `61.9 MB → 490 KB`) | [#53726](https://github.com/sgl-project/sglang/pull/53726) | Open |
| GSP text dataset | Reuse rendered first-turn text prompt & length per group (32 × 32K encode calls `32 → 1`, pickle `4.09 MB → 129 KB`; 512-row sampler `5.59 → 1.10 ms`) | [#53760](https://github.com/sgl-project/sglang/pull/53760) | Open |
| One-batch benchmark | Share fixed prompt IDs across generation and warmup batches (32 × 32K at 100% warmup `16.78 MB → 262 KB`) | [#53761](https://github.com/sgl-project/sglang/pull/53761) | Open |
| HiCache benchmark | Reuse full shared prefix list at `--pcts 100` and release temporary 99% warmup slice (64 × 70K lists `64 → 1`, `35.84 MB → 562 KB`) | [#53762](https://github.com/sgl-project/sglang/pull/53762) | Open |

</details>

<details>
<summary>🔀 PD disaggregation, gateway lifecycle & benchmark timing (4 Open PRs)</summary>

| Area | Engineering change | PR | Status |
| --- | --- | --- | --- |
| PD state (NPU) | Preserve empty PD state components across PP stages | [#47937](https://github.com/sgl-project/sglang/pull/47937) | Open |
| PD state (AMD) | Transfer unified C4 state by request-local rows | [#47938](https://github.com/sgl-project/sglang/pull/47938) | Open |
| Gateway lifecycle | Cancel pending prefill on early decode failures | [#49792](https://github.com/sgl-project/sglang/pull/49792) | Open |
| Benchmark timing | Record PD decode handoff time for non-streaming metrics | [#47772](https://github.com/sgl-project/sglang/pull/47772) | Open |

</details>

<details>
<summary>📦 SGLang memory bounds, attention, MoE & quantization patches (15 PRs: 12 Open, 3 Draft)</summary>

| Area | Engineering change | PR | Status |
| --- | --- | --- | --- |
| Decode memory | Bound DeepSeek-V4 SWA storage by request slots | [#47740](https://github.com/sgl-project/sglang/pull/47740) | Draft |
| Context memory | Bound DeepSeek-V4 RoPE tables by serving context | [#47721](https://github.com/sgl-project/sglang/pull/47721) | Draft |
| Prefill memory | Bound DeepSeek-V4 prefill query intermediates | [#47720](https://github.com/sgl-project/sglang/pull/47720) | Draft |
| Memory cleanup | Release temporary DeepSeek-V4 RoPE tables | [#47718](https://github.com/sgl-project/sglang/pull/47718) | Open |
| Indexer memory | Avoid unused packed indexer cache allocation | [#47647](https://github.com/sgl-project/sglang/pull/47647) | Open |
| Metadata reuse | Reuse verify sequence lengths in DeepSeek-V4 | [#47713](https://github.com/sgl-project/sglang/pull/47713) | Open |
| Metadata reuse | Generate compression positions with stepped `arange` | [#47665](https://github.com/sgl-project/sglang/pull/47665) | Open |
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
<summary>⚙️ NPU operator precision, tiling & graph replay in sgl-kernel-npu (10 Open PRs)</summary>

| Area | Engineering change | PR | Status |
| --- | --- | --- | --- |
| GDN numerics | Preserve Softplus accuracy in GDN gating and decode | [#933](https://github.com/sgl-project/sgl-kernel-npu/pull/933) | Open |
| GDN layout | Normalize strided GDN gating inputs | [#932](https://github.com/sgl-project/sgl-kernel-npu/pull/932) | Open |
| Sparse indexer | Exclude padded lanes from non-power-of-two decode TopK minimum | [#935](https://github.com/sgl-project/sgl-kernel-npu/pull/935) | Open |
| Indexer cache | Include sparse attributes in the indexer tiling cache key | [#926](https://github.com/sgl-project/sgl-kernel-npu/pull/926) | Open |
| RMSNorm | Include dtypes in legacy add RMSNorm cache key | [#936](https://github.com/sgl-project/sgl-kernel-npu/pull/936) | Open |
| RMSNorm | Compute weightless RMSNorm in float32 | [#934](https://github.com/sgl-project/sgl-kernel-npu/pull/934) | Open |
| Graph replay | Preserve matmul tiling configurations across graph replays | [#930](https://github.com/sgl-project/sgl-kernel-npu/pull/930) | Open |
| KV cache | Handle cache-location windows larger than 16 tokens | [#925](https://github.com/sgl-project/sgl-kernel-npu/pull/925) | Open |
| Sampling | Handle fully masked leading tiles in argmax probability | [#924](https://github.com/sgl-project/sgl-kernel-npu/pull/924) | Open |
| Compressor | Preserve arch22 accumulation order across batch sizes | [#922](https://github.com/sgl-project/sgl-kernel-npu/pull/922) | Open |

</details>

<a id="projects"></a>

## Projects & engineering notes

- **mini-DeepInfer** — A runnable 14-lesson teaching inference engine tracing DeepInfer's execution design (scheduling, continuous batching, chunked prefill, KV-slot reclamation, and speculative decoding), with CPU walkthroughs and Qwen3.5 (0.8B draft / 2B target) generation on Ascend 910C. [Repository](https://github.com/AkiYangDev/mini-deepinfer)
- **LLM Inference Notes** — My Chinese-language technical blog and engineering archive covering SGLang internals, Ascend deployment, EPLB, speculative decoding, and serving performance analysis, with source references and runnable labs. [Blog](https://akiyangdev.github.io/llm-inference-notes/)

<p align="center"><b>Inference, kernels, and a well-reproduced bug. Let's talk 🐋</b></p>
