<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/hello-dark.svg" />
    <img src="assets/hello.svg" width="100%" alt="Hi, I'm Aki — Full-stack LLM inference systems, distributed MoE serving, and custom kernels." />
  </picture>
</p>

<p align="center">
  <b>English</b> &nbsp;·&nbsp; <a href="README.zh-CN.md">简体中文</a>
</p>

<p align="center">
  <a href="#user-content-stack-map">Architecture</a> &nbsp;·&nbsp;
  <a href="#user-content-decode-work">Decode &amp; DSpark</a> &nbsp;·&nbsp;
  <a href="#user-content-prefill-work">Prefill &amp; Telemetry</a> &nbsp;·&nbsp;
  <a href="#user-content-npu-kernels">NPU Kernels</a> &nbsp;·&nbsp;
  <a href="#user-content-eplb-work">Dynamic EPLB</a> &nbsp;·&nbsp;
  <a href="#user-content-projects">Projects &amp; Writing</a> &nbsp;·&nbsp;
  <a href="#user-content-host-and-runtime">Archive</a>
</p>

I am an **LLM inference systems engineer** contributing across `sgl-project/sglang`, `Ascend/sglang`, `deepseek-ai/FlashMLA`, `DeepGEMM-Ascend`, and `sgl-kernel-npu`. My engineering work spans the entire serving stack — from long-context RadixCache hot paths, PD disaggregation, and 128-card supernode topology sizing, down through dynamic MoE expert load balancing (EPLB), speculative decoding (DSpark), full ACLGraph replay, and custom Ascend C / TileLang / CANNBot-DSL device kernels — currently focused on large-scale DeepSeek serving on Ascend NPUs.

<a id="at-a-glance"></a>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/metrics-en-dark.svg" />
    <img src="assets/metrics-en-light.svg" width="100%" alt="Headline verified metrics: 28,949 tok/s/NPU 8x 950DT 16K Prefill, 15.74 ms/step 8x 950DT 128K Decode (1,834-1,890 tok/s), 0/4,096 QLI TopK drift fixed, and +36.93% Dynamic EPLB throughput." />
  </picture>
</p>

<a id="stack-map"></a>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/stack-map-en-dark.svg" />
    <img src="assets/stack-map-en-light.svg" width="100%" alt="Full-stack LLM inference systems map across Serving & Topology, Execution & Graph Fusion, Distributed MoE & EPLB, and Custom Device Kernels." />
  </picture>
</p>

<a id="deepseek-v41"></a>

## Prefill, Decode & supernode performance engineering

Trace-driven SGLang optimization benchmarked head-to-head against DeepInfer and vLLM-Ascend across 8× Ascend 950DT (CANN 9.3), 4-node EP32 / 8-node EP64 clusters, and Ascend 910C. Every performance PR ships with reproducible A/B launchers, bitwise or token-ID regression gates, and downloadable Perfetto / MindStudio traces.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/bench-950dt-en-dark.svg" />
  <img src="assets/bench-950dt-en-light.svg" width="100%" alt="Left: 8x 950DT 128K Prefill scaling to 28,949 tok/s/NPU at 16K, 28,905 at 32K, and 28,544 at 4K tail (#138 Merged). Right: Verified Decode and Metadata kernel speedups — C1/C2 Prep 13.7x, Verify Lengths 9.9x, Draft WoA 8.6x, Engram Gate 7.1x, and Main KV Fusion 4.9x." />
</picture>

<table>
  <tr>
    <td width="33%" valign="top">
      <b><a href="https://github.com/AkiYangDev/sglang/issues/7">Decode Gap vs. vLLM-Ascend (#7)</a></b><br />
      <sub>4-node EP32 BS=8 / 64 · 128K trace audit</sub>
      <p>Decomposes SGLang's <b>14.253 ms</b> clean step (99.4% device busy, 1,421 kernels) against vLLM-Ascend <code>d5b83dd</code> (<code>10.727 ms</code> EP64): separates <code>1.33 ms</code> EP32 weight/sim offset from the true <code>~2.20 ms</code> kernel gap, pinpoints <code>~1.7 ms</code> 32-card cross-node jitter, and ranks the top P0 fusion levers.</p>
    </td>
    <td width="33%" valign="top">
      <b><a href="https://github.com/AkiYangDev/sglang/issues/8">Prefill Scaling vs. DeepInfer (#8)</a></b><br />
      <sub>8× 950DT 128K · 2,519 DCMI V2 samples</sub>
      <p>Kernel-by-kernel roadmap scaling 16K Prefill from <code>3,205 → 28,949</code> and 32K from <code>OOM → 28,905 tok/s/NPU</code> (4K tail <code>28,544</code>), plus 2,519 DCMI V2 power/clock samples proving late-layer MegaMoE slowdown (<code>r = -0.93</code>) is <code>SW_EDP</code> current throttling at ~950 W / 62°C.</p>
    </td>
    <td width="33%" valign="top">
      <b><a href="https://github.com/AkiYangDev/sglang/issues/9">128-Card Supernode: EP64 vs. EP128 (#9)</a></b><br />
      <sub><code>950DT-PC16 UBL128</code> · HBM &amp; UB trade-off</sub>
      <p>Synthesizes DeepInfer Pareto curves, per-rank HBM budgeting (<code>~90–100 GiB</code> KV headroom left at EP64 on 144 GB HBM), MegaMoE compute ceilings near BS=64, Draft AllToAll fan-out, and UB fault domains to recommend contiguous half-plane <b>2×EP64</b> over <b>1×EP128</b>.</p>
    </td>
  </tr>
</table>

<a id="decode-work"></a>

### Decode, DSpark & full-graph fusion (8× 950DT & EP32 / EP64)

Systematically eliminating eager tail bubbles, per-layer SWA KV copies, redundant quantization/RoPE launches, and metadata launch storms across 40 Target layers + 3 DSpark Draft layers.

| Workstream | Mechanism &amp; measured impact | PR &amp; status |
| --- | --- | --- |
| **DSpark 528B SWA &amp; Draft fusion core** | BF16 transpose-BMM `wo_a` (**8.6×**, `1,943 → 225 µs` at B=192), single-launch Triton verify input prep (**2.35×**, `81.3 → 34.6 µs`), 5-boundary MegaMHC, 528B FlashMLA SWA (E2E P50 **-38%**, steady **+10.59%**), and Draft FFN→MegaMoE fusion (`-0.15 ms/step`, zero extra `DynamicMxQuant`); joint 8× 950DT 128K Decode **+14.55%** (`685.3 → 785.0 tok/s/NPU`, step `-6.53%`) | [randgun #142](https://github.com/randgun/sglang/pull/142), [#143](https://github.com/randgun/sglang/pull/143), [#148](https://github.com/randgun/sglang/pull/148), [#149](https://github.com/randgun/sglang/pull/149), [#155](https://github.com/randgun/sglang/pull/155)<br><sub>Merged</sub> |
| **528B Draft KV commit &amp; static-Verify metadata** | Shared 3-layer Draft commit RoPE &amp; direct SWA read slots (`76.4 → 26.5 µs`, 5-arm combined stack down to **16.53 ms / 1,723 tok/s/NPU**, opt-in byte-exact test); single-kernel C1/C2 Verify compression-row prep (**13.7×** BS8 `57.19 → 4.17 µs`, **6.1×** BS64, 65/65 exact), paged index-length skip (**3.8×** BS8 `10.90 → 2.86 µs`), direct C1 page-table write, and multi-block BS128/256 parallel prep (**4.0×–12.2×**, 77/77 exact) | [randgun #167](https://github.com/randgun/sglang/pull/167), [#172](https://github.com/randgun/sglang/pull/172), [sglang1 #4](https://github.com/BourneSun0527/sglang1/pull/4), [#7](https://github.com/BourneSun0527/sglang1/pull/7)<br><sub>Merged</sub> |
| **Verify metadata side-stream overlap** | Launches a dedicated NPU side stream before model prelude to overlap **173 serialized metadata tasks** (`380.6–403.3 µs`) with embedding/RoPE and share Indexer lengths across layers; 8× 950DT 128K step **-5.88% to -6.95%** (`-1.2–1.4 ms/step`, `+4.53%–8.04%` throughput; 0 stall on 4-node EP32) | [randgun #153](https://github.com/randgun/sglang/pull/153)<br><sub>Merged</sub> |
| **Unified Decode, DSA dual-stream &amp; static ring commit** | Splits DSA projections for dual-stream Norm/RoPE overlap (**23/24** overlaps with GEMM), fuses Target Sinkhorn/post-ops &amp; Draft entry `HcPre → RmsNorm` (**2.9×**, `82.53 → 28.90 µs`, 0 extra `DynamicMxQuant` across 9/9 Gate→MoE windows), and folds 528B static-Verify SWA commit glue (`-11` tasks/step); 8× 950DT 128K stack reaches **15.74 ms/step** (**1,833.90 tok/s/NPU**, peak **15,116.34 tok/s** across 8 cards) | [randgun #156](https://github.com/randgun/sglang/pull/156), [sglang1 #1](https://github.com/BourneSun0527/sglang1/pull/1)<br><sub>Open</sub> |
| **TileLang Main KV (`Norm+RoPE+FP4`) &amp; Indexer `QW`** | Single-kernel C1/C2 Main KV store preserving CANN 9.3 reduction order (**4.9×**, `108.1 → 22.2 µs/step`, 4,114 rows exact across rotary widths 64/128); strided TileLang Index-Q RoPE + MXFP4 + W scaling (`4.53 µs/call`, 212,064 rows byte-exact; 8× 950DT step `-3.64%`, throughput **+6.53%**) | [randgun #164](https://github.com/randgun/sglang/pull/164), [#166](https://github.com/randgun/sglang/pull/166)<br><sub>Open</sub> |
| **Persistent SWA ring, Engram gate &amp; layer reuse** | Direct persistent SWA ring eliminates **160 KV copies/step** (`-587.85 µs` across 40 Target layers, bitwise-exact); unified Decode Engram gate cuts 2L gate **7.1×** (`216.3 → 30.3 µs`, `34 → 5` kernels/layer); Target int32 index &amp; Draft RoPE reuse cuts step `-2.42%` (`+4.15%` tok/s/NPU) | [randgun #165](https://github.com/randgun/sglang/pull/165), [#171](https://github.com/randgun/sglang/pull/171), [#169](https://github.com/randgun/sglang/pull/169)<br><sub>Open</sub> |
| **DeepGEMM POD/URMA, 28-AIC MTE &amp; MegaGate fusion** | Integrates POD/URMA Combine (EP32/EP64 V0/V5 buckets, 384/416 slots), 28-AIC MTE dispatch (20/28 AIC), low-latency `kInterleaveNZ` FP4 MegaMoE pinning (`sglang1 #2`), FlashMLA Verify window + C1/C2 TopK length fusion (**9.9×** BS64 `17.27 → 1.75 µs`, 60/60 exact, `#8`), and round-robin routing inside `MegaGate` (simulator `43 → 0`, `460.4 → 227.6 µs`, `#12`) | [sglang1 #2](https://github.com/BourneSun0527/sglang1/pull/2) <sub>Open</sub><br>[randgun #189](https://github.com/randgun/sglang/pull/189), [sglang1 #14](https://github.com/BourneSun0527/sglang1/pull/14), [#8](https://github.com/BourneSun0527/sglang1/pull/8), [#12](https://github.com/BourneSun0527/sglang1/pull/12) <sub>Draft</sub> |
| **8-host EP64 topology, failure sync &amp; TP32 Engram** | Parameterizes offline Decode launcher for 8-host EP64 (avoiding invalid 416/64 expert splits), adds atomic cross-node failure propagation &amp; delayed DP63 profiler sync, and extends fixed-slot split-column Engram AllToAll to multi-node TP32 Decode | [randgun #178](https://github.com/randgun/sglang/pull/178), [#179](https://github.com/randgun/sglang/pull/179) <sub>Open</sub><br>[#152](https://github.com/randgun/sglang/pull/152) <sub>Draft</sub> |

<a id="prefill-work"></a>

### Prefill scaling, hardware telemetry & Ascend release landings

| Workstream | Mechanism &amp; measured impact | PR &amp; status |
| --- | --- | --- |
| **16K / 32K peak Prefill stack** | 16K MegaMoE physical staging, deferred NPU event fence, mHC FP32 workspace reuse &amp; YOCO tail graphs lift 8× 950DT 16K **`3,205 → 28,949`** (99.4% busy), 32K **`OOM → 28,905 tok/s/NPU`**, and 4K tail to **`28,544`**; paired with 2,519 DCMI V2 telemetry samples isolating `SW_EDP` throttling | [randgun #138](https://github.com/randgun/sglang/pull/138), [#128](https://github.com/randgun/sglang/pull/128)<br><sub>Merged</sub> |
| **DeepGEMM MegaMoE &amp; shared expert** | Fused Prefill DeepGEMM MegaMoE (**+21.8%** over AllGather) and fused local MXFP8 shared-expert FFN (**+2.84%** Prefill, **+6.54–7.87%** Decode, 80/80 bitwise logits) | [randgun #41](https://github.com/randgun/sglang/pull/41), [#57](https://github.com/randgun/sglang/pull/57)<br><sub>Merged</sub> |
| **Direct Engram AllToAll &amp; CPU affinity** | Direct column-shard Engram exchange lifts 128K/4K Prefill **+4.89%** (`-236 MiB` peak, bitwise-exact); per-device 12-core affinity stabilizes steady prefill across all 8 ranks | [randgun #55](https://github.com/randgun/sglang/pull/55), [#125](https://github.com/randgun/sglang/pull/125), [#80](https://github.com/randgun/sglang/pull/80)<br><sub>Merged</sub> |
| **Ascend/sglang release landings** | Eliminated Engram `LeftShift` int64 bottleneck to push 8× A5 128K serving to **29,553.51 tok/s (+3.70%)**, isolated DSpark phase config to fix `EZ0024` crash, and landed 910C hot-prefix optimizations | [Ascend #1530](https://github.com/Ascend/sglang/pull/1530), [#1535](https://github.com/Ascend/sglang/pull/1535), [#1543](https://github.com/Ascend/sglang/pull/1543)<br><sub>Merged</sub> |

<a id="npu-kernels"></a>

## Ascend NPU kernels & upstream operator engineering

Device-side Ascend C, FlashMLA, DeepGEMM-Ascend, CANNBot-DSL, and Triton kernel development focused on deterministic numerics, hardware-aware tiling, fused routing/combine ABIs, and graph-capture compilation hygiene.

| Operator / repository | Mechanism &amp; measured impact | PR &amp; status |
| --- | --- | --- |
| **`deepseek-ai/FlashMLA` FP8 scale transpose** | Parallelizes FP8 output-scale transpose in Ascend fused sparse decode for 64-head small batches fitting in one wave; 950DT 128K 3-layer attention replay **`21.47 → 20.93 µs/call`** | [FlashMLA #262](https://github.com/deepseek-ai/FlashMLA/pull/262)<br><sub>Open</sub> |
| **DeepGEMM-Ascend MegaMoE, 28-AIC &amp; `MegaMHC + MegaGate`** | Optional `shared_input=(x, sf)` ABI (`#50`), row-group Prefill Linear2 release (`#51`, **-4.14%** mixed rank sizes, 8/8 bitwise BF16), plus SGLang Decode shared-expert Combine, 20/28-AIC MTE (6/6 exact) &amp; single-launch 24-AIC `MegaMHC + MegaGate` (`18.19 → 16.86 µs`, **-7.3%** at 32-row Verify, `#37`) | [DeepGEMM #50](https://github.com/deepseek-ai/DeepGEMM-Ascend/pull/50), [#51](https://github.com/deepseek-ai/DeepGEMM-Ascend/pull/51)<br>[DeepGEMM-pub #37](https://github.com/baimangmang3/DeepGEMM-Ascend-public/pull/37)<br><sub>Draft</sub> |
| **QLI DMA TopK determinism** | Replaced scalar GM seed reads with one aligned 32-byte MTE2 DMA into UB, eliminating tie drift **995 → 0** &amp; **1,058 → 0** rows (~0.3% cost) and unlocking **768/768** exact first tokens &amp; **256/256** bitwise FP32 logits | [kernel #1146](https://github.com/sgl-project/sgl-kernel-npu/pull/1146)<br><sub>Open</sub> |
| **Large-tile greedy Markov sampling** | Switches greedy 129,280-vocab DSpark sampling to 4,096-element tiles (per-row partials **127 → 32**), cutting ACLGraph latency **BS8 `26.65 → 19.86 µs` (-25.5%)** &amp; **BS256 `581.04 → 329.55 µs` (1.76×)** with exact token-ID match and prebuilt 950DT wheel | [kernel #1181](https://github.com/sgl-project/sgl-kernel-npu/pull/1181)<br><sub>Draft</sub> |
| **CANNBot-DSL DSv4.1 operators** | Co-built 7 compute &amp; metadata APIs ([kernel #964](https://github.com/sgl-project/sgl-kernel-npu/pull/964)\*, [SGLang #47660](https://github.com/sgl-project/sglang/pull/47660)\*) and unified all public wrappers &amp; registry keys under `_dsl` | [kernel #1012](https://github.com/sgl-project/sgl-kernel-npu/pull/1012)<br><sub>Merged</sub> |
| **Triton allocator cache dedup** | Keys `alloc_extend` on 2,048-token loop blocks: cache entries **13 → 3**, cold compile + replay **37.54 → 7.37 s**, eliminating ~2.13 s EP16 stalls | [kernel #1077](https://github.com/sgl-project/sgl-kernel-npu/pull/1077)<br><sub>Open</sub> |

<a id="eplb-work"></a>
<a id="upstream-work"></a>

## Dynamic EPLB on Ascend

In expert-parallel MoE, dynamic load balancing only pays off when gains on overloaded ranks exceed planning, weight migration, and routing-switch overhead — while keeping ACLGraph-captured device pointers valid across rebalances.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/eplb-storage-dark.svg" />
  <img src="assets/eplb-storage.svg" width="100%" alt="NZ and packed storage becomes writable expert-byte rows for the migration updater, retaining padding, model allocations, and arch22 MegaMoE descriptors." />
</picture>

| Workstream | Mechanism &amp; measured impact | PR &amp; status |
| --- | --- | --- |
| **In-place NZ migration &amp; draft isolation** | Writable byte-view migration preserving FRACTAL_NZ padding, graph addresses &amp; FP4 format 50, paired with speculative draft-stats isolation; **+36.93%** 910C W8A8 PD throughput (`2,648.89 → 3,627.05 tok/s`, E2E `50.49 → 36.39 s`, 3,072/3,072 identical texts) | [#47574](https://github.com/sgl-project/sglang/pull/47574), [#48751](https://github.com/sgl-project/sglang/pull/48751)\*, [#49701](https://github.com/sgl-project/sglang/pull/49701)<br><sub>Merged</sub> |
| **Arch22 MegaMoE + EPLB shared weights** | Backs W13/W2 with one batched NZ allocation &amp; per-expert 2D views across 910C EP16 HCCL rebalances (zero double allocation or pointer shift) | [Ascend #1546](https://github.com/Ascend/sglang/pull/1546)<br><sub>Merged</sub> |
| **Adaptive rebalance interval controller** | Rolling-window `recommend`/`auto` policies with P95 guardrails; 8× A5 PD `auto` D128 lifts median throughput **+29.4%** (`217.65 → 281.66 tok/s`, check `28.15 → 13.09 ms`) | [#53290](https://github.com/sgl-project/sglang/pull/53290)<br><sub>Open</sub> |
| **Async HCCL P2P migration** | Stages weights layer-by-layer over a dedicated P2P group; EP16 worst forward step **11.48 → 3.79 ms** (step P95 `0.61 → 2.71 ms`) | [#50784](https://github.com/sgl-project/sglang/pull/50784)<br><sub>Open</sub> |
| **Per-batch replica selection (LPLB)** | Refreshes preallocated solver buffers in place for graphs (earlier long-decode P/D test: `-6.33%` throughput, TPOT `19.07 → 20.87 ms`) | [#50517](https://github.com/sgl-project/sglang/pull/50517)<br><sub>Draft</sub> |

<details>
<summary>Ascend 910C W8A8 PD benchmark setup &amp; full 8-row reproducibility table (+36.93%)</summary>

Paired run at `08865d168`: Ascend 910C, 16 cards / 32 chips (P+D), TP16/EP16/DP16 per endpoint, DSpark gamma 5 / verify 6, 16,384 input / 1,024 output, concurrency 128, matched KV limits, common **[60, 360) s** window. All **3,072 / 3,072** paired generated texts match identically.

| Metric | EPLB OFF | EPLB ON | Change |
| --- | ---: | ---: | ---: |
| Output throughput (token/s) | 2,648.89 | **3,627.05** | **+36.93%** |
| Mean TTFT (s) | 41.43 | **25.63** | **-38.14%** |
| Mean TPOT (ms/token) | 8.85 | 10.52 | +18.87% *(larger batch)* |
| Mean E2E (s) | 50.49 | **36.39** | **-27.93%** |
| Acceptance length (tokens/verify) | 5.988304 | 5.988304 | 100% strict acceptance |
| Successful / failed requests | 3,072 / 0 | 3,072 / 0 | 3,072/3,072 exact texts |

<sub>Draft-stats bug report: [#48603](https://github.com/sgl-project/sglang/issues/48603) &amp; initial fix [#47922](https://github.com/sgl-project/sglang/pull/47922) (closed; core fix merged in [#48751](https://github.com/sgl-project/sglang/pull/48751)).</sub>

</details>

<a id="projects"></a>

## Projects & engineering writing

<table>
  <tr>
    <td width="50%" valign="top">
      <b><a href="https://github.com/AkiYangDev/mini-deepinfer">mini-DeepInfer</a></b><br />
      <sub>14 runnable lessons · CPU walkthroughs &amp; Ascend 910C</sub>
      <p>A compact, runnable teaching inference engine tracing DeepInfer's execution design end to end — request scheduling, continuous batching, chunked prefill, KV-slot reclamation, and speculative decoding — running real Qwen3.5 (0.8B / 2B) generation on Ascend 910C.</p>
      <ul>
        <li>Step-by-step CPU trace lessons isolating one engine mechanism per stage</li>
        <li>Real Ascend 910C backend running Qwen3.5 weights with deterministic verification</li>
      </ul>
      <a href="https://github.com/AkiYangDev/mini-deepinfer">Explore repository</a>
    </td>
    <td width="50%" valign="top">
      <b><a href="https://akiyangdev.github.io/llm-inference-notes/">LLM Inference Notes</a></b><br />
      <sub>133 articles · 9 runnable labs · 34-article EPLB &amp; DeepInfer 950DT series</sub>
      <p>Long-form technical blog and engineering archive covering GPU/NPU architecture, collective communication, TileLang &amp; CANNBot-DSL kernels, SGLang &amp; DeepInfer internals, speculative decoding, and serving diagnostics.</p>
      <ul>
        <li><b>DeepInfer 950DT source series:</b> UDMA EPLB, 34 TileLang ops, mHC/Engram &amp; SGLang porting</li>
        <li><b>34-article EPLB study guide:</b> GPU vs. NPU internals, physical storage migration &amp; interval control</li>
      </ul>
      <a href="https://akiyangdev.github.io/llm-inference-notes/">Read blog</a> &nbsp;·&nbsp; <a href="https://akiyangdev.github.io/llm-inference-notes/series/">Reading atlas</a> &nbsp;·&nbsp; <a href="https://akiyangdev.github.io/llm-inference-notes/articles/distributed/eplb-study-guide/">EPLB guide</a> &nbsp;·&nbsp; <a href="https://akiyangdev.github.io/llm-inference-notes/articles/performance/deepinfer-ascend-950dt-to-sglang-porting-analysis/">DeepInfer 950DT</a>
    </td>
  </tr>
</table>

<a id="host-and-runtime"></a>
<a id="other-upstream"></a>

## Host path, runtime & full PR archive

Beyond device kernels, serving efficiency depends on removing Python/host bottlenecks, trimming redundant ACLGraph masks, and preventing per-request copies in long-context prefix workloads.

| Area | Engineering change &amp; measured impact | PR &amp; status |
| --- | --- | --- |
| **A3 unequal-ring PD C4 handoff** | Fixes asymmetric-ring prefill/decode KV transfer handoff on Ascend A3 clusters | [#47934](https://github.com/sgl-project/sglang/pull/47934)<br><sub>Merged</sub> |
| **RadixCache &amp; API hot paths** | Zero-copy NumPy `argmax()` in `RadixKey.match_at()` (`258.7 → 146.4 µs`), exact-`int` `/generate` validation (`18.61 → 3.52 ms`, ~5.3×), `/detokenize` reuse (`24.54 → 17.40 ms`) | [#53862](https://github.com/sgl-project/sglang/pull/53862), [#53718](https://github.com/sgl-project/sglang/pull/53718), [#53757](https://github.com/sgl-project/sglang/pull/53757)<br><sub>Open</sub> |
| **MoE ACLGraph &amp; prefix benchmarks** | Skips inactive TopK recorder masks (`674 → 448 µs`, `320 → 160` tasks) &amp; duplicate HashTopK masks (`516.8 → 471.8 µs`); removes per-request copies in GSP / HiCache benchmarks (`648.44 → 5.11 MiB`, pickle `61.9 MB → 490 KB`) | [#53815](https://github.com/sgl-project/sglang/pull/53815), [#53838](https://github.com/sgl-project/sglang/pull/53838), [#53726](https://github.com/sgl-project/sglang/pull/53726), [#53760](https://github.com/sgl-project/sglang/pull/53760), [#53761](https://github.com/sgl-project/sglang/pull/53761), [#53762](https://github.com/sgl-project/sglang/pull/53762)<br><sub>Open</sub> |

<details>
<summary>Ascend 950DT &amp; 910C workspace, release &amp; porting PR catalog (randgun/sglang, Ascend/sglang &amp; SGLang)</summary>

| Track | Engineering change &amp; measured impact | PR &amp; status |
| --- | --- | --- |
| **950 · Prefill workspace &amp; graphs** | `#52` B060 4K repro; `#74`/`#111` CANN 9.3 mHC pre-mix; `#147` fence before first Mega-mHC MXFP8 write; `#134` mHC tail-graph state (`192/192` bitwise, `+4.94%` 16K); `#116` Engram FP32 workspace (`27.7K` 8K / `27.0K` 32K); `#105` MXFP4→NZ (`10.17 → 0.96 ms/layer`); `#104` dual-slot mHC (`42 → 5` allocs); `#100`/`#101` tiled &amp; double-buffered MegaMoE; `#106` distinct shared FP8 scale; `#99` zero-copy radix insert (`+3.66%`); `#108`/`#43` repro tools; `#64`/`#75`/`#110`/`#45`/`#103`/`#132` runtime trims | [randgun #52](https://github.com/randgun/sglang/pull/52), [#74](https://github.com/randgun/sglang/pull/74) <sub>Open</sub><br>[#147](https://github.com/randgun/sglang/pull/147), [#134](https://github.com/randgun/sglang/pull/134), [#116](https://github.com/randgun/sglang/pull/116), [#105](https://github.com/randgun/sglang/pull/105), [#104](https://github.com/randgun/sglang/pull/104), [#100](https://github.com/randgun/sglang/pull/100), [#101](https://github.com/randgun/sglang/pull/101), [#106](https://github.com/randgun/sglang/pull/106), [#99](https://github.com/randgun/sglang/pull/99), [#108](https://github.com/randgun/sglang/pull/108), [#43](https://github.com/randgun/sglang/pull/43), [#111](https://github.com/randgun/sglang/pull/111), [#64](https://github.com/randgun/sglang/pull/64), [#75](https://github.com/randgun/sglang/pull/75), [#110](https://github.com/randgun/sglang/pull/110), [#45](https://github.com/randgun/sglang/pull/45), [#103](https://github.com/randgun/sglang/pull/103), [#132](https://github.com/randgun/sglang/pull/132) <sub>Draft</sub> |
| **950 &amp; 910C · SGLang / Ascend release** | `#53702` Engram LeftShift; `#53715` DSpark phase config; `#53837` Engram Triton gate (`389 → 153 µs`, `66 → 2` tasks); `#53709`/`Ascend #1536` verify copy skip (`-70 µs`); `#53835` drop unused `seqused_cmp_kv` (`114 → 38` tasks); `Ascend #1548` DeepGEMM Prefill; `Ascend #1547` transpose-BMM `wo_a` (`-18%–24%/layer`); `Ascend #1538` compact verify; `#53963`/`Ascend #1532` owned-col Engram (`+5.87%` 910C); `#53965`/`Ascend #1537`/`#53977` paged LI V2 (`+25.25%` 910C, TPOT `43.85 → 34.14 ms`); `#49005` upstream alignment | [#53702](https://github.com/sgl-project/sglang/pull/53702), [#53715](https://github.com/sgl-project/sglang/pull/53715), [#53837](https://github.com/sgl-project/sglang/pull/53837), [#53709](https://github.com/sgl-project/sglang/pull/53709), [#53835](https://github.com/sgl-project/sglang/pull/53835), [#53963](https://github.com/sgl-project/sglang/pull/53963), [Ascend #1532](https://github.com/Ascend/sglang/pull/1532), [#1536](https://github.com/Ascend/sglang/pull/1536) <sub>Open</sub><br>[#53965](https://github.com/sgl-project/sglang/pull/53965), [#53977](https://github.com/sgl-project/sglang/pull/53977), [#49005](https://github.com/sgl-project/sglang/pull/49005), [Ascend #1537](https://github.com/Ascend/sglang/pull/1537), [#1538](https://github.com/Ascend/sglang/pull/1538), [#1547](https://github.com/Ascend/sglang/pull/1547), [#1548](https://github.com/Ascend/sglang/pull/1548) <sub>Draft</sub> |

</details>

<details>
<summary>SGLang Gateway, RoPE, KV, MoE &amp; quantization fixes (12 PRs)</summary>

| Group | Engineering change | PRs &amp; status |
| --- | --- | --- |
| **Gateway &amp; PD coordination** | Early prefill cancel on decode failure (`#49792`), PD handoff timing (`#47772`) | [#49792](https://github.com/sgl-project/sglang/pull/49792), [#47772](https://github.com/sgl-project/sglang/pull/47772) <sub>Open</sub> |
| **RoPE, KV, MoE &amp; quant** | RoPE table cleanup &amp; bounds (`#47718`, `#47721` <sub>Draft</sub>), plus metadata, NZ storage, sparse KV, MLA, SwiGLU, TopK, AWQ &amp; GPTQ fixes | [#47718](https://github.com/sgl-project/sglang/pull/47718), [#47663](https://github.com/sgl-project/sglang/pull/47663), [#47659](https://github.com/sgl-project/sglang/pull/47659), [#47654](https://github.com/sgl-project/sglang/pull/47654), [#47634](https://github.com/sgl-project/sglang/pull/47634), [#47656](https://github.com/sgl-project/sglang/pull/47656), [#47629](https://github.com/sgl-project/sglang/pull/47629), [#47639](https://github.com/sgl-project/sglang/pull/47639), [#47637](https://github.com/sgl-project/sglang/pull/47637) <sub>Open</sub><br>[#47721](https://github.com/sgl-project/sglang/pull/47721) <sub>Draft</sub> |

</details>

<details>
<summary>sgl-kernel-npu operator patches (9 Open PRs) &amp; selected deep-dive write-ups</summary>

- **sgl-kernel-npu (Open):** GDN Softplus precision ([#933](https://github.com/sgl-project/sgl-kernel-npu/pull/933)) &amp; strided layout ([#932](https://github.com/sgl-project/sgl-kernel-npu/pull/932)), sparse indexer padded-lane TopK ([#935](https://github.com/sgl-project/sgl-kernel-npu/pull/935)) &amp; cache key ([#926](https://github.com/sgl-project/sgl-kernel-npu/pull/926)), FP32 weightless RMSNorm ([#934](https://github.com/sgl-project/sgl-kernel-npu/pull/934)), graph-replay matmul tiling ([#930](https://github.com/sgl-project/sgl-kernel-npu/pull/930)), >16-token KV cache window ([#925](https://github.com/sgl-project/sgl-kernel-npu/pull/925)), argmax masked tiles ([#924](https://github.com/sgl-project/sgl-kernel-npu/pull/924)), arch22 compressor accumulation order ([#922](https://github.com/sgl-project/sgl-kernel-npu/pull/922)).
- **Selected write-ups:** [DeepInfer 950DT UDMA EPLB](https://akiyangdev.github.io/llm-inference-notes/articles/performance/deepinfer-ascend-950dt-udma-eplb-source-analysis/) · [DeepInfer 34 TileLang ops](https://akiyangdev.github.io/llm-inference-notes/articles/performance/deepinfer-ascend-950dt-tilelang-ops-source-analysis/) · [DeepInfer mHC &amp; Engram](https://akiyangdev.github.io/llm-inference-notes/articles/performance/deepinfer-mhc-and-engram-inference-source-analysis/) · [DeepInfer → SGLang porting](https://akiyangdev.github.io/llm-inference-notes/articles/performance/deepinfer-ascend-950dt-to-sglang-porting-analysis/) · [128K launch guide](https://akiyangdev.github.io/llm-inference-notes/articles/performance/deepseek-v41-flash-128k-launch-config/) · [128K decode tuning](https://akiyangdev.github.io/llm-inference-notes/articles/performance/deepseek-v41-flash-128k-hot-decode-tuning/) · [Engram E8M0 LeftShift](https://akiyangdev.github.io/llm-inference-notes/articles/performance/engram-e8m0-int64-leftshift-ascend-950/) · [910C hot-prefix guide](https://akiyangdev.github.io/llm-inference-notes/articles/performance/deepseek-v41-flash-ascend-910c-hot-prefix-tuning/) · [EPLB GPU vs. NPU](https://akiyangdev.github.io/llm-inference-notes/articles/distributed/sglang-eplb-gpu-npu-implementation/) · [PR #49701 evolution](https://akiyangdev.github.io/llm-inference-notes/articles/performance/eplb-pr49701-commit-evolution/) · [Dynamic interval design](https://akiyangdev.github.io/llm-inference-notes/articles/performance/ascend-dynamic-eplb-interval-tuning-design/) · [Async foreground wait](https://akiyangdev.github.io/llm-inference-notes/articles/performance/async-eplb-foreground-wait/) · [P/D parameter design](https://akiyangdev.github.io/llm-inference-notes/articles/performance/eplb-prefill-decode-parameter-design/) · [Physical storage migration](https://akiyangdev.github.io/llm-inference-notes/articles/performance/ascend-eplb-physical-storage-migration/)

</details>

<sub>\* Co-authored or collaborative PR.</sub>

<br />

<p align="center"><b>Inference, kernels, and a well-reproduced bug. Let's talk 🐋</b></p>
