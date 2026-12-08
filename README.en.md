<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/hello-dark.svg" />
    <img src="assets/hello.svg" width="100%" alt="Hi, I'm Aki — LLM inference systems, distributed MoE serving, and kernel engineering." />
  </picture>
</p>

<p align="center">
  <b>English</b> &nbsp;·&nbsp; <a href="README.zh-CN.md">简体中文</a>
</p>

<p align="center">
  <a href="#user-content-deepseek-v41">Prefill &amp; Decode</a> &nbsp;·&nbsp;
  <a href="#user-content-npu-kernels">NPU Kernels</a> &nbsp;·&nbsp;
  <a href="#user-content-eplb-work">Dynamic EPLB</a> &nbsp;·&nbsp;
  <a href="#user-content-projects">Projects &amp; Writing</a> &nbsp;·&nbsp;
  <a href="#user-content-host-and-runtime">Archive</a>
</p>

I am an **LLM inference systems engineer**, contributing across SGLang, Ascend/sglang, DeepGEMM-Ascend, and sgl-kernel-npu. My work spans the full serving stack — long-context prefix caching, distributed MoE load balancing, prefill/decode disaggregation, speculative decoding, compute-graph replay, and device-side operator optimization — currently focused on large-scale DeepSeek serving on Ascend NPUs.

<a id="at-a-glance"></a>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/metrics-en-dark.svg" />
    <img src="assets/metrics-en-light.svg" width="100%" alt="Headline verified metrics: 28,949 tok/s/NPU 8x 950DT 16K Prefill, -60% Paged C1+C2 Indexer latency, 0/4,096 QLI TopK drift fixed, and +36.93% Dynamic EPLB throughput." />
  </picture>
</p>

<a id="deepseek-v41"></a>

## Prefill & Decode performance engineering

Trace-driven SGLang optimization benchmarked head-to-head against DeepInfer and vLLM-Ascend on 8× Ascend 950DT (CANN 9.3) and 910C.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/bench-950dt-en-dark.svg" />
  <img src="assets/bench-950dt-en-light.svg" width="100%" alt="Left: 8x 950DT 128K Prefill scaling to 28,949 tok/s/NPU at 16K and 28,905 at 32K (#138 Merged). Right: BS=64 C1/C2 Indexer -62%/-59%, Draft WoA 8.6x, and DSpark Prep 2.35x latency reductions." />
</picture>

<table>
  <tr>
    <td width="50%" valign="top">
      <b>Prefill scaling (8× Ascend 950DT)</b><br />
      <sub><a href="https://github.com/AkiYangDev/sglang/issues/8">Full kernel-by-kernel breakdown vs. DeepInfer (#8)</a></sub>
      <ul>
        <li><b>16K / 32K peak stack:</b> 16K MegaMoE staging, deferred NPU event fence, mHC FP32 reuse &amp; YOCO tail graphs pushed 16K <code>3,205 → 28,949</code> (99.4% busy) and 32K <code>OOM → 28,905 tok/s/NPU</code> (<a href="https://github.com/randgun/sglang/pull/138">#138</a>, <a href="https://github.com/randgun/sglang/pull/128">#128</a> <sub>Merged</sub>)</li>
        <li><b>DeepGEMM MegaMoE &amp; shared expert:</b> fused Prefill MoE <b>+21.8%</b> over AllGather and fused local MXFP8 shared FFN (<b>+2.84%</b> Prefill, <b>+6.54–7.87%</b> Decode, 80/80 exact logits) (<a href="https://github.com/randgun/sglang/pull/41">#41</a>, <a href="https://github.com/randgun/sglang/pull/57">#57</a> <sub>Merged</sub>)</li>
        <li><b>Direct Engram column exchange:</b> AllToAll shard routing lifted 128K/4K Prefill <b>+4.89%</b> (<code>-236 MiB</code> peak, bitwise-exact) (<a href="https://github.com/randgun/sglang/pull/55">#55</a>, <a href="https://github.com/randgun/sglang/pull/125">#125</a> <sub>Merged</sub>)</li>
        <li><b>Hardware telemetry root-cause:</b> 2,519 DCMI V2 samples proved late-layer MegaMoE slowdown (<code>r = -0.93</code>) is <code>SW_EDP</code> current throttling at ~950 W / 62°C, not thermal or routing skew</li>
      </ul>
    </td>
    <td width="50%" valign="top">
      <b>Decode, DSpark &amp; sparse indexers</b><br />
      <sub><a href="https://github.com/AkiYangDev/sglang/issues/7">Full BS=8 gap analysis vs. vLLM-Ascend (#7)</a></sub>
      <ul>
        <li><b>DSpark Draft fusion trio:</b> BF16 transpose-BMM <code>wo_a</code> (<b>8.6×</b> at B=192), single-launch Triton prep (<b>2.35×</b>), and 5-boundary MegaMHC; joint 8× 950DT 128K Decode <b>+14.55%</b> (<code>685 → 785 tok/s/NPU</code>, step <code>-6.53%</code>) (<a href="https://github.com/randgun/sglang/pull/142">#142</a>, <a href="https://github.com/randgun/sglang/pull/143">#143</a>, <a href="https://github.com/randgun/sglang/pull/149">#149</a> <sub>Merged</sub>)</li>
        <li><b>Paged C1 &amp; C2 DeepGEMM indexers:</b> BS=64 cuts 4-layer C1 <b>-62%</b> (<code>1,744 → 661 µs</code>) and 3-layer C2 <b>-59%</b> (<code>1,528 → 633 µs</code>), saving <b>1.98 ms/step</b> (<a href="https://github.com/randgun/sglang/pull/162">#162</a> <sub>Open</sub>, <a href="https://github.com/randgun/sglang/pull/156">#156</a> <sub>Draft</sub>)</li>
        <li><b>528B Draft SWA &amp; metadata overlap:</b> 528B SWA + 5-boundary MegaMHC cut E2E P50 <b>-38%</b> (<b>+10.59%</b> steady); side-stream prelude overlaps 173 metadata tasks (<a href="https://github.com/randgun/sglang/pull/148">#148</a>, <a href="https://github.com/randgun/sglang/pull/153">#153</a> <sub>Open</sub>)</li>
        <li><b>Release landings &amp; 128K serving:</b> Engram <code>LeftShift</code> fix lifted 8× A5 128K serving to <b>29,553.51 tok/s (+3.70%)</b>; DSpark phase isolation fixed <code>EZ0024</code> (<a href="https://github.com/Ascend/sglang/pull/1530">Ascend #1530</a>, <a href="https://github.com/Ascend/sglang/pull/1535">#1535</a>, <a href="https://github.com/Ascend/sglang/pull/1543">#1543</a> <sub>Merged</sub>)</li>
      </ul>
    </td>
  </tr>
</table>

<a id="npu-kernels"></a>

## Ascend NPU kernels & determinism

| Operator / area | Mechanism &amp; measured impact | PR &amp; status |
| --- | --- | --- |
| **QLI DMA TopK determinism** | Replaced scalar GM seed reads with one aligned 32-byte MTE2 DMA into UB, cutting tie drift **995 → 0** &amp; **1,058 → 0** rows (~0.3% cost) and unlocking **768/768** exact first tokens &amp; **256/256** bitwise FP32 logits | [kernel #1146](https://github.com/sgl-project/sgl-kernel-npu/pull/1146)<br><sub>Open</sub> |
| **DeepGEMM-Ascend MegaMoE** | Optional `shared_input=(x, sf)` ABI for independent FP8 shared scales (`#50`) &amp; row-group Prefill Linear2 release (`#51`, **-4.14%** mixed rank sizes, 8/8 bitwise BF16) | [DeepGEMM #50](https://github.com/deepseek-ai/DeepGEMM-Ascend/pull/50)<br>[DeepGEMM #51](https://github.com/deepseek-ai/DeepGEMM-Ascend/pull/51)<br><sub>Draft</sub> |
| **CANNBot-DSL DSv4.1 operators** | Co-built 7 compute &amp; metadata APIs ([kernel #964](https://github.com/sgl-project/sgl-kernel-npu/pull/964)\*, [SGLang #47660](https://github.com/sgl-project/sglang/pull/47660)\*) and unified all public wrappers &amp; registry keys under `_dsl` | [kernel #1012](https://github.com/sgl-project/sgl-kernel-npu/pull/1012)<br><sub>Merged</sub> |
| **Triton allocator cache dedup** | Keys `alloc_extend` on 2,048-token loop blocks: cache entries **13 → 3**, cold compile + replay **37.54 → 7.37 s**, eliminating ~2.13 s EP16 stalls | [kernel #1077](https://github.com/sgl-project/sgl-kernel-npu/pull/1077)<br><sub>Open</sub> |

<a id="eplb-work"></a>
<a id="upstream-work"></a>

## Dynamic EPLB on Ascend

In expert-parallel MoE, dynamic load balancing only pays off when gains on overloaded ranks exceed planning, weight migration, and routing-switch overhead.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/eplb-storage-dark.svg" />
  <img src="assets/eplb-storage.svg" width="100%" alt="NZ and packed storage becomes writable expert-byte rows for the migration updater, retaining padding, model allocations, and arch22 MegaMoE descriptors." />
</picture>

| Workstream | Mechanism &amp; measured impact | PR &amp; status |
| --- | --- | --- |
| **In-place NZ migration &amp; draft isolation** | Writable byte-view migration preserving FRACTAL_NZ padding, graph addresses &amp; FP4 format 50; **+36.93%** 910C W8A8 PD throughput (`2,648.89 → 3,627.05 tok/s`, E2E `50.49 → 36.39 s`) | [#47574](https://github.com/sgl-project/sglang/pull/47574), [#48751](https://github.com/sgl-project/sglang/pull/48751)\*, [#49701](https://github.com/sgl-project/sglang/pull/49701)<br><sub>Merged</sub> |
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
      <p>A teaching inference engine tracing DeepInfer's execution design — scheduling, continuous batching, chunked prefill, KV-slot reclamation, and speculative decoding — with Qwen3.5 (0.8B / 2B) generation on Ascend 910C.</p>
      <a href="https://github.com/AkiYangDev/mini-deepinfer">Explore repository</a>
    </td>
    <td width="50%" valign="top">
      <b><a href="https://akiyangdev.github.io/llm-inference-notes/">LLM Inference Notes</a></b><br />
      <sub>133 articles · 9 runnable labs · 34-article EPLB &amp; DeepInfer 950DT series</sub>
      <p>Technical blog and engineering archive covering GPU/NPU architecture, collective communication, TileLang &amp; CANNBot-DSL operators, SGLang &amp; DeepInfer internals, speculative decoding, and serving diagnostics.</p>
      <a href="https://akiyangdev.github.io/llm-inference-notes/">Read blog</a> &nbsp;·&nbsp; <a href="https://akiyangdev.github.io/llm-inference-notes/series/">Reading atlas</a> &nbsp;·&nbsp; <a href="https://akiyangdev.github.io/llm-inference-notes/articles/distributed/eplb-study-guide/">EPLB guide</a>
    </td>
  </tr>
</table>

<a id="host-and-runtime"></a>
<a id="other-upstream"></a>

## Host path, runtime & full PR archive

Long-context host and serving runtime work spans A3 unequal-ring PD C4 handoff ([#47934](https://github.com/sgl-project/sglang/pull/47934) <sub>Merged</sub>), 128K RadixCache zero-copy lookup (`258.7 → 146.4 µs`), `/generate` validation (`18.61 → 3.52 ms`, ~5.3×), 128K GSP reload memory (`648.44 → 5.11 MiB`), and MoE ACL Graph mask trimming (`-226 µs`, `320 → 160` tasks).

<details>
<summary>Ascend 950DT &amp; 910C active Prefill / Decode / Verify catalog (randgun/sglang, Ascend/sglang &amp; SGLang)</summary>

| Track | Engineering change &amp; measured impact | PR &amp; status |
| --- | --- | --- |
| **950 · Decode C1/C2/SWA/Overlap** | `#162` shared paged C1 Index-K (`-62%` BS64, 8× BS32 verified); `#148` 528B Draft SWA (`+10.59%`, E2E P50 `-38%`); `#153` prelude verify metadata side-stream (`381–403 µs` serial prefix); `#156` paged C2 DeepGEMM (`-59%` BS64); `#155` draft FFN MegaMoE fusion; `#152` TP32 split-column Engram Decode | [randgun #162](https://github.com/randgun/sglang/pull/162), [#148](https://github.com/randgun/sglang/pull/148), [#153](https://github.com/randgun/sglang/pull/153) <sub>Open</sub><br>[#156](https://github.com/randgun/sglang/pull/156), [#155](https://github.com/randgun/sglang/pull/155), [#152](https://github.com/randgun/sglang/pull/152) <sub>Draft</sub> |
| **950 · Prefill workspace &amp; graphs** | `#80` per-device 12-core CPU affinity (`8/8` verified); `#147` fence before first Mega-mHC MXFP8 write; `#134` mHC tail-graph state (`192/192` bitwise, `+4.94%` 16K); `#116` Engram FP32 workspace (`27.7K` 8K / `27.0K` 32K); `#105` MXFP4→NZ (`10.17 → 0.96 ms/layer`); `#104` dual-slot mHC (`42 → 5` allocs); `#100`/`#101` tiled &amp; double-buffered MegaMoE; `#106` distinct shared FP8 scale; `#99` zero-copy radix insert (`+3.66%`); `#108`/`#52`/`#43` repro &amp; WAR audit; `#74`/`#111` CANN 9.3 mHC; `#64`/`#75`/`#110`/`#45`/`#103`/`#132` runtime trims | [randgun #80](https://github.com/randgun/sglang/pull/80) <sub>Merged</sub><br>[#52](https://github.com/randgun/sglang/pull/52), [#74](https://github.com/randgun/sglang/pull/74) <sub>Open</sub><br>[#147](https://github.com/randgun/sglang/pull/147), [#134](https://github.com/randgun/sglang/pull/134), [#116](https://github.com/randgun/sglang/pull/116), [#105](https://github.com/randgun/sglang/pull/105), [#104](https://github.com/randgun/sglang/pull/104), [#100](https://github.com/randgun/sglang/pull/100), [#101](https://github.com/randgun/sglang/pull/101), [#106](https://github.com/randgun/sglang/pull/106), [#99](https://github.com/randgun/sglang/pull/99), [#108](https://github.com/randgun/sglang/pull/108), [#43](https://github.com/randgun/sglang/pull/43), [#111](https://github.com/randgun/sglang/pull/111), [#64](https://github.com/randgun/sglang/pull/64), [#75](https://github.com/randgun/sglang/pull/75), [#110](https://github.com/randgun/sglang/pull/110), [#45](https://github.com/randgun/sglang/pull/45), [#103](https://github.com/randgun/sglang/pull/103), [#132](https://github.com/randgun/sglang/pull/132) <sub>Draft</sub> |
| **950 &amp; 910C · SGLang / Ascend release** | `#53702` Engram LeftShift; `#53715` DSpark phase config; `#53837` Engram Triton gate (`389 → 153 µs`, `66 → 2` tasks); `#53709`/`Ascend #1536` verify copy skip (`-70 µs`); `#53835` drop unused `seqused_cmp_kv` (`114 → 38` tasks); `Ascend #1548` DeepGEMM Prefill; `Ascend #1547` transpose-BMM `wo_a` (`-18%–24%/layer`); `Ascend #1538` compact verify; `#53963`/`Ascend #1532` owned-col Engram (`+5.87%` 910C); `#53965`/`Ascend #1537`/`#53977` paged LI V2 (`+25.25%` 910C, TPOT `43.85 → 34.14 ms`); `#49005` upstream alignment | [#53702](https://github.com/sgl-project/sglang/pull/53702), [#53715](https://github.com/sgl-project/sglang/pull/53715), [#53837](https://github.com/sgl-project/sglang/pull/53837), [#53709](https://github.com/sgl-project/sglang/pull/53709), [#53835](https://github.com/sgl-project/sglang/pull/53835), [#53963](https://github.com/sgl-project/sglang/pull/53963), [Ascend #1532](https://github.com/Ascend/sglang/pull/1532), [#1536](https://github.com/Ascend/sglang/pull/1536) <sub>Open</sub><br>[#53965](https://github.com/sgl-project/sglang/pull/53965), [#53977](https://github.com/sgl-project/sglang/pull/53977), [#49005](https://github.com/sgl-project/sglang/pull/49005), [Ascend #1537](https://github.com/Ascend/sglang/pull/1537), [#1538](https://github.com/Ascend/sglang/pull/1538), [#1547](https://github.com/Ascend/sglang/pull/1547), [#1548](https://github.com/Ascend/sglang/pull/1548) <sub>Draft</sub> |

</details>

<details>
<summary>SGLang host-path, RadixCache, MoE graph, KV &amp; quantization PRs (21 PRs)</summary>

| Group | Engineering change | PRs &amp; status |
| --- | --- | --- |
| **RadixCache &amp; API hot path** | Zero-copy NumPy `argmax()` in `RadixKey.match_at()` (`258.7 → 146.4 µs`), exact-`int` `/generate` decoder (`18.61 → 3.52 ms`), `/detokenize` reuse (`24.54 → 17.40 ms`) | [#53862](https://github.com/sgl-project/sglang/pull/53862), [#53718](https://github.com/sgl-project/sglang/pull/53718), [#53757](https://github.com/sgl-project/sglang/pull/53757) <sub>Open</sub> |
| **Prefix-only benchmark reuse** | Eliminates per-request copies in GSP token-ID/text, one-batch &amp; HiCache benchmarks (`648.44 → 5.11 MiB` GSP reload, `61.9 MB → 490 KB` pickle) | [#53726](https://github.com/sgl-project/sglang/pull/53726), [#53760](https://github.com/sgl-project/sglang/pull/53760), [#53761](https://github.com/sgl-project/sglang/pull/53761), [#53762](https://github.com/sgl-project/sglang/pull/53762) <sub>Open</sub> |
| **MoE ACL Graph trimming** | Skip inactive TopK recorder masks (`674 → 448 µs`, `320 → 160` tasks) &amp; duplicate HashTopK padding masks (`516.8 → 471.8 µs`) | [#53815](https://github.com/sgl-project/sglang/pull/53815), [#53838](https://github.com/sgl-project/sglang/pull/53838) <sub>Open</sub> |
| **Gateway, RoPE, KV, MoE &amp; quant** | Early prefill cancel (`#49792`), PD timing (`#47772`), RoPE memory cleanup/bounds (`#47718`, `#47721` <sub>Draft</sub>), metadata/NZ/sparse KV/MLA/SwiGLU/TopK/AWQ/GPTQ fixes | [#49792](https://github.com/sgl-project/sglang/pull/49792), [#47772](https://github.com/sgl-project/sglang/pull/47772), [#47718](https://github.com/sgl-project/sglang/pull/47718), [#47663](https://github.com/sgl-project/sglang/pull/47663), [#47659](https://github.com/sgl-project/sglang/pull/47659), [#47654](https://github.com/sgl-project/sglang/pull/47654), [#47634](https://github.com/sgl-project/sglang/pull/47634), [#47656](https://github.com/sgl-project/sglang/pull/47656), [#47629](https://github.com/sgl-project/sglang/pull/47629), [#47639](https://github.com/sgl-project/sglang/pull/47639), [#47637](https://github.com/sgl-project/sglang/pull/47637) <sub>Open</sub><br>[#47721](https://github.com/sgl-project/sglang/pull/47721) <sub>Draft</sub> |

</details>

<details>
<summary>sgl-kernel-npu operator patches (9 Open PRs) &amp; selected deep-dive write-ups</summary>

- **sgl-kernel-npu (Open):** GDN Softplus precision ([#933](https://github.com/sgl-project/sgl-kernel-npu/pull/933)) &amp; strided layout ([#932](https://github.com/sgl-project/sgl-kernel-npu/pull/932)), sparse indexer padded-lane TopK ([#935](https://github.com/sgl-project/sgl-kernel-npu/pull/935)) &amp; cache key ([#926](https://github.com/sgl-project/sgl-kernel-npu/pull/926)), FP32 weightless RMSNorm ([#934](https://github.com/sgl-project/sgl-kernel-npu/pull/934)), graph-replay matmul tiling ([#930](https://github.com/sgl-project/sgl-kernel-npu/pull/930)), >16-token KV cache window ([#925](https://github.com/sgl-project/sgl-kernel-npu/pull/925)), argmax masked tiles ([#924](https://github.com/sgl-project/sgl-kernel-npu/pull/924)), arch22 compressor accumulation order ([#922](https://github.com/sgl-project/sgl-kernel-npu/pull/922)).
- **Selected write-ups:** [DeepInfer 950DT UDMA EPLB](https://akiyangdev.github.io/llm-inference-notes/articles/performance/deepinfer-ascend-950dt-udma-eplb-source-analysis/) · [DeepInfer 34 TileLang ops](https://akiyangdev.github.io/llm-inference-notes/articles/performance/deepinfer-ascend-950dt-tilelang-ops-source-analysis/) · [DeepInfer mHC &amp; Engram](https://akiyangdev.github.io/llm-inference-notes/articles/performance/deepinfer-mhc-and-engram-inference-source-analysis/) · [DeepInfer → SGLang porting](https://akiyangdev.github.io/llm-inference-notes/articles/performance/deepinfer-ascend-950dt-to-sglang-porting-analysis/) · [128K launch guide](https://akiyangdev.github.io/llm-inference-notes/articles/performance/deepseek-v41-flash-128k-launch-config/) · [128K decode tuning](https://akiyangdev.github.io/llm-inference-notes/articles/performance/deepseek-v41-flash-128k-hot-decode-tuning/) · [Engram E8M0 LeftShift](https://akiyangdev.github.io/llm-inference-notes/articles/performance/engram-e8m0-int64-leftshift-ascend-950/) · [910C hot-prefix guide](https://akiyangdev.github.io/llm-inference-notes/articles/performance/deepseek-v41-flash-ascend-910c-hot-prefix-tuning/) · [EPLB GPU vs. NPU](https://akiyangdev.github.io/llm-inference-notes/articles/distributed/sglang-eplb-gpu-npu-implementation/) · [PR #49701 evolution](https://akiyangdev.github.io/llm-inference-notes/articles/performance/eplb-pr49701-commit-evolution/) · [Dynamic interval design](https://akiyangdev.github.io/llm-inference-notes/articles/performance/ascend-dynamic-eplb-interval-tuning-design/) · [Async foreground wait](https://akiyangdev.github.io/llm-inference-notes/articles/performance/async-eplb-foreground-wait/) · [P/D parameter design](https://akiyangdev.github.io/llm-inference-notes/articles/performance/eplb-prefill-decode-parameter-design/) · [Physical storage migration](https://akiyangdev.github.io/llm-inference-notes/articles/performance/ascend-eplb-physical-storage-migration/)

</details>

<sub>\* Co-authored or collaborative PR.</sub>

<br />

<p align="center"><b>Inference, kernels, and a well-reproduced bug. Let's talk 🐋</b></p>
