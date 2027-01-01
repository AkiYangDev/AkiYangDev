<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/hello-dark.svg" />
    <img src="assets/hello.svg" width="100%" alt="LLM Inference Systems Engineer" />
  </picture>
</p>

<p align="center">
  <b>English</b> · <a href="README.zh-CN.md">简体中文</a> · <a href="#user-content-highlights">Work</a> · <a href="https://akiyangdev.github.io/llm-inference-notes/">Notes</a>
</p>

I’m an **LLM inference systems engineer** focused on **deploying and optimizing DeepSeek at scale on Ascend NPUs**. My work in SGLang focuses on MoE load balancing, long-context serving and speculative decoding.

I built [dynamic expert load balancing (EPLB)](https://github.com/sgl-project/sglang/pull/47574) for SGLang’s Ascend backend so it can redistribute experts across NPUs as routing patterns change. I then optimized [weight transfers between NPUs](https://github.com/sgl-project/sglang/pull/49701) and implemented [asynchronous EPLB](https://github.com/sgl-project/sglang/pull/50784). Inference continues on the current layout while weights move. Once every rank is ready, all ranks switch together.

I also ported [DeepGEMM-Ascend’s MegaMoE](https://github.com/sgl-project/sgl-kernel-npu/pull/1235) to sgl-kernel-npu and [fused shared and routed expert computation](https://github.com/sgl-project/sglang/pull/63114) in SGLang. A single MegaMoE call now returns the combined output, eliminating a separate shared expert pass and final addition.

<a id="at-a-glance"></a>
<a id="stack-map"></a>

<p align="center">
  <picture>
    <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="assets/portfolio-en-mobile-dark.svg" />
    <source media="(max-width: 600px)" srcset="assets/portfolio-en-mobile-light.svg" />
    <source media="(prefers-color-scheme: dark)" srcset="assets/portfolio-en-dark.svg" />
    <img src="assets/portfolio-en-light.svg" width="100%" alt="128K steady decode at 3,744.71 tok/s/NPU. Dynamic EPLB raised throughput 36.93%. DSpark cut new binaries after capture from 28 to zero. The 16K/128 combined build raised output throughput 17.10% on eight 28-core 950DTs." />
  </picture>
</p>

<a id="highlights"></a>

## Selected work

| Area | Contribution and evidence |
| :--- | :--- |
| [**MoE fusion**](#user-content-deepgemm) | Fused routing projection with TopK and combined shared and routed experts in one collective.<br />[#61681](https://github.com/sgl-project/sglang/pull/61681) · [#63114](https://github.com/sgl-project/sglang/pull/63114) · [Runs](https://github.com/AkiYangDev/sglang/issues/115) |
| [**EPLB**](#user-content-eplb-work) | Kept weight addresses stable across migrations and coordinated the layout switch across ranks.<br />[#47574](https://github.com/sgl-project/sglang/pull/47574) · [#49701](https://github.com/sgl-project/sglang/pull/49701) · [#50784](https://github.com/sgl-project/sglang/pull/50784) |
| [**128K serving**](#user-content-deepseek-v41) | Overlapped verification setup with compute and bounded temporary memory for long prefill.<br />[Ascend #1603](https://github.com/Ascend/sglang/pull/1603) · [#63338](https://github.com/sgl-project/sglang/pull/63338) |
| [**DSpark**](#user-content-dspark) | Eliminated Triton recompilation stalls as requests finished during sampling.<br />[#59822](https://github.com/sgl-project/sglang/issues/59822) → [#59599](https://github.com/sgl-project/sglang/pull/59599) |
| [**Vision**](#user-content-vision) | Distributed image encoding and saved **5.73 GiB per NPU** by offloading Engram scales.<br />[#59860](https://github.com/sgl-project/sglang/pull/59860) · [#62103](https://github.com/sgl-project/sglang/pull/62103) · [#62265](https://github.com/sgl-project/sglang/pull/62265) |
| [**Kernels**](#user-content-npu-kernels) | Stabilized TopK tie breaking and KV traversal across physical page remaps.<br />[Kernel #1146](https://github.com/sgl-project/sgl-kernel-npu/pull/1146) · [#1396](https://github.com/sgl-project/sgl-kernel-npu/pull/1396) |
| [**InferRSI**](#user-content-host-and-runtime) | Audited throughput from request timestamps and fixed scoring errors. All 11 fixes merged.<br />[#1762](https://github.com/InferMatrixLab/InferRSI/issues/1762) · [#1705](https://github.com/InferMatrixLab/InferRSI/pull/1705) |
| [**Issues**](#user-content-issues) | Reproduced patch undercounting, scheduler overhead and mismatched streaming responses.<br />[#62107](https://github.com/sgl-project/sglang/issues/62107) → [#62108](https://github.com/sgl-project/sglang/pull/62108) |
| [**Writing**](#user-content-projects) | Source walkthroughs, device timelines and reproducible benchmarks.<br />[Image requests](https://github.com/AkiYangDev/sglang/issues/57) · [Workspace sizing](https://github.com/AkiYangDev/sglang/issues/125) |

<a id="deepgemm"></a>

## DeepGEMM · From routing to serving throughput

I integrated [MegaGate](https://github.com/sgl-project/sglang/pull/61681) and [MegaMoE](https://github.com/sgl-project/sglang/pull/63114) into SGLang’s AscendOps. MegaGate computes expert IDs and weights in one kernel and can write directly into the MegaMoE workspace. MegaMoE returns the scaled routed sum plus the shared expert output, so the model skips a separate shared FFN pass.

I [compared three builds on each of two eight-NPU 950DT hosts](https://github.com/AkiYangDev/sglang/issues/115) running DeepSeek V4.1 Flash 1214 in language-only mode with TP8, EP8 and attention DP8. Each build served four batches of 32 concurrent requests with 16,384 input and 128 output tokens, no failures and no prefix hits. Rates include queueing and prefill and use total output tokens divided by total batch time.

<p align="center">
  <picture>
    <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="assets/moe-serving-en-mobile-dark.svg" />
    <source media="(max-width: 600px)" srcset="assets/moe-serving-en-mobile-light.svg" />
    <source media="(prefers-color-scheme: dark)" srcset="assets/moe-serving-en-dark.svg" />
    <img src="assets/moe-serving-en-light.svg" width="100%" alt="Main, the 1202 port and the combined build delivered 314.20, 365.59 and 367.91 tok/s on 28-core NPUs and 288.59, 302.02 and 311.81 tok/s on 32-core NPUs." />
  </picture>
</p>

On the 28-core host, median TTFT fell from **6.85 to 5.89 s**, mean TPOT from **48.09 to 40.70 ms** and P95 end-to-end latency from **13.09 to 11.17 s** versus main. Output throughput was **0.63%** above the port of the same features from the 1202 branch.

**Most of the gain came from expert execution.** On the 28-core host, holding MegaGate fixed and replacing CANN experts with DeepGEMM and shared expert fusion raised throughput from 313.35 to 367.91 tok/s (**+17.41%**). Holding the fused expert path fixed and switching from standard routing to MegaGate with direct writes took it from 364.47 to 367.91 tok/s (**+0.94%**). [Per-batch data](https://github.com/AkiYangDev/sglang/blob/411f2b47211736b6068806d08c03b7e3734a14f1/tables/waves.csv)

<details>
<summary>Build composition, routing correctness and workspace reuse</summary>

The five changes cover MegaGate, the DeepGEMM provider, shared expert fusion, [padding distribution](https://github.com/sgl-project/sglang/pull/63242) and [per-token visual routing](https://github.com/sgl-project/sglang/pull/63366). The provider and fusion now share [#63114](https://github.com/sgl-project/sglang/pull/63114). In a separate 28-core comparison with the 1202 port, output throughput rose 0.60% at 16K/128 and input throughput fell 1.28% at 16K/1.

| Path | Implementation and checks |
| :--- | :--- |
| [MegaGate](https://github.com/sgl-project/sgl-kernel-npu/pull/1403) | Exposed BF16 routing. In CANN compatibility mode, all Top-6 IDs and weights matched CANN at 13 sizes from 1 to 2,048 rows. |
| [MegaMoE](https://github.com/sgl-project/sgl-kernel-npu/pull/1404) | Packed weights at load time and allocated the EP workspace before capture. EP1 and EP8 matched the BF16 reference exactly. |
| [DSpark](https://github.com/sgl-project/sglang/pull/63114) | The target and draft retain separate views of one buffer when execution is sequential and layout and Combine mode agree. |
| [TopK](https://github.com/sgl-project/sglang/pull/63445) | Applied the missing scale to ungrouped softmax routes without scaling the shared expert. |
| [Warmup](https://github.com/AkiYangDev/sglang/issues/102) | Traced NaNs at MegaGate to empty attention rows. Fixed MQSMLA schedule initialization and reuse while keeping captured addresses stable. |

</details>

<a id="eplb-work"></a>

## Dynamic and asynchronous EPLB on Ascend

Expert migration has to preserve the weight addresses captured by the graph and switch every rank to the new layout at the same step. I first implemented in-place migration, then moved planning and layer transfers into the background so inference could continue.

<p align="center">
  <picture>
    <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="assets/eplb-switch-en-mobile-dark.svg" />
    <source media="(max-width: 600px)" srcset="assets/eplb-switch-en-mobile-light.svg" />
    <source media="(prefers-color-scheme: dark)" srcset="assets/eplb-switch-en-dark.svg" />
    <img src="assets/eplb-switch-en-light.svg" width="100%" alt="Inference uses the current layout while HCCL stages expert weights for one layer. Only after all ranks agree does the runtime switch weights and routing together between forwards." />
  </picture>
</p>

**Serving performance with dynamic EPLB.** I ran a [long-text copy benchmark](https://github.com/sgl-project/sglang/pull/49701) with DeepSeek V4 Flash on 16 Ascend 910C cards. Over seconds 60–360 of each run, enabling EPLB raised output throughput by **36.93%**. Mean end-to-end latency fell **27.91%**, while mean time per output token rose **18.82%**.

**Async EPLB.** In an [eight-NPU test of DeepSeek V4.1 Flash](https://github.com/sgl-project/sglang/pull/50784), I kept token-to-expert assignments fixed and changed expert placement. The busiest rank’s token count, summed across layers and windows, fell **7.52%**. All eight ranks switched in sync 28 times, and all 64,000 weight fields matched their original logical experts.

<details>
<summary>In-place transfers, draft isolation and asynchronous switching</summary>

<p align="center">
<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="assets/eplb-storage-mobile-dark.svg" />
  <source media="(max-width: 600px)" srcset="assets/eplb-storage-mobile.svg" />
  <source media="(prefers-color-scheme: dark)" srcset="assets/eplb-storage-dark.svg" />
  <img src="assets/eplb-storage.svg" width="100%" alt="Two NPUs exchange expert weights and padding over HCCL. The device addresses captured by ACLGraph stay fixed." />
</picture>
</p>

<table>
  <tr>
    <th align="left" width="156">Area</th>
    <th align="left" width="530">Implementation and results</th>
    <th align="left" width="160">SGLang</th>
  </tr>
  <tr>
    <td><b>NPU support</b></td>
    <td>Count valid TopK routes in NPU DeepEP, excluding graph padding. Stage weights in ND and restore them in place after migration.</td>
    <td><a href="https://github.com/sgl-project/sglang/pull/47574">#47574</a></td>
  </tr>
  <tr>
    <td><b>Draft isolation</b></td>
    <td>I found that draft passes still appended empty records to the target’s load history even with expert counting disabled. I reproduced the bug and proposed a fix. The community fix checks worker identity before recording starts because draft batches can also use <code>TARGET_<wbr>VERIFY</code>.</td>
    <td><a href="https://github.com/sgl-project/sglang/issues/48603">#48603</a> → <a href="https://github.com/sgl-project/sglang/pull/48751">#48751</a></td>
  </tr>
  <tr>
    <td><b>Weight migration</b></td>
    <td>Move complete NZ and packed FP4 blocks through byte views. Reuse the TP group when it spans all ranks and exclude draft graph warmup and capture from target statistics. With EPLB on in both runs, median prefill rebalance time over three rounds fell from <b>696 to 611 ms</b>.</td>
    <td><a href="https://github.com/sgl-project/sglang/pull/49701">#49701</a></td>
  </tr>
  <tr>
    <td><b>Async migration</b></td>
    <td>Stage weights one layer at a time over HCCL while inference uses the old layout. Switch weights and routing once all ranks agree. In a SGLang replay of 32 single-layer changes, median transfer and installation time fell from <b>120.91 ms</b> with synchronous migration to <b>13.45 ms</b> with async migration and 26 staging rows.</td>
    <td><a href="https://github.com/sgl-project/sglang/pull/50784">#50784</a></td>
  </tr>
</table>

For static dispatch, I check each proposed move against per-step load and prioritize the expected benefit per unit of transfer cost. Routing-only changes skip weight transfers. Across the 768 requests and 1,938 forward passes above, async EPLB spent **70.03 ms** on the foreground thread in total. The longest install took **1.06 ms**. Both figures are medians across ranks.

In [my fork](https://github.com/AkiYangDev/sglang/pull/108), I extended online EPLB to packed DeepGEMM A8W4 experts. In a two-process CPU test, both ranks completed six layout changes. Both weight tensors and both scales matched a fresh pack byte for byte and retained their addresses.

</details>

<details>
<summary>Async EPLB compared with vLLM Ascend</summary>

| My SGLang implementation on Ascend | vLLM Ascend |
| :--- | :--- |
| **Adjustable staging space.** I [cap the number of expert rows per rank](https://github.com/AkiYangDev/sglang/blob/f734cc455a561d8b818f685a6a9b7ef39c52a048/python/sglang/srt/hardware_backend/npu/eplb/runtime.py#L197-L201) and [split larger moves into steps](https://github.com/AkiYangDev/sglang/blob/f734cc455a561d8b818f685a6a9b7ef39c52a048/python/sglang/srt/hardware_backend/npu/eplb/bounded.py#L137-L172) that keep every logical expert routable. | Layers with the same weight layout [share a receive buffer](https://github.com/vllm-project/vllm-ascend/blob/90b88d43cf24a3f063622a5fd1d34a28f218e7a9/vllm_ascend/distributed/eplb/eplb_communicator.py#L150-L162) sized for all local experts in one layer. |
| **No HIXL dependency.** A [dedicated HCCL group](https://github.com/AkiYangDev/sglang/blob/f734cc455a561d8b818f685a6a9b7ef39c52a048/python/sglang/srt/hardware_backend/npu/eplb/runtime.py#L572-L581) transfers expert weights between NPUs without staging them in host memory. | [Automatic selection](https://github.com/vllm-project/vllm-ascend/blob/90b88d43cf24a3f063622a5fd1d34a28f218e7a9/docs/source/user_guide/feature_guide/expert_parallelism_load_balancer.md?plain=1#L225-L230) prefers HIXL. If any rank cannot import HIXL, the group uses Gloo to stage weights on the CPU. |

**Memory vs. migration time.** In my [SGLang replay of single-layer changes](https://github.com/sgl-project/sglang/pull/50784), I reduced the staging buffer from a full layer of 50 expert rows per rank to 26, **48% fewer rows**. Median transfer and installation time for the same moves rose from **9.51 ms to 13.45 ms**.

</details>

<details>
<summary>SGLang measurements · throughput, latency and migration costs</summary>

**EPLB off vs. on.** DeepSeek V4 Flash W8A8 on eight 910C cards for prefill and eight for decode. I ran 128 concurrent requests with 16K input tokens, 1K output tokens and no prefix hits. Each full run completed **3,072 requests** without failures. All paired outputs matched.

| Metric | OFF | ON | Change |
| --- | ---: | ---: | ---: |
| Output tok/s | 2,648.89 | 3,627.05 | **+36.93%** |
| TTFT (s) | 41.43 | 25.63 | −38.13% |
| TPOT (ms) | 8.85 | 10.52 | +18.82% |
| E2E (s) | 50.49 | 36.39 | −27.91% |

Throughput counts output tokens received in the 300-second window. I measured latency through completion for requests started in that window, **770 with EPLB off** and **1,062 with it on**. Strict draft acceptance was 100% in both runs.

**Weight transfers.** With EPLB enabled, moving physical blocks directly cut median prefill rebalance time from 696 to 611 ms across three rounds. Full-run output throughput fell 2.23%.

**Full-model validation.** On eight Ascend 950 NPUs with DP8 and 26 staging rows per rank, 14 layer changes took 28 updates across nine windows. The first window used the initial layout. For windows 2–9, I took the maximum token count across ranks for each layer in each window, then summed those maxima.

**Migration replay.** I timed weight transfer and installation in isolation using matching-size synthetic weights. I replayed the same 32 single-layer changes over six rounds, rotating the test order for synchronous migration and async migration with 26 or 50 staging rows.

</details>

<details>
<summary>Rebalance intervals and MegaMoE weight sharing</summary>

<table>
  <tr>
    <th align="left" width="156">Area</th>
    <th align="left" width="530">Implementation and results</th>
    <th align="left" width="160">PR</th>
  </tr>
  <tr>
    <td><b>Check interval</b></td>
    <td>Use measured routing and forward times to try a new interval. Roll back if latency or load worsens.</td>
    <td><a href="https://github.com/sgl-project/sglang/pull/53290">#53290</a></td>
  </tr>
  <tr>
    <td><b>Shared weights</b></td>
    <td>Share W13 and W2 storage between MegaMoE and EPLB on Ascend 910C so expert weights stay paired with their scales.</td>
    <td>Ascend <a href="https://github.com/Ascend/sglang/pull/1546">#1546</a></td>
  </tr>
  <tr>
    <td><b>Upstream port</b></td>
    <td>Bring the shared-storage fix to upstream SGLang, including mixed prefill and decode backends.</td>
    <td>SGLang <a href="https://github.com/sgl-project/sglang/pull/59091">#59091</a></td>
  </tr>
  <tr>
    <td><b>Single replica</b></td>
    <td>Fuse expert ID mapping and counting when each expert has one slot. Exclude padding from the histogram.</td>
    <td>Ascend <a href="https://github.com/Ascend/sglang/pull/1581">#1581</a></td>
  </tr>
</table>

</details>

[35 articles on EPLB](https://akiyangdev.github.io/llm-inference-notes/series/#eplb) · [Weight migration](https://akiyangdev.github.io/llm-inference-notes/articles/performance/ascend-eplb-physical-storage-migration/) · [Async waits](https://akiyangdev.github.io/llm-inference-notes/articles/performance/async-eplb-foreground-wait/) · [Throughput vs TPOT](https://akiyangdev.github.io/llm-inference-notes/articles/performance/tpot-worse-throughput-better/)

<a id="deepseek-v41"></a>

## 128K decode and prefill optimizations

I compared SGLang and DeepInfer running DeepSeek V4.1 Flash on Ascend NPUs. I used [decode traces](https://github.com/AkiYangDev/sglang/issues/7) to find work that delayed each step and [prefill runs](https://github.com/AkiYangDev/sglang/issues/8) to track down memory pressure at larger batch sizes.

<p align="center">
  <picture>
    <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="assets/bench-950dt-en-mobile-dark.svg" />
    <source media="(max-width: 600px)" srcset="assets/bench-950dt-en-mobile-light.svg" />
    <source media="(prefers-color-scheme: dark)" srcset="assets/bench-950dt-en-dark.svg" />
    <img src="assets/bench-950dt-en-light.svg" width="100%" alt="128K prefill throughput at 16K and 32K steps, plus steady-state decode throughput and latency at concurrency 576." />
  </picture>
</p>

**Decode.** I optimized [prefix insertion and DSpark verification](https://github.com/Ascend/sglang/pull/1603) on eight Ascend 950s at 576 concurrent requests, 128K input, 1K output and 99.90% prefix reuse. All 2,304 requests completed. The [58.76 s steady window](https://github.com/AkiYangDev/sglang/issues/12) covered 1,719 completions at **3,744.71 output tok/s per NPU** and **17.637 ms mean TPOT**.

**Prefill.** With 4K new tokens per request and [round-robin routing](https://github.com/randgun/sglang/pull/138), eight 950DTs processed **28,949** and **28,905 new tok/s per NPU** at full steps of 16K and 32K. For a separate [resident Engram configuration](https://github.com/sgl-project/sglang/pull/63338), I chunked lookups and gating to fit 32K new tokens per rank in memory.

<details>
<summary>Prefill · Chunking, communication and Engram memory</summary>

Each **128K** request reused 124K cached tokens, leaving **4K** to compute. With EPLB off and round-robin routing on eight 950DTs, each DP rank processed four or eight requests per step, giving **16K or 32K** new tokens. Throughput counts only new tokens over ten full steps after warmup.

<table>
  <tr>
    <th align="left" width="156">Area</th>
    <th align="left" width="530">Implementation and results</th>
    <th align="left" width="160">PR / runs</th>
  </tr>
  <tr>
    <td><b>Memory use</b></td>
    <td>The original implementation exhausted memory at 32K. I tiled MegaMoE to reuse a 4K-row buffer and reused the FP32 workspace in Engram. At 16K, throughput rose from 3,205 to <b>25,392 tok/s/NPU</b>. The 32K run completed at <b>26,320 tok/s/NPU</b>.</td>
    <td>randgun <a href="https://github.com/randgun/sglang/pull/128">#128</a></td>
  </tr>
  <tr>
    <td><b>Sync and replay</b></td>
    <td>I increased the MegaMoE tile to 16K rows, deferred the final wait until buffer reuse and replayed the YOCO tail graph. The 16K and 32K runs reached <b>28,949</b> and <b>28,905 tok/s/NPU</b>. Deferring the wait alone improved throughput by 0.74% and 0.34%, respectively.</td>
    <td>randgun <a href="https://github.com/randgun/sglang/pull/138">#138</a></td>
  </tr>
  <tr>
    <td><b>Engram lookup</b></td>
    <td>Each NPU needed only three columns but received every hash ID. I used AllToAll to send each column to its table owner and return the vectors. In a separate test with model routing, throughput rose from 17,730 to 18,597 new tok/s/NPU, <b>up 4.89%</b>.</td>
    <td>randgun <a href="https://github.com/randgun/sglang/pull/55">#55</a> <a href="https://github.com/randgun/sglang/pull/125">#125</a></td>
  </tr>
  <tr>
    <td><b>CP8 prefill</b></td>
    <td>I fixed context-parallel metadata setup. When a single request needs only the last token’s logits, each rank sends its final hidden row. A 16K chunk on eight ranks now gathers <b>8 rows instead of 16,384</b>.</td>
    <td>Ascend <a href="https://github.com/Ascend/sglang/pull/1571">#1571</a></td>
  </tr>
</table>

Benchmarks · [AllGather comparison](https://github.com/AkiYangDev/sglang/issues/3) · [Separate 1214 runs at five chunk sizes](https://github.com/AkiYangDev/sglang/issues/18) · <a href="https://github.com/AkiYangDev/sglang/issues/30">128K cold prefill</a>

The [resident Engram test](https://github.com/sgl-project/sglang/pull/63338) completed 1,664 timed requests on eight 32-core 950DTs with speculation off, 128K input, 124K cached and one output token. In a separate gate test with rotation and an image mask, chunking cut peak memory from 18.23 to 12.60 GiB.

</details>

<a id="dspark"></a>

### DSpark · Graph replay and shrinking batches

I moved verification setup to a side stream while the main stream ran embedding and RoPE. Indexer layers reused compressed lengths and remainders. In [two full-model comparisons](https://github.com/randgun/sglang/pull/153) on eight 950DTs with 128K inputs and four requests per DP rank, mean decode step time fell **6.95%** and **5.88%**.

<p align="center">
  <picture>
    <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="assets/dspark-streams-en-mobile-dark.svg" />
    <source media="(max-width: 600px)" srcset="assets/dspark-streams-en-mobile-light.svg" />
    <source media="(prefers-color-scheme: dark)" srcset="assets/dspark-streams-en-dark.svg" />
    <img src="assets/dspark-streams-en-light.svg" width="100%" alt="Verification setup overlaps embedding and RoPE. Separate events let attention use its metadata while the side stream finishes the indexer tables." />
  </picture>
</p>

On GPU, I made batch size a runtime argument in the [sliding-window KV commit kernel](https://github.com/sgl-project/sglang/pull/59599), now in SGLang main. Sampling on eight H20-3e GPUs created **zero new Triton binaries after capture, down from 28**. Warm decode throughput stayed within 0.2% of baseline.

<details>
<summary>Decode · KV writes, multi-node execution and compile times</summary>

**Steady-state decode.** I benchmarked eight Ascend 950s at a concurrency of 576 with 128K input tokens, 1K output tokens and **99.90% prefix reuse**.

<table>
  <tr>
    <th align="left" width="156">Area</th>
    <th align="left" width="530">Implementation and results</th>
    <th align="left" width="160">PR / runs</th>
  </tr>
  <tr>
    <td><b>Shared prefixes</b></td>
    <td>I reduced copies during prefix insertion, reused DSpark commit kernels and overlapped part of the Q and KV computation. All 2,304 requests succeeded. The 1,719 requests in the 58.76-second steady-state window yielded <b>3,744.71 output tok/s/NPU</b> at a mean TPOT of 17.637 ms.</td>
    <td>Ascend <a href="https://github.com/Ascend/sglang/pull/1603">#1603</a><br /><a href="https://github.com/AkiYangDev/sglang/issues/12">Run logs</a><br /><a href="https://github.com/AkiYangDev/sglang/blob/eb080b7aa25240cf5b376454500c87e00d9d1106/s576m-verified.json">Window data</a></td>
  </tr>
  <tr>
    <td><b>Target verification</b></td>
    <td>Graph replay queued 173 metadata tasks before embedding. I overlapped verification setup with embedding and RoPE, then reused compressed lengths and remainders across indexer layers. With 128K inputs and four requests per DP rank on eight 950DTs, mean decode step time fell <b>6.95%</b> and <b>5.88%</b> in two full-model runs.</td>
    <td>randgun <a href="https://github.com/randgun/sglang/pull/153">#153</a></td>
  </tr>
  <tr>
    <td><b>Draft model</b></td>
    <td>I switched the draft <code>wo_a</code> projection to BF16 batched matmul, fused mHC across five sublayer boundaries and wrote quantized MegaMHC outputs directly into the MegaMoE input buffer. At 32 requests per rank, the FFN change saved about <b>0.15 ms</b> of draft input preparation per verification step.</td>
    <td>randgun<br /><a href="https://github.com/randgun/sglang/pull/142">#142</a> <a href="https://github.com/randgun/sglang/pull/149">#149</a> <a href="https://github.com/randgun/sglang/pull/155">#155</a></td>
  </tr>
  <tr>
    <td><b>Draft KV writes</b></td>
    <td>I computed draft write slots directly for the 528-byte sliding-window KV layout. Sharing RoPE lookups across three draft layers cut Gather and Cast from <b>six calls to two each</b>. I checked the writes byte for byte.</td>
    <td>randgun<br /><a href="https://github.com/randgun/sglang/pull/148">#148</a> <a href="https://github.com/randgun/sglang/pull/167">#167</a> <a href="https://github.com/randgun/sglang/pull/172">#172</a></td>
  </tr>
  <tr>
    <td><b>Target KV writes</b></td>
    <td>I fused RMSNorm, RoPE and FP4 storage for C1/C2 into one TileLang kernel. On EP8 rank 0, the four writes per step took <b>22.215 µs in total, down from 108.124 µs</b>. Outputs matched bit for bit on 4,114 rows at each of two RoPE widths.</td>
    <td>randgun <a href="https://github.com/randgun/sglang/pull/164">#164</a></td>
  </tr>
  <tr>
    <td><b>SWA and EP32</b></td>
    <td>I made the graph read and write the sliding-window ring directly. The DP0 trace on one EP8 node showed <b>160 fewer KV transfers per step</b> averaged over three consecutive full-batch steps. Each of 40 target layers saved two gather/scatter pairs, one to load KV history and one to write back new KV. I combined this with paged Index-K and fused Indexer QW in #156. A teammate integrated the changes into four-node EP32 decode.</td>
    <td>randgun<br /><a href="https://github.com/randgun/sglang/pull/165">#165</a> <a href="https://github.com/randgun/sglang/pull/166">#166</a><br /><a href="https://github.com/randgun/sglang/pull/156">#156</a> → <a href="https://github.com/randgun/sglang/pull/186">#186</a></td>
  </tr>
</table>

**DSpark compilation stalls as requests finish.** At a verification width of six, a batch shrinking from eight requests to seven changed the paged sliding-window attention (SWA) commit kernel’s slot count from 48 to 42. Triton compiled a new binary for the smaller batch. I [made batch size a runtime argument](https://github.com/sgl-project/sglang/pull/59599). On one H20-3e, the first 17 synchronized calls from batch size 80 down to 64 took **0.80 ms instead of 677.17 ms**, including compilation. Warm decode throughput on eight H20-3e GPUs stayed within 0.2% of baseline.

**DSpark mixed batches.** I [tested mixed chunk scheduling on 910C](https://github.com/AkiYangDev/sglang/issues/46) with 32 requests, each with 32K input tokens, 28K cached and 1,000 output tokens. The scheduler reserved six verification slots per decoding request even though this path ran prefill and verification separately. Across two runs, output throughput averaged 709.44 tokens/s with mixing off, 671.59 with it on and **704.47** after I removed the reservation from the chunk budget. [DFlash and MTP verification design](https://github.com/AkiYangDev/sglang/issues/47)

</details>

<details>
<summary>More results and contributions · Verification kernels, prefix caching and the 1202 branch</summary>

<table>
  <tr>
    <th align="left" width="156">Area</th>
    <th align="left" width="530">Implementation and results</th>
    <th align="left" width="160">PR / runs</th>
  </tr>
  <tr>
    <td><b>Verify inputs</b></td>
    <td>One launch prepares virtual KV slots, positions and the anchor token. Separately, fusing C1/C2 row preparation for static verification cut kernel time from <b>57.19 to 4.17 µs</b> at batch size 8. All 65 cases matched. Direct C1 page writes and parallel work across cores passed another 77 cases.</td>
    <td>randgun <a href="https://github.com/randgun/sglang/pull/143">#143</a><br />sglang1 <a href="https://github.com/BourneSun0527/sglang1/pull/4">#4</a> <a href="https://github.com/BourneSun0527/sglang1/pull/7">#7</a></td>
  </tr>
  <tr>
    <td><b>Wide DSpark windows</b></td>
    <td>On 910C, the first decode step after a 128K prefill failed with a 20-token window. Only the first 16 KV slots were correct. I fixed the full-window lookup in SGLang and tiled the kernel reads and writes in groups of 16. All <b>216 cases</b> matched the CPU reference.</td>
    <td>Ascend <a href="https://github.com/Ascend/sglang/pull/1580">#1580</a><br />Kernel <a href="https://github.com/sgl-project/sgl-kernel-npu/pull/925">#925</a></td>
  </tr>
  <tr>
    <td><b>Paged indexer</b></td>
    <td>Reuse a compact page table to rescore candidate blocks across layers on Ascend 910C.</td>
    <td>Ascend <a href="https://github.com/Ascend/sglang/pull/1577">#1577</a></td>
  </tr>
  <tr>
    <td><b>PD handoff</b></td>
    <td>On 910C, enabling DSpark only on decode gave DeepSeek V4 Flash unequal C4 rings of 8 and 16 rows. I switched to peer-local row addressing to fix the HTTP 500 at handoff.</td>
    <td>SGLang <a href="https://github.com/sgl-project/sglang/pull/47934">#47934</a></td>
  </tr>
  <tr>
    <td><b>128K cache tiers</b></td>
    <td>I used server counters to identify which tier served each workload. L1 served about <b>90%</b> of input tokens with a shared prefix (128K/1, 400 requests, concurrency 100). In a separate multi-prefix run (128K/1K, 240 requests, concurrency 60), Mooncake storage served <b>90%</b> of input tokens over the full run, with zero device or host hits.</td>
    <td><a href="https://github.com/AkiYangDev/sglang/issues/25">L1 #25</a><br /><a href="https://github.com/AkiYangDev/sglang/issues/26">HiCache #26</a></td>
  </tr>
</table>

I contributed to [randgun/sglang’s dsv41-perf-1202 branch](https://github.com/randgun/sglang/tree/dsv41-perf-1202) through direct PRs and integrations by teammates.

- **Attention.** I brought paged C1 Index-K, direct ring access ([#165](https://github.com/randgun/sglang/pull/165)), QW fusion ([#166](https://github.com/randgun/sglang/pull/166)) and cross-layer reuse ([#169](https://github.com/randgun/sglang/pull/169)) together in [#156](https://github.com/randgun/sglang/pull/156). The [team integration](https://github.com/randgun/sglang/pull/186) includes that series.
- **Draft KV.** I computed SWA slots directly in [#167](https://github.com/randgun/sglang/pull/167). A teammate [cherry-picked](https://github.com/randgun/sglang/commit/4c904405ed9b726a116f38920fdae3e2f90edae3) my [static Verify and 528-byte KV commit work](https://github.com/BourneSun0527/sglang1/pull/1) into [#188](https://github.com/randgun/sglang/pull/188).
- **Benchmark routing.** My [MegaGate round-robin change](https://github.com/BourneSun0527/sglang1/pull/12) is part of [#194](https://github.com/randgun/sglang/pull/194). It generates simulated routes inside the gate kernel.

[More contributions to the 1202 branch](https://github.com/randgun/sglang/pulls?q=is%3Apr+is%3Amerged+author%3AAkiYangDev+base%3Adsv41-perf-1202)

</details>

<a id="vision"></a>

## DeepSeek V4.1 Flash · Multimodal inference

I split Ascend image support into three PRs covering [image inputs and chunked prefill](https://github.com/sgl-project/sglang/pull/59860), [packing and distributing images across ranks](https://github.com/sgl-project/sglang/pull/62102), and [optional kernel fusion and graph replay](https://github.com/sgl-project/sglang/pull/62103). My [design notes](https://github.com/AkiYangDev/sglang/issues/48) follow an image from pixels to token positions.

I [stored Engram scales alongside FP8 codes in host memory](https://github.com/sgl-project/sglang/pull/62265), reducing weight memory from 86.45 to **80.72 GiB per NPU**. With this layout fixed across four 950DTs, I tested the effects of expanding serving capacity and switching the MoE decode backend on mixed image workloads.

**Mixed image workloads.** All three configurations below kept scales in host memory and used TP4, EP4 and attention DP4. Eight clients mixed one- and three-image prompts with 128, 512 or 1,024 output tokens. Each configuration completed 336 requests with no failures or prefix hits. I measured TTFT from submission to the first nonempty text chunk.

<p align="center">
  <picture>
    <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="assets/vision-serving-en-mobile-dark.svg" />
    <source media="(max-width: 600px)" srcset="assets/vision-serving-en-mobile-light.svg" />
    <source media="(prefers-color-scheme: dark)" srcset="assets/vision-serving-en-dark.svg" />
    <img src="assets/vision-serving-en-light.svg" width="100%" alt="Baseline, larger pools, then MC² decode. P95 TTFT was 7.59, 0.80 and 0.83 seconds. Total output throughput was 338.39, 366.46 and 415.30 tok/s." />
  </picture>
</p>

1. [Reducing queueing](https://github.com/AkiYangDev/sglang/issues/51#issuecomment-8135917703). I doubled each DP rank’s request limit from two to four and its KV pool from 8,192 to 16,384 tokens. I also extended decode graph coverage from batch sizes 1–2 to 1–4. The number of requests waiting over five seconds for text fell from **32 to zero**.
2. [Speeding up decode](https://github.com/AkiYangDev/sglang/issues/51#issuecomment-8136683383). With the larger pools, I kept MegaMoE for prefill and switched decode to MC² with a dispatch capacity of four per rank. Total output throughput rose another **13.33%**.

<details>
<summary>Memory and long outputs · Fixed routing and an 84 GiB budget</summary>

**Saving 5.73 GiB per NPU.** On four Ascend 950DTs running DeepSeek V4.1 Flash 1214, Engram already stored FP8 codes in host memory, but each NPU still held a full copy of the scales. I [packed the scales into the same row as the codes](https://github.com/sgl-project/sglang/pull/62265) so one lookup fetches both. After graph capture, the minimum free HBM across the four NPUs rose from **1.51 to 7.24 GiB**. The host pool grew from 184 to 208 GiB, and median lookup and dequantization time for 622 tokens rose from 289 to 340 µs. Both layouts returned identical text for all 117 request pairs.

**Fixed routing.** I [tested six combinations](https://github.com/AkiYangDev/sglang/issues/51#issuecomment-8136683383) of input length (427, 1,258 or 2,553 tokens) and concurrency (four or eight). Each configuration served 108 requests with 1,024 output tokens each. Switching decode to MC² raised aggregate output throughput from 393.74 to **457.22 tok/s (+16.12%)** and cut median time per output token from 15.54 to **13.23 ms**.

**Shared KV capacity.** In a separate [short test on four 96 GiB 950DTs](https://github.com/AkiYangDev/sglang/issues/76), I reserved 12 GiB per NPU and used attention TP4 with DP1. Four simultaneous single-image requests needed 20,480 slots in total, each with 4,096 input and 1,024 output tokens. I kept the per-request context limit at 8,192 and expanded the shared KV pool from 8,192 to 21,504 slots. Logs went from one request decoding and three queued to all four decoding together. The slowest TTFT fell from 40.15 seconds to **2.93–2.96 seconds** across three repeat runs.

</details>

<details>
<summary>Eight-NPU scheduling · SGLang and vLLM Ascend</summary>

I [compared the original combined SGLang implementation with vLLM Ascend](https://github.com/AkiYangDev/sglang/issues/50) on the same eight Ascend 950DTs. Each configuration completed 400 requests without errors. I fixed output length at 16 tokens and disabled speculative decoding, prefix reuse and cross-request image caching. TTFT runs from dispatch to the first nonempty content chunk.

<p align="center">
  <picture>
    <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="assets/vision-ttft-en-mobile-dark.svg" />
    <source media="(max-width: 600px)" srcset="assets/vision-ttft-en-mobile-light.svg" />
    <source media="(prefers-color-scheme: dark)" srcset="assets/vision-ttft-en-dark.svg" />
    <img src="assets/vision-ttft-en-light.svg" width="100%" alt="P50 TTFT for one and three JPEGs at concurrency 8. Default SGLang 526.39 and 573.10 ms, tuned SGLang 240.43 and 274.62 ms, vLLM Ascend 502.64 and 624.59 ms." />
  </picture>
</p>

I adjusted two scheduler settings to batch image work across ranks and return prefill results before submitting the next batch. Against SGLang’s defaults, median TTFT fell **44.5%–54.3%** across six inputs at concurrency eight. At concurrency one, the first chunk also arrived earlier, but median end-to-end latency rose **5.5%–13.9%**.

</details>

<details>
<summary>Vision encoding, attention sharding and visual routing</summary>

<table>
  <tr>
    <th align="left" width="196">Area</th>
    <th align="left" width="650">Implementation and results</th>
  </tr>
  <tr>
    <td><a href="https://github.com/sgl-project/sglang/pull/62102">Parallel ViT</a></td>
    <td>Ranks compare their ordered lists of cache misses before entering collectives. If they agree, they split work by image or query row and restore the original order. Otherwise each rank encodes locally.</td>
  </tr>
  <tr>
    <td><a href="https://github.com/sgl-project/sgl-kernel-npu/pull/1291">BF16 operators</a></td>
    <td>I fused residual addition and RMSNorm on 910C while preserving BF16 rounding. At TP4, residual updates across 32 blocks fell from 192 launches to 64. Median time from a 574 × 424 JPEG to embeddings fell from <b>19.01 to 17.41 ms</b>.</td>
  </tr>
  <tr>
    <td><a href="https://github.com/sgl-project/sglang/pull/62103">Graph replay</a></td>
    <td>On 910C at TP2, enabling fusion and replay cut median latency for a 64 × 64 grid from <b>44.45 to 35.24 ms</b>. I timed resident patches to embeddings on rank 0 over calls 8–15. On 950DT, I tested TP2, TP4 and TP8 with all 266 vision checkpoint tensors. All 192 calls per rank matched local, single-image encoding exactly.</td>
  </tr>
  <tr>
    <td><a href="https://github.com/sgl-project/sglang/pull/61359">Image placeholders</a></td>
    <td>I expanded image placeholders directly from token IDs, skipping a full text decode. On one H20-3e with a 32K prompt, one image and preprocessing cache disabled, processing the input through vision embedding took <b>33.25 ms, down from 40.48 ms</b>.</td>
  </tr>
  <tr>
    <td><a href="https://github.com/sgl-project/sglang/pull/60711">Patch cache</a></td>
    <td>I kept patch bytes instead of converting to BF16 and back. On H20 with Rust preprocessing and reuse-based cache admission, median vision time on the second submission of a 2400 × 1700 PNG fell from <b>161.35 to 105.47 ms</b>.</td>
  </tr>
</table>

[Single-image parallelism on 910C](https://github.com/AkiYangDev/sglang/issues/49) · [Two-image ablation](https://github.com/AkiYangDev/sglang/issues/41) · [Fewer cache lookups](https://github.com/sgl-project/sglang/pull/61358)

| Change | Implementation |
| :--- | :--- |
| [TP4 attention](https://github.com/sgl-project/sglang/pull/62651) | Handled queries padded to 64 heads and alignment rows, then restored each rank’s valid output. |
| [QKV + RoPE](https://github.com/sgl-project/sgl-kernel-npu/pull/1398) | Wrote head-first QKV during the split to avoid three transposes. Embeddings matched the previous fused path byte for byte on ten TP1 inputs on 950DT. |
| [Visual routing](https://github.com/sgl-project/sglang/pull/63366) | Selected the routing bias per token. Four CANN graph replays selected the expected experts as image positions moved or disappeared. |

</details>

<a id="npu-kernels"></a>

## Ascend kernels and numerical accuracy

I develop kernels in Ascend C, TileLang and CANNBot-DSL and use layer replays and full-model comparisons to trace numerical differences.

**KV page remapping.** Moving KV pages without changing their contents altered one BF16 element in layer 12 of a DeepSeek V4.1 Flash request. In [sgl-kernel-npu #1396](https://github.com/sgl-project/sgl-kernel-npu/pull/1396), I changed the sparse attention kernel to read KV rows in sparse-index order while retaining paired DMA where possible. I replayed 48 prompts selected around earlier divergences on fixed DP ranks with prefix caching off. These counts compare the first two passes of each build.

| Requests identical across two passes | Before | After |
| :--- | :--- | :--- |
| First token | 42/48 | **48/48** |
| All 12 generated tokens | 34/48 | **48/48** |
| Top-5 tokens and log probabilities at every step | 23/48 | **48/48** |

<details>
<summary>Sparse TopK, sampling and CANNBot-DSL</summary>

<p align="center">
  <picture>
    <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="assets/topk-control-en-mobile-dark.svg" />
    <source media="(max-width: 600px)" srcset="assets/topk-control-en-mobile-light.svg" />
    <source media="(prefers-color-scheme: dark)" srcset="assets/topk-control-en-dark.svg" />
    <img src="assets/topk-control-en-light.svg" width="100%" alt="First tokens matched on 65 of 80 prompts across fusion modes and 68 of 80 with fusion off twice. After the selector fix, all 80 matched across fusion modes, including full-vocabulary logits." />
  </picture>
</p>

MoE outputs matched layer by layer with shared-expert fusion on and off. Yet two full-model runs with fusion disabled disagreed on the first token for 12 prompts. I traced the difference to the sparse attention selector. When more keys tied at the BF16 cutoff than there were slots left in the top 512, page traversal order determined which token IDs the kernel selected. After I stabilized that order, **first tokens and full-vocabulary logits matched bit for bit on all 80 prompts** with fusion on and off.

<table>
  <tr>
    <th align="left" width="156">Area</th>
    <th align="left" width="530">Changes and results</th>
    <th align="left" width="160">PR</th>
  </tr>
  <tr>
    <td><b>QLI TopK</b></td>
    <td>I replaced scalar seed reads with one aligned 32-byte MTE2 transfer. Unstable rows fell from <b>995 and 1,058 to zero</b> in two 4,096-row replays. Kernel latency rose 0.34% and 0.28%. Two separate eight-NPU prefill runs matched on all 768 first tokens and all 256 sampled full-vocabulary FP32 logit vectors, bit for bit.</td>
    <td>Kernel <a href="https://github.com/sgl-project/sgl-kernel-npu/pull/1146">#1146</a></td>
  </tr>
  <tr>
    <td><b>Greedy sampling</b></td>
    <td>I increased the DSpark greedy Markov sampling tile to 4,096 elements. With a 129,280-token vocabulary, partial results per row fell from 127 to 32. Median kernel replay time fell from <b>26.65 to 19.86 µs</b> at batch 8 and from <b>581.04 to 329.55 µs</b> at batch 256. Token IDs matched at all six batch sizes.</td>
    <td>Kernel <a href="https://github.com/sgl-project/sgl-kernel-npu/pull/1181">#1181</a></td>
  </tr>
  <tr>
    <td><b>Engram scales</b></td>
    <td>A shift on int32 inputs dispatched an int64 kernel. I built the FP32 bit patterns in one int32 buffer instead. On one 950DT at 25,728 × 24 × 8, median E8M0 scale decoding time fell from <b>57.32 ms to 80.66 µs</b>. All 256 byte values matched the reference bit for bit.</td>
    <td>SGLang <a href="https://github.com/sgl-project/sglang/pull/53702">#53702</a></td>
  </tr>
  <tr>
    <td><b>CANN<wbr>Bot-DSL</b></td>
    <td>I co-authored the migration of four DeepSeek V4.1 compute operators and three metadata operators to sgl-kernel-npu and their integration into SGLang. I then added the <code>_dsl</code> suffix to all seven public APIs and registry keys to avoid name collisions with CANN operators.</td>
    <td>Kernel <a href="https://github.com/sgl-project/sgl-kernel-npu/pull/964">#964</a> <a href="https://github.com/sgl-project/sgl-kernel-npu/pull/1012">#1012</a><br />SGLang <a href="https://github.com/sgl-project/sglang/pull/47660">#47660</a></td>
  </tr>
</table>

</details>

<details>
<summary>DeepGEMM-Ascend · Shared experts, weight packing and quantization</summary>

<p align="center">
  <picture>
    <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="assets/mega-rows-en-mobile-dark.svg" />
    <source media="(max-width: 600px)" srcset="assets/mega-rows-en-mobile-light.svg" />
    <source media="(prefers-color-scheme: dark)" srcset="assets/mega-rows-en-dark.svg" />
    <img src="assets/mega-rows-en-light.svg" width="100%" alt="Compared with the initial PR, kernel latency fell by 0.91% and 0.93% at 4,096 rows per rank, 1.11% at 8,192 rows, and 4.14% with mixed row counts." />
  </picture>
</p>

<table>
  <tr>
    <th align="left" width="156">Area</th>
    <th align="left" width="530">Changes and results</th>
    <th align="left" width="160">PR</th>
  </tr>
  <tr>
    <td><b>MoE prefill</b></td>
    <td>I released shared-expert outputs in row groups so Combine could start earlier, then shortened the initial Linear1 phase. With mixed row counts across eight 950DTs (EP8), median MegaMoE kernel latency fell from 3.06905 to 2.94198 ms (<b>−4.14%</b>) versus the initial PR. BF16 outputs matched bit for bit on all ranks.</td>
    <td>Deep<wbr>GEMM <a href="https://github.com/deepseek-ai/DeepGEMM-Ascend/pull/51">#51</a></td>
  </tr>
  <tr>
    <td><b>Shared input</b></td>
    <td>I added an optional <code>shared_<wbr>input=<wbr>(x, sf)</code> argument to MegaMoE so the FP8 shared expert and the FP4 routed experts can use different activation scales for the same rows.</td>
    <td>Deep<wbr>GEMM <a href="https://github.com/deepseek-ai/DeepGEMM-Ascend/pull/50">#50</a></td>
  </tr>
  <tr>
    <td><b>FP8 × FP4</b></td>
    <td>I ported DeepGEMM-Ascend MegaMoE to sgl-kernel-npu for EP8 with FP8 inputs, FP4 routed experts and an FP8 shared expert. Both APIs matched the CPU reference for 64 routing masks and target → draft → target switches.</td>
    <td>sgl-kernel-npu <a href="https://github.com/sgl-project/sgl-kernel-npu/pull/1235">#1235</a></td>
  </tr>
  <tr>
    <td><b>Shared expert</b></td>
    <td>I fused shared and routed expert execution. In full-model tests on eight 950DTs with 4K new tokens per request, prefill throughput rose <b>2.84%</b>. Two fixed-input decode runs gained <b>6.54%</b> and <b>7.87%</b>.</td>
    <td>randgun <a href="https://github.com/randgun/sglang/pull/41">#41</a> <a href="https://github.com/randgun/sglang/pull/57">#57</a></td>
  </tr>
  <tr>
    <td><b>28-core EP8</b></td>
    <td>I implemented single-node EP8 communication with MTE and added an option to apply routing weights after the second matrix multiply. Across <b>40 cases</b> in low-latency mode (20 cores) and regular mode (28 cores), every rank matched the CPU reference exactly in BF16.</td>
    <td>Deep<wbr>GEMM-pub <a href="https://github.com/baimangmang3/DeepGEMM-Ascend-public/pull/65">#65</a></td>
  </tr>
  <tr>
    <td><b>Shared expert stream</b></td>
    <td>I tracked the pending shared expert event in DeepEP. The main stream waits before combining outputs, or before an eager break in a breakable CUDA graph, then clears the event. All 128 CPU cases matched the original outputs and call order. All 128 outputs also matched with Ascend 950 streams and events.</td>
    <td>SGLang <a href="https://github.com/sgl-project/sglang/pull/62413">#62413</a></td>
  </tr>
</table>

**CANN and DeepGEMM kernel comparison.** I [replayed MegaMoE across eight 28-core NPUs](https://github.com/AkiYangDev/sglang/issues/40) with shared experts fused in both implementations. CANN took less time at 72 target-model rows per rank. DeepGEMM took **7.93% less time at 288 rows** and **10.48% less at 432**. At 288 rows, I held the shared expert input fixed and moved routing weights after the second matrix multiply. The relative L2 difference between the two outputs fell from **3.55% to 0.23%**.

In an [eight-NPU MegaMoE replay](https://github.com/AkiYangDev/sglang/issues/106) at 64 rows per rank with direct writes, switching routed experts from W4A8 to [W4A4](https://github.com/AkiYangDev/sglang/pull/107) reduced kernel time from 872.52 to 571.48 µs. Relative L2 differences versus W4A8 ranged from 20.32% to 21.95% across six synthetic sizes.

[Full wheel build option](https://github.com/baimangmang3/DeepGEMM-Ascend-public/pull/66)

**Experiments in my forks** · [Prefill sizing](https://github.com/AkiYangDev/sglang/pull/110) · [Kernel warmup](https://github.com/AkiYangDev/sglang/pull/112) · [Single-bank Combine](https://github.com/AkiYangDev/DeepGEMM-Ascend/pull/3) · [Compact workspace](https://github.com/AkiYangDev/sglang/pull/113) · [Separate decode workspace](https://github.com/AkiYangDev/sglang/pull/114)

</details>

<a id="issues"></a>

## Issues I investigated in SGLang

I [traced a scheduling error](https://github.com/sgl-project/sglang/issues/62107) to an image with a 48 × 72 grid. The scheduler counted 1,608 patches instead of 3,456. After I [switched to the actual grid](https://github.com/sgl-project/sglang/pull/62108), a CPU replay split 12 images into two groups of 38,016 and 3,456 patches, both under the 40,960 limit.

<details>
<summary>Scheduling, streaming, EPLB statistics and compilation</summary>

<table>
  <tr>
    <th align="left" width="196">Issue / PR</th>
    <th align="left" width="650">Findings and evidence</th>
  </tr>
  <tr>
    <td><b>Input IDs</b><br /><sub><a href="https://github.com/sgl-project/sglang/issues/61880">#61880</a> → <a href="https://github.com/sgl-project/sglang/pull/53718">#53718</a></sub></td>
    <td>On eight H20-3e GPUs with 256 uncached tokens in a 128K prompt, Python still called a helper for every ID. I inlined the integer check while validating all IDs. TTFT fell in all 48 pairs by a median of <b>9.98 ms</b>.</td>
  </tr>
  <tr>
    <td><b>Prefill queue</b><br /><sub><a href="https://github.com/sgl-project/sglang/issues/62087">#62087</a></sub></td>
    <td>With <code>ignore_<wbr>eos</code> enabled, the scheduler scanned all prior requests for each candidate. A CPU replay of 512 short requests in one pass triggered <b>263,168</b> length checks.</td>
  </tr>
  <tr>
    <td><b>Stream IDs</b><br /><sub><a href="https://github.com/sgl-project/sglang/issues/62105">#62105</a></sub></td>
    <td>I reproduced a mismatch between completion IDs and routed experts on CPU. Reversing the arrival order of the first two results changed the experts reported for the third prompt’s ID.</td>
  </tr>
  <tr>
    <td><b>Batch routing</b><br /><sub><a href="https://github.com/sgl-project/sglang/issues/62086">#62086</a></sub></td>
    <td>Each prompt needed 36 tokens. Enabling response details made the router treat the batch as one sequence and switch from the 64-token bucket to the 128-token bucket.</td>
  </tr>
  <tr>
    <td><b>EPLB statistics</b><br /><sub><a href="https://github.com/sgl-project/sglang/issues/48603">#48603</a> → <a href="https://github.com/sgl-project/sglang/pull/48751">#48751</a></sub></td>
    <td>In a 200-entry load history I found <b>100 empty draft records</b>. Excluding them restored all 200 target observations.</td>
  </tr>
  <tr>
    <td><b>DSpark compile</b><br /><sub><a href="https://github.com/sgl-project/sglang/issues/59822">#59822</a> → <a href="https://github.com/sgl-project/sglang/pull/59599">#59599</a></sub></td>
    <td>I warmed up one batch size and ran 13 smaller ones on H20, A100 and T4. Each GPU needed <b>one SWA binary instead of 14</b>, including warmup.</td>
  </tr>
</table>

</details>

<details>
<summary>More findings · KV offload, benchmark clients and tokenization</summary>

<table>
  <tr>
    <th align="left" width="196">Issue / PR</th>
    <th align="left" width="650">Findings and evidence</th>
  </tr>
  <tr>
    <td><b>KV offload</b><br /><sub><a href="https://github.com/sgl-project/sglang/issues/53749">#53749</a></sub></td>
    <td>The decode worker copied a 128K prompt before checking whether it could offload a full stride. In an isolated replay, checking the length first cut peak Python allocation on the early return from <b>1 MiB to 96 B</b>.</td>
  </tr>
  <tr>
    <td><b>Benchmark client</b><br /><sub><a href="https://github.com/sgl-project/sglang/issues/53747">#53747</a> → <a href="https://github.com/sgl-project/sglang/pull/53726">#53726</a></sub></td>
    <td>The client copied identical 128K token ID lists for 128 requests. Sharing one list cut private memory growth during dataset preparation from <b>138.21 to 10.75 MiB</b>. In the <a href="https://github.com/sgl-project/sglang/pull/53762">HiCache benchmark</a> with 64 requests of 70,000 tokens each and 100% prefix sharing, the client now keeps one ID list instead of 64.</td>
  </tr>
  <tr>
    <td><b>Tokenization</b><br /><sub><a href="https://github.com/sgl-project/sglang/issues/53748">#53748</a> → <a href="https://github.com/sgl-project/sglang/pull/53760">#53760</a></sub></td>
    <td>The sampler encoded the same text for every prefix-only request. Sharing the rendered prefix reduced first-turn encodes from 32 to 1 for a group of 32 requests with a 32K prefix.</td>
  </tr>
  <tr>
    <td><b>Detokenization</b><br /><sub><a href="https://github.com/sgl-project/sglang/issues/53759">#53759</a> → <a href="https://github.com/sgl-project/sglang/pull/53757">#53757</a></sub></td>
    <td>I removed redundant checks and copies of parsed token IDs. For one 128K input, Python handler time fell from 24.54 to 17.40 ms.</td>
  </tr>
</table>

<a href="https://github.com/sgl-project/sglang/issues/59668">SSE event parsing broke warmup</a> · <a href="https://github.com/sgl-project/sglang/issues/59681">Apostrophes caused incorrect citations</a>

</details>

<a id="host-and-runtime"></a>

## InferRSI · Benchmark reliability

I’ve filed [**18 issues**](https://github.com/InferMatrixLab/InferRSI/issues?q=is%3Aissue+author%3AAkiYangDev) and submitted [**11 pull requests**](https://github.com/InferMatrixLab/InferRSI/pulls?q=is%3Apr+author%3AAkiYangDev) to InferRSI, [**all 11 merged**](https://github.com/InferMatrixLab/InferRSI/pulls?q=is%3Apr+is%3Amerged+author%3AAkiYangDev). I verify throughput against request traces, reproduce scoring errors locally and write regression tests.

**DeepSeek V4.1 Flash.** I recalculated throughput from the [public request traces for Case 23](https://github.com/InferMatrixLab/InferRSI/issues/1762). Each run served 576 requests at concurrency 216, with 128K input and 1K output tokens per request. I divided each run’s output rate by eight decode cards and took the median of two runs per configuration.

<table>
  <tr>
    <th align="left" width="196">Per card</th>
    <th align="left" width="650">Output throughput · Baseline → optimized</th>
  </tr>
  <tr>
    <td>Steady state<br /><b>+20.80%</b></td>
    <td><b>1,132.92 → 1,368.54 tokens/s</b>. AISBench counted the full output of all 360 requests that started in the window. Of those, 216 finished after it closed.</td>
  </tr>
  <tr>
    <td>Full run<br /><b>+6.16%</b></td>
    <td><b>918.53 → 975.16 tokens/s</b>. I counted the output of all 576 requests and timed the batch from the first dispatch to the last completion.</td>
  </tr>
</table>

<details>
<summary>Speculative decoding counters and steady-state windows</summary>

I proposed reporting full-run duration and throughput alongside the steady-state rate so readers can estimate how long a batch will take.

**Speculative decoding.** In [#1725](https://github.com/InferMatrixLab/InferRSI/issues/1725), I showed why acceptance rates need actual proposal counts. Suppose the decoder accepts 1.5 tokens per draft, up from 1.2. At two proposed tokens per draft, acceptance rises from 60% to **75%**. If the new drafts contain three tokens each, it falls to **50%**.

</details>

<details>
<summary>Qwen4 P/D replay · Why did decode throughput rise 54.24% when both requests finished later?</summary>

In a [CPU replay of Qwen4 P/D](https://github.com/InferMatrixLab/InferRSI/issues/1684), I sent two requests together, each with 32 output tokens. I changed only the timestamps. Both requests finished later, yet **decode throughput rose 54.24%**. The first token arrived 250 ms later and the last just 35.5 ms later, shrinking the decode window. Measured from dispatch through the end of the run, **output throughput fell 4.69%**.

<p align="center">
  <picture>
    <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="assets/timing-en-mobile-dark.svg" />
    <source media="(max-width: 600px)" srcset="assets/timing-en-mobile-light.svg" />
    <source media="(prefers-color-scheme: dark)" srcset="assets/timing-en-dark.svg" />
    <img src="assets/timing-en-light.svg" width="100%" alt="Decode time fell from 610 to 395.5 ms while wall time rose from 721 to 756.5 ms." />
  </picture>
</p>

</details>

<details>
<summary>Timing, request collection and output validation</summary>

### Timing and request collection

<table>
  <tr>
    <th align="left" width="196">Issue → PR</th>
    <th align="left" width="650">What I reproduced and changed</th>
  </tr>
  <tr>
    <td><b>Token counts</b><br /><sub><a href="https://github.com/InferMatrixLab/InferRSI/issues/1716">#1716</a> → <a href="https://github.com/InferMatrixLab/InferRSI/pull/1722">#1722</a></sub></td>
    <td>With a 128-token cap and a fixed 280 ms span, reporting 129 tokens changed TPOT from <b>2.2047 to 2.1875 ms/token</b>, enough to pass a 2.2 ms/token limit. My fix rejects excess counts at collection and marks the replay inconclusive.</td>
  </tr>
  <tr>
    <td><b>Throughput timing</b><br /><sub><a href="https://github.com/InferMatrixLab/InferRSI/issues/1686">#1686</a> → <a href="https://github.com/InferMatrixLab/InferRSI/pull/1703">#1703</a></sub></td>
    <td>Workers wrote JSON while requests waited in the queue. I moved writes past the timer and final metric snapshots to keep disk latency out of the measurement.</td>
  </tr>
  <tr>
    <td><b>Pass thresholds</b><br /><sub><a href="https://github.com/InferMatrixLab/InferRSI/issues/1711">#1711</a> → <a href="https://github.com/InferMatrixLab/InferRSI/pull/1719">#1719</a><br /><a href="https://github.com/InferMatrixLab/InferRSI/issues/1699">#1699</a> → <a href="https://github.com/InferMatrixLab/InferRSI/pull/1704">#1704</a></sub></td>
    <td>At fixed output length, cutting decode time from 13.2 s to 12 s raised throughput by exactly <b>10%</b>. Rounding turned that pass into a failure. I corrected the throughput, TTFT and TPOT checks and tested the throughput cutoff at ±1 ns.</td>
  </tr>
  <tr>
    <td><b>Local requests</b><br /><sub><a href="https://github.com/InferMatrixLab/InferRSI/issues/1715">#1715</a> → <a href="https://github.com/InferMatrixLab/InferRSI/pull/1721">#1721</a></sub></td>
    <td>Readiness checks passed, but benchmark requests went to a proxy. I made probes, tokenization and generation use the same proxy rules. All <b>seven</b> local requests went directly to the server in each tokenizer mode.</td>
  </tr>
</table>

### Output quality and response integrity

<table>
  <tr>
    <th align="left" width="196">Issue → PR</th>
    <th align="left" width="650">What I reproduced and changed</th>
  </tr>
  <tr>
    <td><b>Stream completion</b><br /><sub><a href="https://github.com/InferMatrixLab/InferRSI/issues/1717">#1717</a> → <a href="https://github.com/InferMatrixLab/InferRSI/pull/1723">#1723</a></sub></td>
    <td>A later <code>stop</code> could hide an earlier <code>length</code>. I updated both Qwen4 collectors to reject conflicting finish reasons for the same choice in either order and record both values.</td>
  </tr>
  <tr>
    <td><b>Qwen3-TTS</b><br /><sub><a href="https://github.com/InferMatrixLab/InferRSI/issues/1712">#1712</a> → <a href="https://github.com/InferMatrixLab/InferRSI/pull/1720">#1720</a></sub></td>
    <td>One of 12 requests returned valid audio but timed out. The run still earned a speedup. My fix requires an explicit <code>stop</code> on the final audio event. A timeout makes the replay inconclusive.</td>
  </tr>
  <tr>
    <td><b>Audio replay</b><br /><sub><a href="https://github.com/InferMatrixLab/InferRSI/issues/1713">#1713</a> · <a href="https://github.com/InferMatrixLab/InferRSI/issues/1714">#1714</a><br />→ <a href="https://github.com/InferMatrixLab/InferRSI/pull/1729">#1729</a></sub></td>
    <td>A truncated WAV could crash the evaluator. My patch returned an inconclusive verdict for <b>196 truncated test cases</b> using synthetic audio. All passed after I restored the files. I also fixed rounding errors at the 5% duration and 10% real-time factor thresholds.</td>
  </tr>
  <tr>
    <td><b>Needle recall</b><br /><sub><a href="https://github.com/InferMatrixLab/InferRSI/issues/1698">#1698</a> → <a href="https://github.com/InferMatrixLab/InferRSI/pull/1705">#1705</a><br /><a href="https://github.com/InferMatrixLab/InferRSI/issues/1710">#1710</a> → <a href="https://github.com/InferMatrixLab/InferRSI/pull/1718">#1718</a></sub></td>
    <td>One of six codes had an extra character, yet all six earned credit. I made collection and replay match complete codes in both tasks. Recall fell from <b>6/6 to 5/6</b> on that test, while valid codes next to Chinese text still matched.</td>
  </tr>
  <tr>
    <td><b>Repetition</b><br /><sub><a href="https://github.com/InferMatrixLab/InferRSI/issues/1688">#1688</a> → <a href="https://github.com/InferMatrixLab/InferRSI/pull/1701">#1701</a></sub></td>
    <td>Writing <code>repeat</code> 32 times without spaces scored 0% repetition. I added a periodicity check that scored the same synthetic sample at <b>96.88%</b>. Both scorers agreed on all 128 real outputs I compared.</td>
  </tr>
</table>

</details>

<details>
<summary>Review and replays · Archive validation, MTP counters and TTFT P95</summary>

<table>
  <tr>
    <th align="left" width="196">Review / Issue</th>
    <th align="left" width="650">What I reproduced</th>
  </tr>
  <tr>
    <td><b>Run IDs</b><br /><sub><a href="https://github.com/InferMatrixLab/InferRSI/pull/1689#discussion_r4998017333">Review #1689</a></sub></td>
    <td>While reviewing the DeepSeek V4.1 Flash archive validator, I reproduced a missed check on 1,280 synthetic records. A run ID that matched a pool name let all <b>128 records</b> from that run escape validation. I verified that checking run IDs before pooling caught the collision.</td>
  </tr>
  <tr>
    <td><b>Missing counters</b><br /><sub><a href="https://github.com/InferMatrixLab/InferRSI/issues/1681">#1681</a> · <a href="https://github.com/InferMatrixLab/InferRSI/issues/1700">#1700</a></sub></td>
    <td>One missing sample inflated accepted tokens per draft from 1.5 to 11.5 in a synthetic replay. Another missing counter was treated as a negative delta and halted collection.</td>
  </tr>
  <tr>
    <td><b>TTFT P95</b><br /><sub><a href="https://github.com/InferMatrixLab/InferRSI/issues/1685">#1685</a></sub></td>
    <td>With a 100 ms baseline and a 15% allowance, the evaluator and both iterative checks rejected exactly 115 ms.</td>
  </tr>
</table>

</details>

<a id="projects"></a>

## Technical writing

[**LLM Inference Notes**](https://akiyangdev.github.io/llm-inference-notes/) is my Chinese-language blog on LLM inference. I follow [a first DeepSeek request on Ascend](https://akiyangdev.github.io/llm-inference-notes/articles/fundamentals/deepseek-v41-flash-950dt-first-request/) through the SGLang source to explain scheduling, KV caching and communication across devices. The [article series](https://akiyangdev.github.io/llm-inference-notes/series/) use device traces and controlled experiments to explore MoE expert migration, DSpark speculative decoding, 128K context tuning and NPU kernel correctness. I also share [Agent Skills](https://akiyangdev.github.io/llm-inference-notes/skills/) for benchmark validation and performance analysis.

| Topic | Articles and experiments |
| :--- | :--- |
| EPLB | [35 articles on EPLB](https://akiyangdev.github.io/llm-inference-notes/series/#eplb) · [Weight migration](https://akiyangdev.github.io/llm-inference-notes/articles/performance/ascend-eplb-physical-storage-migration/) · [Async waits](https://akiyangdev.github.io/llm-inference-notes/articles/performance/async-eplb-foreground-wait/) · [Throughput vs TPOT](https://akiyangdev.github.io/llm-inference-notes/articles/performance/tpot-worse-throughput-better/) |
| MegaMoE | [Operator calls](https://github.com/AkiYangDev/sglang/issues/119) · [HBM budget](https://github.com/AkiYangDev/sglang/issues/120) · [Shared FFN](https://github.com/AkiYangDev/sglang/issues/122) · [Workspace sizing](https://github.com/AkiYangDev/sglang/issues/125) |
| Multimodal | [Request lifecycle](https://github.com/AkiYangDev/sglang/issues/57) · [Architecture](https://github.com/AkiYangDev/sglang/issues/83) · [Integration](https://github.com/AkiYangDev/sglang/issues/91) · [Weight loading](https://github.com/AkiYangDev/sglang/issues/101) |
| Profiling | [MindStudio](https://github.com/AkiYangDev/sglang/issues/60) · [Tail latency](https://github.com/AkiYangDev/sglang/issues/66) · [Synchronization](https://github.com/AkiYangDev/sglang/issues/95) · [16K serving](https://github.com/AkiYangDev/sglang/issues/115) |

<details>
<summary>More articles and essays</summary>

- [What’s next for SGLang on Ascend?](https://github.com/AkiYangDev/sglang/issues/31) · How multi-turn coding workloads shape optimization priorities and how to weigh the cost of upgrades.

| Topic | Selected notes |
| --- | --- |
| Images and video | [JPEG to NPU](https://github.com/AkiYangDev/sglang/issues/74) · [Packing and sharding](https://github.com/AkiYangDev/sglang/issues/54) · [Frame sampling](https://github.com/AkiYangDev/sglang/issues/70) |
| Serving | [Three cache layers](https://github.com/AkiYangDev/sglang/issues/58) · [HBM sizing](https://github.com/AkiYangDev/sglang/issues/65) · [Tail latency under mixed traffic](https://github.com/AkiYangDev/sglang/issues/66) |
| Performance and accuracy | [Fusion and graph replay](https://github.com/AkiYangDev/sglang/issues/55) · [BF16 rounding](https://github.com/AkiYangDev/sglang/issues/56) · [Tracing NaNs](https://github.com/AkiYangDev/sglang/issues/62) |
| Models and frameworks | [Qwen3-VL positions](https://github.com/AkiYangDev/sglang/issues/69) · [Qwen2-Audio frames](https://github.com/AkiYangDev/sglang/issues/71) · [SGLang vs. vLLM Ascend](https://github.com/AkiYangDev/sglang/issues/63) |

</details>

---

[Merged PRs](https://github.com/search?type=pullrequests&q=is%3Apr+author%3AAkiYangDev+is%3Amerged) · [Open PRs](https://github.com/search?type=pullrequests&q=is%3Apr+author%3AAkiYangDev+is%3Aopen) · [Community issues](https://github.com/search?type=issues&q=is%3Aissue+author%3AAkiYangDev+-user%3AAkiYangDev)
