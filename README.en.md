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
  <a href="#user-content-at-a-glance">Overview</a> &nbsp;·&nbsp;
  <a href="#user-content-deepseek-v41">DeepSeek-V4.1</a> &nbsp;·&nbsp;
  <a href="#user-content-npu-kernels">NPU Kernels</a> &nbsp;·&nbsp;
  <a href="#user-content-eplb-work">EPLB</a> &nbsp;·&nbsp;
  <a href="#user-content-host-and-runtime">Host Path</a> &nbsp;·&nbsp;
  <a href="#user-content-projects">Projects &amp; Notes</a>
</p>

I am an **LLM inference systems engineer**, contributing across SGLang, Ascend/sglang, DeepGEMM-Ascend, and sgl-kernel-npu. My work spans the full serving stack: long-context prefix caching and host runtimes, distributed MoE load balancing (EPLB), prefill/decode disaggregation, speculative decoding, compute-graph replay, and custom operator & kernel optimization — currently focused on large-scale DeepSeek serving on Ascend NPUs.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/metrics-en-dark.svg" />
    <img src="assets/metrics-en-light.svg" width="100%" alt="Headline measured NPU metrics: 28,949 tok/s/NPU 8x 950DT 16K Prefill, 0/4,096 QLI TopK drift fixed, 8.6x DSpark Draft BF16 WoA speedup, and +36.93% Dynamic EPLB throughput." />
  </picture>
</p>

<a id="at-a-glance"></a>

## Engineering pillars

<table>
  <tr>
    <td width="50%" valign="top">
      <b><a href="#user-content-deepseek-v41">DeepSeek-V4.1 Prefill &amp; Decode (950DT)</a></b><br />
      <sub>Trace-driven optimization vs. DeepInfer &amp; vLLM-Ascend</sub>
      <ul>
        <li>8× 950DT 128K Prefill pushed to <b>28,949 tok/s/NPU</b> at 16K (99.4% busy) and <b>28,905</b> at 32K (<a href="https://github.com/AkiYangDev/sglang/issues/8">breakdown #8</a>)</li>
        <li>BS=8 Decode gap decomposed vs. vLLM-Ascend (<a href="https://github.com/AkiYangDev/sglang/issues/7">analysis #7</a>); DSpark draft <code>wo_a</code> <b>8.6×</b> faster &amp; single-launch prep <b>2.35×</b></li>
      </ul>
      <sub>Merged: <a href="https://github.com/Ascend/sglang/pull/1530">Ascend #1530</a>/<a href="https://github.com/Ascend/sglang/pull/1535">#1535</a>/<a href="https://github.com/Ascend/sglang/pull/1543">#1543</a>, <a href="https://github.com/randgun/sglang/pull/138">randgun #138</a>/<a href="https://github.com/randgun/sglang/pull/128">#128</a>/<a href="https://github.com/randgun/sglang/pull/57">#57</a>/<a href="https://github.com/randgun/sglang/pull/55">#55</a>/<a href="https://github.com/randgun/sglang/pull/41">#41</a> · Latest: <a href="https://github.com/randgun/sglang/pull/142">#142</a>, <a href="https://github.com/randgun/sglang/pull/143">#143</a>, <a href="https://github.com/randgun/sglang/pull/147">#147</a></sub>
    </td>
    <td width="50%" valign="top">
      <b><a href="#user-content-npu-kernels">Ascend NPU Kernels &amp; Determinism</a></b><br />
      <sub>DeepGEMM-Ascend, CANNBot-DSL &amp; Triton device operators</sub>
      <ul>
        <li>Fixed QLI DMA TopK tie drift (<code>995 → 0</code> &amp; <code>1,058 → 0</code> rows), unlocking <b>768/768</b> exact first tokens &amp; <b>256/256</b> FP32 logits</li>
        <li><code>DeepGEMM-Ascend</code> MegaMoE shared-input ABI &amp; grouped Prefill release (<b>-4.14%</b> mixed ranks, 8/8 bitwise BF16)</li>
      </ul>
      <sub>Merged: <a href="https://github.com/sgl-project/sgl-kernel-npu/pull/964">kernel #964</a>*, <a href="https://github.com/sgl-project/sgl-kernel-npu/pull/1012">#1012</a> · Open/Draft: <a href="https://github.com/sgl-project/sgl-kernel-npu/pull/1146">kernel #1146</a>, <a href="https://github.com/sgl-project/sgl-kernel-npu/pull/1077">#1077</a>, <a href="https://github.com/deepseek-ai/DeepGEMM-Ascend/pull/50">DeepGEMM #50</a>/<a href="https://github.com/deepseek-ai/DeepGEMM-Ascend/pull/51">#51</a></sub>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <b><a href="#user-content-eplb-work">Dynamic EPLB on Ascend 910C &amp; 950</a></b><br />
      <sub>In-place physical NZ migration, MegaMoE sharing &amp; adaptive control</sub>
      <ul>
        <li><b>+36.93%</b> 910C W8A8 PD throughput (<code>2,648.89 → 3,627.05 tok/s</code>); arch22 MegaMoE &amp; EPLB shared NZ allocation</li>
        <li><b>+29.4%</b> 8× A5 PD median tok/s with <code>auto</code> D128 controller; async HCCL P2P worst step <code>11.48 → 3.79 ms</code></li>
      </ul>
      <sub>Merged: <a href="https://github.com/sgl-project/sglang/pull/47574">#47574</a>, <a href="https://github.com/sgl-project/sglang/pull/49701">#49701</a>, <a href="https://github.com/sgl-project/sglang/pull/48751">#48751</a>*, <a href="https://github.com/Ascend/sglang/pull/1546">Ascend #1546</a> · Open/Draft: <a href="https://github.com/sgl-project/sglang/pull/53290">#53290</a>, <a href="https://github.com/sgl-project/sglang/pull/50784">#50784</a>, <a href="https://github.com/sgl-project/sglang/pull/50517">#50517</a></sub>
    </td>
    <td width="50%" valign="top">
      <b><a href="#user-content-host-and-runtime">Host Path, Runtime &amp; Writing</a></b><br />
      <sub>128K RadixCache/API hot path, PD handoff &amp; 133-article archive</sub>
      <ul>
        <li>128K RadixCache <code>258.7 → 146.4 µs</code> · <code>/generate</code> <b>5.3×</b> · GSP reload RAM <code>648.44 → 5.11 MiB</code></li>
        <li><a href="https://akiyangdev.github.io/llm-inference-notes/">LLM Inference Notes</a> (<b>133 articles · 9 labs</b>) &amp; <a href="https://github.com/AkiYangDev/mini-deepinfer">mini-DeepInfer</a> (14-lesson engine)</li>
      </ul>
      <sub>Merged: <a href="https://github.com/sgl-project/sglang/pull/47934">#47934</a> · Open: <a href="https://github.com/sgl-project/sglang/pull/53862">#53862</a>, <a href="https://github.com/sgl-project/sglang/pull/53718">#53718</a>, <a href="https://github.com/sgl-project/sglang/pull/53757">#53757</a>, <a href="https://github.com/sgl-project/sglang/pull/53815">#53815</a> + 18 patches</sub>
    </td>
  </tr>
</table>

<sub>\* Collaborated or follow-up merged PRs incorporating my patches or integration work (details below).</sub>

<a id="deepseek-v41"></a>

## DeepSeek-V4.1 on Ascend 950DT — Prefill, Decode & Profiling

Head-to-head SGLang performance engineering against DeepInfer and vLLM-Ascend on Ascend 950DT (CANN 9.3) and 910C, anchored by two trace-level technical breakdowns:

- **[Ascend 950DT Prefill Breakdown vs. DeepInfer (#8)](https://github.com/AkiYangDev/sglang/issues/8)** — Kernel-by-kernel `ms/4K` accounting across 4K (`28,544`), 16K (`28,949`, `dp0` busy **99.4%**), and 32K (`28,905 tok/s/NPU`), isolating remaining fusion gaps (`5.90 ms/4K` around `MqsmlaKernel`, `2.54 ms/4K` across 3 fallback mHC sublayers) and proving via 2,519 DCMI V2 samples that late-layer MegaMoE slowdown (`r = -0.93 / -0.84 / -0.82`) is **`SW_EDP` (`0x8`) current-protection throttling at ~950 W / 62°C**.
- **[Ascend A5 Decode Gap Analysis vs. vLLM-Ascend (#7)](https://github.com/AkiYangDev/sglang/issues/7)** — Decomposes the BS=8 `+8.12 ms` gap (`18.85` vs. `10.73 ms`) across 4-node DP32/EP32 SGLang and 8-node DP64/EP64 vLLM-Ascend (`d5b83dd`): silent 544B MQSMLA fallback breaking `v41f_qkv_lora` (`~3.0–3.3 ms`), Target→Draft eager/sync bubbles (`~1.2–1.5 ms`), EP32/EP64 bandwidth (`1.34 ms`), and unfused 3-layer DSpark Draft (`~0.65–0.70 ms`).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/bench-950dt-en-dark.svg" />
  <img src="assets/bench-950dt-en-light.svg" width="100%" alt="8x Ascend 950DT Prefill scaling from 3,205 to 25,392 (#128) and 28,949 tok/s/NPU (#138), alongside Ascend 950DT DSpark Draft WoA 8.6x and single-launch prep 2.35x speedups." />
</picture>

### Key landings & latest 950DT breakthroughs

| Area | Engineering change &amp; measured impact | PR &amp; status |
| --- | --- | --- |
| **16K / 32K Prefill peak stack** | Expands MegaMoE staging to 16K with deferred last-tile NPU event fencing, reuses mHC FP32 workspaces &amp; shares `Wq_a`/`Wkv` MXFP8 quant, captures YOCO tail graphs on demand &amp; overwrites metadata in place; 8× 950DT reached **28,949.21** at 16K (`565.96 ms`) and **28,905.00 new tok/s/NPU** at 32K (`1,133.64 ms`, cross-machine 32K verified) | [randgun #138](https://github.com/randgun/sglang/pull/138)<br><sub>Merged</sub> |
| **16K / 32K workspace bounding** | Bounds MegaMoE symmetric buffer (4,096-row tiling) and reuses a single Engram FP32 workspace for ≥16K chunks on 8× 950DT CANN 9.3, lifting 16K **3,205.36 → 25,391.57 new tok/s/NPU (7.9×)** and resolving 32K **OOM → 26,320.26 new tok/s/NPU** | [randgun #128](https://github.com/randgun/sglang/pull/128)<br><sub>Merged</sub> |
| **DSpark Draft BF16 `wo_a` &amp; input prep** | Direct follow-ups to [#7](https://github.com/AkiYangDev/sglang/issues/7): `#142` runs 3-layer draft `wo_a` in BF16 via CANN transpose BMM (`479.42 → 168.60 µs` at B=3, `603.68 → 170.49 µs` at B=24, **1,943.47 → 225.28 µs / 8.6×** at B=192, ≤0.07% rel L2 after `wo_b`); `#143` fuses slot gather, positions &amp; anchor write into one Triton launch (**81.30 → 34.62 µs / 2.35×** at B=64, exact match) | [randgun #142](https://github.com/randgun/sglang/pull/142)<br><sub>Draft</sub><br>[randgun #143](https://github.com/randgun/sglang/pull/143)<br><sub>Draft</sub> |
| **DeepGEMM MegaMoE + shared expert** | Integrates DeepGEMM-Ascend MegaMoE Prefill (**+21.8%** over AllGather: `13,035.87 → 15,872.72 tok/s/NPU` in `#41` / `Ascend #1548`) and fuses local MXFP8 shared expert in `#57` (**+2.84%** 4K Prefill, **+6.54% / +7.87%** fixed-input Decode, **80/80** bitwise-exact logits with `#1146`) | [randgun #41](https://github.com/randgun/sglang/pull/41)<br><sub>Merged</sub><br>[randgun #57](https://github.com/randgun/sglang/pull/57)<br><sub>Merged</sub><br>[Ascend #1548](https://github.com/Ascend/sglang/pull/1548)<br><sub>Draft</sub> |
| **Direct Engram column exchange** | Routes 24 hash columns via HCCL AllToAll directly to shard-owning ranks (`6 → 0.75 MiB/card` ID buffer); 8× 950DT 128K/4K Prefill **17,729.57 → 18,596.70 tok/s/NPU (+4.89%)**, P50 `-21.71 ms`, peak mem `-236.34 MiB`, `786,432/786,432` BF16 bitwise-exact (`#125` enables unified engine) | [randgun #55](https://github.com/randgun/sglang/pull/55)<br><sub>Merged</sub><br>[randgun #125](https://github.com/randgun/sglang/pull/125)<br><sub>Merged</sub> |
| **Engram E8M0 `int64 LeftShift` fix** | Replaces `(exps << 23)` with bitwise-exact `exponent * (1 << 23)`, cutting median **4.58 ms/verify** on 8× 950DT (helper `2.415 → 0.055 ms`, `58.716 → 0.059 ms`); lifted 8× A5 128K hot-cache serving to **29,553.51 tok/s (+3.70%)** | [Ascend #1530](https://github.com/Ascend/sglang/pull/1530)<br><sub>Merged</sub><br>[#53702](https://github.com/sgl-project/sglang/pull/53702)<br><sub>Open</sub> |
| **DSpark AscendOps phase isolation** | Explicit draft MoE phase config (`#1535` / `#53715`, avoiding `aclnnMegaMoe EZ0024` on 128/top-3 vs. 384/top-6; 8× A5 **1,536/1,536** 128K reqs, **14,263.63 tok/s** steady) and skipping inactive fused-Decode setup on fixed DSpark PD Prefill (`#1543`) | [Ascend #1535](https://github.com/Ascend/sglang/pull/1535)<br><sub>Merged</sub><br>[Ascend #1543](https://github.com/Ascend/sglang/pull/1543)<br><sub>Merged</sub><br>[#53715](https://github.com/sgl-project/sglang/pull/53715)<br><sub>Open</sub> |
| **A5 backend &amp; steady-prefill affinity** | Contributed operator API integration &amp; metadata validation in [#47660](https://github.com/sgl-project/sglang/pull/47660)\* (upstream alignment in [draft #49005](https://github.com/sgl-project/sglang/pull/49005)); `#80` enforces disjoint 12-core local CPU masks (`local12`) across 8/8 spawned steady-prefill workers | [#47660](https://github.com/sgl-project/sglang/pull/47660)\*<br><sub>Merged</sub><br>[randgun #80](https://github.com/randgun/sglang/pull/80)<br><sub>Merged</sub> |

<details>
<summary>Ascend 950DT &amp; 910C Decode / Verify optimization catalog &amp; 128K serving counters (12 PRs)</summary>

**8× Ascend A5 128K hot-cache serving (`#53702` / `Ascend #1530`):** Two 6,144-request runs at concurrency 768 (131,072 input, 1,024 output, 99.90% prefix hits) reached **29,033.89** and **30,092.06 tok/s** (**29,553.51 tok/s** combined full-run, **30,398.04 tok/s** steady-state, mean TTFT **3.42 s**, TPOT **21.50 ms**, E2E **25.42 s**, acceptance length `4.0373` tok/verify). Separate 768-request diagnostic measured **76.26%** strict draft acceptance (`593,055 / 777,688` across `194,422` verifies).

| Platform &amp; area | Engineering change &amp; measured impact | PR &amp; status |
| --- | --- | --- |
| **950 · Engram Triton gate** | Reuses Triton gate for contiguous BF16 (4 HC, hidden 4096/5120, ≥256 rows); 950DT replay `389.42 → 153.12 µs` (320×5120), `538.24 → 153.50 µs` (480×5120), device tasks **66 → 2** | [#53837](https://github.com/sgl-project/sglang/pull/53837)<br><sub>Open</sub> |
| **950 · Draft verify copy skip** | Skips blocking D2H `seq_lens_cpu_int` copies during mirrorless DSpark verify replays (`109.92 → 39.19 µs` at B=32, ~70 µs/call; 66/66 tests, 24/24 128K retrieval) | [#53709](https://github.com/sgl-project/sglang/pull/53709)<br><sub>Open</sub><br>[Ascend #1536](https://github.com/Ascend/sglang/pull/1536)<br><sub>Open</sub> |
| **950 · Unused `seqused_cmp_kv`** | Drops redundant `FloorDiv` + `Cast` in CANNBot-DSL compressed attention (**114 → 38** device tasks across 38 calls, `-86 µs/replay`, 24 bitwise BF16 checks) | [#53835](https://github.com/sgl-project/sglang/pull/53835)<br><sub>Open</sub> |
| **950 · Transpose BMM `wo_a`** | Opt-in `npu_transpose_batchmatmul` for BF16 Target Verify `wo_a` (32–132 packed rows); **18.1%–23.6% faster/layer** (`62.94 → 50.51 µs` to `81.67 → 66.34 µs`), 108/108 bitwise-exact after MXFP8 `wo_b` | [Ascend #1547](https://github.com/Ascend/sglang/pull/1547)<br><sub>Draft</sub> |
| **910C &amp; 950 · Compact DSpark Verify** | Enables `SGLANG_RAGGED_VERIFY_MODE=compact` on Ascend low-ratio backend, packing ragged verify windows into smaller captured token tiers while preserving C1/C2 valid-token counts | [Ascend #1538](https://github.com/Ascend/sglang/pull/1538)<br><sub>Draft</sub> |
| **910C · Owned-column Engram** | Gathers/dequantizes only local TP-intersecting hash columns (1–3 of 24); `#1532` covers TP2/4/8/16, DP, CP &amp; ReduceScatter (360 bitwise checks). Earlier 910C prototype: `3.742 → 0.316 ms` at 2,240 rows, 8-card W4A8 64K **+5.87%** (`1,474.66 → 1,561.16 tok/s/card`) | [#53963](https://github.com/sgl-project/sglang/pull/53963)<br><sub>Open</sub><br>[Ascend #1532](https://github.com/Ascend/sglang/pull/1532)<br><sub>Open</sub> |
| **910C · Paged LI V2 rescoring** | Packs causally visible 8-token candidate blocks into pages for LightningIndexer V2 (`#53965` / `Ascend #1537` verify; `#53977` eager short extend). On 8× 910C W4A8 64K/1K (`1fc4f5ac4959`), `#1537` lifted steady tok/s/card **+25.25%** and cut TPOT **43.85 → 34.14 ms** (opt-in Draft while tie-cutoff variance is evaluated) | [#53965](https://github.com/sgl-project/sglang/pull/53965)<br><sub>Draft</sub><br>[Ascend #1537](https://github.com/Ascend/sglang/pull/1537)<br><sub>Draft</sub><br>[#53977](https://github.com/sgl-project/sglang/pull/53977)<br><sub>Draft</sub> |

</details>

<details>
<summary>Ascend 950DT CANN 9.3 Prefill exploration &amp; reproduction catalog in randgun/sglang (20 PRs: 2 Open, 18 Draft)</summary>

| Area | Engineering change &amp; verification scope | PR &amp; status |
| --- | --- | --- |
| **Prefill workspace MXFP8 fence** | Orders deferred `#138` workspace wait ahead of the first Mega-mHC MXFP8 direct write (`#139`) or MegaGate/staging write across all ranks, drops full-range single-tile slices, and passes 16K/32K CANN 9.3 preflight | [randgun #147](https://github.com/randgun/sglang/pull/147)<br><sub>Draft</sub> |
| **mHC tail graph state** | Preserves normalized inputs &amp; mixing coefficients across eager prefill tail graph replay + chunk gate; fixes 16K accuracy (`172/192 → 192/192` bitwise Top-5/logprob) and lifts 16K **+4.94%** (`25,355.17 → 26,608.52 tok/s/NPU`) | [randgun #134](https://github.com/randgun/sglang/pull/134)<br><sub>Draft</sub> |
| **Engram FP32 workspace** | Reuses one FP32 workspace across 4,096-row tiles (peak extra mem `1,536 → 576 MiB`, single-card `2.444 → 0.942 ms`); 8× 950DT 8K **27,696.81** (+2.20%) &amp; 32K **27,014.87** (+1.94%) with SHA-256 identical logits | [randgun #116](https://github.com/randgun/sglang/pull/116)<br><sub>Draft</sub> |
| **Direct MXFP4 → CANN NZ** | Repacks MegaMoE MXFP4 expert weights directly into CANN FRACTAL_NZ (`10.174 → 0.960 ms/layer`, `-238 MiB` peak, bitwise-equal GMM; 8× 16K prototype `+19.39%`, 32K `+7.07%/+4.47%`) | [randgun #105](https://github.com/randgun/sglang/pull/105)<br><sub>Draft</sub> |
| **Mega mHC dual-slot reuse** | Ping-pongs two 1.25 GiB `[32768, 4, 5120]` BF16 residual slots in 32K Prefill, cutting 1.25 GiB allocs **42 → 5 / rank / step** and physical memory API peak **21.15 → 6.01 ms** | [randgun #104](https://github.com/randgun/sglang/pull/104)<br><sub>Draft</sub> |
| **Tiled &amp; double-buffered MegaMoE** | `#100` tiles large Prefill steps into 4,096-row workspaces (8K `820.02 → 389.45 ms`); `#101` double-buffers two 626 MiB workspaces to halve EP syncs (`+1.65%–2.33%` across 8K–32K) | [randgun #100](https://github.com/randgun/sglang/pull/100)<br><sub>Draft</sub><br>[randgun #101](https://github.com/randgun/sglang/pull/101)<br><sub>Draft</sub> |
| **Separate shared-expert FP8 scale** | Preserves distinct FP8 input quantization for fused shared expert (`DeepGEMM #50` partner); 8K prototype `26,382.76 → 26,836.55 tok/s/NPU` (+1.72%, 192/192 exact) | [randgun #106](https://github.com/randgun/sglang/pull/106)<br><sub>Draft</sub> |
| **Unified Radix cursor insert** | Advances a cursor instead of slicing/copying 124K key suffixes during unified radix insertion; 8× 950DT 2K **+3.66%** (`12,183.71 → 12,629.53 tok/s/NPU`), 2,304 differential checks | [randgun #99](https://github.com/randgun/sglang/pull/99)<br><sub>Draft</sub> |
| **8K overlap-safe WAR audit** | Adds `--coarse-war-barrier` &amp; `--first-token-audit` for 8K single-block DeepGEMM overlap (`381.50 → 310.39 ms`, **26,392.23 tok/s/NPU**, restoring 192/192 exact greedy agreement) | [randgun #108](https://github.com/randgun/sglang/pull/108)<br><sub>Draft</sub> |
| **CANN 9.2/9.3 Prefill repro kits** | `#52` consolidates CANN 9.2 B060 4K reproduction (**21,589.68 / 21,526.08 new tok/s/NPU**); `#43` extracts the 5-chunk CANN 9.3 Prefill sweep &amp; HTTP comparison runner | [randgun #52](https://github.com/randgun/sglang/pull/52)<br><sub>Open</sub><br>[randgun #43](https://github.com/randgun/sglang/pull/43)<br><sub>Draft</sub> |
| **CANN 9.3 mHC pre-mix &amp; Recipes** | `#74` auto-selects fused `MhcPreSinkhornV2` (`1.785 → 0.216 ms`, `+1.98%` 4K; held open pending real-routing logit audit); `#111` adapts `npu_hc_pre_v2` Recipes binding | [randgun #74](https://github.com/randgun/sglang/pull/74)<br><sub>Open</sub><br>[randgun #111](https://github.com/randgun/sglang/pull/111)<br><sub>Draft</sub> |
| **Metadata, AllToAllV &amp; scratch trims** | `#64` reuses router counts in AllToAllV (`+2.22%` 2K / `+1.94%` 4K, 96/96 exact logits); `#75` reuses attention KV lengths across layers (`-98` device ops/step); `#110` drops unused FlashMLA slot scratch; `#45` row-tiles native projection/FFN workspace; `#103` coalesces 5-segment tail reader EP negotiation (`+3.58%` 2K); `#132` centralizes Engram layout &amp; MegaMoE 4096 limits | [randgun #64](https://github.com/randgun/sglang/pull/64), [#75](https://github.com/randgun/sglang/pull/75), [#110](https://github.com/randgun/sglang/pull/110), [#45](https://github.com/randgun/sglang/pull/45), [#103](https://github.com/randgun/sglang/pull/103), [#132](https://github.com/randgun/sglang/pull/132)<br><sub>Draft</sub> |

</details>

<sub>**Reading:** <a href="https://akiyangdev.github.io/llm-inference-notes/articles/performance/deepseek-v41-flash-128k-launch-config/">128K launch guide</a> · <a href="https://akiyangdev.github.io/llm-inference-notes/articles/performance/deepseek-v41-flash-128k-hot-decode-tuning/">128K decode tuning</a> · <a href="https://akiyangdev.github.io/llm-inference-notes/articles/performance/engram-e8m0-int64-leftshift-ascend-950/">Engram E8M0 LeftShift</a> · <a href="https://akiyangdev.github.io/llm-inference-notes/articles/performance/deepseek-v41-flash-ascend-910c-hot-prefix-tuning/">910C hot-prefix guide</a> · <a href="https://akiyangdev.github.io/llm-inference-notes/articles/performance/deepinfer-ascend-950dt-tilelang-ops-source-analysis/">DeepInfer 950DT 34 TileLang ops</a> · <a href="https://akiyangdev.github.io/llm-inference-notes/articles/performance/deepinfer-mhc-and-engram-inference-source-analysis/">DeepInfer mHC &amp; Engram</a> · <a href="https://akiyangdev.github.io/llm-inference-notes/articles/performance/deepinfer-ascend-950dt-to-sglang-porting-analysis/">DeepInfer → SGLang porting</a></sub>

<a id="npu-kernels"></a>

## Ascend NPU kernels & determinism

Device-side operator work across **DeepGEMM-Ascend**, **CANNBot-DSL**, and **Triton** in `sgl-kernel-npu`.

| Operator / area | Engineering change &amp; measured impact | PR &amp; status |
| --- | --- | --- |
| **QLI DMA TopK determinism** | Replaced scalar GM seed reads in CANNBot-DSL quantized Lightning Indexer with one aligned 32-byte MTE2 DMA into UB, eliminating non-deterministic tie drift (**995 → 0** and **1,058 → 0** of 4,096 rows at ~0.3% latency cost) and unlocking **768/768** exact first tokens &amp; **256/256** bitwise-exact FP32 full-vocab logits on 8× 950DT | [kernel #1146](https://github.com/sgl-project/sgl-kernel-npu/pull/1146)<br><sub>Open</sub> |
| **DeepGEMM-Ascend MegaMoE** | `#50` adds optional `shared_input=(x, sf)` ABI so the local FP8 shared expert keeps an independent activation scale (`dav-3510` Bisheng-built). `#51` releases shared Prefill Linear2 in 4×256-row groups &amp; shortens leading shared Linear1 (`-1.1%–1.2%` then `-0.91%–1.11%` at 4K/8K, **-4.14%** on mixed rank sizes, 8/8 bitwise-equal BF16, 1,092 schedule checks) | [DeepGEMM #50](https://github.com/deepseek-ai/DeepGEMM-Ascend/pull/50)<br><sub>Draft</sub><br>[DeepGEMM #51](https://github.com/deepseek-ai/DeepGEMM-Ascend/pull/51)<br><sub>Draft</sub> |
| **CANNBot-DSL DSv4.1 operators** | Built 7 compute &amp; metadata APIs with ClownBin in [kernel #964](https://github.com/sgl-project/sgl-kernel-npu/pull/964)\* (dispatch contracts, PyTorch refs/tests, K-tail fix) and unified all 7 public wrappers, registry keys, tests &amp; docs under `_dsl` | [kernel #1012](https://github.com/sgl-project/sgl-kernel-npu/pull/1012)<br><sub>Merged</sub> |
| **Triton allocator cache dedup** | Keys `alloc_extend` on 2,048-token loop block count; across 15 fixed batches on 910C, Triton cache entries dropped **13 → 3**, cold compile + replay fell **37.54 → 7.37 s**, eliminating ~2.13 s EP16 stream-wide compile stalls | [kernel #1077](https://github.com/sgl-project/sgl-kernel-npu/pull/1077)<br><sub>Open</sub> |

<details>
<summary>Additional NPU operator precision, tiling &amp; graph replay fixes in sgl-kernel-npu (9 Open PRs)</summary>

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

<a id="eplb-work"></a>
<a id="upstream-work"></a>

## Dynamic EPLB on Ascend

In an expert-parallel MoE, one overloaded rank can stall the entire step. Dynamic EPLB places expert replicas from recent routing counts, and only pays off when gains on slow ranks exceed planning, weight migration, and routing-table switch costs.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/eplb-storage-dark.svg" />
  <img src="assets/eplb-storage.svg" width="100%" alt="NZ and packed storage becomes writable expert-byte rows for the migration updater, retaining padding, model allocations, and arch22 MegaMoE descriptors." />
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
| **Share arch22 MegaMoE weights with EPLB** | Keeps W13/W2 backed by one batched NZ allocation with per-expert 2D NZ descriptors for BF16/W8A8/W4A8; eliminates double allocation and keeps pointers valid across 910C EP16 HCCL rebalances | [Ascend #1546](https://github.com/Ascend/sglang/pull/1546)<br><sub>Merged</sub> |
| **Dynamic interval controller** | `recommend` / `auto` policies over rolling windows with cost &amp; P95 guardrails; 8× A5 PD `auto` D128 lifts median throughput **+29.4%** (`217.65 → 281.66 tok/s`, check `28.15 → 13.09 ms`) | [#53290](https://github.com/sgl-project/sglang/pull/53290)<br><sub>Open</sub> |
| **Async HCCL P2P migration** | Stages layers asynchronously over a dedicated P2P group while serving continues; EP16 worst step `11.48 → 3.79 ms` (step P95 `0.61 → 2.71 ms`) | [#50784](https://github.com/sgl-project/sglang/pull/50784)<br><sub>Open</sub> |
| **Per-batch replica selection (LPLB)** | Balances tokens across existing replicas per batch with in-place solver buffer refresh for captured graphs; earlier matched long-decode P/D test showed `-6.33%` throughput | [#50517](https://github.com/sgl-project/sglang/pull/50517)<br><sub>Draft</sub> |

<details>
<summary>Additional benchmark breakdowns for #53290, #50784, and #50517</summary>

- **#53290 (Dynamic rebalance interval controller):** 53 CPU/Gloo checks pass. On 8× Ascend 950DT DeepSeek-V4.1-Flash, switching a colocated worker from fixed `64 → 128` raised output throughput **569.6 → 661.7 tok/s** (check time `75.0 → 35.8 s`); in PD disaggregated serving (`663050a65`), `auto` trialed and retained `D128` over fixed `D64`, cutting check cost **28.15 → 13.09 ms/forward**, lifting median output throughput **+29.4%** (**217.65 → 281.66 tok/s**), cutting P95 TTFT `2,743.76 → 1,648.05 ms` and P95 TPOT `32.12 → 31.56 ms` (P95 E2E `+4.9%`).
- **#50784 (Async HCCL P2P migration):** Includes Ascend 910C migration and correctness checks; in an EP16 fixed-layout test, the worst forward step dropped from **11.48 to 3.79 ms** while step P95 rose from **0.61 to 2.71 ms**.
- **#50517 (LPLB):** Preserves logical top-k choices and refreshes preallocated solver buffers in place after EPLB updates. In an earlier matched long-decode P/D test, throughput fell **6.33%** and mean TPOT rose from **19.07 to 20.87 ms**.

</details>

<sub>**Reading:** <a href="https://akiyangdev.github.io/llm-inference-notes/articles/distributed/eplb-study-guide/">EPLB study guide (34 articles)</a> · <a href="https://akiyangdev.github.io/llm-inference-notes/articles/performance/deepinfer-ascend-950dt-udma-eplb-source-analysis/">DeepInfer 950DT UDMA EPLB</a> · <a href="https://akiyangdev.github.io/llm-inference-notes/articles/distributed/sglang-eplb-gpu-npu-implementation/">GPU vs. NPU</a> · <a href="https://akiyangdev.github.io/llm-inference-notes/articles/performance/eplb-pr49701-commit-evolution/">PR #49701 evolution</a> · <a href="https://akiyangdev.github.io/llm-inference-notes/articles/performance/ascend-dynamic-eplb-interval-tuning-design/">Interval design</a> · <a href="https://akiyangdev.github.io/llm-inference-notes/articles/performance/async-eplb-foreground-wait/">Async foreground wait</a> · <a href="https://akiyangdev.github.io/llm-inference-notes/articles/performance/eplb-prefill-decode-parameter-design/">P/D parameter design</a></sub>

<a id="host-and-runtime"></a>
<a id="other-upstream"></a>

## Host-path performance & serving runtime

| Area | Engineering change &amp; measured impact | PR &amp; status |
| --- | --- | --- |
| **A3 PD C4 state handoff** | Fixes C4 compressor transfer across unequal prefill/decode ring sizes (`8 vs. 16` rows) via row-sized registration &amp; peer-local addressing | [#47934](https://github.com/sgl-project/sglang/pull/47934)<br><sub>Merged</sub> |
| **128K RadixCache &amp; API hot path** | Zero-copy NumPy `argmax()` cuts 128K `match_prefix()` `258.68 → 146.40 µs` (`match_at` `176.20 → 73.37 µs`); `/generate` validation `18.608 → 3.516 ms` (~5.3×); `/detokenize` `24.54 → 17.40 ms` | [#53862](https://github.com/sgl-project/sglang/pull/53862), [#53718](https://github.com/sgl-project/sglang/pull/53718), [#53757](https://github.com/sgl-project/sglang/pull/53757)<br><sub>Open</sub> |
| **Prefix-only benchmark reuse** | Eliminates per-request token-ID &amp; prompt copies across GSP, one-batch &amp; HiCache; 128 × 128K GSP reload private memory **648.44 → 5.11 MiB** (`61.9 MB → 490 KB` cache) | [#53726](https://github.com/sgl-project/sglang/pull/53726), [#53760](https://github.com/sgl-project/sglang/pull/53760), [#53761](https://github.com/sgl-project/sglang/pull/53761), [#53762](https://github.com/sgl-project/sglang/pull/53762)<br><sub>Open</sub> |
| **MoE ACL Graph task elimination** | Defers `-1` TopK recorder masks when inactive (`674.15 → 448.43 µs` at 320 rows, **320 → 160** tasks; `757.60 → 528.25 µs` at 480 rows); removes duplicate HashTopK padding masks (`516.8 → 471.8 µs`) | [#53815](https://github.com/sgl-project/sglang/pull/53815), [#53838](https://github.com/sgl-project/sglang/pull/53838)<br><sub>Open</sub> |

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
      <sub>133 articles · 9 runnable labs · 34-article EPLB &amp; DeepInfer 950DT series</sub>
      <p>My Chinese-language technical blog and engineering archive covering GPU/NPU architecture, collective communication, TileLang &amp; CANNBot-DSL operators, SGLang &amp; DeepInfer internals, speculative decoding, and serving diagnostics.</p>
      <a href="https://akiyangdev.github.io/llm-inference-notes/">Read blog</a> &nbsp;·&nbsp; <a href="https://akiyangdev.github.io/llm-inference-notes/series/">4-stage reading atlas</a>
    </td>
  </tr>
</table>

<br />

<p align="center"><b>Inference, kernels, and a well-reproduced bug. Let's talk 🐋</b></p>
