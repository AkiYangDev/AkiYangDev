<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/hello-zh-dark.svg" />
    <img src="assets/hello-zh.svg" width="100%" alt="Hi, I'm Aki — 大模型推理系统、分布式 MoE 引擎优化与底层算子工程。" />
  </picture>
</p>

<p align="center">
  <a href="README.md">English</a> &nbsp;·&nbsp; <b>简体中文</b>
</p>

<p align="center">
  <a href="#user-content-at-a-glance">工作概览</a> &nbsp;·&nbsp;
  <a href="#user-content-deepseek-v41">DeepSeek-V4.1</a> &nbsp;·&nbsp;
  <a href="#user-content-npu-kernels">NPU 算子核</a> &nbsp;·&nbsp;
  <a href="#user-content-eplb-work">EPLB 专题</a> &nbsp;·&nbsp;
  <a href="#user-content-host-and-runtime">宿主路径</a> &nbsp;·&nbsp;
  <a href="#user-content-projects">项目与技术笔记</a>
</p>

我是一名**大模型推理系统工程师**，持续贡献于 SGLang、Ascend/sglang、DeepGEMM-Ascend 与 sgl-kernel-npu。工作覆盖推理引擎全链路：长上下文前缀缓存与宿主热路径、分布式 MoE 负载均衡（EPLB）、PD 分离调度、投机解码、计算图回放以及底层算子与 kernel 性能工程，近期重点落地在 Ascend NPU 上的 DeepSeek 大规模推理优化。

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/metrics-zh-dark.svg" />
    <img src="assets/metrics-zh-light.svg" width="100%" alt="核心实测指标：8 卡 950DT 16K Prefill 28,949 tok/s/NPU、QLI TopK 漂移清零 0/4,096、DSpark Draft BF16 WoA 8.6 倍加速、动态 EPLB 输出吞吐 +36.93%。" />
  </picture>
</p>

<a id="at-a-glance"></a>

## 核心工程主线

<table>
  <tr>
    <td width="50%" valign="top">
      <b><a href="#user-content-deepseek-v41">DeepSeek-V4.1 Prefill 与 Decode（950DT）</a></b><br />
      <sub>基于 trace 逐核对标 DeepInfer 与 vLLM-Ascend</sub>
      <ul>
        <li>8 卡 950DT 128K Prefill 推至 16K <b>28,949 tok/s/NPU</b>（忙率 99.4%）、32K <b>28,905</b>（<a href="https://github.com/AkiYangDev/sglang/issues/8">性能拆解 #8</a>）</li>
        <li>拆清 BS=8 Decode 对标 vLLM-Ascend 的 8.12 ms 差距（<a href="https://github.com/AkiYangDev/sglang/issues/7">差距分析 #7</a>）；Draft <code>wo_a</code> 提速 <b>8.6×</b>、单核准备提速 <b>2.35×</b></li>
      </ul>
      <sub>已合入：<a href="https://github.com/Ascend/sglang/pull/1530">Ascend #1530</a>/<a href="https://github.com/Ascend/sglang/pull/1535">#1535</a>/<a href="https://github.com/Ascend/sglang/pull/1543">#1543</a>、<a href="https://github.com/randgun/sglang/pull/138">randgun #138</a>/<a href="https://github.com/randgun/sglang/pull/128">#128</a>/<a href="https://github.com/randgun/sglang/pull/57">#57</a>/<a href="https://github.com/randgun/sglang/pull/55">#55</a>/<a href="https://github.com/randgun/sglang/pull/41">#41</a> · 最新：<a href="https://github.com/randgun/sglang/pull/142">#142</a>、<a href="https://github.com/randgun/sglang/pull/143">#143</a>、<a href="https://github.com/randgun/sglang/pull/147">#147</a></sub>
    </td>
    <td width="50%" valign="top">
      <b><a href="#user-content-npu-kernels">Ascend NPU 算子核与确定性</a></b><br />
      <sub>DeepGEMM-Ascend、CANNBot-DSL 与 Triton 设备算子</sub>
      <ul>
        <li>修复 QLI DMA TopK 同分漂移（<code>995 → 0</code> 与 <code>1,058 → 0</code> 行），打通 <b>768/768</b> 首 token 与 <b>256/256</b> 全词表 FP32 logits 逐位一致</li>
        <li>向 <code>DeepGEMM-Ascend</code> 提交 MegaMoE 独立共享输入与分批释放优化（混合规模 <b>-4.14%</b>，8/8 卡 BF16 逐位一致）</li>
      </ul>
      <sub>已合入：<a href="https://github.com/sgl-project/sgl-kernel-npu/pull/964">kernel #964</a>*、<a href="https://github.com/sgl-project/sgl-kernel-npu/pull/1012">#1012</a> · 进行中：<a href="https://github.com/sgl-project/sgl-kernel-npu/pull/1146">kernel #1146</a>、<a href="https://github.com/sgl-project/sgl-kernel-npu/pull/1077">#1077</a>、<a href="https://github.com/deepseek-ai/DeepGEMM-Ascend/pull/50">DeepGEMM #50</a>/<a href="https://github.com/deepseek-ai/DeepGEMM-Ascend/pull/51">#51</a></sub>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <b><a href="#user-content-eplb-work">Ascend 910C 与 950 动态 EPLB</a></b><br />
      <sub>物理 NZ 原位迁移、MegaMoE 权重共享与自适应间隔控制</sub>
      <ul>
        <li>910C W8A8 PD 吞吐 <b>+36.93%</b>（<code>2,648.89 → 3,627.05 tok/s</code>）；arch22 MegaMoE 与 EPLB 共享批式 NZ 权重</li>
        <li>8 卡 A5 PD <code>auto</code> D128 中位吞吐 <b>+29.4%</b>；异步 HCCL P2P 最慢单步 <code>11.48 → 3.79 ms</code></li>
      </ul>
      <sub>已合入：<a href="https://github.com/sgl-project/sglang/pull/47574">#47574</a>、<a href="https://github.com/sgl-project/sglang/pull/49701">#49701</a>、<a href="https://github.com/sgl-project/sglang/pull/48751">#48751</a>*、<a href="https://github.com/Ascend/sglang/pull/1546">Ascend #1546</a> · 进行中：<a href="https://github.com/sgl-project/sglang/pull/53290">#53290</a>、<a href="https://github.com/sgl-project/sglang/pull/50784">#50784</a>、<a href="https://github.com/sgl-project/sglang/pull/50517">#50517</a></sub>
    </td>
    <td width="50%" valign="top">
      <b><a href="#user-content-host-and-runtime">宿主路径、运行时与技术沉淀</a></b><br />
      <sub>128K RadixCache/API 热路径、PD 交接与 133 篇博客文档</sub>
      <ul>
        <li>128K RadixCache <code>258.7 → 146.4 µs</code> · <code>/generate</code> <b>5.3×</b> · GSP 重载内存 <code>648.44 → 5.11 MiB</code></li>
        <li><a href="https://akiyangdev.github.io/llm-inference-notes/">LLM Inference Notes</a>（<b>133 篇文章 · 9 个实验</b>）与 <a href="https://github.com/AkiYangDev/mini-deepinfer">mini-DeepInfer</a>（14 课引擎）</li>
      </ul>
      <sub>已合入：<a href="https://github.com/sgl-project/sglang/pull/47934">#47934</a> · 待合入：<a href="https://github.com/sgl-project/sglang/pull/53862">#53862</a>、<a href="https://github.com/sgl-project/sglang/pull/53718">#53718</a>、<a href="https://github.com/sgl-project/sglang/pull/53757">#53757</a>、<a href="https://github.com/sgl-project/sglang/pull/53815">#53815</a> + 18 项修复</sub>
    </td>
  </tr>
</table>

<sub>\* 协作合入或采用我原始修复的关联 PR，具体分工见下文。</sub>

<a id="deepseek-v41"></a>

## Ascend 950DT 上的 DeepSeek-V4.1 — Prefill、Decode 与性能拆解

在 Ascend 950DT（CANN 9.3）与 910C 上面向 DeepInfer 与 vLLM-Ascend 开展逐核实测对标与全链路优化，核心拆解沉淀为两份完整技术报告：

- **[Ascend 950DT Prefill 性能拆解与优化路线（#8）](https://github.com/AkiYangDev/sglang/issues/8)** — 统一按 `ms/4K` 拆解 4K（`28,544`）、16K（`28,949`，`dp0` 忙率 **99.4%**）与 32K（`28,905 tok/s/NPU`）相对 DeepInfer 官方 Pareto 的逐核差额（`MqsmlaKernel` 进出融合 `5.90 ms/4K`、3 个回退 mHC `2.54 ms/4K`），并通过 2,519 组 DCMI V2 读数实证后十层 MegaMoE 变慢（`r = -0.93 / -0.84 / -0.82`）源于 ~950 W / 62°C 下的 **`SW_EDP`（`0x8`）电流保护降频**。
- **[Ascend A5 Decode 对标 vLLM-Ascend 差距与优化项（#7）](https://github.com/AkiYangDev/sglang/issues/7)** — 对照 4 机 DP32/EP32 SGLang（BS=8 `18.85 ms`）与 8 机 DP64/EP64 vLLM-Ascend `d5b83dd`（`10.73 ms`），逐核拆清 `+8.12 ms` 差距：静默落入 MQSMLA 544B 破坏 `v41f_qkv_lora`（`~3.0–3.3 ms`）、Target→Draft 图外同步空泡（`~1.2–1.5 ms`）、EP32/EP64 权重访存差（`1.34 ms`）与 DSpark Draft 3 层未融合（`~0.65–0.70 ms`）。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/bench-950dt-zh-dark.svg" />
  <img src="assets/bench-950dt-zh-light.svg" width="100%" alt="8 卡 Ascend 950DT 128K Prefill 从 3,205 爬坡至 25,392（#128）与 28,949 tok/s/NPU（#138），右侧为 DSpark Draft BF16 WoA 8.6 倍与单核输入准备 2.35 倍加速对照。" />
</picture>

### 核心合入与 950DT 最新突破

| 方向 | 工程改动与实测收益 | PR 与状态 |
| --- | --- | --- |
| **16K / 32K Prefill 峰值方案** | MegaMoE 物理 staging 扩至 16K 并用 NPU event 延后末块同步，复用 mHC FP32 工作区与 `Wq_a`/`Wkv` 共享 MXFP8 量化，按需捕获 YOCO 尾图并原位覆写元数据；8 卡 950DT 实测 16K **28,949.21**（`565.96 ms`）、32K **28,905.00 新算 tok/s/NPU**（`1,133.64 ms`，跨机 32K 已跑通） | [randgun #138](https://github.com/randgun/sglang/pull/138)<br><sub>已合入</sub> |
| **16K / 32K 工作区收紧** | 在 8 卡 950DT CANN 9.3 上对 ≥16K chunk 复用 4,096 行 MegaMoE 对称缓冲与单份 Engram FP32 工作区，16K 由 **3,205.36 提至 25,391.57 新算 tok/s/NPU（7.9×）**，32K 从 **OOM 跑通至 26,320.26 新算 tok/s/NPU** | [randgun #128](https://github.com/randgun/sglang/pull/128)<br><sub>已合入</sub> |
| **DSpark Draft BF16 `wo_a` 与单核准备** | 承接 [#7](https://github.com/AkiYangDev/sglang/issues/7) 拆解落地：`#142` 用 CANN transpose BMM 将 Draft 3 层 `wo_a` 保留在 BF16（B=3 `479.42 → 168.60 µs`，B=24 `603.68 → 170.49 µs`，B=192 **1,943.47 → 225.28 µs / 8.6×**，接 `wo_b` 后相对 L2 ≤0.07%）；`#143` 用单次 Triton 启动合并槽位收集、位置与锚点写入（B=64 **81.30 → 34.62 µs / 2.35×**，三项输出精确一致） | [randgun #142](https://github.com/randgun/sglang/pull/142)<br><sub>草稿</sub><br>[randgun #143](https://github.com/randgun/sglang/pull/143)<br><sub>草稿</sub> |
| **DeepGEMM MegaMoE 与共享专家融合** | `#41` / `Ascend #1548` 接入 DeepGEMM-Ascend MegaMoE Prefill（较 AllGather **+21.8%**，`13,035.87 → 15,872.72 tok/s/NPU`）；`#57` 将本地 MXFP8 共享专家融合进同一次 MegaMoE（4K Prefill **+2.84%**，固定输入 Decode **+6.54% / +7.87%**，配合 `#1146` 实现 **80/80** 全词表 logits 逐位一致） | [randgun #41](https://github.com/randgun/sglang/pull/41)<br><sub>已合入</sub><br>[randgun #57](https://github.com/randgun/sglang/pull/57)<br><sub>已合入</sub><br>[Ascend #1548](https://github.com/Ascend/sglang/pull/1548)<br><sub>草稿</sub> |
| **Engram 按列 HCCL 直连交换** | 按列通过 AllToAll 将 24 列哈希 ID 直发分片所属卡（ID 缓冲 `6 → 0.75 MiB/卡`）；8 卡 950DT 128K/4K Prefill **17,729.57 → 18,596.70 tok/s/NPU（+4.89%）**，P50 降 `21.71 ms`，峰值显存降 `236.34 MiB`，`786,432/786,432` BF16 逐位一致（`#125` 放宽至统一引擎） | [randgun #55](https://github.com/randgun/sglang/pull/55)<br><sub>已合入</sub><br>[randgun #125](https://github.com/randgun/sglang/pull/125)<br><sub>已合入</sub> |
| **消除 Engram E8M0 `int64 LeftShift`** | 将 `(exps << 23)` 改为逐比特一致的 `exponent * (1 << 23)`，消除 8 卡 950DT 单次 verify 中位 **4.58 ms** 耗时（辅助函数 `2.415 → 0.055 ms`、`58.716 → 0.059 ms`），推动 8 卡 A5 128K 热缓存服务达到 **29,553.51 tok/s（+3.70%）** | [Ascend #1530](https://github.com/Ascend/sglang/pull/1530)<br><sub>已合入</sub><br>[#53702](https://github.com/sgl-project/sglang/pull/53702)<br><sub>待合入</sub> |
| **DSpark AscendOps 阶段隔离** | `#1535` / `#53715` 支持为 draft 显式配置非融合阶段（避免 128/top-3 与 384/top-6 触发 `aclnnMegaMoe EZ0024`，8 卡 A5 跑通 **1,536/1,536** 条 128K、稳态 **14,263.63 tok/s**）；`#1543` 在固定 DSpark PD Prefill 跳过闲置 Decode 融合初始化 | [Ascend #1535](https://github.com/Ascend/sglang/pull/1535)<br><sub>已合入</sub><br>[Ascend #1543](https://github.com/Ascend/sglang/pull/1543)<br><sub>已合入</sub><br>[#53715](https://github.com/sgl-project/sglang/pull/53715)<br><sub>待合入</sub> |
| **A5 后端接入与按卡 CPU 亲和性** | 参与 [#47660](https://github.com/sgl-project/sglang/pull/47660)\* 迁移算子 API 对接与 metadata 校验（上游对齐见[草稿 #49005](https://github.com/sgl-project/sglang/pull/49005)）；`#80` 在原生 steady-prefill 中为 8/8 个子进程校验并继承互斥 12 核本地 CPU 掩码（`local12`） | [#47660](https://github.com/sgl-project/sglang/pull/47660)\*<br><sub>已合入</sub><br>[randgun #80](https://github.com/randgun/sglang/pull/80)<br><sub>已合入</sub> |

<details>
<summary>Ascend 950DT 与 910C Decode / Verify 优化清单及 128K 复测明细（12 个 PR）</summary>

**8 卡 Ascend A5 128K 热缓存复测明细（`#53702` / `Ascend #1530`）：** 两轮各 6,144 条请求、并发 768（输入 131,072、输出 1,024、前缀命中 99.90%），单轮全程吞吐分别为 **29,033.89** 与 **30,092.06 tok/s**，**合并全程 29,553.51 tok/s**、**合并稳态 30,398.04 tok/s**，平均 TTFT **3.42 s**、TPOT **21.50 ms**、E2E **25.42 s**，平均接受长度 `4.0373` token/verify。独立 768 请求诊断测得严格 draft 接受率 **76.26%**（`593,055 / 777,688`，194,422 次 verify）。

| 平台与方向 | 工程改动与实测收益 | PR 与状态 |
| --- | --- | --- |
| **950 · Engram Triton gate** | 连续 BF16（4 份 HC、隐藏维 4096/5120、≥256 行）复用融合 gate；950DT 重放 `389.42 → 153.12 µs`（320×5120）、`538.24 → 153.50 µs`（480×5120），设备任务 **66 → 2** | [#53837](https://github.com/sgl-project/sglang/pull/53837)<br><sub>待合入</sub> |
| **950 · 跳过 draft verify 拷贝** | 无宿主镜像 DSpark verify 重放跳过阻塞式 `seq_lens_cpu_int` 拷贝（B=32 `109.92 → 39.19 µs`，省约 70 µs/次；66/66 单测、24/24 128K 检索） | [#53709](https://github.com/sgl-project/sglang/pull/53709)<br><sub>待合入</sub><br>[Ascend #1536](https://github.com/Ascend/sglang/pull/1536)<br><sub>待合入</sub> |
| **950 · 移除冗余 `seqused_cmp_kv`** | 移除 CANNBot-DSL 压缩注意力中未使用的 `FloorDiv` + `Cast`（38 次调用设备任务 **114 → 38**，单次重放省 `86 µs`，24 组 BF16 逐位一致） | [#53835](https://github.com/sgl-project/sglang/pull/53835)<br><sub>待合入</sub> |
| **950 · Transpose BMM `wo_a`** | 可选 `npu_transpose_batchmatmul` 加速 BF16 Target Verify `wo_a`（32–132 行每层提速 **18.1%–23.6%**，`62.94 → 50.51 µs` 至 `81.67 → 66.34 µs`，接 MXFP8 `wo_b` 后 108/108 逐位一致） | [Ascend #1547](https://github.com/Ascend/sglang/pull/1547)<br><sub>草稿</sub> |
| **910C 与 950 · Compact DSpark Verify** | 在 Ascend 低压缩比后端启用 `SGLANG_RAGGED_VERIFY_MODE=compact`，将变长验证窗口压缩打包至更小捕获档位并保住 C1/C2 有效计数 | [Ascend #1538](https://github.com/Ascend/sglang/pull/1538)<br><sub>草稿</sub> |
| **910C · 本卡所属列 Engram 查表** | 仅查与本地 TP 分片相交的哈希列（24 列中 1–3 列）；`#1532` 覆盖 TP2/4/8/16、DP、CP 与 ReduceScatter（360 项逐位校验）。早期 910C 原型：`3.742 → 0.316 ms`（2,240 行），8 卡 W4A8 64K 单卡稳态 **+5.87%**（`1,474.66 → 1,561.16 tok/s`） | [#53963](https://github.com/sgl-project/sglang/pull/53963)<br><sub>待合入</sub><br>[Ascend #1532](https://github.com/Ascend/sglang/pull/1532)<br><sub>待合入</sub> |
| **910C · 可选分页 LI V2 重打分** | 将因果可见 8-token 候选块打包送入 LightningIndexer V2（`#53965` / `Ascend #1537` 定长 verify；`#53977` eager 短 extend）。8 卡 910C W4A8 64K/1K（`1fc4f5ac4959`）上 `#1537` 单卡稳态吞吐 **+25.25%**、TPOT **43.85 → 34.14 ms**（同分与贪心差异评估中，暂保留草稿） | [#53965](https://github.com/sgl-project/sglang/pull/53965)<br><sub>草稿</sub><br>[Ascend #1537](https://github.com/Ascend/sglang/pull/1537)<br><sub>草稿</sub><br>[#53977](https://github.com/sgl-project/sglang/pull/53977)<br><sub>草稿</sub> |

</details>

<details>
<summary>Ascend 950DT CANN 9.3 Prefill 探索与复现工程清单（randgun/sglang，20 个 PR：2 待合入，18 草稿）</summary>

| 方向 | 工程改动与验证范围 | PR 与状态 |
| --- | --- | --- |
| **Prefill 工作区 MXFP8 同步屏障** | 将 `#138` 延后等待前置到 Mega-mHC MXFP8 直写（`#139`）或 MegaGate/staging 首次写入前，省去整块单 tile 切片，通过 16K/32K CANN 9.3 启动预检与 CPU 回归 | [randgun #147](https://github.com/randgun/sglang/pull/147)<br><sub>草稿</sub> |
| **mHC 尾图状态保持** | 在 eager Prefill 尾图输入中保留归一化激活与混合系数并加 chunk 门限；16K 精度由 `172/192` 恢复至 **192/192** 逐位一致且吞吐 **+4.94%**（`25,355.17 → 26,608.52 tok/s/NPU`） | [randgun #134](https://github.com/randgun/sglang/pull/134)<br><sub>草稿</sub> |
| **Engram FP32 工作区复用** | 4,096 行分块复用单份 FP32 工作区（额外峰值 `1,536 → 576 MiB`，单卡 `2.444 → 0.942 ms`）；8 卡 950DT 8K **27,696.81**（+2.20%）与 32K **27,014.87**（+1.94%），logits SHA-256 逐字节一致 | [randgun #116](https://github.com/randgun/sglang/pull/116)<br><sub>草稿</sub> |
| **MXFP4 直排 CANN NZ** | 将 MegaMoE 打包权重直接重排为 CANN FRACTAL_NZ（单层 `10.174 → 0.960 ms`，峰值省 `238 MiB`，GMM 逐位一致；8 卡 16K 原型 `+19.39%`，32K `+7.07%/+4.47%`） | [randgun #105](https://github.com/randgun/sglang/pull/105)<br><sub>草稿</sub> |
| **Mega mHC 残差双槽复用** | 32K Prefill 中轮换复用两块 1.25 GiB `[32768, 4, 5120]` BF16 残差缓冲，1.25 GiB 分配记录 **42 → 5 次/卡/步**，物理内存 API 峰值耗时 **21.15 → 6.01 ms** | [randgun #104](https://github.com/randgun/sglang/pull/104)<br><sub>草稿</sub> |
| **MegaMoE 分块与双缓冲** | `#100` 以 4,096 行工作区分块执行大 Prefill（8K `820.02 → 389.45 ms`）；`#101` 用双份 626 MiB 工作区交替发射将 EP 同步减半（8K–32K `+1.65%–2.33%`） | [randgun #100](https://github.com/randgun/sglang/pull/100)<br><sub>草稿</sub><br>[randgun #101](https://github.com/randgun/sglang/pull/101)<br><sub>草稿</sub> |
| **共享专家独立 FP8 尺度** | 为融合共享专家保留独立激活量化尺度（配合 `DeepGEMM #50`）；8K 原型 `26,382.76 → 26,836.55 tok/s/NPU`（+1.72%，192/192 一致） | [randgun #106](https://github.com/randgun/sglang/pull/106)<br><sub>草稿</sub> |
| **Unified Radix 游标插入** | 以游标推进替代 124K 长前缀逐边切片拷贝；8 卡 950DT 2K **+3.66%**（`12,183.71 → 12,629.53 tok/s/NPU`），通过 2,304 组差分回归 | [randgun #99](https://github.com/randgun/sglang/pull/99)<br><sub>草稿</sub> |
| **8K 单块 WAR 同步与审计** | 为 8K 单块 DeepGEMM overlap 提供 `--coarse-war-barrier` 与 `--first-token-audit`（`381.50 → 310.39 ms`，**26,392.23 tok/s/NPU**，恢复 192/192 精确一致） | [randgun #108](https://github.com/randgun/sglang/pull/108)<br><sub>草稿</sub> |
| **CANN 9.2/9.3 Prefill 复现套件** | `#52` 汇总 CANN 9.2 B060 4K 复现（**21,589.68 / 21,526.08 新算 tok/s/NPU**）；`#43` 抽离 CANN 9.3 五档扫点与跨后端 HTTP 复现工具 | [randgun #52](https://github.com/randgun/sglang/pull/52)<br><sub>待合入</sub><br>[randgun #43](https://github.com/randgun/sglang/pull/43)<br><sub>草稿</sub> |
| **CANN 9.3 mHC 融合与 Recipes** | `#74` 自动启用 `MhcPreSinkhornV2`（`1.785 → 0.216 ms`，4K `+1.98%`，真实路由 logits 差异定位中）；`#111` 适配 Recipes `npu_hc_pre_v2` 入口 | [randgun #74](https://github.com/randgun/sglang/pull/74)<br><sub>待合入</sub><br>[randgun #111](https://github.com/randgun/sglang/pull/111)<br><sub>草稿</sub> |
| **元数据、AllToAllV 与工作区精简** | `#64` 在 AllToAllV 中复用路由计数（2K `+2.22%` / 4K `+1.94%`，96/96 logits 一致）；`#75` 跨层复用 KV 长度（每步少 98 个设备算子）；`#110` 移除闲置 FlashMLA slot scratch；`#45` 按行切分原生投影/FFN 工作区；`#103` 合并五段尾层 reader 图 EP 协商（2K `+3.58%`）；`#132` 统一 Engram 布局与 MegaMoE 4096 约束 | [randgun #64](https://github.com/randgun/sglang/pull/64)、[#75](https://github.com/randgun/sglang/pull/75)、[#110](https://github.com/randgun/sglang/pull/110)、[#45](https://github.com/randgun/sglang/pull/45)、[#103](https://github.com/randgun/sglang/pull/103)、[#132](https://github.com/randgun/sglang/pull/132)<br><sub>草稿</sub> |

</details>

<sub>**延伸阅读：** <a href="https://akiyangdev.github.io/llm-inference-notes/articles/performance/deepseek-v41-flash-128k-launch-config/">128K 启动配置</a> · <a href="https://akiyangdev.github.io/llm-inference-notes/articles/performance/deepseek-v41-flash-128k-hot-decode-tuning/">128K 解码调优</a> · <a href="https://akiyangdev.github.io/llm-inference-notes/articles/performance/engram-e8m0-int64-leftshift-ascend-950/">Engram E8M0 LeftShift</a> · <a href="https://akiyangdev.github.io/llm-inference-notes/articles/performance/deepseek-v41-flash-ascend-910c-hot-prefix-tuning/">910C 热前缀指南</a> · <a href="https://akiyangdev.github.io/llm-inference-notes/articles/performance/deepinfer-ascend-950dt-tilelang-ops-source-analysis/">DeepInfer 950DT 34 个 TileLang 算子</a> · <a href="https://akiyangdev.github.io/llm-inference-notes/articles/performance/deepinfer-mhc-and-engram-inference-source-analysis/">DeepInfer mHC 与 Engram</a> · <a href="https://akiyangdev.github.io/llm-inference-notes/articles/performance/deepinfer-ascend-950dt-to-sglang-porting-analysis/">DeepInfer → SGLang 移植剖析</a></sub>

<a id="npu-kernels"></a>

## Ascend NPU 算子核与确定性

围绕 **DeepGEMM-Ascend**、**CANNBot-DSL** 与 **Triton** 开展设备侧算子实现、调度优化与精度排障。

| 算子 / 方向 | 工程改动与实测收益 | PR 与状态 |
| --- | --- | --- |
| **QLI DMA TopK 确定性修复** | 将 CANNBot-DSL 量化 Lightning Indexer 读取同分种子的标量 GM 读改为单次 32 字节对齐 MTE2 DMA 入 UB，彻底消除重复执行漂移（**995 → 0** 与 **1,058 → 0 / 4,096 行**，延迟仅增约 0.3%），打通 8 卡 950DT 真实路由 **768/768** 首 token 与 **256/256** 全词表 FP32 logits 逐位一致 | [kernel #1146](https://github.com/sgl-project/sgl-kernel-npu/pull/1146)<br><sub>待合入</sub> |
| **DeepGEMM-Ascend MegaMoE** | `#50` 新增可选 `shared_input=(x, sf)` 接口，让本地 FP8 共享专家保留独立激活量化尺度（完成 `dav-3510` 毕昇编译链接）；`#51` 将共享 Prefill Linear2 按 4×256 行分批释放并缩短前置 Linear1，8 卡 950DT 4K/8K 降延 `-1.1%–1.2%` 与 `-0.91%–1.11%`，混合规模 **-4.14%**（8/8 卡 BF16 逐位一致，1,092 项调度校验） | [DeepGEMM #50](https://github.com/deepseek-ai/DeepGEMM-Ascend/pull/50)<br><sub>草稿</sub><br>[DeepGEMM #51](https://github.com/deepseek-ai/DeepGEMM-Ascend/pull/51)<br><sub>草稿</sub> |
| **CANNBot-DSL DSv4.1 算子** | 与 ClownBin 在 [kernel #964](https://github.com/sgl-project/sgl-kernel-npu/pull/964)\* 接入 7 个计算与 metadata API（分发契约、PyTorch 参考与测试、K 尾块修复），并在 `#1012` 统一全部公开 wrapper、registry、测试与文档为 `_dsl` 命名 | [kernel #1012](https://github.com/sgl-project/sgl-kernel-npu/pull/1012)<br><sub>已合入</sub> |
| **Triton 分配器编译缓存去重** | `alloc_extend` 编译键改为 2,048-token 循环块数；910C 15 组定长输入下 Triton 缓存项由 **13 降至 3**，首次编译+重放由 **37.54 降至 7.37 s**，消除 EP16 约 2.13 s 全流编译停顿 | [kernel #1077](https://github.com/sgl-project/sgl-kernel-npu/pull/1077)<br><sub>待合入</sub> |

<details>
<summary>sgl-kernel-npu 算子精度、Tiling 与图回放修复清单（9 个待合入 PR）</summary>

| 方向 | 工程改动 | PR 与状态 |
| --- | --- | --- |
| GDN 精度 | 保留 GDN gating / decode 的 Softplus 精度 | [#933](https://github.com/sgl-project/sgl-kernel-npu/pull/933)<br><sub>待合入</sub> |
| GDN 布局 | 规范化非连续的 GDN gating 输入 | [#932](https://github.com/sgl-project/sgl-kernel-npu/pull/932)<br><sub>待合入</sub> |
| 稀疏索引器 | 排除非 2 的幂 decode TopK 中的 padding 归约干扰 | [#935](https://github.com/sgl-project/sgl-kernel-npu/pull/935)<br><sub>待合入</sub> |
| 索引器缓存 | 为 indexer tiling 缓存键补齐稀疏属性 | [#926](https://github.com/sgl-project/sgl-kernel-npu/pull/926)<br><sub>待合入</sub> |
| RMSNorm | 以 FP32 计算无权重 RMSNorm | [#934](https://github.com/sgl-project/sgl-kernel-npu/pull/934)<br><sub>待合入</sub> |
| 图回放 | 保留跨计算图重放的 matmul tiling 配置 | [#930](https://github.com/sgl-project/sgl-kernel-npu/pull/930)<br><sub>待合入</sub> |
| KV 缓存 | 处理大于 16 token 的 cache-location 窗口 | [#925](https://github.com/sgl-project/sgl-kernel-npu/pull/925)<br><sub>待合入</sub> |
| 采样 | 处理 argmax probability 中前置 tile 全部被屏蔽的情况 | [#924](https://github.com/sgl-project/sgl-kernel-npu/pull/924)<br><sub>待合入</sub> |
| 压缩器 | 保持 arch22 compressor 在不同 batch 下的累加顺序 | [#922](https://github.com/sgl-project/sgl-kernel-npu/pull/922)<br><sub>待合入</sub> |

</details>

<a id="eplb-work"></a>
<a id="upstream-work"></a>

## Ascend 上的专家并行负载均衡（EPLB）

在专家并行的 MoE 推理里，单个过载 rank 会拖慢整个集群。动态 EPLB 根据近期路由计数重排专家副本，只有慢卡上省下的时间超过布局规划、权重搬运与路由表切换的综合开销时，这套机制才真正划算。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/eplb-storage-zh-dark.svg" />
  <img src="assets/eplb-storage-zh.svg" width="100%" alt="把 NZ 与紧致物理存储映射为可写专家字节行，交给迁移器处理，保留 padding、计算图原分配地址与 arch22 MegaMoE 专家视图。" />
</picture>

### 动态 EPLB 服务实测（Ascend 910C W8A8 PD）

| 指标 | EPLB OFF | EPLB ON | 变化 |
| --- | ---: | ---: | ---: |
| **输出吞吐**（token/s） | 2,648.89 | **3,627.05** | **+36.93%** |
| **平均 TTFT**（s） | 41.43 | **25.63** | **-38.14%** |
| **平均 E2E**（s） | 50.49 | **36.39** | **-27.93%** |
| **平均 TPOT**（ms/token） | 8.85 | 10.52 | +18.87% *（实际 decode batch 增大）* |

<details>
<summary>实验配置、DSpark 接受计数与完整复现数据</summary>

成对试验使用 `08865d168`：Ascend 910C，P+D 共 16 张物理卡 / 32 个芯片，每端 TP16/EP16/attention-DP16，DSpark gamma 5 / verify 6，输入 16,384、输出 1,024 token，并发 128，关闭 prefix/index cache，两组实际 KV 容量对齐。吞吐统计共同 **[60, 360) s** 窗口内实际收到的生成 token；延迟统计窗口内发起并成功完成的请求。

| 指标 | EPLB OFF | EPLB ON |
| --- | ---: | ---: |
| 输出吞吐，token/s | 2,648.89 | 3,627.05 |
| 平均 TTFT，s | 41.43 | 25.63 |
| 平均 TPOT，ms/token | 8.85 | 10.52 |
| 平均 E2E，s | 50.49 | 36.39 |
| 接受长度，token/verify | 5.988304 | 5.988304 |
| 实测严格 draft 接受率 | 100% | 100% |
| 正确 / 提议 draft token，延迟样本组 | 658,350 / 658,350 | 908,010 / 908,010 |
| 全程成功 / 失败请求 | 3,072 / 0 | 3,072 / 0 |

3,072 对生成文本逐一相同。旧 ND 路径与物理字节迁移的成本有独立对照，见[物理存储迁移实录](https://akiyangdev.github.io/llm-inference-notes/articles/performance/ascend-eplb-physical-storage-migration/)。

</details>

### 上游 EPLB 工程演进

| 工作流 | 机制与实测效果 | PR 与状态 |
| --- | --- | --- |
| **接入 Ascend 动态 EPLB** | 首版 NPU 支持，补齐发送侧有效路由统计与保地址权重迁移 | [#47574](https://github.com/sgl-project/sglang/pull/47574)<br><sub>已合入</sub> |
| **隔离 draft 与 target 统计** | 在 [#48603](https://github.com/sgl-project/sglang/issues/48603) 报告滚动窗口污染并在 [#47922](https://github.com/sgl-project/sglang/pull/47922)（已关闭）提交初版修复，核心修复合入 ch-wan 的 PR | [#48751](https://github.com/sgl-project/sglang/pull/48751)\*<br><sub>已合入</sub> |
| **原位迁移专家物理存储** | 通过可写字节视图搬运完整物理块，保留 FRACTAL_NZ padding、图分配地址、TP/HCCL 通信组复用、draft 隔离与 950PR FP4 NZ format 50 | [#49701](https://github.com/sgl-project/sglang/pull/49701)<br><sub>已合入</sub> |
| **arch22 MegaMoE 与 EPLB 共享权重** | 让 W13/W2 复用同一份批式 NZ 物理分配，并为 MegaMoE 构造逐专家 2D NZ 视图（支持 BF16/W8A8/W4A8），消除双份显存占用且在 910C EP16 HCCL 迁移时地址全程有效 | [Ascend #1546](https://github.com/Ascend/sglang/pull/1546)<br><sub>已合入</sub> |
| **动态重平衡间隔控制器** | 基于滚动窗口提供 `recommend` / `auto` 策略与 P95 护栏；8 卡 A5 PD 中 `auto` D128 使中位吞吐 **+29.4%**（`217.65 → 281.66 tok/s`，检查 `28.15 → 13.09 ms`） | [#53290](https://github.com/sgl-project/sglang/pull/53290)<br><sub>待合入</sub> |
| **HCCL P2P 异步迁移** | 独立 P2P 组逐层后台准备新权重、前台不中断；EP16 固定布局对照最慢单步 `11.48 → 3.79 ms`（单步 P95 `0.61 → 2.71 ms`） | [#50784](https://github.com/sgl-project/sglang/pull/50784)<br><sub>待合入</sub> |
| **按批次选专家副本（LPLB）** | 按当前 batch 在已有副本间分流并原位刷新图捕获求解缓冲区；此前长输出 P/D 同条件对照吞吐 `-6.33%` | [#50517](https://github.com/sgl-project/sglang/pull/50517)<br><sub>草稿</sub> |

<details>
<summary>#53290、#50784 与 #50517 详细对照实测数据</summary>

- **#53290（动态重平衡间隔控制器）：** 53 项 CPU/Gloo 校验通过。8 卡 Ascend 950DT 上 DeepSeek-V4.1-Flash 混部从固定 `64 → 128` 输出吞吐由 **569.6 升至 661.7 tok/s**（检查总耗时 `75.0 → 35.8 s`）；PD 分离实测（`663050a65`）中 `auto` 自主试用并保留 `D128`，相对固定 `D64` 每步检查开销由 **28.15 降至 13.09 ms**，中位输出吞吐提高 **+29.4%**（**217.65 → 281.66 tok/s**，P95 TTFT `2,743.76 → 1,648.05 ms`，P95 TPOT `32.12 → 31.56 ms`，P95 E2E `+4.9%`）。
- **#50784（HCCL P2P 异步迁移）：** 包含 Ascend 910C 迁移与正确性验证；一次 EP16 固定布局对照中，最慢前向步从 **11.48 降至 3.79 ms**，单步 P95 从 **0.61 升至 2.71 ms**。
- **#50517（LPLB）：** 保留逻辑 top-k 选择并在 EPLB 更新后原位刷新预分配求解缓冲区。此前一组同条件长输出 P/D 对照中，吞吐下降 **6.33%**，平均 TPOT 从 **19.07 升至 20.87 ms**。

</details>

<sub>**延伸阅读：** <a href="https://akiyangdev.github.io/llm-inference-notes/articles/distributed/eplb-study-guide/">EPLB 专题入口（34 篇）</a> · <a href="https://akiyangdev.github.io/llm-inference-notes/articles/performance/deepinfer-ascend-950dt-udma-eplb-source-analysis/">DeepInfer 950DT UDMA EPLB</a> · <a href="https://akiyangdev.github.io/llm-inference-notes/articles/distributed/sglang-eplb-gpu-npu-implementation/">GPU 与 NPU 对照</a> · <a href="https://akiyangdev.github.io/llm-inference-notes/articles/performance/eplb-pr49701-commit-evolution/">PR #49701 演进</a> · <a href="https://akiyangdev.github.io/llm-inference-notes/articles/performance/ascend-dynamic-eplb-interval-tuning-design/">动态间隔设计</a> · <a href="https://akiyangdev.github.io/llm-inference-notes/articles/performance/async-eplb-foreground-wait/">异步前台等待</a> · <a href="https://akiyangdev.github.io/llm-inference-notes/articles/performance/eplb-prefill-decode-parameter-design/">P/D 窗口与间隔</a></sub>

<a id="host-and-runtime"></a>
<a id="other-upstream"></a>

## 宿主路径性能与服务运行时

| 方向 | 工程改动与实测收益 | PR 与状态 |
| --- | --- | --- |
| **A3 PD C4 状态交接** | 按行注册与对端局部寻址，修复 P/D 环长不一致（`8 行对 16 行`）时的 C4 压缩器传输失败 | [#47934](https://github.com/sgl-project/sglang/pull/47934)<br><sub>已合入</sub> |
| **128K RadixCache 与 API 热路径** | 零拷贝 NumPy `argmax()` 将 128K `match_prefix()` 由 `258.68 → 146.40 µs`（`match_at` `176.20 → 73.37 µs`）；`/generate` 校验 `18.608 → 3.516 ms`（约 5.3×）；`/detokenize` `24.54 → 17.40 ms` | [#53862](https://github.com/sgl-project/sglang/pull/53862)、[#53718](https://github.com/sgl-project/sglang/pull/53718)、[#53757](https://github.com/sgl-project/sglang/pull/53757)<br><sub>待合入</sub> |
| **纯前缀压测客户端内存复用** | 消除 GSP、one-batch 与 HiCache 逐请求复制 token ID / 文本的开销；128 × 128K GSP 重载私有内存 **648.44 → 5.11 MiB**（缓存 `61.9 MB → 490 KB`） | [#53726](https://github.com/sgl-project/sglang/pull/53726)、[#53760](https://github.com/sgl-project/sglang/pull/53760)、[#53761](https://github.com/sgl-project/sglang/pull/53761)、[#53762](https://github.com/sgl-project/sglang/pull/53762)<br><sub>待合入</sub> |
| **MoE ACL Graph 无效掩码裁剪** | 未开启统计时跳过 TopK recorder `-1` 掩码（320 行 `674.15 → 448.43 µs`，**320 → 160** 任务；480 行 `757.60 → 528.25 µs`）；消除无 Waterfill 时 HashTopK 二次掩码（`516.8 → 471.8 µs`） | [#53815](https://github.com/sgl-project/sglang/pull/53815)、[#53838](https://github.com/sgl-project/sglang/pull/53838)<br><sub>待合入</sub> |

<details>
<summary>RadixCache、API 入口与长上下文压测宿主路径清单（7 个待合入 PR）</summary>

| 方向 | 工程改动与实测收益 | PR 与状态 |
| --- | --- | --- |
| RadixCache 查找 | `RadixKey.match_at()` 对 ≥ 8K 窗口改用零拷贝 NumPy 视图与单次 `argmax()`（AArch64 128K `match_prefix` `258.68 → 146.40 µs`，`match_at` `176.20 → 73.37 µs`） | [#53862](https://github.com/sgl-project/sglang/pull/53862)<br><sub>待合入</sub> |
| API 契约解码器 | 为生成的 `TokenIds` / `Int64List` / `MatchedTokens` 解码器加入精确 `int` 快路径（Linux aarch64 128K ID `18.608 → 3.516 ms`） | [#53718](https://github.com/sgl-project/sglang/pull/53718)<br><sub>待合入</sub> |
| Detokenize 接口 | 复用 Pydantic 已校验的 token ID，省去二次扫描与拷贝（1 × 128K `24.54 → 17.40 ms`；8 × 16K `22.80 → 16.49 ms`） | [#53757](https://github.com/sgl-project/sglang/pull/53757)<br><sub>待合入</sub> |
| GSP token ID 数据集 | `question_len=0` 时同组共享前缀列表（128 × 128K 生成 `138.21 → 10.75 MiB`，重载 `648.44 → 5.11 MiB`，pickle `61.9 MB → 490 KB`） | [#53726](https://github.com/sgl-project/sglang/pull/53726)<br><sub>待合入</sub> |
| GSP 文本数据集 | 同组复用渲染后的首轮文本与长度（32 × 32K 编码调用 `32 → 1`，pickle `4.09 MB → 129 KB`；512 行采样 `5.59 → 1.10 ms`） | [#53760](https://github.com/sgl-project/sglang/pull/53760)<br><sub>待合入</sub> |
| One-batch 客户端 | 在生成批与预热批间共享固定 prompt ID 列表（32 × 32K 100% 预热 `16.78 MB → 262 KB`） | [#53761](https://github.com/sgl-project/sglang/pull/53761)<br><sub>待合入</sub> |
| HiCache 热缓存压测 | `--pcts 100` 直接复用共享前缀并在 99% 场景及时释放预热切片（64 × 70K 列表 `64 → 1`，`35.84 MB → 562 KB`） | [#53762](https://github.com/sgl-project/sglang/pull/53762)<br><sub>待合入</sub> |

</details>

<details>
<summary>SGLang MoE、PD/Gateway、显存、注意力与量化修复清单（14 个 PR：13 待合入，1 草稿）</summary>

| 方向 | 工程改动 | PR 与状态 |
| --- | --- | --- |
| MoE 图优化 | 未开启统计时跳过 TopK recorder 掩码（`674.15 → 448.43 µs`，任务 `320 → 160`） | [#53815](https://github.com/sgl-project/sglang/pull/53815)<br><sub>待合入</sub> |
| MoE 图优化 | 无 Waterfill 时消除 HashTopK 对 padding 的二次掩码（`516.8 → 471.8 µs`，每次省 3 个任务） | [#53838](https://github.com/sgl-project/sglang/pull/53838)<br><sub>待合入</sub> |
| Gateway 生命周期 | decode 提前失败时取消仍待处理的 prefill | [#49792](https://github.com/sgl-project/sglang/pull/49792)<br><sub>待合入</sub> |
| 压测计时 | 记录非流式请求的 PD decode 接管时间 | [#47772](https://github.com/sgl-project/sglang/pull/47772)<br><sub>待合入</sub> |
| 上下文显存 | 按服务上下文限制 DeepSeek-V4 RoPE 表大小 | [#47721](https://github.com/sgl-project/sglang/pull/47721)<br><sub>草稿</sub> |
| 显存释放 | 释放 DeepSeek-V4 临时 RoPE 表 | [#47718](https://github.com/sgl-project/sglang/pull/47718)<br><sub>待合入</sub> |
| Metadata 复用 | 在 prefill metadata 中复用 CPU query 长度 | [#47663](https://github.com/sgl-project/sglang/pull/47663)<br><sub>待合入</sub> |
| MLA / KV 缓存 | 在 CPU 回收时保留 MLA NZ 缓存数据 | [#47659](https://github.com/sgl-project/sglang/pull/47659)<br><sub>待合入</sub> |
| Sparse KV | 在物理 host 槽位中保留 sparse-KV 共享前缀 | [#47654](https://github.com/sgl-project/sglang/pull/47654)<br><sub>待合入</sub> |
| MLA 注意力 | 在 TP all-gather 后正确切片 MLA latent K | [#47634](https://github.com/sgl-project/sglang/pull/47634)<br><sub>待合入</sub> |
| MoE | 为 BF16 与 INT8 专家正确应用 SwiGLU clamp | [#47656](https://github.com/sgl-project/sglang/pull/47656)<br><sub>待合入</sub> |
| MoE 路由 | 遵循 simple TopK 的打分方式与路由缩放 | [#47629](https://github.com/sgl-project/sglang/pull/47629)<br><sub>待合入</sub> |
| 量化正确性 | 保留 AWQ linear fallback 权重 dtype | [#47639](https://github.com/sgl-project/sglang/pull/47639)<br><sub>待合入</sub> |
| 量化正确性 | 修正 GPTQ linear 零点偏移符号 | [#47637](https://github.com/sgl-project/sglang/pull/47637)<br><sub>待合入</sub> |

</details>

<a id="projects"></a>

## 项目与技术笔记

<table>
  <tr>
    <td width="50%" valign="top">
      <b><a href="https://github.com/AkiYangDev/mini-deepinfer">mini-DeepInfer</a></b><br />
      <sub>14 课可运行教学引擎 · CPU 逐轮演示 &amp; Ascend 910C</sub>
      <p>围绕 DeepInfer 执行设计的可运行教学推理引擎，覆盖调度、连续批处理、分块 prefill、KV 槽位回收与投机解码，并支持 Ascend 910C 上的 Qwen3.5（0.8B draft / 2B target）实机生成。</p>
      <a href="https://github.com/AkiYangDev/mini-deepinfer">查看项目仓库</a>
    </td>
    <td width="50%" valign="top">
      <b><a href="https://akiyangdev.github.io/llm-inference-notes/">LLM Inference Notes</a></b><br />
      <sub>133 篇文章 · 9 个可运行实验 · 34 篇 EPLB 与 DeepInfer 950DT 专题</sub>
      <p>我的中文技术博客与工程文档库，系统覆盖 GPU/NPU 架构、集合通信、TileLang 与 CANNBot-DSL 算子、SGLang / DeepInfer 源码剖析、投机解码与端到端性能诊断。</p>
      <a href="https://akiyangdev.github.io/llm-inference-notes/">访问技术博客</a> &nbsp;·&nbsp; <a href="https://akiyangdev.github.io/llm-inference-notes/series/">四阶段阅读地图</a>
    </td>
  </tr>
</table>

<br />

<p align="center"><b>欢迎来聊推理、算子，或者一个能复现的 bug 🐋</b></p>
