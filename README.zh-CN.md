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
  <a href="#user-content-deepseek-v41">Prefill 与 Decode</a> &nbsp;·&nbsp;
  <a href="#user-content-npu-kernels">NPU 算子核</a> &nbsp;·&nbsp;
  <a href="#user-content-eplb-work">动态 EPLB</a> &nbsp;·&nbsp;
  <a href="#user-content-projects">项目与技术笔记</a> &nbsp;·&nbsp;
  <a href="#user-content-host-and-runtime">完整归档</a>
</p>

我是一名**大模型推理系统工程师**，持续贡献于 SGLang、Ascend/sglang、DeepGEMM-Ascend 与 sgl-kernel-npu。工作覆盖推理引擎全链路：长上下文前缀缓存、分布式 MoE 负载均衡、PD 分离调度、投机解码、计算图回放以及底层算子与 kernel 性能工程，近期重点落地在 Ascend NPU 上的 DeepSeek 大规模推理优化。

<a id="at-a-glance"></a>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/metrics-zh-dark.svg" />
    <img src="assets/metrics-zh-light.svg" width="100%" alt="核心实测指标：8 卡 950DT 16K Prefill 28,949 tok/s/NPU、BS64 Paged C1+C2 Indexer 降延 60%、QLI TopK 漂移清零 0/4,096、动态 EPLB 输出吞吐 +36.93%。" />
  </picture>
</p>

<a id="deepseek-v41"></a>

## Prefill 与 Decode 性能工程

在 8 卡 Ascend 950DT（CANN 9.3）与 910C 上面向 DeepInfer 和 vLLM-Ascend 开展逐核实测对标与全链路优化。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/bench-950dt-zh-dark.svg" />
  <img src="assets/bench-950dt-zh-light.svg" width="100%" alt="左：8 卡 950DT 128K Prefill 爬坡至 16K 28,949 与 32K 28,905 tok/s/NPU（#138 已合入）；右：BS=64 C1/C2 Indexer 降延 62%/59%、Draft WoA 8.6 倍与单核准备 2.35 倍加速。" />
</picture>

<table>
  <tr>
    <td width="50%" valign="top">
      <b>Prefill 大块吞吐爬坡（8 卡 Ascend 950DT）</b><br />
      <sub><a href="https://github.com/AkiYangDev/sglang/issues/8">对标 DeepInfer 的完整逐核拆解（#8）</a></sub>
      <ul>
        <li><b>16K / 32K 峰值方案：</b>16K MegaMoE 物理分块、末块延迟同步、mHC FP32 复用与 YOCO 尾图将 16K 从 <code>3,205 → 28,949</code>（忙率 99.4%）、32K 从 <code>OOM → 28,905 tok/s/NPU</code>（<a href="https://github.com/randgun/sglang/pull/138">#138</a>、<a href="https://github.com/randgun/sglang/pull/128">#128</a> <sub>已合入</sub>）</li>
        <li><b>DeepGEMM MegaMoE 与共享专家融合：</b>Prefill 较 AllGather <b>+21.8%</b>；本地 MXFP8 共享专家融合实现 Prefill <b>+2.84%</b>、Decode <b>+6.54–7.87%</b> 且 80/80 logits 逐位一致（<a href="https://github.com/randgun/sglang/pull/41">#41</a>、<a href="https://github.com/randgun/sglang/pull/57">#57</a> <sub>已合入</sub>）</li>
        <li><b>Engram 按列 HCCL 交换：</b>AllToAll 按分片直发将 128K/4K Prefill 提速 <b>+4.89%</b>（峰值显存降 <code>236 MiB</code>，逐位一致）（<a href="https://github.com/randgun/sglang/pull/55">#55</a>、<a href="https://github.com/randgun/sglang/pull/125">#125</a> <sub>已合入</sub>）</li>
        <li><b>硬件降频根因实证：</b>2,519 组 DCMI V2 读数实证后十层 MegaMoE 变慢（<code>r = -0.93</code>）源于 ~950 W / 62°C 下的 <code>SW_EDP</code> 电流保护降频</li>
      </ul>
    </td>
    <td width="50%" valign="top">
      <b>Decode、DSpark 与稀疏 Indexer 优化</b><br />
      <sub><a href="https://github.com/AkiYangDev/sglang/issues/7">对标 vLLM-Ascend 的 BS=8 差距分析（#7）</a></sub>
      <ul>
        <li><b>DSpark Draft 三连合入：</b>BF16 transpose-BMM <code>wo_a</code>（B=192 <b>8.6×</b>）、单核 Triton 准备（<b>2.35×</b>）与 5 处 MegaMHC 边界融合；8 卡 128K 联合稳态 Decode <b>+14.55%</b>（<code>685 → 785 tok/s/NPU</code>，单步 <code>-6.53%</code>）（<a href="https://github.com/randgun/sglang/pull/142">#142</a>、<a href="https://github.com/randgun/sglang/pull/143">#143</a>、<a href="https://github.com/randgun/sglang/pull/149">#149</a> <sub>已合入</sub>）</li>
        <li><b>Paged C1 &amp; C2 DeepGEMM Indexer：</b>BS=64 下 4 层 C1 降延 <b>-62%</b>（<code>1,744 → 661 µs</code>）、3 层 C2 降延 <b>-59%</b>（<code>1,528 → 633 µs</code>），单步省 <b>1.98 ms</b>（<a href="https://github.com/randgun/sglang/pull/162">#162</a> <sub>待合入</sub>、<a href="https://github.com/randgun/sglang/pull/156">#156</a> <sub>草稿</sub>）</li>
        <li><b>528B Draft SWA 与元数据前移：</b>528B SWA 联合 MegaMHC 将 E2E P50 降 <b>-38%</b>（稳态 <b>+10.59%</b>）；侧流前移掩盖 173 个 verify 元数据任务（<a href="https://github.com/randgun/sglang/pull/148">#148</a>、<a href="https://github.com/randgun/sglang/pull/153">#153</a> <sub>待合入</sub>）</li>
        <li><b>发行版落地与 128K 整机服务：</b>消除 Engram <code>LeftShift</code> 推动 8 卡 A5 128K 达 <b>29,553.51 tok/s（+3.70%）</b>；DSpark 阶段隔离修复 <code>EZ0024</code>（<a href="https://github.com/Ascend/sglang/pull/1530">Ascend #1530</a>、<a href="https://github.com/Ascend/sglang/pull/1535">#1535</a>、<a href="https://github.com/Ascend/sglang/pull/1543">#1543</a> <sub>已合入</sub>）</li>
      </ul>
    </td>
  </tr>
</table>

<a id="npu-kernels"></a>

## Ascend NPU 算子核与确定性

| 算子 / 方向 | 机制与实测收益 | PR 与状态 |
| --- | --- | --- |
| **QLI DMA TopK 确定性修复** | 标量读 GM 种子改为单次 32 字节对齐 MTE2 DMA 入 UB，漂移 **995 → 0** 与 **1,058 → 0 行**（延迟仅 +0.3%），打通 **768/768** 首 token 与 **256/256** 全词表 FP32 logits 逐位一致 | [kernel #1146](https://github.com/sgl-project/sgl-kernel-npu/pull/1146)<br><sub>待合入</sub> |
| **DeepGEMM-Ascend MegaMoE** | 可选 `shared_input=(x, sf)` 独立 FP8 共享尺度接口（`#50`）及 Prefill Linear2 分批释放（`#51`，混合规模 **-4.14%**，8/8 卡 BF16 逐位一致） | [DeepGEMM #50](https://github.com/deepseek-ai/DeepGEMM-Ascend/pull/50)<br>[DeepGEMM #51](https://github.com/deepseek-ai/DeepGEMM-Ascend/pull/51)<br><sub>草稿</sub> |
| **CANNBot-DSL DSv4.1 算子** | 协作接入 7 个计算与 metadata API（[kernel #964](https://github.com/sgl-project/sgl-kernel-npu/pull/964)\*、[SGLang #47660](https://github.com/sgl-project/sglang/pull/47660)\*）并统一全部公开 wrapper 与注册键为 `_dsl` | [kernel #1012](https://github.com/sgl-project/sgl-kernel-npu/pull/1012)<br><sub>已合入</sub> |
| **Triton 分配器编译缓存去重** | `alloc_extend` 按 2,048-token 循环块数做编译键：缓存项 **13 → 3**，首次编译+重放 **37.54 → 7.37 s**，消除 EP16 约 2.13 s 编译停顿 | [kernel #1077](https://github.com/sgl-project/sgl-kernel-npu/pull/1077)<br><sub>待合入</sub> |

<a id="eplb-work"></a>
<a id="upstream-work"></a>

## Ascend 上的动态专家负载均衡（EPLB）

在专家并行的 MoE 推理里，动态 EPLB 只有当慢卡上省下的时间超过布局规划、权重搬运与路由切换开销时才真正划算。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/eplb-storage-zh-dark.svg" />
  <img src="assets/eplb-storage-zh.svg" width="100%" alt="把 NZ 与紧致物理存储映射为可写专家字节行，交给迁移器处理，保留 padding、计算图原分配地址与 arch22 MegaMoE 专家视图。" />
</picture>

| 工作流 | 机制与实测效果 | PR 与状态 |
| --- | --- | --- |
| **NZ 物理存储原位迁移与统计隔离** | 可写字节视图搬运完整物理块，保留 FRACTAL_NZ padding、图地址与 FP4 format 50；910C W8A8 PD 吞吐 **+36.93%**（`2,648.89 → 3,627.05 tok/s`，E2E `50.49 → 36.39 s`） | [#47574](https://github.com/sgl-project/sglang/pull/47574)、[#48751](https://github.com/sgl-project/sglang/pull/48751)\*、[#49701](https://github.com/sgl-project/sglang/pull/49701)<br><sub>已合入</sub> |
| **arch22 MegaMoE 与 EPLB 共享权重** | W13/W2 复用单份批式 NZ 物理分配与逐专家 2D 视图，910C EP16 HCCL 迁移时零双份占用、指针全程有效 | [Ascend #1546](https://github.com/Ascend/sglang/pull/1546)<br><sub>已合入</sub> |
| **自适应重平衡间隔控制器** | 滚动窗口 `recommend`/`auto` 策略与 P95 护栏；8 卡 A5 PD 中 `auto` D128 使中位吞吐 **+29.4%**（`217.65 → 281.66 tok/s`，检查 `28.15 → 13.09 ms`） | [#53290](https://github.com/sgl-project/sglang/pull/53290)<br><sub>待合入</sub> |
| **HCCL P2P 异步迁移** | 独立 P2P 组逐层后台准备新权重；EP16 固定布局最慢前向步 **11.48 → 3.79 ms**（单步 P95 `0.61 → 2.71 ms`） | [#50784](https://github.com/sgl-project/sglang/pull/50784)<br><sub>待合入</sub> |
| **按批次选专家副本（LPLB）** | 原位刷新预分配求解缓冲区以兼容图回放（此前长输出 P/D 对照吞吐 `-6.33%`，TPOT `19.07 → 20.87 ms`） | [#50517](https://github.com/sgl-project/sglang/pull/50517)<br><sub>草稿</sub> |

<details>
<summary>Ascend 910C W8A8 PD 实测配置与完整复现数据（+36.93%）</summary>

成对试验使用 `08865d168`：Ascend 910C，P+D 共 16 张物理卡 / 32 芯片，每端 TP16/EP16/DP16，DSpark gamma 5 / verify 6，输入 16,384 / 输出 1,024，并发 128，KV 容量对齐，共同 **[60, 360) s** 窗口。**3,072 / 3,072** 对生成文本逐一相同。

| 指标 | EPLB OFF | EPLB ON | 变化 |
| --- | ---: | ---: | ---: |
| 输出吞吐（token/s） | 2,648.89 | **3,627.05** | **+36.93%** |
| 平均 TTFT（s） | 41.43 | **25.63** | **-38.14%** |
| 平均 TPOT（ms/token） | 8.85 | 10.52 | +18.87% *（实际 batch 增大）* |
| 平均 E2E（s） | 50.49 | **36.39** | **-27.93%** |
| 接受长度（token/verify） | 5.988304 | 5.988304 | 100% 严格接受率 |
| 全程成功 / 失败请求 | 3,072 / 0 | 3,072 / 0 | 3,072/3,072 逐一相同 |

<sub>Draft 统计污染报告：[#48603](https://github.com/sgl-project/sglang/issues/48603) 与原始修复 [#47922](https://github.com/sgl-project/sglang/pull/47922)（已关闭，核心修复合入 [#48751](https://github.com/sgl-project/sglang/pull/48751)）。</sub>

</details>

<a id="projects"></a>

## 项目与技术写作

<table>
  <tr>
    <td width="50%" valign="top">
      <b><a href="https://github.com/AkiYangDev/mini-deepinfer">mini-DeepInfer</a></b><br />
      <sub>14 课可运行教学引擎 · CPU 逐轮演示 &amp; Ascend 910C</sub>
      <p>围绕 DeepInfer 执行设计的可运行教学推理引擎，覆盖调度、连续批处理、分块 prefill、KV 槽位回收与投机解码，并支持 Ascend 910C 上的 Qwen3.5（0.8B / 2B）实机生成。</p>
      <a href="https://github.com/AkiYangDev/mini-deepinfer">查看项目仓库</a>
    </td>
    <td width="50%" valign="top">
      <b><a href="https://akiyangdev.github.io/llm-inference-notes/">LLM Inference Notes</a></b><br />
      <sub>133 篇文章 · 9 个可运行实验 · 34 篇 EPLB 与 DeepInfer 950DT 专题</sub>
      <p>中文技术博客与工程文档库，系统覆盖 GPU/NPU 架构、集合通信、TileLang 与 CANNBot-DSL 算子、SGLang / DeepInfer 源码剖析、投机解码与端到端性能诊断。</p>
      <a href="https://akiyangdev.github.io/llm-inference-notes/">访问博客</a> &nbsp;·&nbsp; <a href="https://akiyangdev.github.io/llm-inference-notes/series/">四阶段阅读地图</a> &nbsp;·&nbsp; <a href="https://akiyangdev.github.io/llm-inference-notes/articles/distributed/eplb-study-guide/">EPLB 专题</a>
    </td>
  </tr>
</table>

<a id="host-and-runtime"></a>
<a id="other-upstream"></a>

## 宿主路径、运行时与完整 PR 归档

长上下文宿主与运行时优化覆盖 A3 异构环长 PD C4 交接（[#47934](https://github.com/sgl-project/sglang/pull/47934) <sub>已合入</sub>）、128K RadixCache 零拷贝查找（`258.7 → 146.4 µs`）、`/generate` 校验（`18.61 → 3.52 ms`，约 5.3×）、128K GSP 重载内存（`648.44 → 5.11 MiB`）与 MoE 图掩码裁剪（`-226 µs`，`320 → 160` 任务）。

<details>
<summary>Ascend 950DT 与 910C 活跃 Prefill / Decode / Verify 清单（randgun/sglang、Ascend/sglang 与 SGLang）</summary>

| 方向 | 工程改动与实测收益 | PR 与状态 |
| --- | --- | --- |
| **950 · Decode C1/C2/SWA/重叠** | `#162` C1 跨层复用（BS64 `-62%`，8 卡 BS32 已验）；`#148` 528B Draft SWA（`+10.59%`，E2E P50 `-38%`）；`#153` verify 元数据侧流前移（掩盖 `381–403 µs`）；`#156` Paged C2 DeepGEMM（BS64 `-59%`）；`#155` Draft FFN 融进 MegaMoE；`#152` TP32 跨机 Engram 分列路由 | [randgun #162](https://github.com/randgun/sglang/pull/162)、[#148](https://github.com/randgun/sglang/pull/148)、[#153](https://github.com/randgun/sglang/pull/153) <sub>待合入</sub><br>[#156](https://github.com/randgun/sglang/pull/156)、[#155](https://github.com/randgun/sglang/pull/155)、[#152](https://github.com/randgun/sglang/pull/152) <sub>草稿</sub> |
| **950 · Prefill 工作区与图优化** | `#80` 按卡 12 核 CPU 绑核（8/8 进程通过）；`#147` Mega-mHC MXFP8 直写前屏障；`#134` mHC 尾图状态保持（`192/192` 逐位一致，16K `+4.94%`）；`#116` Engram FP32 工作区（8K `27.7K` / 32K `27.0K`）；`#105` MXFP4 直排 NZ（`10.17 → 0.96 ms/层`）；`#104` mHC 双槽复用（`42 → 5` 次分配）；`#100`/`#101` MegaMoE 分块双缓冲；`#106` 共享专家独立尺度；`#99` Radix 游标插入（`+3.66%`）；`#108`/`#52`/`#43` 复现与 WAR 审计；`#74`/`#111` CANN 9.3 mHC；`#64`/`#75`/`#110`/`#45`/`#103`/`#132` 元数据与工作区精简 | [randgun #80](https://github.com/randgun/sglang/pull/80) <sub>已合入</sub><br>[#52](https://github.com/randgun/sglang/pull/52)、[#74](https://github.com/randgun/sglang/pull/74) <sub>待合入</sub><br>[#147](https://github.com/randgun/sglang/pull/147)、[#134](https://github.com/randgun/sglang/pull/134)、[#116](https://github.com/randgun/sglang/pull/116)、[#105](https://github.com/randgun/sglang/pull/105)、[#104](https://github.com/randgun/sglang/pull/104)、[#100](https://github.com/randgun/sglang/pull/100)、[#101](https://github.com/randgun/sglang/pull/101)、[#106](https://github.com/randgun/sglang/pull/106)、[#99](https://github.com/randgun/sglang/pull/99)、[#108](https://github.com/randgun/sglang/pull/108)、[#43](https://github.com/randgun/sglang/pull/43)、[#111](https://github.com/randgun/sglang/pull/111)、[#64](https://github.com/randgun/sglang/pull/64)、[#75](https://github.com/randgun/sglang/pull/75)、[#110](https://github.com/randgun/sglang/pull/110)、[#45](https://github.com/randgun/sglang/pull/45)、[#103](https://github.com/randgun/sglang/pull/103)、[#132](https://github.com/randgun/sglang/pull/132) <sub>草稿</sub> |
| **950 与 910C · SGLang / Ascend 发行版** | `#53702` Engram LeftShift；`#53715` DSpark 阶段隔离；`#53837` Engram Triton gate（`389 → 153 µs`，`66 → 2` 任务）；`#53709`/`Ascend #1536` 跳过拷贝（`-70 µs`）；`#53835` 移除冗余 `seqused_cmp_kv`（`114 → 38` 任务）；`Ascend #1548` DeepGEMM Prefill；`Ascend #1547` transpose-BMM `wo_a`（每层 `-18%–24%`）；`Ascend #1538` compact verify；`#53963`/`Ascend #1532` 本卡列 Engram（910C `+5.87%`）；`#53965`/`Ascend #1537`/`#53977` 分页 LI V2（910C `+25.25%`，TPOT `43.85 → 34.14 ms`）；`#49005` 上游对齐 | [#53702](https://github.com/sgl-project/sglang/pull/53702)、[#53715](https://github.com/sgl-project/sglang/pull/53715)、[#53837](https://github.com/sgl-project/sglang/pull/53837)、[#53709](https://github.com/sgl-project/sglang/pull/53709)、[#53835](https://github.com/sgl-project/sglang/pull/53835)、[#53963](https://github.com/sgl-project/sglang/pull/53963)、[Ascend #1532](https://github.com/Ascend/sglang/pull/1532)、[#1536](https://github.com/Ascend/sglang/pull/1536) <sub>待合入</sub><br>[#53965](https://github.com/sgl-project/sglang/pull/53965)、[#53977](https://github.com/sgl-project/sglang/pull/53977)、[#49005](https://github.com/sgl-project/sglang/pull/49005)、[Ascend #1537](https://github.com/Ascend/sglang/pull/1537)、[#1538](https://github.com/Ascend/sglang/pull/1538)、[#1547](https://github.com/Ascend/sglang/pull/1547)、[#1548](https://github.com/Ascend/sglang/pull/1548) <sub>草稿</sub> |

</details>

<details>
<summary>SGLang 宿主热路径、RadixCache、MoE 图与运行时修复（21 个 PR）</summary>

| 分类 | 工程改动 | PR 与状态 |
| --- | --- | --- |
| **RadixCache 与 API 热路径** | `RadixKey.match_at()` 零拷贝 NumPy `argmax()`（`258.7 → 146.4 µs`）、`/generate` 精确 `int` 快路径（`18.61 → 3.52 ms`）、`/detokenize` 复用（`24.54 → 17.40 ms`） | [#53862](https://github.com/sgl-project/sglang/pull/53862)、[#53718](https://github.com/sgl-project/sglang/pull/53718)、[#53757](https://github.com/sgl-project/sglang/pull/53757) <sub>待合入</sub> |
| **纯前缀压测客户端内存复用** | 消除 GSP token/文本、one-batch 与 HiCache 压测逐请求拷贝（GSP 重载 `648.44 → 5.11 MiB`，pickle `61.9 MB → 490 KB`） | [#53726](https://github.com/sgl-project/sglang/pull/53726)、[#53760](https://github.com/sgl-project/sglang/pull/53760)、[#53761](https://github.com/sgl-project/sglang/pull/53761)、[#53762](https://github.com/sgl-project/sglang/pull/53762) <sub>待合入</sub> |
| **MoE ACL Graph 任务裁剪** | 跳过闲置 TopK recorder 掩码（`674 → 448 µs`，`320 → 160` 任务）及无 Waterfill 时 HashTopK 二次掩码（`516.8 → 471.8 µs`） | [#53815](https://github.com/sgl-project/sglang/pull/53815)、[#53838](https://github.com/sgl-project/sglang/pull/53838) <sub>待合入</sub> |
| **Gateway、RoPE、KV、MoE 与量化** | decode 失败取消 prefill（`#49792`）、PD 接管计时（`#47772`）、RoPE 表清理与上下文约束（`#47718`、`#47721` <sub>草稿</sub>）及 metadata/NZ/sparse KV/MLA/SwiGLU/TopK/AWQ/GPTQ 修复 | [#49792](https://github.com/sgl-project/sglang/pull/49792)、[#47772](https://github.com/sgl-project/sglang/pull/47772)、[#47718](https://github.com/sgl-project/sglang/pull/47718)、[#47663](https://github.com/sgl-project/sglang/pull/47663)、[#47659](https://github.com/sgl-project/sglang/pull/47659)、[#47654](https://github.com/sgl-project/sglang/pull/47654)、[#47634](https://github.com/sgl-project/sglang/pull/47634)、[#47656](https://github.com/sgl-project/sglang/pull/47656)、[#47629](https://github.com/sgl-project/sglang/pull/47629)、[#47639](https://github.com/sgl-project/sglang/pull/47639)、[#47637](https://github.com/sgl-project/sglang/pull/47637) <sub>待合入</sub><br>[#47721](https://github.com/sgl-project/sglang/pull/47721) <sub>草稿</sub> |

</details>

<details>
<summary>sgl-kernel-npu 算子修复（9 个待合入 PR）与精选技术文章</summary>

- **sgl-kernel-npu（待合入）：** GDN Softplus 精度（[#933](https://github.com/sgl-project/sgl-kernel-npu/pull/933)）与非连续布局（[#932](https://github.com/sgl-project/sgl-kernel-npu/pull/932)）、稀疏索引器 TopK padding 排除（[#935](https://github.com/sgl-project/sgl-kernel-npu/pull/935)）与缓存键（[#926](https://github.com/sgl-project/sgl-kernel-npu/pull/926)）、FP32 无权重 RMSNorm（[#934](https://github.com/sgl-project/sgl-kernel-npu/pull/934)）、图回放 matmul tiling（[#930](https://github.com/sgl-project/sgl-kernel-npu/pull/930)）、>16 token KV 窗口（[#925](https://github.com/sgl-project/sgl-kernel-npu/pull/925)）、argmax 前置屏蔽 tile（[#924](https://github.com/sgl-project/sgl-kernel-npu/pull/924)）、arch22 压缩器累加顺序（[#922](https://github.com/sgl-project/sgl-kernel-npu/pull/922)）。
- **精选长文：** [DeepInfer 950DT UDMA EPLB](https://akiyangdev.github.io/llm-inference-notes/articles/performance/deepinfer-ascend-950dt-udma-eplb-source-analysis/) · [DeepInfer 34 个 TileLang 算子](https://akiyangdev.github.io/llm-inference-notes/articles/performance/deepinfer-ascend-950dt-tilelang-ops-source-analysis/) · [DeepInfer mHC 与 Engram](https://akiyangdev.github.io/llm-inference-notes/articles/performance/deepinfer-mhc-and-engram-inference-source-analysis/) · [DeepInfer → SGLang 移植](https://akiyangdev.github.io/llm-inference-notes/articles/performance/deepinfer-ascend-950dt-to-sglang-porting-analysis/) · [128K 启动配置](https://akiyangdev.github.io/llm-inference-notes/articles/performance/deepseek-v41-flash-128k-launch-config/) · [128K 解码调优](https://akiyangdev.github.io/llm-inference-notes/articles/performance/deepseek-v41-flash-128k-hot-decode-tuning/) · [Engram E8M0 LeftShift](https://akiyangdev.github.io/llm-inference-notes/articles/performance/engram-e8m0-int64-leftshift-ascend-950/) · [910C 热前缀指南](https://akiyangdev.github.io/llm-inference-notes/articles/performance/deepseek-v41-flash-ascend-910c-hot-prefix-tuning/) · [EPLB GPU 与 NPU 对照](https://akiyangdev.github.io/llm-inference-notes/articles/distributed/sglang-eplb-gpu-npu-implementation/) · [PR #49701 演进](https://akiyangdev.github.io/llm-inference-notes/articles/performance/eplb-pr49701-commit-evolution/) · [动态间隔调优设计](https://akiyangdev.github.io/llm-inference-notes/articles/performance/ascend-dynamic-eplb-interval-tuning-design/) · [异步 EPLB 前台等待](https://akiyangdev.github.io/llm-inference-notes/articles/performance/async-eplb-foreground-wait/) · [P/D 采样与间隔设计](https://akiyangdev.github.io/llm-inference-notes/articles/performance/eplb-prefill-decode-parameter-design/) · [物理存储迁移实录](https://akiyangdev.github.io/llm-inference-notes/articles/performance/ascend-eplb-physical-storage-migration/)

</details>

<sub>\* 协作或共同作者 PR。</sub>

<br />

<p align="center"><b>欢迎来聊推理、算子，或者一个能复现的 bug 🐋</b></p>
