<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/hello-zh-dark.svg" />
    <img src="assets/hello-zh.svg" width="100%" alt="Hi, I'm Aki — Ascend 910C / 950 上的 DeepSeek 推理、动态 EPLB 与 NPU 算子工程。" />
  </picture>
</p>

<p align="center">
  <a href="README.md">English</a> &nbsp;·&nbsp; <b>简体中文</b>
</p>

<p align="center">
  <a href="#user-content-at-a-glance">工作概览</a> &nbsp;·&nbsp;
  <a href="#user-content-eplb-work">EPLB 专题</a> &nbsp;·&nbsp;
  <a href="#user-content-deepseek-v41">DeepSeek-V4.1</a> &nbsp;·&nbsp;
  <a href="#user-content-host-and-runtime">宿主路径与算子</a> &nbsp;·&nbsp;
  <a href="#user-content-projects">项目与技术笔记</a>
</p>

我在 **Ascend 910C 和 Ascend 950** 上做 DeepSeek 推理系统工程，持续贡献于 SGLang、Ascend/sglang 与 sgl-kernel-npu。工作覆盖完整服务链路：MoE 动态专家布局与原位权重迁移、PD 状态交接、ACL Graph 与 NPU 算子优化，以及基于实测定位的长上下文宿主瓶颈治理。

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/metrics-zh-dark.svg" />
    <img src="assets/metrics-zh-light.svg" width="100%" alt="四项核心实测指标：动态 EPLB 吞吐 +36.93%、8 卡 A5 128K 29,553.51 tok/s、自适应间隔控制器 +29.4%、A3 分页 LI V2 验证 +25.25%。" />
  </picture>
</p>

<a id="at-a-glance"></a>

## 核心工程主线

<table>
  <tr>
    <td width="50%" valign="top">
      <b><a href="#user-content-eplb-work">Ascend 动态 EPLB</a></b><br />
      <sub>MoE 专家布局、物理存储原位迁移与自适应重平衡控制</sub>
      <ul>
        <li>910C W8A8 PD 输出吞吐 <b>+36.93%</b>（<code>2,648.89 → 3,627.05 tok/s</code>）</li>
        <li>8 卡 A5 PD <code>auto</code> D128 中位输出吞吐 <b>+29.4%</b>（<code>217.65 → 281.66</code>）</li>
        <li>异步 HCCL P2P 迁移将最慢前向步从 <code>11.48 → 3.79 ms</code></li>
      </ul>
      <sub>已合入：<a href="https://github.com/sgl-project/sglang/pull/47574">#47574</a>、<a href="https://github.com/sgl-project/sglang/pull/49701">#49701</a>、<a href="https://github.com/sgl-project/sglang/pull/48751">#48751</a>* · 待合入：<a href="https://github.com/sgl-project/sglang/pull/53290">#53290</a>、<a href="https://github.com/sgl-project/sglang/pull/50784">#50784</a> · 草稿：<a href="https://github.com/sgl-project/sglang/pull/50517">#50517</a></sub>
    </td>
    <td width="50%" valign="top">
      <b><a href="#user-content-deepseek-v41">Ascend 950 与 910C 上的 DeepSeek-V4.1</a></b><br />
      <sub>CANNBot-DSL 算子、ACL Graph 图捕获与验证阶段优化</sub>
      <ul>
        <li>8 卡 A5 128K 热缓存全程 <b>29,553.51 tok/s</b>（<code>Ascend #1530</code> 贡献 <b>+3.70%</b>）</li>
        <li>Engram Triton gate 融合将重放从 <code>389.4 → 153.1 µs</code>（<code>66 → 2</code> 任务）</li>
        <li>A3 分页 LI V2 verify 单卡稳态吞吐 <b>+25.25%</b>（TPOT <code>43.85 → 34.14 ms</code>）</li>
      </ul>
      <sub>已合入：<a href="https://github.com/sgl-project/sglang/pull/47660">#47660</a>*、<a href="https://github.com/sgl-project/sgl-kernel-npu/pull/964">kernel #964</a>*、<a href="https://github.com/sgl-project/sgl-kernel-npu/pull/1012">kernel #1012</a>、<a href="https://github.com/Ascend/sglang/pull/1530">Ascend #1530</a> · 11 项活跃 A5/A3 优化</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <b><a href="#user-content-host-and-runtime">RadixCache、API 与压测宿主路径</a></b><br />
      <sub>长上下文 CPU 查表、入口校验与热缓存客户端内存复用</sub>
      <ul>
        <li>128K RadixCache 查找 <code>258.7 → 146.4 µs</code>（<code>match_at</code> <code>176.2 → 73.4 µs</code>）</li>
        <li><code>/generate</code> 校验 <code>18.61 → 3.52 ms</code>（约 5.3×）· <code>/detokenize</code> <code>24.54 → 17.40 ms</code></li>
        <li>128K GSP 纯前缀重载私有内存 <code>648.44 → 5.11 MiB</code>（缩减约 127×）</li>
      </ul>
      <sub>待合入：<a href="https://github.com/sgl-project/sglang/pull/53862">#53862</a>、<a href="https://github.com/sgl-project/sglang/pull/53718">#53718</a>、<a href="https://github.com/sgl-project/sglang/pull/53757">#53757</a>、<a href="https://github.com/sgl-project/sglang/pull/53726">#53726</a>、<a href="https://github.com/sgl-project/sglang/pull/53760">#53760</a>–<a href="https://github.com/sgl-project/sglang/pull/53762">#53762</a></sub>
    </td>
    <td width="50%" valign="top">
      <b><a href="#user-content-host-and-runtime">PD 交接、MoE 图优化与 NPU 算子</a></b><br />
      <sub>异构环长 C4 传输、图任务裁剪、Triton 编译去重与数值精度</sub>
      <ul>
        <li>修复 A3 异构环长 C4 交接（<code>8 行对 16 行</code>，<code>#47934</code>）</li>
        <li>跳过无用 TopK recorder 掩码 <code>-226 µs</code>（<code>320 → 160</code> 任务）· HashTopK <code>-45 µs</code></li>
        <li>Triton <code>alloc_extend</code> 编译缓存 <code>13 → 3</code> 项（<code>37.54 → 7.37 s</code>）</li>
      </ul>
      <sub>已合入：<a href="https://github.com/sgl-project/sglang/pull/47934">#47934</a> · 待合入：<a href="https://github.com/sgl-project/sglang/pull/53815">#53815</a>、<a href="https://github.com/sgl-project/sglang/pull/53838">#53838</a>、<a href="https://github.com/sgl-project/sgl-kernel-npu/pull/1077">kernel #1077</a> + 21 项定向修复</sub>
    </td>
  </tr>
</table>

<sub>\* 协作合入或采用我原始修复的关联 PR，具体分工见下文。</sub>

<a id="eplb-work"></a>
<a id="upstream-work"></a>

## Ascend 上的专家并行负载均衡（EPLB）

在专家并行的 MoE 推理里，单个过载 rank 会拖慢整个集群。动态 EPLB 根据近期路由计数重排专家副本，只有慢卡上省下的时间超过布局规划、权重搬运与路由表切换的综合开销时，这套机制才真正划算。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/eplb-storage-zh-dark.svg" />
  <img src="assets/eplb-storage-zh.svg" width="100%" alt="把 NZ 与紧致物理存储映射为可写专家字节行，交给迁移器处理，保留 padding 与计算图原分配地址。" />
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
| **动态重平衡间隔控制器** | 基于滚动窗口提供 `recommend` / `auto` 策略与 P95 护栏；8 卡 A5 PD 中 `auto` D128 使中位吞吐 **+29.4%**（`217.65 → 281.66 tok/s`，检查 `28.15 → 13.09 ms`） | [#53290](https://github.com/sgl-project/sglang/pull/53290)<br><sub>待合入</sub> |
| **HCCL P2P 异步迁移** | 独立 P2P 组逐层后台准备新权重、前台不中断；EP16 固定布局对照最慢单步 `11.48 → 3.79 ms`（单步 P95 `0.61 → 2.71 ms`） | [#50784](https://github.com/sgl-project/sglang/pull/50784)<br><sub>待合入</sub> |
| **按批次选专家副本（LPLB）** | 按当前 batch 在已有副本间分流并原位刷新图捕获求解缓冲区；此前长输出 P/D 同条件对照吞吐 `-6.33%` | [#50517](https://github.com/sgl-project/sglang/pull/50517)<br><sub>草稿</sub> |

<details>
<summary>#53290、#50784 与 #50517 详细对照实测数据</summary>

- **#53290（动态重平衡间隔控制器）：** 53 项 CPU/Gloo 校验通过。8 卡 Ascend 950DT 上 DeepSeek-V4.1-Flash 混部从固定 `64 → 128` 输出吞吐由 **569.6 升至 661.7 tok/s**（检查总耗时 `75.0 → 35.8 s`）；PD 分离实测（`663050a65`）中 `auto` 自主试用并保留 `D128`，相对固定 `D64` 每步检查开销由 **28.15 降至 13.09 ms**，中位输出吞吐提高 **+29.4%**（**217.65 → 281.66 tok/s**，P95 TTFT `2,743.76 → 1,648.05 ms`，P95 TPOT `32.12 → 31.56 ms`，P95 E2E `+4.9%`）。
- **#50784（HCCL P2P 异步迁移）：** 包含 Ascend 910C 迁移与正确性验证；一次 EP16 固定布局对照中，最慢前向步从 **11.48 降至 3.79 ms**，单步 P95 从 **0.61 升至 2.71 ms**。
- **#50517（LPLB）：** 保留逻辑 top-k 选择并在 EPLB 更新后原位刷新预分配求解缓冲区。此前一组同条件长输出 P/D 对照中，吞吐下降 **6.33%**，平均 TPOT 从 **19.07 升至 20.87 ms**。

</details>

<sub>**延伸阅读：** <a href="https://akiyangdev.github.io/llm-inference-notes/articles/distributed/eplb-study-guide/">EPLB 专题入口（34 篇）</a> · <a href="https://akiyangdev.github.io/llm-inference-notes/articles/distributed/sglang-eplb-gpu-npu-implementation/">GPU 与 NPU 实现对照</a> · <a href="https://akiyangdev.github.io/llm-inference-notes/articles/performance/eplb-pr49701-commit-evolution/">沿 PR #49701 看迁移演进</a> · <a href="https://akiyangdev.github.io/llm-inference-notes/articles/performance/ascend-dynamic-eplb-interval-tuning-design/">动态间隔调优设计</a> · <a href="https://akiyangdev.github.io/llm-inference-notes/articles/performance/async-eplb-foreground-wait/">异步 EPLB 前台等待分析</a> · <a href="https://akiyangdev.github.io/llm-inference-notes/articles/performance/eplb-prefill-decode-parameter-design/">P/D 采样窗口与间隔设计</a></sub>

<a id="deepseek-v41"></a>

## Ascend 950 与 910C 上的 DeepSeek-V4.1

### 8 卡 Ascend A5 128K 热缓存实测

11 月 28 日合入 [#53702](https://github.com/sgl-project/sglang/pull/53702) / [Ascend #1530](https://github.com/Ascend/sglang/pull/1530) 后在同一负载下复测两轮（并发 768，输入 131,072、输出 1,024 token，设备前缀命中 99.90%，**12,288 / 12,288** 请求全部成功）：

| 指标 | 前一版基线 | 合入 `#53702` / `Ascend #1530` | 变化 |
| --- | ---: | ---: | ---: |
| **合并全程输出吞吐**（tok/s） | 28,500.16 | **29,553.51** | **+3.70%** |
| **平均 TPOT**（ms/token） | 22.53 | **21.50** | **-4.57%** |
| **平均 E2E**（s） | 26.48 | **25.42** | **-4.00%** |
| **平均 TTFT**（s） | — | **3.42** | 100% 成功 |

<details>
<summary>单轮吞吐、稳态与 DSpark 接受计数明细</summary>

- **单轮全程吞吐：** 分别为 29,033.89 和 30,092.06 tok/s（每轮 6,144 条请求），合并值按两轮生成 token 总数除以合计耗时计算。
- **两轮合并稳态吞吐：** 30,398.04 tok/s，正式场平均接受长度 4.0373 token/verify（混部服务，DSpark gamma 4，验证宽度 5）。
- **实测严格 draft 接受率：** 76.26%（接受 593,055 / 提案 777,688，共 194,422 次 verify），来自独立的 768 请求诊断；正式吞吐场未采到严格接受计数。

</details>

### Ascend 950（A5）— 后端、CANNBot-DSL 与推理优化

| 方向 | 工程改动与实测收益 | PR 与状态 |
| --- | --- | --- |
| **SGLang A5 后端** | 接入低压缩比 KV、两级索引、混合量化稀疏注意力、图回放与 DSpark；参与算子 API 对接与 metadata 校验（上游对齐见[草稿 #49005](https://github.com/sgl-project/sglang/pull/49005)） | [#47660](https://github.com/sgl-project/sglang/pull/47660)\*<br><sub>已合入</sub> |
| **CANNBot-DSL 算子** | 与 ClownBin 在 [kernel #964](https://github.com/sgl-project/sgl-kernel-npu/pull/964)\* 接入 7 个计算与 metadata API；统一 7 个公开 wrapper、registry、测试与文档为 `_dsl` 命名 | [kernel #1012](https://github.com/sgl-project/sgl-kernel-npu/pull/1012)<br><sub>已合入</sub> |
| **Engram E8M0 scale 解码** | 将 `(exps << 23)` 改为逐比特一致的 `exponent * (1 << 23)`，消除 8 卡 950DT 单次 verify 中位 **4.58 ms** 的 `int64 LeftShift`（单卡辅助函数 `2.415 → 0.055 ms`、`58.716 → 0.059 ms`），贡献 128K **+3.70%** 提升 | [Ascend #1530](https://github.com/Ascend/sglang/pull/1530)<br><sub>已合入</sub><br>[#53702](https://github.com/sgl-project/sglang/pull/53702)<br><sub>待合入</sub> |
| **Engram Triton gate 融合** | 连续 BF16（4 份 HC、隐藏维 4096/5120、≥256 行）复用融合 gate；950DT 重放 `389.42 → 153.12 µs`（320×5120）、`538.24 → 153.50 µs`（480×5120），设备任务 **66 → 2** | [#53837](https://github.com/sgl-project/sglang/pull/53837)<br><sub>待合入</sub> |
| **DSpark MegaMoE 回退** | draft 与 target 专家维度不同时从 `fused_op` 回退 `alltoallv` / MC2 `low_latency`（避免 `EZ0024`）；8 卡 A5 `416399706cdc` 完成 **1,536/1,536** 条 128K 请求（稳态 **14,263.63 tok/s**，TPOT 14.97 ms） | [#53715](https://github.com/sgl-project/sglang/pull/53715)<br>[Ascend #1535](https://github.com/Ascend/sglang/pull/1535)<br><sub>待合入</sub> |
| **跳过 draft verify 长度拷贝** | 无宿主镜像 DSpark verify 重放跳过阻塞式 `seq_lens_cpu_int` 拷贝（B=32 `109.92 → 39.19 µs`，省约 70 µs/次；66/66 单测、24/24 128K 精确检索） | [#53709](https://github.com/sgl-project/sglang/pull/53709)<br>[Ascend #1536](https://github.com/Ascend/sglang/pull/1536)<br><sub>待合入</sub> |
| **移除冗余 `seqused_cmp_kv`** | 移除 950 CANNBot-DSL 压缩注意力中未使用的 `FloorDiv` + `Cast`（38 次调用设备任务 **114 → 38**，单次重放省 `86 µs`，24 组 BF16 逐比特一致） | [#53835](https://github.com/sgl-project/sglang/pull/53835)<br><sub>待合入</sub> |

### Ascend 910C（A3）— Engram 查表与分页验证优化

| 方向 | 工程改动与实测收益 | PR 与状态 |
| --- | --- | --- |
| **仅限本卡所属列的 Engram 查表** | 仅对与本地 TP 分片相交的哈希列（24 列中 1–3 列）做查表反量化；`#1532` 泛化至 TP2/4/8/16、DP、CP 与 ReduceScatter（360 项逐比特校验，当前提交实机复测待补）。早期 910C 原型：`3.742 → 0.316 ms`（2,240 行），8 卡 W4A8 64K 单卡稳态 **+5.87%**（`1,474.66 → 1,561.16 tok/s`，TPOT `22.144 → 20.872 ms`） | [#53963](https://github.com/sgl-project/sglang/pull/53963)<br>[Ascend #1532](https://github.com/Ascend/sglang/pull/1532)<br><sub>待合入</sub> |
| **可选分页 LI V2 候选重打分** | 将因果可见 8-token 候选块打包送入 LightningIndexer V2（`#53965` / `Ascend #1537` 定长 verify；`#53977` eager 短 extend）。8 卡 910C W4A8 64K/1K（`1fc4f5ac4959`）上 `#1537` 单卡稳态吞吐 **+25.25%**、TPOT **43.85 → 34.14 ms**（因截断同分与贪心差异仍在评估，暂保留开关与草稿） | [#53965](https://github.com/sgl-project/sglang/pull/53965)<br>[Ascend #1537](https://github.com/Ascend/sglang/pull/1537)<br>[#53977](https://github.com/sgl-project/sglang/pull/53977)<br><sub>草稿</sub> |

<sub>**延伸阅读：** <a href="https://akiyangdev.github.io/llm-inference-notes/articles/performance/deepseek-v41-flash-128k-launch-config/">128K 启动配置指南</a> · <a href="https://akiyangdev.github.io/llm-inference-notes/articles/performance/deepseek-v41-flash-128k-hot-decode-tuning/">128K 解码调优实录（截至 28,500.16 tok/s）</a> · <a href="https://akiyangdev.github.io/llm-inference-notes/articles/performance/engram-e8m0-int64-leftshift-ascend-950/">Engram E8M0 int64 LeftShift 分析</a> · <a href="https://akiyangdev.github.io/llm-inference-notes/articles/performance/deepseek-v41-flash-ascend-910c-hot-prefix-tuning/">Ascend 910C 热前缀调优指南</a></sub>

<a id="host-and-runtime"></a>
<a id="other-upstream"></a>

## 宿主路径性能、运行时与算子贡献

| 方向 | 工程改动与实测收益 | PR 与状态 |
| --- | --- | --- |
| **A3 PD C4 状态交接** | 按行注册与对端局部寻址，修复 P/D 环长不一致（`8 行对 16 行`）时的 C4 压缩器传输失败 | [#47934](https://github.com/sgl-project/sglang/pull/47934)<br><sub>已合入</sub> |
| **128K RadixCache 与 API 热路径** | 零拷贝 NumPy `argmax()` 将 128K `match_prefix()` 由 `258.68 → 146.40 µs`（`match_at` `176.20 → 73.37 µs`）；`/generate` 校验 `18.608 → 3.516 ms`（约 5.3×）；`/detokenize` `24.54 → 17.40 ms` | [#53862](https://github.com/sgl-project/sglang/pull/53862)、[#53718](https://github.com/sgl-project/sglang/pull/53718)、[#53757](https://github.com/sgl-project/sglang/pull/53757)<br><sub>待合入</sub> |
| **纯前缀压测客户端内存复用** | 消除 GSP、one-batch 与 HiCache 逐请求复制 token ID / 文本的开销；128 × 128K GSP 重载私有内存 **648.44 → 5.11 MiB**（缓存 `61.9 MB → 490 KB`） | [#53726](https://github.com/sgl-project/sglang/pull/53726)、[#53760](https://github.com/sgl-project/sglang/pull/53760)、[#53761](https://github.com/sgl-project/sglang/pull/53761)、[#53762](https://github.com/sgl-project/sglang/pull/53762)<br><sub>待合入</sub> |
| **MoE ACL Graph 无效掩码裁剪** | 未开启统计时跳过 TopK recorder `-1` 掩码（320 行 `674.15 → 448.43 µs`，**320 → 160** 任务；480 行 `757.60 → 528.25 µs`）；消除无 Waterfill 时 HashTopK 二次掩码（`516.8 → 471.8 µs`） | [#53815](https://github.com/sgl-project/sglang/pull/53815)、[#53838](https://github.com/sgl-project/sglang/pull/53838)<br><sub>待合入</sub> |
| **Triton 分配器编译缓存去重** | `alloc_extend` 编译键改为 2,048-token 循环块数；910C 15 组定长输入下缓存项 **13 → 3**，首次编译+重放 **37.54 → 7.37 s**（消除 EP16 约 2.13 s 编译停顿） | [kernel #1077](https://github.com/sgl-project/sgl-kernel-npu/pull/1077)<br><sub>待合入</sub> |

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
      <sub>124 篇文章 · 9 个可运行实验 · 34 篇 EPLB 专题</sub>
      <p>我的中文技术博客与工程文档库，系统覆盖 GPU/NPU 架构、集合通信、算子融合、SGLang 源码剖析、投机解码与端到端性能诊断。</p>
      <a href="https://akiyangdev.github.io/llm-inference-notes/">访问技术博客</a> &nbsp;·&nbsp; <a href="https://akiyangdev.github.io/llm-inference-notes/series/">四阶段阅读地图</a>
    </td>
  </tr>
</table>

<br />

<p align="center"><b>欢迎来聊推理、算子，或者一个能复现的 bug 🐋</b></p>
