<p align="center">
  <img src="assets/hello.svg" width="100%" alt="Hi, I'm Aki! 大模型推理系统、Ascend 算子与实测性能。" />
</p>

<p align="center"><a href="README.md">English</a> · <b>简体中文</b></p>

<p align="center">
  <a href="#user-content-at-a-glance">工作概览</a> &nbsp; · &nbsp;
  <a href="#user-content-eplb-work">EPLB 专题</a> &nbsp; · &nbsp;
  <a href="#user-content-deepseek-v41">DeepSeek-V4.1</a> &nbsp; · &nbsp;
  <a href="#user-content-host-and-runtime">宿主路径与上游 PR</a> &nbsp; · &nbsp;
  <a href="https://github.com/AkiYangDev/mini-deepinfer">🐋 mini-DeepInfer</a> &nbsp; · &nbsp;
  <a href="https://akiyangdev.github.io/llm-inference-notes/">📚 技术笔记</a>
</p>

## 👋 这里是 Aki

<img align="right" src="assets/whale-girl.png" width="92" alt="DeepSeek 鲸鱼娘社区同人立绘" />

**DeepSeek 推理系统与 Ascend NPU 工程**

`SGLang` `sgl-kernel-npu` `DeepSeek` `Ascend 910C` `Ascend 950` `CANNBot-DSL` `Triton`

我在 **Ascend 910C 和 Ascend 950** 上做 DeepSeek 推理，参与 SGLang 和 sgl-kernel-npu。工作覆盖完整服务链路：从 MoE 专家布局、权重迁移和 PD 状态交接，到 NPU 算子与图回放、长上下文 API/压测宿主瓶颈优化，以及端到端性能实测。

<br clear="both" />

<a id="at-a-glance"></a>

### 核心工程主线

| 方向 | 关键上游 PR | 实测结果 / 覆盖范围 |
| --- | --- | --- |
| **Ascend 动态 EPLB** | 已合入 [#47574](https://github.com/sgl-project/sglang/pull/47574)、[#49701](https://github.com/sgl-project/sglang/pull/49701)、[#48751](https://github.com/sgl-project/sglang/pull/48751)\* · 待合入 [#50784](https://github.com/sgl-project/sglang/pull/50784)、[#53290](https://github.com/sgl-project/sglang/pull/53290) · 草稿 [#50517](https://github.com/sgl-project/sglang/pull/50517) | 910C W8A8 PD 输出吞吐 **+36.93%**（`2,648.89 → 3,627.05 tok/s`），E2E `50.49 → 36.39 s`；异步 HCCL 最慢单步 `11.48 → 3.79 ms` |
| **Ascend 950 上的 DeepSeek-V4.1** | 已合入 [#47660](https://github.com/sgl-project/sglang/pull/47660)\*、[kernel #964](https://github.com/sgl-project/sgl-kernel-npu/pull/964)\*、[kernel #1012](https://github.com/sgl-project/sgl-kernel-npu/pull/1012) · 待合入 [#53702](https://github.com/sgl-project/sglang/pull/53702)、[#53709](https://github.com/sgl-project/sglang/pull/53709)、[#53715](https://github.com/sgl-project/sglang/pull/53715) | 接入 7 个 CANNBot-DSL 算子 API；8 卡 A5 128K 热缓存 **29,553.51 tok/s**（`#53702` 贡献 `+3.70%`）；draft metadata 刷新 `-70 µs/次`（`#53709`）；MegaMoE 异构回退通过 8 卡 A5 验证（`#53715`） |
| **API 与压测宿主路径性能** | 待合入 [#53718](https://github.com/sgl-project/sglang/pull/53718)、[#53757](https://github.com/sgl-project/sglang/pull/53757)、[#53726](https://github.com/sgl-project/sglang/pull/53726)、[#53760](https://github.com/sgl-project/sglang/pull/53760)、[#53761](https://github.com/sgl-project/sglang/pull/53761)、[#53762](https://github.com/sgl-project/sglang/pull/53762) | 128K `/generate` 校验 `18.61 → 3.52 ms`（约 5.3×）、`/detokenize` `24.54 → 17.40 ms`；128K 纯前缀客户端重载内存 `648.44 → 5.11 MiB`（缩小约 127×） |
| **PD 分离与运行时** | 已合入 [#47934](https://github.com/sgl-project/sglang/pull/47934) · 待合入 [#47937](https://github.com/sgl-project/sglang/pull/47937)、[#47938](https://github.com/sgl-project/sglang/pull/47938)、[#49792](https://github.com/sgl-project/sglang/pull/49792)、[#47772](https://github.com/sgl-project/sglang/pull/47772) | 修复 A3 异构环长 C4 状态交接；decode 提前失败取消 prefill、PP/AMD 状态与交接计时修复 |
| **NPU 算子、显存与数值精度** | 待合入 [kernel #1077](https://github.com/sgl-project/sgl-kernel-npu/pull/1077) + 25 项 SGLang / 算子定向修复 | Triton 分配器缓存项 `13 → 3`、冷编译+重放 `37.54 → 7.37 s`；覆盖显存边界、Softplus/RMSNorm 精度与图回放 tiling 修复 |

<sub>\* 协作合入或采用我原始修复的关联 PR，具体分工见下文。</sub>

<a id="eplb-work"></a>
<a id="upstream-work"></a>

## Ascend 上的专家并行负载均衡（EPLB）

专家并行的 MoE 里，一个 rank 分到了太多 token，其他 rank 也可能跟着等。动态 EPLB 根据近期路由计数决定专家副本放在哪里，只有慢卡上省下的时间能覆盖布局规划、搬权重和切换路由表的成本时，这套机制才真正划算。

**[EPLB 专题入口](https://akiyangdev.github.io/llm-inference-notes/articles/distributed/eplb-study-guide/)** · [GPU 与 NPU 实现对照](https://akiyangdev.github.io/llm-inference-notes/articles/distributed/sglang-eplb-gpu-npu-implementation/) · [沿 PR 看迁移路径的演进](https://akiyangdev.github.io/llm-inference-notes/articles/performance/eplb-pr49701-commit-evolution/) · [异步 EPLB 的前台等待分析](https://akiyangdev.github.io/llm-inference-notes/articles/performance/async-eplb-foreground-wait/)

### 已合入 SGLang

- **接入 Ascend 动态 EPLB。** [#47574](https://github.com/sgl-project/sglang/pull/47574) 加入首版 NPU 支持，补齐发送侧有效路由统计与保地址权重迁移。
- **把 draft forward 从 target 统计里隔开。** 我在 [#48603](https://github.com/sgl-project/sglang/issues/48603) 报告了滚动窗口污染问题并在 [#47922](https://github.com/sgl-project/sglang/pull/47922) 提供原始修复；ch-wan 发起并合入的 [#48751](https://github.com/sgl-project/sglang/pull/48751) 采用了核心修复。
- **原位迁移专家物理存储。** [#49701](https://github.com/sgl-project/sglang/pull/49701) 通过可写字节视图搬运完整物理块，保留 FRACTAL_NZ padding 和计算图引用的内存分配，兼容拓扑下复用 TP/HCCL 通信组，隔离 draft 预热与图捕获对 target 计数的影响，并覆盖 Ascend 950PR 的 FP4 NZ format 50。

### 异步迁移、更新周期与副本选择

- **HCCL P2P 异步迁移 · 待合入。** [#50784](https://github.com/sgl-project/sglang/pull/50784) 用独立 HCCL P2P 组逐层准备新权重，期间前台沿用当前布局，各 rank 就绪后在前向流原位写回权重和路由表。包含 Ascend 910C 迁移与正确性验证；一次 EP16 固定布局对照中，最慢前向步从 **11.48 降至 3.79 ms**，单步 P95 从 **0.61 升至 2.71 ms**。
- **动态重平衡间隔控制 · 待合入。** [#53290](https://github.com/sgl-project/sglang/pull/53290) 基于滚动路由窗口提供 `recommend` 与 `auto` 策略，计入检查和搬运开销以动态选择检查周期。混部场景下 prefill、decode 或混合批次的 P95 退化均可否决试用；PD 分离两端独立调节，匹配的 Ascend 910C DeepSeek-V4-Flash 配置按角色给默认窗口。已完成 CPU 和 Gloo 验证，Ascend 端到端性能仍待测。
- **按批次选专家副本（LPLB）· 草稿。** [#50517](https://github.com/sgl-project/sglang/pull/50517) 按当前 batch 需求在已有副本间分流并保留逻辑 top-k 选择，EPLB 更新后原位刷新预分配求解缓冲区以兼容图回放。此前一组同条件长输出 P/D 对照中，吞吐下降 **6.33%**，平均 TPOT 从 **19.07 升至 20.87 ms**。

[Prefill 和 decode 的采样窗口、更新间隔怎么选](https://akiyangdev.github.io/llm-inference-notes/articles/performance/eplb-prefill-decode-parameter-design/)

### 动态 EPLB 的服务实测

<picture>
  <source media="(max-width: 600px)" srcset="assets/eplb-storage-mobile.svg" />
  <img src="assets/eplb-storage.svg" width="100%" alt="把 NZ 与 packed 存储映射为可写专家字节行，交给迁移器处理，保留 padding 和模型原分配。" />
</picture>

**EPLB OFF → ON 实测：** 在公开的 DeepSeek-V4-Flash W8A8 PD 长文复制负载中，输出吞吐 **2,648.89 → 3,627.05 token/s（+36.93%）**，平均 E2E **50.49 → 36.39 s**；开启后实际 decode batch 更大，平均 TPOT 同时由 **8.85 升至 10.52 ms/token**。

<details>
<summary>🔬 实验配置、接受计数与延迟</summary>

成对试验使用 `08865d168`：Ascend 910C，P+D 共 16 张物理卡 / 32 个芯片，每端 TP16/EP16/attention-DP16，DSpark gamma 5 / verify 6，输入 16,384、输出 1,024 token，并发 128，关闭 prefix/index cache，两组实际 KV 容量对齐。

吞吐统计共同 **[60, 360) s** 窗口内实际收到的生成 token；延迟统计窗口内发起并成功完成的请求。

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

3,072 对生成文本逐一相同。旧 ND 路径和物理字节迁移的成本有独立对照，见[物理存储迁移实录](https://akiyangdev.github.io/llm-inference-notes/articles/performance/ascend-eplb-physical-storage-migration/)。

</details>

<a id="deepseek-v41"></a>

## DeepSeek-V4.1 在 Ascend 950 上的接入与优化

### 已合入的后端与 CANNBot-DSL 算子

- **SGLang 后端。** [#47660](https://github.com/sgl-project/sglang/pull/47660) 在 Ascend A5 上接入低压缩比 KV、两级索引、混合量化稀疏注意力、图回放和 DSpark。我参与了迁移后算子 API 的对接和 metadata 校验；相关上游对齐见[草稿 #49005](https://github.com/sgl-project/sglang/pull/49005)。
- **NPU CANNBot-DSL 算子。** 与 ClownBin 在 [sgl-kernel-npu #964](https://github.com/sgl-project/sgl-kernel-npu/pull/964) 合作接入七个 CANNBot-DSL 计算与 metadata API（覆盖分发契约、PyTorch 参考实现与测试及 K 尾块存储修正）。我发起并合入的 [#1012](https://github.com/sgl-project/sgl-kernel-npu/pull/1012) 将七个公开 wrapper、registry、测试和文档统一为显式 `_dsl` 命名。

### 推理优化与图捕获修复

- **消除 Engram E8M0 scale 解码中的 `int64 LeftShift` · 待合入。** [#53702](https://github.com/sgl-project/sglang/pull/53702) 将 `(exps << 23)` 改为 `exponent * (1 << 23)`（256 个字节取值逐比特一致），消除 8 卡 Ascend 950DT 上单次 target-verify 重放中位耗时 **4.58 ms** 的 `int64 LeftShift` 算子（单卡辅助函数在 `(3,840, 24, 8)` 上由 **2.415 降至 0.055 ms**，在 `(25,728, 24, 8)` 上由 **58.716 降至 0.059 ms**），直接带来下方 128K 热缓存 **+3.70%** 的全程吞吐提升。[分析实录](https://akiyangdev.github.io/llm-inference-notes/articles/performance/engram-e8m0-int64-leftshift-ascend-950/)
- **DSpark draft verify 重放跳过无用 CPU 长度拷贝 · 待合入。** [#53709](https://github.com/sgl-project/sglang/pull/53709) 在 Ascend 950 上当注意力后端直接读取设备端序列长度且当前批次无宿主镜像时，跳过 draft verify 每次重放的阻塞式 `seq_lens_cpu_int` 拷贝。单卡 Ascend 950DT 上 draft metadata 刷新在 B=32 由 **109.92 降至 39.19 µs**（**-70.7 µs/次**），B=96 由 **108.61 降至 39.57 µs**（**-69.0 µs/次**）；66/66 项 Ascend DeepSeek-V4 单元测试通过，8 卡 A5 128K 服务实测通过 24/24 精确检索与 53/64 GSM8K（`13,165.17 → 13,347.15 tok/s`，接受长度同时由 `4.11` 变为 `4.29`）。
- **DSpark draft 与 MegaMoE 专家维度不兼容时回退 MC2 · 待合入。** [#53715](https://github.com/sgl-project/sglang/pull/53715) 在 Ascend 950 构造 AscendOps dispatcher 前解析草稿阶段模式：当 draft 专家数或 top-k 与 target 不同（如 128/top-3 对 384/top-6）时，将 `fused_op` 回退到 `alltoallv`（prefill）与 MC2 `low_latency`（decode），避免图捕获触发 `aclnnMegaMoe EZ0024` 报错。当前提交（`416399706cdc`）已在 8 卡 Ascend 950DT 上跑通全部 8 rank 目标与草稿验证图捕获，并在并发 256 下完成 **1,536/1,536** 条 128K 请求（全程 **13,258.43 tok/s**，稳态 **14,263.63 tok/s**，平均 TPOT 14.97 ms）。

### 八张 Ascend A5 卡的 128K 热缓存实测

11 月 28 日，合入 [#53702](https://github.com/sgl-project/sglang/pull/53702) 后在同一负载下复测两轮 DeepSeek-V4.1-Flash，**合并全程输出吞吐达到 29,553.51 tok/s**，较前一版 28,500.16 tok/s 提高 **3.70%**。每轮 6,144 条请求、并发 768（输入 131,072、输出 1,024 token、设备前缀命中 99.90%），12,288 条请求全部成功，平均 **TTFT 3.42 s**、**TPOT 21.50 ms/token**（原 22.53 ms）、**E2E 25.42 s**（原 26.48 s）。

**[128K 启动配置指南](https://akiyangdev.github.io/llm-inference-notes/articles/performance/deepseek-v41-flash-128k-launch-config/)** · [128K 解码调优实录（截至 28,500.16 tok/s）](https://akiyangdev.github.io/llm-inference-notes/articles/performance/deepseek-v41-flash-128k-hot-decode-tuning/) · [Engram E8M0 `int64 LeftShift` 分析](https://akiyangdev.github.io/llm-inference-notes/articles/performance/engram-e8m0-int64-leftshift-ascend-950/)

<details>
<summary>📊 单轮吞吐、稳态与 DSpark 接受计数</summary>

- **单轮全程吞吐：** 分别为 29,033.89 和 30,092.06 tok/s，合并值按两轮生成 token 总数除以合计耗时计算。
- **两轮合并稳态吞吐：** 30,398.04 tok/s，正式场平均接受长度 4.0373 token/verify（混部服务，DSpark gamma 4，验证宽度 5）。
- **实测严格 draft 接受率：** 76.26%（接受 593,055 / 提案 777,688，共 194,422 次 verify），来自独立的 768 请求诊断；正式吞吐场未采到严格接受计数。

</details>

<a id="host-and-runtime"></a>
<a id="other-upstream"></a>

## 宿主路径性能、运行时与算子贡献

- **已合入 · A3 prefill/decode C4 状态交接。** [SGLang #47934](https://github.com/sgl-project/sglang/pull/47934) 通过按行注册和对端局部寻址，修复 P/D 环长不一致（8 行对 16 行）时的 C4 压缩器状态传输失败。
- **待合入 · 长上下文 API 校验与 detokenize 热路径优化。** [#53718](https://github.com/sgl-project/sglang/pull/53718) 为自动生成的 Python `int64` 列表解码器加入精确 `int` 类型快路径（同时保持对布尔值与子类的严格拒绝），在 Linux aarch64 上将 128K `/generate` 请求校验由 **18.608 降至 3.516 ms**（约 5.3×，调度前节省约 15.1 ms）。[#53757](https://github.com/sgl-project/sglang/pull/53757) 去掉 Pydantic 校验后的冗余遍历与列表重建，将 128K `/detokenize` 耗时由 **24.54 降至 17.40 ms**。
- **待合入 · 纯前缀压测与热缓存客户端内存复用。** [#53726](https://github.com/sgl-project/sglang/pull/53726)、[#53760](https://github.com/sgl-project/sglang/pull/53760)、[#53761](https://github.com/sgl-project/sglang/pull/53761) 和 [#53762](https://github.com/sgl-project/sglang/pull/53762) 消除 GSP、one-batch 与 HiCache 压测中逐请求复制 token ID / 文本字符串的开销——128 × 128K GSP 缓存重载私有内存由 **648.44 降至 5.11 MiB**（缓存文件 `61.9 MB → 490 KB`），one-batch 100% 预热列表由 **16.78 MB 降至 262 KB**，HiCache 100% 前缀列表由 **35.84 MB 降至 562 KB**。
- **待合入 · 消除 Ascend Triton 分配器重复编译。** [sgl-kernel-npu #1077](https://github.com/sgl-project/sgl-kernel-npu/pull/1077) 将 `alloc_extend` 的编译键改为 2,048-token 循环块数而非原始 batch 上界。Ascend 910C 上 15 组定长输入测试中，Triton 缓存项由 **13 降至 3**，首次编译+重放时间由 **37.54 降至 7.37 s**，消除了 EP16 重放中约 2.13 s 的全流编译停顿。

<details>
<summary>⚡ API 入口与长上下文压测宿主路径优化（6 个待合入 PR）</summary>

| 方向 | 工程改动与实测收益 | PR | 状态 |
| --- | --- | --- | --- |
| API 契约解码器 | 为生成的 `TokenIds` / `Int64List` / `MatchedTokens` 解码器加入精确 `int` 快路径（Linux aarch64 128K ID `18.608 → 3.516 ms`） | [#53718](https://github.com/sgl-project/sglang/pull/53718) | 待合入 |
| Detokenize 接口 | 复用 Pydantic 已校验的 token ID，省去二次扫描与拷贝（1 × 128K `24.54 → 17.40 ms`；8 × 16K `22.80 → 16.49 ms`） | [#53757](https://github.com/sgl-project/sglang/pull/53757) | 待合入 |
| GSP token ID 数据集 | `question_len=0` 时同组共享前缀列表（128 × 128K 生成 `138.21 → 10.75 MiB`，重载 `648.44 → 5.11 MiB`，pickle `61.9 MB → 490 KB`） | [#53726](https://github.com/sgl-project/sglang/pull/53726) | 待合入 |
| GSP 文本数据集 | 同组复用渲染后的首轮文本与长度（32 × 32K 编码调用 `32 → 1`，pickle `4.09 MB → 129 KB`；512 行采样 `5.59 → 1.10 ms`） | [#53760](https://github.com/sgl-project/sglang/pull/53760) | 待合入 |
| One-batch 客户端 | 在生成批与预热批间共享固定 prompt ID 列表（32 × 32K 100% 预热 `16.78 MB → 262 KB`） | [#53761](https://github.com/sgl-project/sglang/pull/53761) | 待合入 |
| HiCache 热缓存压测 | `--pcts 100` 直接复用共享前缀并在 99% 场景及时释放预热切片（64 × 70K 列表 `64 → 1`，`35.84 MB → 562 KB`） | [#53762](https://github.com/sgl-project/sglang/pull/53762) | 待合入 |

</details>

<details>
<summary>🔀 PD 分离、Gateway 生命周期与压测计时（4 个待合入 PR）</summary>

| 方向 | 工程改动 | PR | 状态 |
| --- | --- | --- | --- |
| PD 状态（NPU） | 保留跨 PP 阶段的空 PD 状态分量 | [#47937](https://github.com/sgl-project/sglang/pull/47937) | 待合入 |
| PD 状态（AMD） | 按请求局部行传输统一 C4 状态 | [#47938](https://github.com/sgl-project/sglang/pull/47938) | 待合入 |
| Gateway 生命周期 | decode 提前失败时取消仍待处理的 prefill | [#49792](https://github.com/sgl-project/sglang/pull/49792) | 待合入 |
| 压测计时 | 记录非流式请求的 PD decode 接管时间 | [#47772](https://github.com/sgl-project/sglang/pull/47772) | 待合入 |

</details>

<details>
<summary>📦 SGLang 显存边界、注意力、MoE 与量化修复（15 个 PR：12 待合入，3 草稿）</summary>

| 方向 | 工程改动 | PR | 状态 |
| --- | --- | --- | --- |
| Decode 显存 | 按请求槽位约束 DeepSeek-V4 SWA 存储 | [#47740](https://github.com/sgl-project/sglang/pull/47740) | 草稿 |
| 上下文显存 | 按服务上下文限制 DeepSeek-V4 RoPE 表大小 | [#47721](https://github.com/sgl-project/sglang/pull/47721) | 草稿 |
| Prefill 显存 | 约束 DeepSeek-V4 prefill query 中间张量 | [#47720](https://github.com/sgl-project/sglang/pull/47720) | 草稿 |
| 显存释放 | 释放 DeepSeek-V4 临时 RoPE 表 | [#47718](https://github.com/sgl-project/sglang/pull/47718) | 待合入 |
| 索引器显存 | 移除未使用的 packed indexer cache 分配 | [#47647](https://github.com/sgl-project/sglang/pull/47647) | 待合入 |
| Metadata 复用 | 复用 DeepSeek-V4 verify 序列长度 | [#47713](https://github.com/sgl-project/sglang/pull/47713) | 待合入 |
| Metadata 复用 | 用带步长的 `arange` 生成压缩位置 | [#47665](https://github.com/sgl-project/sglang/pull/47665) | 待合入 |
| Metadata 复用 | 在 prefill metadata 中复用 CPU query 长度 | [#47663](https://github.com/sgl-project/sglang/pull/47663) | 待合入 |
| MLA / KV 缓存 | 在 CPU 回收时保留 MLA NZ 缓存数据 | [#47659](https://github.com/sgl-project/sglang/pull/47659) | 待合入 |
| Sparse KV | 在物理 host 槽位中保留 sparse-KV 共享前缀 | [#47654](https://github.com/sgl-project/sglang/pull/47654) | 待合入 |
| MLA 注意力 | 在 TP all-gather 后正确切片 MLA latent K | [#47634](https://github.com/sgl-project/sglang/pull/47634) | 待合入 |
| MoE | 为 BF16 与 INT8 专家正确应用 SwiGLU clamp | [#47656](https://github.com/sgl-project/sglang/pull/47656) | 待合入 |
| MoE 路由 | 遵循 simple TopK 的打分方式与路由缩放 | [#47629](https://github.com/sgl-project/sglang/pull/47629) | 待合入 |
| 量化正确性 | 保留 AWQ linear fallback 权重 dtype | [#47639](https://github.com/sgl-project/sglang/pull/47639) | 待合入 |
| 量化正确性 | 修正 GPTQ linear 零点偏移符号 | [#47637](https://github.com/sgl-project/sglang/pull/47637) | 待合入 |

</details>

<details>
<summary>⚙️ sgl-kernel-npu 算子精度、Tiling 与图回放修复（10 个待合入 PR）</summary>

| 方向 | 工程改动 | PR | 状态 |
| --- | --- | --- | --- |
| GDN 精度 | 保留 GDN gating / decode 的 Softplus 精度 | [#933](https://github.com/sgl-project/sgl-kernel-npu/pull/933) | 待合入 |
| GDN 布局 | 规范化非连续的 GDN gating 输入 | [#932](https://github.com/sgl-project/sgl-kernel-npu/pull/932) | 待合入 |
| 稀疏索引器 | 排除非 2 的幂 decode TopK 中的 padding 归约干扰 | [#935](https://github.com/sgl-project/sgl-kernel-npu/pull/935) | 待合入 |
| 索引器缓存 | 为 indexer tiling 缓存键补齐稀疏属性 | [#926](https://github.com/sgl-project/sgl-kernel-npu/pull/926) | 待合入 |
| RMSNorm | 为旧版 add RMSNorm 缓存键加入 dtype | [#936](https://github.com/sgl-project/sgl-kernel-npu/pull/936) | 待合入 |
| RMSNorm | 以 FP32 计算无权重 RMSNorm | [#934](https://github.com/sgl-project/sgl-kernel-npu/pull/934) | 待合入 |
| 图回放 | 保留跨计算图重放的 matmul tiling 配置 | [#930](https://github.com/sgl-project/sgl-kernel-npu/pull/930) | 待合入 |
| KV 缓存 | 处理大于 16 token 的 cache-location 窗口 | [#925](https://github.com/sgl-project/sgl-kernel-npu/pull/925) | 待合入 |
| 采样 | 处理 argmax probability 中前置 tile 全部被屏蔽的情况 | [#924](https://github.com/sgl-project/sgl-kernel-npu/pull/924) | 待合入 |
| 压缩器 | 保持 arch22 compressor 在不同 batch 下的累加顺序 | [#922](https://github.com/sgl-project/sgl-kernel-npu/pull/922) | 待合入 |

</details>

<a id="projects"></a>

## 项目与技术笔记

- **mini-DeepInfer** — 围绕 DeepInfer 执行设计的 14 课可运行教学推理引擎，覆盖调度、连续批处理、分块 prefill、KV 槽位回收和投机解码，支持 CPU 逐轮演示及 Ascend 910C 上的 Qwen3.5（0.8B draft / 2B target）实机生成。[项目仓库](https://github.com/AkiYangDev/mini-deepinfer)
- **LLM Inference Notes** — 我的中文技术博客与工程文档库，覆盖 SGLang 源码、Ascend 部署、EPLB、投机解码与性能诊断，附源码定位和可运行实验。[技术博客](https://akiyangdev.github.io/llm-inference-notes/)

<p align="center"><b>欢迎来聊推理、算子，或者一个能复现的 bug 🐋</b></p>
