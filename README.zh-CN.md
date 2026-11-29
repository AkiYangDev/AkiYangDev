# Aki Yang

[English](README.md)

我在 Ascend 910C 和 Ascend 950 上做 DeepSeek 推理，参与 SGLang 和 sgl-kernel-npu 的开发。我排查过 MoE 专家权重在卡间搬运的开销，也改过 API 入口，让长请求少在 CPU 上等一会儿。

<a id="projects"></a>

- **[大模型推理笔记](https://akiyangdev.github.io/llm-inference-notes/)** · 我的中文技术博客。文章从源码、压测数据和时间线出发，记录一个推理问题是怎么查清楚的。
- **[mini-DeepInfer](https://github.com/AkiYangDev/mini-deepinfer)** · 一个可以动手跑的教学推理引擎。14 课从一条请求讲起，可以先在 CPU 上看调度和 KV 缓存复用，再到 Ascend 910C 上用 Qwen3.5 跑投机解码。

<a id="at-a-glance"></a>

## 代表工作

<a id="eplb-work"></a>
<a id="upstream-work"></a>

### 在 Ascend 910C 上均衡 MoE 专家负载

一个 rank 分到太多 token，其他 rank 就得等。我为 SGLang 接入了 Ascend 动态专家负载均衡（EPLB），也改了专家权重的搬法，让权重迁移后计算图仍能沿用原来的地址。[首版支持](https://github.com/sgl-project/sglang/pull/47574) · [权重原位迁移](https://github.com/sgl-project/sglang/pull/49701)

在 DeepSeek-V4-Flash W8A8、prefill 和 decode 分离部署的长文复制测试中，开启 EPLB 后，输出吞吐提高了 **36.93%**。单条请求的平均耗时从 **50.49 秒降到 36.39 秒**，但平均每个输出 token 的耗时从 **8.85 毫秒升到 10.52 毫秒**。[EPLB 专题](https://akiyangdev.github.io/llm-inference-notes/articles/distributed/eplb-study-guide/)

<details>
<summary>上游改动、权重迁移示意图与实现笔记</summary>

[GPU 与 NPU 实现对照](https://akiyangdev.github.io/llm-inference-notes/articles/distributed/sglang-eplb-gpu-npu-implementation/) · [沿 PR 看迁移路径的演进](https://akiyangdev.github.io/llm-inference-notes/articles/performance/eplb-pr49701-commit-evolution/) · [异步 EPLB 的前台等待分析](https://akiyangdev.github.io/llm-inference-notes/articles/performance/async-eplb-foreground-wait/)

**已合入 SGLang**

- **接入 Ascend 动态 EPLB。** [#47574](https://github.com/sgl-project/sglang/pull/47574) 加入首版 NPU 支持，补齐发送侧有效路由统计与保地址权重迁移。
- **把 draft forward 从 target 统计里隔开。** 我在 [#48603](https://github.com/sgl-project/sglang/issues/48603) 报告了滚动窗口污染问题并在 [#47922](https://github.com/sgl-project/sglang/pull/47922) 提供原始修复；ch-wan 发起并合入的 [#48751](https://github.com/sgl-project/sglang/pull/48751) 采用了核心修复。
- **原位迁移专家物理存储。** [#49701](https://github.com/sgl-project/sglang/pull/49701) 通过可写字节视图搬运完整物理块，保留 FRACTAL_NZ padding 和计算图引用的内存分配，兼容拓扑下复用 TP/HCCL 通信组，隔离 draft 预热与图捕获对 target 计数的影响，并覆盖 Ascend 950PR 的 FP4 NZ format 50。

**异步迁移、更新周期与副本选择**

- **HCCL P2P 异步迁移 · 待合入。** [#50784](https://github.com/sgl-project/sglang/pull/50784) 用独立 HCCL P2P 组逐层准备新权重，期间前台沿用当前布局，各 rank 就绪后在前向流原位写回权重和路由表。包含 Ascend 910C 迁移与正确性验证；一次 EP16 固定布局对照中，最慢前向步从 **11.48 降至 3.79 ms**，单步 P95 从 **0.61 升至 2.71 ms**。
- **动态重平衡间隔控制 · 待合入。** [#53290](https://github.com/sgl-project/sglang/pull/53290) 基于滚动路由窗口提供 `recommend` 与 `auto` 策略，计入检查和搬运开销以动态选择检查周期。混部场景下 prefill、decode 或混合批次的 P95 退化均可否决试用；PD 分离两端独立调节，匹配的 Ascend 910C DeepSeek-V4-Flash 配置按角色给默认窗口。已完成 CPU 和 Gloo 验证，Ascend 端到端性能仍待测。
- **按批次选专家副本（LPLB）· 草稿。** [#50517](https://github.com/sgl-project/sglang/pull/50517) 按当前 batch 需求在已有副本间分流并保留逻辑 top-k 选择，EPLB 更新后原位刷新预分配求解缓冲区以兼容图回放。此前一组同条件长输出 P/D 对照中，吞吐下降 **6.33%**，平均 TPOT 从 **19.07 升至 20.87 ms**。

[Prefill 和 decode 的采样窗口、更新间隔怎么选](https://akiyangdev.github.io/llm-inference-notes/articles/performance/eplb-prefill-decode-parameter-design/)

<picture>
  <source media="(max-width: 600px)" srcset="assets/eplb-storage-mobile.svg" />
  <img src="assets/eplb-storage.svg" width="100%" alt="把 NZ 与 packed 存储映射为可写专家字节行，交给迁移器处理，保留 padding 和模型原分配。" />
</picture>

</details>

<details>
<summary>实验配置、接受率与延迟明细</summary>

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

### 在 Ascend 950 上运行 DeepSeek-V4.1

我和 ClownBin 一起做了七个 CANNBot-DSL 算子接口，并参与了 SGLang 后端对接。后来查 DSpark 的性能时，在八张 Ascend 950DT 的时间线上发现，Engram 解码缩放因子用到的左移算子，每次验证图回放累计占用 **4.58 毫秒设备时间**（各 rank 的中位数）。[算子接入](https://github.com/sgl-project/sgl-kernel-npu/pull/964) · [时间线与修复过程](https://akiyangdev.github.io/llm-inference-notes/articles/performance/engram-e8m0-int64-leftshift-ascend-950/)

换成逐比特等价的乘法后，在相同的 128K 热缓存负载下复测 DeepSeek-V4.1-Flash。按两轮总输出和总耗时计算，吞吐达到 **29,553.51 token/s**，比改动前的 28,500.16 高 **3.70%**。设备端前缀缓存命中率为 **99.90%**。[SGLang 补丁](https://github.com/sgl-project/sglang/pull/53702)

<details>
<summary>算子接入、协作分工与图回放修复</summary>

**已合入的后端与 CANNBot-DSL 算子**

- **SGLang 后端。** [#47660](https://github.com/sgl-project/sglang/pull/47660) 在 Ascend A5 上接入低压缩比 KV、两级索引、混合量化稀疏注意力、图回放和 DSpark。我参与了迁移后算子 API 的对接和 metadata 校验；相关上游对齐见[草稿 #49005](https://github.com/sgl-project/sglang/pull/49005)。
- **NPU CANNBot-DSL 算子。** 与 ClownBin 在 [sgl-kernel-npu #964](https://github.com/sgl-project/sgl-kernel-npu/pull/964) 合作接入七个 CANNBot-DSL 计算与 metadata API（覆盖分发契约、PyTorch 参考实现与测试及 K 尾块存储修正）。我发起并合入的 [#1012](https://github.com/sgl-project/sgl-kernel-npu/pull/1012) 将七个公开 wrapper、registry、测试和文档统一为显式 `_dsl` 命名。

**推理优化与图捕获修复**

- **消除 Engram E8M0 scale 解码中的 `int64 LeftShift` · 待合入。** [#53702](https://github.com/sgl-project/sglang/pull/53702) 将 `(exps << 23)` 改为 `exponent * (1 << 23)`（256 个字节取值逐比特一致），消除 8 卡 Ascend 950DT 上单次 target-verify 重放中位耗时 **4.58 ms** 的 `int64 LeftShift` 算子（单卡辅助函数在 `(3,840, 24, 8)` 上由 **2.415 降至 0.055 ms**，在 `(25,728, 24, 8)` 上由 **58.716 降至 0.059 ms**），直接带来下方 128K 热缓存 **+3.70%** 的全程吞吐提升。[分析实录](https://akiyangdev.github.io/llm-inference-notes/articles/performance/engram-e8m0-int64-leftshift-ascend-950/)
- **DSpark draft verify 重放跳过无用 CPU 长度拷贝 · 待合入。** [#53709](https://github.com/sgl-project/sglang/pull/53709) 在 Ascend 950 上当注意力后端直接读取设备端序列长度且当前批次无宿主镜像时，跳过 draft verify 每次重放的阻塞式 `seq_lens_cpu_int` 拷贝。单卡 Ascend 950DT 上 draft metadata 刷新在 B=32 由 **109.92 降至 39.19 µs**（**-70.7 µs/次**），B=96 由 **108.61 降至 39.57 µs**（**-69.0 µs/次**）；66/66 项 Ascend DeepSeek-V4 单元测试通过，8 卡 A5 128K 服务实测通过 24/24 精确检索与 53/64 GSM8K（`13,165.17 → 13,347.15 tok/s`，接受长度同时由 `4.11` 变为 `4.29`）。
- **DSpark draft 与 MegaMoE 专家维度不兼容时回退 MC2 · 待合入。** [#53715](https://github.com/sgl-project/sglang/pull/53715) 在 Ascend 950 构造 AscendOps dispatcher 前解析草稿阶段模式：当 draft 专家数或 top-k 与 target 不同（如 128/top-3 对 384/top-6）时，将 `fused_op` 回退到 `alltoallv`（prefill）与 MC2 `low_latency`（decode），避免图捕获触发 `aclnnMegaMoe EZ0024` 报错。当前提交（`416399706cdc`）已在 8 卡 Ascend 950DT 上跑通全部 8 rank 目标与草稿验证图捕获，并在并发 256 下完成 **1,536/1,536** 条 128K 请求（全程 **13,258.43 tok/s**，稳态 **14,263.63 tok/s**，平均 TPOT 14.97 ms）。

</details>

<details>
<summary>128K 服务配置、分轮结果与 DSpark 接受率</summary>

每轮 6,144 条请求，并发 768，每条输入 131,072 token、输出 1,024 token。两轮共 12,288 条请求，全部成功。平均 TTFT 为 3.42 秒，平均 TPOT 从 22.53 降至 21.50 毫秒/token，平均 E2E 从 26.48 降至 25.42 秒。

- **单轮全程吞吐：** 分别为 29,033.89 和 30,092.06 tok/s，合并值按两轮生成 token 总数除以合计耗时计算。
- **两轮合并稳态吞吐：** 30,398.04 tok/s，正式场平均接受长度 4.0373 token/verify（混部服务，DSpark gamma 4，验证宽度 5）。
- **实测严格 draft 接受率：** 76.26%（接受 593,055 / 提案 777,688，共 194,422 次 verify），来自独立的 768 请求诊断；正式吞吐场未采到严格接受计数。

**[128K 启动配置指南](https://akiyangdev.github.io/llm-inference-notes/articles/performance/deepseek-v41-flash-128k-launch-config/)** · [128K 解码调优实录（截至 28,500.16 tok/s）](https://akiyangdev.github.io/llm-inference-notes/articles/performance/deepseek-v41-flash-128k-hot-decode-tuning/)

</details>

<a id="host-and-runtime"></a>
<a id="other-upstream"></a>

### 请求送到 NPU 之前

一条 128K 请求还没进入调度器，光是校验 token ID 就要花上十几毫秒。在 Linux aarch64 上，给 Python 整数加一条快速校验路径后，SGLang 的 `/generate` 入参校验从 **18.61 毫秒降到 3.52 毫秒**。另一个改动去掉了 `/detokenize` 的重复遍历，同样长度的输入，处理耗时从 **24.54 毫秒降到 17.40 毫秒**。[请求校验](https://github.com/sgl-project/sglang/pull/53718) · [反分词处理](https://github.com/sgl-project/sglang/pull/53757)

<details>
<summary>API 与压测客户端内存</summary>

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
<summary>Prefill 与 decode 的状态交接、网关与计时</summary>

- **已合入 · A3 prefill/decode C4 状态交接。** [SGLang #47934](https://github.com/sgl-project/sglang/pull/47934) 通过按行注册和对端局部寻址，修复 P/D 环长不一致（8 行对 16 行）时的 C4 压缩器状态传输失败。

| 方向 | 工程改动 | PR | 状态 |
| --- | --- | --- | --- |
| PD 状态（NPU） | 保留跨 PP 阶段的空 PD 状态分量 | [#47937](https://github.com/sgl-project/sglang/pull/47937) | 待合入 |
| PD 状态（AMD） | 按请求局部行传输统一 C4 状态 | [#47938](https://github.com/sgl-project/sglang/pull/47938) | 待合入 |
| Gateway 生命周期 | decode 提前失败时取消仍待处理的 prefill | [#49792](https://github.com/sgl-project/sglang/pull/49792) | 待合入 |
| 压测计时 | 记录非流式请求的 PD decode 接管时间 | [#47772](https://github.com/sgl-project/sglang/pull/47772) | 待合入 |

</details>

<details>
<summary>SGLang 显存、注意力、MoE 与量化</summary>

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
<summary>NPU 算子精度、编译与计算图回放</summary>

- **待合入 · 消除 Ascend Triton 分配器重复编译。** [sgl-kernel-npu #1077](https://github.com/sgl-project/sgl-kernel-npu/pull/1077) 将 `alloc_extend` 的编译键改为 2,048-token 循环块数而非原始 batch 上界。Ascend 910C 上 15 组定长输入测试中，Triton 缓存项由 **13 降至 3**，首次编译+重放时间由 **37.54 降至 7.37 s**，消除了 EP16 重放中约 2.13 s 的全流编译停顿。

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
