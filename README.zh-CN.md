<p align="center">
  <img src="assets/hello.svg" width="100%" alt="Hi, I'm Aki! 大模型推理系统、Ascend 算子与实测性能。" />
</p>

<p align="center"><a href="README.md">English</a> · <b>简体中文</b></p>

<p align="center">
  <a href="#user-content-eplb-work">EPLB 专题</a> &nbsp; · &nbsp;
  <a href="#user-content-deepseek-v41">DeepSeek-V4.1</a> &nbsp; · &nbsp;
  <a href="https://github.com/AkiYangDev/mini-deepinfer">🐋 mini-DeepInfer</a> &nbsp; · &nbsp;
  <a href="https://akiyangdev.github.io/llm-inference-notes/">📚 技术笔记</a>
</p>

## 👋 这里是 Aki

<img align="right" src="assets/whale-girl.png" width="92" alt="DeepSeek 鲸鱼娘社区同人立绘" />

**DeepSeek 推理系统与 Ascend NPU 工程**

`SGLang` `DeepSeek` `Ascend 910C` `Ascend 950`

我在 **Ascend 910C 和 Ascend 950** 上做 DeepSeek 推理，参与 SGLang 和 sgl-kernel-npu。工作沿着实际服务链路展开，从 MoE 路由与专家布局，到权重迁移、图回放和性能实测。

<br clear="both" />

<a id="eplb-work"></a>
<a id="upstream-work"></a>

## Ascend 上的专家并行负载均衡（EPLB）

专家并行的 MoE 里，一个 rank 分到了太多 token，其他 rank 也可能跟着等。动态 EPLB 根据近期路由计数决定专家副本放在哪里。慢卡上省下的时间，要能覆盖布局规划、搬权重和切换路由表的成本。

**[EPLB 专题入口](https://akiyangdev.github.io/llm-inference-notes/articles/distributed/eplb-study-guide/)** · [GPU 与 NPU 实现对照](https://akiyangdev.github.io/llm-inference-notes/articles/distributed/sglang-eplb-gpu-npu-implementation/) · [沿 PR 看迁移路径的演进](https://akiyangdev.github.io/llm-inference-notes/articles/performance/eplb-pr49701-commit-evolution/)

### 已合入 SGLang

- **接入 Ascend 动态 EPLB。** [#47574](https://github.com/sgl-project/sglang/pull/47574) 加入首版 NPU 支持。
- **把 draft forward 从 target 统计里隔开。** 我在 [#48603](https://github.com/sgl-project/sglang/issues/48603) 报告了滚动窗口问题，并在 [#47922](https://github.com/sgl-project/sglang/pull/47922) 提供原始修复。ch-wan 发起并合入的 [#48751](https://github.com/sgl-project/sglang/pull/48751) 采用了核心修复。
- **原位迁移专家物理存储。** [#49701](https://github.com/sgl-project/sglang/pull/49701) 通过可写字节视图搬运完整物理块，保留 NZ padding 和计算图引用的分配。在兼容拓扑下复用 TP/HCCL 通信组，隔离 draft 预热与捕获对 target 计数的影响，并覆盖 Ascend 950PR 的 FP4 NZ format 50。

### 异步迁移、更新周期与副本选择

- **HCCL 异步迁移 · 待合入。** [#50784](https://github.com/sgl-project/sglang/pull/50784) 用独立 HCCL P2P 组逐层准备新权重，期间前台沿用当前布局。各 rank 都准备好后，前向流原位写回权重和路由表。PR 包含 Ascend 910C 迁移与正确性验证。一次 EP16 固定布局对照里，最慢前向从 11.48 降到 3.79 ms，单步 P95 从 0.61 升到 2.71 ms。
- **自动调重平衡间隔 · 待合入。** [#53290](https://github.com/sgl-project/sglang/pull/53290) 用滚动窗口的路由计数，推荐隔多少次 target forward 检查一次布局。`recommend` 只给建议，`auto` 在可比批次上试用，算上检查和搬运开销。混部时，prefill、decode 或混合批次的 P95 退化都可以否决本次试用。PD 分离时各端独立调节。匹配的 Ascend 910C DeepSeek-V4-Flash PD 配置可按角色选择起始窗口，服务运行中窗口容量固定。这项工作已做 CPU 和 Gloo 验证，Ascend 端到端性能仍待测。
- **按批次选专家副本（LPLB）· 草稿。** [#50517](https://github.com/sgl-project/sglang/pull/50517) 按当前 batch 的需求在已有副本之间分流，保留 top-k 选出的逻辑专家。EPLB 更新后原位刷新预分配的求解缓冲区，供已捕获的图继续使用。此前一组同条件长输出 P/D 对照中，吞吐下降 6.33%，平均 TPOT 从 19.07 升到 20.87 ms。

[Prefill 和 decode 的采样窗口、更新间隔怎么选](https://akiyangdev.github.io/llm-inference-notes/articles/performance/eplb-prefill-decode-parameter-design/)

### 动态 EPLB 的服务实测

<picture>
  <source media="(max-width: 600px)" srcset="assets/eplb-storage-mobile.svg" />
  <img src="assets/eplb-storage.svg" width="100%" alt="把 NZ 与 packed 存储映射为可写专家字节行，交给迁移器处理，保留 padding 和模型原分配。" />
</picture>

**EPLB OFF → ON 实测：** 在公开的 DeepSeek-V4-Flash W8A8 PD 长文复制负载中，输出吞吐 **2,648.89 → 3,627.05 token/s（+36.93%）**，平均 E2E **50.49 → 36.39 s**；平均 TPOT 同时由 **8.85 升至 10.52 ms/token**。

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

3,072 对生成文本逐一相同。开启 EPLB 后，decode 的实际 batch 更大，单请求 TPOT 也随之上升。旧 ND 路径和物理字节迁移的成本有独立对照，见[物理存储迁移实录](https://akiyangdev.github.io/llm-inference-notes/articles/performance/ascend-eplb-physical-storage-migration/)。

</details>

<a id="deepseek-v41"></a>

## DeepSeek-V4.1 在 Ascend 950 上的接入

- **SGLang 后端已合入。** [#47660](https://github.com/sgl-project/sglang/pull/47660) 接入低压缩比 KV、两级索引、混合量化稀疏注意力、图回放和 DSpark。我参与了迁移后算子 API 的对接和 metadata 校验。相关上游适配见[草稿 #49005](https://github.com/sgl-project/sglang/pull/49005)。
- **NPU 算子已合入。** 与 ClownBin 在 [sgl-kernel-npu #964](https://github.com/sgl-project/sgl-kernel-npu/pull/964) 合作接入七个 CANNBot-DSL 计算与 metadata API，覆盖分发契约、PyTorch 参考实现、测试和 K 尾块存储修正。[#1012](https://github.com/sgl-project/sgl-kernel-npu/pull/1012) 将 wrapper、registry、测试和文档统一为显式 `_dsl` 命名。

### 八张 Ascend A5 卡的 128K 热缓存实测

11 月 28 日，DeepSeek-V4.1-Flash 在同一负载下复测两轮，**合并全程输出吞吐 29,553.51 tok/s**，比前一版 28,500.16 tok/s 提高 **3.70%**。每轮 6,144 条请求，并发 768，输入 131,072 token、输出 1,024 token，设备实际前缀命中 99.90%。12,288 条请求全部成功，平均 **TTFT 3.42 s、TPOT 21.50 ms/token、E2E 25.42 s**。

此前的实录记录了 prefill 补批、MegaMoE、静态专家布局、设备侧序列长度，以及怎样复用未命中尾页的专家计算。[128K 解码调优实录（截至 28,500.16 tok/s）](https://akiyangdev.github.io/llm-inference-notes/articles/performance/deepseek-v41-flash-128k-hot-decode-tuning/)

<details>
<summary>单轮吞吐、稳态与 DSpark 接受计数</summary>

- **单轮全程吞吐**分别为 29,033.89 和 30,092.06 tok/s。合并值按两轮生成 token 总数除以合计用时。
- **两轮合并稳态吞吐**为 30,398.04 tok/s，正式场平均接受长度为 4.0373 token/verify。测试采用混部服务，DSpark gamma 为 4，验证宽度为 5。
- **实测严格 draft 接受率**为 76.26%（接受 593,055 / 提案 777,688，共 194,422 次 verify），来自独立的 768 请求诊断。正式吞吐场未采到严格接受计数。

</details>

## 其他上游贡献

- **已合入 · A3 prefill/decode 状态交接。** [SGLang #47934](https://github.com/sgl-project/sglang/pull/47934) 用按行注册和对端局部寻址，修复 P/D 环大小不同时的 C4 状态传输。
- **待合入 · 减少分配器重复编译。** [sgl-kernel-npu #1077](https://github.com/sgl-project/sgl-kernel-npu/pull/1077) 把 Ascend Triton 分配器的编译键改为循环块数，让内核执行形状相同的输入复用已编译内核。

<details>
<summary>精选待合入改动 · 状态传输、显存、精度与计时（9 PRs）</summary>

| 方向 | 工程改动 | PR |
| --- | --- | --- |
| PD 状态 | 保留 PP 阶段的空分量；在 AMD 上按请求局部行传输 C4 | [#47937](https://github.com/sgl-project/sglang/pull/47937) / [#47938](https://github.com/sgl-project/sglang/pull/47938) |
| Gateway 生命周期 | decode 提前失败时取消仍待处理的 prefill | [#49792](https://github.com/sgl-project/sglang/pull/49792) |
| Decode 显存 | 按请求槽位约束 DeepSeek-V4 SWA 存储 | [#47740](https://github.com/sgl-project/sglang/pull/47740) |
| 数值精度 | 保留 GDN gating / decode 的 Softplus 精度 | [kernel #933](https://github.com/sgl-project/sgl-kernel-npu/pull/933) |
| 稀疏注意力 | 排除非 2 的幂 TopK 中的 padding 归约干扰 | [kernel #935](https://github.com/sgl-project/sgl-kernel-npu/pull/935) |
| 量化正确性 | 保留 AWQ fallback 类型，修正 GPTQ 零点偏移 | [#47639](https://github.com/sgl-project/sglang/pull/47639) / [#47637](https://github.com/sgl-project/sglang/pull/47637) |
| 压测计时 | 记录非流式请求的 PD decode 接管时间 | [#47772](https://github.com/sgl-project/sglang/pull/47772) |

</details>

<details>
<summary>📦 更多待合入 SGLang 修复与优化（12 PRs）</summary>

- [#47721 · 按服务上下文限制 DeepSeek-V4 RoPE 表大小](https://github.com/sgl-project/sglang/pull/47721) · Open
- [#47720 · 约束 DeepSeek-V4 prefill query 中间张量](https://github.com/sgl-project/sglang/pull/47720) · Open
- [#47718 · 释放 DeepSeek-V4 临时 RoPE 表](https://github.com/sgl-project/sglang/pull/47718) · Open
- [#47713 · 复用 DeepSeek-V4 verify 序列长度](https://github.com/sgl-project/sglang/pull/47713) · Open
- [#47665 · 用带步长的 arange 生成压缩位置](https://github.com/sgl-project/sglang/pull/47665) · Open
- [#47663 · 在 prefill metadata 中复用 CPU query 长度](https://github.com/sgl-project/sglang/pull/47663) · Open
- [#47659 · 在 CPU 回收时保留 MLA NZ 缓存数据](https://github.com/sgl-project/sglang/pull/47659) · Open
- [#47656 · 为 BF16 与 INT8 专家正确应用 SwiGLU clamp](https://github.com/sgl-project/sglang/pull/47656) · Open
- [#47654 · 在物理 host 槽位中保留 sparse-KV 共享前缀](https://github.com/sgl-project/sglang/pull/47654) · Open
- [#47647 · 移除未使用的 packed indexer cache 分配](https://github.com/sgl-project/sglang/pull/47647) · Open
- [#47634 · 在 TP all-gather 后正确切片 MLA latent K](https://github.com/sgl-project/sglang/pull/47634) · Open
- [#47629 · 遵循 simple TopK 的打分方式与路由缩放](https://github.com/sgl-project/sglang/pull/47629) · Open

</details>

<details>
<summary>📦 更多待合入 NPU 算子修复（8 PRs）</summary>

- [#936 · 为旧版 add RMSNorm 缓存键加入 dtype](https://github.com/sgl-project/sgl-kernel-npu/pull/936) · Open
- [#934 · 以 FP32 计算无权重 RMSNorm](https://github.com/sgl-project/sgl-kernel-npu/pull/934) · Open
- [#932 · 规范化非连续的 GDN gating 输入](https://github.com/sgl-project/sgl-kernel-npu/pull/932) · Open
- [#930 · 保留跨计算图重放的 matmul tiling 配置](https://github.com/sgl-project/sgl-kernel-npu/pull/930) · Open
- [#926 · 为 indexer tiling 缓存键补齐稀疏属性](https://github.com/sgl-project/sgl-kernel-npu/pull/926) · Open
- [#925 · 处理大于 16 token 的 cache-location 窗口](https://github.com/sgl-project/sgl-kernel-npu/pull/925) · Open
- [#924 · 处理 argmax probability 中前置 tile 全部被屏蔽的情况](https://github.com/sgl-project/sgl-kernel-npu/pull/924) · Open
- [#922 · 保持 arch22 compressor 在不同 batch 下的累加顺序](https://github.com/sgl-project/sgl-kernel-npu/pull/922) · Open

</details>

## 项目与技术笔记

- **mini-DeepInfer** 是可运行的教学推理引擎，覆盖调度、组批、KV 槽位回收和投机解码，包含 CPU 示例和 Ascend 910C 上的 Qwen3.5 生成。[项目仓库](https://github.com/AkiYangDev/mini-deepinfer)
- **LLM Inference Notes** 是我的中文技术博客。从路由、张量存储到服务实测，文章附源码位置和可运行算例。[博客](https://akiyangdev.github.io/llm-inference-notes/)

<p align="center">
  <img src="assets/whale-smile.png" width="70" alt="笑得很开心的 Q 版 DeepSeek 鲸鱼娘" /><br />
  <b>欢迎来聊推理、算子，或者一个能复现的 bug 🐋</b><br />
  <sub>DeepSeek 鲸鱼娘 · 社区同人</sub>
</p>
