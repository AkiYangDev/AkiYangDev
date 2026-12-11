<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/hello-zh-dark.svg" />
    <img src="assets/hello-zh.svg" width="100%" alt="Hi, I'm Aki — 大模型推理系统、分布式 MoE 服务架构与底层算子工程。" />
  </picture>
</p>

<p align="center">
  <a href="README.md">English</a> &nbsp;·&nbsp; <b>简体中文</b>
</p>

<p align="center">
  <a href="#user-content-stack-map">全栈版图</a> &nbsp;·&nbsp;
  <a href="#user-content-decode-work">Decode 与 DSpark</a> &nbsp;·&nbsp;
  <a href="#user-content-prefill-work">Prefill 与实测</a> &nbsp;·&nbsp;
  <a href="#user-content-npu-kernels">NPU 算子核</a> &nbsp;·&nbsp;
  <a href="#user-content-eplb-work">动态 EPLB</a> &nbsp;·&nbsp;
  <a href="#user-content-projects">项目与写作</a> &nbsp;·&nbsp;
  <a href="#user-content-host-and-runtime">完整归档</a>
</p>

我是一名**大模型推理系统工程师**，持续贡献于 `sgl-project/sglang`、`Ascend/sglang`、`deepseek-ai/FlashMLA`、`DeepGEMM-Ascend` 与 `sgl-kernel-npu`。工作贯通推理引擎全链路：从长上下文 RadixCache 热路径、PD 分离与 128 卡超节点拓扑选型，到分布式 MoE 动态专家负载均衡（EPLB）、投机解码（DSpark）、全 ACLGraph 回放以及 Ascend C / TileLang / CANNBot-DSL 底层算子与 kernel 优化，近期重点落地在 Ascend NPU 上的 DeepSeek 大规模推理工程。

<a id="at-a-glance"></a>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/metrics-zh-dark.svg" />
    <img src="assets/metrics-zh-light.svg" width="100%" alt="核心实测指标：8 卡 950DT 16K Prefill 28,949 tok/s/NPU、8 卡 950DT 128K Decode 15.74 ms/步（1,834–1,890 tok/s）、QLI TopK 漂移清零 0/4,096、动态 EPLB 输出吞吐 +36.93%。" />
  </picture>
</p>

<a id="stack-map"></a>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/stack-map-zh-dark.svg" />
    <img src="assets/stack-map-zh-light.svg" width="100%" alt="全栈大模型推理工程版图：调度与集群拓扑、执行与计算图融合、分布式 MoE 与通信、底层设备算子核。" />
  </picture>
</p>

<a id="deepseek-v41"></a>

## Prefill、Decode 与超节点性能工程

在 8 卡 Ascend 950DT（CANN 9.3）、4 机 EP32 / 8 机 EP64 集群以及 Ascend 910C 上，面向 DeepInfer 与 vLLM-Ascend 开展逐核 trace 对标与端到端优化；每个性能 PR 均附可复现 A/B 脚本、逐位或逐 token 回归门禁，以及可直接导入 Perfetto / MindStudio 的设备 trace。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/bench-950dt-zh-dark.svg" />
  <img src="assets/bench-950dt-zh-light.svg" width="100%" alt="左：8 卡 950DT 128K Prefill 爬坡至 16K 28,949、32K 28,905 与 4K 尾图 28,544 tok/s/NPU（#138 已合入）；右：Decode 与元数据核加速——C1/C2 准备 13.7 倍、Verify 长度 9.9 倍、Draft WoA 8.6 倍、Engram Gate 7.1 倍、主 KV 融合 4.9 倍。" />
</picture>

<table>
  <tr>
    <td width="33%" valign="top">
      <b><a href="https://github.com/AkiYangDev/sglang/issues/7">Decode 对标 vLLM-Ascend（#7）</a></b><br />
      <sub>4 机 EP32 BS=8 / 64 · 128K 逐核拆解</sub>
      <p>拆解 SGLang 干净稳态单步 <b>14.253 ms</b>（忙率 99.4%，1,421 核）对比 vLLM-Ascend <code>d5b83dd</code>（<code>10.727 ms</code> EP64）：剥离 <code>1.33 ms</code> EP32 权重/模拟差得到 <code>~2.20 ms</code> 纯净差距，定位 <code>~1.7 ms</code> 跨机抖动并排定 P0 融合优先级。</p>
    </td>
    <td width="33%" valign="top">
      <b><a href="https://github.com/AkiYangDev/sglang/issues/8">Prefill 对标 DeepInfer（#8）</a></b><br />
      <sub>8 卡 950DT 128K · 2,519 组 DCMI V2 遥测</sub>
      <p>完整记录 16K Prefill 从 <code>3,205 → 28,949</code>、32K 从 <code>OOM → 28,905 tok/s/NPU</code>（4K 尾图 <code>28,544</code>）的逐核路线，并以 2,519 组 DCMI V2 功率/频率采样实证后十层 MegaMoE 变慢（<code>r = -0.93</code>）源于 ~950 W / 62°C 下的 <code>SW_EDP</code> 电流降频。</p>
    </td>
    <td width="33%" valign="top">
      <b><a href="https://github.com/AkiYangDev/sglang/issues/9">128 卡超节点：EP64 还是 EP128（#9）</a></b><br />
      <sub><code>950DT-PC16 UBL128</code> · 显存、通信与故障域</sub>
      <p>综合 DeepInfer Pareto 曲线、144 GB HBM 预算（EP64 仍有 <code>~90–100 GiB</code> KV 余量）、BS=64 算力上限、Draft AllToAll 小包扇出与 UB 故障域，论证连续半区 <b>2×EP64</b> 优于整机 <b>1×EP128</b>。</p>
    </td>
  </tr>
</table>

<a id="decode-work"></a>

### Decode、DSpark 与全图融合（8 卡 950DT 与 EP32 / EP64）

围绕 40 层 Target + 3 层 DSpark Draft，系统消除图外尾段空泡、逐层 SWA KV 搬运、重复量化/RoPE 下发以及元数据小核风暴。

| 工作流 | 机制与实测收益 | PR 与状态 |
| --- | --- | --- |
| **DSpark 528B SWA 与 Draft 融合核心** | BF16 transpose-BMM `wo_a`（**8.6×**，B=192 `1,943 → 225 µs`）、单核 Triton verify 输入准备（**2.35×**，`81.3 → 34.6 µs`）、5 处 MegaMHC 边界融合、528B FlashMLA SWA（E2E P50 **-38%**，稳态 **+10.59%**）与 Draft FFN 融进 MegaMoE（`-0.15 ms/步`，0 额外 `DynamicMxQuant`）；8 卡 128K 联合稳态 **+14.55%**（`685.3 → 785.0 tok/s/NPU`，单步 `-6.53%`） | [randgun #142](https://github.com/randgun/sglang/pull/142)、[#143](https://github.com/randgun/sglang/pull/143)、[#148](https://github.com/randgun/sglang/pull/148)、[#149](https://github.com/randgun/sglang/pull/149)、[#155](https://github.com/randgun/sglang/pull/155)<br><sub>已合入</sub> |
| **528B Draft KV 写回与静态 Verify 元数据** | 3 层写回共享 RoPE 与直算 SWA 槽（`76.4 → 26.5 µs`，五组组合压至 **16.53 ms / 1,723 tok/s/NPU**，附逐字节开关回归）；单核融合 C1/C2 Verify 压缩行准备（BS8 **13.7×** `57.19 → 4.17 µs`，BS64 **6.1×**，65/65 逐元素一致）、分页跳过冗余索引长度（BS8 **3.8×** `10.90 → 2.86 µs`）、C1 页表直写及 BS128/256 分核并行（**4.0×–12.2×**，77/77 一致） | [randgun #167](https://github.com/randgun/sglang/pull/167)、[#172](https://github.com/randgun/sglang/pull/172)、[sglang1 #4](https://github.com/BourneSun0527/sglang1/pull/4)、[#7](https://github.com/BourneSun0527/sglang1/pull/7)<br><sub>已合入</sub> |
| **Verify 元数据侧流重叠** | 在模型 prelude 前启动独立 NPU 侧流，将 **173 个串行元数据任务**（`380.6–403.3 µs`）与 embedding/RoPE 并行掩盖并跨层复用 Indexer 长度；8 卡 950DT 128K 单步缩短 **-5.88% 至 -6.95%**（`-1.2–1.4 ms/步`，吞吐 `+4.53%–8.04%`，4 机 EP32 侧流 0 stall） | [randgun #153](https://github.com/randgun/sglang/pull/153)<br><sub>已合入</sub> |
| **统一 Decode、DSA 双流与静态 Ring 写回** | 拆分 DSA 投影实现双流 Norm/RoPE 重叠（与 GEMM 重叠 **23/24** 次），融合 Target Sinkhorn/残差加权与 Draft 首层 `HcPre → RmsNorm`（**2.9×**，`82.53 → 28.90 µs`，9/9 Gate→MoE 区间独立 `DynamicMxQuant` 清零），并将 528B 静态 Verify SWA 写回并入原核（每步少 **11** 任务）；8 卡 128K 联合栈达 **15.74 ms/步**（**1,833.90 tok/s/卡**，整机峰值 **15,116.34 tok/s**） | [randgun #156](https://github.com/randgun/sglang/pull/156)、[sglang1 #1](https://github.com/BourneSun0527/sglang1/pull/1)<br><sub>待合入</sub> |
| **TileLang 主 KV（`Norm+RoPE+FP4`）与 Indexer `QW`** | 单核完成 C1/C2 主 KV 写回并严格对齐 CANN 9.3 归约顺序（**4.9×**，`108.1 → 22.2 µs/步`，64/128 旋转宽共 4,114 行逐位一致）；跨步 TileLang 融合 Index-Q RoPE + MXFP4 + 权重缩放（`4.53 µs/次`，212,064 行逐字节一致；8 卡单步 `-3.64%`，吞吐 **+6.53%**） | [randgun #164](https://github.com/randgun/sglang/pull/164)、[#166](https://github.com/randgun/sglang/pull/166)<br><sub>待合入</sub> |
| **持久 SWA Ring、Engram Gate 与跨层复用** | Target 图直读持久 SWA ring 省去 **160 次/步 KV 搬运**（40 层 `-587.85 µs`，逐位一致）；统一引擎 Engram 融合 gate 将两层耗时压降 **7.1×**（`216.3 → 30.3 µs`，每层 `34 → 5` 核）；Target int32 索引与 Draft RoPE 跨层复用使单步 `-2.42%`（吞吐 `+4.15%`） | [randgun #165](https://github.com/randgun/sglang/pull/165)、[#171](https://github.com/randgun/sglang/pull/171)、[#169](https://github.com/randgun/sglang/pull/169)<br><sub>待合入</sub> |
| **DeepGEMM POD/URMA、28-AIC MTE 与 MegaGate 融合** | 接入 POD/URMA Combine（EP32/EP64 V0/V5 桶，384/416 槽）、28-AIC MTE 分核（20/28 AIC）、小批低延迟 `kInterleaveNZ` FP4 MegaMoE 锁定（`sglang1 #2`）、FlashMLA Verify 窗口与 C1/C2 TopK 长度融合（BS64 **9.9×** `17.27 → 1.75 µs`，60/60 一致，`#8`）以及将 round-robin 路由融进 `MegaGate`（simulator `43 → 0`，`460.4 → 227.6 µs`，`#12`） | [sglang1 #2](https://github.com/BourneSun0527/sglang1/pull/2) <sub>待合入</sub><br>[randgun #189](https://github.com/randgun/sglang/pull/189)、[sglang1 #14](https://github.com/BourneSun0527/sglang1/pull/14)、[#8](https://github.com/BourneSun0527/sglang1/pull/8)、[#12](https://github.com/BourneSun0527/sglang1/pull/12) <sub>草稿</sub> |
| **8 机 EP64 拓扑、异常传播与 TP32 Engram** | 参数化 8 机 EP64 离线 Decode 压测拓扑（消除 416/64 专家不可整除），补齐多机原子异常传播与末卡 DP63 profiling 同步，并将固定槽位分列 Engram AllToAll 扩展至多机 TP32 Decode | [randgun #178](https://github.com/randgun/sglang/pull/178)、[#179](https://github.com/randgun/sglang/pull/179) <sub>待合入</sub><br>[#152](https://github.com/randgun/sglang/pull/152) <sub>草稿</sub> |

<a id="prefill-work"></a>

### Prefill 大块爬坡、硬件遥测与 Ascend 发行版落地

| 工作流 | 机制与实测收益 | PR 与状态 |
| --- | --- | --- |
| **16K / 32K Prefill 峰值方案** | 16K MegaMoE 物理分块、末块延迟同步、mHC FP32 复用与 YOCO 尾图推动 8 卡 950DT 16K 从 **`3,205 → 28,949`**（忙率 99.4%）、32K 从 **`OOM → 28,905 tok/s/NPU`**、4K 尾图达 **`28,544`**；配合 2,519 组 DCMI V2 采样实证 `SW_EDP` 降频 | [randgun #138](https://github.com/randgun/sglang/pull/138)、[#128](https://github.com/randgun/sglang/pull/128)<br><sub>已合入</sub> |
| **DeepGEMM MegaMoE 与共享专家融合** | Prefill 融合 DeepGEMM MegaMoE 较 AllGather **+21.8%**；本地 MXFP8 共享专家融合实现 Prefill **+2.84%**、Decode **+6.54–7.87%** 且 80/80 logits 逐位一致 | [randgun #41](https://github.com/randgun/sglang/pull/41)、[#57](https://github.com/randgun/sglang/pull/57)<br><sub>已合入</sub> |
| **Engram 按列 HCCL 交换与绑核** | AllToAll 分片直发将 128K/4K Prefill 提速 **+4.89%**（峰值显存降 `236 MiB`，逐位一致）；按卡 12 核 CPU 绑核稳定 8 卡稳态吞吐 | [randgun #55](https://github.com/randgun/sglang/pull/55)、[#125](https://github.com/randgun/sglang/pull/125)、[#80](https://github.com/randgun/sglang/pull/80)<br><sub>已合入</sub> |
| **Ascend/sglang 发行版落地** | 消除 Engram `LeftShift` 瓶颈推动 8 卡 A5 128K 整机达 **29,553.51 tok/s（+3.70%）**，隔离 DSpark 阶段配置修复 `EZ0024`，并落地 910C 热前缀优化 | [Ascend #1530](https://github.com/Ascend/sglang/pull/1530)、[#1535](https://github.com/Ascend/sglang/pull/1535)、[#1543](https://github.com/Ascend/sglang/pull/1543)<br><sub>已合入</sub> |

<a id="npu-kernels"></a>

## Ascend NPU 算子核与上游算子工程

覆盖 Ascend C、FlashMLA、DeepGEMM-Ascend、CANNBot-DSL 与 Triton 设备算子开发，聚焦数值确定性、硬件感知分块、融合路由/Combine ABI 以及图捕获编译收敛。

| 算子 / 仓库 | 机制与实测收益 | PR 与状态 |
| --- | --- | --- |
| **`deepseek-ai/FlashMLA` FP8 scale 转置** | 在 Ascend 融合稀疏 Decode 中对单波次 64-head 小批并行化 FP8 output-scale 转置；950DT 128K 三层注意力重放 **`21.47 → 20.93 µs/次`** | [FlashMLA #262](https://github.com/deepseek-ai/FlashMLA/pull/262)<br><sub>待合入</sub> |
| **DeepGEMM-Ascend MegaMoE、28-AIC 与 `MegaMHC + MegaGate`** | 可选 `shared_input=(x, sf)` 独立共享尺度 ABI（`#50`）、Prefill Linear2 分批释放（`#51`，混合规模 **-4.14%**，8/8 卡 BF16 逐位一致），及 SGLang Decode 共享专家 Combine、20/28-AIC MTE（6/6 逐位一致）与单发 24-AIC `MegaMHC + MegaGate`（32 行 Verify `18.19 → 16.86 µs`，**-7.3%**，`#37`） | [DeepGEMM #50](https://github.com/deepseek-ai/DeepGEMM-Ascend/pull/50)、[#51](https://github.com/deepseek-ai/DeepGEMM-Ascend/pull/51)<br>[DeepGEMM-pub #37](https://github.com/baimangmang3/DeepGEMM-Ascend-public/pull/37)<br><sub>草稿</sub> |
| **QLI DMA TopK 确定性修复** | 标量读 GM 种子改为单次 32 字节对齐 MTE2 DMA 入 UB，漂移 **995 → 0** 与 **1,058 → 0 行**（延迟仅 +0.3%），打通 **768/768** 首 token 与 **256/256** 全词表 FP32 logits 逐位一致 | [kernel #1146](https://github.com/sgl-project/sgl-kernel-npu/pull/1146)<br><sub>待合入</sub> |
| **大 Tile Greedy Markov 采样** | 将 129,280 词表 greedy DSpark 采样切至 4,096 元素 tile（每行 partial **127 → 32**），ACLGraph 中位耗时 **BS8 `26.65 → 19.86 µs`（-25.5%）**、**BS256 `581.04 → 329.55 µs`（1.76×）**，token ID 精确一致并附 950DT 预编译 wheel | [kernel #1181](https://github.com/sgl-project/sgl-kernel-npu/pull/1181)<br><sub>草稿</sub> |
| **CANNBot-DSL DSv4.1 算子** | 协作接入 7 个计算与 metadata API（[kernel #964](https://github.com/sgl-project/sgl-kernel-npu/pull/964)\*、[SGLang #47660](https://github.com/sgl-project/sglang/pull/47660)\*）并统一全部公开 wrapper 与注册键为 `_dsl` | [kernel #1012](https://github.com/sgl-project/sgl-kernel-npu/pull/1012)<br><sub>已合入</sub> |
| **Triton 分配器编译缓存去重** | `alloc_extend` 按 2,048-token 循环块数做编译键：缓存项 **13 → 3**，首次编译+重放 **37.54 → 7.37 s**，消除 EP16 约 2.13 s 编译停顿 | [kernel #1077](https://github.com/sgl-project/sgl-kernel-npu/pull/1077)<br><sub>待合入</sub> |

<a id="eplb-work"></a>
<a id="upstream-work"></a>

## Ascend 上的动态专家负载均衡（EPLB）

在专家并行的 MoE 推理里，动态 EPLB 只有当慢卡上省下的时间超过布局规划、权重搬运与路由切换开销、同时全程保持 ACLGraph 设备指针有效时才真正划算。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/eplb-storage-zh-dark.svg" />
  <img src="assets/eplb-storage-zh.svg" width="100%" alt="把 NZ 与紧致物理存储映射为可写专家字节行，交给迁移器处理，保留 padding、计算图原分配地址与 arch22 MegaMoE 专家视图。" />
</picture>

| 工作流 | 机制与实测效果 | PR 与状态 |
| --- | --- | --- |
| **NZ 物理存储原位迁移与统计隔离** | 可写字节视图搬运完整物理块，保留 FRACTAL_NZ padding、图地址与 FP4 format 50，并隔离投机 Draft 统计；910C W8A8 PD 吞吐 **+36.93%**（`2,648.89 → 3,627.05 tok/s`，E2E `50.49 → 36.39 s`，3,072/3,072 文本逐一相同） | [#47574](https://github.com/sgl-project/sglang/pull/47574)、[#48751](https://github.com/sgl-project/sglang/pull/48751)\*、[#49701](https://github.com/sgl-project/sglang/pull/49701)<br><sub>已合入</sub> |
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
      <p>围绕 DeepInfer 执行设计的精简可运行教学推理引擎，端到端拆解请求调度、连续批处理、分块 prefill、KV 槽位回收与投机解码，并支持 Ascend 910C 上的 Qwen3.5（0.8B / 2B）实机生成。</p>
      <ul>
        <li>14 节循序渐进 CPU 演示课，每课隔离剖析一个核心调度机制</li>
        <li>配套 Ascend 910C 实机推理后端，支持 Qwen3.5 权重确定性核验</li>
      </ul>
      <a href="https://github.com/AkiYangDev/mini-deepinfer">查看项目仓库</a>
    </td>
    <td width="50%" valign="top">
      <b><a href="https://akiyangdev.github.io/llm-inference-notes/">LLM Inference Notes</a></b><br />
      <sub>133 篇文章 · 9 个可运行实验 · 34 篇 EPLB 与 DeepInfer 950DT 专题</sub>
      <p>中文长文技术博客与工程文档库，系统覆盖 GPU/NPU 架构、集合通信、TileLang 与 CANNBot-DSL 算子、SGLang / DeepInfer 源码剖析、投机解码与端到端性能诊断。</p>
      <ul>
        <li><b>DeepInfer 950DT 源码系列：</b>UDMA EPLB、34 个 TileLang 算子、mHC/Engram 与 SGLang 移植</li>
        <li><b>34 篇 EPLB 系统专题：</b>GPU/NPU 实现对照、物理存储迁移与动态间隔设计</li>
      </ul>
      <a href="https://akiyangdev.github.io/llm-inference-notes/">访问博客</a> &nbsp;·&nbsp; <a href="https://akiyangdev.github.io/llm-inference-notes/series/">四阶段地图</a> &nbsp;·&nbsp; <a href="https://akiyangdev.github.io/llm-inference-notes/articles/distributed/eplb-study-guide/">EPLB 专题</a> &nbsp;·&nbsp; <a href="https://akiyangdev.github.io/llm-inference-notes/articles/performance/deepinfer-ascend-950dt-to-sglang-porting-analysis/">DeepInfer 950DT</a>
    </td>
  </tr>
</table>

<a id="host-and-runtime"></a>
<a id="other-upstream"></a>

## 宿主路径、运行时与完整 PR 归档

除设备端算子外，端到端推理吞吐同样取决于消除 Python 宿主热路径、冗余计算图掩码与长上下文前缀拷贝开销。

| 方向 | 工程改动与实测收益 | PR 与状态 |
| --- | --- | --- |
| **A3 异构环长 PD C4 交接** | 修复 Ascend A3 非对称环长下 Prefill/Decode 的 KV 传输交接 | [#47934](https://github.com/sgl-project/sglang/pull/47934)<br><sub>已合入</sub> |
| **RadixCache 与 API 热路径** | `RadixKey.match_at()` 零拷贝 NumPy `argmax()`（`258.7 → 146.4 µs`）、`/generate` 精确 `int` 校验（`18.61 → 3.52 ms`，约 5.3×）、`/detokenize` 复用（`24.54 → 17.40 ms`） | [#53862](https://github.com/sgl-project/sglang/pull/53862)、[#53718](https://github.com/sgl-project/sglang/pull/53718)、[#53757](https://github.com/sgl-project/sglang/pull/53757)<br><sub>待合入</sub> |
| **MoE 图裁剪与纯前缀压测复用** | 跳过闲置 TopK recorder 掩码（`674 → 448 µs`，`320 → 160` 任务）与重复 HashTopK 掩码（`516.8 → 471.8 µs`）；消除 GSP / HiCache 压测逐请求拷贝（`648.44 → 5.11 MiB`，pickle `61.9 MB → 490 KB`） | [#53815](https://github.com/sgl-project/sglang/pull/53815)、[#53838](https://github.com/sgl-project/sglang/pull/53838)、[#53726](https://github.com/sgl-project/sglang/pull/53726)、[#53760](https://github.com/sgl-project/sglang/pull/53760)、[#53761](https://github.com/sgl-project/sglang/pull/53761)、[#53762](https://github.com/sgl-project/sglang/pull/53762)<br><sub>待合入</sub> |

<details>
<summary>Ascend 950DT 与 910C 工作区、发行版与移植 PR 归档（randgun/sglang、Ascend/sglang 与 SGLang）</summary>

| 方向 | 工程改动与实测收益 | PR 与状态 |
| --- | --- | --- |
| **950 · Prefill 工作区与图优化** | `#52` B060 4K 复现；`#74`/`#111` CANN 9.3 mHC pre-mix；`#147` Mega-mHC MXFP8 直写前屏障；`#134` mHC 尾图状态保持（`192/192` 逐位一致，16K `+4.94%`）；`#116` Engram FP32 工作区（8K `27.7K` / 32K `27.0K`）；`#105` MXFP4 直排 NZ（`10.17 → 0.96 ms/层`）；`#104` mHC 双槽复用（`42 → 5` 次分配）；`#100`/`#101` MegaMoE 分块双缓冲；`#106` 共享专家独立尺度；`#99` Radix 游标插入（`+3.66%`）；`#108`/`#43` 复现工具；`#64`/`#75`/`#110`/`#45`/`#103`/`#132` 元数据与工作区精简 | [randgun #52](https://github.com/randgun/sglang/pull/52)、[#74](https://github.com/randgun/sglang/pull/74) <sub>待合入</sub><br>[#147](https://github.com/randgun/sglang/pull/147)、[#134](https://github.com/randgun/sglang/pull/134)、[#116](https://github.com/randgun/sglang/pull/116)、[#105](https://github.com/randgun/sglang/pull/105)、[#104](https://github.com/randgun/sglang/pull/104)、[#100](https://github.com/randgun/sglang/pull/100)、[#101](https://github.com/randgun/sglang/pull/101)、[#106](https://github.com/randgun/sglang/pull/106)、[#99](https://github.com/randgun/sglang/pull/99)、[#108](https://github.com/randgun/sglang/pull/108)、[#43](https://github.com/randgun/sglang/pull/43)、[#111](https://github.com/randgun/sglang/pull/111)、[#64](https://github.com/randgun/sglang/pull/64)、[#75](https://github.com/randgun/sglang/pull/75)、[#110](https://github.com/randgun/sglang/pull/110)、[#45](https://github.com/randgun/sglang/pull/45)、[#103](https://github.com/randgun/sglang/pull/103)、[#132](https://github.com/randgun/sglang/pull/132) <sub>草稿</sub> |
| **950 与 910C · SGLang / Ascend 发行版** | `#53702` Engram LeftShift；`#53715` DSpark 阶段隔离；`#53837` Engram Triton gate（`389 → 153 µs`，`66 → 2` 任务）；`#53709`/`Ascend #1536` 跳过拷贝（`-70 µs`）；`#53835` 移除冗余 `seqused_cmp_kv`（`114 → 38` 任务）；`Ascend #1548` DeepGEMM Prefill；`Ascend #1547` transpose-BMM `wo_a`（每层 `-18%–24%`）；`Ascend #1538` compact verify；`#53963`/`Ascend #1532` 本卡列 Engram（910C `+5.87%`）；`#53965`/`Ascend #1537`/`#53977` 分页 LI V2（910C `+25.25%`，TPOT `43.85 → 34.14 ms`）；`#49005` 上游对齐 | [#53702](https://github.com/sgl-project/sglang/pull/53702)、[#53715](https://github.com/sgl-project/sglang/pull/53715)、[#53837](https://github.com/sgl-project/sglang/pull/53837)、[#53709](https://github.com/sgl-project/sglang/pull/53709)、[#53835](https://github.com/sgl-project/sglang/pull/53835)、[#53963](https://github.com/sgl-project/sglang/pull/53963)、[Ascend #1532](https://github.com/Ascend/sglang/pull/1532)、[#1536](https://github.com/Ascend/sglang/pull/1536) <sub>待合入</sub><br>[#53965](https://github.com/sgl-project/sglang/pull/53965)、[#53977](https://github.com/sgl-project/sglang/pull/53977)、[#49005](https://github.com/sgl-project/sglang/pull/49005)、[Ascend #1537](https://github.com/Ascend/sglang/pull/1537)、[#1538](https://github.com/Ascend/sglang/pull/1538)、[#1547](https://github.com/Ascend/sglang/pull/1547)、[#1548](https://github.com/Ascend/sglang/pull/1548) <sub>草稿</sub> |

</details>

<details>
<summary>SGLang Gateway、RoPE、KV、MoE 与量化修复（12 个 PR）</summary>

| 分类 | 工程改动 | PR 与状态 |
| --- | --- | --- |
| **Gateway 与 PD 协同** | decode 失败提前取消 prefill（`#49792`）、PD 接管计时（`#47772`） | [#49792](https://github.com/sgl-project/sglang/pull/49792)、[#47772](https://github.com/sgl-project/sglang/pull/47772) <sub>待合入</sub> |
| **RoPE、KV、MoE 与量化** | RoPE 表清理与上下文边界（`#47718`、`#47721` <sub>草稿</sub>），及 metadata、NZ 存储、稀疏 KV、MLA、SwiGLU、TopK、AWQ 与 GPTQ 修复 | [#47718](https://github.com/sgl-project/sglang/pull/47718)、[#47663](https://github.com/sgl-project/sglang/pull/47663)、[#47659](https://github.com/sgl-project/sglang/pull/47659)、[#47654](https://github.com/sgl-project/sglang/pull/47654)、[#47634](https://github.com/sgl-project/sglang/pull/47634)、[#47656](https://github.com/sgl-project/sglang/pull/47656)、[#47629](https://github.com/sgl-project/sglang/pull/47629)、[#47639](https://github.com/sgl-project/sglang/pull/47639)、[#47637](https://github.com/sgl-project/sglang/pull/47637) <sub>待合入</sub><br>[#47721](https://github.com/sgl-project/sglang/pull/47721) <sub>草稿</sub> |

</details>

<details>
<summary>sgl-kernel-npu 算子修复（9 个待合入 PR）与精选技术长文</summary>

- **sgl-kernel-npu（待合入）：** GDN Softplus 精度（[#933](https://github.com/sgl-project/sgl-kernel-npu/pull/933)）与非连续布局（[#932](https://github.com/sgl-project/sgl-kernel-npu/pull/932)）、稀疏索引器 TopK padding 排除（[#935](https://github.com/sgl-project/sgl-kernel-npu/pull/935)）与缓存键（[#926](https://github.com/sgl-project/sgl-kernel-npu/pull/926)）、FP32 无权重 RMSNorm（[#934](https://github.com/sgl-project/sgl-kernel-npu/pull/934)）、图回放 matmul tiling（[#930](https://github.com/sgl-project/sgl-kernel-npu/pull/930)）、>16 token KV 窗口（[#925](https://github.com/sgl-project/sgl-kernel-npu/pull/925)）、argmax 前置屏蔽 tile（[#924](https://github.com/sgl-project/sgl-kernel-npu/pull/924)）、arch22 压缩器累加顺序（[#922](https://github.com/sgl-project/sgl-kernel-npu/pull/922)）。
- **精选长文：** [DeepInfer 950DT UDMA EPLB](https://akiyangdev.github.io/llm-inference-notes/articles/performance/deepinfer-ascend-950dt-udma-eplb-source-analysis/) · [DeepInfer 34 个 TileLang 算子](https://akiyangdev.github.io/llm-inference-notes/articles/performance/deepinfer-ascend-950dt-tilelang-ops-source-analysis/) · [DeepInfer mHC 与 Engram](https://akiyangdev.github.io/llm-inference-notes/articles/performance/deepinfer-mhc-and-engram-inference-source-analysis/) · [DeepInfer → SGLang 移植](https://akiyangdev.github.io/llm-inference-notes/articles/performance/deepinfer-ascend-950dt-to-sglang-porting-analysis/) · [128K 启动配置](https://akiyangdev.github.io/llm-inference-notes/articles/performance/deepseek-v41-flash-128k-launch-config/) · [128K 解码调优](https://akiyangdev.github.io/llm-inference-notes/articles/performance/deepseek-v41-flash-128k-hot-decode-tuning/) · [Engram E8M0 LeftShift](https://akiyangdev.github.io/llm-inference-notes/articles/performance/engram-e8m0-int64-leftshift-ascend-950/) · [910C 热前缀指南](https://akiyangdev.github.io/llm-inference-notes/articles/performance/deepseek-v41-flash-ascend-910c-hot-prefix-tuning/) · [EPLB GPU 与 NPU 对照](https://akiyangdev.github.io/llm-inference-notes/articles/distributed/sglang-eplb-gpu-npu-implementation/) · [PR #49701 演进](https://akiyangdev.github.io/llm-inference-notes/articles/performance/eplb-pr49701-commit-evolution/) · [动态间隔调优设计](https://akiyangdev.github.io/llm-inference-notes/articles/performance/ascend-dynamic-eplb-interval-tuning-design/) · [异步 EPLB 前台等待](https://akiyangdev.github.io/llm-inference-notes/articles/performance/async-eplb-foreground-wait/) · [P/D 采样与间隔设计](https://akiyangdev.github.io/llm-inference-notes/articles/performance/eplb-prefill-decode-parameter-design/) · [物理存储迁移实录](https://akiyangdev.github.io/llm-inference-notes/articles/performance/ascend-eplb-physical-storage-migration/)

</details>

<sub>\* 协作或共同作者 PR。</sub>

<br />

<p align="center"><b>欢迎来聊推理、算子，或者一个能复现的 bug 🐋</b></p>
