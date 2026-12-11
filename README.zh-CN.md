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
  <a href="#user-content-highlights">重点工作</a> &nbsp;·&nbsp;
  <a href="#user-content-eplb-work">动态 EPLB</a> &nbsp;·&nbsp;
  <a href="#user-content-npu-kernels">上游算子核</a> &nbsp;·&nbsp;
  <a href="#user-content-deepseek-v41">Decode 与 Prefill</a> &nbsp;·&nbsp;
  <a href="#user-content-projects">项目与写作</a> &nbsp;·&nbsp;
  <a href="#user-content-host-and-runtime">宿主与归档</a>
</p>

我是一名**大模型推理系统工程师**，平时主要在 `sgl-project/sglang`、`Ascend/sglang`、`deepseek-ai/FlashMLA`、`DeepGEMM-Ascend` 和 `sgl-kernel-npu` 上写代码、查性能。做过的东西从上到下都有：长上下文前缀缓存与请求调度、PD 分离和多机集合通信、分布式 MoE 动态专家负载均衡（EPLB）、投机解码、全计算图回放与多流重叠，一直到底层的 Ascend C / TileLang / CANNBot-DSL 算子。最近一段时间精力主要放在 Ascend NPU 上的 DeepSeek 大规模推理优化。

<a id="at-a-glance"></a>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/metrics-zh-dark.svg" />
    <img src="assets/metrics-zh-light.svg" width="100%" alt="核心实测指标：动态 EPLB 输出吞吐 +36.93%（已合入 #49701）、QLI TopK 漂移清零 0/4,096（kernel #1146）、8 卡 950DT 128K Decode 15.74 ms/步（1,834–1,890 tok/s）、8 卡 950DT 16K Prefill 28,949 tok/s/NPU（已合入 #138）。" />
  </picture>
</p>

<a id="stack-map"></a>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/stack-map-zh-dark.svg" />
    <img src="assets/stack-map-zh-light.svg" width="100%" alt="大模型推理系统工作版图：调度与集群拓扑、执行与计算图融合、分布式 MoE 与通信、底层设备算子核。" />
  </picture>
</p>

<a id="highlights"></a>

## 重点工作

<table>
  <tr>
    <td width="33%" valign="top">
      <b>官方主仓动态 EPLB（+36.93%）</b><br />
      <sub><code>sgl-project/sglang</code> · 已合入</sub>
      <p>用可写字节视图原位迁移 FRACTAL_NZ / FP4 物理专家块，保住 ACLGraph 指针并隔离 Draft 空统计。910C 16 卡 PD 吞吐从 <code>2,648.9</code> 提到 <b>3,627.1 tok/s</b>，3,072/3,072 文本逐一相同（<a href="https://github.com/sgl-project/sglang/pull/47574">#47574</a>、<a href="https://github.com/sgl-project/sglang/pull/49701">#49701</a>、<a href="https://github.com/Ascend/sglang/pull/1546">Ascend #1546</a>）。</p>
    </td>
    <td width="33%" valign="top">
      <b>QLI DMA TopK 确定性修复（0 漂移）</b><br />
      <sub><code>sgl-kernel-npu</code> · Ascend C</sub>
      <p>把标量读 GM 种子改为一次 32 字节对齐 MTE2 DMA 入 UB，并列漂移从 <code>995 → 0</code> 与 <code>1,058 → 0</code>（耗时仅增 ~0.3%），跑通 <b>768/768</b> 首 token 与 <b>256/256</b> FP32 logits 逐位一致（<a href="https://github.com/sgl-project/sgl-kernel-npu/pull/1146">kernel #1146</a>）。</p>
    </td>
    <td width="33%" valign="top">
      <b>FlashMLA 与 DeepGEMM 底层算子</b><br />
      <sub><code>deepseek-ai/FlashMLA</code> · <code>DeepGEMM-Ascend</code></sub>
      <p>在 DeepSeek 上游 <a href="https://github.com/deepseek-ai/FlashMLA/pull/262">FlashMLA #262</a> 并行化小批 FP8 scale 转置（<code>21.47 → 20.93 µs</code>）；在 DeepGEMM 扩展共享专家 ABI、20/28-AIC MTE 与单发 <code>MegaMHC + MegaGate</code>（<b>-7.3%</b>，<a href="https://github.com/deepseek-ai/DeepGEMM-Ascend/pull/50">#50</a>、<a href="https://github.com/baimangmang3/DeepGEMM-Ascend-public/pull/37">#37</a>）。</p>
    </td>
  </tr>
  <tr>
    <td width="33%" valign="top">
      <b>128K Decode 多流重叠与全图执行</b><br />
      <sub>8 卡 950DT 与 EP32 · 10 项已合入</sub>
      <p>侧流掩盖 173 个 Verify 元数据任务（单步 <b>-1.2–1.4 ms</b>，<a href="https://github.com/randgun/sglang/pull/153">#153</a>）、528B Draft SWA 与 MegaMoE 融合（<b>+14.55%</b>，E2E P50 <b>-38%</b>，<a href="https://github.com/randgun/sglang/pull/148">#148</a>、<a href="https://github.com/randgun/sglang/pull/155">#155</a>），配合 DSA 双流与 Draft <code>HcPre</code>（<b>2.9×</b>），联合栈跑到 <b>15.74 ms / 1,834–1,890 tok/s/卡</b>（<a href="https://github.com/randgun/sglang/pull/156">#156</a>、<a href="https://github.com/BourneSun0527/sglang1/pull/1">sglang1 #1</a>）。</p>
    </td>
    <td width="33%" valign="top">
      <b>128K Prefill 峰值与 SW_EDP 定位</b><br />
      <sub>8 卡 950DT · 全部已合入</sub>
      <p>通过 16K MegaMoE 物理分块、延迟同步与 YOCO 尾图，把 16K 从 <code>3,205</code> 拉到 <b>28,949</b>（忙率 99.4%）、32K 从 OOM 拉到 <b>28,905 tok/s/NPU</b>（<a href="https://github.com/randgun/sglang/pull/138">#138</a>），并以 2,519 组 DCMI 读数查实 <code>SW_EDP</code> 电流降频。</p>
    </td>
    <td width="33%" valign="top">
      <b>Decode 核融合与持久 SWA Ring</b><br />
      <sub>TileLang · Triton · ACLGraph</sub>
      <p>单核完成 C1/C2 <code>Norm+RoPE+FP4</code> 主 KV 写回（<b>4.9×</b>，4,114 行逐位一致，<a href="https://github.com/randgun/sglang/pull/164">#164</a>）与 Indexer <code>QW</code> 融合（<b>+6.53%</b>，<a href="https://github.com/randgun/sglang/pull/166">#166</a>）；持久 SWA Ring 直读省 <b>160 次</b>搬运（<a href="https://github.com/randgun/sglang/pull/165">#165</a>），C1/C2 压缩行融合提速 <b>13.7×</b>（<a href="https://github.com/BourneSun0527/sglang1/pull/4">sglang1 #4</a>）。</p>
    </td>
  </tr>
</table>

<a id="eplb-work"></a>
<a id="upstream-work"></a>

## Ascend 上的动态专家负载均衡（EPLB）

在专家并行的 MoE 推理里，动态 EPLB 只有在慢卡省下的时间超过规划、搬运和切换开销时才划算，而且迁移全程不能破坏 ACLGraph 绑定的设备指针。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/eplb-storage-zh-dark.svg" />
  <img src="assets/eplb-storage-zh.svg" width="100%" alt="把 NZ 与紧致物理存储映射为可写专家字节行，交给迁移器处理，保留 padding、计算图原分配地址与 arch22 MegaMoE 专家视图。" />
</picture>

| 工作流 | 做了什么与实测效果 | PR 与状态 |
| --- | --- | --- |
| **NZ 物理存储原位迁移与统计隔离** | 用可写字节视图原位搬运完整物理块，保留 FRACTAL_NZ padding、图地址和 FP4 format 50，并隔离投机 Draft 的空统计。910C W8A8 PD 输出吞吐 **+36.93%**（`2,648.89 → 3,627.05 tok/s`，E2E `50.49 → 36.39 s`，3,072/3,072 文本逐一相同）。 | [#47574](https://github.com/sgl-project/sglang/pull/47574)、[#48751](https://github.com/sgl-project/sglang/pull/48751)\*、[#49701](https://github.com/sgl-project/sglang/pull/49701)<br><sub>已合入</sub> |
| **arch22 MegaMoE 与 EPLB 共享权重** | 让 W13/W2 共用同一份批式 NZ 物理分配和逐专家 2D 视图，910C EP16 HCCL 迁移时既不翻倍占显存，也不会改掉设备指针。 | [Ascend #1546](https://github.com/Ascend/sglang/pull/1546)<br><sub>已合入</sub> |
| **自适应重平衡间隔控制器** | 引入带 P95 护栏的滚动窗口 `recommend`/`auto` 策略；8 卡 A5 PD 上 `auto` D128 把中位吞吐提到 **+29.4%**（`217.65 → 281.66 tok/s`，检查耗时 `28.15 → 13.09 ms`）。 | [#53290](https://github.com/sgl-project/sglang/pull/53290)<br><sub>待合入</sub> |
| **HCCL P2P 异步迁移** | 通过独立 P2P 组逐层在后台准备新权重，EP16 固定布局最慢前向步从 **11.48 降到 3.79 ms**（单步 P95 `0.61 → 2.71 ms`）。 | [#50784](https://github.com/sgl-project/sglang/pull/50784)<br><sub>待合入</sub> |
| **按批次选专家副本（LPLB）** | 原位刷新预分配求解缓冲区以兼容图回放（此前长输出 P/D 对照吞吐 `-6.33%`，TPOT `19.07 → 20.87 ms`）。 | [#50517](https://github.com/sgl-project/sglang/pull/50517)<br><sub>草稿</sub> |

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

<a id="npu-kernels"></a>

## Ascend NPU 算子核与上游算子

算子工作分布在 `sgl-kernel-npu`、`deepseek-ai/FlashMLA`、`DeepGEMM-Ascend` 和 CANNBot-DSL 几个仓库，主要处理四类问题：数值确定性、小批分块并行、融合接口 ABI 扩展，以及图捕获时的编译缓存膨胀。

| 算子 / 仓库 | 做了什么与实测变化 | PR 与状态 |
| --- | --- | --- |
| **QLI DMA TopK 确定性修复** | 把标量读 GM 种子改为一次 32 字节对齐 MTE2 DMA 入 UB，并列漂移从 **995 → 0** 与 **1,058 → 0 行**（耗时仅增 ~0.3%），跑通 **768/768** 首 token 与 **256/256** 全词表 FP32 logits 逐位一致。 | [kernel #1146](https://github.com/sgl-project/sgl-kernel-npu/pull/1146)<br><sub>待合入</sub> |
| **`deepseek-ai/FlashMLA` FP8 scale 转置** | 在 Ascend 融合稀疏 Decode 中，把单波次 64-head 小批的 FP8 output-scale 转置改成并行执行；950DT 128K 三层注意力重放从 **`21.47` 降到 `20.93 µs/次`**。 | [FlashMLA #262](https://github.com/deepseek-ai/FlashMLA/pull/262)<br><sub>待合入</sub> |
| **DeepGEMM-Ascend MegaMoE、28-AIC 与 `MegaMHC + MegaGate`** | 新增可选 `shared_input=(x, sf)` 独立共享尺度接口（`#50`）与 Prefill Linear2 分批释放（`#51`，混合规模 **-4.14%**，8/8 卡 BF16 逐位一致）；另在 Decode 侧补齐共享专家 Combine、20/28-AIC MTE（6/6 逐位一致）及单发 24-AIC `MegaMHC + MegaGate`（32 行 Verify `18.19 → 16.86 µs`，**-7.3%**，`#37`）。 | [DeepGEMM #50](https://github.com/deepseek-ai/DeepGEMM-Ascend/pull/50)、[#51](https://github.com/deepseek-ai/DeepGEMM-Ascend/pull/51)<br>[DeepGEMM-pub #37](https://github.com/baimangmang3/DeepGEMM-Ascend-public/pull/37)<br><sub>草稿</sub> |
| **大 Tile Greedy Markov 采样** | 将 129,280 词表的 greedy DSpark 采样切到 4,096 元素 tile（每行 partial **127 → 32**），ACLGraph 中位耗时 **BS8 `26.65 → 19.86 µs`（-25.5%）**、**BS256 `581.04 → 329.55 µs`（1.76×）**，token ID 精确一致并附 950DT 预编译 wheel。 | [kernel #1181](https://github.com/sgl-project/sgl-kernel-npu/pull/1181)<br><sub>草稿</sub> |
| **Triton 分配器编译缓存去重** | 让 `alloc_extend` 按 2,048-token 循环块数做编译键：缓存项从 **13 降到 3**，首次编译加重放从 **37.54 降到 7.37 s**，消掉 EP16 上约 2.13 s 的编译卡顿。 | [kernel #1077](https://github.com/sgl-project/sgl-kernel-npu/pull/1077)<br><sub>待合入</sub> |
| **CANNBot-DSL DSv4.1 算子** | 协作接入 7 个计算与 metadata API（[kernel #964](https://github.com/sgl-project/sgl-kernel-npu/pull/964)\*、[SGLang #47660](https://github.com/sgl-project/sglang/pull/47660)\*），并把全部公开 wrapper 和注册键统一到 `_dsl` 命名。 | [kernel #1012](https://github.com/sgl-project/sgl-kernel-npu/pull/1012)<br><sub>已合入</sub> |

<a id="deepseek-v41"></a>

## 128K Decode 与 Prefill 性能优化

这部分工作主要跑在 8 卡 Ascend 950DT（CANN 9.3）、4 机 EP32 / 8 机 EP64 集群以及 Ascend 910C 上，按硬件遥测和逐核 trace 逐项抠瓶颈。每个性能 PR 都附带可复现 A/B 脚本、逐位或逐 token 回归门禁，以及可直接导入 Perfetto / MindStudio 的原始 trace。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/bench-950dt-zh-dark.svg" />
  <img src="assets/bench-950dt-zh-light.svg" width="100%" alt="左：8 卡 950DT 128K Prefill 爬坡至 16K 28,949、32K 28,905 与 4K 尾图 28,544 tok/s/NPU（#138 已合入）；右：Decode 与元数据核加速——C1/C2 准备 13.7 倍、Verify 长度 9.9 倍、Draft WoA 8.6 倍、Engram Gate 7.1 倍、主 KV 融合 4.9 倍。" />
</picture>

<a id="decode-work"></a>

### Decode、DSpark 与全图融合（8 卡 950DT 与 EP32 / EP64）

40 层 Target 加 3 层 DSpark Draft 跑在低延迟 Decode 下，大头算子之外真正拖慢步时的往往是图外尾段空泡、逐层 KV 搬运、重复量化和零碎的元数据小核。下表先列已合入的改动，再列进行中的核心融合（压测脚本与模拟路由工具单独放在文末归档）：

| 工作流 | 做了什么与实测变化 | PR 与状态 |
| --- | --- | --- |
| **Verify 元数据侧流重叠** | 在模型 prelude 前起一条独立 NPU 侧流，把 **173 个串行元数据任务**（`380.6–403.3 µs`）藏到 embedding 与 RoPE 后面，并跨层复用 Indexer 长度。8 卡 950DT 128K 单步缩短 **-5.88% 至 -6.95%**（`-1.2–1.4 ms/步`，吞吐 `+4.53%–8.04%`，4 机 EP32 侧流零等待）。 | [randgun #153](https://github.com/randgun/sglang/pull/153)<br><sub>已合入</sub> |
| **DSpark 528B SWA 与 Draft 核心融合** | 把 Draft 的 `wo_a` 改成 BF16 transpose-BMM（B=192 **8.6×**，`1,943 → 225 µs`），单核 Triton 合并 verify 输入准备（**2.35×**，`81.3 → 34.6 µs`），并打通 5 处 MegaMHC 边界、528B FlashMLA SWA（E2E P50 **-38%**，稳态 **+10.59%**）与 Draft FFN 融进 MegaMoE（`-0.15 ms/步`，省去额外 `DynamicMxQuant`）。8 卡 128K 联合稳态吞吐 **+14.55%**（`685.3 → 785.0 tok/s/NPU`，单步 `-6.53%`）。 | [randgun #142](https://github.com/randgun/sglang/pull/142)、[#143](https://github.com/randgun/sglang/pull/143)、[#148](https://github.com/randgun/sglang/pull/148)、[#149](https://github.com/randgun/sglang/pull/149)、[#155](https://github.com/randgun/sglang/pull/155)<br><sub>已合入</sub> |
| **528B Draft 写回与静态 Verify 元数据** | 3 层 Draft 写回共用 RoPE 查表并直算 SWA 槽（`76.4 → 26.5 µs`，五组组合压到 **16.53 ms / 1,723 tok/s/NPU**，带逐字节开关回归）；单核融合 C1/C2 Verify 压缩行准备（BS8 **13.7×** `57.19 → 4.17 µs`，BS64 **6.1×**，65/65 一致），全分页时跳过无用索引长度（BS8 **3.8×** `10.90 → 2.86 µs`），并补上 C1 页表直写与 BS128/256 分核并行（**4.0×–12.2×**，77/77 一致）。 | [randgun #167](https://github.com/randgun/sglang/pull/167)、[#172](https://github.com/randgun/sglang/pull/172)、[sglang1 #4](https://github.com/BourneSun0527/sglang1/pull/4)、[#7](https://github.com/BourneSun0527/sglang1/pull/7)<br><sub>已合入</sub> |
| **Decode 投影拆分、DSA 双流与静态 Ring 写回** | 拆开 DSA 投影让 Norm/RoPE 和 GEMM 双流重叠（实测重叠 **23/24** 次），合并 Target Sinkhorn 与残差加权、打通 Draft 首层 `HcPre → RmsNorm`（**2.9×**，`82.53 → 28.90 µs`，9/9 Gate→MoE 区间独立 `DynamicMxQuant` 清零），再把 528B 静态 Verify 写回并进原核（每步少 **11** 任务）。8 卡 128K 联合栈跑到 **15.74 ms/步**（**1,833.90 tok/s/卡**，整机峰值 **15,116.34 tok/s**）。 | [randgun #156](https://github.com/randgun/sglang/pull/156)、[sglang1 #1](https://github.com/BourneSun0527/sglang1/pull/1)<br><sub>待合入</sub> |
| **TileLang 主 KV（`Norm+RoPE+FP4`）与 Indexer `QW`** | 用单个 TileLang 核完成 C1/C2 主 KV 写回并复现 CANN 9.3 归约顺序（**4.9×**，`108.1 → 22.2 µs/步`，64/128 旋转宽共 4,114 行逐位一致）；另写跨步 TileLang 核把 Index-Q RoPE、MXFP4 量化和权重缩放合在一起（`4.53 µs/次`，212,064 行逐字节一致；8 卡单步 `-3.64%`，吞吐 **+6.53%**）。 | [randgun #164](https://github.com/randgun/sglang/pull/164)、[#166](https://github.com/randgun/sglang/pull/166)<br><sub>待合入</sub> |
| **持久 SWA Ring、Engram Gate 与多机扩展** | Target 图直接读写持久 SWA ring，每步省下 **160 次 KV 搬运**（40 层 `-587.85 µs`，逐位一致）；统一引擎 Engram 融合 gate 两层降 **7.1×**（`216.3 → 30.3 µs`）；跨层复用索引与 RoPE 使单步 `-2.42%`（`+4.15%` 吞吐）。同时延伸到 POD/URMA Combine 与 28-AIC MTE（`#189`/`#14`）、FlashMLA Verify 长度融合（BS64 **9.9×**，`#8`）和 TP32 分列 Engram（`#152`）。 | [randgun #165](https://github.com/randgun/sglang/pull/165)、[#171](https://github.com/randgun/sglang/pull/171)、[#169](https://github.com/randgun/sglang/pull/169)<br><sub>待合入</sub><br>[randgun #189](https://github.com/randgun/sglang/pull/189)、[sglang1 #14](https://github.com/BourneSun0527/sglang1/pull/14)、[#8](https://github.com/BourneSun0527/sglang1/pull/8)、[randgun #152](https://github.com/randgun/sglang/pull/152)<br><sub>草稿</sub> |

<a id="prefill-work"></a>

### Prefill 大块爬坡、硬件遥测与 Ascend 发行版落地

| 工作流 | 做了什么与实测变化 | PR 与状态 |
| --- | --- | --- |
| **16K / 32K Prefill 峰值方案** | 组合 16K MegaMoE 物理分块、末块延迟同步、mHC FP32 工作区复用和 YOCO 尾图，把 8 卡 950DT 的 16K 吞吐从 **`3,205` 拉到 `28,949`**（忙率 99.4%），32K 从 **`OOM` 拉到 `28,905 tok/s/NPU`**，4K 尾图达 **`28,544`**；2,519 组 DCMI V2 采样确认后十层变慢（`r = -0.93`）源于 ~950 W / 62°C 下的 `SW_EDP` 电流降频。 | [randgun #138](https://github.com/randgun/sglang/pull/138)、[#128](https://github.com/randgun/sglang/pull/128)<br><sub>已合入</sub> |
| **DeepGEMM MegaMoE 与共享专家融合** | Prefill 切到融合 DeepGEMM MegaMoE，较 AllGather 提速 **+21.8%**；再把本地 MXFP8 共享专家并入同一次发射，Prefill **+2.84%**、Decode **+6.54–7.87%**，80/80 logits 逐位一致。 | [randgun #41](https://github.com/randgun/sglang/pull/41)、[#57](https://github.com/randgun/sglang/pull/57)<br><sub>已合入</sub> |
| **Engram 按列 HCCL 交换与绑核** | 改为 AllToAll 按分片直发后，128K/4K Prefill 提速 **+4.89%**、峰值显存省 `236 MiB` 且逐位一致；按卡绑 12 个 CPU 核稳住 8 卡稳态抖动。 | [randgun #55](https://github.com/randgun/sglang/pull/55)、[#125](https://github.com/randgun/sglang/pull/125)、[#80](https://github.com/randgun/sglang/pull/80)<br><sub>已合入</sub> |
| **Ascend/sglang 发行版落地** | 消掉 Engram 的 `LeftShift` int64 瓶颈，8 卡 A5 128K 整机吞吐提到 **29,553.51 tok/s（+3.70%）**；隔离 DSpark 阶段配置修掉 `EZ0024` 报错，并合入 910C 热前缀优化。 | [Ascend #1530](https://github.com/Ascend/sglang/pull/1530)、[#1535](https://github.com/Ascend/sglang/pull/1535)、[#1543](https://github.com/Ascend/sglang/pull/1543)<br><sub>已合入</sub> |

> **补充专题：** 关于 `950DT-PC16 UBL128` 128 卡超节点 Decode 选 `2×EP64` 还是 `1×EP128`，从硬件 Pareto 拐点、144 GB HBM 显存预算（EP64 仍有 `~90–100 GiB` KV 余量）、BS=64 算力上限、Draft AllToAll 小包扇出和 UB 故障域五个维度做了完整量化拆解，见 [AkiYangDev/sglang#9](https://github.com/AkiYangDev/sglang/issues/9)。

<a id="projects"></a>

## 项目与技术写作

<table>
  <tr>
    <td width="50%" valign="top">
      <b><a href="https://github.com/AkiYangDev/mini-deepinfer">mini-DeepInfer</a></b><br />
      <sub>14 课可运行教学引擎 · CPU 逐轮演示 &amp; Ascend 910C</sub>
      <p>自己写的一套精简可运行教学推理引擎，顺着 DeepInfer 的执行设计把请求调度、连续批处理、分块 prefill、KV 槽位回收和投机解码一节节拆开，也能在 Ascend 910C 上直接跑 Qwen3.5（0.8B / 2B）。</p>
      <ul>
        <li>14 节 CPU 逐步演示课，每节只讲清一个调度或内存机制</li>
        <li>带 Ascend 910C 实机推理后端，支持 Qwen3.5 权重确定性核验</li>
      </ul>
      <a href="https://github.com/AkiYangDev/mini-deepinfer">查看项目仓库</a>
    </td>
    <td width="50%" valign="top">
      <b><a href="https://akiyangdev.github.io/llm-inference-notes/">LLM Inference Notes</a></b><br />
      <sub>133 篇文章 · 9 个可运行实验 · 34 篇 EPLB 与 DeepInfer 950DT 专题</sub>
      <p>长期维护的中文推理技术博客，主要记 GPU/NPU 硬件机制、集合通信、TileLang 与 CANNBot-DSL 算子、SGLang / DeepInfer 源码拆解、投机解码和线上性能排障。</p>
      <ul>
        <li><b>DeepInfer 950DT 源码系列：</b>UDMA EPLB、34 个 TileLang 算子、mHC/Engram 与 SGLang 移植</li>
        <li><b>34 篇 EPLB 专题：</b>GPU/NPU 实现对照、物理存储迁移与动态间隔调优</li>
      </ul>
      <a href="https://akiyangdev.github.io/llm-inference-notes/">访问博客</a> &nbsp;·&nbsp; <a href="https://akiyangdev.github.io/llm-inference-notes/series/">四阶段地图</a> &nbsp;·&nbsp; <a href="https://akiyangdev.github.io/llm-inference-notes/articles/distributed/eplb-study-guide/">EPLB 专题</a> &nbsp;·&nbsp; <a href="https://akiyangdev.github.io/llm-inference-notes/articles/performance/deepinfer-ascend-950dt-to-sglang-porting-analysis/">DeepInfer 950DT</a>
    </td>
  </tr>
</table>

<a id="host-and-runtime"></a>
<a id="other-upstream"></a>

## 宿主路径、运行时与完整 PR 归档

设备算子压得再紧，Python 宿主热路径、多余的图掩码和长上下文重复拷贝照样会把延迟拖回来。这几块做了专门清理：

| 方向 | 做了什么与实测变化 | PR 与状态 |
| --- | --- | --- |
| **A3 异构环长 PD C4 交接** | 修复 Ascend A3 非对称环长下 Prefill/Decode 的 KV 传输交接。 | [#47934](https://github.com/sgl-project/sglang/pull/47934)<br><sub>已合入</sub> |
| **RadixCache 与 API 热路径** | `RadixKey.match_at()` 改用零拷贝 NumPy `argmax()`（`258.7 → 146.4 µs`），`/generate` 走精确 `int` 快路径（`18.61 → 3.52 ms`，约 5.3×），`/detokenize` 复用缓冲（`24.54 → 17.40 ms`）。 | [#53862](https://github.com/sgl-project/sglang/pull/53862)、[#53718](https://github.com/sgl-project/sglang/pull/53718)、[#53757](https://github.com/sgl-project/sglang/pull/53757)<br><sub>待合入</sub> |
| **MoE 图裁剪与纯前缀压测复用** | 跳过闲置的 TopK recorder 掩码（`674 → 448 µs`，`320 → 160` 任务）和重复 HashTopK 掩码（`516.8 → 471.8 µs`）；消掉 GSP / HiCache 压测的逐请求拷贝（`648.44 → 5.11 MiB`，pickle `61.9 MB → 490 KB`）。 | [#53815](https://github.com/sgl-project/sglang/pull/53815)、[#53838](https://github.com/sgl-project/sglang/pull/53838)、[#53726](https://github.com/sgl-project/sglang/pull/53726)、[#53760](https://github.com/sgl-project/sglang/pull/53760)、[#53761](https://github.com/sgl-project/sglang/pull/53761)、[#53762](https://github.com/sgl-project/sglang/pull/53762)<br><sub>待合入</sub> |

<details>
<summary>Ascend 950DT 与 910C 压测工具、工作区与发行版 PR 归档（randgun/sglang、sglang1、Ascend/sglang 与 SGLang）</summary>

| 方向 | 工程改动与实测收益 | PR 与状态 |
| --- | --- | --- |
| **950 · 压测拓扑与模拟路由工具** | `randgun #178`/`#179` 8 机 EP64 离线 Decode 拓扑参数化与多机原子异常/DP63 profiling 同步；`sglang1 #2` 锁定小批 `kInterleaveNZ` DeepGEMM；`sglang1 #12` 将 round-robin 压测路由融进 `MegaGate`（simulator `43 → 0`，`460.4 → 227.6 µs`） | [randgun #178](https://github.com/randgun/sglang/pull/178)、[#179](https://github.com/randgun/sglang/pull/179)、[sglang1 #2](https://github.com/BourneSun0527/sglang1/pull/2)<br><sub>待合入</sub><br>[sglang1 #12](https://github.com/BourneSun0527/sglang1/pull/12)<br><sub>草稿</sub> |
| **950 · Prefill 工作区与图优化** | `#52` B060 4K 复现；`#74`/`#111` CANN 9.3 mHC pre-mix；`#147` Mega-mHC MXFP8 直写前屏障；`#134` mHC 尾图状态保持（`192/192` 逐位一致，16K `+4.94%`）；`#116` Engram FP32 工作区（8K `27.7K` / 32K `27.0K`）；`#105` MXFP4 直排 NZ（`10.17 → 0.96 ms/层`）；`#104` mHC 双槽复用（`42 → 5` 次分配）；`#100`/`#101` MegaMoE 分块双缓冲；`#106` 共享专家独立尺度；`#99` Radix 游标插入（`+3.66%`）；`#108`/`#43` 复现工具；`#64`/`#75`/`#110`/`#45`/`#103`/`#132` 元数据与工作区精简 | [randgun #52](https://github.com/randgun/sglang/pull/52)、[#74](https://github.com/randgun/sglang/pull/74)<br><sub>待合入</sub><br>[#147](https://github.com/randgun/sglang/pull/147)、[#134](https://github.com/randgun/sglang/pull/134)、[#116](https://github.com/randgun/sglang/pull/116)、[#105](https://github.com/randgun/sglang/pull/105)、[#104](https://github.com/randgun/sglang/pull/104)、[#100](https://github.com/randgun/sglang/pull/100)、[#101](https://github.com/randgun/sglang/pull/101)、[#106](https://github.com/randgun/sglang/pull/106)、[#99](https://github.com/randgun/sglang/pull/99)、[#108](https://github.com/randgun/sglang/pull/108)、[#43](https://github.com/randgun/sglang/pull/43)、[#111](https://github.com/randgun/sglang/pull/111)、[#64](https://github.com/randgun/sglang/pull/64)、[#75](https://github.com/randgun/sglang/pull/75)、[#110](https://github.com/randgun/sglang/pull/110)、[#45](https://github.com/randgun/sglang/pull/45)、[#103](https://github.com/randgun/sglang/pull/103)、[#132](https://github.com/randgun/sglang/pull/132)<br><sub>草稿</sub> |
| **950 与 910C · SGLang / Ascend 发行版** | `#53702` Engram LeftShift；`#53715` DSpark 阶段隔离；`#53837` Engram Triton gate（`389 → 153 µs`，`66 → 2` 任务）；`#53709`/`Ascend #1536` 跳过拷贝（`-70 µs`）；`#53835` 移除冗余 `seqused_cmp_kv`（`114 → 38` 任务）；`Ascend #1548` DeepGEMM Prefill；`Ascend #1547` transpose-BMM `wo_a`（每层 `-18%–24%`）；`Ascend #1538` compact verify；`#53963`/`Ascend #1532` 本卡列 Engram（910C `+5.87%`）；`#53965`/`Ascend #1537`/`#53977` 分页 LI V2（910C `+25.25%`，TPOT `43.85 → 34.14 ms`）；`#49005` 上游对齐 | [#53702](https://github.com/sgl-project/sglang/pull/53702)、[#53715](https://github.com/sgl-project/sglang/pull/53715)、[#53837](https://github.com/sgl-project/sglang/pull/53837)、[#53709](https://github.com/sgl-project/sglang/pull/53709)、[#53835](https://github.com/sgl-project/sglang/pull/53835)、[#53963](https://github.com/sgl-project/sglang/pull/53963)、[Ascend #1532](https://github.com/Ascend/sglang/pull/1532)、[#1536](https://github.com/Ascend/sglang/pull/1536)<br><sub>待合入</sub><br>[#53965](https://github.com/sgl-project/sglang/pull/53965)、[#53977](https://github.com/sgl-project/sglang/pull/53977)、[#49005](https://github.com/sgl-project/sglang/pull/49005)、[Ascend #1537](https://github.com/Ascend/sglang/pull/1537)、[#1538](https://github.com/Ascend/sglang/pull/1538)、[#1547](https://github.com/Ascend/sglang/pull/1547)、[#1548](https://github.com/Ascend/sglang/pull/1548)<br><sub>草稿</sub> |

</details>

<details>
<summary>SGLang Gateway、RoPE、KV、MoE 与量化修复（12 个 PR）</summary>

| 分类 | 工程改动 | PR 与状态 |
| --- | --- | --- |
| **Gateway 与 PD 协同** | decode 失败提前取消 prefill（`#49792`）、PD 接管计时（`#47772`） | [#49792](https://github.com/sgl-project/sglang/pull/49792)、[#47772](https://github.com/sgl-project/sglang/pull/47772)<br><sub>待合入</sub> |
| **RoPE、KV、MoE 与量化** | RoPE 表清理与上下文边界（`#47718`、`#47721` <sub>草稿</sub>），及 metadata、NZ 存储、稀疏 KV、MLA、SwiGLU、TopK、AWQ 与 GPTQ 修复 | [#47718](https://github.com/sgl-project/sglang/pull/47718)、[#47663](https://github.com/sgl-project/sglang/pull/47663)、[#47659](https://github.com/sgl-project/sglang/pull/47659)、[#47654](https://github.com/sgl-project/sglang/pull/47654)、[#47634](https://github.com/sgl-project/sglang/pull/47634)、[#47656](https://github.com/sgl-project/sglang/pull/47656)、[#47629](https://github.com/sgl-project/sglang/pull/47629)、[#47639](https://github.com/sgl-project/sglang/pull/47639)、[#47637](https://github.com/sgl-project/sglang/pull/47637)<br><sub>待合入</sub><br>[#47721](https://github.com/sgl-project/sglang/pull/47721)<br><sub>草稿</sub> |

</details>

<details>
<summary>sgl-kernel-npu 算子修复（9 个待合入 PR）与精选技术长文</summary>

- **sgl-kernel-npu（待合入）：** GDN Softplus 精度（[#933](https://github.com/sgl-project/sgl-kernel-npu/pull/933)）与非连续布局（[#932](https://github.com/sgl-project/sgl-kernel-npu/pull/932)）、稀疏索引器 TopK padding 排除（[#935](https://github.com/sgl-project/sgl-kernel-npu/pull/935)）与缓存键（[#926](https://github.com/sgl-project/sgl-kernel-npu/pull/926)）、FP32 无权重 RMSNorm（[#934](https://github.com/sgl-project/sgl-kernel-npu/pull/934)）、图回放 matmul tiling（[#930](https://github.com/sgl-project/sgl-kernel-npu/pull/930)）、>16 token KV 窗口（[#925](https://github.com/sgl-project/sgl-kernel-npu/pull/925)）、argmax 前置屏蔽 tile（[#924](https://github.com/sgl-project/sgl-kernel-npu/pull/924)）、arch22 压缩器累加顺序（[#922](https://github.com/sgl-project/sgl-kernel-npu/pull/922)）。
- **精选长文：** [DeepInfer 950DT UDMA EPLB](https://akiyangdev.github.io/llm-inference-notes/articles/performance/deepinfer-ascend-950dt-udma-eplb-source-analysis/) · [DeepInfer 34 个 TileLang 算子](https://akiyangdev.github.io/llm-inference-notes/articles/performance/deepinfer-ascend-950dt-tilelang-ops-source-analysis/) · [DeepInfer mHC 与 Engram](https://akiyangdev.github.io/llm-inference-notes/articles/performance/deepinfer-mhc-and-engram-inference-source-analysis/) · [DeepInfer → SGLang 移植](https://akiyangdev.github.io/llm-inference-notes/articles/performance/deepinfer-ascend-950dt-to-sglang-porting-analysis/) · [128K 启动配置](https://akiyangdev.github.io/llm-inference-notes/articles/performance/deepseek-v41-flash-128k-launch-config/) · [128K 解码调优](https://akiyangdev.github.io/llm-inference-notes/articles/performance/deepseek-v41-flash-128k-hot-decode-tuning/) · [Engram E8M0 LeftShift](https://akiyangdev.github.io/llm-inference-notes/articles/performance/engram-e8m0-int64-leftshift-ascend-950/) · [910C 热前缀指南](https://akiyangdev.github.io/llm-inference-notes/articles/performance/deepseek-v41-flash-ascend-910c-hot-prefix-tuning/) · [EPLB GPU 与 NPU 对照](https://akiyangdev.github.io/llm-inference-notes/articles/distributed/sglang-eplb-gpu-npu-implementation/) · [PR #49701 演进](https://akiyangdev.github.io/llm-inference-notes/articles/performance/eplb-pr49701-commit-evolution/) · [动态间隔调优设计](https://akiyangdev.github.io/llm-inference-notes/articles/performance/ascend-dynamic-eplb-interval-tuning-design/) · [异步 EPLB 前台等待](https://akiyangdev.github.io/llm-inference-notes/articles/performance/async-eplb-foreground-wait/) · [P/D 采样与间隔设计](https://akiyangdev.github.io/llm-inference-notes/articles/performance/eplb-prefill-decode-parameter-design/) · [物理存储迁移实录](https://akiyangdev.github.io/llm-inference-notes/articles/performance/ascend-eplb-physical-storage-migration/)

</details>

<sub>\* 协作或共同作者 PR。</sub>

<br />

<p align="center"><b>欢迎来聊推理、算子，或者一个能复现的 bug 🐋</b></p>
