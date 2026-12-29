<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/hello-zh-dark.svg" />
    <img src="assets/hello-zh.svg" width="100%" alt="大模型推理系统工程师" />
  </picture>
</p>

<p align="center">
  <a href="README.md">English</a> &nbsp;·&nbsp; <b>简体中文</b>
</p>

<p align="center">
  <a href="#user-content-highlights">重点工作</a> &nbsp;·&nbsp;
  <a href="#user-content-eplb-work">动态 EPLB</a> &nbsp;·&nbsp;
  <a href="#user-content-deepseek-v41">128K 推理</a> &nbsp;·&nbsp;
  <a href="#user-content-vision">多模态推理</a> &nbsp;·&nbsp;
  <a href="#user-content-npu-kernels">算子与精度</a> &nbsp;·&nbsp;
  <a href="#user-content-issues">问题排查</a> &nbsp;·&nbsp;
  <a href="#user-content-host-and-runtime">InferRSI</a> &nbsp;·&nbsp;
  <a href="#user-content-projects">技术写作</a>
</p>

我是一名**大模型推理系统工程师**，主要从事昇腾 NPU 上的 **DeepSeek 大规模推理部署与性能优化**。

我为 SGLang 的昇腾后端开发了[**动态专家负载均衡（EPLB）**](https://github.com/sgl-project/sglang/pull/47574)，优化了[跨卡权重迁移](https://github.com/sgl-project/sglang/pull/49701)，并实现了[异步 EPLB](https://github.com/sgl-project/sglang/pull/50784)，让模型在迁移专家权重时继续推理。我的工作还包括 128K 长上下文调度、前缀缓存、P/D 分离、多机通信、[DSpark 投机解码](https://github.com/sgl-project/sglang/pull/59599)和整图多流并行。

在 DeepSeek V4.1 Flash 上，我为昇腾接入了[图像输入](https://github.com/sgl-project/sglang/pull/59860)和[跨卡视觉编码](https://github.com/sgl-project/sglang/pull/62102)，将 [Engram 量化尺度卸载到主存](https://github.com/sgl-project/sglang/pull/62265)，并在 SGLang 中集成了 [DeepGEMM 的专家路由与共享专家融合](https://github.com/sgl-project/sglang/pull/61681)。

我用 Ascend C、TileLang 和 CANNBot-DSL 开发算子，参与 [DeepGEMM-Ascend](https://github.com/deepseek-ai/DeepGEMM-Ascend/pull/51)、[sgl-kernel-npu](https://github.com/sgl-project/sgl-kernel-npu/pull/1235) 和 FlashMLA 的开发，也在 [InferRSI](https://github.com/InferMatrixLab/InferRSI/issues/1762) 复核推理吞吐、修复生成质量评测中的误判。

<a id="at-a-glance"></a>

<p align="center">
  <picture>
    <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="assets/metrics-zh-mobile-dark.svg" />
    <source media="(max-width: 600px)" srcset="assets/metrics-zh-mobile-light.svg" />
    <source media="(prefers-color-scheme: dark)" srcset="assets/metrics-zh-dark.svg" />
    <img src="assets/metrics-zh-light.svg" width="100%" alt="动态 EPLB 开关对照中，服务输出吞吐提高 36.93%。八卡整模测试中，输入 2,048、输出 1 个 token，DeepGEMM 组合路径较主线输入吞吐提高 13.13%。128K Decode 在 576 并发、前缀复用 99.90% 时，稳态每卡输出 3,744.71 tok/s。四卡 950DT 上，卸载 Engram 量化尺度后，每卡权重显存减少 5.73 GiB。" />
  </picture>
</p>

<a id="stack-map"></a>

<p align="center">
  <picture>
    <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="assets/stack-map-zh-mobile-dark.svg" />
    <source media="(max-width: 600px)" srcset="assets/stack-map-zh-mobile-light.svg" />
    <source media="(prefers-color-scheme: dark)" srcset="assets/stack-map-zh-dark.svg" />
    <img src="assets/stack-map-zh-light.svg" width="100%" alt="大模型推理系统工作版图。服务与调度涵盖长上下文前缀缓存和 P/D 分离，分布式 MoE 涵盖动态与异步 EPLB 和跨卡权重迁移，DSpark 投机解码涉及整图回放和多流并行，昇腾 NPU 算子包括 FP8 × FP4 MegaMoE 和 TileLang 融合 KV 写回。" />
  </picture>
</p>

<a id="highlights"></a>

## 重点工作

<table>
  <tr>
    <td width="33%" valign="top">
      <b>动态与异步 EPLB</b><br />
      <sub><code>SGLang</code></sub>
      <p>为昇腾实现动态 EPLB。异步版在后台逐层迁移权重，模型按原布局继续推理，所有卡就绪后统一切换。</p>
      <sub><a href="https://github.com/sgl-project/sglang/pull/47574">#47574</a> · <a href="https://github.com/sgl-project/sglang/pull/49701">#49701</a> · <a href="https://github.com/sgl-project/sglang/pull/50784">#50784</a></sub>
    </td>
    <td width="33%" valign="top">
      <b>大批量 Prefill</b><br />
      <sub><code>randgun/<wbr>sglang</code></sub>
      <p>分块复用工作区，解决 32K 显存溢出。轮转路由下，16K 和 32K 满步每卡新算吞吐分别为 <b>28,949</b> 和 <b>28,905 tok/s</b>。</p>
      <sub><a href="https://github.com/randgun/sglang/pull/128">#128</a> · <a href="https://github.com/randgun/sglang/pull/138">#138</a></sub>
    </td>
    <td width="33%" valign="top">
      <b>128K 长上下文解码</b><br />
      <sub><code>Ascend/<wbr>sglang</code></sub>
      <p>优化前缀缓存插入和 DSpark 校验。8 卡、576 并发、前缀复用 99.90%，稳态每卡输出 <b>3,744.71 tok/s</b>。</p>
      <sub><a href="https://github.com/Ascend/sglang/pull/1603">#1603</a> · <a href="https://github.com/AkiYangDev/sglang/issues/12">稳态实测</a></sub>
    </td>
  </tr>
  <tr>
    <td width="33%" valign="top">
      <b>Deep<wbr>GEMM 整模优化</b><br />
      <sub><code>SGLang</code></sub>
      <p>接入 Mega<wbr>Gate 和共享专家融合。八卡整模，输入 2,048 输出 1 时输入吞吐提高 <b>13.13%</b>，256/128 时输出吞吐提高 <b>5.82%</b>。</p>
      <sub><a href="https://github.com/sgl-project/sglang/pull/61681">#61681</a> · <a href="https://github.com/sgl-project/sgl-kernel-npu/pull/1283">kernel #1283</a></sub>
    </td>
    <td width="33%" valign="top">
      <b>Deep<wbr>Seek 多模态</b><br />
      <sub><code>SGLang</code></sub>
      <p>实现多图打包、跨卡视觉编码与图回放。优化八卡服务调度后，8 并发单图 JPEG 的首段延迟 P50 从 526 降至 <b>240 ms</b>。</p>
      <sub><a href="https://github.com/sgl-project/sglang/pull/59860">#59860</a> · <a href="https://github.com/sgl-project/sglang/pull/62102">#62102</a> · <a href="https://github.com/sgl-project/sglang/pull/62103">#62103</a></sub>
    </td>
    <td width="33%" valign="top">
      <b>DSpark 编译优化</b><br />
      <sub><code>SGLang 主线</code></sub>
      <p>让不同批量复用同一个滑窗 KV 提交算子。8 张 H20-3e 开启采样时，抓图后新增的 Triton 编译产物从 <b>28 个降到 0 个</b>。</p>
      <sub><a href="https://github.com/sgl-project/sglang/issues/59822">#59822</a> → <a href="https://github.com/sgl-project/sglang/pull/59599">#59599</a></sub>
    </td>
  </tr>
</table>

<a id="eplb-work"></a>

## 昇腾上的动态与异步 EPLB

专家迁移要保留计算图捕获的权重地址，还要保证所有卡在同一步切换布局。我先实现了原位迁移，再把规划和逐层传输移到后台，让模型在迁移期间继续推理。

<p align="center">
<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="assets/eplb-storage-zh-mobile-dark.svg" />
  <source media="(max-width: 600px)" srcset="assets/eplb-storage-zh-mobile.svg" />
  <source media="(prefers-color-scheme: dark)" srcset="assets/eplb-storage-zh-dark.svg" />
  <img src="assets/eplb-storage-zh.svg" width="100%" alt="两张 NPU 通过 HCCL 交换专家权重和填充字节。ACLGraph 引用的设备地址保持不变。" />
</picture>
</p>

<table>
  <tr>
    <th align="left" width="156">方向</th>
    <th align="left" width="530">改动与实测</th>
    <th align="left" width="160">SGLang</th>
  </tr>
  <tr>
    <td><b>动态 EPLB 接入</b></td>
    <td>从 NPU DeepEP 的 TopK 结果统计有效路由，剔除计算图补齐的行。先用 ND 格式暂存权重，迁移后原位写回。</td>
    <td><a href="https://github.com/sgl-project/sglang/pull/47574">#47574</a></td>
  </tr>
  <tr>
    <td><b>负载统计隔离</b></td>
    <td>我发现 DSpark 草稿模型关闭专家计数后仍会写入空记录。我定位到共享记录器并提交修复方案。由于草稿批次也可能标为 <code>TARGET_<wbr>VERIFY</code>，社区按模型身份排除草稿模型的记录。</td>
    <td><a href="https://github.com/sgl-project/sglang/issues/48603">#48603</a> → <a href="https://github.com/sgl-project/sglang/pull/48751">#48751</a></td>
  </tr>
  <tr>
    <td><b>权重迁移</b></td>
    <td>直接搬运 NZ 和打包的 FP4 专家块，保留填充，省去格式转换。TP 覆盖所有 rank 时复用其通信组。草稿模型预热和抓图不再干扰主模型统计。两组都启用 EPLB，Prefill 侧三轮重平衡耗时中位数从 <b>696 降至 611 ms</b>。</td>
    <td><a href="https://github.com/sgl-project/sglang/pull/49701">#49701</a></td>
  </tr>
  <tr>
    <td><b>异步迁移</b></td>
    <td>后台用 HCCL 逐层搬运，前向继续用旧布局。所有 rank 就绪后一起切换权重和路由。在 SGLang 内回放相同的 32 次单层变更，从同步迁移改为异步迁移（暂存 26 行），传输与安装耗时中位数从 <b>120.91 降至 13.45 ms</b>。</td>
    <td><a href="https://github.com/sgl-project/sglang/pull/50784">#50784</a></td>
  </tr>
</table>

<p align="center">
  <picture>
    <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="assets/eplb-switch-zh-mobile-dark.svg" />
    <source media="(max-width: 600px)" srcset="assets/eplb-switch-zh-mobile-light.svg" />
    <source media="(prefers-color-scheme: dark)" srcset="assets/eplb-switch-zh-dark.svg" />
    <img src="assets/eplb-switch-zh-light.svg" width="100%" alt="后台通过 HCCL 暂存本层所需的专家权重。未达成一致时，前向沿用旧布局。所有卡就绪后，在两次前向之间一起更新权重和路由。" />
  </picture>
</p>

**异步 EPLB**。在 [DeepSeek V4.1 Flash 八卡整模验证](https://github.com/sgl-project/sglang/pull/50784)中，我保持逻辑路由不变，调整了专家布局。按层、按窗口统计，最忙 rank 的累计 token 数下降 **7.52%**。8 个 rank 一致完成 28 次切换，64,000 个权重字段全部与原始逻辑专家匹配。

静态路由下，我按每步负载估算迁移收益，再按收益与搬运成本的比值安排迁移顺序。只改变路由时，直接更新映射，跳过权重传输。整模验证共计 768 条请求、1,938 次前向，异步 EPLB 的前台累计耗时为 **70.03 ms**，单次切换最长耗时为 **1.06 ms**（均取各卡统计值的中位数）。

**动态 EPLB 的服务表现**。我在 16 张 Ascend 910C 上用 DeepSeek V4 Flash 做[长文本复制对照](https://github.com/sgl-project/sglang/pull/49701)。两组都取第 60 至 360 秒，开启 EPLB 后服务输出吞吐提高 **36.93%**，平均端到端延迟降低 **27.91%**，平均 TPOT 增加 **18.82%**。

### 异步 EPLB · 与 vLLM Ascend 的实现对照

| 我的 SGLang 昇腾实现 | vLLM Ascend |
| :--- | :--- |
| **暂存空间可调**。我按[每卡可暂存的专家行数](https://github.com/AkiYangDev/sglang/blob/f734cc455a561d8b818f685a6a9b7ef39c52a048/python/sglang/srt/hardware_backend/npu/eplb/runtime.py#L197-L201)限制权重暂存区。空间不足时，[分批切换布局](https://github.com/AkiYangDev/sglang/blob/f734cc455a561d8b818f685a6a9b7ef39c52a048/python/sglang/srt/hardware_backend/npu/eplb/bounded.py#L137-L172)，每次切换后所有逻辑专家仍可路由。 | [按权重布局分配接收缓冲区](https://github.com/vllm-project/vllm-ascend/blob/90b88d43cf24a3f063622a5fd1d34a28f218e7a9/vllm_ascend/distributed/eplb/eplb_communicator.py#L150-L162)。相同布局的层共用一份，每份可容纳一层的全部本地专家。 |
| **无需 HIXL**。我用[独立的 HCCL 通信组](https://github.com/AkiYangDev/sglang/blob/f734cc455a561d8b818f685a6a9b7ef39c52a048/python/sglang/srt/hardware_backend/npu/eplb/runtime.py#L572-L581)在 NPU 之间传输专家权重，无需经主机内存中转。 | [自动选择通信方式](https://github.com/vllm-project/vllm-ascend/blob/90b88d43cf24a3f063622a5fd1d34a28f218e7a9/docs/source/user_guide/feature_guide/expert_parallelism_load_balancer.md?plain=1#L225-L230)时优先使用 HIXL。若任一 rank 无法导入 HIXL，整组改用 Gloo，经 CPU 中转权重。 |

**显存与迁移时间的取舍**。在 [SGLang 单层迁移回放](https://github.com/sgl-project/sglang/pull/50784)中，我将每卡权重暂存区从整层 50 行缩到 26 行，**少预留 48% 的专家行**。同一组迁移的传输与安装耗时中位数从 **9.51 ms 增至 13.45 ms**。

<details>
<summary>展开 SGLang 实测 · 服务吞吐、延迟与迁移成本</summary>

**EPLB 开关对照**。DeepSeek V4 Flash W8A8，Prefill 和 Decode 各 8 张 910C。输入 16K，输出 1K，并发 128，前缀命中率为 0。两组整轮各完成 **3,072 条请求**，零失败，输出文本逐条一致。

| 指标 | 关闭 | 开启 | 变化 |
| --- | ---: | ---: | ---: |
| 输出 tok/s | 2,648.89 | 3,627.05 | **+36.93%** |
| TTFT（s） | 41.43 | 25.63 | −38.13% |
| TPOT（ms） | 8.85 | 10.52 | +18.82% |
| E2E（s） | 50.49 | 36.39 | −27.91% |

吞吐按客户端在 300 秒内收到的输出 token 数计算。延迟按窗口内发起的请求计至完成，关闭 EPLB 时共 **770 条**，开启时共 **1,062 条**。两组严格草稿接受率均为 100%。

**权重迁移优化**。保持 EPLB 开启，改为直接搬运物理块后，三轮 Prefill 重平衡耗时中位数从 696 降至 611 ms，全程输出吞吐下降 2.23%。

**异步 EPLB 整模验证**。8 张 Ascend 950，DP8，每个 rank 预留 26 行暂存空间。9 个窗口内，14 次层布局变更分 28 次完成。首个窗口沿用初始布局。第 2 至 9 个窗口中，对每一层分别取各 rank 的最大 token 数，再跨层和窗口求和。

**迁移回放**。我用等尺寸模拟权重回放 32 次单层变更，单独测量传输和安装耗时。共测 6 轮，每轮轮换同步迁移、异步暂存 26 行和异步暂存 50 行的测试顺序。

</details>

<details>
<summary>自动重平衡与 MegaMoE 权重共享</summary>

<table>
  <tr>
    <th align="left" width="156">方向</th>
    <th align="left" width="530">改动与实测</th>
    <th align="left" width="160">PR</th>
  </tr>
  <tr>
    <td><b>重平衡间隔</b></td>
    <td>用实际路由和前向耗时决定何时检查负载。试用新间隔后，若延迟或负载恶化则自动回退。</td>
    <td><a href="https://github.com/sgl-project/sglang/pull/53290">#53290</a></td>
  </tr>
  <tr>
    <td><b>权重共享</b></td>
    <td>在 Ascend 910C 上让 MegaMoE 与 EPLB 共享 W13、W2 的物理存储，避免专家迁移后权重与 scale 错配。</td>
    <td>Ascend <a href="https://github.com/Ascend/sglang/pull/1546">#1546</a></td>
  </tr>
  <tr>
    <td><b>主仓适配</b></td>
    <td>将共享权重方案适配到 SGLang 主仓，覆盖 Prefill 和 Decode 使用不同后端的情况。</td>
    <td>SGLang <a href="https://github.com/sgl-project/sglang/pull/59091">#59091</a></td>
  </tr>
  <tr>
    <td><b>单副本路由</b></td>
    <td>每个专家只有一个副本时，融合物理 ID 映射与计数，补齐的行不计入负载。</td>
    <td>Ascend <a href="https://github.com/Ascend/sglang/pull/1581">#1581</a></td>
  </tr>
</table>

</details>

[EPLB 专题 · 35 篇](https://akiyangdev.github.io/llm-inference-notes/series/#eplb) · [权重怎么搬](https://akiyangdev.github.io/llm-inference-notes/articles/performance/ascend-eplb-physical-storage-migration/) · [异步迁移还在等什么](https://akiyangdev.github.io/llm-inference-notes/articles/performance/async-eplb-foreground-wait/) · [为什么吞吐和 TPOT 会一起涨](https://akiyangdev.github.io/llm-inference-notes/articles/performance/tpot-worse-throughput-better/)

<a id="deepseek-v41"></a>

## 128K Decode 与 Prefill 性能优化

我对比了 SGLang 和 DeepInfer 在昇腾 NPU 上运行 DeepSeek V4.1 Flash 的表现。通过 [Decode 时间线](https://github.com/AkiYangDev/sglang/issues/7) 定位每步解码中的串行等待，再用 [Prefill 实测](https://github.com/AkiYangDev/sglang/issues/8) 排查大批量预填充时的显存瓶颈。

<p align="center">
  <picture>
    <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="assets/bench-950dt-zh-mobile-dark.svg" />
    <source media="(max-width: 600px)" srcset="assets/bench-950dt-zh-mobile-light.svg" />
    <source media="(prefers-color-scheme: dark)" srcset="assets/bench-950dt-zh-dark.svg" />
    <img src="assets/bench-950dt-zh-light.svg" width="100%" alt="128K Prefill 满步吞吐与 576 并发下的 Decode 稳态吞吐、TTFT 和 TPOT。" />
  </picture>
</p>

### Decode · 共享前缀与 DSpark 投机解码

**稳态解码**。在 8 张 Ascend 950 上，我将并发数设为 576，每条请求输入 128K、输出 1K，前缀复用率为 **99.90%**。

<table>
  <tr>
    <th align="left" width="156">方向</th>
    <th align="left" width="530">改动与实测</th>
    <th align="left" width="160">PR / 实测</th>
  </tr>
  <tr>
    <td><b>共享前缀解码</b></td>
    <td>减少前缀插入时的重复拷贝，复用 DSpark 提交算子，让部分 Q 和 KV 计算并行。共完成 2,304 条请求，零失败。58.76 秒稳态窗口内完成 1,719 条，<b>每卡输出 3,744.71 tok/s</b>，平均 TPOT 为 17.637 ms。</td>
    <td>Ascend <a href="https://github.com/Ascend/sglang/pull/1603">#1603</a><br /><a href="https://github.com/AkiYangDev/sglang/issues/12">实测记录</a><br /><a href="https://github.com/AkiYangDev/sglang/blob/eb080b7aa25240cf5b376454500c87e00d9d1106/s576m-verified.json">窗口复算</a></td>
  </tr>
  <tr>
    <td><b>主模型校验</b></td>
    <td>原先 173 个元数据任务排在 embedding 之前。我让侧流准备校验数据，主流同时执行 embedding 和 RoPE，并让多层 Indexer 复用压缩长度和余数。8 张 950DT、128K 输入、每个 DP rank 4 条请求，两轮整模对照中平均 Decode 步时分别缩短 <b>6.95%</b> 和 <b>5.88%</b>。</td>
    <td>randgun <a href="https://github.com/randgun/sglang/pull/153">#153</a></td>
  </tr>
  <tr>
    <td><b>草稿模型融合</b></td>
    <td>用 BF16 批量矩阵乘计算 <code>wo_a</code>，融合 5 处 mHC 计算。让 MegaMHC 直接写入 MegaMoE 的输入缓冲区后，每个 rank 32 条请求时，每轮校验少花约 <b>0.15&nbsp;ms</b> 准备 FFN 输入。</td>
    <td>randgun<br /><a href="https://github.com/randgun/sglang/pull/142">#142</a> <a href="https://github.com/randgun/sglang/pull/149">#149</a> <a href="https://github.com/randgun/sglang/pull/155">#155</a></td>
  </tr>
  <tr>
    <td><b>草稿 KV 写回</b></td>
    <td>接入 FlashMLA 的 528 字节滑窗 KV 布局，直接计算写入槽位。草稿模型的三层共用 RoPE 查表结果，Gather 和 Cast 各从 <b>6 次减至 2 次</b>，写回结果逐字节一致。</td>
    <td>randgun<br /><a href="https://github.com/randgun/sglang/pull/148">#148</a> <a href="https://github.com/randgun/sglang/pull/167">#167</a> <a href="https://github.com/randgun/sglang/pull/172">#172</a></td>
  </tr>
  <tr>
    <td><b>主模型 KV 写回</b></td>
    <td>用一个 TileLang 算子完成 C1/C2 的 RMSNorm、RoPE 和 FP4 写回。EP8 下，rank 0 每步 4 次写回合计从 <b>108.124 降至 22.215 µs</b>。两种 RoPE 宽度各验证 4,114 行，结果逐位一致。</td>
    <td>randgun <a href="https://github.com/randgun/sglang/pull/164">#164</a></td>
  </tr>
  <tr>
    <td><b>滑窗缓存与 EP32</b></td>
    <td>我让计算图直接读写滑窗环形缓存。在单机 EP8 的 DP0 时间线上，连续 3 个满批步平均每步少了 <b>160 次 KV 搬运</b>。主模型共 40 层，每层少了两组 Gather 和 Scatter，一组用于读入历史 KV，另一组用于写回新 KV。我在 #156 中一并提交了分页 Index-K 和 Indexer QW 融合，同事随后将这些改动整合到四机 EP32 解码路径。</td>
    <td>randgun<br /><a href="https://github.com/randgun/sglang/pull/165">#165</a> <a href="https://github.com/randgun/sglang/pull/166">#166</a><br /><a href="https://github.com/randgun/sglang/pull/156">#156</a> → <a href="https://github.com/randgun/sglang/pull/186">#186</a></td>
  </tr>
</table>

<p align="center">
  <picture>
    <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="assets/dspark-streams-zh-mobile-dark.svg" />
    <source media="(max-width: 600px)" srcset="assets/dspark-streams-zh-mobile-light.svg" />
    <source media="(prefers-color-scheme: dark)" srcset="assets/dspark-streams-zh-dark.svg" />
    <img src="assets/dspark-streams-zh-light.svg" width="100%" alt="主流执行 embedding 和 RoPE 时，侧流准备校验数据。Attention 的数据先就绪，Indexer 的页表稍后就绪，各自在首次使用时等待。" />
  </picture>
</p>

**DSpark 批次缩小时的编译停顿**。在分页滑窗注意力（SWA）路径上，校验宽度固定为 6 时，批次从 8 条减到 7 条，提交算子的槽位数就从 48 变成 42。Triton 把它当作新的编译规格。我在 [#59599](https://github.com/sgl-project/sglang/pull/59599) 中将批量大小改为运行时参数。单张 H20-3e 上首次从 80 条逐步减到 64 条，17 次同步调用总耗时从 **677.17 降至 0.80 ms**，其中包含编译时间。八卡服务预热后的解码吞吐变化在 0.2% 以内。

**DSpark 混合调度**。我在 [910C 上复测 mixed chunk](https://github.com/AkiYangDev/sglang/issues/46)。32 条请求各输入 32K、复用 28K、输出 1,000 个 token。调度器为一条解码请求预扣 6 个验证位置，512 的分块预算剩下 506，按页对齐后首块只能放 384 个 token。这条路径实际分开执行 Prefill 和验证。两轮平均输出吞吐从关闭时的 709.44 降至开启后的 671.59 tok/s，仅取消分块预算中的预扣后回到 **704.47 tok/s**。[DFlash 与 MTP 的验证设计](https://github.com/AkiYangDev/sglang/issues/47)

### Prefill · 大批量分块与多卡通信

每条请求输入 **128K**，其中缓存命中 124K，只需新算 **4K**。在 8 张 950DT 上关闭 EPLB，采用轮转路由时，每个 DP rank 一步处理 4 条或 8 条请求，对应 **16K 或 32K** 个新算 token。吞吐按预热后的 10 个满步统计，只计新算部分。

<table>
  <tr>
    <th align="left" width="156">方向</th>
    <th align="left" width="530">改动与实测</th>
    <th align="left" width="160">PR / 实测</th>
  </tr>
  <tr>
    <td><b>显存与分块</b></td>
    <td>我让 MegaMoE 分批复用 4K 行缓冲区，Engram 复用 FP32 工作区。16K 吞吐从 3,205 提高到 <b>25,392 tok/s/卡</b>，32K 原先因显存不足中断，改后达到 <b>26,320 tok/s/卡</b>。</td>
    <td>randgun <a href="https://github.com/randgun/sglang/pull/128">#128</a></td>
  </tr>
  <tr>
    <td><b>同步与图回放</b></td>
    <td>为减少切块和等待，我把 MegaMoE 暂存块扩至 16K 行，等到下一层复用缓冲区前才同步末块，并回放 YOCO 尾部计算图。16K 和 32K 分别达到 <b>28,949</b> 和 <b>28,905 tok/s/卡</b>。只改同步时机，两档吞吐分别提升 0.74% 和 0.34%。</td>
    <td>randgun <a href="https://github.com/randgun/sglang/pull/138">#138</a></td>
  </tr>
  <tr>
    <td><b>Engram 查表</b></td>
    <td>原来每张卡都收齐全部哈希 ID，却只查其中 3 列。我改用 AllToAll 按列分发，查表后再传回向量。另用模型路由做对照，每卡新算吞吐从 17,730 提高到 18,597 tok/s，<b>提升 4.89%</b>。</td>
    <td>randgun <a href="https://github.com/randgun/sglang/pull/55">#55</a> <a href="https://github.com/randgun/sglang/pull/125">#125</a></td>
  </tr>
  <tr>
    <td><b>上下文并行</b></td>
    <td>在单请求、8 卡上下文并行（CP8）的测试中，我修复了元数据构造。只需末尾 logits 时，每个 rank 只发送最后一行。16K 分块下，需汇集的隐藏状态从 <b>16,384 行降至 8 行</b>。</td>
    <td>Ascend <a href="https://github.com/Ascend/sglang/pull/1571">#1571</a></td>
  </tr>
</table>

相关实测 · [AllGather 对照](https://github.com/AkiYangDev/sglang/issues/3) · [1214 权重的五档独立实测](https://github.com/AkiYangDev/sglang/issues/18) · <a href="https://github.com/AkiYangDev/sglang/issues/30">128K 零命中</a>

<details>
<summary>更多实测与协作记录 · 校验算子、前缀缓存与 1202 分支</summary>

<table>
  <tr>
    <th align="left" width="156">方向</th>
    <th align="left" width="530">改动与实测</th>
    <th align="left" width="160">PR / 实测</th>
  </tr>
  <tr>
    <td><b>校验输入准备</b></td>
    <td>一次启动生成虚拟 KV 槽位、校验位置和起始 token。另将静态校验的 C1/C2 压缩行准备融合成一个算子，批量为 8 时，算子耗时从 <b>57.19 降至 4.17 µs</b>，65 组输出全部一致。后续直接写入 C1 页表并拆分多核任务，77 组用例全部通过。</td>
    <td>randgun <a href="https://github.com/randgun/sglang/pull/143">#143</a><br />sglang1 <a href="https://github.com/BourneSun0527/sglang1/pull/4">#4</a> <a href="https://github.com/BourneSun0527/sglang1/pull/7">#7</a></td>
  </tr>
  <tr>
    <td><b>DSpark 长窗口校验</b></td>
    <td>在 910C 上，128K Prefill 后用 20 个 token 做校验，首步 Decode 就会越界。我定位到请求表只正确返回前 16 个 KV 槽位。在框架层补齐整段索引，在算子层按 16 个槽位分块读写，<b>216 组</b>用例与 CPU 参考结果完全一致。</td>
    <td>Ascend <a href="https://github.com/Ascend/sglang/pull/1580">#1580</a><br />Kernel <a href="https://github.com/sgl-project/sgl-kernel-npu/pull/925">#925</a></td>
  </tr>
  <tr>
    <td><b>分页索引</b></td>
    <td>在 Ascend 910C 上跨层复用紧凑页表，给候选块重新打分。</td>
    <td>Ascend <a href="https://github.com/Ascend/sglang/pull/1577">#1577</a></td>
  </tr>
  <tr>
    <td><b>P/D 状态传输</b></td>
    <td>DeepSeek V4 Flash 在 910C 上仅 Decode 开启 DSpark 时，P、D 两端 C4 环形缓冲区分别有 8 行和 16 行。改为按本地行号传输，解决状态交接时的 HTTP 500。</td>
    <td>SGLang <a href="https://github.com/sgl-project/sglang/pull/47934">#47934</a></td>
  </tr>
  <tr>
    <td><b>128K 缓存分层验证</b></td>
    <td>我用服务端计数器区分命中层级。单前缀 128K/1、100 并发、400 条请求，L1 命中约 <b>90%</b>。另一组多前缀 128K/1K、60 并发、240 条请求，整轮 <b>90%</b> 的输入 token 命中 Mooncake 存储层，设备和主机均为零。</td>
    <td><a href="https://github.com/AkiYangDev/sglang/issues/25">L1 #25</a><br /><a href="https://github.com/AkiYangDev/sglang/issues/26">HiCache #26</a></td>
  </tr>
</table>

我在 [randgun/sglang 的 dsv41-perf-1202 分支](https://github.com/randgun/sglang/tree/dsv41-perf-1202) 提交了以下改动，部分由同事整合。

- **Attention**。我把分页 C1 Index-K、直接读写环形缓存（[#165](https://github.com/randgun/sglang/pull/165)）、QW 融合（[#166](https://github.com/randgun/sglang/pull/166)）和跨层复用（[#169](https://github.com/randgun/sglang/pull/169)）整合进 [#156](https://github.com/randgun/sglang/pull/156)，同事在 [#186](https://github.com/randgun/sglang/pull/186) 中沿用了这组改动。
- **草稿模型 KV**。我在 [#167](https://github.com/randgun/sglang/pull/167) 中直接计算 SWA 物理槽位。同事还把我在 [sglang1 #1](https://github.com/BourneSun0527/sglang1/pull/1) 中做的静态校验和 528 字节 KV 写回优化移入 [#188](https://github.com/randgun/sglang/pull/188)。[提交记录](https://github.com/randgun/sglang/commit/4c904405ed9b726a116f38920fdae3e2f90edae3)
- **压测路由**。我在 [sglang1 #12](https://github.com/BourneSun0527/sglang1/pull/12) 中把模拟轮转路由融合进 MegaGate，同事在 [#194](https://github.com/randgun/sglang/pull/194) 中集成了这项改动。

[更多 1202 分支贡献](https://github.com/randgun/sglang/pulls?q=is%3Apr+is%3Amerged+author%3AAkiYangDev+base%3Adsv41-perf-1202)

</details>

<a id="vision"></a>

## DeepSeek V4.1 Flash · 多模态推理

我把昇腾多模态支持拆成三个 PR，分别处理[图像输入与分块 Prefill](https://github.com/sgl-project/sglang/pull/59860)、[多图打包与跨卡并行](https://github.com/sgl-project/sglang/pull/62102)、[算子融合与图回放](https://github.com/sgl-project/sglang/pull/62103)。[设计说明](https://github.com/AkiYangDev/sglang/issues/48)从一张图如何变成 token 序列讲起。

### 四卡服务 · 显存、排队与吞吐

**Engram 每卡省下 5.73 GiB 显存**。在 4 张昇腾 950DT 上部署 DeepSeek V4.1 Flash 1214 时，Engram 的 FP8 编码已放在主存，每张卡仍保留一份完整的量化尺度。我在 [#62265](https://github.com/sgl-project/sglang/pull/62265) 中把两者放进同一行，一次取回。抓图后，四张卡至少各有 **7.24 GiB** 空闲显存，优化前最低为 **1.51 GiB**。主存池从 184 增至 208 GiB，622 个 token 的查表与反量化耗时中位数从 289 增至 340 µs。两种布局下，117 对请求返回的文本逐一相同。

**混合图文请求**。以下三组都把量化尺度放在主存，采用 TP4、EP4 和注意力 DP4。8 个客户端混发单图和三图请求，输出 128、512 或 1,024 个 token。每组 336 条，零失败、无前缀命中。首段延迟从发出请求算到收到第一段非空文本。

<p align="center">
  <picture>
    <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="assets/vision-serving-zh-mobile-dark.svg" />
    <source media="(max-width: 600px)" srcset="assets/vision-serving-zh-mobile-light.svg" />
    <source media="(prefers-color-scheme: dark)" srcset="assets/vision-serving-zh-dark.svg" />
    <img src="assets/vision-serving-zh-light.svg" width="100%" alt="四卡混合请求，原配置、扩容、扩容后用 MC² 解码。首段延迟 P95 分别为 7.59、0.80、0.83 秒，整机输出吞吐分别为 338.39、366.46、415.30 tok/s。" />
  </picture>
</p>

1. [减少排队](https://github.com/AkiYangDev/sglang/issues/51#issuecomment-8135917703)。我把每个 DP rank 的并发上限从 2 调到 4，KV 池从 8,192 扩到 16,384 个 token，解码图覆盖的批量从 1–2 扩到 1–4。首段等待超过 5 秒的请求从 **32 条降至 0 条**。
2. [加快解码](https://github.com/AkiYangDev/sglang/issues/51#issuecomment-8136683383)。在扩容配置上，Prefill 继续用 MegaMoE，Decode 改用 MC²，每个 rank 的 dispatch 容量设为 4。四卡输出吞吐再提高 **13.33%**。

<details>
<summary>固定路由长输出对照 · 84 GiB 显存预算下的四路并发</summary>

**固定路由**。[六组长输出测试](https://github.com/AkiYangDev/sglang/issues/51#issuecomment-8136683383)覆盖三种输入长度（427、1,258、2,553 个 token）和两档并发（4、8），每种配置共 108 条，每条输出 1,024 个 token。改用 MC² 解码后，整机输出吞吐从 393.74 提高到 **457.22 tok/s（+16.12%）**，请求 TPOT 中位数从 15.54 降至 **13.23 ms**。

**共享 KV 池**。我另在 [4 张 96 GiB 的 950DT 上各预留 12 GiB](https://github.com/AkiYangDev/sglang/issues/76)，用注意力 TP4、DP1 做限容短测。四条单图请求同时发出，每条输入 4,096、输出 1,024 个 token，合计需要 20,480 个位置。我保持单请求上下文上限为 8,192，把共享 KV 池从 8,192 扩到 21,504 个位置。日志里原先 1 条解码、3 条排队，扩容后 4 条同时解码。最慢一条的首段延迟从 40.15 秒降至三轮复测的 **2.93–2.96 秒**。

</details>

### 八卡服务 · 首段延迟

我在同一台八卡昇腾 950DT 上[对比了三组配置](https://github.com/AkiYangDev/sglang/issues/50)，包括拆分前的 SGLang 默认调度、调优后的调度和 vLLM Ascend。每组完成 400 条请求，零失败。固定输出 16 个 token，关闭投机解码、前缀复用和跨请求图像缓存。TTFT 从发出请求计到收到首段非空内容。

<p align="center">
  <picture>
    <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="assets/vision-ttft-zh-mobile-dark.svg" />
    <source media="(max-width: 600px)" srcset="assets/vision-ttft-zh-mobile-light.svg" />
    <source media="(prefers-color-scheme: dark)" srcset="assets/vision-ttft-zh-dark.svg" />
    <img src="assets/vision-ttft-zh-light.svg" width="100%" alt="并发 8，单图与三张小图的首段延迟 P50。SGLang 默认 526.39 和 573.10 ms，调优后 240.43 和 274.62 ms，vLLM Ascend 502.64 和 624.59 ms。" />
  </picture>
</p>

我调整了两个调度选项，让各卡尽量在同一轮处理图像，并在下一批提交前先返回 Prefill 结果。相对 SGLang 默认设置，8 并发下六种输入的 TTFT P50 降低 **44.5%–54.3%**。单并发时首段也更早到达，但整段回答的 E2E P50 增加了 **5.5%–13.9%**。

### 视觉编码与缓存

<table>
  <tr>
    <th align="left" width="196">方向与证据</th>
    <th align="left" width="650">实现与验证</th>
  </tr>
  <tr>
    <td><a href="https://github.com/sgl-project/sglang/pull/62102">多卡协作</a></td>
    <td>各卡先核对未命中的图片和顺序。计划一致时，按整图或查询行分工，最后还原顺序。缓存状态不一致时，各卡独立编码，避免部分卡进入集合通信后一直等待。</td>
  </tr>
  <tr>
    <td><a href="https://github.com/sgl-project/sgl-kernel-npu/pull/1291">BF16 视觉算子</a></td>
    <td>在 910C 上融合残差相加和 RMSNorm，保留 BF16 舍入位置。TP4、574 × 424 JPEG，32 个视觉块中的残差更新从 192 次启动降到 64 次，图像字节到嵌入的 P50 从 <b>19.01 降至 17.41 ms</b>。</td>
  </tr>
  <tr>
    <td><a href="https://github.com/sgl-project/sglang/pull/62103">并行图回放</a></td>
    <td>在 910C 上跑 TP2，开启融合与图回放后，64 × 64 网格从设备端 patch 到视觉嵌入的 P50 从 <b>44.45 降至 35.24 ms</b>。统计 rank 0 第 8 至 15 次调用。在 950DT 上，我用全部 266 个视觉权重张量验证 TP2、TP4、TP8。每个 rank 的 192 次调用都与本地逐图编码完全一致。</td>
  </tr>
  <tr>
    <td><a href="https://github.com/sgl-project/sglang/pull/61359">图像占位符</a></td>
    <td>我直接从 token ID 定位并展开图像占位符，省去整段文本解码。单张 H20-3e、32K 输入、单图、关闭预处理缓存时，从多模态预处理到生成视觉嵌入，耗时从 <b>40.48 降至 33.25 ms</b>。</td>
  </tr>
  <tr>
    <td><a href="https://github.com/sgl-project/sglang/pull/60711">图像缓存</a></td>
    <td>直接缓存原始字节，省去 BF16 往返转换。在 H20 上用 Rust 预处理，第二次请求触发缓存写入。同一张 2400 × 1700 PNG 的视觉处理 P50 从 <b>161.35 降至 105.47 ms</b>。</td>
  </tr>
</table>

[910C 单图并行实测](https://github.com/AkiYangDev/sglang/issues/49) · [双图打包逐项对照](https://github.com/AkiYangDev/sglang/issues/41) · [减少 Prefill 缓存查询](https://github.com/sgl-project/sglang/pull/61358)

<a id="npu-kernels"></a>

## 昇腾 NPU 算子开发与性能优化

### DeepGEMM · 从路由到共享专家

我在 [SGLang #61681](https://github.com/sgl-project/sglang/pull/61681) 中为 AscendOps 接入 MegaGate 和 MegaMoE。前者合并路由投影与 TopK，后者在同一次调用中计算路由专家和共享专家。长提示词分块复用工作区，已完成本地计算的卡继续参与其他卡的通信。我还复用了已注册的参数存储，单独对比改动前后，抓图后八卡中的最小可用显存增加了 **1.07 GiB**。[实现图解](https://github.com/AkiYangDev/sglang/issues/67)

我用 DeepSeek V4.1 Flash 1214 在 8 张昇腾 950 上对比主线 CANN 路径和同时开启两项优化的配置。每种长度各测 12 批，每批 16 条相同种子的随机请求，均完成且无缓存命中。按整轮总 token 数和总耗时计算。

<table>
  <tr>
    <th align="left" width="196">输入 / 输出 token</th>
    <th align="left" width="650">主线 → 优化后 · 八卡整轮吞吐与服务端平均延迟</th>
  </tr>
  <tr>
    <td><b>256 / 1</b></td>
    <td>输入 5,393.95 → 5,951.03 tok/s <b>(+10.33%)</b> · E2E 649.57 → 580.18 ms</td>
  </tr>
  <tr>
    <td><b>2,048 / 1</b></td>
    <td>输入 5,712.49 → 6,462.62 tok/s <b>(+13.13%)</b> · E2E 4,336.93 → 3,868.78 ms</td>
  </tr>
  <tr>
    <td><b>256 / 128</b></td>
    <td>输出 730.94 → 773.50 tok/s <b>(+5.82%)</b> · E2E 2,794.57 → 2,638.80 ms</td>
  </tr>
</table>

我另用 16 条输入 256、输出 64 的请求采集时间线。10 步 Decode 中，每卡的 MoE 区间内设备任务从 5,210 个减至 2,410 个。按八卡 3,200 个层区间统计，从 RMSNorm 结束到 MhcPost 开始的平均耗时从 **223.09 降至 196.41 µs**。组合配置另测 GPQA Diamond，单次作答正确 **184/198（92.93%）**，无截断或请求错误。

### MegaMoE · 共享专家调度与融合

<p align="center">
  <picture>
    <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="assets/mega-rows-zh-mobile-dark.svg" />
    <source media="(max-width: 600px)" srcset="assets/mega-rows-zh-mobile-light.svg" />
    <source media="(prefers-color-scheme: dark)" srcset="assets/mega-rows-zh-dark.svg" />
    <img src="assets/mega-rows-zh-light.svg" width="100%" alt="相对首版 PR，缩短首批共享专家 Linear1 计算后，每卡 4,096 行的两组对照耗时下降 0.91% 和 0.93%，8,192 行下降 1.11%，各卡行数不同时下降 4.14%。" />
  </picture>
</p>

<table>
  <tr>
    <th align="left" width="156">方向</th>
    <th align="left" width="530">改动与实测</th>
    <th align="left" width="160">PR</th>
  </tr>
  <tr>
    <td><b>共享专家调度</b></td>
    <td>在 Deep<wbr>GEMM-Ascend 中按行组交付共享专家结果，让 Combine 提前开始，再缩短首批 Linear1 计算。8 张 950DT、EP8、各卡输入行数不等时，相对首版 PR，MegaMoE 单算子耗时中位数从 3.06905 降到 2.94198 ms（<b>−4.14%</b>），8 卡 BF16 输出逐比特一致。</td>
    <td>Deep<wbr>GEMM <a href="https://github.com/deepseek-ai/DeepGEMM-Ascend/pull/51">#51</a></td>
  </tr>
  <tr>
    <td><b>共享专家量化</b></td>
    <td>为 MegaMoE 增加可选参数 <code>shared_<wbr>input=<wbr>(x, sf)</code>。FP8 共享专家和 FP4 路由专家可以分别量化同一批输入，各自使用独立的缩放因子。</td>
    <td>Deep<wbr>GEMM <a href="https://github.com/deepseek-ai/DeepGEMM-Ascend/pull/50">#50</a></td>
  </tr>
  <tr>
    <td><b>FP8 × FP4</b></td>
    <td>在 sgl-kernel-npu 中适配 Deep<wbr>GEMM-Ascend 的 MegaMoE，支持 EP8 下的 FP8 输入、FP4 路由专家和 FP8 共享专家。两个入口在 64 种路由掩码和主模型 → 草稿模型 → 主模型切换中均与 CPU 参考一致。</td>
    <td>sgl-kernel-npu <a href="https://github.com/sgl-project/sgl-kernel-npu/pull/1235">#1235</a></td>
  </tr>
  <tr>
    <td><b>共享专家融合</b></td>
    <td>将共享专家与路由专家合并执行。8 张 950DT 的整模测试中，每条请求新算 4K token 时，Prefill 吞吐提高 <b>2.84%</b>，两轮固定输入 Decode 吞吐分别提高 <b>6.54%</b> 和 <b>7.87%</b>。</td>
    <td>randgun <a href="https://github.com/randgun/sglang/pull/41">#41</a> <a href="https://github.com/randgun/sglang/pull/57">#57</a></td>
  </tr>
  <tr>
    <td><b>28 核 EP8</b></td>
    <td>我用 MTE 实现单机八卡通信，支持在第二次矩阵乘后按路由权重累加。低延迟模式启用 20 核，常规模式启用 28 核。两种模式共 <b>40 组用例</b>，8 个 rank 的 BF16 输出均与 CPU 参考逐元素一致。</td>
    <td>Deep<wbr>GEMM-pub <a href="https://github.com/baimangmang3/DeepGEMM-Ascend-public/pull/65">#65</a></td>
  </tr>
  <tr>
    <td><b>共享专家侧流</b></td>
    <td>我用待处理事件记录 DeepEP 共享专家的同步状态。常规路径在合并结果前等待，可分段 CUDA 图在切回 eager 前等待并清除事件。CPU 测试的 128 组输出和调用顺序均与原实现一致，换用昇腾 950 的流和事件后，128 组输出也全部一致。</td>
    <td>SGLang <a href="https://github.com/sgl-project/sglang/pull/62413">#62413</a></td>
  </tr>
</table>

**CANN 与 DeepGEMM 的单算子对照**。我在 [28 核设备上做了八卡 EP8 回放](https://github.com/AkiYangDev/sglang/issues/40)。两边都融合共享专家时，主模型每卡 72 行，CANN 耗时更短。每卡 288 和 432 行时，DeepGEMM 分别省时 **7.93%** 和 **10.48%**。固定 288 行的共享专家输入，改用路由后置加权后，DeepGEMM 与 CANN 输出的相对 L2 差异从 **3.55% 降到 0.23%**。

### DeepGEMM-Ascend · 路由、矩阵乘与注意力索引

我在 [sgl-kernel-npu #1252](https://github.com/sgl-project/sgl-kernel-npu/pull/1252) 中接入了 **5 个可独立调用的接口**。模型无需启用整套 MegaMoE，就能使用 BF16 MegaGate、普通与分组 GEMM、逐注意力头投影，以及连续和分页两种 MQA 打分接口。

在 28 核昇腾 950DT 上，独立构建和集成 MegaMoE 的两个版本都通过了 **39 项单卡测试**。集成版还通过了 **6 项八卡 EP8 测试**。

我为 DeepGEMM 增加了[完整 wheel 构建选项](https://github.com/baimangmang3/DeepGEMM-Ascend-public/pull/66)，并在 [sgl-kernel-npu](https://github.com/sgl-project/sgl-kernel-npu/pull/1283) 中为 CANN 9.2 和 9.3 分别打包。在 AArch64 上，我用同一份去掉 SYRK 的 9.2 wheel 验证两个运行时，MegaGate 的 TopK ID 均与参考一致，八卡共享专家 MegaMoE 的 BF16 输出逐元素匹配。

### 稀疏注意力、采样与运行时

<p align="center">
  <picture>
    <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="assets/topk-control-zh-mobile-dark.svg" />
    <source media="(max-width: 600px)" srcset="assets/topk-control-zh-mobile-light.svg" />
    <source media="(prefers-color-scheme: dark)" srcset="assets/topk-control-zh-dark.svg" />
    <img src="assets/topk-control-zh-light.svg" width="100%" alt="旧版选页算子下，开关融合对比有 65 条首 token 相同，两次关闭融合也只有 68 条相同。修复选页后，开关融合的 80 条首 token 和全词表 logits 全部一致。" />
  </picture>
</p>

我分别开启和关闭共享专家融合，逐层回放得到的 MoE 输出完全一致。但把融合关闭后，整模连跑两次，仍有 12 条请求的首 token 不同。我追到稀疏注意力的 TopK 选择算子。当多个候选在 Top-512 截止位置的 BF16 分数相同，剩余名额又不足时，页面遍历顺序决定了哪些 token 入选。稳定遍历顺序后，再对比融合前后的结果，**80 条请求的首 token 和全词表 logits 全部逐比特一致**。

<table>
  <tr>
    <th align="left" width="156">方向</th>
    <th align="left" width="530">改动与实测</th>
    <th align="left" width="160">PR</th>
  </tr>
  <tr>
    <td><b>QLI TopK 确定性</b></td>
    <td>将排序种子的标量读取改为一次 32 字节对齐的 MTE2 搬运。两组各 4,096 行的回放中，选页漂移从 <b>995 和 1,058 行降至 0</b>，算子耗时分别增加 0.34% 和 0.28%。另做两轮 8 卡 Prefill，768 条请求首 token 全部一致，抽取的 256 组全词表 FP32 logits 逐位一致。</td>
    <td>Kernel <a href="https://github.com/sgl-project/sgl-kernel-npu/pull/1146">#1146</a></td>
  </tr>
  <tr>
    <td><b>DSpark 贪心采样</b></td>
    <td>将 Greedy Markov 采样的分块扩大到 4,096 个元素。词表大小为 129,280 时，每行局部结果从 127 个减至 32 个。算子回放中位耗时在 BS8 下从 <b>26.65 降至 19.86 µs</b>，BS256 下从 <b>581.04 降至 329.55 µs</b>。6 档批量的 token ID 全部一致。</td>
    <td>Kernel <a href="https://github.com/sgl-project/sgl-kernel-npu/pull/1181">#1181</a></td>
  </tr>
  <tr>
    <td><b>Engram 缩放因子解码</b></td>
    <td>解码 E8M0 时，32 位张量的移位触发了 64 位算子。我改用单个 int32 缓冲区构造 FP32 位模式。单张 950DT、25,728 × 24 × 8 输入下，单次解码耗时中位数从 <b>57.32 ms 降至 80.66 µs</b>，全部 256 个字节值逐位匹配。</td>
    <td>SGLang <a href="https://github.com/sgl-project/sglang/pull/53702">#53702</a></td>
  </tr>
  <tr>
    <td><b>CANN<wbr>Bot-DSL 接入</b></td>
    <td>我参与将 DeepSeek V4.1 的 4 个计算算子和 3 个元数据算子迁入 sgl-kernel-npu 并接入 SGLang。随后我给 7 个公开接口和注册名统一加上 <code>_dsl</code> 后缀，避免与调用方式不同的 CANN 算子重名。</td>
    <td>Kernel <a href="https://github.com/sgl-project/sgl-kernel-npu/pull/964">#964</a> <a href="https://github.com/sgl-project/sgl-kernel-npu/pull/1012">#1012</a><br />SGLang <a href="https://github.com/sgl-project/sglang/pull/47660">#47660</a></td>
  </tr>
</table>

[更多 Ascend/sglang 贡献](https://github.com/Ascend/sglang/pulls?q=is%3Apr+is%3Amerged+author%3AAkiYangDev)

<a id="issues"></a>

## 我在 SGLang 发现的问题

<table>
  <tr>
    <th align="left" width="196">Issue / PR</th>
    <th align="left" width="650">复现与定位</th>
  </tr>
  <tr>
    <td><b>图像预算</b><br /><sub><a href="https://github.com/sgl-project/sglang/issues/62107">#62107</a> → <a href="https://github.com/sgl-project/sglang/pull/62108">#62108</a></sub></td>
    <td>我发现 48 × 72 网格的 3,456 个图块被低估成 1,608 个。改用真实网格计数后，CPU 回放中的 12 张图按 38,016 和 3,456 个图块分批，分别满足 40,960 的上限。</td>
  </tr>
  <tr>
    <td><b>长输入校验</b><br /><sub><a href="https://github.com/sgl-project/sglang/issues/61880">#61880</a> → <a href="https://github.com/sgl-project/sglang/pull/53718">#53718</a></sub></td>
    <td>8 张 H20-3e 上，128K 输入仅 256 个 token 未命中缓存，服务仍逐个调用 Python 函数校验全部 ID。我保留完整校验，内联整数检查。48 对请求的首 token 延迟均下降，配对差值中位数为 <b>9.98 ms</b>。</td>
  </tr>
  <tr>
    <td><b>调度复杂度</b><br /><sub><a href="https://github.com/sgl-project/sglang/issues/62087">#62087</a></sub></td>
    <td>开启 <code>ignore_<wbr>eos</code> 后，每接纳一条请求就重复扫描已选请求。CPU 回放中，一轮接纳 512 条短请求，触发 <b>263,168 次</b>长度检查。</td>
  </tr>
  <tr>
    <td><b>流式响应</b><br /><sub><a href="https://github.com/sgl-project/sglang/issues/62105">#62105</a></sub></td>
    <td>我在 CPU 上复现了请求 ID 与路由专家错配。只交换前两条结果的到达顺序，第三条请求 ID 对应的专家列表就变了。</td>
  </tr>
  <tr>
    <td><b>请求路由</b><br /><sub><a href="https://github.com/sgl-project/sglang/issues/62086">#62086</a></sub></td>
    <td>两条请求各需 36 个 token。开启响应详情后，路由器把整批当成一条序列，错误地从 64 token 的短上下文组切换到 128 token 组。</td>
  </tr>
  <tr>
    <td><b>EPLB 统计</b><br /><sub><a href="https://github.com/sgl-project/sglang/issues/48603">#48603</a> → <a href="https://github.com/sgl-project/sglang/pull/48751">#48751</a></sub></td>
    <td>我发现主模型的 200 条负载记录中，<b>100 条是草稿模型写入的空记录</b>。排除这些写入后，200 条都来自主模型。</td>
  </tr>
  <tr>
    <td><b>DSpark 编译</b><br /><sub><a href="https://github.com/sgl-project/sglang/issues/59822">#59822</a> → <a href="https://github.com/sgl-project/sglang/pull/59599">#59599</a></sub></td>
    <td>在 H20、A100 和 T4 上各预热一种批量，再依次运行 13 种更小的批量。三款 GPU 的滑窗提交算子均从 <b>14 份编译产物减到 1 份</b>，含预热。</td>
  </tr>
</table>

<details>
<summary>更多排查 · KV 卸载、压测客户端与文本编解码</summary>

<table>
  <tr>
    <th align="left" width="196">Issue / PR</th>
    <th align="left" width="650">复现与定位</th>
  </tr>
  <tr>
    <td><b>KV 卸载</b><br /><sub><a href="https://github.com/sgl-project/sglang/issues/53749">#53749</a></sub></td>
    <td>我发现 Decode 端还没攒够一个写入步长，就先复制了整段 128K 输入。把长度检查提前后，独立回放中单次调用的 Python 分配峰值从约 <b>1 MiB 降至 96 B</b>。</td>
  </tr>
  <tr>
    <td><b>压测客户端</b><br /><sub><a href="https://github.com/sgl-project/sglang/issues/53747">#53747</a> → <a href="https://github.com/sgl-project/sglang/pull/53726">#53726</a></sub></td>
    <td>128 条请求共享 128K 前缀，客户端却逐条复制 token ID。复用列表后，数据准备阶段私有内存增量从 <b>138.21 降至 10.75 MiB</b>。在 <a href="https://github.com/sgl-project/sglang/pull/53762">HiCache 压测</a>中，64 条请求各输入 70,000 个 token，指定 100% 共享前缀后，客户端只需保留一份 ID 列表。</td>
  </tr>
  <tr>
    <td><b>文本编码</b><br /><sub><a href="https://github.com/sgl-project/sglang/issues/53748">#53748</a> → <a href="https://github.com/sgl-project/sglang/pull/53760">#53760</a></sub></td>
    <td>我发现每组相同的纯前缀文本被反复编码。32 条请求共享 32K 前缀时，首轮文本编码从 32 次降到 1 次。</td>
  </tr>
  <tr>
    <td><b>反分词接口</b><br /><sub><a href="https://github.com/sgl-project/sglang/issues/53759">#53759</a> → <a href="https://github.com/sgl-project/sglang/pull/53757">#53757</a></sub></td>
    <td>移除对已解析 token ID 的重复检查和复制。单条 128K 输入，Python 处理耗时从 24.54 降至 17.40 ms。</td>
  </tr>
</table>

<a href="https://github.com/sgl-project/sglang/issues/59668">SSE 事件名导致压测预热失败</a> · <a href="https://github.com/sgl-project/sglang/issues/59681">URL 中的撇号导致引用错页</a>

</details>

<a id="host-and-runtime"></a>

## InferRSI · 推理评测与结果复核

我在 InferRSI 提交了 [**18 个 Issue**](https://github.com/InferMatrixLab/InferRSI/issues?q=is%3Aissue+author%3AAkiYangDev) 和 [**11 个修复 PR**](https://github.com/InferMatrixLab/InferRSI/pulls?q=is%3Apr+author%3AAkiYangDev)，[**修复均已合入**](https://github.com/InferMatrixLab/InferRSI/pulls?q=is%3Apr+is%3Amerged+author%3AAkiYangDev)。我根据每条请求的时间戳复核吞吐，用本地回放复现误判，再把触发条件写成回归测试。

### 吞吐与投机解码指标

**DeepSeek V4.1 Flash**。我根据 [Case 23 的公开请求记录](https://github.com/InferMatrixLab/InferRSI/issues/1762)，复算了稳态吞吐和整轮吞吐。每轮 576 条请求，并发 216，输入 128K、输出 1K。每轮按 8 张 Decode 卡折算单卡吞吐，表中列出每种配置两轮的中位数。

<table>
  <tr>
    <th align="left" width="196">每卡输出吞吐</th>
    <th align="left" width="650">基线 → 优化后 · 统计范围</th>
  </tr>
  <tr>
    <td>稳态窗口<br /><b>+20.80%</b></td>
    <td><b>1,132.92 → 1,368.54 tok/s</b>。AISBench 计入窗口内发起的 360 条请求的全部输出，其中 216 条在窗口结束后才完成。</td>
  </tr>
  <tr>
    <td>整轮测试<br /><b>+6.16%</b></td>
    <td><b>918.53 → 975.16 tok/s</b>。从首条请求发出计时，直到最后一条完成，计入全部 576 条请求的输出。</td>
  </tr>
</table>

我建议在稳态结果旁列出整轮耗时和吞吐，方便估算一批请求需要跑多久。

**投机解码接受率**。我在 [#1725](https://github.com/InferMatrixLab/InferRSI/issues/1725) 用算例说明了为什么要统计草稿模型实际生成的 token 数。假设每轮平均接受量从 1.2 增至 1.5 个 token，草稿长度保持 2 时，接受率从 60% 升到 **75%**。若草稿长度增至 3，接受率反而降到 **50%**。

<details>
<summary>Qwen4 P/D 回放 · 两条请求都更晚完成，Decode 吞吐为何提高了 54.24%？</summary>

在 [Qwen4 P/D 的 CPU 回放](https://github.com/InferMatrixLab/InferRSI/issues/1684)中，我让两条请求同时发出，各输出 32 个 token。只改时间戳，两条请求都更晚完成，**Decode 吞吐却提高了 54.24%**。首 token 晚了 250 ms，末 token 只晚了 35.5 ms，Decode 计时窗口反而缩短。按请求发出到计时结束的全程计算，**输出吞吐下降了 4.69%**。

<p align="center">
  <picture>
    <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="assets/timing-zh-mobile-dark.svg" />
    <source media="(max-width: 600px)" srcset="assets/timing-zh-mobile-light.svg" />
    <source media="(prefers-color-scheme: dark)" srcset="assets/timing-zh-dark.svg" />
    <img src="assets/timing-zh-light.svg" width="100%" alt="Decode 时间从 610 降到 395.5 ms，全程时间从 721 增至 756.5 ms。" />
  </picture>
</p>

</details>

### 性能计量与请求采集

<table>
  <tr>
    <th align="left" width="196">Issue → PR</th>
    <th align="left" width="650">问题与修复</th>
  </tr>
  <tr>
    <td><b>TPOT 误判</b><br /><sub><a href="https://github.com/InferMatrixLab/InferRSI/issues/1716">#1716</a> → <a href="https://github.com/InferMatrixLab/InferRSI/pull/1722">#1722</a></sub></td>
    <td>固定首尾 token 间隔为 280 ms。请求最多生成 128 个 token，服务端上报 129 个时，TPOT 从 <b>2.2047 降到 2.1875 ms/token</b>，评测误判为满足 2.2 ms/token 的上限。我让采集器拒绝超限计数，回放时将结果标为无法判定。</td>
  </tr>
  <tr>
    <td><b>吞吐计时</b><br /><sub><a href="https://github.com/InferMatrixLab/InferRSI/issues/1686">#1686</a> → <a href="https://github.com/InferMatrixLab/InferRSI/pull/1703">#1703</a></sub></td>
    <td>工作线程写 JSON 时，排队的请求也在等。我把写盘移到计时和指标采集结束后，避免磁盘延迟干扰吞吐。</td>
  </tr>
  <tr>
    <td><b>达标判定</b><br /><sub><a href="https://github.com/InferMatrixLab/InferRSI/issues/1711">#1711</a> → <a href="https://github.com/InferMatrixLab/InferRSI/pull/1719">#1719</a><br /><a href="https://github.com/InferMatrixLab/InferRSI/issues/1699">#1699</a> → <a href="https://github.com/InferMatrixLab/InferRSI/pull/1704">#1704</a></sub></td>
    <td>输出量相同，Decode 从 13.2 s 缩到 12 s，吞吐恰好提高 <b>10%</b>，却因舍入误差未达标。我修正了吞吐和延迟的边界判定，并用相差 1 ns 的样本验证吞吐门槛。</td>
  </tr>
  <tr>
    <td><b>本地压测</b><br /><sub><a href="https://github.com/InferMatrixLab/InferRSI/issues/1715">#1715</a> → <a href="https://github.com/InferMatrixLab/InferRSI/pull/1721">#1721</a></sub></td>
    <td>健康检查通过，正式请求却被转发到代理。我统一了探测、分词和推理请求的代理规则。两种分词模式各发 7 条请求，全部直连成功。</td>
  </tr>
</table>

### 生成质量与响应完整性

<table>
  <tr>
    <th align="left" width="196">Issue → PR</th>
    <th align="left" width="650">问题与修复</th>
  </tr>
  <tr>
    <td><b>流式响应</b><br /><sub><a href="https://github.com/InferMatrixLab/InferRSI/issues/1717">#1717</a> → <a href="https://github.com/InferMatrixLab/InferRSI/pull/1723">#1723</a></sub></td>
    <td>同一条回复先报 <code>length</code> 再报 <code>stop</code>，截断就被当成正常结束。我让 Qwen4 的 TTFT 和 P/D 采集器检查同一候选的结束原因，发现冲突就记录两者并判请求失败。</td>
  </tr>
  <tr>
    <td><b>语音合成</b><br /><sub><a href="https://github.com/InferMatrixLab/InferRSI/issues/1712">#1712</a> → <a href="https://github.com/InferMatrixLab/InferRSI/pull/1720">#1720</a></sub></td>
    <td>12 条请求中有 1 条返回了有效音频却以超时结束，评测仍给出加速比。我将末尾事件中的 <code>stop</code> 作为正常结束的必要条件。超时请求在采集时记为失败，回放时不再给出加速比。</td>
  </tr>
  <tr>
    <td><b>语音离线评测</b><br /><sub><a href="https://github.com/InferMatrixLab/InferRSI/issues/1713">#1713</a> · <a href="https://github.com/InferMatrixLab/InferRSI/issues/1714">#1714</a><br />→ <a href="https://github.com/InferMatrixLab/InferRSI/pull/1729">#1729</a></sub></td>
    <td>我修复了 WAV 文件截断时评测直接退出的问题。用合成音频测试，<b>196 个截断样例</b>均返回“无法判定”，恢复文件后全部通过。我还修正了时长偏差恰好为 5% 或实时因子恰好改善 10% 时的误判。</td>
  </tr>
  <tr>
    <td><b>长文本检索</b><br /><sub><a href="https://github.com/InferMatrixLab/InferRSI/issues/1698">#1698</a> → <a href="https://github.com/InferMatrixLab/InferRSI/pull/1705">#1705</a><br /><a href="https://github.com/InferMatrixLab/InferRSI/issues/1710">#1710</a> → <a href="https://github.com/InferMatrixLab/InferRSI/pull/1718">#1718</a></sub></td>
    <td>6 个确认码中有 1 个多了字符，旧规则仍判满分。我在 P/D 和 TTFT 的采集与回放中统一了完整匹配规则，得分从 <b>6/6 变为 5/6</b>，紧邻中文的正确答案仍能命中。</td>
  </tr>
  <tr>
    <td><b>重复生成</b><br /><sub><a href="https://github.com/InferMatrixLab/InferRSI/issues/1688">#1688</a> → <a href="https://github.com/InferMatrixLab/InferRSI/pull/1701">#1701</a></sub></td>
    <td>把 <code>repeat</code> 连写 32 次，5-gram 检查给出的重复率为零。我补充了周期检测，同一合成样本的重复率变为 <b>96.88%</b>。另取 128 条真实输出对照，新旧评分一致。</td>
  </tr>
</table>

<details>
<summary>代码评审与复现 · 归档校验、MTP 计数器与 TTFT P95</summary>

<table>
  <tr>
    <th align="left" width="196">评审 / Issue</th>
    <th align="left" width="650">复现结果</th>
  </tr>
  <tr>
    <td><b>运行标识校验</b><br /><sub><a href="https://github.com/InferMatrixLab/InferRSI/pull/1689#discussion_r4998017333">评审 #1689</a></sub></td>
    <td>评审 DeepSeek V4.1 Flash 的归档校验脚本时，我用 1,280 条合成记录复现了漏检。一次运行的 ID 与汇总组重名，整轮 <b>128 条</b>记录就被覆盖，校验仍通过。我验证了在汇总前核对运行 ID 集合的修复方案。</td>
  </tr>
  <tr>
    <td><b>计数器缺失</b><br /><sub><a href="https://github.com/InferMatrixLab/InferRSI/issues/1681">#1681</a> · <a href="https://github.com/InferMatrixLab/InferRSI/issues/1700">#1700</a></sub></td>
    <td>在模拟回放中，少一次采样就让 MTP 每轮平均接受量从 1.5 虚增到 11.5。另一个可选计数器缺失时，采集器误判为负增量并中止。</td>
  </tr>
  <tr>
    <td><b>TTFT P95</b><br /><sub><a href="https://github.com/InferMatrixLab/InferRSI/issues/1685">#1685</a></sub></td>
    <td>基线 100 ms，允许增加 15%。候选结果恰好是 115 ms，评测和两处迭代检查却都判定超标。</td>
  </tr>
</table>

</details>

<a id="projects"></a>

## 技术写作

[**LLM Inference Notes**](https://akiyangdev.github.io/llm-inference-notes/) 是我的中文推理技术博客。我从[昇腾上的第一条 DeepSeek 请求](https://akiyangdev.github.io/llm-inference-notes/articles/fundamentals/deepseek-v41-flash-950dt-first-request/)讲起，沿着 SGLang 源码拆解请求调度、KV 缓存和多卡通信。[专题文章](https://akiyangdev.github.io/llm-inference-notes/series/)结合设备时间线和对照实验，讲解 MoE 专家迁移、DSpark 投机解码、128K 长上下文调优和 NPU 算子精度排查。站内也收录了我用于压测复核和性能分析的 [Agent Skills](https://akiyangdev.github.io/llm-inference-notes/skills/)。

- [SGLang 在昇腾上的下一步](https://github.com/AkiYangDev/sglang/issues/31) · 从 GPU 迁移和版本升级的成本，谈到如何用多轮编程请求评估推理性能。
- [专用推理引擎的优势能维持多久？](https://github.com/AkiYangDev/sglang/issues/32) · 对比 DeepInfer、SGLang 和 vLLM，分析模型专用优化与通用框架的取舍。

### SGLang 多模态推理笔记

我在 SGLang 个人仓库里记录了从图像解码到模型生成的实现细节。可以从[一条图文请求的完整过程](https://github.com/AkiYangDev/sglang/issues/57)读起。

| 主题 | 选读 |
| --- | --- |
| 图像与视频 | [从 JPEG 到 NPU](https://github.com/AkiYangDev/sglang/issues/74) · [多图打包与分片](https://github.com/AkiYangDev/sglang/issues/54) · [视频抽帧](https://github.com/AkiYangDev/sglang/issues/70) |
| 调度与容量 | [三层缓存](https://github.com/AkiYangDev/sglang/issues/58) · [显存容量规划](https://github.com/AkiYangDev/sglang/issues/65) · [混合请求长尾](https://github.com/AkiYangDev/sglang/issues/66) |
| 性能与精度 | [算子融合与图回放](https://github.com/AkiYangDev/sglang/issues/55) · [BF16 舍入](https://github.com/AkiYangDev/sglang/issues/56) · [定位 NaN](https://github.com/AkiYangDev/sglang/issues/62) |
| 模型与框架 | [Qwen3-VL 位置编码](https://github.com/AkiYangDev/sglang/issues/69) · [Qwen2-Audio 有效帧](https://github.com/AkiYangDev/sglang/issues/71) · [SGLang 与 vLLM Ascend](https://github.com/AkiYangDev/sglang/issues/63) |
