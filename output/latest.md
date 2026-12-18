# 🚀 vLLM & SGLang 每日更新 — 2026-12-18

> 自动生成于 2026-12-18 07:09 UTC | AI 解读: ✅ 含代码解读

## vllm
## 💡 今日关键词

- **关键词：EC Connector（Encoder Cache Connector，编码器缓存连接器）**
  - 一句话通俗解释：把多模态模型里"图片/视频编码"的结果在多个实例之间共享传输的组件，类似于"把做好的菜直接端给邻居，而不是每家重新下厨"。
  - 为什么社区在关注：今天 20 个 commit 里有 4 个（#57333、#58853、#71675、#75333 相关）都在打磨 EC Connector 的指标、安全校验和并发正确性——说明多模态推理的分布式缓存已经进入"生产级加固"阶段，不再是实验性功能。
  - 对新手意味着什么：如果你在学分布式系统或推理加速，EC Connector 是一个非常好的"真实工业级案例"，它同时涉及网络传输、共享内存、并发状态机和可观测性，学透一个就打通多条技能线。

- **关键词：Batch-Invariant Matmul（批不变矩阵乘法）**
  - 一句话通俗解释：无论 batch 里塞 1 条还是 1000 条请求，同一行输入算出来的浮点结果比特级完全一致，保证推理可复现。
  - 为什么社区在关注：#75082 把 split-K 优化也纳入了 batch 不变约束——说明"高性能"和"确定性"这对矛盾正在被工程化地同时满足，这是大模型推理走向严肃评测/审计的关键一步。
  - 对新手意味着什么：如果你对 GPU kernel 优化感兴趣，这是一个绝佳的"优化不能破坏正确性"的实战教材，比刷 LeetCode 有用得多。

- **关键词：CUDA Graph for Vision Encoder（视觉编码器 CUDA 图捕获）**
  - 一句话通俗解释：把视觉模型前向计算"录制"成一张 GPU 执行图，之后每次复用，省掉大量内核启动开销。
  - 为什么社区在关注：#57379 给 LLaVA-OneVision 加上支持，加上 #75194、#73127 的 `mm_device_do_normalize` 适配——多模态性能优化正在从"语言模型"扩展到"视觉编码器"。
  - 对新手意味着什么：多模态推理的优化空间还很大，这是相对蓝海的切入点，且 CUDA Graph 是每个推理工程师的必修课。

- **关键词：异构硬件适配（XPU / ROCm / AMD）**
  - 一句话通俗解释：让同一份 vLLM 代码能在 Intel XPU、AMD GPU 等非 NVIDIA 硬件上跑起来。
  - 为什么社区在关注：今天有 4 个 commit（#75209、#69044、#75165、#4097c3df、#d3014f5d）专门修 XPU/ROCm 的 kernel、attention backend、pipeline parallel 和 recipe——说明 vLLM 正在认真做"多硬件厂商支持"。
  - 对新手意味着什么：GPU 编程不再等于 CUDA，懂 Triton/oneDNN/ROCm 的工程师正在变稀缺，这是差异化竞争力。

- **关键词：量化配置的精细控制（modules_to_not_convert / QuantizedActivation）**
  - 一句话通俗解释：量化时可以让某些层"不量化"、让激活值"带着量化信息流动"，避免精度损失。
  - 为什么社区在关注：#75403 修 MXFP4 MoE 层忽略 `modules_to_not_convert` 的 bug，#75209 给 XPU 加 `QuantizedActivation` 支持——量化正在从"整模型一刀切"走向"逐层精细控制"。
  - 对新手意味着什么：量化是部署大模型最实用的技能，但真正的难点不是"怎么量化"，而是"哪些层不能量化"，这些 commit 展示了真实工程里的取舍。

---

## 🧪 重要知识点 & 动手实验

- **知识点 1：Batch-Invariant Matmul（批不变矩阵乘法）**
  - **是什么**：让矩阵乘法在任意 batch 大小下，对同一行输入产生比特级相同的结果。普通 GPU matmul 会因 batch 大小不同而改变分块策略（tile 大小、split-K 切分），导致浮点累加顺序变化，结果最后几位不同。
  - **为什么重要**：大模型推理做评测、做回归测试、做 RL 训练时，如果同一输入两次跑出不同 logits，你根本分不清是"模型变了"还是"浮点噪声"。不懂这个坑，你会花几天追一个不存在的 bug。
  - **动手试试**：
    ```python
    import torch
    # 普通 matmul：batch 不同结果可能不同
    torch.manual_seed(0)
    w = torch.randn(4096, 4096, dtype=torch.bfloat16, device="cuda")
    x = torch.randn(8192, 4096, dtype=torch.bfloat16, device="cuda")

    full = x @ w.t()
    for m in [1, 7, 32, 129]:
        part = x[:m] @ w.t()
        same = torch.equal(part, full[:m])
        print(f"m={m}: bit-identical = {same}")

    # 用 vLLM 的 batch-invariant 版本对比
    from vllm.model_executor.determinism.batch_invariant import linear_batch_invariant
    full_bi = linear_batch_invariant(x, w, None)
    for m in [1, 7, 32, 129]:
        part_bi = linear_batch_invariant(x[:m], w, None)
        print(f"m={m} (batch-invariant): bit-identical = {torch.equal(part_bi, full_bi[:m])}")
    ```
  - **预期结果**：普通 `@` 在多数 m 值下 `bit-identical = False`（尤其 m=1 和 m=129 差异明显）；batch-invariant 版本全部 `True`。看到这个差异，你就理解了为什么 #75082 要给 split-K 也加约束——split-K 会改变 K 维累加顺序，是 batch 不变性的"漏网之鱼"。

- **知识点 2：CUDA Graph 捕获视觉编码器**
  - **是什么**：CUDA Graph 是把一串 GPU kernel 调用"录"下来变成一个可复放对象，之后每次执行只需一次 launch，省掉每个 kernel 的 CPU 调度开销。视觉编码器输入尺寸相对固定（比如 729 token 的 tile），特别适合。
  - **为什么重要**：小 batch 场景下 kernel launch 开销可能占到总延迟的 30%+。不懂 CUDA Graph，你优化了半天算子，结果瓶颈在 CPU 调度上。
  - **动手试试**：
    ```python
    import torch
    # 观察 CUDA Graph 对固定 shape 的加速
    model = torch.nn.Sequential(
        *[torch.nn.Linear(1024, 1024).cuda() for _ in range(50)]
    ).eval()
    x = torch.randn(8, 1024, device="cuda")

    # 普通 eager
    import time
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(100):
        y = model(x)
    torch.cuda.synchronize()
    print(f"eager: {(time.perf_counter()-t0)*10:.2f} ms/iter")

    # CUDA Graph
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y_graph = model(x)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(100):
        g.replay()
    torch.cuda.synchronize()
    print(f"graph: {(time.perf_counter()-t0)*10:.2f} ms/iter")
    ```
  - **预期结果**：graph 版本明显更快（小 batch 下差距更明显）。注意 `y_graph` 和 `y` 数值应完全一致。这就解释了 #57379 为什么值得给 LLaVA-OneVision 加支持——视觉 tile 是固定 shape，完美适配。

- **知识点 3：量化中的 `modules_to_not_convert`（哪些层不能量化）**
  - **是什么**：量化配置里的一个白名单/黑名单机制，指定某些层保持原始精度（通常是 sensitive 层如 `lm_head`、第一层、最后一层、MoE 的 router）。
  - **为什么重要**：全模型量化往往精度崩掉，原因就是少数关键层对量化极敏感。#75403 修的 bug 就是 MXFP4 MoE 层忽略了这份名单，导致本该保精度的层被量化了。不懂这个，你量化后的模型可能"能跑但答非所问"。
  - **动手试试**：
    ```python
    # 看一个量化配置长什么样
    from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4Config

    cfg = Mxfp4Config.from_config({
        "modules_to_not_convert": ["lm_head", "model.layers.0.mlp.gate"]
    })
    print("ignored_layers:", cfg.ignored_layers)

    # 检查一个层名是否会被跳过
    from vllm.model_executor.layers.quantization.utils.quant_utils import is_layer_skipped
    for name in ["lm_head", "model.layers.0.mlp.gate", "model.layers.5.mlp.experts"]:
        skipped = is_layer_skipped(prefix=name, ignored_layers=cfg.ignored_layers, fused_mapping={})
        print(f"{name}: skipped={skipped}")
    ```
  - **预期结果**：前两层 `skipped=True`，第三层 `False`。你就理解了 #75403 的逻辑：在 `get_quant_method` 里对 `RoutedExperts` 加一个 `is_layer_skipped` 检查，命中就返回 `UnquantizedFusedMoEMethod`。

- **知识点 4：Pipeline Parallel 中的"延迟接收"陷阱**
  - **是什么**：流水线并行（PP）里，各 stage 之间要传递激活和采样 token。为了重叠通信和计算，可以"延迟接收"（defer recv），但某些设备（CPU、XPU）的广播是阻塞式的，延迟接收会导致死锁。
  - **为什么重要**：#75165 修的就是 XPU 上 PP 挂起。这类 bug 极难复现（只在特定硬件+特定时序下出现），是分布式系统最阴险的一类问题。
  - **动手试试**：
    ```python
    # 模拟"延迟接收"导致的死锁场景（概念演示，不用真跑分布式）
    import threading, queue

    def blocking_broadcast(q, data):
        q.put(data)  # 模拟阻塞式广播：发送方等接收方消费

    def deferred_recv(q, defer):
        if defer:
            # 延迟接收：先做别的事，晚点再取
            import time; time.sleep(2)
        return q.get()

    q = queue.Queue(maxsize=1)
    t1 = threading.Thread(target=blocking_broadcast, args=(q, "activation"))
    t2 = threading.Thread(target=deferred_recv, args=(q, True))
    t1.start(); t2.start()
    t1.join(timeout=5); t2.join(timeout=5)
    print("如果上面卡住/超时，说明延迟接收+阻塞广播会互相等待")
    ```
  - **预期结果**：这个 demo 里因为队列容量 1，发送方不会真的阻塞，但你能直观理解"发送方等接收方、接收方在干别的"这个死锁结构。真实场景（#75165）就是 `can_defer_recv()` 对 XPU 返回了 `True`，应该返回 `False`。

- **知识点 5：NIXL 传输中的 ACK 块数校验（安全边界）**
  - **是什么**：NIXL 是 NVIDIA 的节点间传输库。EC Connector 用它搬编码结果。接收方发 ACK 时带上"我收到了几个块"，发送方必须校验这个数量是否匹配，否则可能被恶意或 bug 干扰导致内存越界/数据损坏。
  - **为什么重要**：#58853 是安全修复——不校验块数，恶意 peer 可以谎报数量，造成越界读写。这是"分布式内存共享"里经典的安全问题。
  - **动手试试**：
    ```python
    # 理解"描述符数量 vs 实际块数"的校验逻辑
    def validate_ack(expected_blocks: int, ack_descriptor_count: int):
        if ack_descriptor_count != expected_blocks:
            raise ValueError(
                f"ACK block count mismatch: expected {expected_blocks}, "
                f"got {ack_descriptor_count}"
            )
        return True

    # 正常情况
    print(validate_ack(4, 4))          # True
    # 异常情况
    try:
        validate_ack(4, 2)             # 谎报
    except ValueError as e:
        print("caught:", e)
    ```
  - **预期结果**：第一行 `True`，第二行打印 `caught: ACK block count mismatch...`。这就对应 #58853 的核心：在 `post_read` 前先校验每个 remote index 是否在 `[0, num_blocks)` 范围内，避免 `make_prepped_xfer` 被喂进越界索引。

---

## 🔥 重要更新

- **#58853 [Security] EC NIXL 读取块数不匹配时失败**：这是一个安全修复，防止恶意 peer 通过谎报 ACK 块数造成越界内存访问。如果你的部署用了 EC Connector + NIXL，务必升级——这是"分布式共享内存"里最危险的攻击面之一。
- **#75082 [Perf] Split-K batch-invariant matmul**：把 split-K 优化也纳入 batch 不变约束，意味着"快"和"可复现"可以兼得。对做评测/RL/审计的团队是刚需，也是 kernel 优化正确性的重要参考。
- **#71675 [Bugfix] 防止迟到通知/ACK 和 NIXL 释放破坏 embedding**：EC Connector 并发状态机的一个深层 bug 修复，涉及"请求已关闭但传输还在飞"的竞态。多模态分布式缓存的可靠性又上了一层。
- **#57379 [Perf] LLaVA-OneVision 视觉编码器 CUDA Graph 支持**：多模态性能优化从语言侧扩展到视觉侧，默认 5120 token 预算覆盖 7 个 729-token tile，是生产级多模态加速的实用更新。

---

## 📋 逐条解读

### 1. [Rust][Metrics] Decode the CUDA graph runtime mode into an enum (#75333)
- **代码层面**：改的是 `rust/src/metrics/src/scheduler/cudagraph.rs`。原来 `CudagraphStats` 里的 `runtime_mode` 是个 `String`（存 `"FULL"`/`"PIECEWISE"`/`"NONE"`），现在改成枚举 `CudagraphRuntimeMode`，带 `Other(String)` 兜底未知值。同时把全局常量 `RUNTIME_MODES` 换成枚举里的 `KNOWN` 数组。
- **新手概念课堂**：用字符串存"模式"就像用便利贴记账——能写但容易写错（`"FULL"` vs `"full"` vs `"Full"`）。改成枚举就像用盖章，编译器帮你检查，还省内存。`Other(String)` 是"预留一个空章"，遇到前端不认识的新模式不会崩，只是不记录。
- **对你有什么影响**：如果你在 Rust 前端看 metrics，CUDA Graph 模式的标签现在更规范、类型安全；遇到未知模式不会 panic，而是安全降级。

### 2. [EC Connector][CPU EC Connector] Add Metrics Collection (#57333)
- **代码层面**：给 CPU EC Connector 加了一整套 Prometheus 指标：`vllm:ec_cpu_encoder_forward_seconds`（编码器前向耗时直方图）、`vllm:ec_cpu_remote_hits_total`/`failures_total`/`retries_total`（远程读命中/失败/重试）、`vllm:ec_cpu_local_fallbacks_total`/`recomputes_total`/`unavailable_requests_total`（本地回退相关）。文档里还给了计算远程读成功率的 PromQL。
- **新手概念课堂**：指标（metrics）就像汽车的仪表盘——你不需要知道发动机每个螺丝怎么转，但需要知道油量、水温、转速。PromQL 就是"仪表盘的查询语言"，比如 `rate(x[5m])` 表示"过去 5 分钟每秒的增量"。
- **对你有什么影响**：部署 CPU EC Connector 后，`/metrics` 端点会多出一堆指标，你可以直接在 Grafana 里画"远程读成功率""本地回退率"，排查"为什么请求变慢了"时不用再靠猜。

### 3. [Bugfix][Model] Load ColQwen3 projection bias instead of dropping it (#73808)
- **代码层面**：ColQwen3 模型加载权重时，projection 层的 bias 被忽略了。修复后正确加载。测试文件 `test_colqwen3.py` 重构，加了和 HuggingFace 参考实现的对比（`_hf_reference_embeddings`），并改成 `float32` + `ATOL=1e-5` 的严格对比。
- **新手概念课堂**：bias（偏置）是线性层 `y = Wx + b` 里的 `b`，就像"起点偏移"。丢掉它，模型输出会整体偏一点——平时看不出来，但检索/打分任务里差一点就可能导致排序错乱。
- **对你有什么影响**：用 ColQwen3 系列模型做文档检索/多模态 embedding 的用户，输出质量会变好，尤其是和 HF 参考实现对齐得更准。

### 4. [Bugfix][Spec Decode][AuxOutput] Disable aux_output_config for draft runner in VllmConfig (#74617)
- **代码层面**：在 `vllm/config/vllm.py` 的 `_verify_aux_output_compatibility` 里加了一个早返回：如果 `model_config.runner_type == "draft"`，直接把 `aux_output_config` 重置为默认（禁用）并 return。因为 draft 模型的 `VllmConfig` 是从 target 模型 `replace()` 出来的，会继承 target 的 aux_output 配置。
- **新手概念课堂**：投机解码（spec decode）里，"draft 模型"是负责猜 token 的小模型，"target 模型"是负责验证的大模型。draft 模型只需要快速猜，不需要跑复杂的辅助输出（aux output）——就像考试时草稿纸不需要写得像正式答卷一样工整。
- **对你有什么影响**：用投机解码 + aux output 组合的用户，不会再因为 draft 模型继承了不该有的配置而报错或浪费算力。

### 5. [MM] Support mm_device_do_normalize for Cohere Compass (#75194)
- **代码层面**：给 `CohereCompassForConditionalGeneration` 加了 `mm_device_do_normalize` 支持（把图像归一化从 CPU 预处理搬到 GPU 上做）。新增测试 `test_cohere_compass.py`，对 `True`/`False` 两种模式做 PPL 对比，还测了 CUDA Graph 场景。
- **新手概念课堂**：图像归一化（normalize）是把像素值从 `[0,255]` 缩放到 `[-1,1]` 之类的操作。在 CPU 上做要搬运大量数据，在 GPU 上做可以省掉一次内存拷贝——就像"在厨房切菜 vs 把菜运到餐厅再切"。
- **对你有什么影响**：部署 Cohere Compass 模型时，开启 `mm_device_do_normalize=True` 可以降低预处理延迟，多模态吞吐会提升。

### 6. [Model][Perf] Add LLaVA-OneVision encoder CUDA graph support (#57379)
- **代码层面**：给 `LlavaOnevisionForConditionalGeneration` 加视觉编码器 CUDA Graph 支持。文档说明默认 `encoder_cudagraph_max_token_budget=5120` 覆盖 7 个 729-token tile；测试里加了 `llava_onevision` 配置，`encoder_cudagraph_token_budgets=[8192]` 覆盖 11 个 tile。示例脚本 `MODELS_SUPPORT_VIT_CUDA_GRAPH` 列表也加上了。
- **新手概念课堂**：视觉编码器处理图像时，会把图像切成固定大小的 tile（比如 729 token 一块）。CUDA Graph 需要固定 shape，所以按"tile 数量"捕获不同图——就像裁缝按 S/M/L 尺码做衣服，而不是每次现量。
- **对你有什么影响**：用 LLaVA-OneVision 做图像/视频推理，开启 `cudagraph_mm_encoder` 后延迟明显下降，尤其是小 batch 场景。

### 7. [Perf][Kernel] Fixed split-K batch-invariant matmul for decode down/o_proj (#75082)
- **代码层面**：`batch_invariant.py` 里的 persistent kernel 加 `SEGMENTS` 参数，让 split-K 路径和两遍路径的 K 维累加顺序一致。测试新增 `test_tuned_split_k_shapes_batch_invariance`，覆盖各种 shape，并验证 split-K 确实改变了结果比特（说明测试有效）。
- **新手概念课堂**：split-K 是把 K 维（内积方向）切成几段，多个线程块并行算再相加——加速了，但浮点加法不满足结合律，`(a+b)+c != a+(b+c)`，所以结果会变。batch 不变性要求"无论怎么切，累加顺序必须一致"。
- **对你有什么影响**：开启 batch invariant 模式的用户，现在 decode 阶段的 down_proj/o_proj 也能用 split-K 加速，同时保持比特级可复现。

### 8. [Model Loader] Skip target-only checkpoint shards for Qwen4Exp MTP (#74647)
- **代码层面**：Qwen4Exp 的 MTP（Multi-Token Prediction，多 token 预测）模型加载权重时，`lm_head` 和 `embed_tokens` 是从 target 模型共享的，checkpoint 里这些权重应该跳过。原来在 `load_weights` 里内联判断，现在抽成 `is_unused_checkpoint_weight` classmethod，AMD/NVIDIA/XPU 三份实现统一。
- **新手概念课堂**：MTP 是投机解码的一种，模型预测"下一个 token"和"下下个 token"。`lm_head` 是把隐藏状态映射到词表的层，`embed_tokens` 是词表映射到隐藏状态——这两个在 target 和 draft 之间可以共享，重复加载纯属浪费。
- **对你有什么影响**：Qwen4Exp MTP 模型加载更快、显存占用更少（不再重复加载共享权重）。

### 9. [XPU][Quantization] Support QuantizedActivation in XPUMxFp8LinearKernel (#75209)
- **代码层面**：`xpu.py` 的 `apply_weights` 现在接受 `Tensor | QuantizedActivation`。如果输入已经是量化好的激活（`as_quantized_activation` 返回非 None），直接用它的 `data`/`scale`，不再重复量化。同时加了 `input_quant_key` 返回 `kMxfp8Dynamic`。
- **新手概念课堂**：`QuantizedActivation` 是"已经量化好的激活值"——就像"已经切好的菜"。如果上一层已经切好了，下一层直接下锅，不用再切一遍。重复量化不仅慢，还会引入额外精度损失。
- **对你有什么影响**：Intel XPU 上跑 MXFP8 量化模型，如果激活已被上游量化，现在可以跳过重复量化，速度更快、精度更好。

### 10. [Security] Fail EC NIXL reads when the ack block count mismatches (#58853)
- **代码层面**：`post_read` 之前先校验每个 remote index 是否在 `[0, num_blocks)` 范围内，越界直接 `ValueError`，不调用 `make_prepped_xfer`/`transfer`。`_peer_handles` 从存 handle 改成存 `(handle, descriptor_count)` 元组，ACK 时校验数量匹配。
- **新手概念课堂**：这就像快递签收——你寄了 4 个包裹，对方回执说"收到 4 个"才正常，说"收到 2 个"或"收到 8 个"就是出事了。不校验就可能导致"按 8 个去取，读到别人的包裹"（内存越界）。
- **对你有什么影响**：安全修复。EC Connector + NIXL 部署务必升级，防止恶意/异常 peer 造成内存越界或数据损坏。

### 11. [MM] Support mm_device_do_normalize for LLaVA-OneVision-2, Bee and R-4B (#73127)
- **代码层面**：给 `BeeForConditionalGeneration`、`LlavaOnevision2ForConditionalGeneration`、`RForConditionalGeneration` 三个模型加 `mm_device_do_normalize` 支持。`ppl_utils.py` 里加了断言校验请求的 `mm_device_do_normalize` 和实际生效的一致。
- **新手概念课堂**：和 #75194 同款——把图像归一化从 CPU 搬到 GPU。三个模型一起加，说明这是一个"通用能力"正在逐模型铺开。
- **对你有什么影响**：用这三个模型做多模态推理，可以开启 `mm_device_do_normalize` 降低预处理延迟。

### 12. [XPU] Accept FLEX_ATTENTION as an explicit attention backend (#69044)
- **代码层面**：`vllm/platforms/xpu.py` 的 `get_attn_backend_cls` 加了一个分支：`selected_backend == AttentionBackendEnum.FLEX_ATTENTION` 时返回 `FLEX_ATTENTION.get_path()`。CI 里加了 `Qwen2.5-1.5B-Instruct-FLEX-ATTN.yaml` 的 lm-eval 配置。
- **新手概念课堂**：Attention backend 是"注意力计算用什么实现"——FlashAttention、FlexAttention、XPU_ATTN 等。FlexAttention 是 PyTorch 的灵活实现，支持自定义 mask。原来 XPU 上只能用默认的 XPU_ATTN，现在可以显式指定 FlexAttention。
- **对你有什么影响**：Intel XPU 用户可以用 `--attention-backend FLEX_ATTENTION` 了，遇到 XPU_ATTN 不支持的 mask 场景有备选方案。

### 13. [Rust Frontend] Match Python's periodic stats log line (#75327)
- **代码层面**：`rust/src/llm/src/log_stats.rs` 重构。原来 prefix cache/external prefix cache/mm cache 的 queries/hits 用 `U64Counter` 单独统计，现在改用 `CachingMetrics`（带滑动窗口的命中率计算），日志输出和 Python 前端对齐。`Cargo.toml` 给 tokio 加了 `test-util` feature。
- **新手概念课堂**：`CachingMetrics` 是"滑动窗口命中率"——不是"历史总命中率"，而是"最近 N 个请求的命中率"。就像"最近 100 次投篮命中率"比"生涯总命中率"更能反映当前手感。
- **对你有什么影响**：Rust 前端和 Python 前端的 stats 日志格式一致了，运维不用维护两套解析规则。

### 14. [Bugfix][Quantization] Honor modules_to_not_convert for MXFP4 MoE layers (#75403)
- **代码层面**：`mxfp4.py` 的 `Mxfp4Config.from_config` 现在读取 `modules_to_not_convert` 存到 `ignored_layers`。`get_quant_method` 里对 `RoutedExperts` 加 `is_layer_skipped` 检查，命中就返回 `UnquantizedFusedMoEMethod`。还加了 `apply_vllm_mapper` 处理权重名映射。
- **新手概念课堂**：MoE（Mixture of Experts）模型里，`RoutedExperts` 是被路由选中的专家层。有些专家层对量化敏感（比如 router 相关），需要保持 FP16/BF16。这个修复就是让 `modules_to_not_convert` 对 MoE 也生效。
- **对你有什么影响**：MXFP4 量化 MoE 模型，可以正确地把指定层保持高精度，避免"量化后答非所问"。

### 15. [Bugfix][Multimodal] Raise ValueError on invalid sampling inputs in dynamic and Clef-Omni video backends (#74273)
- **代码层面**：`video.py` 的 `compute_frames_index_to_sample` 加了一堆校验：`total_frames_num`/`original_fps`/`duration`/`fps`/`max_duration` 必须正且有限；`n == 0` 或 `num_samples == 0` 时抛 `ValueError` 而不是静默返回空列表。`math_utils.py` 新增 `is_positive_number`。
- **新手概念课堂**：视频采样时，如果 fps 是 0 或负数，或者 duration 太短导致算出 0 帧，原来的代码会返回空列表——下游可能崩溃或静默出错。显式抛异常是"fail fast"原则：错误要在源头暴露，不要传递下去。
- **对你有什么影响**：传了非法视频参数（比如 fps=0）会立刻收到清晰的 `ValueError`，而不是莫名奇妙的空结果或下游崩溃。

### 16. [Bugfix][EC Connector] Prevent late notifs/ACKs and NIXL releases from corrupting embeddings (#71675)
- **代码层面**：EC Connector 状态机大修。`XferReq` 加了 `request_id` 字段，notif 格式从 `sess:hash` 改成 `sess:reqid:hash`。`_peer_handles` 存 `(handle, descriptor_count)`。`ECSharedRegion.cleanup` 加 `keep_mapping` 参数防止 GC 后 mmap 被释放。大量测试覆盖"请求关闭但传输在飞"的竞态。
- **新手概念课堂**：这是分布式系统经典的"迟到消息"问题——你关了门，但快递员还在路上按门铃。如果不识别"这是旧请求的通知"，就可能把新请求的数据覆盖了。加 `request_id` 就是给每个请求发身份证，旧通知一看身份证号对不上就丢弃。
- **对你有什么影响**：EC Connector 在高并发/请求频繁关闭场景下不再出现 embedding 被破坏的诡异 bug，多模态分布式缓存可靠性大幅提升。

### 17. [Multimodal] Default PyNvVideoCodec hw_decoders to the GPU's NVDEC count (#74522)
- **代码层面**：`pynvvideocodec.py` 的 `hw_decoders` 默认值从固定 `2` 改成"查询 GPU 的 NVDEC 引擎数，除以 API server 数量，向上取整，至少 1"。文档更新了示例和说明（H100 有 7 个 NVDEC，2 个 API server 时每个 4 个）。
- **新手概念课堂**：NVDEC 是 NVIDIA 的硬件视频解码引擎，每张卡有几个（H100 有 7 个）。原来默认 2 个是保守值，现在自动探测并分配到各 API server——就像"自动检测有几个灶台，按厨师数量分"。
- **对你有什么影响**：多 API server 部署视频推理时，默认解码并发度更合理，不需要手动调 `hw_decoders`；文档也说明了如果预处理是瓶颈，可以加 `--api-server-count` 或 `OMP_NUM_THREADS`。

### 18. [Bugfix][PP][XPU] Fix PP hang on XPU by posting the sampled-token recv right away (#75165)
- **代码层面**：`pp_transport/__init__.py` 的 `can_defer_recv` 从 `self.device.type != "cpu"` 改成 `self.device.type not in ("cpu", "xpu")`。因为 XPU 的 broadcast 和 CPU 一样是阻塞式的，不能延迟接收。
- **新手概念课堂**：Pipeline Parallel 里 stage 之间传激活。如果 stage A 在等 stage B 的接收信号，而 stage B 在"延迟接收"（先干别的），就死锁了。这就像两个人打电话，A 等 B 说"我准备好了"，B 说"我等下再接"——两人都卡住。
- **对你有什么影响**：Intel XPU 上跑 Pipeline Parallel 不再挂起，多卡 XPU 部署 PP 变得可用。

### 19. [Recipe][ROCm] Pin Ergo MI355X AgentX to the FP32 ReduceScatter image (#75407)
- **代码层面**：`recipes/models/Amazon-FMR/Ergo.yaml` 更新了镜像 digest 和 source revision，说明新镜像包含 #75381（FP32 ReduceScatter）——token-sharded prefill 时 layer-0 dense FFN 把 BF16 partials 转 FP32 再 ReduceScatter，最后转回 BF16。
- **新手概念课堂**：ReduceScatter 是分布式训练/推理里"各卡算一部分，再归约分发"的通信操作。BF16 精度只有 7 位尾数，多个 partial 相加容易丢精度；先转 FP32 再 ReduceScatter 能保住精度。这就像"用高精度计算器算总和，最后再四舍五入"。
- **对你有什么影响**：用这个 recipe 部署 Ergo 模型的用户，更新镜像后精度更好（尤其 token-sharded prefill 场景）。

### 20. [ROCm][MORI IO] Moriio hybrid load failure (#65923)
- **代码层面**：MORI IO 的 UMBP connector 处理"同步 load 失败"场景。测试 `test_failed_synchronous_load_follows_failure_policy` 覆盖 `recompute` 和 `fail` 两种 failure policy，以及 async/sync scheduling 组合。核心逻辑：同步 load 填充已运行请求的 block 时失败，`recompute` 要重算 cold run，`fail` 要报错结束请求，不能拿未填充的 block 继续 decode。
- **新手概念课堂**：UMBP 是 KV cache 的外部存储 connector。"同步 load"是"请求已经在跑了，中途从外部存储补 KV cache"。如果补失败，不能装作没事继续算——就像"你点的外卖没送到，不能假装吃了继续干活"。
- **对你有什么影响**：ROCm + MORI IO 部署时，外部 KV cache 加载失败的场景现在有明确的 failure policy 处理，不会静默产生错误输出。

## sglang
## 💡 今日关键词

- **CPU/异构后端适配（Intel CPU、Ascend NPU）**：把原本只跑在 GPU 上的算子（MoE TopK、conv1d、Paged Experts）搬到 CPU 和 NPU 上，让推理能在没有 NVIDIA 卡的环境里跑。
  - **为什么社区在关注**：今天 20 个 commit 里至少 5 个（#56310、#54628、#55186、#51878、#54341）都在做 CPU/NPU 适配，说明 SGLang 正在从"GPU 专用"走向"多硬件通用"，国产算力和 x86 服务器市场是真实需求。
  - **对新手意味着什么**：如果你会 C++/SIMD/算子优化，或者熟悉昇腾 CANN、Intel oneDNN，这是门槛高、竞争小、需求明确的赛道；做模型适配的同学也要学会读 `hardware_backend/` 目录。

- **可观测性（Tracing / Metrics）**：给请求打上 OpenTelemetry 式的追踪 ID，记录每个阶段耗时，方便线上排查"这个请求为什么慢"。
  - **为什么社区在关注**：今天有 3 个 tracing 相关 commit（#54797 128 位 trace ID、#54795 不追踪健康检查、#54682 追踪 L3 缓存命中），说明 SGLang 正在从"能跑"走向"生产可运维"。
  - **对新手意味着什么**：分布式追踪是云原生基础设施的通用技能，学一次到处用（K8s、微服务、推理服务都需要）。

- **投机解码的边界条件加固（dflash / draft KV ring / SWA tail）**：投机解码是"先用小模型草稿、大模型验证"的加速技巧，但草稿缓存的分页、分片、环形缓冲很容易出边界 bug。
  - **为什么社区在关注**：#56204 和 #56529 都是给这类边界加防御性检查，说明投机解码已经从"功能实现"进入"稳定性打磨"阶段。
  - **对新手意味着什么**：想进入推理加速方向，投机解码是必修课；但更重要的是学会"写防御性断言"——今天这两个 commit 的核心就是 `raise ValueError`。

- **PD 分离（Prefill/Decode Disaggregation）功能补齐**：#56416 让水印功能在 PD 分离下可用，说明 PD 分离正在从"实验特性"变成"一等公民"，各种高级功能都要在它下面跑通。
  - **为什么社区在关注**：PD 分离是降低 TTFT（首字延迟）的主流架构，任何新功能不支持它就会被生产环境拒绝。
  - **对新手意味着什么**：理解"prefill 节点算完 KV 传给 decode 节点"这个流程，是进入大模型推理系统架构的敲门砖。

- **FP8 量化 KV Cache**：#59163 给 Step5 模型加了 fp8_e4m3 KV cache，说明低精度推理继续下沉到 KV 缓存层。
  - **为什么社区在关注**：KV cache 占显存大头，量化它能直接提升并发数，是性价比极高的优化。
  - **对新手意味着什么**：量化是推理优化的核心技能，从权重量化到 KV 量化到激活量化，层层递进，学习路径清晰。

## 🧪 重要知识点 & 动手实验

- **知识点 1：CPU 上的 MoE TopK 特化（模板分派）**
  - **是什么**：MoE 模型要从 160/192 个专家里选 top-k，CPU 代码用 `switch(expert_num)` 为每个常见专家数编译一份特化 kernel，避免通用循环的开销。
  - **为什么重要**：不特化的话，每次调用都要走动态循环和分支，性能可能差 2-3 倍；而专家数不匹配时可能直接 fallback 到慢路径甚至报错。今天 #56310 就是补上 160/192 两个缺口。
  - **动手试试**：看看 C++ 里这种"编译期特化"长什么样：
    ```bash
    grep -n "LAUNCH_TOPK_SIGMOID_KERNEL" -A 3 python/sglang/kernels/aot/csrc/cpu/topk.cpp | head -40
    ```
    再跑一下测试（需要 CPU 环境 + 已编译 AOT kernel）：
    ```bash
    cd test/registered/cpu && python -m pytest test_topk.py -k "biased_grouped" -v
    ```
  - **预期结果**：你会看到 `case 160/192/256` 分支，以及测试里 `(25, 160)`、`(34, 192)` 等参数组合全部 PASS。理解"用 switch 把运行时参数变成编译期常量"这个模式，你就懂了高性能算子的常见套路。

- **知识点 2：lscpu 拓扑解析与 NUMA/L3 分组**
  - **是什么**：`lscpu -p` 输出机器 CPU 拓扑（哪个核在哪个 socket、哪个 L3 缓存），SGLang 用它把 CPU 分组，决定线程怎么绑核。
  - **为什么重要**：#57083 修了一个真实 bug——有些机器 `lscpu` 只列到 L2 没有 L3 列，旧代码把 L2 列当 L3 读，导致"每个 CPU 自成一个组"，内存被拆散、性能暴跌。这是典型的"解析外部工具输出"踩坑案例。
  - **动手试试**：先看你机器的真实输出，再跑单元测试：
    ```bash
    lscpu -p | head -20
    # 观察最后一行表头是否以 L3 结尾
    python -m pytest test/registered/unit/utils/test_lscpu_topology.py -v
    ```
  - **预期结果**：测试里 `test_no_l3_column_is_one_block` 会验证"没有 L3 列时所有 CPU 归为一个 block"。你会明白：解析外部命令输出时，**表头字段数必须动态判断**，不能硬编码列位置。

- **知识点 3：128 位 Trace ID 与 OS 熵池**
  - **是什么**：分布式追踪需要一个全局唯一 ID。W3C 标准要求 trace ID 是 128 位且不能全 0。旧代码用 `random.Random()` + `time.time()` 播种，多进程同时启动可能生成重复 ID。
  - **为什么重要**：如果两个 TP 进程生成了相同 trace ID，链路追踪数据会串线，线上排查直接失效。`random.SystemRandom()` 走操作系统熵池（`/dev/urandom`），保证进程间独立。
  - **动手试试**：直接跑测试并手写一个对比实验：
    ```bash
    python -m pytest test/registered/unit/observability/test_trace.py -v
    ```
    ```python
    import random, time
    # 旧方式：同一时刻播种 → 相同序列
    r1, r2 = random.Random(), random.Random()
    r1.seed(123); r2.seed(123)
    print(r1.getrandbits(64) == r2.getrandbits(64))  # True，会撞车
    # 新方式：SystemRandom 不受 seed 影响
    s1, s2 = random.SystemRandom(), random.SystemRandom()
    print(s1.getrandbits(64) == s2.getrandbits(64))  # False
    ```
  - **预期结果**：测试中 `test_generators_created_at_the_same_instant_draw_different_ids` 通过；你的对比实验第一次输出 `True`（说明问题真实存在），第二次 `False`。记住这个原则：**跨进程唯一性必须用熵源，不能用时间戳播种的 PRNG**。

- **知识点 4：FP8 KV Cache 的 scale 应用（Triton kernel）**
  - **是什么**：把 KV 缓存存成 fp8 省一半显存，但计算 attention 时要乘回 scale 因子还原精度。#59163 在 Triton kernel 里加了 `k_scale` 和 `v_scale`：`effective_scale = scale * k_scale`，输出再乘 `v_scale`。
  - **为什么重要**：量化不是"存成 fp8 就完事"，scale 用错位置会导致输出全错或数值爆炸。K 的 scale 融进 attention 的 `1/sqrt(d)`，V 的 scale 在最终输出乘回去——这个"分别处理"是标准做法。
  - **动手试试**：读一下 kernel 核心逻辑，理解 scale 的两种位置：
    ```bash
    sed -n '60,90p' python/sglang/kernels/ops/attention/step5_dsa_sparse_attention.py
    ```
    再对照参数校验逻辑：
    ```bash
    sed -n '1,40p' python/sglang/srt/arg_groups/model_overrides/step5.py
    ```
  - **预期结果**：你会看到 `s = tl.dot(q, tl.trans(k)) * scale`（K 的 scale 在打分阶段）和 `out = (acc / l) * v_scale`（V 的 scale 在输出阶段）。理解这个区别，你就掌握了量化 attention 的核心公式。

- **知识点 5：PD 分离下的状态重建（水印场景）**
  - **是什么**：PD 分离时 prefill 节点算完 KV 传给 decode 节点，但水印算法需要"上下文历史"才能决定下一个 token 强制什么。decode 节点拿不到 prefill 的完整历史，只能从已提交的输出 token 重放重建。
  - **为什么重要**：这是分布式系统里经典的"状态迁移"问题——不是所有状态都能通过 KV 传输，有些得靠"重放日志"重建。文档里还特别提醒了滚动升级期间要禁用（老版本解码器会忽略新策略），这是生产环境血泪教训。
  - **动手试试**：看看启动校验怎么限制 PD + 水印的组合：
    ```bash
    grep -n "watermark" -A 5 python/sglang/srt/arg_groups/validation_hook.py | head -30
    ```
    以及 bootstrap 时的策略比对：
    ```bash
    grep -n "watermark_policy" -B 2 -A 4 python/sglang/srt/disaggregation/common/conn.py | head -30
    ```
  - **预期结果**：你会看到 `if cfg.disaggregation_mode in ("prefill","decode") and cfg.pp_size > 1: raise` 和 `if info.watermark_policy != self.kv_args.watermark_policy: logger.error(...)`。理解"部署配置必须两端一致，否则 fail fast"这个分布式系统设计原则。

## 🔥 重要更新

- **#56416 水印支持 PD 分离**：一个原本被明确拒绝的组合（PD 分离 + 水印）现在打通了，还附带滚动升级/回滚的运维指引——这是"功能可用"到"生产可用"的完整交付范例，值得所有做服务化的人学习。
- **#56204 / #56529 投机解码边界加固**：两个 commit 分别给 dflash draft KV ring 和 DeepSeek V4.1 的 SWA tail 加防御性检查，说明投机解码这条最热的加速路径正在被系统性排雷，如果你在用 EAGLE/DSPARK 系列，建议升级。
- **#54797 trace ID 改为 128 位 + 熵源**：如果你们线上用 tracing 排查 TP 多进程问题，这个修复能避免 trace ID 撞车导致的链路串线，属于"不修不知道，修了才发现之前数据都不可信"的类型。
- **#59233 统一内存打包只 fence 必要页**：HiCache 场景下的性能优化，把"整个 vacated 区间都 fence"改成"只 fence 读线程实际持有的页"，对长上下文 + 大 KV 的部署有明显收益。

## 📋 逐条解读

### 1. [Test] [NPU] granite-4.2: Add NPU manual test and weight path (#54341)
- **代码层面**：在 `test_ascend_utils.py` 里新增 `GRANITE_4_2_3B_WEIGHTS_PATH` 常量指向模型权重目录；新建 `test_npu_granite_4_2_3b.py` 手动测试，继承 `GSM8KAscendMixin`，要求 GSM8K 准确率 ≥ 0.72，启动参数带 `--attention-backend ascend --dtype bfloat16`。
- **新手概念课堂**：这就像给新员工（新模型）办入职登记——先在花名册（权重路径常量）里登记，再写一份"上岗考核"（准确率测试）。`manual` 目录意味着它不进 CI 自动跑，需要人工在真机上执行。
- **对你有什么影响**：如果你在昇腾 NPU 上部署 IBM Granite 4.2 3B，现在有了官方验证过的配置和准确率基线（0.72），可以直接参考。

### 2. [Fix] CPU: Group CPUs by CBB only when lscpu lists an L3 (#57083)
- **代码层面**：`parse_lscpu_topology()` 里新增 `has_l3` 标志，解析表头行（`# CPU,...`）时判断是否以 `L3` 结尾；只有 `has_l3` 为真时才把最后一列当 L3 cache index，否则统一填 0（即所有 CPU 归为一个 block）。配套新增单元测试模拟"只有 L2 列"的机器输出。
- **新手概念课堂**：把 L2 当 L3 就像把"楼层号"当成"楼栋号"——每层都不同，结果每个人都以为自己在不同楼里，于是本来该共享的内存被拆开，性能断崖式下跌。修复就是先看表头有没有"楼栋号"这一列。
- **对你有什么影响**：如果你在 CPU 推理时遇到"明明是多核却跑不满"或内存带宽异常，这个修复可能解决你的问题——特别是 `lscpu` 输出只有 L2 的老机器/虚拟机。

### 3. [Fix] dflash: Guard split TRT-LLM MHA draft KV pages (#56204)
- **代码层面**：`_kernel_page_size` 从静态方法改成实例方法，新增检查：draft worker 且 page_size > 128 时，必须是非 NVFP4 的普通 MHA KV pool，否则抛 `ValueError`；`set_draft_kv_ring` 新增检查 `ring.sink_rows != self.page_size` 时报错；`draft_kv_ring_unsupported_reason` 新增 `page_size` 参数，在启动阶段就判断该组合不支持。
- **新手概念课堂**：投机解码的草稿模型有自己的 KV 缓存（draft KV ring），如果草稿页大小和目标页大小不一致，就像"两个人用不同刻度的尺子量同一块布"，读出来的数据长度对不上。与其运行时崩溃，不如启动时就拒绝。
- **对你有什么影响**：如果你用 TRT-LLM MHA 后端 + dflash 投机解码 + 大 page_size（>128），启动时可能直接报错，提示你关闭 draft KV ring。这是"fail fast"而不是"跑着跑着炸"。

### 4. [Fix] deepseek-v4.1: Recompute MoE shard counts for eager SWA tails (#56529)
- **代码层面**：DeepSeek V4 的两个 attention backend（CUDA 和 HIP）在 `enter_late_layer_tail` 里新增 `rebind_eager_tail_moe_counts` 调用；`forward_batch_info.py` 的 `_attn_tp_local_shard_bounds` 从"整除"改为 `divmod` 实现 `torch.tensor_split` 语义（前面的 rank 多分一行）；`ergo_mega_moe.py` 修正了注释和切片逻辑。
- **新手概念课堂**：把 10 个 token 分给 3 个 GPU，整除是 3/3/3 剩 1 个不知道给谁，`tensor_split` 是 4/3/3。如果 MoE 层按整除算、attention 层按 tensor_split 算，两边对 token 数理解不一致，边界 token 就会算错。
- **对你有什么影响**：DeepSeek V4.1 在 TP 不能整除 token 数时（比如 batch 里 token 数不是 TP size 的倍数）的准确性问题被修复，特别是 SWA（滑动窗口注意力）尾部的 MoE 计算。

### 5. [Feat] nemotron_shortcut: Support the breakable prefill CUDA graph (#58105)
- **代码层面**：`has_hybrid_graph_handlers` 新增 `dense_layers` 参数，允许模型声明"这些层是纯 MLP 层，不需要 attention/MoE handler"；新增 `_DeclaresDenseGraphLayers` Protocol 做鸭子类型检查；`nemotron_shortcut.py` 接入 `check_cuda_graph_backend` 并声明 `hybrid_prefill_graph_dense_layers`。
- **新手概念课堂**：CUDA graph 是把一串 GPU 操作"录下来"然后整段重放，省掉 launch 开销。但模型里有些层是纯 MLP（没有 attention），录音时检查器会以为"这层没 handler 是 bug"。现在模型可以主动说"这些层我知道是纯 MLP，别报警"。
- **对你有什么影响**：Nemotron Shortcut 模型现在可以用 prefill CUDA graph 加速首字延迟，之前会被检查器拦下来。

### 6. [Feat] [Intel] GLM-5.3-Flash: [1/N] Support KDA decode and target verify on CPU (#54628)
- **代码层面**：在 `conv.cpp` 里新增 `causal_conv1d_update_verify_kernel_impl` 模板函数，支持带树形结构（`retrieve_next_token`/`retrieve_next_sibling`）的 verify 模式 conv1d 更新，包含父索引预计算、中间窗口保存等逻辑；这是 CPU 上支持 GLM-5.3 KDA（线性注意力变体）decode + 投机验证的第一步。
- **新手概念课堂**：causal conv1d 是 Mamba 类模型的核心算子，验证阶段（一次验证多个 draft token）需要按树形结构更新状态——就像"一次给多个候选答案打分，但每个候选的上下文要按父子关系拼出来"。
- **对你有什么影响**：Intel CPU 上跑 GLM-5.3-Flash 的 decode 和投机验证开始有支持了，虽然标记 [1/N] 说明还没做完，但方向明确。

### 7. [Fix] [CPU] kernels: Add 160/192-expert specializations to CPU MoE TopK kernels (#56310)
- **代码层面**：`topk.cpp` 里 `topk_sigmoid_cpu` 和 `topk_softmax_cpu` 新增 `case 192`，`biased_grouped_topk_cpu` 新增 `case 160`，都调用对应 `LAUNCH_*_KERNEL` 宏做编译期特化；测试补充了 `(25,160)`、`(34,192)` 等组合。
- **新手概念课堂**：见知识点 1。`switch` 分派到编译期常量，让编译器把循环展开、寄存器分配都优化掉，比运行时传参快得多。
- **对你有什么影响**：用 160 或 192 专家的 MoE 模型（如某些 GLM/DeepSeek 变体）在 CPU 上推理时，TopK 这一步不再走慢路径。

### 8. [Feat] disaggregation: Preserve watermark state across prefill and decode (#56416)
- **代码层面**：`validation_hook.py` 从"PD 分离直接拒绝水印"改为"PD + PP>1 才拒绝"；`KVArgs` 和 `PrefillServerInfo` 新增 `watermark_policy` 字段；bootstrap 时比对两端策略不一致就报错；文档补充滚动升级和回滚指引。
- **新手概念课堂**：见知识点 5。核心是"状态不能全走 KV 传输，有些靠重放输出 token 重建"，以及"配置不一致要 fail fast"。
- **对你有什么影响**：如果你在 PD 分离架构下想用水印（比如 SynthID），现在可以了（PP=1 前提下），两端要配相同算法和参数。

### 9. [Refactor] mm: Remove defensive getattr calls from #55855 (#58830)
- **代码层面**：把 `getattr(obj, "token_indices_to_pool", None)` 改成直接属性访问；`getattr(self.mm_processor, "generates_input_ids_from_raw_prompt", False)` 改成直接访问，并在 `BaseMultimodalProcessor` 和 `TokenSpaceSGLangProcessor` 基类里声明 `generates_input_ids_from_raw_prompt = False` 默认值；`need_wait_for_mm_inputs` 改成 `isinstance(obj, GenerateReqInput) and obj.need_wait_for_mm_inputs`。
- **新手概念课堂**：`getattr(x, "attr", default)` 是"不确定有没有这个属性，没有就用默认值"的防御写法。但防御过头会掩盖 bug——属性拼错了也静默返回默认值。正确做法是在基类里声明属性，访问时直接点出来，IDE 和类型检查器能帮你抓错。
- **对你有什么影响**：纯内部重构，用户无感知；但如果你自己写多模态 processor 子类，现在必须确保基类属性存在，否则会 AttributeError 而不是静默走默认路径。

### 10. [Fix] tracing: Generate 128-bit trace IDs from the OS entropy pool (#54797)
- **代码层面**：`TraceCustomIdGenerator` 删掉 `random.Random()` + `time.time()` 播种，改用类属性 `_random = random.SystemRandom()`；新增 `_nonzero_bits(bits)` 循环直到非零（W3C 要求 ID 不能全 0）；trace ID 从 64 位改成 128 位。
- **新手概念课堂**：见知识点 3。时间戳播种的 PRNG 在"多进程同一秒启动"时会生成相同序列，熵源（`/dev/urandom`）不会。
- **对你有什么影响**：多 TP 进程同时启动时 trace ID 不再撞车，链路追踪数据可信度提升；trace ID 变长到 128 位符合 W3C 标准，与外部 tracing 系统（Jaeger、OTel Collector）兼容性更好。

### 11. [Fix] [Intel] gemma4: Fix router RMSNorm scaling on CPU (#55186)
- **代码层面**：`gemma4_causal.py` 的 `fuse_scale()` 里新增一行 `self.norm.with_scale = True`，在把 `scale * root_size` 融合进 `norm.weight` 时打上标记，让 norm 的 forward 知道权重已经包含 scale，不要再乘一次。
- **新手概念课堂**：把两个乘法"融合"成一个权重是常见优化（省一次 kernel launch），但融合后要告诉下游"我已经乘过了，别重复乘"。就像你把糖加进咖啡后，端给别人时要说明"已经加糖了"。
- **对你有什么影响**：Gemma4 的 router（MoE 路由）在 CPU 上推理时 RMSNorm 不再重复缩放，输出数值正确；之前可能准确率异常。

### 12. [Feat] hicache: Trace L3 token reuse at prefill admission (#54682)
- **代码层面**：`prefill_admission.py` 的 `_account_prefill_cache_admission` 里，当 `storage_hit_tokens > 0` 且 tracing 开启时，发一个 `HICACHE_STORAGE_ADMISSION` trace event，attrs 包含 `storage_hit_tokens`、`admitted_storage_tokens`、`device_prefix_tokens`、`outcome`（fulfilled 或失败原因）；`req_time_stats.py` 新增对应 `RequestStageConfig`。
- **新手概念课堂**：HiCache 是"把 KV 缓存放到三级存储（GPU→CPU→磁盘）"的机制。这个 commit 让你在 trace 里看到"这个请求从 L3（磁盘/远端存储）命中了多少 token，实际加载了多少，为什么没全加载"。
- **对你有什么影响**：线上排查"为什么这个请求首字慢"时，可以在 trace 里看到是不是 L3 缓存命中但加载失败（比如 `device_capacity` 不足）。

### 13. [Feat] tracing: Don't trace health checks (#54795)
- **代码层面**：`req_time_stats.py` 的 `init_trace_ctx` 开头加 `if is_health_check_request(rid): return`，健康检查请求不初始化 trace context（保持 `TraceNullContext`）；文档补充说明；测试验证 sync/async 两种模式下健康检查都不创建 trace。
- **新手概念课堂**：K8s 每几秒就探活一次 `/health`，如果每次都创建 trace 并上报，trace 数据会被健康检查淹没，真正有问题的请求反而找不到。过滤掉它们是"降噪"。
- **对你有什么影响**：trace 数据量大幅下降（尤其大集群），存储成本降低，排查时不再被健康检查刷屏。

### 14. [Fix] weight_cache: Honor all-reduce settings in the daemon (#58570)
- **代码层面**：`weight_cache/daemon.py` 的 `_init_distributed` 里，在创建进程组之前调用 `_set_all_reduce_flags()`，确保 daemon 进程和客户端进程使用相同的 all-reduce 后端（custom all-reduce / torch symm mem / mscllpp 等）；新增测试验证 flags 在 group 创建前被设置。
- **新手概念课堂**：分布式通信组一旦创建，后端就固定了。如果 daemon 用默认后端、客户端用 custom all-reduce，两边通信协议不匹配会 hang 死。就像两个人约好用中文通话，结果一个拨了英文频道。
- **对你有什么影响**：用 weight cache daemon 加速模型加载时，如果之前遇到分布式初始化卡死，这个修复可能解决；前提是两端 server_args 配置一致。

### 15. [Fix] layernorm: Allow one BF16 rounding step in the grouped Gemma RMSNorm test (#59255)
- **代码层面**：`test_grouped_gemma_rmsnorm.py` 里 BF16 的 `rtol` 从 `5e-3` 改成 `torch.finfo(torch.bfloat16).eps`（约 7.8e-3），注释说明"FP32 kernel 和 FP64 reference 可能舍入到相邻的 BF16 值"。
- **新手概念课堂**：测试容差不是"越小越好"——太小会 flaky（随机失败），太大测不出 bug。这里 FP32 计算 vs FP64 参考，最后都舍入到 BF16，差 1 ulp 是数学上合理的，容差应该覆盖这个舍入。
- **对你有什么影响**：纯测试修复，CI 不再因为这个测试偶发失败；但如果你自己写数值测试，记住"容差要基于数学误差分析，不是拍脑袋"。

### 16. [Perf] mem_cache: Fence only the pages a stream reader holds when packing unified-memory ends (#59233)
- **代码层面**：`band.py` 的 `PinnedPages` 新增 `reader_ranges` 字段（记录每个活跃 `StreamTransfer` reader 的 `(signal, lo, hi)` 页范围）；`network_pinned_pages` 新增 `include_stream_readers` 参数；`Band._move_packed_pages` 从"fence 整个 vacated 区间"改成"只 fence 每个 reader 与 vacated 区间的交集"。
- **新手概念课堂**：fence 是内存屏障，保证 GPU 写的页在 H2D/D2H 传输前可见。旧逻辑"只要有人读就全部 fence"太保守；新逻辑"只 fence 读线程实际持有的页"，减少不必要的同步开销。
- **对你有什么影响**：HiCache 统一内存场景下（GPU 和 CPU 共享地址空间），KV 打包性能提升，长上下文的 decode 延迟可能改善。

### 17. [Test] test: Drop the eventually() unit test (#59226)
- **代码层面**：删除 `test/registered/unit/utils/test_eventually.py` 整个文件（96 行，测试 `eventually` 重试装饰器的返回值、超时、异常传播等行为）。
- **新手概念课堂**：`eventually` 是测试里常用的"轮询直到条件满足"装饰器（比如等异步任务完成）。删掉它的单元测试通常意味着这个工具函数本身被删除或重构了——测试跟着代码走。
- **对你有什么影响**：如果你在测试代码里 import 了 `sglang.test.eventually`，需要检查它是否还在；普通用户无影响。

### 18. [Feat] step5: Support fp8_e4m3 KV cache for Step5 sparse attention (#59163)
- **代码层面**：`step5_dsa_sparse_attention.py` 的 Triton kernel 新增 `v_scale` 参数，`k`/`v` 加载后 `.to(q.dtype)`，输出乘 `v_scale`；Python 入口新增 `k_scale`/`v_scale` 参数，`effective_scale = scale * k_scale`；`model_overrides/step5.py` 允许 `--kv-cache-dtype fp8_e4m3`，但拒绝 `--quantization-param-path` 和 draft KV 非 fp8 的组合。
- **新手概念课堂**：见知识点 4。K 的 scale 融进 attention 打分，V 的 scale 在输出乘回——因为 `softmax(QK^T) * V` 里，K 影响 softmax 的输入分布，V 只是加权求和。
- **对你有什么影响**：Step5 模型用 fp8 KV cache 时显存占用减半，并发数提升；但注意暂不支持量化参数路径（scale 得内置或自动算）。

### 19. [Feat] step5: Add Vision Encoder support for Step5ForConditionalGeneration (#59162)
- **代码层面**：`model_overrides/step5.py` 删掉"Step5 只支持文本，必须加 `--language-model-only`"的限制；`configs/step5.py` 删掉默认 `language_model_only=True`；`step3p7.py` 新增 `build_step_vision_modules`、`is_step3p7_vision_weight`、`step3p7_vision_weight_name` 三个函数，处理 vision 权重加载和重命名（`in_proj`→`qkv_proj`、`c_fc`→`fc1` 等）。
- **新手概念课堂**：多模态模型 = 视觉编码器（PerceptionEncoder）+ 投影层（vit_large_projector）+ 语言模型。加载权重时，checkpoint 里的命名可能和代码里的不同（如 PyTorch 的 `in_proj` vs SGLang 的 `qkv_proj`），需要映射表。
- **对你有什么影响**：Step5 现在可以跑多模态输入（图片），不用再强制 `--language-model-only`；如果你之前因为报错被迫关掉视觉，现在可以开启了。

### 20. [Feat] [NPU] moe: Add eager Paged Experts support on Ascend (#51878)
- **代码层面**：新建 `hardware_backend/npu/moe/paged_experts.py`，实现 `AscendRunnerContract`（继承 `CombiningContract`），`runner_config` 把 `num_experts` 设为 `num_slots`，`validate` 检查必须禁用 CUDA graph（eager 执行）且设置 `SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT=1`（保持 ND 格式，因为 host store 要和 GPU 行逐字节一致）；在 `moe_runner/ascend.py` 里 import 触发注册（side effect）。
- **新手概念课堂**：Paged Experts 是把 MoE 专家权重分页存储、按需加载的技术（类似虚拟内存）。昇腾 NPU 上要求 eager 模式（不能录 CUDA graph）是因为分页加载是动态的，graph 录不了；要求 ND 格式是因为 NZ 格式会重排权重，和 host 端存储对不上。
- **对你有什么影响**：昇腾 NPU 上跑超大 MoE 模型（专家数多、显存放不下）现在可以用 Paged Experts，但必须加 `--disable-decode-cuda-graph --disable-prefill-cuda-graph` 和 `SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT=1`，否则启动报错。

---
> 🤖 Generated by [daily-llm-tracker](https://github.com/ball-out-of-tune/daily-llm-tracker)