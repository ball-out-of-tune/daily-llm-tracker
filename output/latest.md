# 🚀 vLLM & SGLang 每日更新 — 2026-12-22

> 自动生成于 2026-12-22 07:55 UTC | AI 解读: ✅ 含代码解读

## vllm
## 💡 今日关键词

- **关键词：MIG 设备按 UUID 解析** — 多实例 GPU（MIG）把一张卡切成多份，每份有独立身份，不能靠"第几号"来找。
  - **为什么社区在关注**：H200/H100 上 MIG 共享越来越常见，按槽位索引会导致设备错配、显存读错。这说明 vLLM 正在把"设备身份"从位置索引迁移到稳定标识符。
  - **对新手意味着什么**：如果你在学多卡调度/资源管理，理解"稳定 ID vs 位置序号"是入门分布式的基础，这类 bug 在生产里极难排查。

- **关键词：跨硬件后端适配（XPU / HCU / SM90/SM100）** — 同一份 vLLM 代码要跑在 Intel、Hygon、NVIDIA 等不同芯片上。
  - **为什么社区在关注**：今天有 Intel XPU CI 扩容、Hygon GLM-5.3 recipe、SM90 稀疏 decode kernel 三个 commit，说明异构计算已经从"能跑"进入"性能对齐"阶段。
  - **对新手意味着什么**：会写 PyTorch 只是起点，懂 CUDA/XPU kernel、懂后端抽象层是稀缺技能，就业面很宽。

- **关键词：KV Cache 卸载与异步加载** — 把 KV 缓存从 GPU 显存搬到 CPU/磁盘/对象存储，需要时再搬回来。
  - **为什么社区在关注**：今天两个 commit（#59901、#74307）都在修"异步 KV 加载失败后调度被卡死"的问题，说明长上下文 + 大并发场景下 KV 管理是核心瓶颈。
  - **对新手意味着什么**：这是推理引擎最有深度的方向之一，懂它等于懂 vLLM 的心脏。

- **关键词：CUDA Graph 覆盖多模态编码器** — 把视觉编码器也纳入 CUDA Graph 捕获，减少 kernel launch 开销。
  - **为什么社区在关注**：多模态推理越来越主流，编码器占比大，图捕获能显著提速。
  - **对新手意味着什么**：CUDA Graph 是性能优化的"高级武器"，学会它能让你在推理优化岗位上有竞争力。

- **关键词：多模态输入校验收紧** — 拒绝 2D 图像数组、拒绝多声道降采样到非单声道。
  - **为什么社区在关注**：静默错误（silently wrong）比直接报错更危险，社区在把"猜测行为"改成"明确报错"。
  - **对新手意味着什么**：写数据处理代码时，"fail fast" 是好习惯，值得学习。

## 🧪 重要知识点 & 动手实验

- **知识点 1：异步 KV 加载失败后的调度恢复（Commit 11）**
  - **是什么**：请求的 KV 从远端加载失败后，调度器必须把它从"等待远端 KV"队列挪回普通等待队列，否则会阻塞后续请求。
  - **为什么重要**：如果失败请求还占着块或卡在队列头部，正常请求会被饿死，表现为"服务卡住但没报错"。这是分布式推理的经典死锁坑。
  - **动手试试**：
    ```bash
    cd vllm
    pytest tests/v1/kv_connector/unit/test_kv_load_failure_recovery.py::test_failed_async_load_does_not_block_completed_loads -v
    ```
    阅读 `vllm/v1/core/sched/scheduler.py` 中新增的 `_holds_kv_blocks` 判断分支。
  - **预期结果**：测试通过，你会看到"失败请求被 prepend 回 waiting 队列"的逻辑；理解"队列顺序决定公平性"。

- **知识点 2：MIG 设备按 UUID 解析（Commit 1）**
  - **是什么**：NVML 对 MIG 设备的索引是"GPU 内的槽位号"，不是全局 GPU 序号，所以要用 UUID 查设备。
  - **为什么重要**：用错索引会读到别的 MIG 实例的显存/算力，导致 OOM 或算力误判。
  - **动手试试**：
    ```bash
    # 在有 MIG 的机器上
    nvidia-smi -L
    # 观察 MIG-xxx UUID，然后跑单元测试（mock 环境）
    pytest tests/cuda/test_cuda_context.py::test_mig_devices_resolve_to_their_own_slice -v
    ```
  - **预期结果**：测试通过；你会理解 `nvmlDeviceGetHandleByUUID` 与 `nvmlDeviceGetHandleByIndex` 的区别。

- **知识点 3：PyAV 解码 packed 音频需要 deinterleave（Commit 7）**
  - **是什么**：非 planar 音频帧是 `(1, samples*channels)` 的交错排列，必须 reshape 成 `(channels, samples)` 才能正确分声道。
  - **为什么重要**：不 deinterleave 会导致立体声被当成单声道播放，听起来像"鬼畜变速"。
  - **动手试试**：
    ```python
    import numpy as np
    frames = 1600
    stereo = np.tile(np.array([0.25, -0.25], dtype=np.float32), (frames, 1))
    packed = stereo.reshape(1, -1)  # 模拟 packed 帧
    deinterleaved = packed.reshape(-1, 2).T
    assert deinterleaved.shape == (2, frames)
    assert np.allclose(deinterleaved[0], 0.25)
    ```
  - **预期结果**：理解"交错 vs 平面"存储布局，这是音频/图像处理的基础。

- **知识点 4：CUDA Graph 捕获视觉编码器（Commit 10）**
  - **是什么**：把 Nemotron-Parse 的视觉编码器前向计算录制成 CUDA Graph，推理时直接回放，省去 kernel launch 开销。
  - **为什么重要**：多模态推理中编码器可能占 30-50% 时间，图捕获能带来可观加速。
  - **动手试试**：
    ```bash
    pytest tests/v1/cudagraph/test_encoder_cudagraph.py -k nemotron_parse -v
    ```
    阅读 `docs/design/cuda_graphs_multimodal.md` 中新增的表格行。
  - **预期结果**：测试通过；你会理解"固定 shape 才能捕获图"这一约束。

- **知识点 5：ARM CPU 上 MoE combine 的 fp32 累加优化（Commit 3）**
  - **是什么**：把 `index_add` 的通用 scatter 换成手写循环，用 fp32 累加器一次性舍入到输出 dtype。
  - **为什么重要**：MoE 的 combine 阶段是内存带宽瓶颈，通用算子有额外开销；fp32 累加避免多次舍入误差。
  - **动手试试**：
    ```python
    import torch
    # 对比两种 combine 的数值精度
    y = torch.randn(1000, 512, dtype=torch.bfloat16)
    gates = torch.rand(1000, 1, dtype=torch.bfloat16)
    # 方式 A：先乘再 index_add
    out_a = torch.zeros(100, 512, dtype=torch.bfloat16)
    out_a.index_add_(0, torch.arange(1000) % 100, y * gates)
    # 方式 B：fp32 累加
    out_b = torch.zeros(100, 512, dtype=torch.float32)
    out_b.index_add_(0, torch.arange(1000) % 100, (y.float() * gates.float()))
    out_b = out_b.to(torch.bfloat16)
    print((out_a - out_b).abs().max())
    ```
  - **预期结果**：能看到精度差异；理解"累加精度"对数值稳定性的影响。

## 🔥 重要更新

- **Commit 11（#59901）**：修复异步 KV 加载失败后调度器卡死的问题——这是生产环境长上下文服务的经典死锁，影响面大。
- **Commit 4（#61562）**：多 API server 场景下 `--shutdown-timeout` 现在能正确 drain 请求，优雅关闭终于完整。
- **Commit 20（#71811）**：SM90 上新增 8/16/32 query heads 的原生稀疏 decode，DeepSeek-V4.1 在 Hopper 上性能提升。
- **Commit 10（#74975）**：Nemotron-Parse 视觉编码器支持 CUDA Graph，多模态推理提速方向的重要一步。

## 📋 逐条解读

### 1. [Bugfix] Resolve MIG devices by UUID instead of by slot index (#75283)
- **代码层面**：修改 `vllm/platforms/cuda.py` 中 `NvmlCudaPlatform` 的设备解析逻辑，把 `nvmlDeviceGetHandleByIndex` 换成 `nvmlDeviceGetHandleByUUID`；新增两个单元测试 `test_mig_devices_resolve_to_their_own_slice` 和 `test_unnamed_mig_device_of_one_gpu`。
- **新手概念课堂**：MIG 就像把一栋楼（GPU）切成几间公寓（MIG 实例），每间有独立门牌号（UUID）。以前代码按"第几间"找，但不同楼的"第几间"会混淆；现在按门牌号找，绝不会错。
- **对你有什么影响**：如果你在 MIG 环境跑 vLLM，之前可能读到错误的显存/算力信息，现在修复了。

### 2. [XPU][KV Connector] Fix MooncakeStoreConnector on Intel XPU (#62546)
- **代码层面**：把 `torch.cuda.Event` 改成通用的 `torch.Event`，把地址数组 dtype 从 `int64` 改成 `uint64`（XPU 地址可能超出 int64 范围），涉及 `data.py`、`layout.py`、`worker.py`。
- **新手概念课堂**：`torch.cuda.Event` 是"只认 NVIDIA 卡"的计时器；`torch.Event` 是"通用计时器"，Intel/AMD 卡也能用。`uint64` 是因为地址是"无符号"的，超过 2^63 时 int64 会变负数。
- **对你有什么影响**：Intel GPU 用户用 Mooncake KV 连接器不再崩溃。

### 3. [ARM CPU] Optimize MoE combine and update compilation config (#71769)
- **代码层面**：重写 `csrc/cpu/dynamic_4bit_int_moe_cpu.cpp` 的 combine 阶段，用 `at::parallel_for` + 栈上 `float acc[512]` 累加器替代 `index_add`，并预先记录 `pos[idx]` 映射。
- **新手概念课堂**：MoE 的 combine 像"把多个专家的意见按权重投票汇总"。以前是"先给每份意见乘权重，再统一相加"（两次内存读写）；现在是"边读边乘边加"（一次读写），省了一半带宽。
- **对你有什么影响**：ARM CPU 上跑 MoE 模型更快，尤其是小 batch 场景。

### 4. [Bugfix] Stop engines before API servers so --shutdown-timeout drains with --api-server-count > 1 (#61562)
- **代码层面**：修改多 API server 启动器的关闭顺序，先给 API server 发 SIGUSR1 让其进入 draining 状态，再停引擎；测试新增 `_wait_for_running_request` 等待真实请求入队而非 sleep。
- **新手概念课堂**：优雅关闭就像"餐厅打烊"——先告诉门口"不再接客"（API server 停止接新请求），再让厨房把已点的菜做完（引擎 drain 完在途请求），最后关门。顺序错了，客人会被直接赶走。
- **对你有什么影响**：多 API server 部署时，`--shutdown-timeout` 现在真的能等完在途请求。

### 5. [Bugfix][Benchmark] Send --chat-template-kwargs to the server on chat backends (#72293)
- **代码层面**：在 `vllm/benchmarks/serve.py` 新增 `_add_chat_template_kwargs` 函数，把 `--chat-template-kwargs` 塞进请求体的 `chat_template_kwargs` 字段；completion 后端不发（因为客户端已渲染）。
- **新手概念课堂**：chat 后端是"把模板渲染交给服务器"，completion 后端是"客户端自己渲染好再发"。以前 chat 后端忘了把模板参数传给服务器，导致 `enable_thinking=False` 之类设置失效。
- **对你有什么影响**：用 benchmark 压测 chat 模型时，模板参数终于生效了。

### 6. [Model] Support auxiliary hidden states in Nemotron Shortcut (#74756)
- **代码层面**：在 `vllm/models/nemotron_shortcut/nvidia/model.py` 实现 `SupportsEagle3` 和 `EagleModelMixin`，支持 `set_aux_hidden_state_layers` 返回中间层隐藏状态；新增测试验证辅助状态是"post-block stream means"。
- **新手概念课堂**：辅助隐藏状态就像"给投机解码（Eagle3）提供中间草稿"——主模型跑一遍，顺便把中间层输出存下来，草稿模型就能快速猜后续 token。
- **对你有什么影响**：Nemotron Shortcut 模型现在能配合 Eagle3 投机解码加速。

### 7. [Bugfix][Multimodal] Deinterleave packed audio frames in PyAV decoder (#76635)
- **代码层面**：在 `vllm/multimodal/media/audio.py` 的 `load_audio_pyav` 中，检测到非 planar 帧时执行 `arr.reshape(-1, nb_channels).T`，把交错排列变成 `(channels, samples)`。
- **新手概念课堂**：立体声音频在内存里可能是 `L0 R0 L1 R1 L2 R2...`（交错），也可能是 `L0 L1 L2... R0 R1 R2...`（平面）。PyAV 有时给交错格式，不转换就会把左右声道混在一起。
- **对你有什么影响**：用 PyAV 后端加载立体声音频不再变调/失真。

### 8. [Bugfix][Multimodal] Reject reducing audio to more than one channel (#76522)
- **代码层面**：`vllm/multimodal/audio.py` 的 `normalize_audio` 在 `target_channels > 1` 且需要降采样时直接抛 `ValueError`，不再静默 `audio[:target_channels]` 切片。
- **新手概念课堂**：以前 5.1 声道降立体声是"直接取前两个声道"，丢掉中置/环绕信息，听起来很奇怪。现在明确报错，让用户自己决定怎么混音。
- **对你有什么影响**：多声道音频配置错误时会立刻报错，而不是悄悄产出错误结果。

### 9. [XPU][CI] Expand nightly test coverage for Intel GPUs (#73021)
- **代码层面**：在 `.buildkite/intel_jobs/` 下多个 YAML 文件新增测试项：分布式通信、EPLB、tensor IPC 队列等。
- **新手概念课堂**：CI 就像"每天自动体检"，把更多测试加进夜间任务，能更早发现 Intel GPU 上的回归。
- **对你有什么影响**：Intel GPU 用户遇到的 bug 会更早被发现和修复。

### 10. [MM][CG] Support vision encoder CUDA graph for Nemotron-Parse (#74975)
- **代码层面**：在 `vllm/model_executor/models/nemotron_parse.py` 支持 encoder CUDA graph；新增 `tests/v1/cudagraph/test_encoder_cudagraph.py` 中 Nemotron-Parse 测试；更新设计文档表格。
- **新手概念课堂**：CUDA Graph 就像"把一段计算录成视频"，回放时不需要逐个启动 kernel，省去 CPU 调度开销。视觉编码器输入 shape 固定，很适合录图。
- **对你有什么影响**：Nemotron-Parse 多模态推理延迟降低。

### 11. [Bugfix][Core] Unblock scheduling after a failed async KV load (#59901)
- **代码层面**：`vllm/v1/core/sched/scheduler.py` 在遍历 `kv_holding_waiting` 队列时，若请求不再持有 KV 块（加载失败），用 `prepend_request` 挪回普通 `waiting` 队列；新增测试验证不会阻塞已加载请求的调度。
- **新手概念课堂**：就像排队买票，前面的人钱没带够（加载失败）还站在窗口，后面的人永远买不到。现在把"失败者"请出队伍重新排，后面的人就能正常买票。
- **对你有什么影响**：远端 KV 加载偶尔失败时，服务不会整体卡死。

### 12. [Recipe] GLM-5.3: add Hygon Channel INT4 W4A8 on BW1100 (DTK 26.10) (#76688)
- **代码层面**：在 `recipes/models/zai-org/GLM-5.3.yaml` 新增 `channel_int4_w4a8` 变体，包含 Hygon DCU 的 Docker 镜像、EP 参数、AITER MoE 后端等配置。
- **新手概念课堂**：Recipe 就像"菜谱"，告诉用户"这个模型在这块卡上要怎么配参数才能跑"。W4A8 是"权重 4bit、激活 8bit"的量化方案，省显存。
- **对你有什么影响**：用 Hygon DCU 跑 GLM-5.3 的用户有了官方推荐配置。

### 13. [Models][LoRA] Support Muse Spark packed attention projections (#70094)
- **代码层面**：在 `vllm/lora/layers/` 新增 `MuseSparkQKVOGateParallelLinear` 的 LoRA 适配，处理 Q/K/V/gate 四个投影打包在一个线性层的情况；测试验证 TP 分片和 adapter 替换逻辑。
- **新手概念课堂**：LoRA 就像"给模型贴便利贴"，只训练小矩阵。但 Muse Spark 把 Q/K/V/gate 打包成一个矩阵，便利贴要按正确顺序贴到对应位置，还要按 TP 分片对齐。
- **对你有什么影响**：Muse Spark 模型现在支持 LoRA 微调。

### 14. [Model] Honor max_video_tokens in Qwen2-VL memory profiling (#76150)
- **代码层面**：`vllm/model_executor/models/qwen2_vl.py` 在 `get_mm_max_tokens_per_item` 中读取 `cap_pixels_per_frame` 和 `max_video_tokens`，把 dummy video token 数限制在 90% 上限内。
- **新手概念课堂**：显存 profiling 时 vLLM 会造一个"最大可能的假视频"来预估显存。如果假视频比实际能处理的还大，就会过度预留显存，浪费空间。
- **对你有什么影响**：Qwen2-VL 视频场景显存利用率更高，能跑更长视频。

### 15. [Bugfix][Multimodal] Match Isaac's contiguous M-RoPE sections (#75974)
- **代码层面**：`vllm/model_executor/models/isaac.py` 删除 `mrope_interleaved` 参数，强制使用连续 T/H/W 分段；新增 PPL 测试。
- **新手概念课堂**：M-RoPE 是"多模态位置编码"，把位置信息分成时间/高度/宽度三段。交错（interleaved）和连续（contiguous）是两种排布方式，Isaac 模型实际用的是连续，之前代码误读了 checkpoint 里的标志。
- **对你有什么影响**：Isaac 模型输出质量与 HF 参考实现对齐。

### 16. [Bugfix][Model] Load Qwen3.5 pooling checkpoints saved by Transformers (#75182)
- **代码层面**：在 Qwen3.5 的模型映射中支持 `Qwen3_5TextModel`/`Qwen3_5TextForSequenceClassification` 等 Transformers 保存的架构名；文档新增 embedding/classify 表格行。
- **新手概念课堂**：模型 checkpoint 里的 `architectures` 字段就像"身份证上的职业"，vLLM 靠它决定用哪个类加载。Transformers 保存的 checkpoint 职业名和 vLLM 预期不一样，就加载失败。
- **对你有什么影响**：用 Transformers 微调后保存的 Qwen3.5 embedding/分类模型现在能直接加载。

### 17. [KV Offload] Commit a waiting load plan again instead of re-walking it (#74307)
- **代码层面**：`vllm/v1/kv_offload/` 中重构 load plan 的提交逻辑，等待中的 plan 在条件满足后重新 commit 而不是重新遍历；测试新增 `test_plan_readable_after_waiting_registers_the_stored_junction`。
- **新手概念课堂**：就像"点外卖"——以前每次检查订单状态都要重新走一遍菜单（re-walk），现在记住菜单（commit plan），状态变了直接确认。
- **对你有什么影响**：KV 卸载场景下调度开销降低，长上下文服务更流畅。

### 18. [Bugfix][Multimodal] Reject 2-D image arrays instead of splitting them (#76321)
- **代码层面**：`vllm/multimodal/parse.py` 的 `_parse_image_data` 新增检查：2D numpy/torch 数组直接抛 `ValueError`。
- **新手概念课堂**：2D 数组可能是"灰度图"也可能是"一批图像的列表"，代码以前会猜成后者，把一张灰度图拆成很多张 1D 图。现在明确拒绝，让用户自己转成 3D（CHW/HWC）。
- **对你有什么影响**：传错格式的图像会立刻报错，而不是产出诡异的解析结果。

### 19. [RL][AuxOutput] Drain pending object-store writes on pause, sleep, and checkpoint (#76185)
- **代码层面**：`AuxObjectWriter.flush()` 等待同步 put、Stage-2 MR 发送、drop marker 全部完成，超时抛 `TimeoutError`；在 pause/sleep/checkpoint 时调用。
- **新手概念课堂**：就像"写日记"——不能写完就合本子，要等墨水干（异步写完成）才能收起来。RL 训练暂停时如果没等写完，数据就丢了。
- **对你有什么影响**：RL 训练中辅助输出数据不再丢失。

### 20. [Perf] Add native sparse decode for 8, 16, and 32 query heads on SM90 (#71811)
- **代码层面**：更新 `cmake/external_projects/flashmla.cmake` 的 FlashMLA 版本，新增 SM90 稀疏 decode 的 `etap.cu` 和 SM100 MQA prefill 的多个 kernel 文件；测试更新 query padding 逻辑。
- **新手概念课堂**：稀疏 decode 就像"只读关键页的书"——长上下文里大部分 token 不重要，只算重要的那些。以前 8/16/32 head 要 padding 到 64 才能用 kernel，现在原生支持，省算力。
- **对你有什么影响**：DeepSeek-V4.1 在 H100/H200 上 decode 更快。

## sglang
## 💡 今日关键词

- **关键词：dLLM（扩散式大语言模型）调度与准入控制**
  - **一句话通俗解释**：dLLM 不是逐 token 生成，而是"一次性去噪一整块"，所以调度器要按"块"而不是按"token"来算内存和准入。
  - **为什么社区在关注**：今天有 4 个 commit（#60320–#60323）都在重构 dLLM 的 block 调度、准入和 KV 预算，说明这条路线正在从"能跑"走向"生产可用"。
  - **对新手意味着什么**：扩散式 LLM 是当前最热的新范式之一，调度/内存管理是它落地最缺人的方向，懂 GPU 内存 + 调度器的人非常抢手。

- **关键词：Mamba / 混合线性注意力 + 前缀缓存（checkpoint）**
  - **一句话通俗解释**：Mamba 这类状态空间模型没有 KV cache，但需要"状态检查点"，前缀复用和窗口回收都要围绕检查点做保护。
  - **为什么社区在关注**：连续 4 个 commit（#60046–#60051、#60173）在修 checkpoint 被覆盖、写入与 launch 绑定、prefill 检查点选择等深层 bug，说明混合注意力模型正在被大规模部署。
  - **对新手意味着什么**：SSM/Mamba 是下一代高效注意力的核心，理解"状态检查点 + radix cache"的组合是稀缺技能。

- **关键词：PD 分离（Prefill/Decode Disaggregation）的延迟分配策略**
  - **一句话通俗解释**：把"预填充"和"解码"拆到不同机器上跑，中间通过 RDMA 传 KV；今天新增了 `prefill_start` 策略，让解码端更早开始预留内存。
  - **为什么社区在关注**：#50467 和 #60450 都在打磨 PD 分离的握手、超时和重发逻辑，这是大规模推理服务降本增效的主战场。
  - **对新手意味着什么**：PD 分离是推理基础设施的"高薪岗位"，懂 Mooncake/NIXL/RDMA 的人非常吃香。

- **关键词：异构硬件适配（AMD ROCm / Intel XPU / 华为 Ascend NPU）**
  - **一句话通俗解释**：同一套 SGLang 代码要在 NVIDIA、AMD、Intel、华为的芯片上都跑得对、跑得快。
  - **为什么社区在关注**：今天有 AMD（VDN-H3 扩散模型）、Intel XPU（rerank 测试）、Ascend NPU（Qwen-Image 2.1）三个平台的 commit，说明"去 NVIDIA 化"是真趋势。
  - **对新手意味着什么**：会写跨平台 kernel 或做硬件适配的工程师极度稀缺，尤其是 ROCm 和 Ascend 生态。

- **关键词：CUDA Graph / NPU Graph 的启动竞态与重放控制**
  - **一句话通俗解释**：把模型前向"录制"成图，之后直接重放，省掉 launch 开销；但输入更新和图重放之间容易打架。
  - **为什么社区在关注**：#60014 修了 NPU graph 首次重放的竞态，这是性能优化的"最后一公里"。
  - **对新手意味着什么**：CUDA Graph 是推理加速的必备技能，理解"录制-重放-输入更新"的时序关系是进阶门槛。

---

## 🧪 重要知识点 & 动手实验

### 知识点 1：dLLM 的"块大小"校验与准入控制（Commit 3、4、5、6）

- **是什么**：扩散式 LLM（dLLM）一次生成一整个 block，所以 `block_size` 必须 ≥ 1（Nemotron 要求 ≥ 2），且准入时要保证 KV 预算能装下"第一个去噪块"。
- **为什么重要**：如果 `block_size` 小于模型要求或 KV 预算不够装一个块，请求会卡死或结果错误。今天 #60323 就是把校验从"硬编码在 config" 抽象成 `min_block_size` 类属性 + `validate_block_size` 类方法，方便各算法复用。
- **动手试试**：
  ```python
  # 模拟 dLLM 的 block_size 校验逻辑
  class DllmAlgorithm:
      min_block_size = 1
      @classmethod
      def validate_block_size(cls, block_size):
          if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size < cls.min_block_size:
              raise ValueError(f"{cls.__name__} block_size must be an integer >= {cls.min_block_size}")

  class NemotronFastDiffuser(DllmAlgorithm):
      min_block_size = 2

  # 测试
  try:
      NemotronFastDiffuser.validate_block_size(1)
  except ValueError as e:
      print("正确拒绝:", e)
  NemotronFastDiffuser.validate_block_size(4)
  print("正确通过")
  ```
- **预期结果**：看到 `NemotronFastDiffuser block_size must be an integer >= 2` 被抛出，然后 `4` 通过。理解"类属性 + 类方法覆盖"这种 Python 惯用法。

---

### 知识点 2：Mamba 检查点被覆盖的保护（Commit 7）

- **是什么**：Mamba 模型有两个"跟踪槽位"（tracking slot），当 decode 位置跨越 checkpoint 边界时，要先把旧槽位"认领"（claim）住，防止新写入覆盖还没被读取的旧检查点。
- **为什么重要**：如果旧检查点被覆盖，前缀缓存会读到错误状态 → 输出乱码，而且这种 bug 极难复现（只在特定 seq_len 边界触发）。
- **动手试试**：
  ```python
  # 用一个最小模型模拟"检查点认领"逻辑
  class FakeKV:
      def __init__(self):
          self.mamba_prev_track_seqlen = None
          self.mamba_last_track_seqlen = None
          self.owned_kv_len = lambda: 100

  class FakeBatch:
      def __init__(self):
          self.tree_cache = type("TC", (), {
              "window_slots": lambda self: [],
              "is_session_owned": lambda self, req: False,
          })()

  def claim_eager_write(batch, kv):
      previous = kv.mamba_prev_track_seqlen
      if previous is None:
          return True
      latest = kv.mamba_last_track_seqlen
      if (latest is not None and previous <= kv.owned_kv_len() < latest
          and not batch.tree_cache.window_slots()
          and not batch.tree_cache.is_session_owned(None)):
          return False
      return True

  kv = FakeKV()
  kv.mamba_prev_track_seqlen = 50
  kv.mamba_last_track_seqlen = 200
  print("是否允许覆盖:", claim_eager_write(FakeBatch(), kv))  # False
  ```
- **预期结果**：输出 `False`，即"拒绝覆盖"。理解 `previous <= owned < latest` 这个区间判断的意图：请求还卡在两个检查点之间时，不能覆盖旧槽。

---

### 知识点 3：NPU Graph 首次重放要等输入更新（Commit 2）

- **是什么**：CUDA/NPU Graph 录制后可以反复重放，但重放前必须先把输入（如 `seq_lens`）更新到设备。首次重放时如果不等更新完成就重放，会读到旧数据。
- **为什么重要**：这是典型的"异步竞态"bug。后续重放可以和 host 更新重叠（靠 event 保护），但首次必须同步。
- **动手试试**：
  ```python
  import threading, time

  class FakeGraph:
      def __init__(self):
          self.replayed_keys = set()
          self.log = []
      def update(self):
          self.log.append("update_start")
          time.sleep(0.1)
          self.log.append("update_done")
      def replay(self):
          self.log.append("replay")

  g = FakeGraph()
  key = "shape_1"

  # 首次：先等 update 完成再 replay
  t = threading.Thread(target=g.update)
  t.start(); t.join()      # 等待完成
  g.replay()
  g.replayed_keys.add(key)
  print("首次顺序:", g.log)

  # 后续：重叠执行
  g.log.clear()
  t = threading.Thread(target=g.update)
  t.start()
  g.replay()               # 不等 update
  t.join()
  print("后续顺序:", g.log)
  ```
- **预期结果**：首次是 `update_start → update_done → replay`；后续是 `update_start → replay → update_done`。理解"首次同步、后续重叠"的优化思路。

---

### 知识点 4：PD 分离的 `prefill_start` 分配策略（Commit 20）

- **是什么**：PD 分离中，decode 端什么时候为请求预留 KV 内存？`early` 是请求一到就预留；`prefill_complete` 是 prefill 算完再预留；今天新增 `prefill_start` 是 prefill 一开始调度就预留。
- **为什么重要**：预留太早浪费内存，太晚拖慢首 token。`prefill_start` 让 KV 传输和剩余 prefill chunk 重叠，缩短端到端延迟。
- **动手试试**：
  ```python
  import time

  def simulate(policy):
      t0 = time.time()
      # 模拟 prefill 分 4 个 chunk，每个 0.1s；KV 传输 0.2s
      if policy == "early":
          reserve_t = 0.0
          transfer_start = 0.0
      elif policy == "prefill_complete":
          reserve_t = 0.4
          transfer_start = 0.4
      elif policy == "prefill_start":
          reserve_t = 0.0
          transfer_start = 0.0   # 第一个 chunk 开始就能传
      prefill_end = 0.4
      transfer_end = transfer_start + 0.2
      total = max(prefill_end, transfer_end)
      print(f"{policy:18s} 首 token 就绪时间 ≈ {total:.2f}s")

  for p in ["early", "prefill_complete", "prefill_start"]:
      simulate(p)
  ```
- **预期结果**：`prefill_start` 总时间最短（0.4s），`prefill_complete` 最长（0.6s）。理解"重叠"如何省时间。

---

### 知识点 5：ROCm 上 VDN-H3 混合窗口注意力的后端分派（Commit 13）

- **是什么**：VDN-H3 是一种混合注意力（窗口 softmax + 线性分支）。CUDA 上用 FlashAttention varlen，ROCm 上今天新增了 AITER fmha v3 varlen 路径。
- **为什么重要**：不同 GPU 厂商的 kernel 库不一样，代码里要用 `current_platform` 分派。这是"一次编写，多平台运行"的典型模式。
- **动手试试**：
  ```python
  # 模拟平台分派逻辑
  class Platform:
      def __init__(self, name): self.name = name
      def is_rocm(self): return self.name == "rocm"
      def is_cuda(self): return self.name == "cuda"

  def pick_window_kernel(platform):
      if platform.is_rocm():
          return "aiter.flash_attn_varlen_func"
      if platform.is_cuda():
          return "flash_attn_varlen_func"
      raise NotImplementedError

  for p in ["cuda", "rocm"]:
      print(p, "->", pick_window_kernel(Platform(p)))
  ```
- **预期结果**：`cuda -> flash_attn_varlen_func`，`rocm -> aiter.flash_attn_varlen_func`。理解"按平台选 kernel"的工程模式。

---

## 🔥 重要更新

- **#60320–#60323（dLLM 调度重构四连击）**：把 dLLM 的 block 调度从 prefill 记账中彻底分离，新增 `DllmAdmission` 类，并修复了"预算小于一个块"和"KV 卡住"的问题。**这是 dLLM 走向生产的关键重构**，如果你在用扩散式 LLM，务必关注。
- **#60046–#60051 + #60173（Mamba 检查点保护）**：连续 5 个 commit 修复 Mamba/混合注意力模型的前缀缓存检查点被覆盖、写入与 launch 未绑定等深层 bug。**如果你部署 Mamba、Jamba、Zamba 等混合模型，这些修复直接影响正确性**。
- **#50467（PD 分离 `prefill_start` 策略）**：新增延迟分配策略，让 KV 传输与 prefill 计算重叠，缩短首 token 延迟。**大规模 PD 分离部署的性能优化新选项**。
- **#55356（AMD ROCm 支持 VDN-H3）**：MiniMax H3 扩散模型正式支持 MI355X，AMD 生态再下一城。**ROCm 用户现在可以跑 H3 扩散模型了**。

---

## 📋 逐条解读

### 1. [Test] [Intel] rerank: Compare XPU decoder-rerank scores with an FP32 HF reference (#60252)
- **代码层面**：改的是 `test/registered/xpu/test_xpu_rerank.py`，把 HuggingFace 参考实现的 `torch_dtype` 从 `bfloat16` 改成 `float32`（新增 `HF_TORCH_DTYPE` 常量）。
- **新手概念课堂**：BF16 精度低（8 位尾数），不同 torch 版本的舍入行为不一样，用它做参考基准会导致测试"时好时坏"。FP32 精度高（23 位尾数），是稳定的"黄金标准"。就像用 0.01mm 精度的尺子去校准 1mm 精度的尺子，而不是反过来。
- **对你有什么影响**：如果你在 Intel XPU 上跑 rerank 模型，测试结果会更稳定，不会因为 torch 版本升级而莫名失败。

### 2. [Fix] [NPU] graph: Wait for input updates before first replay (#60014)
- **代码层面**：改的是 `npu_cudagraph_backend.py`，新增 `_replayed_graph_keys` 集合。`replay_with_input_update` 里判断：如果这个 shape 是第一次重放，就先 `update_future.result()` 等更新完成再 `graph.replay()`；后续重放则先 replay 再等更新。
- **新手概念课堂**：NPU Graph 像"录好的电影"，重放就是"再放一遍"。但电影里的"输入数据"（如 seq_lens）可能被 host 改了。第一次放之前必须确认新数据到位，否则放的是旧数据。后续放的时候可以"边放边改"，因为有 event 保护。
- **对你有什么影响**：NPU 用户启动服务时不会再遇到"第一次生成结果错乱"的诡异 bug。

### 3. [Fix] dllm: Reject prefill budgets smaller than one denoising block (#60323)
- **代码层面**：在 `DllmAlgorithm` 基类加 `min_block_size = 1` 和 `validate_block_size` 类方法；`NemotronFastDiffuser` 覆盖为 `min_block_size = 2`，删掉自己的硬编码校验；`config.py` 改为调用 `algorithm_cls.validate_block_size`。
- **新手概念课堂**：这是"面向对象继承 + 模板方法"的教科书用法。基类定义默认值和方法，子类只覆盖差异部分。就像公司有通用请假流程，各分公司只改"最小请假单位"。
- **对你有什么影响**：用 Nemotron 扩散模型时，如果 `block_size` 配错会得到清晰的报错，而不是跑一半崩掉。

### 4. [Refactor] dllm: Separate whole block checks from context sizing (#60322)
- **代码层面**：`dllm/admission.py` 重构 `add_staged`，把"整块检查"和"上下文大小计算"拆开。新增 `_fresh_limit`（算新块上限）和 `_can_try_incoming`（判断能否继续尝试）两个方法。
- **新手概念课堂**：这是"单一职责原则"的实践。原来一个大函数干两件事，现在拆成两个小函数，各自职责清晰。就像原来一个人既做饭又洗碗，现在分工，效率更高也更容易调试。
- **对你有什么影响**：dLLM 调度逻辑更清晰，后续 bug 更少，性能也可能因逻辑简化而提升。

### 5. [Fix] dllm: Retry rejected requests safely and recover from KV stalls (#60321)
- **代码层面**：`dllm/admission.py` 新增 `blocked_on_kv` 状态、`_output_span` 方法计算输出跨度；`_incoming_block` 返回的 `BlockConstraint` 新增 `input_tokens` 和 `output_tokens` 字段。文档更新了错误信息。
- **新手概念课堂**：KV 内存不够时，请求会被"拒绝"。但拒绝不代表永远不能跑——如果后续有请求释放了 KV，这个请求应该能重试成功。这就是"KV stall 恢复"。
- **对你有什么影响**：高负载下 dLLM 请求不会因为一次拒绝就永久卡住，系统更健壮。

### 6. [Refactor] dllm: Separate block scheduling from prefill accounting (#60320)
- **代码层面**：新增 `python/sglang/srt/dllm/admission.py` 文件，定义 `DllmAdmission` 类和 `block_quota` 函数。`llada_image/conditioning.py` 删掉 `dllm_config=None` 参数。
- **新手概念课堂**：这是"关注点分离"——把"dLLM 特有的块调度"从"通用的 prefill 记账"里抽出来。就像把"快递分拣"从"仓库管理"里独立出来，各管各的。
- **对你有什么影响**：dLLM 和普通 prefill 的代码不再互相纠缠，未来加新 dLLM 算法更容易。

### 7. [Fix] mem_cache: Protect the previous checkpoint from overlapping writes (#60173)
- **代码层面**：`decode_tracking.py` 新增 `_claim_eager_write` 函数，在 `prepare_decode_tracking` 和 `prepare_verify_tracking` 里调用，判断是否允许覆盖旧检查点槽位。
- **新手概念课堂**：Mamba 模型有两个"检查点槽位"，像接力赛的"接力棒"。旧棒还没交接完，不能把新棒塞进同一个槽。`_claim_eager_write` 就是"交接确认"。
- **对你有什么影响**：Mamba 混合模型在 decode 阶段跨越检查点边界时，前缀缓存不会被破坏，输出更稳定。

### 8. [Fix] mem_cache: Bind decode checkpoints to the launches that write them (#60046)
- **代码层面**：`prefill_track_metadata.py` 把 `PrefillTrackMetadata` 类替换为 `StateTrackMetadata`（带 `indices` 字段）；`req.py` 等文件有大量改动（截断）。
- **新手概念课堂**：GPU 是异步执行的，host 提交一个 kernel 后立即返回。如果"检查点写入"和"检查点读取"没有正确绑定到同一次 launch，就可能读到未完成的数据。这是"异步编程"的经典坑。
- **对你有什么影响**：Mamba 模型的 decode 检查点更可靠，减少偶发的输出异常。

### 9. [Refactor] mem_cache: Separate prefill checkpoint selection from attention encoding (#60051)
- **代码层面**：`mamba_utils.py` 新增 `SnapshotGrid` 类（`chunk_size` 字段 + `for_model` 工厂方法 + `is_last_complete` 判断）；`hybrid_linear_attn_backend.py` 改用 `SnapshotGrid.for_model`。
- **新手概念课堂**：`SnapshotGrid` 是"检查点网格"——每隔多少 token 存一个检查点。把它抽象成类，就像把"每 64 个字符换行"的规则写成一个可配置的"排版器"。
- **对你有什么影响**：Mamba 检查点间隔可配置，不同模型可以有自己的网格大小。

### 10. [Refactor] mem_cache: Move prefill resource pricing into memory budgets (#60050)
- **代码层面**：`schedule_batch.py` 把 `resets_swa_window` 换成 `prefill_replay_resets`；`planner.py` 把 `PrefillAdder._replay_len` 换成 `prefill_replay_len`。
- **新手概念课堂**：这是"依赖倒置"——原来调度器直接调 `PrefillAdder` 的内部方法，现在改成调独立函数。就像原来你要直接找某个员工办事，现在改成走前台统一接口。
- **对你有什么影响**：内存预算逻辑更集中，未来调优更容易。

### 11. [Refactor] scheduler: Scope provisional prefix matches to prefill admission (#60049)
- **代码层面**：`llada_image/conditioning.py` 用 `with self.tree_cache.prefill_scan(...) as scan:` 包裹准入逻辑；`decode.py` 把 `cow_mamba` 参数换成 `match_mode=PrefixMatchMode.PREFILL`；`dllm/mixin/scheduler.py` 用 `.scan_verdict`。
- **新手概念课堂**：`with` 语句是 Python 的"上下文管理器"，保证资源（这里是前缀匹配的锁）自动释放。就像"借书证"——借书时登记，还书时自动注销。
- **对你有什么影响**：前缀匹配的锁管理更安全，不会因为异常导致死锁。

### 12. [Test] [NPU] HiCache: Fix zero L2 host hit rate in DeepSeek-V4.1-Flash 1P1D Mooncake case (#60407)
- **代码层面**：改的是 NPU HiCache 测试文件，把每组 prompt 数从 3 改成 8（`gsp_prompts_per_group = 8`），总请求数从 48 改成 128，并更新了注释解释 DP8 下的命中逻辑。
- **新手概念课堂**：DP8 意味着 8 个数据并行 rank，每个 rank 有自己的 L2 缓存。round-robin 负载均衡会把请求分散到不同 rank，所以要把每组 prompt 数加到足够多，才能让每个 rank 都看到重复前缀，从而触发 L2 命中。
- **对你有什么影响**：NPU 上跑 DeepSeek-V4.1 的 HiCache 测试更稳定，不会因为负载分布问题误报。

### 13. [Feat] [AMD] diffusion: Serve VDN-H3 (hybrid_window_attn_h3) on ROCm (#55356)
- **代码层面**：`hybrid_window_attn_h3.py` 新增 `_rocm_window_kernel()` 函数，用 `current_platform` 分派到 AITER 的 `flash_attn_varlen_func`；文档更新了 ROCm 支持说明。
- **新手概念课堂**：AITER 是 AMD 的注意力 kernel 库，相当于 NVIDIA 的 FlashAttention。`_rocm_window_kernel()` 就是"在 AMD 上找对工具"的分派器。
- **对你有什么影响**：AMD MI355X 用户现在可以跑 MiniMax H3 扩散模型了，性能接近 CUDA 版本。

### 14. [Feat] [NVIDIA] Deepseek-V4.1: Enable decode DP with Prefill CP on a colocate worker (#45729)
- **代码层面**：`arg_groups/fields/parallel.py` 把 `enable_cp_decode_attn_tp`（bool）换成 `cp_decode_attn_mode`（Optional[str]，可选 `tp`/`dp`）；文档和 `field_order.py` 同步更新。
- **新手概念课堂**：CP = Context Parallelism（上下文并行），把长 prompt 切到多卡；DP = Data Parallelism（数据并行），不同请求分到不同卡。`cp_decode_attn_mode=dp` 意味着 decode 时把 query 行分到多卡，KV 复制——适合 SM90 上 DeepSeek-V4.1。
- **对你有什么影响**：DeepSeek-V4.1 用户可以用新参数 `--cp-decode-attn-mode dp` 获得更好的 decode 性能，旧参数 `--enable-cp-decode-attn-tp` 已废弃。

### 15. [Fix] inkling: Fix test_inkling_checkpoint_indices after #56648 (#60457)
- **代码层面**：测试文件里给 `EAGLEDraftExtendCudaGraphRunner.captures_top1` 打 patch 返回 `False`，因为 #56648 之后默认行为变了，测试需要显式关闭 top-1 capture。
- **新手概念课堂**：`unittest.mock.patch` 是"临时替换"——测试期间把某个方法换成假的，测试完自动恢复。就像"排练时用道具枪代替真枪"。
- **对你有什么影响**：普通用户无感知，但开发者跑 inkling 测试时不会再失败。

### 16. [Feat] mem_cache: Add sub_allocators property to SWATokenToKVPoolAllocator (#60390)
- **代码层面**：`allocator/swa.py` 新增 `sub_allocators` 属性，返回 `(full_attn_allocator, swa_attn_allocator)` 元组；测试文件加 `backend.max_num_pages = 512`。
- **新手概念课堂**：SWA = Sliding Window Attention（滑动窗口注意力）。这个 allocator 管理两种 KV 池（full attention 和 SWA），`sub_allocators` 暴露它们便于外部遍历/调试。
- **对你有什么影响**：开发者可以更方便地检查 SWA 分配器的内部状态，便于调试。

### 17. [Feat] [NPU] diffusion: Support Qwen-Image 2.1 and Turbo on Ascend (#44056)
- **代码层面**：CI workflow 新增"Prefetch image-edit inputs"步骤；文档新增 Ascend A3 64GB 的性能数据行（19.6s 生成 / 23.1s 编辑 / 31.1 GiB 显存）。
- **新手概念课堂**：Ascend NPU 是华为的 AI 芯片，A3 是它的新一代产品。这个 commit 让 Qwen-Image 2.1 扩散模型能在华为芯片上跑，且性能数据已实测。
- **对你有什么影响**：华为 NPU 用户现在可以部署 Qwen-Image 2.1 和 Turbo 版本，文档里有实测性能。

### 18. [Test] attention: Set the TRTLLM draft fixture page limit from its table (#60451)
- **代码层面**：测试文件里加 `backend.max_num_pages = metadata.page_table.shape[1]`，让 fixture 的 page 上限从 page_table 的形状推导。
- **新手概念课堂**：这是"测试数据自洽"——测试里构造的 page_table 是 512 列，但 backend 不知道这个上限，导致越界。加一行从数据推导上限，测试就稳了。
- **对你有什么影响**：普通用户无感知，但 TRTLLM 相关测试更稳定。

### 19. [Fix] disaggregation: Reset _transfer_state_bytes on speculative resend (#60450)
- **代码层面**：`disaggregation/common/conn.py` 的 `reset_for_resend` 把 `self._transfer_num_state_indices = 0` 改成 `self._transfer_state_bytes = 0`（原来清错了属性）；测试新增 `test_reset_for_resend_counts_only_the_rebuilt_sends_state_bytes`。
- **新手概念课堂**：这是一个"属性名拼写错误"类 bug——重置时清了一个从未被读取的属性，真正需要清的 `_transfer_state_bytes` 没清，导致重发时字节数被重复计数。就像记账时擦错了白板。
- **对你有什么影响**：PD 分离下使用推测解码时，KV 传输的字节统计更准确，不会虚高。

### 20. [Perf] disaggregation: Add prefill_start deferred decode allocation policy (#50467)
- **代码层面**：`arg_groups/fields/disagg.py` 新增 `prefill_start` 选项；文档详细说明三种策略（`early`/`prefill_complete`/`prefill_start`）的时序差异和超时语义。
- **新手概念课堂**：这是"何时预留内存"的三种策略：
  - `early`：请求一到就预留（浪费内存但快）
  - `prefill_complete`：prefill 算完再预留（省内存但慢）
  - `prefill_start`：prefill 一开始调度就预留（折中，KV 传输与 prefill 重叠）
- **对你有什么影响**：PD 分离部署时可以用 `--disaggregation-decode-allocation-policy prefill_start` 获得更好的延迟-内存平衡，尤其适合长 prefill 场景。

---
> 🤖 Generated by [daily-llm-tracker](https://github.com/ball-out-of-tune/daily-llm-tracker)