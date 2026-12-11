# 🚀 vLLM & SGLang 每日更新 — 2026-12-11

> 自动生成于 2026-12-11 17:06 UTC | AI 解读: ✅ 含代码解读

## vllm
## 💡 今日关键词（放在最前面！）

- **关键词：ROCm / AMD 异构适配**
  - 一句话通俗解释：让 vLLM 在 AMD GPU（ROCm 平台）上也能正确跑量化模型（AWQ），而不是只有 NVIDIA CUDA 能用。
  - 为什么社区在关注：Commit 1、11 都在处理 ROCm/XPU 平台差异，说明 vLLM 正在从"NVIDIA 优先"走向"多硬件后端齐头并进"，AMD 的 MI 系列 GPU 在推理市场越来越有存在感。
  - 对新手意味着什么：如果你只会写 CUDA，可以开始了解 HIP/ROCm——同一套代码要在两套硬件上跑，是当下最稀缺的工程能力之一。

- **关键词：Rust 前端与 Python 行为对齐（Parity）**
  - 一句话通俗解释：vLLM 正在用 Rust 重写 API 服务器（更快、更省内存），但要保证"同样的请求，Python 和 Rust 返回一模一样的结果"。
  - 为什么社区在关注：Commit 9、13、14、15、16、17 全是 Rust 前端相关，说明 Rust 重写已进入"逐字节对齐"的深水区，这是大型项目重写时最容易被忽视也最难的阶段。
  - 对新手意味着什么：学习"如何验证两套实现行为一致"（conformance test / golden file）是测试工程的硬技能，比写业务代码更值钱。

- **关键词：多模态（Multimodal）处理管线**
  - 一句话通俗解释：让大模型"看图/看视频"，涉及图像切块（tiling）、token 布局、预处理缓存等一整套流程。
  - 为什么社区在关注：Commit 2、7、8、12、18 都在修多模态的细节 bug（切块与 HuggingFace 不一致、缓存失效、PPL 测试的 token 掩码），说明多模态已经从"能跑"进入"跑得和官方一致"的精细化阶段。
  - 对新手意味着什么：多模态是当前最热的应用方向，但坑极多——图像预处理差一个像素，模型输出就可能全错。

- **关键词：批不变性（Batch Invariance）与确定性推理**
  - 一句话通俗解释：同一个请求，无论单独跑还是和其他请求一起批量跑，结果必须**逐比特相同**。
  - 为什么社区在关注：Commit 11、20 都在做这件事，因为 RL 训练（强化学习）需要推理结果可复现，否则训练信号会抖动。
  - 对新手意味着什么：浮点运算的"顺序决定结果"是数值计算的核心认知，理解它你就懂了为什么 GPU 上"看起来一样"的代码结果会不一样。

- **关键词：GPU Kernel 级性能调优（Cluster / TMA / mbarrier）**
  - 一句话通俗解释：直接手写 CUDA kernel，用 Hopper/Blackwell 的集群（cluster）、TMA 异步拷贝、mbarrier 同步等高级特性榨干 GPU。
  - 为什么社区在关注：Commit 5、10 是 TopK kernel 的性能调优与同步 bug 修复，说明 vLLM 已经在为下一代 GPU 架构（SM90/SM100）做深度优化。
  - 对新手意味着什么：这是"性能工程师"的天花板技能，门槛高但护城河极深。


## 🧪 重要知识点 & 动手实验

### 知识点 1：量化模型的平台路由（Quantization Method Dispatch）

- **是什么**：同一个量化模型（如 AWQ 4bit），在不同硬件上要走不同的 kernel 实现。vLLM 用"quant method"这个抽象层来选路：CUDA 上走 Marlin kernel，ROCm 上没有 Marlin，就得走另一条路。
- **为什么重要**：Commit 1 修的就是这个——ROCm 上 AWQ 的 zero-point（非对称量化）被错误地路由到了 `AutoAWQLinearMethod`，绕过了 ROCm 真正注册的 W4A16 kernel，导致性能没发挥出来。不懂这层抽象，你在 AMD 上跑量化模型会"能跑但很慢"，且完全不知道为什么。
- **动手试试**：
  ```python
  # 不需要 GPU，纯逻辑演示"平台决定实现"的分发模式
  from enum import Enum

  class Platform(Enum):
      CUDA = "cuda"
      ROCM = "rocm"

  def choose_kernel(platform: Platform, has_zero_point: bool) -> str:
      if platform == Platform.CUDA:
          return "marlin_kernel"
      if platform == Platform.ROCM:
          # ROCm 没有 Marlin，但有 W4A16 kernel（通过 marlin 风格的 dispatch 到达）
          return "rocm_w4a16_kernel" if has_zero_point else "fallback_linear"
      return "fallback_linear"

  print(choose_kernel(Platform.ROCM, has_zero_point=True))   # rocm_w4a16_kernel
  print(choose_kernel(Platform.ROCM, has_zero_point=False))  # fallback_linear
  ```
- **预期结果**：你会看到"非对称量化（有 zero point）走高性能 kernel，对称量化走回退路径"——这正是 Commit 1 里两个测试（`test_rocm_asymmetric_...` 和 `test_rocm_symmetric_...`）在验证的行为。

### 知识点 2：批不变性（Batch Invariance）

- **是什么**：同一个输入，batch size = 1 和 batch size = 32 时，输出必须**逐比特相同**。这要求所有归约运算（求和、求均值）的顺序固定，不能依赖 batch 大小。
- **为什么重要**：Commit 11 给 LayerNorm 写了一个固定归约顺序的 Triton kernel；Commit 20 修的是 FP32 logits 不连续导致采样结果不同。RL 训练时如果推理结果随 batch 抖动，梯度信号就是噪声。
- **动手试试**：
  ```python
  import torch

  # 浮点加法不满足结合律：(a+b)+c != a+(b+c)
  a = torch.tensor([1e16], dtype=torch.float32)
  b = torch.tensor([1.0], dtype=torch.float32)
  c = torch.tensor([-1e16], dtype=torch.float32)

  print("(a+b)+c =", ((a + b) + c).item())  # 0.0
  print("a+(b+c) =", (a + (b + c)).item())  # 1.0  <- 顺序不同，结果不同！
  ```
- **预期结果**：两个数学上相等的表达式给出不同结果。这就是为什么 GPU 上并行归约（不同线程数、不同 batch 大小）会导致结果不一致——批不变性 kernel 必须人为固定归约树的结构。

### 知识点 3：多模态图像切块与 HuggingFace 对齐

- **是什么**：视觉模型（如 Nemotron-VL）会把大图切成多个小块（tile/patch）分别编码。切块策略（块大小、数量、缩放比例）必须和 HuggingFace 官方实现完全一致，否则模型看到的"图"就不一样。
- **为什么重要**：Commit 2 发现 vLLM 的切块和 HF 差了 2 倍缩放（`orig_width=width` vs `width * 2`），导致 PPL 测试数值对不上。这种 bug 不会崩溃，只会让输出"微妙地不对"。
- **动手试试**：
  ```python
  from PIL import Image

  img = Image.new("RGB", (512, 512), (255, 0, 0))
  print("原图尺寸:", img.size)

  # 模拟两种切块策略
  def tile_count(w, h, tile=256):
      return (w // tile) * (h // tile)

  print("直接切块:", tile_count(*img.size))          # 4
  print("先放大2倍再切:", tile_count(img.size[0]*2, img.size[1]*2))  # 16
  ```
- **预期结果**：同样的图，两种策略得到的 patch 数量差 4 倍，喂给模型的 token 数就完全不同——这就是 Commit 2 里 `test_nemotron_vl.py` 把 `orig_width=width` 改成 `width * 2` 的原因。

### 知识点 4：SSE 流式响应的一致性测试（Conformance Test）

- **是什么**：LLM 的 API 用 SSE（Server-Sent Events）逐 token 推送结果。Rust 和 Python 两套实现必须对同一段"录制的 SSE 流"解析出完全相同的结果（token 数、文本、ITL 采样数）。
- **为什么重要**：Commit 9 引入了 `stream_cases.json` 共享测试夹具，Python 和 Rust 客户端跑同一份数据。这是"重写系统时保证行为一致"的标准做法——不靠人眼对比，靠共享 golden file。
- **动手试试**：
  ```python
  import json

  # 一个最小的 SSE 流解析器（简化版）
  sse_data = """data: {"choices":[{"delta":{"content":"Hello"}}]}

  data: {"choices":[{"delta":{"content":" world"}}]}

  data: [DONE]

  """

  text = ""
  for line in sse_data.splitlines():
      if line.startswith("data: ") and line != "data: [DONE]":
          chunk = json.loads(line[6:])
          text += chunk["choices"][0]["delta"]["content"]

  print(repr(text))  # 'Hello world'
  ```
- **预期结果**：你能从原始 SSE 字节流里还原出完整文本。真实的 conformance test 就是把这个过程在两个语言实现里各跑一遍，断言结果相同。

### 知识点 5：CUDA mbarrier 的 acquire/release 语义

- **是什么**：`mbarrier` 是 GPU 上用于线程块内/跨块同步的屏障。`sem_relaxed` 不保证内存可见性，`sem_acquire` 才保证"等到数据真的可读了"。
- **为什么重要**：Commit 10 把 `sem_relaxed` 改成 `sem_acquire`，并去掉了"只有 lane 0 等待、其他线程 syncwarp"的优化——因为 TMA 拷贝完成的数据，其他线程必须真正"看见"才能读，否则会读到旧数据（竞态）。
- **动手试试**（概念模拟，无需 GPU）：
  ```python
  import threading

  data = None
  ready = threading.Event()

  def producer():
      global data
      data = [1, 2, 3]   # 写数据
      ready.set()        # "release"：数据写完才通知

  def consumer():
      ready.wait()       # "acquire"：等到通知才读
      print("读到:", data)

  t = threading.Thread(target=producer)
  t.start()
  consumer()
  t.join()
  ```
- **预期结果**：consumer 一定能读到 `[1, 2, 3]`。如果把 `ready.wait()` 去掉（等价于 `sem_relaxed`），consumer 可能读到 `None`——这就是 GPU 上 relaxed 语义的经典竞态。


## 🔥 重要更新

- **Commit 1（ROCm AWQ 路由）**：AMD GPU 上跑 AWQ 量化模型终于能走对高性能 kernel 了，这是 ROCm 生态可用性的实质提升。
- **Commit 10（cooperative_topk 同步修复）**：修复了 TMA + mbarrier 的内存可见性 bug，这是**会导致偶发错误结果**的严重正确性问题，影响 SM90/SM100 上的 TopK 算子。
- **Commit 3（lm_head-only LoRA 修复）**：只对 lm_head 做 LoRA 微调的模型之前 warmup 会直接 `StopIteration` 崩溃，现在修好了——对做 LoRA 微调的用户是刚需。
- **Commit 8（多模态缓存 skip 标记）**：`skip_mm_cache` 之前只作用于渲染层，引擎层还在缓存，导致后续请求命中不了缓存——是个隐蔽的性能回归修复。


## 📋 逐条解读

### 1. [ROCm] Route AWQ linear through choose_mp_linear_kernel
- **代码层面**：改的是 `auto_awq.py` 的 `get_quant_method`。在 ROCm 平台上，当 AWQ 配置有 zero point（非对称量化）时，返回 `AutoAWQMarlinLinearMethod`（它会分发到 ROCm 注册的 W4A16 kernel），而不是 `AutoAWQLinearMethod`（绕过高性能 kernel）。同时新增两个测试验证"非对称走高性能、对称走回退"。
- **新手概念课堂**：就像快递分拣——同一个包裹（AWQ 模型），在 CUDA 仓库有专门的传送带（Marlin），在 ROCm 仓库没有，但有个"仿 Marlin 的传送带"（W4A16 kernel）。之前 ROCm 的分拣员不认识这个包裹，直接扔进了慢速人工通道。
- **对你有什么影响**：如果你在 AMD GPU 上跑 AWQ 量化模型，性能会明显提升；对称量化（无 zero point）仍走回退路径，不会报错。

### 2. [Bugfix][MM] Match HF image tiling for Eagle2.5-VL and Llama-Nemotron-Nano-VL
- **代码层面**：`eagle2_5_vl.py` 把图像处理器从 InternVL 的换成 Nemotron-VL 的；测试里把图像尺寸减半（因为内部会放大 2 倍）、PPL 期望值相应更新。核心是让 vLLM 的切块逻辑和 HuggingFace 完全一致。
- **新手概念课堂**：视觉模型把图切成小方块（patch）编码。如果 vLLM 切 4 块、HF 切 16 块，模型看到的"图"就不一样，输出自然对不上。这就像两个人看同一张照片，一个用放大镜看、一个肉眼看，描述会不同。
- **对你有什么影响**：Eagle2.5-VL 和 Nemotron-Nano-VL 的输出会更接近官方实现，PPL 指标对得上。

### 3. [Bugfix][LoRA] Fix lm_head-only LoRA warmup and enable lm_head LoRA on Qwen4Exp
- **代码层面**：`model_manager.py` 的 `create_dummy_lora` 之前通过遍历 `model.named_modules()` 找 LoRA 层，但 lm_head 的 LoRA 包装器注册名是 `lm_head`、实际挂在 `logits_processor` 下，遍历找不到。改成直接遍历 `self.modules`（注册表）。测试新增 `test_dummy_lora_covers_lm_head`。
- **新手概念课堂**：就像你在通讯录里按"住址"找朋友，但有个朋友登记的是"公司地址"——按住址永远找不到。改成按"姓名"（注册表 key）找就对了。
- **对你有什么影响**：只对 lm_head 做 LoRA 微调的模型（常见于输出层适配）之前启动就崩，现在能正常跑；Qwen4Exp 也支持 lm_head LoRA 了。

### 4. [Spec Decode][MRV2] Reuse batch arrays when sizing adaptive verification
- **代码层面**：`get_num_tokens` 和 `reallocate_drafts` 从接收 Python dict（`{"low": 2, "high": 2}`）改成接收 numpy 数组（`np.array([3, 2])`），并引入 `slots` 数组表示 batch 行到请求的映射。测试相应重写。
- **新手概念课堂**：投机解码（Spec Decode）是"小模型先猜几个 token，大模型批量验证"。自适应验证要决定"验证几个草稿"。之前用 dict 按请求 ID 查，现在直接用数组按 batch 行索引——就像从"按名字查字典"变成"按座位号直接取"。
- **对你有什么影响**：投机解码的调度开销降低，高并发时吞吐略有提升；普通用户感知不到，但长文本生成会更快。

### 5. [Perf] Tune cooperative TopK SM100/SM90: 8-CTA clusters for 9-15 rows
- **代码层面**：`cooperative_topk.cu` 新增 `cs8_clusters_fit`，用 `cudaOccupancyMaxActiveClusters` 查询设备能同时容纳多少个 8-CTA 集群并缓存结果（原子变量 + 设备/TopK/dtype 三维缓存）。9-15 行时如果 8-CTA 集群能一波跑完，就用 CS8 kernel。
- **新手概念课堂**：GPU 的"集群（cluster）"是几个线程块绑定在一起调度。8 个块一组比 4 个块一组能处理更多行，但要求这些组能同时驻留在 GPU 上（一波跑完）。这就像搬家：8 人小组一趟能搬完就不用跑两趟。
- **对你有什么影响**：DeepSeek 稀疏注意力（DSA）的 TopK 算子在 9-15 行 batch 时更快，长上下文推理受益。

### 6. [Perf][Model] Ergo: specialized decode for several requests
- **代码层面**：大量测试扩展（batch 从 16 扩到 256、行数参数化到 64），以及 `bound.publish(*mine)` 和 `bound.run(...)` 拆分成两步——先发布再运行，支持多请求流水线。这是 Ergo 模型专用解码路径的优化。
- **新手概念课堂**：专用解码（specialized decode）是为特定模型手写的推理路径，绕过通用框架的开销。就像给常走的路线修了条专用高速，不用每次走市区红绿灯。
- **对你有什么影响**：Ergo 模型（NVIDIA 的推理优化模型）在多请求并发解码时吞吐更高。

### 7. [Model] Nemotron VL: load quantized vision tower and projector
- **代码层面**：`nano_nemotron_vl.py` 增加 checkpoint 名称映射测试，验证量化配置里的 `exclude_modules`（如 `vision_model*`、`mlp1*`）能正确映射到 vLLM 的模块路径，从而让视觉塔和投影层保持不量化。新增 FP8 量化加载的端到端测试。
- **新手概念课堂**：量化配置里写"这些模块不要量化"（exclude），但 checkpoint 里的名字和 vLLM 内部名字不一样，需要一张"翻译表"（mapper）。翻译错了，本该 FP8 的层变成 BF16，或者反过来，都会出问题。
- **对你有什么影响**：Nemotron VL 的 FP8 量化 checkpoint 现在能正确加载，视觉部分保持高精度、语言部分量化省显存。

### 8. [Bugfix] Mark skip_mm_cache renders so the engine's multimodal cache skips them too
- **代码层面**：`renderers/base.py` 的 `_process_multimodal` 在 `skip_mm_cache=True` 时往 `mm_inputs` 里塞一个 `"skip_mm_cache": True` 标记，让引擎层的缓存也知道要跳过。新增 e2e 测试验证"读图请求不会挤掉聊天图片的缓存"。
- **新手概念课堂**：多模态缓存分两层——渲染层（把图变成 token）和引擎层（存处理结果）。之前只有渲染层跳过缓存，引擎层还在存，导致缓存被无用数据挤爆。就像你告诉前台"这个包裹别入库"，但仓库管理员没收到通知。
- **对你有什么影响**：用 `--mm-processor-cache-gb` 限制缓存大小时，聊天里的图片不会被"读图"请求挤掉，命中率更高、响应更快。

### 9. [Benchmark] Share stream conformance cases between the Python and Rust bench clients
- **代码层面**：新增 `tests/benchmarks/stream_cases.json` 共享夹具，Rust 的 `backends/mod.rs` 和 Python 的 `test_stream_conformance.py` 跑同一份数据。Rust 侧还实现了本地 socket 服务器模拟 SSE 流。支持 `known_gap` 字段标记"已知不一致"的客户端及其实测值。
- **新手概念课堂**：一致性测试（conformance test）= 给两套实现喂同一份"标准答案输入"，断言输出相同。`known_gap` 就像"已知 bug 清单"——测试不假装它不存在，而是记录"这个客户端目前报 X，等修好后改成 Y"。
- **对你有什么影响**：Rust 版 `vllm bench serve` 和 Python 版的流式统计（ITL、token 数）会越来越一致，压测结果可互换。

### 10. [Bugfix][Kernel] Fix TMA and mbarrier synchronization in cooperative_topk
- **代码层面**：`cooperative_topk.cuh` 里 `mbarrier_wait` 从 `sem_relaxed` 改为 `sem_acquire`；去掉"只有 lane 0 等待 + `__syncwarp()`"的优化，改成所有线程都等待；处理完数据后加 `fence_proxy_async(space_shared)` 保证 TMA 写入对后续读取可见；`tie_handle` 的参数从 `smem` 改为 `s_topk`。
- **新手概念课堂**：TMA（Tensor Memory Accelerator）是 Hopper 的异步拷贝引擎，数据到达后通过 mbarrier 通知。`sem_relaxed` 只保证"屏障计数到了"，不保证"数据真的可见"——就像快递柜发短信说"到了"，但柜门还没解锁。`sem_acquire` 才是"门开了，能取了"。
- **对你有什么影响**：修复了偶发的错误 TopK 结果（数据竞态），SM90/SM100 上的稀疏注意力结果更可靠。

### 11. [Bugfix][XPU] Make layer_norm batch invariant under VLLM_BATCH_INVARIANT
- **代码层面**：`batch_invariant.py` 新增 Triton 写的 `_layer_norm_kernel`，每个 program 处理一行，用固定顺序的循环归约（按 `BLOCK_SIZE` 分块累加），保证一行结果与 batch 大小无关。测试从 `skip_if_not_cuda_alike` 改为 `skip_unsupported`，让 XPU 也能跑。
- **新手概念课堂**：LayerNorm 要算均值和方差（归约）。GPU 并行归约的顺序随 batch 大小变化，浮点加法不满足结合律，结果就不同。固定归约顺序 = 每次都按同样的顺序加，结果就稳定。
- **对你有什么影响**：开 `VLLM_BATCH_INVARIANT=1` 时，Intel XPU 上的 VLM 推理也能做到"单条和批量结果逐比特相同"，RL 训练可用。

### 12. [Bugfix][MM] Exclude image layout tokens from the remaining PPL tests
- **代码层面**：多个 PPL 测试文件（Gemma、GLM、InternVL、Qwen）增加 `ignore_token_ids`，把 `<start_of_image>`、`<end_of_image>` 等图像布局 token 从 PPL 计算中排除，并更新 `hf_ppl` 期望值。`gemma.py` 改名为 `test_gemma.py`（pytest 能收集到）。
- **新手概念课堂**：PPL（困惑度）衡量模型对文本的"惊讶程度"。图像布局 token 是固定插入的标记，模型对其预测没有意义，算进 PPL 会污染指标。就像考试算平均分时，把"姓名栏"也当题目算分——不合理。
- **对你有什么影响**：多模态模型的 PPL 测试更准确，能真正反映模型质量；测试文件命名规范化后 CI 能正确收集。

### 13. [Rust Frontend] Accept `--tokenizer-mode hy_v4` as the HF renderer
- **代码层面**：`selection.rs` 的 `resolve` 增加别名解析：`hy_v4` 映射到 `HF_LITERAL`（内置 HF 渲染器）。`register_builtin` 加 `.alias("hy_v4", RendererSelection::HF_LITERAL)`。CLI 错误信息里的可选值列表多了 `hy_v4`。
- **新手概念课堂**：渲染器（renderer）负责把 chat 消息变成模型输入（套 chat template）。`hy_v4` 是 Python 里的一个 tokenizer 模式名，Rust 侧之前不认识它，启动就报"未知渲染器"。别名机制就是"给同一个东西起多个名字"。
- **对你有什么影响**：用 Rust 前端跑 HY4-VL 模型时，`--tokenizer-mode hy_v4` 不再报错，行为和 Python 一致。

### 14. [Rust Frontend] Export `vllm:kv_offload_dropped_chunks`
- **代码层面**：`offloading.rs` 的 `DEFINITIONS` 加了一个 Counter 指标 `vllm:kv_offload_dropped_chunks`，含义是"源块在 chunk 存储前被复用，导致 chunk 被丢弃的次数"。测试里加了对应用例。
- **新手概念课堂**：KV offload 是把 GPU 上的 KV cache 卸载到 CPU/磁盘。如果某个块还没存完就被新请求覆盖了，这个 chunk 只能丢弃。这个指标告诉你"卸载丢了多少数据"——丢多了说明卸载带宽不够或调度太激进。
- **对你有什么影响**：用 Prometheus 监控时能看到这个指标，排查"为什么 KV 卸载后命中率低"多了一个线索。

### 15. [Rust Frontend] Report no output for echo-only completions like Python
- **代码层面**：`completions.rs` 的 `collect_completion` 在 `prompt_only` 时清空 `text`、`token_ids`，把 `output_token_count` 设为 0，`weight_versions` 设为空。流式路径同样处理。测试更新期望值。
- **新手概念课堂**：`echo=true` + `max_tokens=0` 时，引擎还是会采样 1 个 token（为了让请求正常结束），但这个 token 不该出现在响应里。Python 版早就隐藏了，Rust 版之前把它泄露出来了——就像点"只看菜单"，服务员还是给你上了一道菜。
- **对你有什么影响**：用 Rust 前端做 echo-only 补全时，返回的 usage 和 token_ids 和 Python 完全一致，不会多算 1 个 token。

### 16. [Rust Frontend] Log `/v1/responses` stream output as its frames are sent
- **代码层面**：`responses.rs` 把"记录输出"的时机从"收到 ChatEvent 时"改到"yield 每个 ResponseStreamEvent 帧时"，新增 `record_sent_output` 函数按帧类型（文本 delta、推理 delta、工具调用参数 delta）记录。因为一个 ChatEvent 可能拆成多个帧，流中途断开时之前的写法会漏记。
- **新手概念课堂**：日志记录应该"记录实际发出去的东西"，而不是"记录准备发的东西"。就像快递签收——应该签"客户实际收到的包裹"，而不是"仓库发出的包裹"，中间可能丢件。
- **对你有什么影响**：`/v1/responses` 的请求日志更准确，客户端中途断开时日志不会记录未发送的内容。

### 17. [Rust Frontend] End reasoning at a tool-call opener like Python
- **代码层面**：GLM 系列的 grammar replay 测试文件（`.json` 和 `.txt`）里，`any_tokens` 的 `exclude_tokens` 从 `["</think>"]` 扩展为 `["</think>", "<tool_call>"]`。意味着推理阶段遇到 `<tool_call>` 也结束。
- **新手概念课堂**：推理模型（如 GLM）先输出 `<think>...` 思考，再输出答案或工具调用。之前只在 `</think>` 处结束推理，但模型可能直接输出 `<tool_call>` 而不写 `</think>`——这时推理就该结束了。就像你思考到一半决定"直接打电话问"，不用非得先写"思考结束"。
- **对你有什么影响**：GLM 模型在 Rust 前端下的工具调用解析更符合 Python 行为，不会把 `<tool_call>` 吞进推理内容里。

### 18. [MM] Support mm_device_do_normalize for Cosmos3-Edge
- **代码层面**：`cosmos3_edge.py` 接入 `mm_input_norm` 融合层，支持在 GPU 上做图像归一化（省一次 CPU→GPU 往返）。`alpamayo2_edge.py` 显式设 `supports_mm_device_do_normalize = False`（未验证）。文档表格加一行，新增 PPL 测试。
- **新手概念课堂**：图像预处理通常是"CPU 上归一化 → 拷到 GPU"。`mm_device_do_normalize` 是"拷原始像素到 GPU → GPU 上归一化"，省掉一次数据搬运，还能和后续算子融合。
- **对你有什么影响**：Cosmos3-Edge 模型多模态预处理更快；Alpamayo2-Edge 明确不支持，不会误开导致错误。

### 19. [Model] Enable manual activation quantization fusion for LFM3
- **代码层面**：`lfm3.py` 的 MLP 支持"手动激活量化融合"——block FP8 路径下，`w2` 的输入激活在进入 kernel 前先量化成 `QuantizedActivation`，避免先转 BF16 再量化。测试验证融合路径数值误差 < 3%。
- **新手概念课堂**：FP8 量化的 MLP 是 `x → w13 → 激活 → w2`。如果 `w2` 是 FP8 kernel，激活值可以直接以 FP8 形式传入，不用先转回 BF16 再量化——省一次转换，还避免精度损失。
- **对你有什么影响**：LFM3 模型用 FP8 量化时推理更快、精度略好。

### 20. [Bugfix][Batch Invariance] Make the early-return FP32 logits contiguous
- **代码层面**：`sampler.py` 的 `apply_sampling_params` 在提前返回 FP32 logits 时调用 `.contiguous()`，保证内存布局连续，后续采样 kernel 按固定 stride 读取。测试新增 `head_dtype="float32"` 参数化和 greedy 采样场景。
- **新手概念课堂**：PyTorch 张量可能是"视图"（view），底层内存不连续（比如转置过）。kernel 按 stride 读数据，不连续时读到的顺序可能不同，浮点结果就不同。`.contiguous()` 就是"把数据按标准顺序重新排一遍"。
- **对你有什么影响**：RL 训练用 FP32 lm_head 时，单条和批量推理的 logprobs 逐比特一致，训练信号更稳定。

## sglang
## 💡 今日关键词

- **关键词：多模态 / 视觉语言模型（VLM）推理优化**
  - 一句话通俗解释：让模型同时"看图"和"读字"，并对图像位置编码、嵌入传递等环节做性能优化。
  - 为什么社区在关注：今天有 2 个 commit 直接涉及 Qwen-VL 位置编码、GLM-5.3-Flash 图像嵌入跨流水线传递，说明 VLM 已从"能跑"进入"跑得快、跑得稳"的阶段。
  - 对新手意味着什么：如果你在学多模态，不要只停留在调 API，要理解图像 token 如何变成位置编码、如何在 PP/TP 之间传递——这是工程落地的核心难点。

- **关键词：MoE 专家并行（EP）与 All-to-All 通信**
  - 一句话通俗解释：把不同"专家"网络放在不同 GPU 上，token 通过 all-to-all 通信被路由到对应专家。
  - 为什么社区在关注：今天有 3 个 commit（FlashInfer A2A、MegaMoE 自动调优、SM120 MegaMoE）围绕 MoE 通信与 kernel 后端，说明 MoE 已成为大模型推理的主流架构，通信是瓶颈。
  - 对新手意味着什么：懂一点集合通信（all-reduce / all-to-all）和 NCCL，会让你在分布式推理岗位上有明显优势。

- **关键词：投机解码（Speculative Decoding）与验证窗口**
  - 一句话通俗解释：用小模型"草拟"多个 token，大模型一次性验证，加速生成。
  - 为什么社区在关注：今天有 DSpark NPU 验证、ReplaySSM 参数校验、rust-server 统计 spec_verify_ct 等多个 commit，说明投机解码正在从实验走向生产，且要适配不同硬件。
  - 对新手意味着什么：投机解码是当前推理加速最热的方向之一，理解"草稿-验证"流程和 KV cache 复用是关键。

- **关键词：Rust 重写服务端 / 前后端一致性（Parity）**
  - 一句话通俗解释：用 Rust 重写 Python 的 HTTP 服务层，追求更高吞吐和更低延迟，同时保证行为与 Python 版一致。
  - 为什么社区在关注：今天有 4 个 commit 属于 rust-server（鉴权、字段校验、指标统计），说明 SGLang 正在系统性地把前端迁移到 Rust。
  - 对新手意味着什么：Rust 在基础设施领域持续升温，懂 Rust + 推理系统是稀缺组合。

- **关键词：可观测性（Metrics）不阻塞主流程**
  - 一句话通俗解释：把 Prometheus 指标渲染放到独立进程，避免抓取指标时卡住 token 流。
  - 为什么社区在关注：这说明推理服务的"最后一公里"——监控——也开始被当作性能问题对待。
  - 对新手意味着什么：学会用 `/metrics`、Prometheus、Grafana 是运维/部署岗的基本功。

---

## 🧪 重要知识点 & 动手实验

- **知识点 1：用 NumPy 替代 PyTorch 构建位置编码（避免线程池开销）**
  - **是什么**：Commit 1 把 Qwen-VL 的 mrope 位置编码从 `torch.arange/stack/cat` 改成 `np.broadcast_to/np.stack/np.concatenate`。
  - **为什么重要**：这段代码运行在 tokenizer 的事件循环里，PyTorch 的算子会进入 intra-op 线程池，长 prompt 时会阻塞事件循环，导致其他请求卡顿。NumPy 是纯 CPU、无线程池，更轻量。
  - **动手试试**：
    ```python
    import numpy as np, torch, time
    N = 100000
    # torch 版本
    t0 = time.perf_counter()
    x = torch.arange(N).view(1, -1).expand(3, -1)
    t1 = time.perf_counter()
    # numpy 版本
    y = np.broadcast_to(np.arange(N), (3, N))
    t2 = time.perf_counter()
    print(f"torch: {t1-t0:.4f}s, numpy: {t2-t1:.4f}s")
    print("结果一致:", np.array_equal(x.numpy(), y))
    ```
  - **预期结果**：两者结果相同，numpy 通常更快且不触发线程池；你会理解"在异步事件循环里避免重 CPU 算子"的原则。

- **知识点 2：PyTorch 模块树与参数命名（为什么用 `object.__setattr__`）**
  - **是什么**：Commit 6 用 `object.__setattr__(self, "_next_layer", next_layer)` 而不是 `self._next_layer = ...`，避免把 `_next_layer` 注册进 `nn.Module` 的子模块树。
  - **为什么重要**：`nn.Module.__setattr__` 会把 `nn.Module` 类型的属性注册为子模块，导致 `named_parameters()` 出现重复/错误前缀，权重加载和更新会找错名字。
  - **动手试试**：
    ```python
    import torch, torch.nn as nn
    class A(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.zeros(1))
    class B(nn.Module):
        def __init__(self, use_object_setattr):
            super().__init__()
            self.w = nn.Parameter(torch.zeros(1))
            if use_object_setattr:
                object.__setattr__(self, "next", A())
            else:
                self.next = A()
    print("普通赋值:", list(B(False).named_parameters()))
    print("object赋值:", list(B(True).named_parameters()))
    ```
  - **预期结果**：普通赋值会多出 `next.w`；`object.__setattr__` 只保留 `w`。你会明白"模块树"和"普通属性"的区别。

- **知识点 3：MoE 的 All-to-All 与 DP Attention 组合约束**
  - **是什么**：Commit 8 放宽了 FlashInfer 一侧 A2A 的约束：只要 `attn_dp_size > 1` 且 `attn_cp_size == 1` 就允许，不再要求 `attn_dp_size == tp_size`。
  - **为什么重要**：A2A 需要每个 EP rank 发送的行数"rank-uniform"（各 rank 一致），否则 dispatcher 会算错。attention TP 在 DP attention 内部时，每源发送 `ceil(max_tokens / attn_tp_size)` 行，仍然均匀。
  - **动手试试**：阅读 `python/sglang/srt/arg_groups/moe_hook.py` 中 `_flashinfer_a2a_topology_is_supported` 函数，然后跑单元测试：
    ```bash
    cd sglang
    python -m pytest test/registered/unit/server_args/test_server_args.py -k "attention_tp_inside_dp" -v
    ```
  - **预期结果**：测试通过，你能看到不同 `attn_dp_size/attn_cp_size` 组合下是否被接受。理解"通信拓扑约束"是分布式推理的关键。

- **知识点 4：投机解码被截断时的容错（函数调用解析）**
  - **是什么**：Commit 10 修复 Gemma 4 工具调用解析：当输出被 `max_tokens` 截断、`<tool_call|>` 未闭合时，丢弃不完整的调用；但如果参数括号已闭合，则保留。
  - **为什么重要**：流式生成中截断很常见，错误解析会把半截 JSON 传给下游，导致工具调用失败。
  - **动手试试**：
    ```python
    from sglang.srt.function_call.gemma4_detector import Gemma4Detector
    d = Gemma4Detector()
    text = 'Sure. <|tool_call>call:get_weather{location:<|"|>Par'
    r = d.detect_and_parse(text, tools=[])
    print("normal_text:", r.normal_text, "calls:", r.calls)
    ```
  - **预期结果**：`normal_text == "Sure. "`，`calls` 为空。你会理解"半截输出"的处理策略。

- **知识点 5：把指标渲染放到子进程（Prometheus 多进程）**
  - **是什么**：Commit 20 新增 `prometheus_exposition.py`，用长驻子进程运行 `MultiProcessCollector`，主进程只 await 管道。
  - **为什么重要**：`make_asgi_app` 渲染指标是纯 Python、几十毫秒、持有 GIL，会阻塞 tokenizer 流式输出。放到子进程后，主事件循环不被阻塞。
  - **动手试试**：
    ```bash
    # 启动一个 sglang 服务（或任意带 /metrics 的服务）
    curl -s http://localhost:30000/metrics | head -20
    # 用 ab/wrk 压测 /metrics 同时观察 token 流延迟
    ```
    然后阅读 `python/sglang/srt/observability/prometheus_exposition.py` 的 docstring。
  - **预期结果**：你能解释"为什么监控端点会影响推理延迟"，并知道"GIL + 事件循环"是根因。

---

## 🔥 重要更新

- **Commit 1（Qwen-VL 位置编码去 torch 线程池）**：直接影响长 prompt 多模态请求的并发延迟，是"事件循环里别跑重 CPU 算子"的经典修复。
- **Commit 8（FlashInfer A2A 支持 attention TP inside DP attention）**：放宽了 MoE 通信拓扑约束，让更多并行配置可用，对大规模部署影响大。
- **Commit 11（SM120 FlashInfer MegaMoE prefill）**：为 RTX PRO 6000（Blackwell SM120）打开 DeepSeek-V4-Flash 的 FP4 专家 prefill 路径，是硬件适配的重要一步。
- **Commit 20（/metrics 子进程化）**：解决"抓指标卡住 token 流"的生产级问题，所有开启 metrics 的部署都受益。

---

## 📋 逐条解读

### 1. [Perf] mm: Build Qwen-VL image position ids without torch's intra-op thread pool
- **代码层面**：改 `python/sglang/srt/multimodal/processors/qwen_vl.py` 的 `_compute_image_only_mrope_positions_from_offsets`，把 `torch.arange/view/expand/stack/cat` 全部换成 `np.broadcast_to/np.stack/np.concatenate`，最后再转回 torch tensor。
- **新手概念课堂**：想象你在银行排队办事（事件循环），PyTorch 算子像"叫号去后台找同事帮忙"（线程池），NumPy 像"自己动手填表"——后者在窗口前就能完成，不会让队伍卡住。
- **对你有什么影响**：多模态长 prompt 并发时，tokenizer 不再被位置编码计算阻塞，首 token 延迟更稳定。

### 2. [Doc] cookbook: Refresh SemiAnalysis AgentX launches
- **代码层面**：只改 `docs/src/snippets/agentx/*.jsx` 文档片段，更新 Launch 命令、Mooncake 环境变量（如 `MOONCAKE_GLOBAL_SEGMENT_SIZE` 190gb→200gb）、PR 引用等。
- **新手概念课堂**：这是"菜谱"更新，相当于把别人验证过的"做菜步骤"抄进自己的食谱，保证用户照着敲命令能复现。
- **对你有什么影响**：普通用户无感知；部署 AgentX 相关模型的人能拿到更新的启动参数。

### 3. [Test] diffusion: Hold the bit-exact RMSNorm tests to ATen's F.rms_norm under Torch 2.15
- **代码层面**：改 `test/registered/kernels/ops/diffusion/test_norm.py`，新增 `_aten_rms_norm()` 上下文管理器，用 `python_native.operations_disabled("_fused_rms_norm")` 强制走 ATen 实现，保证 bit-exact 测试的参考值与 kernel 的求和顺序一致。
- **新手概念课堂**：bit-exact 测试就像"逐位对答案"，如果参考实现偷偷换了算法（Torch 2.15 把 `F.rms_norm` 路由到 QuACK），答案就会对不上。这里是把参考实现"锁死"到旧路径。
- **对你有什么影响**：只影响测试；但提醒你：升级 PyTorch 可能改变数值结果，做 bit-exact 对比时要固定后端。

### 4. [Refactor] inkling: Write and commit verify conv windows at request-unit scratch rows
- **代码层面**：改 `inkling_ar_fused_decode.cuh`、`inkling_attn_prologue_fused.cuh` 等 CUDA kernel，新增可选参数 `inter_rows`（int32[B]），允许每个序列把中间卷积窗口写到"调用方指定的行"而不是固定 `seq` 行；同时增加 16B 对齐检查。
- **新手概念课堂**：原来每个序列固定住"第 seq 号房间"，现在可以拿一张"房卡表"（inter_rows）决定住哪间，方便请求级（request-unit）复用和重排。
- **对你有什么影响**：普通用户无感知；做投机解码/验证窗口复用的人会受益于更灵活的 scratch 布局。

### 5. [Fix] GLM-5.3-Flash: Relay image embeddings across MTP prefill stages
- **代码层面**：改 `python/sglang/srt/models/glm5_next.py` 的 `forward`：从 `pp_proxy_tensors` 里取出 `mm_input_embeds` 塞回 `forward_batch`；并在 EAGLE 投机 + extend 模式下把 `mm_input_embeds` 继续往下传。
- **新手概念课堂**：流水线并行（PP）像工厂流水线，第一站把图片"翻译"成嵌入向量，但最后一站的 MTP 草稿模型也需要这些向量——所以要把它们"接力"传下去。
- **对你有什么影响**：GLM-5.3-Flash 多模态 + PP + 投机解码组合下不再丢图像信息，输出更正确。

### 6. [Fix] deepseek-v4.1: Preserve parameter names after linking mHC layers
- **代码层面**：改 `deepseek_v4_platform_stage.py` 的 `bind_next`，用 `object.__setattr__` 存 `_next_layer`，避免被 `nn.Module` 注册为子模块；新增单测验证 `named_parameters()` 仍是 `0.weight/1.weight/2.weight`。
- **新手概念课堂**：`nn.Module` 的 `__setattr__` 像"自动上户口"，任何 Module 属性都会被登记；`object.__setattr__` 是"偷偷塞口袋里"，不登记。登记错了会导致权重更新找错名字。
- **对你有什么影响**：DeepSeek-V4.1 的权重加载/更新不再因 mHC 链接而错位。

### 7. [Test] deepseek-v4.1: Cover per-request SWA replay in the DP graph vote
- **代码层面**：改 `test_dsv41_late_layer_tail_readers.py`，新增 `test_graph_vote_keeps_replay_with_its_request`，验证"只有第一个请求需要完整 extend 做 prompt logprobs 时，第二个请求的 replay 仍只占一个 SWA 窗口"。
- **新手概念课堂**：SWA（滑动窗口注意力）像"只看最近 N 个 token 的窗口"，replay 是重放验证。测试确保每个请求的窗口不被别的请求"带偏"。
- **对你有什么影响**：只影响测试；说明 DP 图投票逻辑对 per-request 差异的处理是正确的。

### 8. [Feat] moe: Allow FlashInfer one-sided A2A with attention TP inside DP attention
- **代码层面**：改 `moe_hook.py` 的 `_flashinfer_a2a_topology_is_supported`，新增 `attn_cp_size` 参数；条件从"`attn_dp_size == tp_size`"放宽为"`attn_dp_size > 1 且 attn_cp_size == 1`"；更新错误信息和单测。
- **新手概念课堂**：A2A 像"快递分拣"，每个源必须发相同数量的包裹（rank-uniform），否则分拣机算错。attention TP 在 DP attention 内部时，每源发 `ceil(max_tokens/attn_tp_size)`，仍然均匀；但 attention CP 会引入 dispatcher 没算的源。
- **对你有什么影响**：更多并行配置（如 TP=8、DP attention=4）可以用 FlashInfer 一侧 A2A，部署更灵活。

### 9. [Feat] flashinfer-autotune: Keep MegaMoE tuning in the managed v2 store
- **代码层面**：改 `flashinfer_megamoe_autotune.py`，`_AutotuneContext` 新增 `tuner`/`managed` 字段和 `lookup/publish` 方法；managed 模式用 `get_protocol_record/publish_protocol_record(persist=True)` 即时写入，非 managed 模式仍用 JSON 缓存。
- **新手概念课堂**：调参结果像"菜谱"，以前是"做完一桌菜再统一记本子"（退出时保存），现在是"每做一道就记一笔"（即时持久化），进程崩溃也不丢。
- **对你有什么影响**：MegaMoE 自动调优结果更可靠，重启后能复用。

### 10. [Fix] function_call: Drop Gemma 4 tool calls cut off by max_tokens
- **代码层面**：改 `gemma4_detector.py` 的 `_extract_tool_calls`：`end == -1` 时不再直接 `break`，而是尝试解析；只有参数括号 `_find_matching_brace` 闭合才保留调用；同时修复 `detect_and_parse` 在无匹配时返回 `normal_text` 而非原始 `text`。
- **新手概念课堂**：像读一封被撕掉结尾的信——如果关键信息（参数）完整就收下，否则整段丢弃，避免把半截 JSON 交给工具执行。
- **对你有什么影响**：Gemma 4 工具调用在 `max_tokens` 截断时不再产生错误调用，普通文本也能正确返回。

### 11. [Feat] [NVIDIA] flashinfer_megamoe: SM120 prefill support with FlashInfer's cake MegaMoE backend
- **代码层面**：新增 `validate_flashinfer_megamoe_sm120` 校验函数，文档新增 SM120 FlashInfer MegaMoE 章节（`sm120_mxfp4_mxfp8_bf16_cake` kernel），要求 FP4 专家、NCCL 2.30.7、`--moe-a2a-backend flashinfer_megamoe` 等。
- **新手概念课堂**：SM120 是 RTX PRO Blackwell 的计算能力代号；"cake"是 FlashInfer 里融合 EP all-to-all + 专家计算的 kernel 名。相当于给新显卡开了一条专用 prefill 快车道。
- **对你有什么影响**：用 RTX PRO 6000 跑 DeepSeek-V4-Flash prefill 的人可以尝试新路径；decode 仍建议用 `flashinfer_mxfp4`。

### 12. [Feat] model: Add core Day-0 support for Amazon Ergo
- **代码层面**：改 `docs/src/snippets/configs/amazon/ergo.jsx` 等，更新 runModes、MegaMoE 警告、GB300 上的 `--moe-a2a-backend deepep_v2 --deepep-v2-mode hybrid` 等启动配置。
- **新手概念课堂**："Day-0 支持"指模型发布当天就能跑，像新游戏首发即适配。这里主要是配置/文档层面的适配。
- **对你有什么影响**：想跑 Amazon Ergo 的人能拿到可复制的启动命令；注意 MegaMoE 需要 full-stack 镜像。

### 13. [Feat] [NPU] DSpark: Enable DeepSeek V4.1 compact verify on Ascend A3 and A5
- **代码层面**：改 `dspark_verify_window.py`，在 `_is_npu` 时调用 `sgl_kernel_npu.operators.speculative.build_ragged_verify_window_triton`；改 `ascend_dsv4_backend.py` 新增 `_dsv41_ragged_live_mask` 等。
- **新手概念课堂**：NPU（昇腾）和 GPU 的算子库不同，就像同一道菜在不同厨具上要换做法。这里把 GPU 上的验证窗口构建替换成 NPU 专用实现。
- **对你有什么影响**：昇腾 A3/A5 用户可以用 DeepSeek V4.1 的 compact verify 投机解码。

### 14. [Fix] [AMD] linear-attn: Reject aiter verify for ReplaySSM spec before the Mamba2 model check
- **代码层面**：改 `attention_hook.py`，把 `enable_linear_replayssm_spec && verify == "aiter"` 的报错提前到 Mamba2 模型检查之前，避免先报"模型不匹配"再报"后端不匹配"的误导。
- **新手概念课堂**：像安检时先查"违禁品"再查"登机牌"，顺序错了会给出错误提示。
- **对你有什么影响**：AMD 用户配置 ReplaySSM + aiter 时会立刻看到正确错误信息。

### 15. [Feat] rust-server: Let an embedding package declare a route's auth level
- **代码层面**：改 `auth.rs`，把 `AuthLevel` 从本地定义移到 `message::config`；`level(path, keys)` 先查 `keys.declared_levels`，再查静态 `ROUTE_LEVELS`，再查模板匹配；`is_admin_force` 签名加 `keys`。
- **新手概念课堂**：鉴权级别像"门禁卡等级"（普通/管理员可选/强制管理员）。以前只认"物业统一发的表"，现在允许"租户自己声明某扇门的等级"。
- **对你有什么影响**：嵌入包（embedding package）可以自定义路由鉴权，扩展性更好。

### 16. [Fix] disaggregation: End a unified-memory page-move wait with the transfer, not a deadline of its own
- **代码层面**：改 `disaggregation/utils.py` 的 `NetworkTransferWaiter`：删除 `deadline` 参数和 `in_time` 标志，只保留 done 标志做 MIN-reduce；传输按协议超时失败时 `done` 返回 True，等待自然结束；每 10s 打警告。
- **新手概念课堂**：以前是"等快递最多等 X 分钟，超时就报警"；现在是"快递公司自己会报丢件/送达，我们只等它的最终状态，期间每 10 分钟问一句"。
- **对你有什么影响**：PD 分离部署中，页面迁移等待不再因自定义 deadline 误报，行为与传输协议一致。

### 17. [Fix] rust-server: Count a dropped call's speculative verify steps with its tokens
- **代码层面**：改 `rust_server/server.py` 把 `payload.spec_verify_ct` 加入 trailing 列；改 `frame.rs` 忽略该字段；改 `metrics.rs` 的 `RequestMetrics` 新增 `spec_verify_ct` 并在调用被丢弃时与 completion tokens 一起计数。
- **新手概念课堂**：投机解码的"验证步数"像"草稿被批改的次数"，如果客户端中途断开，这些步数也要算进统计，否则指标会少算。
- **对你有什么影响**：rust-server 的投机解码指标更准确。

### 18. [Fix] pd: Count a decode server's time to first token from the prefill's receipt
- **代码层面**：新增 `prefill_received_ts(headers)` 解析 `x-override-pd-prefill-received-ts`；`tokenizer_manager.py` 在 `collect_metrics` 里把 `since_prefill_received` 加到 TTFT 上；文档更新。
- **新手概念课堂**：PD 分离时，decode 只看到"prefill 之后"的时间，TTFT 会偏小。这个 header 让 decode 从"prefill 收到请求的那一刻"开始计时，TTFT 才反映用户真实体验。
- **对你有什么影响**：PD 部署的 TTFT 指标更真实；router 需要发送该 header 才生效。

### 19. [Feat] rust-server: Refuse or classify every /generate request field outside the schema
- **代码层面**：新增 `check_refused_body_fields`，对 `REFUSED_BODY_FIELDS`（如 `return_indexer_topk`、`multi_item_delimiter_indices`）返回 400；`validation_hook.py` 把 `enable_return_indexer_topk`、`enable_mis` 加入 Rust 不支持列表；`parity.py` 移除 `enable_mis` 条目。
- **新手概念课堂**：像海关对"不在申报单上的物品"要么拒收、要么明确归类，不能默默忽略——否则用户以为生效了其实没有。
- **对你有什么影响**：用 rust-server 时，不支持的字段会明确报错，而不是静默丢弃。

### 20. [Perf] entrypoints: Serve /metrics from a helper process so scrapes do not stall token streams
- **代码层面**：新增 `observability/prometheus_exposition.py`（`PrometheusExpositionProcess`、`make_offloaded_metrics_app`）；`server_utils.py` 的 `add_prometheus_middleware` 返回 renderer；`http_server.py` 的 lifespan 在关闭时 `await renderer.aclose()`。
- **新手概念课堂**：以前 `/metrics` 是在"收银台"现场算账（持有 GIL 几十毫秒），现在把算账交给"后台会计"（子进程），收银台只等结果。
- **对你有什么影响**：Prometheus 高频抓取时，token 流不再周期性卡顿；所有开启 metrics 的部署都受益。

---
> 🤖 Generated by [daily-llm-tracker](https://github.com/ball-out-of-tune/daily-llm-tracker)