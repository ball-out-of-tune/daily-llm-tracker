# 🚀 vLLM & SGLang 每日更新 — 2026-11-30

> 自动生成于 2026-11-30 10:33 UTC | AI 解读: ✅ 含代码解读

## vllm
## 💡 今日关键词

- **关键词：异构计算（Heterogeneous Computing）**
  - 一句话解释：同一份代码要能跑在 NVIDIA、AMD、Intel、ARM 等不同硬件上。
  - 为什么社区在关注：今天至少 6 个 commit 明确面向 XPU（Intel）、ROCm（AMD）、CPU/ARM 平台——XPU Dockerfile、XPU KV Offload、XPU DSpark 采样、ROCm MoRI-IO 传输、Triton 可调 BLOCK_SIZE、`current_platform` 替代 `torch.cuda`。说明 vLLM 已不只是"CUDA 优先"的项目，而是"多后端一等公民"。
  - 对新手意味着什么：只懂 CUDA 越来越不够。学习 `torch.accelerator`、`current_platform` 抽象层、Triton 跨平台写法，是进入大模型推理框架的"入场券"。

- **关键词：量化（Quantization）**
  - 一句话解释：把模型权重/激活从 16 位浮点压到 8 位甚至 4 位整数或 FP8，省显存、提速度。
  - 为什么社区在关注：今天的 block-FP8 Triton GEMM 64 位偏移修复、compressed-tensors W8A8 INT8 预处理器支持、Inkling 2 在 Ampere/Ada 上开 FP8 KV cache——量化生态在快速补齐"边角场景"。
  - 对新手意味着什么：量化不再是"调个参数"，而是涉及 kernel 正确性（int32 溢出！）、权重格式（pre-processed）、硬件代际兼容。想做推理优化，量化是必修课。

- **关键词：多模态与 CUDA Graph**
  - 一句话解释：把视觉编码器（ViT）的前向计算"录"成 CUDA Graph，回放时省去 kernel launch 开销。
  - 为什么社区在关注：dots.ocr 支持 encoder CUDA graph；EPD 代理支持 per-video kwargs 切分。多模态推理正在从"能跑"走向"跑得快"。
  - 对新手意味着什么：CUDA Graph 是性能优化的进阶技能，而多模态是当前最热的应用方向，两者结合是稀缺能力。

- **关键词：分离式推理（Disaggregated Serving）**
  - 一句话解释：把 Prefill（预填充）和 Decode（解码）拆到不同实例，甚至把编码器也拆出去（EPD）。
  - 为什么社区在关注：ExampleConnector 被标记为"仅测试用"、EC CPU connector 新增 MoRI-IO 传输、EPD 代理支持逐视频参数切分——分离式架构在成熟化、规范化。
  - 对新手意味着什么：这是大规模部署的核心架构。理解 KV cache 传输、connector 抽象，比会调 API 更有价值。

- **关键词：文档即代码（Docs-as-Code）**
  - 一句话解释：模型配方（recipe）、支持列表、安全说明都放在仓库里，随代码一起 review。
  - 为什么社区在关注：今天有 4 个纯文档 commit（PaddleOCR recipe、ExampleConnector 标注、Qwen3.8 ROCm 验证、Inkling 2 更新）。
  - 对新手意味着什么：写清楚"这个模型在什么硬件上验证过"和写代码一样重要。好的文档是开源项目的护城河。

---

## 🧪 重要知识点 & 动手实验

- **知识点 1：整数溢出——32 位偏移在超大张量上会翻车**
  - **是什么**：GPU kernel 里常用 `int32` 存元素偏移。当张量元素数超过 2³¹（约 21 亿）时，偏移会溢出变成负数，读到错误内存。
  - **为什么重要**：大模型推理中，一个 `[M, K]` 的 FP8 权重矩阵很容易超过 21 亿元素。溢出不会报错，只会静默算错——这是最难查的 bug 类型之一。Commit 4 就是在 Triton kernel 里按张量大小切换 64 位偏移。
  - **动手试试**：
    ```python
    import torch
    # 模拟：一个 65536 x 32768 的矩阵，元素数 = 2^31
    M, K = 65536, 32768
    print("元素数:", M * K, "= 2^31?", M * K == 2**31)
    # 用 int32 算最后一行的起始偏移
    import numpy as np
    offset_int32 = np.int32((M - 1) * K)
    print("int32 偏移:", offset_int32, "-> 溢出为负?", offset_int32 < 0)
    # 正确做法：用 int64
    print("int64 偏移:", np.int64((M - 1) * K))
    ```
  - **预期结果**：你会看到 `int32` 偏移变成负数，而 `int64` 正确。理解这一点后，再看 commit 4 里的 `A_LARGE=A.numel() > 2**31` 就一目了然。

- **知识点 2：Triton 的 `@triton.heuristics`——让 kernel 参数随平台变化**
  - **是什么**：Triton 允许用装饰器给 kernel 的编译期常量（如 `BLOCK_SIZE`）声明"启发式函数"，启动时自动计算取值。
  - **为什么重要**：同一个 kernel 在 NVIDIA 和 ARM CPU 上最优的 block size 不同。Commit 18 新增 `override_kernel_heuristics`，让平台层在不改 kernel 源码的情况下重调参数——这是"一次编写，多平台调优"的关键机制。
  - **动手试试**：
    ```python
    import triton
    import triton.language as tl

    @triton.heuristics({"BLOCK": lambda args: 1024})
    @triton.jit
    def copy_kernel(src, dst, n, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        tl.store(dst + offs, tl.load(src + offs, mask=mask), mask=mask)

    import torch
    x = torch.arange(10000, device="cuda", dtype=torch.float32)
    y = torch.empty_like(x)
    copy_kernel[(triton.cdiv(10000, 1024),)](x, y, 10000)
    print("拷贝正确:", torch.equal(x, y))
    ```
  - **预期结果**：输出 `True`。然后试着把 `heuristics` 里的 1024 改成 256，观察性能变化（用 `torch.cuda.synchronize()` + `time.perf_counter()` 计时）。

- **知识点 3：CUDA Graph 与"录播"思维**
  - **是什么**：CUDA Graph 把一串 GPU kernel 调用"录制"成图，之后每次回放只需一次 API 调用，省去逐个 kernel 的 CPU 调度开销。
  - **为什么重要**：小 batch 推理时，CPU 调度开销可能比 GPU 计算还大。Commit 3 让 dots.ocr 的视觉编码器支持 CUDA Graph，是多模态性能优化的典型手法。但 CUDA Graph 要求输入形状固定，所以需要"token budget"分桶。
  - **动手试试**：
    ```python
    import torch

    def f(x):
        return torch.relu(x * 2 + 1)

    x = torch.randn(1024, device="cuda")
    # 普通调用
    for _ in range(5):
        y = f(x)
    # CUDA Graph 录制
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y_static = f(x)
    # 回放
    x.copy_(torch.randn(1024, device="cuda"))
    g.replay()
    print("Graph 输出:", y_static[:5])
    ```
  - **预期结果**：能正常输出。用 `torch.cuda.Event` 对比 1000 次普通调用 vs 1000 次 `g.replay()` 的耗时，通常 Graph 快 2-5 倍（小 kernel 时更明显）。

- **知识点 4：量化权重的"预处理"格式**
  - **是什么**：量化 checkpoint 里存的是"标准格式"权重，但 kernel 需要"重排后"的格式（如 interleaved、转置）。`process_weights_after_loading` 负责转换。如果权重已经被离线预处理过，就要跳过这一步。
  - **为什么重要**：Commit 15 新增 `supports_pre_processed_weights` 属性，让 compressed-tensors W8A8 INT8 能识别"已预处理"权重。不检查就重复处理，会导致权重被二次变换、结果全错。
  - **动手试试**：
    ```python
    # 概念演示：为什么"预处理"不能重复做
    import torch

    w = torch.randn(4, 8)  # 原始权重
    # 第一次预处理：按 2x2 块重排
    def preprocess(w):
        return w.reshape(2, 2, 2, 4).permute(0, 2, 1, 3).reshape(4, 8)

    w1 = preprocess(w)
    w2 = preprocess(w1)  # 错误：二次处理
    print("一次处理 == 原权重?", torch.equal(w1, w))
    print("二次处理 == 原权重?", torch.equal(w2, w))
    print("一次 != 二次?", not torch.equal(w1, w2))
    ```
  - **预期结果**：你会看到二次处理改变了权重。这就是为什么 `is_weights_pre_processed()` 为真时必须 `return` 跳过处理。

- **知识点 5：平台抽象层——`current_platform` vs `torch.cuda`**
  - **是什么**：`torch.cuda.get_device_name()` 硬编码了 NVIDIA。`current_platform.get_device_name()` 会根据当前后端（CUDA/ROCm/XPU/CPU）分派到正确实现。
  - **为什么重要**：Commit 19 把 LoRA Triton ops 里的 `torch.cuda` 换成 `current_platform`。这类"硬编码"是移植到 AMD/Intel 时最常见的坑——在 XPU 上 `torch.cuda` 直接报错或返回错误信息。
  - **动手试试**：
    ```python
    # 检查你环境里的平台抽象
    from vllm.platforms import current_platform
    print("平台:", current_platform.device_name)
    print("是否 CUDA:", current_platform.is_cuda())
    print("是否 ROCm:", current_platform.is_rocm())
    print("是否 XPU:", current_platform.is_xpu())
    print("设备名:", current_platform.get_device_name())
    ```
  - **预期结果**：能看到当前环境的平台信息。如果你只有 NVIDIA GPU，会看到 `is_cuda() == True`。理解这层抽象，你就懂了 vLLM 多后端支持的骨架。

---

## 🔥 重要更新

1. **Commit 4（block-FP8 GEMM 64 位偏移）**：修复了一个静默的正确性 bug——超大权重矩阵下 FP8 GEMM 会因 int32 溢出算错。对跑大模型 FP8 量化的用户是必须升级的修复。
2. **Commit 6（FlashInfer 升级到 0.7.6）**：同时解除了 `nvidia-cudnn-frontend < 1.33` 的版本锁，说明上游 API 已对齐。涉及注意力 kernel 名称变更（`transOut` → `transO`），是依赖链的关键跳板。
3. **Commit 3（dots.ocr encoder CUDA graph）**：多模态模型也能享受 CUDA Graph 加速了，配合 token budget 分桶策略，是 OCR/文档解析场景的性能提升点。
4. **Commit 5（ROCm MoRI-IO 传输）**：EC CPU connector 新增 AMD MoRI-IO 数据面，且 `ec_enable_nixl` 更名为 `ec_enable_p2p`（旧名兼容）。AMD 生态在分离式推理上补齐了关键一块。

---

## 📋 逐条解读

### 1. [Docs] Prepare PaddleOCR-VL recipe for the Ascend owner overlay
- **代码层面**：改了 `docs/models/supported_models.md`（给 Paddle-OCR 加链接）和 `recipes/models/PaddlePaddle/PaddleOCR-VL.yaml`（更新日期、把依赖标为 `optional`、加 `brand: NVIDIA`、删掉重复的安装/启动命令，改为指向平台特定说明）。
- **新手概念课堂**：Recipe（配方）就像"菜谱"——告诉你用什么硬件、装什么依赖、跑什么命令。把依赖标 `optional` 意味着"这个依赖不是所有人都需要"，比如只有用文档解析功能才装 `paddleocr[doc-parser]`。
- **对你有什么影响**：如果你在昇腾（Ascend）NPU 上跑 PaddleOCR-VL，文档现在会引导你到正确的平台说明，而不是照抄 NVIDIA 的安装命令。

### 2. [Docs] Mark ExampleConnector as testing only
- **代码层面**：改了 4 个文档文件，把 `ExampleConnector` 的描述从"示例用法"改为"仅用于测试和调试"，并指向生产级替代品（NixlConnector、MooncakeConnector）。安全文档新增"仅在可信测试环境使用"的警告。
- **新手概念课堂**：`ExampleConnector` 是"教学玩具"——它把 KV cache 写到磁盘来演示分离式推理，但磁盘 I/O 慢、无安全隔离，绝不能上生产。就像学骑车用辅助轮，学会了要拆掉。
- **对你有什么影响**：如果你照着旧文档用 ExampleConnector 部署生产服务，现在会被明确警告"别这么干"。生产请用 Nixl/Mooncake。

### 3. [Model] dots.ocr: support encoder CUDA graph
- **代码层面**：在 `docs/design/cuda_graphs_multimodal.md` 表格加 `DotsOCRForCausalLM`；离线示例列表加 `dots_ocr`；测试文件新增 dots.ocr 的 VitCudagraph 配置（token budget 4096）和一个验证"graph 命中 vs eager 回退"的测试函数。
- **新手概念课堂**：视觉编码器（ViT）处理图像时，不同图片的 patch 数量不同，形状不固定，所以不能直接录 CUDA Graph。解决方案是"分桶"：按 token 数量分几个档位（如 4096），每个档位录一个 graph，超出就回退到 eager 模式。
- **对你有什么影响**：用 dots.ocr 做文档解析时，图像编码阶段会更快（尤其小 batch 场景），且行为与 eager 模式一致（有测试保证）。

### 4. [Bugfix] Use 64-bit row offsets in the block-FP8 Triton GEMM
- **代码层面**：在 `fp8_utils.py` 的 `_w8a8_triton_block_scaled_mm` 中，根据 `A/B/C.numel() > 2**31` 决定用 32 位还是 64 位偏移；benchmark 和测试同步更新，新增 3 个"越过 int32 边界"的测试用例（分别针对 A、B、C 溢出）。
- **新手概念课堂**：想象一个图书馆有 21 亿本书，用 32 位编号最多编到 21 亿。第 21 亿零 1 本开始编号就"绕回"到负数，管理员会去错误书架取书。64 位编号就像换了一本更大的登记簿。
- **对你有什么影响**：如果你用 FP8 量化跑超大模型（权重矩阵元素数超 21 亿），之前可能静默算错，现在修复了。普通小模型无感知。

### 5. [Feature][ROCm] Add MoRI-IO data transport for the EC CPU connector
- **代码层面**：`ec_cpu_connector.md` 大改：`ec_enable_nixl` 更名为 `ec_enable_p2p`（旧名兼容），新增 `ec_transport` 选项（`"nixl"` 默认 / `"moriio"`）。代码层新增 MoRI-IO 传输实现（RDMA 后端）、ZMQ PUSH/PULL 完成通知、`amd-mori` 依赖检查。
- **新手概念课堂**：数据面（data plane）是"搬货的卡车"，控制面（control plane）是"调度中心"。NIXL 和 MoRI-IO 都是卡车公司，前者通用，后者是 AMD 自家优化。`ec_enable_p2p` 是"是否启用跨实例搬运"的总开关，`ec_transport` 选"用哪家卡车"。
- **对你有什么影响**：AMD GPU 用户现在可以用 MoRI-IO 做编码器缓存 P2P 传输，不依赖 NIXL。配置时注意 producer 和 consumer 的 `ec_transport` 必须一致。

### 6. [Dependency] Upgrade FlashInfer to 0.7.6
- **代码层面**：`requirements/cuda.txt` 中 `flashinfer-python` 从 0.7.4 升到 0.7.6，`nvidia-cudnn-frontend` 从 `>=1.31.0,<1.33` 放宽到 `>=1.33.0`。`trtllm_bmm.py` 里所有 kernel 名称的 `transOut` 改为 `transO`（上游重命名）。
- **新手概念课堂**：依赖升级像"换发动机"——新版本可能改了零件名字（kernel 名），必须同步改调用方，否则"找不到零件"报错。放宽版本锁说明上游 API 终于稳定了。
- **对你有什么影响**：升级 vLLM 后 FlashInfer 相关 kernel（如 KDA 线性注意力）会用新版，性能可能提升。如果你自己写了调用 `transOut` kernel 的代码，需要改名。

### 7. [XPU][Docker] Install Python from deadsnakes PPA to match the main Dockerfile
- **代码层面**：`Dockerfile.xpu` 新增 `DEADSNAKES_MIRROR_URL`/`DEADSNAKES_GPGKEY_URL` 参数（支持第三方镜像），用 `add-apt-repository ppa:deadsnakes/ppa` 装 Python（带 3 次重试），用 `update-alternatives` 设默认 python3，`uv venv` 改为用系统 Python 且 `--no-python-downloads`。
- **新手概念课堂**：deadsnakes PPA 是 Ubuntu 上装新版 Python 的"官方外挂仓库"。之前 XPU 镜像用 `python3.12` 包名，主镜像用 PPA，两者不一致会导致构建行为差异。`update-alternatives` 是 Linux 的"默认程序切换器"。
- **对你有什么影响**：XPU 镜像构建更稳定（有重试），且与主镜像行为一致。企业内网可配镜像 URL 绕过 PPA 访问限制。

### 8. [Recipes][XPU] Fix Qwen3.5 GPTQ-Int4 serving configurations on Intel Arc Pro B70
- **代码层面**：`Qwen3.5-27B.yaml` 的 fp8 和 gptq_int4 变体新增 `hardware_overrides`（Arc Pro B60/B70 加 `--max-model-len 8192`），gptq_int4 在 B70 上加 `tp: 2`（双卡张量并行）。`Qwen3.5-35B-A3B.yaml` 加 `--max-num-seqs 128`。
- **新手概念课堂**：`hardware_overrides` 是"按硬件定制的参数补丁"。同一模型在不同 GPU 上显存/算力不同，需要不同的 `max-model-len`（上下文长度）和 `tp`（张量并行卡数）。就像同一道菜在不同锅上要调火候。
- **对你有什么影响**：在 Intel Arc Pro B70 上跑 Qwen3.5-27B GPTQ-Int4 时，会自动用 2 卡 TP + 8192 上下文，开箱即用不用手动调。

### 9. [Model][Hardware] Inkling 2: enable FP8 (E4M3) KV cache on Ampere and Ada (SM80/SM86/SM89)
- **代码层面**：`attention.py` 的 `supported` 元组在非 SM90 且非 SM120 时加入 `"fp8"`/`"fp8_e4m3"`；新增 `_fp32_to_e4m3_sw` 软件转换函数（SM89 以下无硬件 FP8 转换指令）；测试去掉 `@requires_sm90` 装饰器，新增软件转换正确性测试。
- **新手概念课堂**：FP8 E4M3 是 8 位浮点（4 位指数 + 3 位尾数）。Ampere（SM80/86）没有硬件 FP8 转换指令，只能用软件模拟（逐位运算），比硬件慢但能用。SM89（Ada）有硬件支持。软件转换还要处理"饱和"（超范围钳到 ±448）而非 torch 默认的"变 NaN"。
- **对你有什么影响**：用 Ampere/Ada 显卡跑 Inkling 2 时，可以用 `--kv-cache-dtype fp8` 省一半 KV cache 显存，代价是软件转换带来的一点开销。

### 10. [Perf][KDA] Export internal prefill checkpoints for FlashInfer KDA
- **代码层面**：测试新增 FlashInfer KDA 的 prefill checkpoint 导出测试（32/256 token 边界）；`gdn_attn.py` 新增 `build_flashinfer_kda_checkpoint_plan`；`MambaPrefillCheckpointMetadata` 新增 `offsets` 和 `query_lens` 字段。
- **新手概念课堂**：KDA（Kimi Delta Attention）是线性注意力的一种，prefill 时按 chunk 处理，每个 chunk 结束时保存"状态快照"（checkpoint）。如果后续请求能复用这些快照，就不用从头算。就像打游戏存盘，读档比重玩快。
- **对你有什么影响**：用 Kimi K3/GLM5 等 KDA 模型做长上下文推理时，多轮对话或前缀复用的 prefill 会更快（checkpoint 命中时）。

### 11. [Doc][ROCm] Add verified MI300X and MI325X entries to Qwen3.8-27B recipe
- **代码层面**：`Qwen3.8-27B.yaml` 的 `verified_hardware` 加 `mi300x`/`mi325x`；fp8 变体新增 `hardware_overrides`（用 ROCm nightly 镜像 + `ROCM_AITER_FA` 后端 + fp8 KV cache + `VLLM_ROCM_USE_AITER=1`）；新增 notes 说明"仅验证了 FP8 TP1，BF16 未验证"。
- **新手概念课堂**：AITER 是 AMD 的 AI 算子库（类似 NVIDIA 的 cuBLAS/cuDNN）。`ROCM_AITER_FA` 是 AMD 上的 FlashAttention 实现。文档明确写"验证了什么、没验证什么"，是负责任的做法。
- **对你有什么影响**：在 MI300X/MI325X 上跑 Qwen3.8-27B，可以直接抄文档里的 FP8 配置（含 GSM8K 0.951/RULER 1.00 的实测分数），不用自己摸索。

### 12. [EPD] Partition per-video kwargs in the multimodal processor
- **代码层面**：`disagg_epd_proxy.py` 新增 `_video_positions`（映射 fan-out 后的 item 索引到原请求中的视频位置）、`include_video_embeds` 参数、`EPD_VIDEO_PARTITION_KEY` 常量；流式请求的编码器错误改为在 SSE 开始前返回 HTTP 错误。
- **新手概念课堂**：EPD = Encoder-Prefill-Decode 三段分离。一个请求可能含多个视频，每个视频有自己的 `fps`/`num_frames` 参数。编码器实例只处理一个视频片段，需要知道"我是第几个视频、用哪组参数"。`_epd_video_partition` 就是贴在请求上的"分片标签"。
- **对你有什么影响**：用 EPD 架构处理多视频请求时，逐视频参数能正确切分到各编码器实例，且流式请求的编码错误会更早暴露（不会 SSE 流到一半才报错）。

### 13. [XPU][KV Offload] Allow async_init on XPU
- **代码层面**：`spec.py` 的 `async_init` 平台检查从 `is_cuda()` 改为 `is_cuda() or is_xpu()`；`gpu_worker.py` 的 `_relax_stream_capture()` 仅在 CUDA 上调用；文档和测试同步更新（三组参数化测试：cuda/xpu/other）。
- **新手概念课堂**：`async_init` 是"后台预热"——启动时在后台把 CPU 内存页预取并锁定（pin），期间引擎先不 offload，等全部 worker 就绪再启用。`_relax_stream_capture` 是 CUDA 特有的"放宽 stream capture 限制"，XPU 不需要。
- **对你有什么影响**：Intel XPU 用户现在可以用 `async_init: true` 加速 KV offload 启动，不用等同步初始化完成。

### 14. [XPU] Enable DSpark batch-sharded sequential sampling
- **代码层面**：`base_device_communicator.py` 新增 `supports_sharded_sequential_sampling` 属性（默认 False）；CUDA 实现返回 `pynccl_comm is not None and not disabled`；XPU 实现返回 True；`cuda_communicator.py` 的 `all_gather` 在 `dim == 0` 时直接返回（NCCL 已按 rank 顺序写）。CI 加 `test_sharded_sampling.py`。
- **新手概念课堂**：DSpark 是投机解码（speculative decoding）的一种。词表很大时，每个 GPU 只持有词表的一个分片（shard），采样需要跨 GPU 交换 logits 并"按顺序"收集 draft token。`supports_sharded_sequential_sampling` 是"我这个通信后端能不能干这活"的能力声明。
- **对你有什么影响**：Intel XPU 上现在能用 DSpark 的分片顺序采样（投机解码加速），之前 CUDA 专属。

### 15. [Quantization] Add pre-processed support for compressed W8A8 INT8
- **代码层面**：`compressed_tensors_w8a8_int8.py` 新增 `supports_pre_processed_weights` 属性（检查策略是 CHANNEL、非静态输入、输入对称、kernel 是 Cutlass/Triton INT8）；`process_weights_after_loading` 开头加 `if is_weights_pre_processed(): return`。
- **新手概念课堂**：量化权重有两种形态："标准格式"（checkpoint 里的）和"kernel 友好格式"（重排后的）。通常加载后要转换（`process_weights_after_loading`）。但有些工具链会离线预转换好，这时再转一次就错了。`supports_pre_processed_weights` 是"我这个后端支不支持直接吃预转换权重"的声明。
- **对你有什么影响**：用预处理的 W8A8 INT8 checkpoint 时不再报错或双重转换。如果后端不支持预转换格式，会明确报 `RuntimeError` 而非静默算错。

### 16. [Rust Frontend] Encode ordinary text with fastokens' own encode_ordinary
- **代码层面**：`rust/src/tokenizer/src/hf.rs` 删除了手写的 `fastokens_fused_split`、`fastokens_pre_tokenized_ordinary`、`encode_fastokens_ordinary` 三个函数（约 70 行），改为直接调用 fastokens 库自带的 `encode_ordinary`。
- **新手概念课堂**：这是典型的"删代码是进步"——之前 vLLM 自己实现了一套 fastokens 的普通文本编码逻辑（怕库版本不兼容），现在上游库提供了稳定 API，就删掉重复实现，减少维护负担和 bug 面。
- **对你有什么影响**：Rust 前端的 tokenizer 行为与 fastokens 库保持一致，减少"vLLM 编码结果和 HF 不一致"的诡异 bug。

### 17. [Tool Parser] Fix MiniCPM5 XML tool calls
- **代码层面**：测试大改（新增 179 行），修正若干行为：无 name 的参数不再"满足必填"、重复参数保留第一个值、大小写敏感参数报错时保留函数名在 content、缺失 `</param>` 时能恢复、新增 Responses API 集成测试。解析器逻辑相应调整（容错恢复、必填校验）。
- **新手概念课堂**：工具调用（tool call）解析器要把模型输出的 XML/JSON 文本解析成结构化 `{name, arguments}`。模型经常输出"不完美"的 XML（缺闭合标签、重复参数），解析器要能容错恢复而不是直接失败。`Responses API` 是 OpenAI 的新接口格式，解析器要同时支持 Chat Completions 和 Responses 两种。
- **对你有什么影响**：用 MiniCPM5 做工具调用时，模型输出的小瑕疵（缺标签、重复参数）不再导致整个调用失败，而是尽力恢复。

### 18. [Triton] Enable tunable BLOCK_SIZEs based on current platform
- **代码层面**：`triton_utils/dispatcher.py` 新增 `override_kernel_heuristics`（按 kernel 名覆盖 `@triton.heuristics` 的取值，支持常量或函数）；`current_platform.register_triton_kernel_overrides()` 在 worker 初始化时调用；CPU/ARM 平台注册自己的 BLOCK_SIZE 覆盖；测试新增 `_RecordingJitKernel` 验证覆盖生效。
- **新手概念课堂**：Triton kernel 的 `BLOCK_SIZE` 是编译期常量，不同平台最优值不同（NVIDIA GPU 用 8192，ARM CPU 可能用 1024）。`override_kernel_heuristics` 让你"不改 kernel 源码，只改启动参数"——就像同一首歌在不同音响上调不同均衡器。
- **对你有什么影响**：ARM CPU 用户（如 Grace/Grace Hopper）的 Triton kernel 会自动用适合 ARM 的 BLOCK_SIZE，性能更好。其他平台行为不变。

### 19. [Fix] Use current_platform instead of torch.cuda for device abstraction
- **代码层面**：`vllm/lora/ops/triton_ops/utils.py` 的 `load_lora_op_config` 里，`torch.cuda.get_device_name()` 改为 `current_platform.get_device_name()`。
- **新手概念课堂**：`torch.cuda` 是"只认 NVIDIA"的硬编码。`current_platform` 是 vLLM 的抽象层，会根据实际后端（CUDA/ROCm/XPU/CPU）分派。就像写"叫快递"而不是"叫顺丰"——换哪家快递都能用。
- **对你有什么影响**：在非 NVIDIA 平台（AMD/Intel）上用 LoRA 时，不再因 `torch.cuda.get_device_name()` 报错或返回错误设备名，LoRA 配置能正确加载。

### 20. [Bugfix][Kimi K3] Fix a shared-memory race in the native AttnRes kernel
- **代码层面**：`csrc/kimi_k3/attn_res_kernel.cu` 在 `attn_res_fwd_online_v2_kernel` 里加了两处 `named_barrier_sync(CONSUMER_THREADS, 0)`——一处在一组 warp 读完 `ws_stats` 之后、覆盖之前；另一处在写 `plan.ws_stats[comp_wid][0]` 之前。
- **新手概念课堂**：共享内存（shared memory）是 GPU 上所有线程共享的"白板"。如果 warp A 还在读白板上的旧值，warp B 就擦掉写新值，A 会读到错误数据——这就是"竞态"（race condition）。`named_barrier_sync` 是"等所有人都读完再擦"的同步点，像会议纪要"等所有人看完再翻页"。
- **对你有什么影响**：Kimi K3 的 AttnRes 注意力 kernel 在高并发/特定调度下可能偶发算错（结果不稳定），此修复消除了这个竞态。如果你是 K3 用户且遇到"同样输入偶尔不同输出"，这个修复可能相关。

## sglang
## 💡 今日关键词

- **关键词：AMD/ROCm 适配**
  - 一句话通俗解释：让 SGLang 的推理引擎在 AMD 的 GPU（MI 系列）上也能正确、高效地跑起来。
  - 为什么社区在关注：今天 20 个 commit 里有 2 个专门修 AMD 的 attention 后端（#54027、#48083），说明 SGLang 正在认真把 AMD 当作一等公民，而不是"能跑就行"。异构计算（NVIDIA + AMD + Intel + 昇腾 NPU）已经是现实。
  - 对新手意味着什么：如果你只会 CUDA，学一点 HIP/ROCm 的差异（比如 `triton_backend_hip.py` 这种后端分支）会让你在国产/非 NVIDIA 硬件岗位上很有竞争力。

- **关键词：投机解码（Speculative Decoding）的显存安全**
  - 一句话通俗解释：用一个"小模型草稿 + 大模型验证"的方式加速生成，但 CUDA Graph 捕获的显存不能被悄悄回收。
  - 为什么社区在关注：Commit #52927 修的是一个非常隐蔽的 bug——缓存扩容后旧 buffer 被释放，但已经捕获的 CUDA Graph 还在往里写，导致结果错乱。这类"生命周期"问题在推理引擎里极难调试。
  - 对新手意味着什么：想深入推理引擎，必须理解 CUDA Graph、显存池、对象生命周期。这是从"会调 API"到"能改引擎"的分水岭。

- **关键词：量化 KV Cache（INT8 / FP8 / RoPE0）**
  - 一句话通俗解释：把 KV Cache 从 BF16 压成 INT8/FP8，省显存、提吞吐，但要注意 kernel 对数据布局的假设。
  - 为什么社区在关注：#52774 给昇腾 NPU 加了 RoPE0 + C8 的 INT8 KV cache 支持；#53783 在 diffusion 里复用 FP8 量化结果。量化已经从"权重"扩展到"激活 + KV"。
  - 对新手意味着什么：量化是推理优化的核心技能，学会看 `qk_rope_head_dim`、block scale、packed record 这些细节，你就能读懂大部分量化 kernel。

- **关键词：多模态/扩散模型（Diffusion）工程化**
  - 一句话通俗解释：SGLang 不再只是 LLM 推理，还在做图像/视频生成（HunyuanVideo、MiniMax-H3、ERNIE-Image）。
  - 为什么社区在关注：今天有 5 个 commit 涉及 diffusion（#53477、#53243、#53783、#53576，以及 CPU cookbook 文档），说明多模态生成正在成为 SGLang 的第二增长曲线。
  - 对新手意味着什么：如果你对 AIGC 感兴趣，diffusion 的显存管理（layerwise offload）、分辨率对齐、特征复用都是很好的切入点。

- **关键词：新模型适配（MiniCPM5、GLM-5.3、Qwen3.6）**
  - 一句话通俗解释：每来一个新模型，就要写 config、注册架构、适配 attention/MoE。
  - 为什么社区在关注：#52071 加了 MiniCPM5-15B-A2.5B（MoE），#52774 支持 GLM-5.3 Flash 的 KV cache。模型迭代速度极快，适配能力是框架的护城河。
  - 对新手意味着什么：学会"读 HF config → 写 SGLang config → 跑通一次推理"是进入开源推理框架最快的路径。

---

## 🧪 重要知识点 & 动手实验

- **知识点 1：CUDA Graph 与显存生命周期（来自 #52927）**
  - **是什么**：CUDA Graph 把一串 GPU 操作"录制"下来，之后一键回放，省掉 CPU 调度开销。但录制时绑定的显存地址必须一直有效。
  - **为什么重要**：如果缓存扩容时把旧 buffer 释放了，回放的 graph 会写到被复用的内存里，结果静默错误（不崩溃，但答案错）。这类 bug 在生产环境极难发现。
  - **动手试试**：
    ```python
    import torch
    # 模拟：graph 捕获了 tensor A，之后 A 被释放，新 tensor 占用同一块内存
    a = torch.zeros(1024, device="cuda")
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        a.add_(1.0)
    del a                      # 旧 buffer 被回收
    b = torch.full((1024,), -7.0, device="cuda")  # 可能复用同一块内存
    g.replay()
    print(b[:5])               # 若复用，会看到 -6.0 而不是 -7.0
    ```
  - **预期结果**：你会看到 `b` 的部分元素被 graph 回放"污染"成 -6.0，直观理解为什么 SGLang 要用 `_DFLASH_CHAIN_VERIFY_RETIRED` 列表把旧 buffer 留住。

- **知识点 2：KV Cache 量化与 RoPE 维度（来自 #52774）**
  - **是什么**：KV Cache 存的是历史 token 的 Key/Value。量化成 INT8 能省一半显存，但 kernel 对"RoPE 部分占多少维"有硬编码假设。
  - **为什么重要**：GLM-5.3 Flash 用了 RoPE0（即 `qk_rope_head_dim=0`），旧代码只允许 64，直接报错。理解 `qk_rope_head_dim` 是读懂 DSA/MLA 类模型的关键。
  - **动手试试**：
    ```python
    # 查看任意 HF 模型的 RoPE 维度
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained("deepseek-ai/DeepSeek-V3", trust_remote_code=True)
    print("qk_rope_head_dim =", getattr(cfg, "qk_rope_head_dim", None))
    print("qk_nope_head_dim =", getattr(cfg, "qk_nope_head_dim", None))
    ```
  - **预期结果**：DeepSeek 系列通常 `qk_rope_head_dim=64`；如果你找一个 RoPE0 模型（如某些 GLM 变体），会看到 0。这解释了为什么 #52774 要把白名单从 `(64,)` 改成 `(0, 64)`。

- **知识点 3：FlashAttention 的 tile size 选择（来自 #53621）**
  - **是什么**：Attention kernel 把 Q/K/V 切成小块（tile）放进 SMEM 计算。tile 越大，K/V 复用越多，但可能放不下或产生"尾波"（tail wave）浪费。
  - **为什么重要**：SM120（Blackwell）只有 99KB SMEM，tile 选择直接决定吞吐。Commit 里针对"一条长序列 + 一条短 padding 序列"的特殊 case 做了启发式选择。
  - **动手试试**：
    ```python
    # 粗略估算 tile 的 SMEM 占用（bf16，M×N tile）
    def smem_bytes(M, N, head_dim, dtype_bytes=2):
        # Q tile + K tile + V tile 的近似
        return (M * head_dim + 2 * N * head_dim) * dtype_bytes
    for M, N in [(64, 64), (128, 64), (128, 128)]:
        print(f"M={M}, N={N}: {smem_bytes(M, N, 128)/1024:.1f} KB")
    ```
  - **预期结果**：你会看到 M=128,N=128 时接近 99KB 上限，理解为什么代码里要判断 `tail == 0 or 2*tail >= num_sms` 才敢用大 tile。

- **知识点 4：扩散模型的 layerwise offload 与 kernel 融合（来自 #53477）**
  - **是什么**：Diffusion 模型很大，把每一层的权重在 CPU/GPU 之间来回搬（offload）。但融合 kernel（如 linear+GELU）在权重不在 GPU 时会看到 `(1,)` 的占位符，误判为"不合法"而放弃融合。
  - **为什么重要**：offload 和 kernel 融合是 diffusion 推理的两大优化，二者冲突会导致性能回退。
  - **动手试试**：
    ```python
    import torch, torch.nn as nn
    linear = nn.Linear(64, 128)
    # 模拟 offload 占位符
    linear.weight = nn.Parameter(torch.empty(1), requires_grad=False)
    linear.weight._sglang_layerwise_offloaded = True
    print("weight.dim() =", linear.weight.dim())  # 1，旧代码会拒绝融合
    ```
  - **预期结果**：看到 `dim()=1`。理解 #53477 为什么在 `_static_reject_reason` 里加 `_sglang_layerwise_offloaded` 判断——"形状在使用时再判断"。

- **知识点 5：确定性推理的后端选择（来自 #48083）**
  - **是什么**：`--deterministic` 要求同样输入产生 bit-level 相同输出。不同 attention 后端的归约顺序不同，结果会差几个 ULP。
  - **为什么重要**：HIP（AMD）上原来默认走了一个非确定性的后端，导致复现实验失败。修复是显式指定 `triton`。
  - **动手试试**：
    ```python
    # 演示浮点归约顺序导致的非确定性
    import torch
    x = torch.randn(100000, device="cuda")
    a = x.sum()
    b = x[torch.randperm(100000, device="cuda")].sum()
    print(a.item(), b.item(), (a-b).abs().item())
    ```
  - **预期结果**：两个和不等（差值 ~1e-3 量级）。这就是为什么确定性推理必须固定 kernel 和后端——归约顺序一变，结果就变。

---

## 🔥 重要更新

1. **#52087 通信库大重构**：把 fused all-reduce 的 push/pull 两套 kernel 统一成模板，删掉 1000+ 行重复 CUDA 代码。这是分布式推理的核心基础设施，影响所有 TP/EP 场景的性能和可维护性。
2. **#52927 投机解码显存 bug 修复**：CUDA Graph 捕获的 buffer 被扩容回收导致静默错误，属于"不修就会在线上偶发错答案"的严重问题，还配了专门的回归测试。
3. **#52774 昇腾 NPU 支持 GLM-5.3 Flash 的 INT8 KV Cache**：国产硬件 + 量化 + 新模型三重叠加，说明 SGLang 在国产算力生态上的投入在加速。
4. **#52071 新增 MiniCPM5-15B-A2.5B**：又一个 MoE 模型进入支持列表，160 个专家、top-16 路由，是学习 MoE 推理的好样本。

---

## 📋 逐条解读

### 1. [Fix] [AMD] inkling2: Read the full sliding window in ROCm decode (#54027)
- **代码层面**：改 `triton_backend_hip.py` 的 `init_inkling2_state`。从模型的 `hf_config.text_config` 里读 `sliding_window_size`，然后把 `backend.window_lengths` 里每个窗口长度都提升到至少等于 `window`。
- **新手概念课堂**：滑动窗口注意力像"只看最近 N 条聊天记录"。但子池的窗口实际比新 token 落后 1 个 key，decode 时要读满 w 个才不丢信息。原代码读少了 1 个，AMD 上就出错。
- **对你有什么影响**：如果你在 AMD GPU 上跑 Inkling2 系列模型做 decode，之前可能结果不对；现在修好了。普通 NVIDIA 用户无感知。

### 2. [Refactor] comm: Unify the fused all-reduce kernels into push / pull templates (#52087)
- **代码层面**：删除 `all_reduce_fusion.cuh`（1027 行），把融合 MoE finalize + all-reduce + RMSNorm 的 kernel 重构成 push/pull 两个模板。用 Lamport 标记协议（+0.0 重映射为 -0.0）判断数据是否到达。
- **新手概念课堂**：all-reduce 像"开完小组会每个人把结论同步给所有人"。push 是"我主动发给你"，pull 是"你来我这拿"。统一模板后，新增通信模式只需写一份代码。
- **对你有什么影响**：多卡推理（TP/EP）的代码更好维护，未来新硬件适配更快。性能上应该持平或略好。

### 3. [Doc] cookbook: Render AgentX sidecar-mode launches with their pinned srt-slurm (#54054)
- **代码层面**：改 `_agentx.jsx` 渲染逻辑，支持多节点 worker（`nodes_per_worker > 1`）时每个节点都跑一个 sidecar；同时更新 MiniMax-M3.1 的 cookbook 数据（PR 状态从 in-progress 变 verified）。
- **新手概念课堂**：sidecar 像"每个工人旁边配一个助理"，负责注册和转发请求。多节点时每个节点都要配一个助理。
- **对你有什么影响**：用 AgentX 部署多节点模型时，文档给出的启动命令更准确了。

### 4. [Refactor] megakernel-binding: Offer the SWA key layout through KvPoolView (#52920)
- **代码层面**：在 `KvPoolView` 上加 `get_swa_key_layout()` 方法，转发到 `pool.get_swa_key_layout()`，返回 `KVLayout` 枚举（如 `V41_NEW`）。配套单元测试。
- **新手概念课堂**：SWA（Sliding Window Attention）的 KV 在内存里有不同"排版"（layout）。Megakernel 需要知道排版才能正确寻址。这是给 kernel 插件暴露信息。
- **对你有什么影响**：使用 megakernel 插件的用户，SWA 模型的 kernel 能拿到正确的布局信息，减少潜在错误。

### 5. [Fix] speculative: Keep superseded chain verify buffers alive for captured graphs (#52927)
- **代码层面**：在 `dflash_utils.py` 加全局列表 `_DFLASH_CHAIN_VERIFY_RETIRED`，扩容时把旧 buffer 存进去而不是让它被 GC 回收。新增 CUDA 测试验证"扩容后 graph 回放仍正确，且不污染新分配的内存"。
- **新手概念课堂**：CUDA Graph 像"录好的广播体操视频"，视频里指向的场地（显存）不能拆。扩容时旧场地要保留，否则视频回放会踩到别人的场地。
- **对你有什么影响**：使用投机解码（DSpark/DFlash）且 batch 动态增长时，之前可能偶发错答案，现在修好了。

### 6. [Feat] minicpm5: Add MiniCPM5-15B-A2.5B support (#52071)
- **代码层面**：新增 `configs/minicpm5.py`（`MiniCPM5Config`，`model_type="minicpm5_moe"`），注册到 `all_configs.py`。默认 28 层、32 头、2 个 KV 头、160 个路由专家、top-16、1 个共享专家。
- **新手概念课堂**：MoE（混合专家）像"医院分诊"——每个 token 只找 top-16 个专家看病，其他专家休息。15B 总参数但每 token 只激活 2.5B，所以叫 A2.5B。
- **对你有什么影响**：可以直接 `sglang serve --model-path <MiniCPM5>` 跑这个新模型了。

### 7. [Fix] mem_cache: Make PLE logical clearing safe while KV memory is offloaded (#40480)
- **代码层面**：把 `ShortConvPool.clear()` 和 `NGramPool.clear()` 改成空操作（`pass`），因为 `flush_cache()` 可能在 KV 显存被 offload 时调用，此时 `conv_state` 已不在 GPU 上。逐 slot 初始化交给 `reset_slots`。新增 191 行单元测试模拟"显存被 unmap"的情况。
- **新手概念课堂**：offload 像"把书暂时放回书架"，此时你不能在书上写字（会写到空气里）。逻辑清空要延后到真正使用时。
- **对你有什么影响**：使用 PLE（Per-Layer Embedding）+ KV offload 的场景不再崩溃。

### 8. [Test] [NPU] qwen3.6-27b: restore eval batch 16 and trim decode graph sizes (#54020)
- **代码层面**：改 nightly NPU workflow，把精度数据集规则从"周一到周五 gsm8k"改成"周一到周六"；decode graph 尺寸从 `[2,8,16,32,40,45,50,54]` 精简为 `[2,8,16,24]`；eval batch 从 8 恢复到 16。
- **新手概念课堂**：CI 测试配置调优——graph 尺寸太多会拖慢测试，太少覆盖不够。这是工程经验。
- **对你有什么影响**：只影响 NPU 的 nightly CI，普通用户无感。

### 9. [Fix] [AMD] attention: Default deterministic inference to Triton on HIP (#48083)
- **代码层面**：在 `overrides.py` 的 `_deterministic_attention_backend` 里加分支：`elif get_platform().is_hip: backend = "triton"`。
- **新手概念课堂**：确定性推理要求同输入同输出。不同 attention 后端归约顺序不同，结果差几个 ULP。HIP 上原来默认的后端不保证确定性，改用 Triton。
- **对你有什么影响**：AMD 用户开 `--deterministic` 时结果可复现了。

### 10. [Fix] diffusion: Keep the linear+GELU fusion mounted on layerwise-offloaded weights (#53477)
- **代码层面**：`fused_linear_gelu_site.py` 的 `_static_reject_reason` 里，当 `weight.dim() != 2` 时额外检查 `_sglang_layerwise_offloaded` 标记，是占位符就放行（形状在使用时再判断）。新增 133 行测试。
- **新手概念课堂**：offload 时权重是 `(1,)` 占位符，融合 kernel 看到非 2D 就拒绝挂载。修复是"别在静态检查时一刀切，运行时再看"。
- **对你有什么影响**：diffusion 模型用 layerwise offload 时，linear+GELU 融合不再被误禁用，性能更好。

### 11. [Fix] diffusion/hunyuan: Align HunyuanVideo request sizes to the 16-pixel patch grid (#53243)
- **代码层面**：`HunyuanSamplingParams` 加 `_align_resolution`，把宽高对齐到 `vae_spatial_compression_ratio * dit_patch_size`（16 的倍数）。缺一边时按 16:9 补。warmup 请求也走同样逻辑。新增 140 行测试。
- **新手概念课堂**：DiT 把 latent 切成 2×2 patch，VAE 又压缩 8 倍，所以尺寸必须是 16 的倍数。否则 kernel 报错或结果错。
- **对你有什么影响**：请求 1000×1000 会被自动调成 992×992 并打 warning，不再报错。

### 12. [Perf] [NVIDIA] attention/fa4: Skip the hd256 KV copy on SM90 for strided paged caches (#52080)
- **代码层面**：`flash_attention_v4.py` 加 `_uses_dedicated_hd256_kernel()`（只在 SM100/SM110 返回 True）。SM90 上 hd256 路径不再强制 `contiguous()` 拷贝 K/V，直接读真实 stride。
- **新手概念课堂**：unified memory pool 里一个 token slot 存多层 K/V，单层 cache 是"跨步视图"。旧代码为了满足 kernel 假设每次拷贝整个 cache，很慢。SM90 的 kernel 能读 stride，不用拷。
- **对你有什么影响**：SM90（H100）上 hd256 + paged KV 的 attention 更快，省掉一次全量拷贝。

### 13. [Doc] [XPU] Cookbook: Update to the cookbook for models supported by Intel Arc Pro B-Series GPUs (#47370)
- **代码层面**：多个 cookbook `.mdx` 加 "Intel Arc Pro B-Series GPUs (BMG)" 硬件支持说明；`export_commands.mjs` 的 `UNDETECTED_HARDWARE` 加 `arc_b`。
- **新手概念课堂**：Intel 的独立显卡（Battlemage 架构）也能跑 SGLang 了。文档要标注哪些模型验证过。
- **对你有什么影响**：有 Intel Arc 显卡的用户有了官方部署指南。

### 14. [Doc] [CPU] Cookbook: Updated the component to include model startup commands for CPU-supported models (#53276)
- **代码层面**：删除 Ernie-Image、Ideogram4 等 diffusion cookbook 里手写的 `SGLANG_DIFFUSION_PLATFORM_OVERRIDE=cpu` 命令块，改为组件化自动生成。
- **新手概念课堂**：文档从"手写命令"改成"组件渲染"，减少维护成本和错误。
- **对你有什么影响**：CPU 跑 diffusion 的文档更统一，但具体命令可能略有变化。

### 15. [Perf] Kernels: Use wider SM120 query tiles for long packed self-attention (#53621)
- **代码层面**：`fa4_sm120/flash_fwd.py` 的 `get_fwd_tile_size` 加新分支：当形状 (128,128)、单序列 3072~6400、有一条短 padding 序列、SM 数 188 等条件满足时，根据"尾波"情况在 `(128,64)` 和 `(64,64)` 之间选择。`runtime.py` 加 `is_plain_packed_self_attention` 参数，判断 `cu_seqlens_q is cu_seqlens_k`。
- **新手概念课堂**：packed self-attention 是"多条序列拼成一条"喂给 kernel。tile 越大 K/V 复用越多，但长序列的尾波会浪费 SM。这是启发式调优。
- **对你有什么影响**：SM120（Blackwell）上长序列 self-attention 吞吐提升。

### 16. [Doc] [NPU] docs: update validated image version to b060 on npu (#54019)
- **代码层面**：所有昇腾 NPU 文档里的镜像版本从 `B051` 更新到 `B060`，MemFabric 从 `1.5.0.dev20261119` 更新到 `1.5.0.dev20261127`。
- **新手概念课堂**：镜像版本迭代，包含最新修复。`B<NN>` 是"已验证构建"，不是稳定版。
- **对你有什么影响**：昇腾用户按文档拉新镜像即可。

### 17. [Feat] [NPU] dsa: Support RoPE0 C8 KV cache for GLM-5.3 Flash (#52774)
- **代码层面**：`kv_cache_hook.py` 把 `qk_rope_head_dim` 白名单从 `(64,)` 扩到 `(0, 64)`；RoPE0 + `SGLANG_NPU_USE_MLAPO` 时明确报错。`ascend_backend.py` 的 `_forward_fp8_sparse` 加 RoPE0 分支：packed KV 是 528 维（Q512 + 缺省 RoPE 补位），调用 `kv_quant_sparse_flash_attention`。
- **新手概念课堂**：RoPE0 表示"不存 RoPE 部分"，物理 KV cache 更窄。kernel 自动补缺省 RoPE lane，不浪费显存。C8 指 INT8。
- **对你有什么影响**：昇腾上跑 GLM-5.3 Flash 可以用 INT8 KV cache，显存省一半。

### 18. [Perf] diffusion: Reuse the gate and up projection input in the PixelUMM FP8 decoder (#53783)
- **代码层面**：`fp8.py` 把 `BlockActivationFp8LinearMethod.apply` 拆成 `prepare_input`（量化）和 `apply_prepared`（GEMM）。`nomas_weights.py` 加 `project_pair`：gate 和 up 两个投影共享同一份量化后的输入，只量化一次。
- **新手概念课堂**：SwiGLU 里 `gate_proj(x)` 和 `up_proj(x)` 输入相同，量化两次浪费。复用一次量化结果，省一半量化开销。
- **对你有什么影响**：diffusion 的 FP8 解码器更快。

### 19. [Perf] diffusion: Reuse MiniMax-H3 reference vision features across edit prompts (#53576)
- **代码层面**：`qwen3vl.py` 的 `forward` 加 `image_features` 参数，可跳过视觉编码直接用预计算特征。`encode_ids` 支持传 `image_features`。MiniMax-H3 的 text_encoding stage 加缓存复用。
- **新手概念课堂**：编辑同一张图的不同 prompt 时，视觉特征不变，缓存起来不用每次重算 ViT。
- **对你有什么影响**：MiniMax-H3 图像编辑场景下延迟降低。

### 20. [Fix] mega_moe: Bound ERNIE eager decode by the automatic request cap (#54018)
- **代码层面**：`mega_moe_hook.py` 加常量 `_AUTO_MAX_REQUESTS_PER_WORKER = 4096`；`_requests_per_rank` 改为接收 `max_running_requests` 参数；ERNIE5.5 在 `max_running_requests is None` 时用 `4096 * attn_dp_size` 作为上限，不再直接报错要求用户手动指定。
- **新手概念课堂**：MegaMoE 的 buffer 大小要能装下最坏情况的 token 数。之前 ERNIE 必须手动给 `--max-running-requests`，现在自动按 4096/worker 估算，超了才报错并给出提示。
- **对你有什么影响**：跑 ERNIE5.5 + MegaMoE 不用再手动设 `--max-running-requests`，开箱即用。

---
> 🤖 Generated by [daily-llm-tracker](https://github.com/ball-out-of-tune/daily-llm-tracker)