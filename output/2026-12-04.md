# 🚀 vLLM & SGLang 每日更新 — 2026-12-04

> 自动生成于 2026-12-04 02:30 UTC | AI 解读: ✅ 含代码解读

## vllm
## 💡 今日关键词

- **关键词：ROCm / AMD 生态全面提速**
  - **一句话解释**：今天 20 个 commit 里有 13 个带 `[ROCm]` 标签，从 Docker 镜像、CI、内核优化到模型支持，AMD GPU 支持正在被"成体系"地补齐。
  - **为什么社区在关注**：说明 vLLM 不再只是"能跑在 AMD 上"，而是在做性能对等（gfx950 专用内核、单 wave 启动、packed bf16 dot）。异构计算（NVIDIA + AMD + Intel）已是主流方向。
  - **对新手意味着什么**：如果你会写 Triton/HIP 内核、懂 GPU 架构（wave、LDS、MFMA），AMD 方向的人才缺口正在打开，而且竞争比 CUDA 小。

- **关键词：量化（FP8 / MXFP4 / INT4 / W4A16）**
  - **一句话解释**：把模型权重和 KV cache 用更低精度存储和计算，省显存、提吞吐，代价是精度损失。
  - **为什么社区在关注**：Qwen4 配方直接上"原生 NVFP4 KV cache"，XPU 支持 FP8/W4A16 MoE LoRA，说明量化已从"实验特性"变成"默认部署形态"。
  - **对新手意味着什么**：懂量化格式（per-tensor / block-wise / MX / NVFP4）和量化 kernel 的人，是推理优化的核心岗位。

- **关键词：投机解码（Speculative Decoding）**
  - **一句话解释**：用小模型/额外头先"猜"几个 token，再让大模型一次性验证，从而加速生成。
  - **为什么社区在关注**：今天有"分层 LM head"新特性、Mooncake KV connector 修 spec-decode 的 bug、DSv4.1 DSpark draft 优化——投机解码的工程细节正在被反复打磨。
  - **对新手意味着什么**：这是推理加速里最容易出成果的方向之一，理解 draft/verify、接受率、KV 管理就能上手。

- **关键词：流水线并行（PP）与通信优化**
  - **一句话解释**：把模型按层切到多张卡上串行执行，卡间要传中间张量。
  - **为什么社区在关注**：今天两个 PP 相关 commit——用 copy engine 传 sampled token 避免占用计算 SM、PP microbatch cap 统计更准。说明大规模部署时"通信不占计算资源"是刚需。
  - **对新手意味着什么**：分布式推理的瓶颈往往在通信，懂 NCCL/SDMA/copy engine 的差异是稀缺技能。

- **关键词：CI 工程化 / 构建系统**
  - **一句话解释**：持续集成流水线、Docker 镜像、CMake 构建规则，保证代码"改不坏"。
  - **为什么社区在关注**：今天有 CMake 按编译器声明架构列表、ROCm 镜像升级 torch 2.14、CI 里加 kernel recorder 检查——大项目的"基础设施"本身就是一个技术领域。
  - **对新手意味着什么**：会写 CI、懂 CMake/Docker 的工程师在开源项目里非常抢手，门槛低但价值高。

---

## 🧪 重要知识点 & 动手实验

### 知识点 1：投机解码与分层 LM head（Speculative Decoding）

- **是什么**：投机解码让一个小"草稿模型"先猜若干个 token，大模型一次前向验证全部猜测；分层 LM head 则把词表分成"簇"，先选 top-K 簇再只算这些簇里的 token，减少草稿头的计算量。
- **为什么重要**：这是当前 LLM 推理提速最主流的手段之一。不懂"接受率（acceptance rate）"和"验证"机制，就无法调优 `--speculative-config`，也看不懂为什么草稿头要"近似"。
- **动手试试**：
  ```bash
  # 用 vLLM 自带的小模型 + n-gram 投机解码跑一个最小例子
  pip install vllm
  vllm serve Qwen/Qwen2.5-1.5B-Instruct \
    --speculative-config '{"method": "ngram", "num_speculative_tokens": 4, "prompt_lookup_max": 3}'
  # 另开终端
  curl http://localhost:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{"model": "Qwen/Qwen2.5-1.5B-Instruct", "prompt": "The capital of France is", "max_tokens": 32}'
  ```
  然后对比不加 `--speculative-config` 时的输出吞吐（看 server 日志里的 tokens/s）。
- **预期结果**：日志里会出现 "Speculative decoding" 相关统计，吞吐提升（尤其是重复性文本）；如果接受率低，加速可能不明显——这正好让你理解"草稿质量决定收益"。

### 知识点 2：量化格式与 KV cache 量化（FP8 / NVFP4）

- **是什么**：把权重和 KV cache 从 BF16（16 位）压到 FP8（8 位）甚至 FP4（4 位），显存占用大幅下降；"per-tensor"是整块一个缩放因子，"block-wise"是每 128 个元素一个缩放因子，精度更高。
- **为什么重要**：今天 Qwen4 配方里的"NVFP4 KV cache 比 BF16 小约 3.6 倍"直接决定了单卡能跑多长上下文。不懂量化格式，就调不动 `--kv-cache-dtype`，也看不懂精度问题从哪来。
- **动手试试**：
  ```python
  import torch
  # 模拟 per-tensor 对称 INT8 量化，观察误差
  w = torch.randn(1024, 1024, dtype=torch.bfloat16)
  scale = w.abs().max() / 127
  q = (w / scale).round().clamp(-127, 127).to(torch.int8)
  w_deq = q.to(torch.bfloat16) * scale
  print("max abs err:", (w - w_deq).abs().max().item())
  print("compression:", w.numel() * 2, "->", q.numel(), "bytes")
  ```
  再试 block-wise（每 128 个元素一个 scale），对比误差。
- **预期结果**：per-tensor 误差较大（尤其权重分布不均时），block-wise 误差显著更小——你就理解了为什么现代量化 kernel 都用 block-wise / MX 格式。

### 知识点 3：GPU 内核的 "wave" 与启动配置（Triton `num_warps`）

- **是什么**：AMD GPU 以 64 个线程为一个 "wave"（NVIDIA 叫 warp，32 线程）。Triton 的 `num_warps` 决定每个 program 用几个 wave；今天 commit 20 在 gfx950 上把 per-token-head 写 KV cache 从 4 wave 改成 1 wave 就更快。
- **为什么重要**：kernel 性能调优经常不是改算法，而是改"启动配置"。不懂 wave/occupancy，你写的 Triton kernel 可能慢 3 倍还找不到原因。
- **动手试试**：
  ```python
  import torch, triton, triton.language as tl

  @triton.jit
  def add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
      pid = tl.program_id(0)
      offs = pid * BLOCK + tl.arange(0, BLOCK)
      mask = offs < n
      x = tl.load(x_ptr + offs, mask=mask)
      y = tl.load(y_ptr + offs, mask=mask)
      tl.store(out_ptr + offs, x + y, mask=mask)

  n = 1 << 20
  x = torch.randn(n, device="cuda"); y = torch.randn(n, device="cuda")
  out = torch.empty_like(x)
  for nw in (1, 2, 4, 8):
      grid = lambda meta: (triton.cdiv(n, meta["BLOCK"]),)
      add_kernel[grid](x, y, out, n, BLOCK=1024, num_warps=nw)
      torch.cuda.synchronize()
      # 用 torch profiler 或 timeit 对比不同 num_warps 的耗时
      print(f"num_warps={nw} done, check err: {(out - (x+y)).abs().max().item():.2e}")
  ```
- **预期结果**：功能都正确，但耗时随 `num_warps` 变化；小 BLOCK 时多 wave 反而更慢（启动开销/占用）。这就复现了 commit 20 的优化逻辑。

### 知识点 4：流水线并行（PP）与"通信不占计算资源"

- **是什么**：PP 把模型层切到多卡，卡间传 hidden states。传统用 NCCL（走 SM 计算单元）传，会抢计算的资源；今天 commit 6 把"采样 token 的广播"挪到 copy engine（DMA 引擎），不占 SM。
- **为什么重要**：大模型多卡部署时，通信和计算争抢资源是隐形性能杀手。理解"SM vs copy engine"是分布式推理调优的关键。
- **动手试试**：
  ```bash
  # 单机 2 卡跑 PP（需要至少 2 张 GPU）
  vllm serve Qwen/Qwen2.5-7B-Instruct \
    --pipeline-parallel-size 2 \
    --tensor-parallel-size 1
  # 观察日志里的 PP 相关信息和吞吐
  ```
  进阶：设置环境变量 `VLLM_PP_TRANSPORT`（如果该版本支持）对比默认 NCCL 与 copy engine 路径。
- **预期结果**：PP 能跑起来；若对比不同 transport，会看到非最后 stage 的 SM 占用/吞吐差异——这就是 commit 6 想解决的问题。

### 知识点 5：CI 与构建系统（CMake 按编译器声明架构）

- **是什么**：commit 16 把"哪些 CUDA kernel 编译到哪些 GPU 架构（sm90a/sm100f...）"从散落的 `if` 判断改成一张"按编译器版本声明的架构列表"（如 `SM100_ARCHS 12.8: 10.0a ... 13.0: 10.0f ...`）。
- **为什么重要**：CUDA 13 引入了新的架构后缀（`f` 表示 family-specific），旧代码会编错或编不出来。不懂构建规则，你改 C++/CUDA 扩展时会遇到"为什么我的 kernel 没被编译进去"。
- **动手试试**：
  ```bash
  # 看 vLLM 的 CMake 如何声明架构（无需完整编译）
  git clone --depth 1 https://github.com/vllm-project/vllm.git
  cd vllm
  grep -n "SM100_ARCHS\|SM120_ARCHS\|cuda_archs_for_compiler" CMakeLists.txt | head -20
  # 查看本机 CUDA 版本与支持的架构
  nvcc --version
  nvcc --list-gpu-arch 2>/dev/null || echo "旧版 nvcc 不支持 --list-gpu-arch"
  ```
- **预期结果**：你能看懂 `CMakeLists.txt` 里"架构列表 → 源文件"的映射关系，并知道自己的 `nvcc` 版本对应哪些 arch 后缀（`a` = architecture-specific，`f` = family）。

---

## 🔥 重要更新

1. **#67300 分层 LM head（Hierarchical LM Head）**：投机解码草稿头的新实验特性，先选词表簇再算 token，能显著降低草稿头开销，Gemma4 MTP / NemotronH MTP 已接入——这是投机解码方向的新玩法。
2. **#70919 PP 采样 token 广播改用 copy engine**：把非最后 stage 的通信从 SM 挪到 DMA 引擎，避免和计算抢资源，是 PP 部署的实打实性能改进。
3. **#71737 Qwen4-35B-A3B 配方**：原生 NVFP4 KV cache（比 BF16 小约 3.6 倍）、1M 上下文、内置 MTP，代表"新一代模型 + 量化 + 投机解码"的标准部署形态。
4. **#62530 ROCm 镜像升级 torch 2.14**：基础设施层面的升级，同时因为 torch 2.14 的 amdsmi 问题临时移除了 MI355 的 Python 3.12 smoke 测试——说明 AMD 软件栈仍在快速迭代、偶有坑。

---

## 📋 逐条解读

### 1. [ROCm][CI] Bump the ROCm 10.1 image to torch 2.14 (#62530)
- **代码层面**：改 `docker/Dockerfile.rocm_base` 把 `TORCH_VERSION` 从 2.13 升到 2.14（torchvision/torchaudio 同步升级）；`Dockerfile.rocm` 里把 mamba/causal-conv1d 的构建方式从 `pip install git+...` 改成先 `git fetch` 再本地构建，并用 `sed` 把 `-std=c++17` 改成 `c++20`（因为 torch 2.14 的 ATen 头文件需要 C++20）；`.buildkite/test_areas/misc.yaml` 里临时注释掉 MI355 的 Python 3.12 smoke mirror，并写明原因。
- **新手概念课堂**：Docker 镜像就像"预装好所有依赖的系统盘"。升级 torch 就像给整栋楼换地基——上层所有东西（编译选项、依赖库）都得跟着对齐。`-std=c++17` 是"用 C++17 标准编译"，torch 2.14 的头文件用到了 C++20 特性，所以必须改。
- **对你有什么影响**：用 ROCm 镜像的用户会拿到更新的 torch；但如果你依赖 mamba-ssm 这类扩展，构建方式变了，可能需要重新编译。

### 2. [Recipe] Add Qwen4-35B-A3B (#71737)
- **代码层面**：新增 `recipes/models/Qwen/Qwen4-35B-A3B.yaml`，声明模型元信息（35B 总参 / 3B 激活、1M 上下文、多模态 MoE）、硬件支持矩阵（b300/gb200/h200 已验证，mi350x/mi355x 等）、以及 features 段：tool calling、reasoning parser、MTP 投机解码（含 AMD 上额外的 `draft_lm_head_quantization: fp8` 覆盖）。
- **新手概念课堂**："Recipe"就是一份"部署说明书"——告诉用户用什么镜像、加什么启动参数、在什么硬件上验证过。就像菜谱：食材（模型）、厨具（硬件）、步骤（参数）。
- **对你有什么影响**：想部署 Qwen4 的用户可以直接照抄参数，不用自己摸索 `--speculative-config` 怎么配。

### 3. [XPU][LoRA] Support FP8 and W4A16 MoE LoRA via XpuFusedMoe hooks (#61310)
- **代码层面**：在 `tests/lora/test_fused_moe_lora_kernel.py` 新增大量 XPU 测试，覆盖 fp8 / block_fp8 / int4 三种量化配方、mapped/unmapped experts、fp16/bf16、packed 权重、SILU/SWIGLUOAI 激活；`docs/features/lora.md` 新增 "MoE LoRA on Intel XPU" 章节，说明支持未量化、per-tensor FP8、128-block FP8、对称 INT4 W4A16、MXFP4，但 MXFP8 暂不支持。
- **新手概念课堂**：LoRA 是"给大模型挂一个小外挂"做微调；MoE 是"多个专家网络按路由选择"。两者结合（MoE LoRA）就是给每个专家挂外挂——实现上要在 kernel 里正确地把 LoRA 增量加到被路由到的专家输出上，还要乘上路由权重。
- **对你有什么影响**：Intel GPU 用户现在可以用量化 + LoRA 组合部署，显存更省；但 MXFP8 用户还得等。

### 4. [ROCm][Perf][DSv4.1] Build the SWA decode metadata in one or two launches at any batch size on gfx950 (#71560)
- **代码层面**：改 `vllm/models/deepseek_v41/amd/ops/swa_decode_meta` 相关测试与实现，新增 `counts` 缓冲区参数；测试从"最多 5 个请求"扩展到支持 `MAX_SEQS` 规模，参数化 `(max_reqs, cases)` 覆盖"单 program"和"两次 launch"两种路径。
- **新手概念课堂**：SWA（Sliding Window Attention）是"只看最近 N 个 token"的注意力；decode 阶段要为每个请求构建元数据（哪些 token 属于哪个请求、窗口在哪）。"一次或两次 launch"意思是把原本多次 kernel 启动合并，减少启动开销——就像把多次小快递合并成一次大配送。
- **对你有什么影响**：DeepSeek-V4.1 在 gfx950 上任意 batch size 的 decode 都更快，尤其小 batch 时启动开销占比高。

### 5. [ROCm][Perf][DSv4.1] Use MHCPostOp for the DSpark draft's last post-mix (#71525)
- **代码层面**：`vllm/models/deepseek_v41/amd/dspark.py` 里把 `mhc_post_torch`（PyTorch 参考实现）换成 `self.layers[-1].mhc_post`（走 AITER 优化算子）；测试里新增 `test_mhc_post_rocm_aiter` 验证 ROCm AITER 路径在 draft 的 5 行/请求规模下与参考实现一致。
- **新手概念课堂**：MHC（Multi-Head Compression 类）post-mix 是残差混合操作；"torch 参考实现"慢但正确，"AITER 优化算子"快但要验证数值一致。这是典型的"先用参考实现打通，再换优化 kernel"的开发模式。
- **对你有什么影响**：DSpark 投机解码草稿在 ROCm 上更快，且数值经过测试保证。

### 6. [Perf][PP] Move sampled-token broadcast to copy engines to avoid SM contention on non-last stages (#70919)
- **代码层面**：`vllm/distributed/pp_transport/__init__.py` 扩展为"传输 + 广播"两类后端；`CopyEngineTransport` 新增 `broadcasts` 参数；测试 `test_pp_transport.py` 新增 `BROADCASTS` 定义和验证逻辑（最后 stage 广播 token 给其他 stage，ROCm SDMA 不支持广播则跳过）。
- **新手概念课堂**：SM 是 GPU 的计算单元，copy engine 是专门搬数据的 DMA 引擎。用 NCCL 广播会占用 SM（影响计算），用 copy engine 则"搬数据不占算力"——就像用专门的搬运工而不是让厨师去搬货。
- **对你有什么影响**：PP 部署时非最后 stage 的计算不再被广播干扰，吞吐提升；ROCm 用户暂时没有广播路径（SDMA 不支持）。

### 7. [ROCm][Perf] wvSplitK: packed bf16 dot on gfx950 (#69142)
- **代码层面**：`csrc/rocm/skinny_gemms.cuh` 新增 `on_gfx950()` 检测；把 `DOT2C` 宏的启用条件从 `__HIP__GFX9__ && !__HIP__GFX1X__` 改为 `__HIP__GFX1X__ || __gfx950__`（用 `v_dot2_f32_bf16` VOP3-P 指令，保持 bf16 packed 不展开成 f32）；同时把 `use_mfma` 的条件从 `__HIP__MI3XX__` 收窄到 `__gfx942__`（因为 MI350 用 packed dot 更快，MFMA 路径的 floatx4 累加器在 YTILE 3/4 会 spill）。
- **新手概念课堂**：`v_dot2_f32_bf16` 是一条指令同时做两个 bf16 乘加（packed），比先转 f32 再算快一倍。MFMA 是矩阵指令，适合大矩阵；但对"瘦"矩阵（skinny GEMM）反而不如 packed dot。
- **对你有什么影响**：gfx950（MI350）上的 skinny GEMM 更快；gfx942 行为不变。

### 8. [ROCm][Perf][DSv4] gfx942 sparse MLA decode: one workgroup per 32 heads (#69090)
- **代码层面**：`vllm/v1/attention/ops/rocm_aiter_mla_sparse.py` 里把若干 `_gfx950` 后缀的 kernel 重命名为通用名（`_load_fp8_ds_mla_nope_exact_chunk`、`_sparse_attn_decode_chunked_partial_loaded_tile` 等），因为逻辑现在也用于 gfx942；测试新增 `num_heads` 参数化（3/32/64）覆盖 32-head workgroup。
- **新手概念课堂**：workgroup 是 GPU 上一起调度的一组线程。MLA（Multi-head Latent Attention）是 DeepSeek 的高效注意力；sparse decode 时每个 workgroup 处理 32 个 head 能更好利用硬件。
- **对你有什么影响**：DeepSeek-V4 在 gfx942（MI300）上的稀疏 MLA decode 更快。

### 9. [MM] Support mm_device_do_normalize for InternVL (#71335)
- **代码层面**：`docs/design/mm_processing.md` 表格新增 `internvl` 行；新增 `tests/models/multimodal/generation_ppl_test/test_internvl.py`（用 Qianfan-OCR 测 PPL，对比 `mm_device_do_normalize` 开/关及 cudagraph 组合）；`tests/models/multimodal/processing/test_internvl.py` 补充处理测试。
- **新手概念课堂**：多模态模型要先把图片归一化（减均值除方差）再送进视觉编码器。`mm_device_do_normalize` 表示"在 GPU 上做归一化"，可以和预处理融合、少一次 CPU↔GPU 拷贝。
- **对你有什么影响**：InternVL 系列用户开启该选项后预处理更快；Qianfan-OCR 这类 InternVL 子类也能受益。

### 10. [ROCm][Model] Add Inkling 2 Small support on ROCm (#67685)
- **代码层面**：`.buildkite` 新增 MI355/MI300 的 Inkling2 测试 job；`docs/models/supported_models.md` 新增 note：ROCm 上 `Inkling2ForConditionalGeneration` 需要 CDNA3/CDNA4 且专家必须是 MXFP8（NVFP4 版本仅 CUDA），TP=4 (MI355X) / TP=8 (MI300X)，DSpark 投机解码可用，LoRA / `--enable-return-routed-experts` / Inkling 2 Mini 不支持；新增 `recipes/models/thinkingmachines/Inkling-2-Small-MXFP8.yaml`。
- **新手概念课堂**：不同量化格式（NVFP4 vs MXFP8）对硬件有要求——NVFP4 是 NVIDIA 的 4 位格式，AMD 上跑不了；MXFP8 是 OCP 标准的 8 位格式，两边都支持。这就是"模型支持矩阵"的由来。
- **对你有什么影响**：AMD 用户现在可以部署 Inkling 2 Small（MXFP8 版），但功能有裁剪。

### 11. [ROCm] DSv4.1 mono: merge K2(l) + K1(l+1) at TP4 (#71677)
- **代码层面**：`vllm/models/deepseek_v41/amd/mono_decode.py` 的 `MERGE_WIDTHS` 扩展到 TP4；测试 `test_dsv41_mono_layers.py` 的 `_merged_matches_two_launches` 新增 `tp` 参数，TP4 时额外用两个请求（7+14 行、6+12 行）验证"合并 launch 与两次独立 launch 结果一致"。
- **新手概念课堂**：mono decode 是把多个小 kernel 合并成一个大 kernel 减少启动开销。"K2(l) + K1(l+1)"指相邻层的两个 kernel 合并。TP4 时每卡数据更少，合并窗口宽度也要调整。
- **对你有什么影响**：DeepSeek-V4.1 在 TP4 部署（如 MI300X 8 卡拆两组）时 decode 更快，且数值经过验证。

### 12. [Spec Decode] Hierarchical LM head for drafters (#67300)
- **代码层面**：新增 `vllm/model_executor/layers/hierarchical_lm_head.py`（用 `torch.compile` 融合"选簇 + 打分"避免物化选中 embedding）；`nemotron_h_mtp.py` / `gemma4_mtp.py` 接入；新增 `docs/features/speculative_decoding/hierarchical_lm_head.md`（说明是实验特性、近似选词表会降低接受率、目标模型仍用完整 LM head 验证）；CI 增加对应测试。
- **新手概念课堂**：普通 LM head 要对整个词表（几万到几十万 token）打分，很贵。分层 LM head 先用"簇路由向量"选 top-K 簇，再只算这些簇里的 token——就像查字典先翻到字母区再找词，而不是从第一页翻起。
- **对你有什么影响**：投机解码草稿头更快，但接受率可能略降；这是实验特性，需要显式开启。

### 13. [KV Connector][Bugfix] Mooncake store: 不要把调度中的 spec-decode draft 计入新请求的 save 长度 (#68262)
- **代码层面**：`tests/v1/kv_connector/unit/test_mooncake_store_scheduler.py` 新增 `test_new_request_save_does_not_count_scheduled_drafts`，参数化 prompt_len 44~48；测试里给 request 加 `num_tokens` 字段；修复逻辑是：新请求首次 decode 步时 `num_scheduled_tokens` 包含 spec-decode draft 槽位，但 draft 还不是真实 token、没有 block hash，不能计入"要保存的 KV 长度"。
- **新手概念课堂**：KV connector 把 KV cache 存到外部存储（Mooncake）供复用。保存长度算错会导致存了不存在的 block，或漏存。spec-decode 的 draft token 是"猜测"，验证前不算数。
- **对你有什么影响**：用 Mooncake + 投机解码的用户不再遇到 KV 保存错位/报错。

### 14. [Governance] Add Fangzhou-Ai as committer for AMD GPU / ROCm (#71683)
- **代码层面**：`.github/CODEOWNERS` 里所有 ROCm/Quark/AITER 相关路径加上 `@Fangzhou-Ai`；`docs/governance/committers.md` 新增条目并加入 AMD GPU 区域 owner 列表。
- **新手概念课堂**：CODEOWNERS 是"谁负责审这块代码"的声明文件。加 committer 意味着该成员有写权限、能合并 PR——开源治理的正常流程。
- **对你有什么影响**：提 ROCm 相关 PR 时会被自动 request review 给新 committer，审阅可能更快。

### 15. [ROCm][Misc] 把 indexer gather 的去特化限制在 per-chunk 尺寸 (#71149)
- **代码层面**：`tests/kernels/test_compressor_kv_cache.py` 的 `test_cp_gather_compiles_once_across_chunk_shapes` 去掉 `gfx950_variant` 参数化（固定用 gfx942 kernel，因为它是纯 Triton 也能在 gfx950 跑）；测试循环去掉 `n_blk` 维度，改为固定用完整 `k_cache`，断言从 `len(kernel_cache) == 1` 保留——验证"不同 chunk 形状下只编译一次"。
- **新手概念课堂**：Triton 会按输入形状"特化"编译 kernel；形状变化太多会导致反复编译（编译缓存膨胀、启动变慢）。"去特化"就是让 kernel 对不同尺寸复用同一份编译结果。
- **对你有什么影响**：ROCm 上 KV cache gather 的编译缓存更稳定，减少运行时卡顿。

### 16. [Build] 用 per-compiler 架构列表声明 CUDA kernel 源文件 (#71625)
- **代码层面**：`CMakeLists.txt` 大改——删除散落的 `COOPERATIVE_TOPK_ARCHS` / `MACHETE_ARCHS` 等 `if` 判断，改为集中声明 `SM100_ARCHS` / `SM120_ARCHS` / `SM90_PLUS_ARCHS`，格式是 `编译器版本: 架构列表`（如 `12.8: 10.0a 10.1a 10.3a`、`13.0: 10.0f 10.7f 11.0f`）；Machete 生成逻辑也被重构进新机制。
- **新手概念课堂**：CUDA 13 引入 `f` 后缀（family-specific，如 `10.0f` 覆盖整个 10.x 家族），旧代码只认 `a` 后缀（architecture-specific）。把架构声明集中成表，比散落的 `if` 好维护得多。
- **对你有什么影响**：从源码编译 vLLM 时，kernel 会更准确地编译到目标架构；CUDA 13 用户不再缺 kernel。

### 17. [Core] PP microbatch cap：统计等待请求的已计算 token (#70906)
- **代码层面**：`vllm/v1/core/sched/pp_utils.py` 把自维护的 `WeakKeyDictionary` 缓存替换为复用的 `WaitingPrefillEstimator`（来自 `prefill_utils`）；`num_prefill_tokens(request)` 的语义变为"未计算的 token 数，或（若没算过）未缓存的 token 数，不低于 0"。测试新增两个断言：KV connector load 的 `num_computed_tokens` 先于 prefix cache 生效；已计算 token 优先于更大的 prefix 命中。
- **新手概念课堂**：PP 的 microbatch cap 决定"一次调度多少 token 来切分流水线"。等待中的请求有的已算了一部分（如 KV connector 加载），有的只是 prefix cache 命中——统计口径错了会导致 cap 算大或算小，影响流水线效率。
- **对你有什么影响**：PP + KV connector / prefix caching 组合下调度更准，吞吐更稳。

### 18. [ROCm][MoE] 支持 monolithic MXFP4 专家的 routed-experts capture (#70889)
- **代码层面**：`tests/kernels/moe/test_ocp_mx_moe.py` 的 `test_rocm_mxfp4_moe_oracle` 新增 `ep_size` 参数化（1/2）；ep_size>1 时构造 `expert_map`（rank 0 持有前 `num_experts/ep_size` 个专家），验证 `RoutedExpertsSink` 在专家并行下正确捕获路由。
- **新手概念课堂**："routed-experts capture"是记录每个 token 被路由到哪些专家（用于分析/调试/蒸馏）。EP（专家并行）下每个 rank 只持有部分专家，捕获逻辑要能处理 `expert_map` 里的 -1（不属于本 rank）。
- **对你有什么影响**：AMD 上用 MXFP4 MoE + EP 的用户可以开启 routed-experts 记录，用于分析模型行为。

### 19. [ROCm][CI] 在 AMD Docker Build Metadata 步骤里构建 ci-selector 的 ROCm kernel recorder (#71664)
- **代码层面**：新增 `.buildkite/scripts/hardware_ci/check-rocm-kernel-recorder.sh`——从 ci-infra 仓库下载 `build-rocm.sh` 和 `kernrec_rocm.cpp`，尝试编译 `libkernrec_rocm.so`，失败则报错并提示去 ci-infra 验证 ROCProfiler SDK 版本；`.buildkite/test-amd.yaml` 和 `docker.yaml` 增加调用。
- **新手概念课堂**：kernel recorder 是 CI 用来"记录跑了哪些 GPU kernel"的工具，用于按改动选择测试（ci-selector）。ROCm 升级可能带来新的 ROCProfiler SDK，recorder 编不过就会静默失效——所以在 PR 阶段就提前编译检查。
- **对你有什么影响**：普通用户无感；贡献者提 ROCm 相关 PR 时，如果 ROCm 版本不兼容会提前在 CI 报错，而不是等到夜间任务才发现。

### 20. [ROCm][Perf] 在 gfx950 上用单 wave 启动 per-token-head KV cache 写入 (#70540)
- **代码层面**：`vllm/v1/attention/ops/triton_reshape_and_cache_flash.py` 新增模块级常量 `ONE_WAVE_WRITE`（ROCm 且 `on_gfx950()` 时为 True）；`int4_per_token_head.py` 和 `triton_reshape_and_cache_flash_per_token_head_quant` 里 ROCm/XPU 分支的 `num_warps` 从固定 4 改为 `1 if ONE_WAVE_WRITE else 4`。
- **新手概念课堂**：per-token-head 写入是"每个 (token, head) 一个 program"的细粒度 kernel，每个 program 数据量小。gfx950 上一个 64-lane wave 就够，用 4 个 wave 反而浪费（占用更多资源、启动更慢）——这就是知识点 3 里"启动配置调优"的真实案例。
- **对你有什么影响**：gfx950（MI350）上 KV cache 写入更快，decode 吞吐提升；gfx942/XPU 行为不变。


## sglang
## 💡 今日关键词

- **关键词：PD 分离（Prefill/Decode Disaggregation）**
  - 一句话通俗解释：把"读题"（prefill，处理提示词）和"答题"（decode，逐字生成）交给不同的服务器/GPU 去做，各司其职。
  - 为什么社区在关注：今天有 3 个 commit（#54576、#54845、#53355）都在修 PD 分离的一致性、NIXL 后端支持和路由元数据透传。说明 PD 分离已经从"能跑"进入"生产级打磨"阶段，是当前推理框架最大的性能杠杆之一。
  - 对新手意味着什么：如果你学分布式推理，PD 分离是最值得深入的方向——它涉及 KV 传输、调度同步、多后端适配，是面试高频考点。

- **关键词：调度器重构（Overlap Scheduling / Sampling Barrier）**
  - 一句话通俗解释：让 GPU 算下一步的同时，CPU 处理上一步的结果，把等待时间藏起来。
  - 为什么社区在关注：#54834 和 #54849 一前一后：先引入"采样屏障"，再删掉旧的"延迟采样"机制。这是一次架构级清理，说明 SGLang 正在简化重叠调度的实现复杂度。
  - 对新手意味着什么：理解"异步流水线 + 屏障同步"是性能优化的核心基本功，值得精读这两次提交的 diff。

- **关键词：异构硬件适配（AMD / Intel XPU / Apple MPS / SAIL）**
  - 一句话通俗解释：同一份代码要跑在 NVIDIA、AMD、Intel、Apple、国产芯片上。
  - 为什么社区在关注：今天有 5 个 commit 涉及 AMD（#54954、#54955、#55141）、Intel XPU（#52960、#47017）、Apple MPS（#53984）。异构计算已是既定事实。
  - 对新手意味着什么：如果你只会 CUDA，补一下 ROCm 和 oneAPI 会让你在国产化替代浪潮中更有竞争力。

- **关键词：投机解码（Speculative Decoding / DFLASH / Domino）**
  - 一句话通俗解释：用一个小模型"猜"接下来几个 token，大模型只负责"批改"，猜对了就加速。
  - 为什么社区在关注：#52165 为 DFLASH 增加了 Domino transformer 校正头，还带 Triton kernel 注册。投机解码在往更复杂的草稿模型结构演进。
  - 对新手意味着什么：这是推理加速最活跃的研究方向，适合喜欢算法+工程结合的人。

- **关键词：文档与代码一致性**
  - 一句话通俗解释：文档说的和代码做的必须一样，否则用户会被坑。
  - 为什么社区在关注：今天有 #55162（修 4 处文档错误）、#55185（新增 cookbook）、#55163（修正 Inf 检查的语义）。说明项目进入成熟期，开始重视"可信度"。
  - 对新手意味着什么：写文档、修文档是参与开源最好的入门方式，门槛低但价值高。

---

## 🧪 重要知识点 & 动手实验

### 知识点 1：PD 分离中的"房间释放"同步（分布式一致性）

- **是什么**：在 PD 分离里，每个请求占用一个"房间"（bootstrap_room）来传 KV 数据。prefill 端要等所有并行 rank（TP/CP）都确认房间释放了，才能让下一个请求复用。
- **为什么重要**：如果各 rank 各自为政，decode 端可能提前收到"成功"信号并复用房间，导致 KV 数据错乱、输出乱码。这是分布式系统里典型的"全局状态一致性"问题。
- **动手试试**：
  ```bash
  # 查看 commit 11 的核心改动
  cd sglang
  git show a5105b62 -- python/sglang/srt/disaggregation/prefill.py
  ```
  然后阅读 `admit_room_waiters` 函数，观察它如何用 `all_reduce_attn_tp_cp` 把每个 rank 的"是否释放"状态做一次归约（相当于"大家举手表决，全票通过才放行"）。
- **预期结果**：你能看到 `released = all_reduce_attn_tp_cp([int(not deferred.awaits_release(...)) ...])` 这一行——所有 rank 的布尔值被聚合成一个列表，只有全为真才继续。这就是"一次 reduce 代替各自判断"的模式。

### 知识点 2：在线 FP8 量化（量化）

- **是什么**：模型权重本来是 BF16（16 位浮点），加载时直接量化成 FP8（8 位浮点），省一半显存。
- **为什么重要**：不量化的话，加载时显存峰值是 BF16 全量，可能 OOM。在线量化让"加载即量化"，峰值减半。
- **动手试试**：
  ```bash
  # 查看 commit 6 的新文件
  git show 78a07084 -- python/sglang/srt/hardware_backend/xpu/quantization/fp8_online_moe.py
  ```
  重点看 `_install_online_loader`：它把 `w13`/`w2` 先放到 meta device（不占显存），等权重加载完一个 rank 的副本后立刻量化。
- **预期结果**：你能理解"meta device 占位 → 加载 → 量化 → 释放"的流水线。在 Intel XPU 上用 `--quantization fp8` 跑一个 BF16 checkpoint，用 `nvidia-smi`（或 XPU 对应工具）观察显存峰值明显低于不量化的版本。

### 知识点 3：异步 Inf 检查与 -inf 掩码（采样正确性）

- **是什么**：采样前要检查 logits 里有没有 Inf（数值溢出）。但 `-inf` 是合法的——它表示"这个 token 被掩码了，不许选"。
- **为什么重要**：如果检查把 `-inf` 也当错误，那所有用了 mask 的请求（比如语法约束、padding 词表尾部）都会误报崩溃。
- **动手试试**：
  ```python
  import torch
  x = torch.tensor([1.0, float('-inf'), 3.0])
  print(torch.any(torch.isinf(x)))      # True —— 旧逻辑会报错
  print(torch.any(torch.isposinf(x)))   # False —— 新逻辑正确放行
  ```
- **预期结果**：输出 `True` 和 `False`。你就明白了 commit #55163 为什么把 `torch.isinf` 换成 `torch.isposinf`——只抓 `+inf`，放过 `-inf`。

### 知识点 4：Triton Kernel 注册机制（性能优化）

- **是什么**：SGLang 有一个 kernel 注册表，把"算子名 → 实现文件/函数"登记起来，运行时按后端（CUDA/ROCm/XPU）选择。
- **为什么重要**：这样同一套上层代码可以自动适配不同硬件，新增 kernel 只需注册，不用改调用方。
- **动手试试**：
  ```bash
  # 查看 commit 10 的注册代码
  git show 2e73dbc5 -- python/sglang/kernels/ops/speculative/__init__.py
  ```
  观察 `register_kernel(KernelSpec(op=..., backend=KernelBackend.TRITON, target=..., capabilities=CUDA_ONLY))` 的写法。
- **预期结果**：你能看出 `corrector_history_attention` 等三个算子被登记为"仅 CUDA 可用"的 Triton 实现。试着在自己的项目里模仿这个模式，写一个最小注册表 + 分发函数。

### 知识点 5：HIP 检测与懒初始化（跨平台陷阱）

- **是什么**：判断"是不是国产 SAIL 芯片"时，代码要看 GPU 名字里有没有 "ZW"。但在 HIP（AMD）环境下，`torch.cuda.get_device_name()` 会顺手初始化 GPU 0。
- **为什么重要**：任何 import 这个模块的进程都会被动初始化 GPU，浪费显存、拖慢启动，甚至在某些环境里直接报错。
- **动手试试**：
  ```bash
  # 查看 commit 15 的修复
  git show 74a0c90a -- python/sglang/srt/platforms/sail.py
  ```
  关键改动：先判断 `torch.version.hip is None`，是 HIP 就直接返回 False，根本不去查设备名。
- **预期结果**：你能理解"懒初始化"原则——能不问硬件就不问。写个小脚本 mock `torch.cuda.get_device_name`，验证 HIP 分支下它不会被调用（commit 里的单测就是这么做的）。

---

## 🔥 重要更新

1. **#54849 + #54834：删除延迟采样，改为采样屏障** —— 调度器架构级重构，简化了重叠调度的复杂度，影响所有开启 overlap scheduling 的用户。值得关注是因为这是"减法式优化"，说明旧设计有根本性缺陷。
2. **#54576 + #54845：PD 分离的一致性修复 + NIXL 支持** —— 修复了多 rank 房间释放的竞态，并把 `prefill_complete` 解码分配扩展到 NIXL 后端。PD 分离生产可用性大幅提升。
3. **#52165：DFLASH 支持 Domino transformer 校正头** —— 投机解码新增一种更复杂的草稿模型结构，附带 3 个新 Triton kernel。对追求极致吞吐的用户是重大利好。
4. **#55163：-inf 掩码不再误报** —— 一个隐蔽但影响面广的 bug：所有使用 mask 的采样请求都可能被误判为数值溢出。修复后稳定性提升。

---

## 📋 逐条解读

### 1. [Perf] diffusion: Optimize Pi0.5 action attention on SM120 (#55092)
- **代码层面**：改的是 `pi05_core.py`。在 `forward` 里新增了一段探测逻辑：如果满足条件（有 attention mask、GQA、CUDA、bf16），就用 `torch.backends.cuda.SDPAParams` 探测 cuDNN/efficient/flash 三种 SDPA 后端能否处理这个 mask，能的话把 `native_masked_gqa=True` 传给 `LocalAttention`，走原生融合 kernel。
- **新手概念课堂**：就像你搬家具，以前是"先拆开一件件搬"（手动处理 mask），现在是"看看有没有直达电梯"（原生 SDPA 后端），有就整件搬过去。GQA（分组查询注意力）是多个 query 头共享一组 KV 头，省显存。
- **对你有什么影响**：如果你在 SM120（Blackwell 消费级/工作站卡）上跑 Pi0.5 这类视觉-语言-动作模型，动作注意力的推理会更快。普通文本用户无感。

### 2. [Doc] cookbook: Add Qwen4-35B-A3B cookbook (#55185)
- **代码层面**：新增 `docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx`（548 行），覆盖 NVIDIA/AMD/PPU 的 BF16/FP8/NVFP4 部署，以及 MTP/DFlash2 投机解码策略。同时把旧文档的 `tag: NEW` 移除。
- **新手概念课堂**：Cookbook 就是"菜谱"——告诉你什么硬件、什么精度、什么参数组合能跑起来。NVFP4 是 NVIDIA 的 4 位浮点格式，专为 Blackwell 设计。
- **对你有什么影响**：想部署 Qwen4-35B-A3B 的话，直接照抄文档里的命令即可，不用自己摸索参数。

### 3. [Fix] tests: Initialize device capability in the inkling2 anchored attention fixture (#55109)
- **代码层面**：在测试 fixture 的 `_setup` 里加了一行 `backend.device_capability = torch.cuda.get_device_capability()`。之前测试手动构造 backend 对象时漏了这个属性，导致后续代码访问时 AttributeError。
- **新手概念课堂**：device capability 就是 GPU 的"型号编号"（比如 SM90 = H100，SM120 = Blackwell）。很多 kernel 会根据它选择不同实现。
- **对你有什么影响**：只影响 CI 测试稳定性，普通用户无感。但提醒你：手动 mock 对象时，别忘了它依赖的所有属性。

### 4. [Chore] ci: Restore the runtime Docker image release workflow (#55152)
- **代码层面**：给 `_docker-build-and-publish.yml` 增加 `docker_target` 输入参数（默认原来是硬编码 `framework_final`），新增 `release-docker-runtime.yml` 工作流，专门发布 `-runtime` 后缀的精简镜像（约小 50%）。
- **新手概念课堂**：Dockerfile 可以分多个阶段（stage），`framework_final` 是带编译工具链的完整版，`runtime` 是只留运行时的精简版。就像"厨房"和"餐盘"——做饭需要厨房，上菜只需要盘子。
- **对你有什么影响**：以后可以拉 `lmsysorg/sglang:vX-runtime` 镜像，体积更小、启动更快，适合生产部署。

### 5. [Feat] [Intel] kernel: Add Conv1D kernel for CPU (#47017)
- **代码层面**：新增 `conv1d.cpp`（248 行），实现 CPU 版 Conv1D：先用 `im2col` 把卷积转成矩阵乘，再调 GEMM，最后 epilogue 加 bias 并转回目标类型。用 `at::parallel_for` 多线程并行。
- **新手概念课堂**：im2col 是"把卷积变成矩阵乘法"的经典技巧——卷积核在输入上滑动，等价于把输入按窗口展开成矩阵再乘。这样就能复用高度优化的 GEMM 库。
- **对你有什么影响**：在 Intel CPU 上跑含 Conv1D 的模型（音频、时序模型）会更快，不再依赖 GPU。

### 6. [Feat] [XPU] fp8: Quantize online FP8 MoE experts while loading (#52960)
- **代码层面**：新增 `fp8_online_moe.py`，定义 `XPUOnlineFp8MoEMethod`。核心是 `_install_online_loader`：把 MoE 的 `w13`/`w2` 先放到 meta device，包装原 loader，每个 rank 加载完立刻调 `scaled_fp8_quant` 量化。
- **新手概念课堂**：meta device 是 PyTorch 的"占位符设备"——只记录形状不占内存。就像装修前先画图纸占位，材料到了再填进去。
- **对你有什么影响**：Intel XPU 上用 `--quantization fp8` 加载 BF16 checkpoint 时，显存峰值减半，不容易 OOM。

### 7. [Fix] [Apple] diffusion/mps: Report real MPS current memory usage (#53984)
- **代码层面**：`mps.py` 里 `get_current_memory_usage` 从 `return 0.0` 改成 `return float(torch.mps.driver_allocated_memory())`。
- **新手概念课堂**：MPS 是 Apple Silicon 的 GPU 后端。之前返回 0 等于"假装没占内存"，监控面板上永远是 0。
- **对你有什么影响**：Mac 上跑 diffusion 模型时，显存监控终于准了，能据此调 batch size。

### 8. [Chore] [XPU] kernel: Bump sglang-kernel-xpu to 0.7.0 and stabilize Mamba radix cache test (#54927)
- **代码层面**：`pyproject_xpu.toml` 里 kernel 版本 0.6.0 → 0.7.0。测试从"合成 token ID 序列"改成"自然语言 prompt"，因为合成序列高熵，冷热两次运行的 bf16 微小差异可能翻转 argmax。
- **新手概念课堂**：bf16 只有 7 位尾数，1-ULP 的差异就可能导致不同的贪心选择。自然语言 prompt 分布更"平缓"，不容易被微小扰动翻转。
- **对你有什么影响**：XPU 用户获得新 kernel；测试更稳定意味着 CI 更少误报。

### 9. [Chore] [AMD] monokernels: Pin sgl-amd-mono at b444319c (#55141)
- **代码层面**：`pyproject_other.toml` 里把 `sgl-amd-mono` 的 git commit 从 `48b650e` 更新到 `b444319`。
- **新手概念课堂**：monokernel 是"把多个算子融合成一个大 kernel"的优化，减少 kernel 启动开销。AMD gfx950（MI350 系列）专用。
- **对你有什么影响**：AMD 用户开 `--enable-amd-monokernel` 时用到更新版本，可能有性能/正确性修复。

### 10. [Feat] dflash: Support Domino transformer corrector heads (#52165)
- **代码层面**：新增 `domino_corrector.py`（310+ 行），注册 3 个 Triton kernel（`corrector_history_attention`、`corrector_context_attention`、`corrector_draw`），全部 CUDA-only。文档新增 Domino transformer corrector 章节。
- **新手概念课堂**：投机解码里"草稿模型"负责猜，"校正头"负责根据目标模型的隐状态调整猜测。Domino 是一种用 transformer 做校正的结构，比 GRU 更强但更贵。
- **对你有什么影响**：如果你的 DFLASH 草稿模型是 `DFlash2DominoDraftModel` 架构，现在能跑起来了，且支持采样（不只是贪心）和块验证。

### 11. [Fix] disaggregation: Agree on prefill_complete room release across attention TP and CP ranks (#54576)
- **代码层面**：`prefill.py` 的 `admit_room_waiters` 从"每个 rank 自己判断房间是否释放"改成用 `all_reduce_attn_tp_cp` 把所有 rank 的判断聚合成一次全局决议。
- **新手概念课堂**：就像会议室预订——以前每个部门自己看"会议室空了吗"，可能有人看到空就进去，其实别人刚走还没打扫完。现在改成"前台统一确认所有人都走了才放行"。
- **对你有什么影响**：PD 分离 + TP/CP 并行时，不再出现"房间被提前复用导致 KV 错乱"的偶发 bug。

### 12. [Feat] pd: Support prefill_complete decode allocation on NIXL (#54845)
- **代码层面**：`pd_disaggregation_hook.py` 放开 NIXL 后端（但要求 `pp_size == 1`）；`nixl/conn.py` 调整清理顺序——先清 transfer_infos 等，最后才 `_pop_staging_outstanding`（因为这一步会释放 Success 信号，触发复用）。
- **新手概念课堂**：NIXL 是 NVIDIA 的推理传输库，Mooncake 是另一套。清理顺序很重要——先拆"数据"再放"信号"，否则别人可能拿到信号却读到半清理的数据。
- **对你有什么影响**：用 NIXL 后端也能享受 `prefill_complete` 的 decode 端预分配优化了。

### 13. [Fix] sgl-router: Preserve routed experts in non-streaming PD /generate (#53355)
- **代码层面**：Rust 路由器新增 `pd_metadata.rs` 模块，`merge_prefill_metadata` 替代 `merge_input_logprobs`。非流式 PD 请求现在会把 prefill 的 `routed_experts` 和 decode 的合并后返回。
- **新手概念课堂**：routed experts 是 MoE 模型"这个 token 被哪些专家处理了"的记录，用于可解释性和调试。PD 分离时 prefill 和 decode 各算一部分，需要拼起来。
- **对你有什么影响**：开 `return_routed_experts: true` 且走 PD 分离时，不再丢失 prefill 段的专家信息。

### 14. [Refactor] scheduler: Remove delayed sampling (#54849)
- **代码层面**：删除 `launch_batch_sample_if_needed` 调用和 `batch_result` 的跨轮传递。文档里 "delayed sampling batch" 改为 "step's sampling batch"。
- **新手概念课堂**：延迟采样是"这一步先不算采样，等下一步 forward 时再算上一步的采样"。但和新的"采样屏障"机制冲突，所以整个删掉，统一用屏障。
- **对你有什么影响**：调度器代码更简单，长期看减少 bug；短期可能有细微性能变化（通常更好）。

### 15. [Fix] [AMD] platform: Avoid initializing HIP during SAIL detection (#54954)
- **代码层面**：三处 `is_sail` 判断（`jit/utils/common.py`、`platforms/sail.py`、`utils/device.py`）都加了前置条件 `torch.version.hip is None`，避免在 HIP 环境下调用 `get_device_name` 触发 GPU 初始化。
- **新手概念课堂**：HIP 是 AMD 的 CUDA 兼容层。`torch.cuda.get_device_name()` 在 HIP 下会真的去初始化 GPU 0——哪怕你只是想问个名字。
- **对你有什么影响**：AMD 用户 import 相关模块时不再莫名初始化 GPU，启动更快、显存更干净。

### 16. [Perf] [AMD] model-runner: Skip the default Kimi K3.1 cuBLASLt sweep on ROCm (#54955)
- **代码层面**：`maybe_warmup_bf16_gemms` 里加 `not current_platform.is_rocm()` 判断。ROCm 没有 cuBLASLt，跑这个 sweep 纯属浪费时间（K3.1 上约 13 秒启动延迟）。
- **新手概念课堂**：cuBLASLt 是 NVIDIA 的 GEMM 库，启动时预热各种尺寸的矩阵乘避免首次加载卡顿。ROCm 用的是 hipBLASLt，机制不同。
- **对你有什么影响**：AMD 上跑 Kimi K3.1 启动快 13 秒。想手动开 sweep 仍可用环境变量。

### 17. [Refactor] scheduler: Sample non-speculative overlap steps behind the sampling barrier (#54834)
- **代码层面**：引入"采样屏障"概念。`custom_logit_processor_needs_sync` 改用 `has_first_row_only_processor` 判断；`scheduler.py` 里把 sampling barrier 传给 worker。这是 #54849 删除延迟采样的前置重构。
- **新手概念课堂**：屏障（barrier）就像接力赛的交接区——所有跑者必须到齐才能交棒。采样屏障确保采样前所有 CPU 侧的结果处理都完成。
- **对你有什么影响**：重叠调度下采样正确性更有保障，尤其是用了自定义 logit processor 的场景。

### 18. [Fix] sampling: Let -inf-masked logits pass the async Inf probe (#55163)
- **代码层面**：`async_probe.py` 的 `maybe_detect_inf` 从 `torch.isinf` 改为 `torch.isposinf`，报错信息从 "Inf detected!" 改为 "+Inf detected!"。
- **新手概念课堂**：`-inf` 在采样里是"禁止选这个 token"的合法标记（比如 padding 词表尾部、语法约束）。把它当错误会导致合法请求崩溃。
- **对你有什么影响**：开了 `SGLANG_ENABLE_ASYNC_ASSERT` 且用了 mask 的请求不再误报崩溃。

### 19. [Doc] docs: Fix four more statements that do not match the code (#55162)
- **代码层面**：修了 4 处文档：deterministic_inference 补充 aiter 后端说明；hicache_design 修正 ratio 默认值描述（0.2 的细节）；server_arguments 补充 GLM-5.3-Flash 的 mamba 策略默认值；production_metrics 修正示例数字（48→49 请求，24 流式）；`hicache_hook.py` 同步更新 docstring。
- **新手概念课堂**：文档漂移（doc drift）是开源项目的慢性病——代码改了文档没改，用户照着文档配参数就踩坑。
- **对你有什么影响**：配置 HiCache、mamba 策略时文档更可信了。

### 20. [Fix] tests: Stop patching the removed shard-size check in test_storage_inventory (#55117)
- **代码层面**：删掉测试里对 `page_interleave_shard_size` 的 `patch.object`，因为代码里这个检查已经被移除了。测试直接调 `attachment.attach("dynamic", "{}")`。
- **新手概念课堂**：测试里 patch 一个已经不存在的函数，会静默失效或报错。这是"测试腐化"的典型——代码重构后测试没跟上。
- **对你有什么影响**：只影响 CI。但提醒你：重构删代码时，记得同步清理测试里的 patch。

---
> 🤖 Generated by [daily-llm-tracker](https://github.com/ball-out-of-tune/daily-llm-tracker)