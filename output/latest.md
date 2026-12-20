# 🚀 vLLM & SGLang 每日更新 — 2026-12-20

> 自动生成于 2026-12-20 07:03 UTC | AI 解读: ✅ 含代码解读

## vllm
## 💡 今日关键词

- **MoE + LoRA 修复**
  - **关键词**：MoE（混合专家）模型也能挂 LoRA 微调了，且修了量化专家（mxfp4/WNA16）上的兼容 bug。
  - **为什么社区在关注**：MoE 是当下大模型主流架构（DeepSeek、Qwen4、INTELLECT-4 都是），但 MoE 的 LoRA 支持一直是最难啃的骨头。这次修复说明 vLLM 正在把"大模型微调"能力补齐到 MoE 上。
  - **对新手意味着什么**：如果你在学微调，MoE+LoRA 是未来两年的刚需技能，现在跟着 vLLM 的测试用例学，能少踩很多坑。

- **多模态 GPU 侧归一化（mm_device_do_normalize）**
  - **关键词**：把图像预处理里的"归一化"从 CPU 搬到 GPU，省掉一次数据拷贝。
  - **为什么社区在关注**：MiniCPM-V、BLIP-2 等模型接连接入，说明这是多模态推理的通用性能优化，大家都在抢着做。
  - **对新手意味着什么**：多模态推理的瓶颈常在预处理而非模型本身，懂这个能让你在部署时少被"GPU 空转"坑到。

- **Context Parallel（上下文并行）与 PCP/DCP**
  - **关键词**：把超长上下文（百万 token）拆到多张卡上算，PCP 切序列、DCP 切 KV。
  - **为什么社区在关注**：今天有 3 个相关 commit（SparseMLA 修复、Kimi-VL 测试、架构设计文档），说明长上下文推理是热点。
  - **对新手意味着什么**：分布式推理是 vLLM 的核心竞争力，PCP/DCP 是理解"为什么长上下文能跑起来"的钥匙。

- **NVFP4 / 量化权重加载**
  - **关键词**：4 位浮点（NVFP4）量化，权重加载时要做"重排"（reorder）才能被 kernel 正确读取。
  - **为什么社区在关注**：Blackwell/RTX 50 系列 GPU 原生支持 NVFP4，量化是省显存的核心手段。
  - **对新手意味着什么**：量化不是"一 quant 了之"，加载顺序、scale 格式都可能出错——今天这个 bug 就是典型教训。

- **ROCm / AMD 生态持续补齐**
  - **关键词**：AMD GPU 上的 ABI 迁移、Ulysses attention 等。
  - **为什么社区在关注**：vLLM 在认真做异构计算，AMD 不再是"能跑就行"。
  - **对新手意味着什么**：如果你只有 AMD 卡，现在正是入局好时机，社区在补的坑就是你的机会。

---

## 🧪 重要知识点 & 动手实验

- **知识点 1：MoE + LoRA 推理的"挂载点"**
  - **是什么**：MoE 模型有多个"专家"（expert）子网络，LoRA 是给权重加的小补丁。要让 LoRA 生效，必须在每个专家的 W1/W2/W3 矩阵乘法前后插入 LoRA 的计算。
  - **为什么重要**：如果挂错位置，LoRA 权重不生效或者报错；如果专家是量化格式（mxfp4），LoRA 的浮点补丁和量化权重混合会出数值问题。不懂这个，微调出来的模型可能"看起来加载了但没生效"。
  - **动手试试**：跑一下 vLLM 的 MoE LoRA 测试，观察 LoRA 是否真的改变了输出：
    ```bash
    git clone https://github.com/vllm-project/vllm.git
    cd vllm
    pytest tests/lora/test_moe_lora.py -v -k "triton" 2>&1 | tail -30
    ```
    如果环境没有 GPU，可以先读 `vllm/model_executor/layers/fused_moe/experts/triton_moe.py` 里新增的 `apply_w13_lora` / `apply_w2_lora` 调用：
    ```python
    # 关键片段：LoRA 必须在 activation 之前（W13）和之后（W2）分别插入
    lora_context = self._lora_context
    if lora_context is not None:
        lora_meta = self.apply_w13_lora(...)
    self.activation(...)
    if lora_context is not None:
        self.apply_w2_lora(...)
    ```
  - **预期结果**：测试通过，且你能说清楚"W13 LoRA 在激活函数前、W2 LoRA 在激活函数后"这个顺序。顺序错了数值就会偏。

- **知识点 2：量化权重的"加载时重排"（reorder_w13）**
  - **是什么**：NVFP4 量化把权重压成 4 位，但 kernel 读取时要求权重的"上半/下半"（up/gate）按特定顺序排列。checkpoint 里存的是原始顺序，加载时必须重排一次。
  - **为什么重要**：如果不重排，kernel 读到的数据顺序错了，模型输出会完全乱掉——而且不报错，非常隐蔽。今天 commit 9 就是修这个：之前只在某些条件下重排，导致直接 reload 时出错。
  - **动手试试**：看 commit 9 的测试改动，自己写一个小脚本验证"重排前后权重顺序不同"：
    ```python
    import torch
    # 模拟 W13 权重：形状 (2*intermediate, hidden)
    w13 = torch.arange(12).reshape(4, 3)  # 4 行 = 2 组 × 2 行
    # up/gate 交错顺序 vs 分组顺序
    interleaved = w13.view(2, 2, 3).transpose(0, 1).reshape(4, 3)
    print("原始:\n", w13)
    print("重排后:\n", interleaved)
    ```
    再读 `vllm/model_executor/layers/fused_moe/oracle/nvfp4.py` 中 `convert_to_nvfp4_moe_kernel_format` 的 `reorder_w13=True` 那行注释。
  - **预期结果**：你能看到重排只是改变了行的排列，但数值集合不变；理解"为什么 kernel 需要这个顺序"（因为一次读 up 和 gate 两个半区）。

- **知识点 3：多模态预处理搬到 GPU（mm_device_do_normalize）**
  - **是什么**：图像进模型前要做归一化（减均值除方差）。传统做法在 CPU 上做完再拷到 GPU；新做法直接把归一化融合进 GPU 上的预处理 kernel。
  - **为什么重要**：CPU→GPU 拷贝是推理流水线的隐形瓶颈，尤其小 batch 时。搬过去能省一次同步和拷贝，端到端延迟可降 10-20%。
  - **动手试试**：用 BLIP-2 或 MiniCPM-V 跑一次对比（需要 GPU）：
    ```bash
    # 开启 GPU 侧归一化
    vllm serve Salesforce/blip2-opt-2.7b \
        --mm-device-do-normalize true \
        --max-model-len 2048 &
    # 对比关闭时
    vllm serve Salesforce/blip2-opt-2.7b \
        --mm-device-do-normalize false &
    ```
    然后对同一张图发请求，对比 `usage` 和延迟。如果没 GPU，读 `vllm/model_executor/models/blip2.py` 里新增的 `supports_mm_device_do_normalize = True` 和 `build_mm_input_norm` 调用。
  - **预期结果**：开启后延迟略降、输出 PPL（困惑度）与关闭时一致（commit 17 的测试就是验证 PPL 一致）。

- **知识点 4：KV Offload 的"计数去重"（store_threshold）**
  - **是什么**：CPU 卸载 KV cache 时有个"存了 N 次才真正落盘"的阈值机制。今天 commit 2 修的是：`reset_cache` 后计数不能丢，但同一个请求重复提交不能重复计数。
  - **为什么重要**：如果计数丢了，热 key 永远达不到阈值，缓存命中率暴跌；如果重复计数，冷 key 被误存，浪费 CPU 内存。这是缓存系统的经典"幂等性"问题。
  - **动手试试**：跑 commit 2 新增的测试，理解"reset 后计数保留但同请求不重复计数"：
    ```bash
    pytest tests/v1/kv_offload/cpu/test_manager.py \
        -k "reset_cache_preserves" -v
    ```
    再读测试里 `manager.counts == {key: 1}` 这几行断言，自己画个状态机：第一次 prepare → count=1 → reset → count 仍=1 → 同请求再 prepare → count 仍=1（跳过）→ 新请求 prepare → count=2（触发存储）。
  - **预期结果**：测试通过，你能用文字描述"去重靠的是 request_id + key 的组合"。

- **知识点 5：CUDA Graph 捕获多模态 ViT 编码器**
  - **是什么**：CUDA Graph 把一串 GPU kernel 录制成"剧本"，下次直接重放，省掉 launch 开销。今天 commit 7 给 Intern-S1 的视觉编码器（ViT）加上了这个能力。
  - **为什么重要**：ViT 编码器在视频/多图场景下被反复调用，launch 开销累积很大。图捕获能显著降延迟，但要求输入形状固定——所以 vLLM 用"token budget"（256/512/768/1024）来分桶。
  - **动手试试**：读 commit 7 测试里的断言，理解分桶逻辑：
    ```python
    # 测试里验证的：每个 tile/frame 是 256 token，budget 是整 tile 倍数
    assert manager.path_token_budgets == {"default": [256, 512, 768, 1024]}
    ```
    再跑：
    ```bash
    pytest tests/models/multimodal/generation/test_vit_cudagraph.py \
        -k "interns1" -v
    ```
  - **预期结果**：测试通过，你能解释"为什么 budget 必须是 256 的倍数"（因为 tile 粒度固定，图捕获要求形状对齐）。

---

## 🔥 重要更新

- **commit 1（MoE LoRA 修复）**：让 mxfp4/WNA16 量化专家上的 LoRA 真正生效，MoE 微调从此可用，影响所有用 LoRA 微调 MoE 模型的用户。
- **commit 9（NVFP4 权重加载重排）**：修复了一个"不报错但输出全乱"的隐蔽 bug，所有 NVFP4 MoE 模型直接 reload 的可靠性大幅提升。
- **commit 12（DeepStack 安全清空）**：安全修复，防止跨 batch 的 scratch 内存残留导致数据泄露，生产环境必关注。
- **commit 7（Intern-S1 ViT CUDA Graph）**：多模态推理的延迟优化，视频/多图场景下收益明显。

---

## 📋 逐条解读

### 1. [Bugfix][LoRA] Fix MoE LoRA on mxfp4 triton and WNA16 triton experts
- **代码层面**：改 `triton_moe.py`，在 `apply` 里新增 `apply_w13_lora`（激活函数前）和 `apply_w2_lora`（激活函数后）两处调用；同时在 `aiter_mxfp8_moe.py` 和 `mxfp8_native_moe.py` 里加 `supports_lora() -> False`，明确这两个后端不支持 LoRA，避免误用。
- **新手概念课堂**：把 MoE 想成"一排专家门诊"，LoRA 是"给每个专家贴的小抄"。W13 是"进门第一步的计算"，W2 是"出门最后一步"，小抄必须贴在正确的位置才管用。`supports_lora()` 相当于门口挂牌"本门诊不支持小抄"。
- **对你有什么影响**：如果你用 LoRA 微调了 MoE 模型（如 DeepSeek、Qwen MoE），之前在某些量化后端上可能"加载了但没效果"，现在修好了。

### 2. [Bugfix][KV Offload] Preserve per-request counted_keys across CPUOffloadingManager.reset_cache
- **代码层面**：改 `CPUOffloadingManager`，让 `reset_cache()` 不再清空每个请求的 `counted_keys` 统计；同时保证同一个 in-flight 请求跨 reset 不会重复计数（测试里验证 `counts == {key: 1}`）。
- **新手概念课堂**：像"超市积分"——reset 是"换班"，但顾客的积分不能清零；同一顾客不能因为换班就重复攒分。用 `request_id + key` 做去重键。
- **对你有什么影响**：用 KV 卸载 + 阈值缓存的场景，缓存命中率更稳定，不会因为 reset 导致热 key 永远不落盘。

### 3. [Bugfix][Mistral] Avoid mutating or dumping messages tool_calls in Mistral serving
- **代码层面**：改 Mistral tool parser 的 `adjust_request` 和相关消息处理逻辑，不再原地修改 `messages` 里的 `tool_calls.function.arguments`（之前会把它从字符串改成 dict，触发 Pydantic 序列化警告并可能污染请求）。
- **新手概念课堂**：输入数据像"借来的书"，不能在上面涂改——要改就复印一份改。原地修改会污染调用方持有的对象，还可能让 Pydantic 校验报"类型不对"。
- **对你有什么影响**：用 Mistral 模型 + tool calling 时，日志里不再刷 Pydantic 警告，请求对象也不会被意外篡改。

### 4. [MM] Support mm_device_do_normalize for MiniCPM-V 4.6, 4.7 and MiniCPM-OCR
- **代码层面**：在三个 MiniCPM 模型类上加 `supports_mm_device_do_normalize = True`，并把 `tgt_sizes`/`video_tgt_sizes` 字段标记为 `keep_on_cpu=True`（视觉塔需要 CPU 侧元数据）；新增 PPL 测试覆盖开关两种状态。
- **新手概念课堂**：归一化是"给图像调白平衡"，CPU 做要拷贝一次，GPU 做省一次拷贝。`keep_on_cpu` 是"有些小纸条（尺寸信息）必须留在 CPU 手边，GPU 用的时候再拿"。
- **对你有什么影响**：部署 MiniCPM-V/OCR 时开 `--mm-device-do-normalize` 更快，且 PPL 与关闭时一致（数值不退化）。

### 5. [Recipe] Add RTX 5090 / RTX Pro 6000 and default DGX Spark to NVFP4 for Muse-Glimmer-1.5-30B
- **代码层面**：改 `Muse-Glimmer-1.5-30B.yaml` 配方文件，新增 `rtx_pro_6000`/`rtx_5090` 硬件支持、`default_variant` 映射、`--max-model-len auto`，并给 RTX 5090 单独覆盖 `--max-num-seqs`（因为硬件并发上限是 8）。
- **新手概念课堂**：配方文件像"菜谱"，告诉用户"这道菜（模型）在什么灶台（GPU）上怎么炒"。`hardware_overrides` 是"不同灶台火候不同，参数要微调"。
- **对你有什么影响**：有 RTX 5090/Pro 6000 或 DGX Spark 的用户，直接照配方跑就能用上 NVFP4 量化版，显存占用减半。

### 6. [ROCm] Refactor and cleanup of torch stable abi migration
- **代码层面**：把 `torch_bindings_stable.cpp` 重命名为 `torch_bindings.cpp`，把 RDNA4 Octave 的 host 代码从 bindings 拆到 `ops.cu`，更新 CMake 源文件列表和注释。
- **新手概念课堂**：stable ABI 是"让编译好的扩展在不同 PyTorch 版本都能用"的约定。重构是"把工具箱里的工具按用途重新摆整齐"，功能不变但更易维护。
- **对你有什么影响**：AMD 用户升级 PyTorch 时扩展更不容易崩；对普通用户无感知，但 ROCm 稳定性提升。

### 7. [MM][CG] Support ViT full CUDA graph for Intern-S1
- **代码层面**：在 `InternS1ForConditionalGeneration` 上启用 ViT 全 CUDA Graph；测试里验证 `path_token_budgets == [256, 512, 768, 1024]` 的图捕获与 eager 输出一致；示例脚本去掉 `enforce_eager=True`。
- **新手概念课堂**：CUDA Graph 是"把一整套动作录成录像带反复播放"，省掉每次重新发指令的开销。分桶（budget）是"录像带只能录固定长度的动作，所以按 256/512/768/1024 录几盘备用"。
- **对你有什么影响**：用 Intern-S1 处理视频/多图时延迟降低；示例代码默认不再强制 eager 模式。

### 8. [Build][Perf] Compile FlashMLA kernels with `--use_fast_math`
- **代码层面**：CMake 里 FlashMLA 的编译标志从 `VLLM_GPU_FLAGS` 换成 `VLLM_FLASHMLA_GPU_FLAGS`（含 `--use_fast_math`）。
- **新手概念课堂**：`--use_fast_math` 是"允许编译器用近似但更快的数学运算"，像"心算代替精确计算"，速度换精度。
- **对你有什么影响**：FlashMLA 注意力 kernel 更快，但数值可能有极小误差（通常不影响生成质量）。

### 9. [Bugfix][MoE] Normalize Native B12X W13 weights on each checkpoint load
- **代码层面**：`b12x.py` 里把 nvfp4 方案的 W13 布局从 `"w31"` 改成 `"w13"`；`nvfp4.py` 里 `reorder_w13` 从条件判断改成恒为 `True`；测试参数化覆盖 `force_a16` 两种状态。
- **新手概念课堂**：W13 权重像"上下两页的账本"，kernel 要求先读上页再读下页。checkpoint 存的是交错顺序，加载时必须重排一次，否则 kernel 读错页——而且不报错，输出全乱。
- **对你有什么影响**：NVFP4 MoE 模型直接 reload 时不再出现"输出乱码"的隐蔽 bug。

### 10. [Recipe] Add meta-models/Muse-Glimmer-1.5-30B
- **代码层面**：新增 197 行的 YAML 配方，描述模型元信息、feature（tool calling/reasoning/spec decoding/kv_cache_4bit）、variants（BF16/NVFP4）和硬件支持矩阵。
- **新手概念课堂**：配方是 vLLM 的"模型说明书"，统一描述怎么跑、需要什么硬件、有哪些可选功能，用户不用读源码就能部署。
- **对你有什么影响**：Muse-Glimmer-1.5-30B 用户可直接按配方启动，无需自己拼参数。

### 11. [ROCm][Ergo] Ulysses attention on the token-sharded residual stream
- **代码层面**：改 Ergo 模型的 AMD attention/MoE，把 `sp_reduce_scatter` 换成 `sp_reduce_scatter_fp32`，新增 `ulysses_weights` 构建和 `_set_ulysses_min_tokens`；测试统计 attention 和 MoE 两处的 reduce-scatter 次数。
- **新手概念课堂**：Ulysses 是"把序列切给多张卡，每张卡算一部分，最后用 all-to-all 把结果拼回来"的并行策略。token-sharded 是"序列按 token 切开分给各卡"。
- **对你有什么影响**：AMD 上跑 Ergo 模型的长序列推理更快、显存更均衡。

### 12. [Security] Clear DeepStack scratch before preparing each batch
- **代码层面**：在 `_get_deepstack_input_embeds` 等路径里，每次准备 batch 前清空 scratch buffer；测试用 microbatching 验证不同 microbatch 读到的是各自的行，不会串数据。
- **新手概念课堂**：scratch buffer 像"草稿纸"，上一题用完不擦，下一题可能读到残留。安全修复就是"每道题前强制擦干净"。
- **对你有什么影响**：生产环境多 batch 并发时，不会出现"这个请求的中间结果泄露给另一个请求"的问题。

### 13. [Test][PCP] Verify Kimi-VL image prefix reuse with APC
- **代码层面**：改 `test_context_parallel.py`，给 Kimi-VL 场景加 `enable_prefix_caching=True`、调整图片尺寸让 500 图像 token 跨过 512 边界、加 warmup 请求验证前缀复用。
- **新手概念课堂**：APC（自动前缀缓存）是"相同的开头不用重算"。测试验证"图像前缀在多卡 PCP 切分下还能正确复用"。
- **对你有什么影响**：Kimi-VL 用户在多轮对话/相同图片前缀场景下，首 token 延迟更低。

### 14. [Bugfix][SparseMLA] Propagate pcp_partitioned and size _context_lens_cpu for PCP
- **代码层面**：`SparseMLACommonMetadataBuilder` 里把 `pcp_partitioned` 标志正确传递，并按 `2 * max_num_seqs` 预分配 `_context_lens_cpu`；测试参数化 PCP 大小 1/2/4。
- **新手概念课堂**：PCP（Prefill Context Parallel）把长 prefill 切给多卡，每卡需要知道"我负责哪段上下文长度"。之前长度数组没按 PCP 规模预分配，导致越界或错误切分。
- **对你有什么影响**：用 SparseMLA（稀疏注意力）+ PCP 跑长上下文时不再报错或算错。

### 15. [Docs] Add context parallel architecture design document
- **代码层面**：新增 6 张 SVG 架构图 + 一篇设计文档，讲 5D 并行网格（ExternalDP × DP × PP × PCP × TP）和 DCP group overlay。
- **新手概念课堂**：这是"分布式推理的地图"，告诉你 PCP 切序列、DCP 切 KV、TP 切头，三者怎么在 GPU 网格上叠加。
- **对你有什么影响**：想搞懂 vLLM 长上下文并行原理的，这是最好的入门读物。

### 16. [Model] Mistral 5 NemoChonk Nano on DGX Spark and RTX Blackwell
- **代码层面**：改 `NemoChonk-Nano-95B-A7B-Preview.yaml`，新增 `dgx_spark_gb10`/`rtx_pro_6000` 支持、`hardware_overrides`（Spark 限显存 0.65、Pro 6000 限并发 32）、troubleshooting 条目（CUDA 13.2 wheel 需 R595+ 驱动）。
- **新手概念课堂**：不同 GPU 显存/带宽不同，同一模型要"按灶台下料"——Spark 显存小就降利用率，Pro 6000 并发高就限 batch。
- **对你有什么影响**：DGX Spark 和 RTX Pro 6000 用户可直接跑这个 95B MoE 模型，配方里已写好避坑参数。

### 17. [Feature][Multimodal] Support mm_device_do_normalize for BLIP-2
- **代码层面**：`Blip2ForConditionalGeneration` 加 `supports_mm_device_do_normalize = True` 并调用 `build_mm_input_norm`；新增 PPL 测试验证开关两种状态数值一致。
- **新手概念课堂**：同 commit 4，把图像归一化从 CPU 搬到 GPU，省一次数据拷贝。
- **对你有什么影响**：BLIP-2 部署时开 `--mm-device-do-normalize` 更快，输出质量不变。

### 18. [Recipe] Add PrimeIntellect/INTELLECT-4
- **代码层面**：新增 181 行 YAML，描述 284B/13B-active MoE 模型，`--tokenizer-mode intellect4`、`--kv-cache-dtype fp8`、`--block-size 256`，支持 single_node_tp/tep 策略。
- **新手概念课堂**：这个模型没有 Jinja chat template，所以用 `--tokenizer-mode intellect4` 直接渲染成 token id——配方把这种"特殊渲染方式"写清楚了。
- **对你有什么影响**：INTELLECT-4 用户可直接照配方在 B200/H100 等硬件上跑，不用自己调 tokenizer 模式。

### 19. [Model] Support Cloudflare/clef-2 on /v1/systemone
- **代码层面**：新增 `Clef2ForJointSchema` 架构支持，检测 Qwen4 多模态 checkpoint 里的 `joint_head_config.json` 自动选 Clef-2；文档加 Clef-2 章节和 `--engram-config '{"disk_offload": true}'` 启动示例。
- **新手概念课堂**：joint schema head 是"在模型顶上接一个分类头"，vLLM 检测到它就自动当 pooling 模型服务。`disk_offload` 是"把 n-gram 表放磁盘省显存"。
- **对你有什么影响**：用 Cloudflare clef-2 做结构化决策/分类任务，可直接用 `/v1/systemone` 端点，无需自定义代码。

### 20. [Refactor][Attention] Remove dead code in attention and compilation
- **代码层面**：删掉一批未使用的 attention/compilation 代码；`.gitignore` 里 `*_hip*` 的例外规则从精确路径改成通配 `!vllm/**/*_hip*.py`；测试里把 `impl._rejected = None` 移进 `_impl()` 辅助函数。
- **新手概念课堂**：死代码像"仓库里没人用的旧工具"，删掉能减少维护负担和误读。`.gitignore` 通配是"以后新加的 hip 文件也自动不被忽略"。
- **对你有什么影响**：代码库更干净，新贡献者读代码时不会被废弃路径误导；对运行时无影响。

## sglang
## 💡 今日关键词

- **关键词：XPU / 异构推理（Intel GPU 支持）**
  - **一句话通俗解释**：让原本只跑在 NVIDIA 显卡上的推理框架，也能跑在 Intel 的 XPU（GPU）上。
  - **为什么社区在关注**：今天 20 个 commit 里有 3 个直接是 `[XPU]` 相关（#52498、#58375、#56300），还有 1 个 XPU 测试调整（#59723）。这说明 sglang 正在积极扩展非 NVIDIA 硬件生态，Intel、AMD、Ascend NPU 都在补齐能力。
  - **对新手意味着什么**：如果你在学推理优化，别只盯着 CUDA。异构后端适配（XPU/NPU/ROCm）是稀缺技能，懂一套 attention 后端如何在不同硬件上实现，会让你在国产/多厂商芯片公司非常吃香。

- **关键词：投机解码（Speculative Decoding）与 paged KV**
  - **一句话通俗解释**：用一个"小模型草稿 + 大模型验证"的方式加速生成，同时用分页 KV 缓存管理显存。
  - **为什么社区在关注**：#52498 让 XPU 也支持 `topk > 1` 的树状投机解码，这是投机解码里最难的一档（一次验证多条分支）。
  - **对新手意味着什么**：投机解码是当前 LLM 推理加速最主流的路线之一。理解"树状验证 + 分页 KV + 图捕获"三者的配合，是进入高性能推理岗位的敲门砖。

- **关键词：推理停止条件与思考模式（reasoning / stop）**
  - **一句话通俗解释**：模型"思考"（reasoning）过程中输出的一段内容，是否应该触发用户设的 stop 串。
  - **为什么社区在关注**：#59451 新增 `ignore_stop_in_reasoning` 开关，并默认在 Anthropic 接口上开启。这反映了"推理模型"（如 o1/Claude thinking）正在成为主流，stop 语义需要重新定义。
  - **对新手意味着什么**：如果你做 API 兼容层或产品接入，这类"语义细节"决定了体验一致性。理解 OpenAI/Anthropic 行为差异，是很实用的工程能力。

- **关键词：显存/缓存自适应（KV sizing、post-capture）**
  - **一句话通俗解释**：先跑一遍最大形状的图捕获，量出"临时显存峰值"，再决定 KV 缓存能开多大。
  - **为什么社区在关注**：#55306、#55307 一连两个 PR 补全 DP attention 和 decode context parallelism 下的 post-capture KV sizing，说明大模型部署里"显存预算"是长期痛点。
  - **对新手意味着什么**：显存不是"越大越好"，而是要精算。学会用 profiling 手段量峰值、做预算，是部署工程师的核心能力。

- **关键词：异步 D2H 拷贝与避免同步（no-sync / async copy）**
  - **一句话通俗解释**：把 GPU 数据拷回 CPU 时尽量用异步方式，避免 CPU 停下来等 GPU。
  - **为什么社区在关注**：#59760、#59755、#59761 三个 PR 都在做"把 CPU 同步从热路径挪走"，这是推理性能优化的经典手法。
  - **对新手意味着什么**：性能优化的第一课往往就是"找同步点"。看懂 `.tolist()`、`.item()`、`copy_(non_blocking=True)` 的差别，就能发现大量隐藏的性能陷阱。

## 🧪 重要知识点 & 动手实验

- **知识点 1：异步 D2H 拷贝（Async Device-to-Host Copy）**
  - **是什么**：把 GPU 上的张量拷回 CPU 内存时，用 `non_blocking=True` 加 pinned memory，让拷贝和后续 GPU 计算并行，CPU 不必立刻等待。
  - **为什么重要**：如果每步都用 `.tolist()` 或 `.item()`，CPU 会同步等待 GPU，GPU 出现"气泡"，吞吐掉一大截。Commit 18 就是典型例子：把 logprob 张量随 batch 一起异步拷回，避免调度器卡住。
  - **动手试试**：
    ```python
    import torch, time

    x = torch.randn(1024, 1024, device="cuda")

    # 同步方式
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(100):
        v = x.tolist()  # 触发同步
    torch.cuda.synchronize()
    print("sync .tolist():", time.time() - t0)

    # 异步方式
    pinned = torch.empty_like(x, pin_memory=True)
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(100):
        pinned.copy_(x, non_blocking=True)
        torch.cuda.synchronize()  # 只在这里等一次
    print("async copy_:", time.time() - t0)
    ```
  - **预期结果**：你会看到异步方式明显更快（尤其在大张量下），因为拷贝与计算/其他操作重叠。理解这一点，看 Commit 18 的 `_async_d2h_rows` 就一目了然。

- **知识点 2：投机解码的树状验证（Tree Verification）**
  - **是什么**：草稿模型一次生成多个候选 token（形成树），大模型一次 forward 就验证整棵树，接受匹配的分支。
  - **为什么重要**：Commit 1 里 `speculative_eagle_topk > 1` + `page_size > 1` 是难点——树上每个节点都要独立读自己那段 KV，不能简单共享前缀。不懂这个，就会在"为什么 page_size 大时结果不对"上踩坑。
  - **动手试试**（概念模拟，纯 Python）：
    ```python
    # 模拟一棵投机树：root -> [a, b]，a -> [a1, a2]
    tree = {
        0: [1, 2],       # token 0 的两个候选
        1: [3, 4],       # 候选 1 的两个候选
        2: [],
        3: [],
        4: [],
    }
    target_accepts = [1, 3]  # 大模型接受路径 0->1->3

    # 验证：从 root 沿着接受路径走
    accepted = [0]
    cur = 0
    for tok in target_accepts:
        if tok in tree[cur]:
            accepted.append(tok)
            cur = tok
        else:
            break
    print("accepted path:", accepted)
    ```
  - **预期结果**：输出 `accepted path: [0, 1, 3]`。你会理解"验证"就是沿树走一条被接受的路径，而每个节点对应一段 KV，这就是 Commit 1 里 "expand pass reads branch KV by slot id" 的含义。

- **知识点 3：FP8 量化的 SwiGLU clamp 语义**
  - **是什么**：FP8 量化把权重/激活压到 8 位；SwiGLU 是 Transformer 的激活函数；clamp 是"限幅"操作。顺序不同（clamp 在 SiLU 前还是后）会导致数值结果不同。
  - **为什么重要**：Commit 2 的 bug 就出在这——某个 kernel 只支持"带 alpha 的 clamp"（先 SiLU 后 clamp），而模型（Ling-3.0-flash、Step-3.5）需要"无 alpha 的 clamp"（先 clamp 后 SiLU）。搞混顺序会让模型输出悄悄出错，且不报错。
  - **动手试试**：
    ```python
    import torch
    import torch.nn.functional as F

    def swiglu_clamp_before(x, limit=4.0):
        x1, x2 = x.chunk(2, dim=-1)
        return F.silu(torch.clamp(x1, max=limit)) * x2

    def swiglu_clamp_after(x, limit=4.0):
        x1, x2 = x.chunk(2, dim=-1)
        return torch.clamp(F.silu(x1), max=limit) * x2

    x = torch.tensor([8.0, 1.0, 2.0, 3.0])
    print("before:", swiglu_clamp_before(x))
    print("after :", swiglu_clamp_after(x))
    ```
  - **预期结果**：两者结果不同（`before` 会先截断 8.0 再 SiLU，`after` 先 SiLU 再截断）。你会明白为什么"clamp 位置"是语义问题，不是小事。

- **知识点 4：CUDA Graph 与显存池的引用计数释放**
  - **是什么**：CUDA Graph 把一串 GPU 操作录制成图，重放时省启动开销；图占用的显存池（memory pool）需要精确管理，最后一个使用者释放后才能回收。
  - **为什么重要**：Commit 10 修的是"breakable graph 清理时没 reset 图、共享 pool 没在最后一个 holder 释放时回收"——这类泄漏在长跑服务里会慢慢吃光显存。
  - **动手试试**（示意，需 CUDA）：
    ```python
    import torch

    # 简单演示：图捕获前后显存变化
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()

    g = torch.cuda.CUDAGraph()
    static_x = torch.randn(1024, 1024, device="cuda")
    with torch.cuda.graph(g):
        static_y = static_x * 2

    torch.cuda.synchronize()
    after = torch.cuda.memory_allocated()
    print(f"graph 前: {before/1e6:.1f} MB, 后: {after/1e6:.1f} MB")

    # 清理
    del g, static_x, static_y
    torch.cuda.empty_cache()
    print(f"清理后: {torch.cuda.memory_allocated()/1e6:.1f} MB")
    ```
  - **预期结果**：捕获后显存上升，清理后应回到接近 `before`。如果回收不掉，就是 Commit 10 要修的那类泄漏。理解"谁持有 pool 引用"是排查关键。

- **知识点 5：消息序列化安全（pickle → MessagePack）**
  - **是什么**：进程间传对象时，pickle 能序列化任意 Python 对象，但反序列化可执行任意代码（安全风险）；MessagePack 是纯数据格式，更安全也更可控。
  - **为什么重要**：Commit 8 把 MLLM 的 IPC 从 pickle 换成 MessagePack，正是为了消除 `safe_pickle_loads` 白名单这类"打补丁式安全"。任何跨进程/跨网络传数据的地方，都该警惕 pickle。
  - **动手试试**：
    ```python
    # pip install msgpack
    import msgpack, pickle, time, sys

    data = {"images": [b"\x00" * 1024 for _ in range(100)],
            "meta": {"rid": "abc", "modality": "image"}}

    t0 = time.time()
    pb = pickle.dumps(data)
    print("pickle size:", len(pb), "time:", round(time.time()-t0, 4))

    t0 = time.time()
    mb = msgpack.packb(data, use_bin_type=True)
    print("msgpack size:", len(mb), "time:", round(time.time()-t0, 4))

    # 反序列化
    assert msgpack.unpackb(mb, raw=False)["meta"]["rid"] == "abc"
    print("msgpack round-trip OK")
    ```
  - **预期结果**：MessagePack 通常体积更小、速度更快，且不会像 pickle 那样在反序列化时执行任意代码。你会理解为什么安全敏感系统倾向它。

## 🔥 重要更新

- **#52498（XPU 投机解码 topk>1）**：把最难的树状投机解码能力补到 Intel XPU，意味着异构硬件上的加速特性正在追赶 NVIDIA，值得关注多后端适配的进度。
- **#59451（ignore_stop_in_reasoning）**：为推理模型（thinking）重新定义 stop 语义，是 API 兼容层的重要行为变更，做产品接入的人要留意。
- **#55306 / #55307（post-capture KV sizing 补全 DCP 与 DP attention）**：大模型部署显存预算的最后两块拼图，直接影响能否在有限显存上开更大 KV 缓存。
- **#59755 / #59760 / #59761（三个性能优化）**：集中清理推理热路径上的 CPU 同步点，是"消除同步"这一经典优化思路的连续落地。

## 📋 逐条解读

### 1. [Feat] [XPU] attention: Support topk > 1 speculative decoding with paged KV and XPU graphs on intel_xpu (#52498)
- **代码层面**：改了 `arg_groups/speculative_hook.py`（把 `intel_xpu` 加入允许 `topk>1 + page_size>1` 的白名单 `_PAGE_TREE_SPEC_BACKENDS`、`_NGRAM_PAGE_TREE_BACKENDS`）、`layers/attention/xpu_backend.py`（引入新的 `xpu_tree_verify` 模块），以及文档 `speculative_decoding.mdx`。
- **新手概念课堂**：投机解码像"小助手先猜几句，大模型再一次性批改"。`topk>1` 意味着小助手一次猜多个分支（树），大模型要验证整棵树。分页 KV 缓存像"图书馆按页存书"，每页可能存不同分支的内容。XPU 后端现在能按"槽位 ID"精确读每个分支的 KV，所以不用像别家那样做"尾部复制"。
- **对你有什么影响**：如果你用 Intel GPU 跑带投机解码的模型，现在能开更激进的 `--speculative-ngram-max-bfs-breadth > 1` 而不报错。

### 2. [Fix] [XPU] moe: Send FP8 MoE layers with an alpha-free SwiGLU clamp to Triton (#58375)
- **代码层面**：`fp8_utils.py` 的 `can_use_xpu_fp8_moe` 增加 `supported_clamp` 判断：只有当 `gemm1_clamp_limit is None` 或 `gemm1_alpha is not None` 时才走 XPU 原生 kernel，否则回退到 Triton runner。新增单测 `TestXpuFp8MoeClampGate`。
- **新手概念课堂**：MoE 是"多个专家网络，每个 token 选几个专家算"。FP8 是"8 位浮点压缩"。SwiGLU clamp 是激活函数里的"限幅"。问题在于：XPU kernel 只支持"带 alpha 的 clamp"（先激活后限幅），而某些模型要"无 alpha 的 clamp"（先限幅后激活），顺序错了结果就悄悄错。
- **对你有什么影响**：跑 Ling-3.0-flash 或 Step-3.5 这类模型时，之前可能数值不对，现在会自动走正确的 Triton 路径。

### 3. [Feat] scheduler: Add opt-in ignore_stop_in_reasoning (Anthropic default) with exact stop trim (#59451)
- **代码层面**：`sampling.proto` 和 `api_types.py` 的 `SamplingParams` 新增 `ignore_stop_in_reasoning`（默认 false）；`generate.proto` 新增 `initial_reasoning_state`。调度器在 reasoning 阶段跳过 stop 匹配，并在 reasoning 结束后精确裁剪 stop 串。
- **新手概念课堂**：推理模型（如 Claude thinking、o1）会先输出一段"内心独白"再给答案。用户设的 stop 串（比如 `"\n\n"`）如果出现在独白里就提前停，会截断思考。这个开关就是"独白阶段别触发 stop，等正式回答再管"。
- **对你有什么影响**：用 Anthropic `/v1/messages` 接口且开启 thinking 时，默认行为已对齐 Anthropic；OpenAI 接口保持原样（默认 false），避免破坏兼容。

### 4. [Feat] mem_cache: Support post-capture KV sizing under DP attention (6/6) (#55307)
- **代码层面**：`post_capture_transient.py` 的 `measure_post_capture_transient` 增加 `eager_prefill` 测量（DP attention 下某 rank 无法走 prefill graph 时整步 eager，这个 eager 形状也要算峰值），并用 `_all_ranks(..., op=MAX)` 让所有 rank 用同一个最大峰值。记录 `post_capture_decode_max_bs`。
- **新手概念课堂**：图捕获（graph capture）像"排练一遍最大规模的演出"，量出临时占用的显存峰值，再据此决定 KV 缓存能开多大。DP attention 下多个 rank 要"投票"决定走不走图，只要一个 rank 不能走，全队都走 eager，所以 eager 形状也是真实会跑的。
- **对你有什么影响**：DP attention 部署时，post-capture KV 大小计算更准，避免 OOM 或浪费显存。

### 5. [Test] diffusion: Keep the checkpoint-sizer test off the host's attention backends (#59078)
- **代码层面**：`test_server_args.py` 里用 `patch(...get_attn_backend)` 屏蔽宿主机的 attention 后端探测，让测试只测"尺寸计算"逻辑。
- **新手概念课堂**：单元测试应该"只测被测的东西"。如果测试顺带探测了本机有没有某种 GPU kernel，测试结果就依赖机器，CI 上会随机挂。
- **对你有什么影响**：无直接用户影响，但说明项目在提升测试可靠性，减少"本地过 CI 挂"的噪音。

### 6. [Feat] diffusion: Load original Wan-layout weights into the Qwen-Image VAE (#59347)
- **代码层面**：`autoencoder_kl_qwenimage.py` 新增 `checkpoint_key_mapper = staticmethod(remap_official_wan_vae_state_key)`；`wanvae.py` 新增 `remap_official_wan_vae_state_key`，把官方 Wan2.1_VAE.pth 的 key 名（如 `encoder.conv1.weight`）映射到模块 key（`encoder.conv_in.weight`）。
- **新手概念课堂**：模型权重文件里的"参数名"和代码里模块的属性名不一定一致。加载时需要一个"翻译表"（key mapper）把官方文件名翻译成内部名，否则加载报"找不到参数"。
- **对你有什么影响**：可以直接用 ComfyUI 等来源的 Wan 格式 VAE 权重加载到 Qwen-Image VAE，不用手动改 key。

### 7. [Feat] mem_cache: Support post-capture KV sizing under decode context parallelism (5/6) (#55306)
- **代码层面**：`auto_kv_sizing.py` 去掉"DCP 必须用 unified memory pool"的限制；`allocator/base.py` 的 `resize` 按 `page_size` 比例缩放容量（DCP 下一个 allocator page 跨多个 pool page）；`memory_pool.py` 的 `_create_post_capture_owner_buffers` 新增 `tokens_for` 回调，让 index key cache 用"加宽后的 token 空间"而非行数。
- **新手概念课堂**：DCP（decode context parallelism）是"把长序列的 KV 分到多张卡上"。此时一个逻辑 page 可能对应多个物理 page，容量计算要乘一个"加宽系数"，否则会算少。
- **对你有什么影响**：DCP 部署下 post-capture KV sizing 现在可用，能更充分利用显存。

### 8. [Fix] multimodal: Replace pickle with MessagePack in MLLM IPC (#58838)
- **代码层面**：`grpc_server.py`、`http_server.py`、`receiver.py` 等把 `wrap_as_pickle` / `safe_pickle_loads` 换成新的 `wire.py`（`sock_send`/`async_sock_send`）和 `media_wire.py`（`MediaDecoder`/`encode_media`）。移除 `error_code` 的 int 强转注释（不再需要）。
- **新手概念课堂**：pickle 反序列化可以执行任意代码，是安全风险，所以之前要用"白名单"打补丁。MessagePack 是纯数据格式，没有代码执行能力，更安全也更快。
- **对你有什么影响**：多模态（图片/视频）编码器与推理服务之间的 IPC 更安全、更快，且不再受 pickle 白名单限制。

### 9. [Fix] disaggregation: drop late TransferInfo for cleared rooms to prevent orphan leaks (#58401)
- **代码层面**：`common/conn.py` 新增 `_closed_rooms`（OrderedDict，上限 16384）记录已清理的 room；`_record_transfer_info_locked` 若 room 已在 `_closed_rooms` 就丢弃并返回 None；新增 `_mark_room_closed_locked`。
- **新手概念课堂**：PD 分离（prefill/decode 分离）里，prefill 和 decode 通过"room"协调。如果 room 已经清理，迟到的 TransferInfo 消息还会创建新条目，造成"孤儿"泄漏。用一个有界的"已关闭房间"集合来丢弃迟到消息。
- **对你有什么影响**：长时间运行的 PD 分离服务不再慢慢泄漏内存/连接。

### 10. [Fix] cuda-graph: Reset breakable graphs on cleanup and release the shared graph pool after its last holder (#56483)
- **代码层面**：`breakable_cuda_graph_backend.py` 的 `cleanup` 里对每个 graph 调 `graph.reset()`，并设置 `resources.graph_pool_had_bcg_cleanup = True`；`get_or_create_global_graph_memory_pool` 新增 `holder=self` 参数，`release_global_graph_memory_pool(self._pool, holder=self)` 在最后一个 holder 释放时回收。`capture_session` 里若 `_graphs` 为空则调用 `cleanup()`。
- **新手概念课堂**：CUDA Graph 占用显存池，多个 runner 可能共享。用"引用计数（holder）"管理：最后一个使用者释放时才真正回收。不 reset 图就直接清空字典，底层资源不会释放。
- **对你有什么影响**：反复捕获/清理图（如动态批大小调整）不再泄漏显存。

### 11. [Fix] test: Add __main__ entry to test_step_span_seq_lens.py (#59773)
- **代码层面**：文件顶部 `import sys`，末尾加 `if __name__ == "__main__": sys.exit(pytest.main([__file__, "-v"]))`。
- **新手概念课堂**：加 `__main__` 入口让测试文件能直接 `python test_xxx.py` 运行，方便本地调试，也是很多 CI 工具的约定。
- **对你有什么影响**：无用户影响，纯开发体验改进。

### 12. [Refactor] disagg: Group DCP planning and packing under common/dcp (#59721)
- **代码层面**：`dcp_pack.py` 移动到 `dcp/pack.py`；新增 `dcp/plan.py`（含 `DCPTokenTransferPlan` 数据类和 `build_dcp_token_transfer_plan`）；`conn.py` 更新 import 路径。
- **新手概念课堂**：代码重构（refactor）就是"不改行为，只整理结构"。把散落的 DCP 相关代码收到一个包下，方便维护和阅读。
- **对你有什么影响**：无用户影响，但说明 DCP 功能在持续完善（新增了 token 传输计划的数据结构）。

### 13. [Feat] cli: Find Cookbook models by short names (#58982)
- **代码层面**：`export_commands.mjs` 导出时新增 `defaults`（按硬件和 GPU 数给出默认模型），并调整 `test_serve_backends.py` 引用为 `test_guide.py`；文档/skill 文件同步更新。
- **新手概念课堂**：Cookbook 是"模型配方"集合。之前要用完整 `org/name` 找模型，现在支持短名（如 `Qwen3-8B`），并在多模型页面给出按硬件推荐的默认项。
- **对你有什么影响**：`sglang serve` 找模型更方便，文档里每个硬件配置有推荐默认模型。

### 14. [Fix] [XPU] models: Fix MiniMax-M2 qk-norm, Llama-4 vision detection, LTX-2 vocoder and diffusers video task type (#56300)
- **代码层面**：`task_type.py` 新增 `infer_task_type_from_diffusers_class_name`（用关键词列表判断 I2V/T2V/I2I）；`registry.py` 的 `_infer_diffusers_task_type` 改为调用它并支持 `revision` 参数。
- **新手概念课堂**：diffusers 模型的 `_class_name`（如 `StableVideoDiffusionPipeline`）能推断任务类型。之前用简单字符串匹配，漏了 `i2v`、`wan` 等关键词，也误判了 `hunyuan`（HunyuanDiT 是图像模型不是视频）。
- **对你有什么影响**：加载 diffusers 视频/图像模型时任务类型识别更准，XPU 上 MiniMax-M2、Llama-4 视觉等也能正确跑。

### 15. [Fix] diffusion: Fix per-request cache-dit remount and reconfiguration (#55760)
- **代码层面**：`cache_dit_integration.py` 新增 `_mount_cache_adapter`（用子类化 pipe 类绕过 cache-dit 的"类级标记"限制）和 `_release_existing_mounts`（重挂前先卸载旧 hook）；`disable_cache_on_transformer` 不再删 `_is_parallelized`/`_parallelism_config`。
- **新手概念课堂**：cache-dit 是扩散模型的"缓存加速"。问题在于：同一进程里多次挂载/换配置时，旧 hook 没清掉，新配置被静默丢弃。修复方式是"先卸载再挂载"，并绕过库的类级标记 bug。
- **对你有什么影响**：扩散模型服务里按请求动态切换 cache 配置时，新配置真正生效。

### 16. [Refactor] diffusion: Group unit tests by subsystem without changing CI coverage (#59723)
- **代码层面**：`gpu_cases.py` 新增 `_SHARED_UNIT_DIRS`（`.`、`attention`、`disaggregation` 等），ROCm 测试发现逻辑改为遍历这些目录；大量测试文件移动到 `unit/attention/` 等子目录（相似度 100% 的重命名）。
- **新手概念课堂**：测试目录按子系统分组，方便定位和增量启用（比如 ROCm 逐步 vet 哪些目录）。CI 覆盖不变，只是结构更清晰。
- **对你有什么影响**：无用户影响，但贡献者找测试更方便。

### 17. [Feat] profiler: Emit step_lens spans for generation steps without a host copy of seq_lens (#59761)
- **代码层面**：`profiler_manager.py` 停止 profile 前调 `emit_staged_seq_lens(wait=True)`；`step_span_utils.py` 新增 `_StagedSeqLens` NamedTuple、`_STAGED_SEQ_LENS` deque、`stage_generation_seq_lens`（把 device 上的 seq_lens 异步拷到 pinned host 并记录 CUDA event），`set_detailed_annotations_enabled(False)` 时也会 flush。
- **新手概念课堂**：profiler 要给每步打 span，需要知道这步的序列长度。以前要 CPU 上有一份 seq_lens 副本；现在某些后端不在 CPU 存副本，就用"异步拷到 pinned 内存 + event 等待"的方式补上，不引入同步。
- **对你有什么影响**：性能分析里能看到更完整的 step_lens span，且不拖慢推理。

### 18. [Perf] logprob: Copy per-request selected-token logprob tensors to the host with their batch (#59760)
- **代码层面**：`managers/utils.py` 的 `copy_to_cpu` 新增对 `input_token_ids_logprobs_val` 的 `_async_d2h_rows` 拷贝；`logprob_result_processor.py` 里非最后一个 prefill chunk 时把 tensor 转成 list（避免 view 持有整个 pinned batch buffer）。
- **新手概念课堂**：logprob 是"每个 token 的对数概率"。之前这些张量留在 GPU，调度器 `.tolist()` 时才同步等待，卡住流水线。现在随 batch 异步拷回，且只保留本请求的行，避免内存被大 buffer 拖住。
- **对你有什么影响**：开启 logprob 返回时，吞吐更高、延迟更稳。

### 19. [Perf] dp-attention: Materialize MLP-sync GPU token counts lazily, off decode graph replay (#59755)
- **代码层面**：`forward_batch_info.py` 新增 `write_mlp_sync_counts`（kernel 写或 pinned HtoD）；`init_mlp_sync_metadata` 去掉 `device` 参数和即时 GPU tensor 分配，改为"需要时再物化"（`prepare_mlp_sync_batch` 和 `DecodeCudaGraphRunner._set_dp_real_rows` 各自按需写）。
- **新手概念课堂**：DP attention 下各 rank 要同步"这步有多少 token"。以前每步都急着把 CPU 计数拷到 GPU，但 decode graph replay 根本用不到这些拷贝（图里用静态 buffer），纯属浪费。改成"谁读谁物化"。
- **对你有什么影响**：DP attention + decode graph 场景下，每步少了无用的 HtoD 拷贝，延迟更低。

### 20. [Fix] logprob: Reject booleans in token_ids_logprob (#59757)
- **代码层面**：`tokenizer_manager.py` 的 `_validate_token_ids_logprob` 把 `isinstance(token_id, int)` 改为 `type(token_id) is not int`（因为 Python 里 `bool` 是 `int` 的子类，`True` 会被当成 `1` 通过校验）；新增测试 `test_boolean_is_not_a_token_id`。
- **新手概念课堂**：Python 的 `bool` 继承自 `int`，所以 `isinstance(True, int)` 是 `True`。校验"是不是整数"时若用 `isinstance`，`True`/`False` 会漏网，被当成 token id 1/0，导致莫名其妙的 bug。用 `type(x) is int` 才能严格排除 bool。
- **对你有什么影响**：传 `token_ids_logprob: [true]` 这类错误请求会被明确拒绝，而不是悄悄当成 token 1。

---
> 🤖 Generated by [daily-llm-tracker](https://github.com/ball-out-of-tune/daily-llm-tracker)