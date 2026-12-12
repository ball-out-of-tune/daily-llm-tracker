# 🚀 vLLM & SGLang 每日更新 — 2026-12-12

> 自动生成于 2026-12-12 16:03 UTC | AI 解读: ✅ 含代码解读

## vllm
## 💡 今日关键词

- **结构化输出（Structured Outputs）**：让模型必须按 JSON Schema / 正则格式吐答案，而不是自由发挥。
  - **为什么社区在关注**：从 Commit 1、11 看，结构化输出正在和"推理内容隐藏""PP/DP 流水线并行""异步调度"这些复杂特性交叉，边界 bug 越来越多。说明它已经从"demo 功能"进入"生产级集成"阶段。
  - **对新手意味着什么**：如果你在做 Agent / RAG / 数据抽取类应用，结构化输出是必备技能；同时要学会写"混合请求"的边界测试，这是最容易出 bug 的地方。

- **Batch Invariance（批不变性）**：不管一次来 1 个请求还是 100 个请求，同一个 prompt 的输出必须一模一样。
  - **为什么社区在关注**：Commit 7、12 连续两天在补 Hopper matmul 回退和 reduce-scatter 的确定性。说明"可复现推理"正成为 RL 训练、评测、合规场景的硬需求。
  - **对新手意味着什么**：如果你要做 RLHF / 评测平台，批不变性会直接影响你的 reward 稳定性；理解"归约顺序改变结果"是入门分布式数值计算的第一课。

- **ROCm / 异构硬件适配**：让 vLLM 在 AMD GPU 上也能跑得又快又稳。
  - **为什么社区在关注**：Commit 2、20 都在做 ROCm 迁移和 MI355X 部署配方。AMD 正在成为 NVIDIA 之外的真实第二选择。
  - **对新手意味着什么**：会写 CUDA 不够了，理解 HIP、stable ABI、跨厂商 kernel 抽象是加分项；ROCm 生态的岗位正在变多。

- **投机解码 + 流水线并行（Spec Decode × PP）**：用小模型"猜"大模型的下几个 token，同时把模型切到多张卡上流水线执行。
  - **为什么社区在关注**：Commit 13、15 都在修 PP 场景下 drafter 的 embedding 和 dtype 问题。说明投机解码正在从"单卡玩具"走向"多卡生产"。
  - **对新手意味着什么**：这是当前推理加速最热的方向之一，理解"draft-target 一致性"是核心。

- **MoE + LoRA + EP 的工程优化**：专家并行下只算本卡负责的专家，跳过无关计算。
  - **为什么社区在关注**：Commit 9、10 都在压 MoE 的 kernel 开销。MoE 是当前大模型主流架构，每一滴性能都要榨。
  - **对新手意味着什么**：MoE 的 token 路由、对齐、padding 是面试高频题，动手跑一遍 `moe_align_block_size` 会有质变。

---

## 🧪 重要知识点 & 动手实验

- **知识点 1：结构化输出与"隐藏推理"的边界（Commit 1）**
  - **是什么**：当用户设置 `include_reasoning=false` 时，模型仍然应该先"思考"再输出 JSON，只是思考过程不展示给用户；结构化约束不能从第一个 token 就开始，否则模型没机会推理。
  - **为什么重要**：如果不修，模型会直接把第一个 token 塞进 JSON 约束里，导致推理能力被"阉割"，答案质量下降；而且流式输出时 reasoning 和 content 的分界会错乱。
  - **动手试试**：
    ```python
    # 伪代码，需本地起 vllm serve
    from openai import OpenAI
    c = OpenAI(base_url="http://localhost:8000/v1", api_key="x")
    r = c.chat.completions.create(
        model="your-model",
        messages=[{"role": "user", "content": "1+1=? 用 JSON 回答"}],
        extra_body={
            "include_reasoning": False,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "a", "schema": {
                    "type": "object",
                    "properties": {"answer": {"type": "integer"}},
                    "required": ["answer"]}},
            },
        },
    )
    print(r.choices[0].message.content)          # 应是合法 JSON
    print(r.usage.completion_tokens_details.reasoning_tokens)  # 应 > 0
    ```
  - **预期结果**：`content` 是能 `json.loads` 的字典，同时 `reasoning_tokens > 0`——说明模型真的"想了"，只是没给你看。

- **知识点 2：批不变性与归约顺序（Commit 7、12）**
  - **是什么**：矩阵乘法 / 多卡求和时，浮点加法不满足结合律，`(a+b)+c ≠ a+(b+c)`。批不变性要求无论 batch 多大、哪张卡当"目的地"，求和顺序都固定。
  - **为什么重要**：RL 训练时 reward 会因 batch 组合不同而抖动；评测时同一 prompt 两次跑出不同分数会被当成 bug。Commit 12 把 reduce-scatter 改成"先 all-to-all 搬数据，再按固定 rank 顺序 FP32 求和"，就是为了消除"目的地 rank 影响结果"。
  - **动手试试**：
    ```python
    import torch
    torch.manual_seed(0)
    a = torch.randn(1000, dtype=torch.float32)
    s1 = a.sum()
    s2 = a.flip(0).sum()      # 换个顺序
    print(s1.item(), s2.item(), s1 == s2)   # 很可能 False！
    # 固定顺序的 chunk 求和
    def chunk_sum(x, k=8):
        return sum(x[i::k].sum() for i in range(k))
    print(chunk_sum(a) == chunk_sum(a.flip(0)))  # 仍可能 False，体会一下
    ```
  - **预期结果**：你会亲眼看到"同样的数、不同顺序、结果不同"。这就是为什么 vLLM 要专门写 batch-invariant kernel——不是玄学，是浮点数的物理事实。

- **知识点 3：Triton kernel 的 `do_not_specialize` 与 JIT 缓存（Commit 3）**
  - **是什么**：Triton 默认会按指针的"对齐属性"（16 字节对齐 / 非对齐）生成不同编译版本。chunked prefill 会在任意 offset 切片，导致同一 kernel 反复 JIT 编译，拖慢首 token。
  - **为什么重要**：线上服务里"偶发首 token 慢"经常就是 JIT 抖动。把指针标记为 `do_not_specialize`，表示"对齐与否不影响代码生成"，就能复用同一个编译产物。
  - **动手试试**：
    ```python
    import torch, triton, triton.language as tl

    @triton.jit(do_not_specialize=["ptr", "n"])
    def copy_kernel(ptr, out, n):
        i = tl.program_id(0) * 128 + tl.arange(0, 128)
        m = i < n
        tl.store(out + i, tl.load(ptr + i, mask=m), mask=m)

    x = torch.arange(1024, device="cuda", dtype=torch.int32)
    y = torch.empty_like(x)
    copy_kernel[(8,)](x, y, 1024)
    copy_kernel[(8,)](x[3:], y, 1021)   # 非对齐切片，不应触发新编译
    print(torch.equal(y[:1021], x[3:]))
    ```
  - **预期结果**：两次调用只编译一次（可用 `TRITON_ALWAYS_COMPILE=0` + 日志观察），输出正确。理解"specialization 是性能也是陷阱"。

- **知识点 4：MoE 的 token 对齐与 EP 跳过非本地专家（Commit 9）**
  - **是什么**：MoE 里每个 token 会被路由到 top-k 个专家，GPU 需要把 token 按专家"排序打包"成连续块才能高效 GEMM。专家并行（EP）下，每张卡只负责一部分专家，其他专家的 token 应该直接跳过。
  - **为什么重要**：不做对齐，kernel 会做大量无效计算；不跳过非本地专家，EP 就白做了。Commit 9 把 `token_mask` 换成 `token_lora_mapping == model_offset`，一次判断同时解决 LoRA 归属和 EP 归属。
  - **动手试试**：
    ```python
    import torch
    # 模拟：4 个 token，每个 top-2 专家，共 4 个专家，本卡负责专家 0,1
    topk_ids = torch.tensor([[0,1],[2,3],[1,2],[0,3]])
    expert_map = torch.tensor([0,1,-1,-1])  # -1 表示非本地
    local = expert_map[topk_ids]            # 非本地变 -1
    print(local)
    # 只保留本地专家，统计每个本地专家的 token 数
    for e in [0,1]:
        print(e, (local == e).sum().item())
    ```
  - **预期结果**：你会看到专家 2、3 的 token 被过滤掉，本地专家 0、1 的计数正确。这就是 `_moe_align_block_size` 的核心逻辑。

- **知识点 5：Dynamic NTK RoPE 在训练长度内不应缩放（Commit 14）**
  - **是什么**：Dynamic NTK 是一种"上下文外推"技巧：当序列超过训练长度时，动态调大 RoPE 的 base 来拉伸位置编码。但如果实际长度 ≤ 训练长度，就绝不能缩放，否则短文本的位置编码全错。
  - **为什么重要**：这是典型的"优化引入回归"——外推逻辑写错，短 prompt 的困惑度会悄悄变差，用户只觉得"模型变笨了"却查不出原因。
  - **动手试试**：
    ```python
    import torch, math
    def rope_cache(head_dim, max_pos, base):
        inv = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        t = torch.arange(max_pos).float()
        freqs = torch.outer(t, inv)
        return torch.cos(freqs), torch.sin(freqs)

    # 训练长度 2048，base=1000
    c1, _ = rope_cache(64, 2048, 1000.0)
    # 错误做法：无论长度都缩放 base
    scaled_base = 1000.0 * (2.0 ** (64/62))
    c2, _ = rope_cache(64, 2048, scaled_base)
    print((c1 - c2).abs().max().item())   # 差异很大 → 短文本被污染
    ```
  - **预期结果**：你会看到两种 cache 差异显著。记住规则：**只有 `max_position_embeddings > trained_length` 时才启用 NTK 缩放**，这正是 Commit 14 修的点。

---

## 🔥 重要更新

- **Commit 12（Batch Invariance reduce-scatter）**：让多卡归约结果不再依赖"哪张卡当目的地"，是 RL 训练和可复现评测的基础设施级修复，影响所有开 `VLLM_BATCH_INVARIANT=1` 的用户。
- **Commit 1（结构化输出 + include_reasoning）**：修复了"隐藏推理"与"结构化约束"同时开启时的语义错乱，所有用 JSON mode + reasoning 模型的 Agent 应用都受益。
- **Commit 13（Spec Decode × PP）**：让 PP 场景下共享 target embedding 的 drafter 能正确工作，打通了"投机解码 + 多卡流水线"这条高价值组合路径。
- **Commit 16（Rust Frontend TLS 热重载）**：`--enable-ssl-refresh` 让证书可以在不重启服务的情况下更新，生产部署的运维体验直接提升一个档次。

---

## 📋 逐条解读

### 1. [Bugfix][Frontend] Don't start structured outputs at the first token when include_reasoning=false
- **代码层面**：改的是 `tests/entrypoints/e2e/openai/chat_completion/test_include_reasoning.py`，新增了 `test_include_reasoning_false_structured_output` 和流式版本。测试覆盖 `json_schema`、`json_object`、`regex` 三种结构化格式，断言：`content` 是合法 JSON、`reasoning` 字段为 None、但 `usage.completion_tokens_details.reasoning_tokens > 0`。
- **新手概念课堂**：把模型想象成一个"先打草稿再誊抄"的学生。`include_reasoning=false` 只是"草稿不交给你看"，不是"不许打草稿"。如果一上来就强制它写 JSON，等于逼它跳过草稿直接誊抄，答案质量自然下降。
- **对你有什么影响**：如果你用 JSON mode + 推理模型做数据抽取，之前可能遇到"答案格式对但内容蠢"的情况，这个修复后模型会先推理再输出，质量回升。

### 2. [ROCm][Kernel] Migrate skinny gemms to libtorch stable
- **代码层面**：改 `CMakeLists.txt`，把 `TORCH_TARGET_VERSION` 抽成变量 `VLLM_TORCH_TARGET_VERSION`；把 skinny GEMM 的 op 注册从 `_rocm_C` 移到 `_C_stable_libtorch`（新增 `csrc/rocm/torch_bindings_stable.cpp`）；`_rocm_C_skinny` 编译时也定义相同的 `TORCH_TARGET_VERSION` 和 `USE_ROCM`。
- **新手概念课堂**：PyTorch 的 "stable ABI" 就像 USB 接口标准——只要你的插件按标准做，换哪代 PyTorch 都能插上。之前 skinny GEMM 绑死在 `_rocm_C` 这个"私有接口"上，升级 PyTorch 就要重编译；迁移到 stable 后，跨版本兼容。
- **对你有什么影响**：AMD GPU 用户升级 PyTorch 后不再需要重编译 skinny GEMM，部署更省心；对开发者意味着"写 kernel 要尽量走 stable ABI"。

### 3. [DeepSeek-V4] Stop runtime JIT of CombineTopkSwaIndicesKernel at offset prefill chunks
- **代码层面**：改 `vllm/models/deepseek_v4/common/ops/cache_utils.py`。删掉 `TritonPointerInputVariant`（按指针对齐分编译版本），给 `combined_indices_ptr`、`topk_indices_ptr` 等一堆指针加 `do_not_specialize`；`dispatch` 方法去掉 `topk_indices/query_start_loc/...` 这些 bool 参数；`get_warmup_keys` 相应简化。
- **新手概念课堂**：Triton 的 specialization 就像"按鞋码定制的鞋"——合脚但每换一个码就要重做。chunked prefill 的切片 offset 千变万化，等于鞋码无穷多。改成"均码"（`do_not_specialize`）后，一双鞋走天下。
- **对你有什么影响**：长 prompt 分块预填充时，首 token 延迟更稳定，不再偶发"第一次特别慢"。

### 4. [Perf][V1] Avoid filling ones tensor in single-token sampler count kernel
- **代码层面**：改 `vllm/v1/worker/gpu/input_batch.py` 的 `_get_num_sampled_and_rejected_kernel`，加 `IS_SINGLE_TOKEN: tl.constexpr`；`single_token=True` 时直接写 `1` 而不读 `num_sampled_ptr`；`get_num_sampled_and_rejected` 加 `single_token` 参数，`num_sampled` 变成纯输出、无需初始化。
- **新手概念课堂**：原来要先 `torch.ones(...)` 填满一个张量再被 kernel 覆盖，等于"先写满黑板再擦掉重写"。现在直接写答案，省一次全量内存写。
- **对你有什么影响**：decode 阶段的采样开销微降，高 QPS 场景下累积起来是实打实的吞吐提升。

### 5. [Bugfix] Handle OOV multimodal prompt logprobs
- **代码层面**：改 `tests/v1/sample/test_logprobs.py` 和 `vllm/v1/worker/gpu/sample/prompt_logprob.py`。新增 `test_prompt_logprobs_out_of_vocab`，验证 OOV（词表外）token 的 logprob 为 `-inf`、rank 为 `vocab_size+1`，且不影响其他 token 的分数；新增 LLaVA 模型 fixture 测试多模态场景。
- **新手概念课堂**：多模态模型的 `<image>` 这类特殊 token 可能不在语言模型词表里。计算 prompt logprob 时如果直接拿它去 `gather`，会越界读到垃圾内存，结果随机。正确做法是显式标记为 `-inf`。
- **对你有什么影响**：用多模态模型算 perplexity 或做 RL 时，logprob 不再出现 NaN 或诡异数值。

### 6. [Bugfix][Model] Avoid rank-local compilation of GLM indexer key norm
- **代码层面**：改 `vllm/models/glm5next/common/attention.py`，删掉 `@torch.compile` 装饰的 `_fused_indexer_k_norm`，改回直接调用 `self.k_norm(k)`。注释说明：TP 各 rank 上复制的 key 必须一致，而 Inductor autotune 可能选不同归约顺序，导致近 tie 的 pool 选择分歧。
- **新手概念课堂**：`torch.compile` 的 autotune 像"每个厨师自己挑菜刀"，快是快，但切出来的丝粗细可能不同。TP 场景要求所有 rank 切得一模一样，否则后面聚合就错位。
- **对你有什么影响**：GLM 系列模型开 TP 时输出更稳定，不再偶发"同一 prompt 不同 rank 结果不一致"。

### 7. [Perf][BatchInvariant] Add generic Hopper matmul fallback
- **代码层面**：改 `docs/features/batch_invariance.md`、`tests/test_config.py`、`tests/v1/determinism/test_matmul_batch_invariant.py`，核心在 `batch_invariant_configs.py`：为 Hopper 增加"未调优 shape 的通用 M-bucket 配置"，已调优的 shape 仍用原配置。测试新增 `test_hopper_generic_matmul_config_fallback`。
- **新手概念课堂**：调优表像"餐厅的招牌菜菜单"，只有几道菜有配方；来了菜单外的菜，以前直接拒绝（退回非 batch-invariant 路径），现在给一个"通用家常做法"（通用 M-bucket），保证不变性。
- **对你有什么影响**：Hopper 上开 batch invariance 时，更多 shape 能走进确定性快路径，性能和可复现性兼得。

### 8. [Perf][Model] Inkling 2: add the vision linear bias in the SM12x K-group kernels
- **代码层面**：改 `vllm/models/inkling2/nvidia/ops/linear.py`。新增 `_unfused` 辅助函数（用 inline asm `mov.b32` 阻止编译器把 bias 加法折叠进 MMA）；`_k_group_tile` 和 `_k_group_kernel` 加 `Bias=None` 参数，在 fp32 累加后、转 bf16 前加 bias。
- **新手概念课堂**：编译器很"聪明"，看到 `dot(x,w) + bias` 会想"我把 bias 塞进 MMA 的累加器里，省一次加法"。但这样改变了舍入顺序，和参考实现对不上。`_unfused` 就是用一条空指令"骗"编译器："别优化，我要原样加法"。
- **对你有什么影响**：Inkling 2 视觉分支的数值精度与参考实现严格一致，评测分数可复现。

### 9. [Perf][LoRA] Speed up MoE LoRA alignment and skip non-local experts under EP
- **代码层面**：改 `csrc/moe/moe_align_sum_kernels.cu`。把 `int32_t* token_mask` 参数替换为 `const int32_t* token_lora_mapping`；判断逻辑从 `token_mask[i/topk_num]` 变成 `token_lora_mapping[i/topk_num] == model_offset`；`_moe_align_block_size_small_batch_expert` 里合并 `expert_id != -1` 和 mask 判断为 `valid`，减少重复分支。
- **新手概念课堂**：以前用"掩码数组"标记哪些 token 属于当前 LoRA/当前卡，要多一次内存读；现在直接用 `token_lora_mapping`（每个 token 属于哪个 LoRA）和 `model_offset`（当前处理的是哪个 LoRA）比较，一次读取同时解决 LoRA 归属和 EP 归属。
- **对你有什么影响**：多 LoRA + EP 场景下 MoE 对齐 kernel 更快，长尾延迟降低。

### 10. [Perf][GLM-5.3-Flash] Use grouped CuTeDSL MoE for Hopper specialized decode
- **代码层面**：改 `tests/models/glm5next/test_specialized_decode_ar_mhc.py` 和 `vllm/cute_utils/__init__.py`（新增 `warp_scan_inclusive_i32`）、`dcp_topk_pingpong_cutedsl.py` 等。Hopper 专用 decode 路径的 MoE 策略从 `"triton"` 改为 `"grouped"`（CuTeDSL 分组 MoE），测试模式新增 `stock_moe`。
- **新手概念课堂**：CuTeDSL 是 NVIDIA 的 kernel 编写 DSL，能精细控制 tensor core 的 tile 划分。"grouped MoE"是把多个小 GEMM 按专家分组，一次 kernel launch 全做完，减少启动开销。
- **对你有什么影响**：GLM-5.3-Flash 在 Hopper 上 decode 吞吐提升 4.2%，长上下文 Agent 场景更流畅。

### 11. [Bugfix][Core] Preserve deferred sampling before DP dummy forwards
- **代码层面**：改 `.buildkite/test_areas/distributed.yaml`、`tests/v1/distributed/test_pp_dp_v2.py`，核心在 `vllm/v1/engine/core.py`。新增 `test_pp_dp_structured_output_mixed_requests`：在 PP=2、DP=2、异步调度、结构化输出同时开启时，发混合请求，验证不会丢 deferred sampling 状态。
- **新手概念课堂**：DP 下某些 rank 可能没活干，会跑"空转 forward"（dummy forward）保持同步。如果空转时把待处理的采样状态清掉了，真正有活的 rank 回来就发现"我的草稿纸被擦了"。
- **对你有什么影响**：PP+DP+异步调度+结构化输出这种"全家桶"配置下，输出不再偶发格式错乱或截断。

### 12. [Bugfix][Batch Invariance] Make CUDA reduce-scatter independent of destination rank
- **代码层面**：改 `docs/features/batch_invariance.md`（新增第 9 条）、`tests/distributed/test_comm_ops.py`（新增 `reduce_scatter_batch_invariant_worker`，覆盖 bf16/fp16/fp32、dim 0/1、多种 batch、CUDA graph 捕获）、`tests/v1/determinism/test_batch_invariance.py`。实现上走 `reduce_scatter_batch_invariant`：all-to-all 搬数据 + 固定 rank 顺序 FP32 求和 kernel。
- **新手概念课堂**：reduce-scatter 像"每个小组把自己那份数据求和后分给对应组员"。传统实现里，谁当"汇总人"会影响加法顺序，结果有微小差异。新实现先所有人交换数据，再按 rank 0→1→2... 固定顺序加，谁当汇总人都一样。
- **对你有什么影响**：开 `VLLM_BATCH_INVARIANT=1` 时，多卡推理结果完全可复现，RL 训练 reward 不再抖动。

### 13. [Bugfix][Spec Decode][PP] Keep the target input embedding on the last PP stage for drafters
- **代码层面**：改 `.buildkite/test_areas/spec_decode.yaml`、`docs/features/speculative_decoding/README.md`、`tests/models/test_registry.py`（删掉 `test_registry_may_use_target_embed`）、`tests/v1/e2e/spec_decode/test_mtp_parallel_load.py`，核心在 `vllm/model_executor/models/mimo_mtp.py` 和 `model_loader/utils.py`。PP 场景下，如果 drafter 自己没有 input embedding，最后一个 PP stage 要保留 target 的 embedding 供 drafter 用。
- **新手概念课堂**：流水线并行像工厂流水线，每段卡只做一道工序。drafter（小模型）被整个放在最后一段，但它可能"借用"大模型的词嵌入层。以前这个借用逻辑在 PP 下没接上，drafter 拿不到 embedding 就崩了。
- **对你有什么影响**：PP + 投机解码组合现在能正常跑，长上下文 + 高吞吐场景多了一个强力选项。

### 14. [Bugfix][Model] Preserve Dynamic NTK base below the trained context length
- **代码层面**：新增 `tests/model_executor/layers/test_dynamic_ntk_rope.py`，改 `tests/models/language/pooling/test_nomic_max_model_len.py`，核心在 `dynamic_ntk_scaling_rope.py`。逻辑改为：只有 `max_position_embeddings > max_trained_positions` 时才缩放 base，否则用原始 base。
- **新手概念课堂**：Dynamic NTK 像"望远镜的变焦"——看远处才拉长焦距，看近处拉长反而糊。训练长度内用原始 base，超出才缩放。
- **对你有什么影响**：用 Nomic 等支持 Dynamic NTK 的模型时，短文本的 embedding 质量不再被错误缩放污染。

### 15. [Spec Decode] Run bfloat16 DFlash drafts in bfloat16 next to a float16 target
- **代码层面**：改 `tests/v1/e2e/spec_decode/acceptance_rates/dflash/test_dflash.py`（新增 `QWEN3_5_4B_DFLASH2_FP16_TARGET`，`dtype="float16"`）、`tests/v1/spec_decode/test_draft_attention_backend_override.py`，核心在 `vllm/v1/worker/gpu/spec_decode/dflash/speculator.py`。draft 模型保持自己的 bf16 dtype，不再被强制转成 target 的 fp16。
- **新手概念课堂**：bf16 转 fp16 会溢出（fp16 最大值约 65504，bf16 能表示更大范围）。draft 模型本来是 bf16 训练的，硬转 fp16 后输出全是 inf，投机解码永远猜不中。
- **对你有什么影响**：用 fp16 target + bf16 draft 的组合时，投机解码接受率恢复正常，加速效果回来。

### 16. [Rust Frontend] Add TLS certificate hot-reload (`--enable-ssl-refresh`)
- **代码层面**：改 `rust/Cargo.lock`（新增 `inotify`、`kqueue` 等文件监听依赖）、Rust frontend 源码，新增 `--enable-ssl-refresh` 参数。开启后监听证书文件变化，自动重新加载 TLS 配置，无需重启服务。
- **新手概念课堂**：TLS 证书像"身份证"，到期要换。传统做法是换证后重启服务（服务中断）；热重载像"换证不换人"，服务不停。
- **对你有什么影响**：生产环境证书轮换不再需要停机窗口，运维体验大幅提升。

### 17. [Rust Frontend] Export standard process metrics on /metrics
- **代码层面**：改 `rust/src/metrics/Cargo.toml`（Linux 下加 `rustix` 依赖）、新增 `rust/src/metrics/src/process.rs`（219 行），从 `/proc` 读取 CPU 时间、内存、启动时间、文件描述符数，按 Prometheus `ProcessCollector` 标准命名导出。
- **新手概念课堂**：Prometheus 有一套"标准进程指标"命名规范（如 `process_cpu_seconds_total`），Grafana 有现成面板。Rust frontend 以前不导出这些，监控面板是空的。
- **对你有什么影响**：用 Rust frontend 时，Grafana 现成的进程监控面板直接能用，不用自己写 exporter。

### 18. [Doc] Document peer-to-peer weight loading and RL rollout fault tolerance
- **代码层面**：新增 `docs/features/peer_weight_loading.md`（110 行），改 `docs/features/initialized_snapshots.md` 加交叉引用。文档介绍 `--load-format modelexpress`：通过 NIXL（UCX/RDMA）从健康 peer 拉权重，支持 TP/PP/EP，权重传输在 `/health` 绑定前完成，保证原子就绪。
- **新手概念课堂**：传统扩容像"每台新机器都去仓库搬货"（共享存储瓶颈）；P2P 加载像"从隔壁已经开张的店直接调货"（RDMA 直读 GPU 显存），仓库压力大减。
- **对你有什么影响**：大规模多副本部署时，扩容和故障恢复速度大幅提升，存储带宽不再是瓶颈。

### 19. [Bugfix][Transformers] Preserve EAGLE3 auxiliary hidden states
- **代码层面**：改 `vllm/model_executor/models/transformers/base.py` 的 `_record_layer_output`，把 `self._aux_hidden_states.append(hidden_states)` 改成 `append(hidden_states.clone())`。
- **新手概念课堂**：后续的 fused layer 可能原地修改同一块显存。不 clone 就像"拍照不存底片，只存了相机屏幕"——屏幕被下一张覆盖，照片就没了。EAGLE3 需要多层 hidden states 做辅助训练，被覆盖就丢了。
- **对你有什么影响**：EAGLE3 投机解码训练/推理时，辅助 hidden states 不再被静默污染，接受率更稳定。

### 20. [Recipe][ROCm] DeepSeek-V4.1-Flash MI355X AgentX PD disaggregation over Mooncake
- **代码层面**：改 `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml`，新增 `mi355x_agentx_pd` preset（约 270 行）：DEP2 prefill + DEP8 decode，Mooncake RDMA 传 KV，ATOMesh 路由，MXFP4 indexer、block size 128、AITER 稀疏 MLA、per-tensor fp8 KV cache。
- **新手概念课堂**：PD 分离（Prefill-Decode disaggregation）像"餐厅分前厅后厨"——prefill 是备菜（计算密集），decode 是上菜（访存密集），分开部署各自优化。Mooncake 是 KV cache 传输层，RDMA 直传不落盘。
- **对你有什么影响**：AMD MI355X 用户有了官方验证的 DeepSeek-V4.1-Flash 生产部署配方，照着 YAML 就能起服务。

## sglang
## 💡 今日关键词

- **关键词：A2A 后端统一化（All-to-All 通信后端）**
  - 一句话通俗解释：MoE 模型里专家分散在不同 GPU 上，token 需要"快递"到对应 GPU 上计算，A2A 就是这套快递系统；今天社区在把各种快递公司（DeepEP、NIXL、Ascend）的接口行为统一。
  - 为什么社区在关注：Commit 3 把"scattered A2A 判断"从枚举几个后端改成 `not is_none()`，说明 A2A 后端数量在快速膨胀，维护者开始用"默认即分散"的保守策略。这代表 MoE 分布式推理已经从"支持一两个后端"进入"后端生态化"阶段。
  - 对新手意味着什么：如果你在学分布式推理，MoE + A2A 是当前最热的方向之一，理解"token 在 rank 间怎么流动"比背 API 更有价值。

- **关键词：量化后端兼容性（FP4 / MXFP4 / W4A16 / NVFP4）**
  - 一句话通俗解释：把模型权重压成 4bit 甚至更低精度来省显存，但不同 GPU 硬件支持的"压缩格式"不一样，需要 fallback 路径。
  - 为什么社区在关注：Commit 8（gfx942 无 FP4 硬件，走 W4A16 上采样）、Commit 16（SM90 反量化 fallback 的 reshape bug）都在说明：新量化格式落地时，"老硬件怎么优雅降级"是高频 bug 来源。
  - 对新手意味着什么：量化不只是"调个参数"，你需要理解硬件代际差异（SM90 vs SM100、gfx942 vs gfx950），这是当前推理工程师的硬技能。

- **关键词：torch.compile 与 Triton kernel 的 stride 契约**
  - 一句话通俗解释：编译模式下，Triton kernel 拿到的 tensor 可能是"视图"，而 kernel 里写死的 stride 假设会失效，导致算错。
  - 为什么社区在关注：Commit 6（KDA 在 compile 下强制 contiguous）、Commit 20（out_lse 用自己 stride 而非 recv_lse 的）都是同一类"stride 契约"问题。说明 torch.compile 普及后，kernel 作者必须显式处理布局。
  - 对新手意味着什么：写 Triton kernel 时，"这个 tensor 一定 contiguous 吗"必须成为你的条件反射。

- **关键词：CUDA Graph 与异步生命周期管理**
  - 一句话通俗解释：CUDA Graph 把一串 kernel 录下来重放以省启动开销，但录进去的"临时缓冲区"如果提前被释放，重放时就会读到垃圾数据。
  - 为什么社区在关注：Commit 15（pinned host buffer 用 event fence 保命）、Commit 12（padded chunk table 跳过无效块）都是 CUDA Graph 场景下的经典坑。
  - 对新手意味着什么：CUDA Graph 是高性能推理的必选项，但"生命周期"和"padding"两个坑几乎人人踩一遍。

- **关键词：测试即文档（回归测试密度上升）**
  - 一句话通俗解释：今天 20 个 commit 里超过一半附带新增测试文件，且测试注释写得像小论文。
  - 为什么社区在关注：Commit 12、13、16、17、18、19 都新增了专门的回归测试，说明项目进入"稳定性优先"阶段，修 bug 必须带测试。
  - 对新手意味着什么：读这些测试是学项目架构最快的路径——它们精确描述了"期望行为"。

## 🧪 重要知识点 & 动手实验

- **知识点 1：Triton kernel 的 stride 陷阱（来自 Commit 20 & 6）**
  - **是什么**：Triton kernel 里手动算地址 `ptr + batch_idx * stride_B + head_idx * stride_H`，如果 stride 取错了来源（比如拿输入 tensor 的 stride 去写输出 tensor），就会越界或错位写。
  - **为什么重要**：真实场景里，输出 tensor 往往是新分配的 contiguous 内存，而输入可能是 transpose 后的视图。Commit 20 的 bug 就是 `out_lse` 用了 `recv_lse` 的 stride，当 `recv_lse` 非连续时写错位置。不懂这个，你的 kernel 在"输入恰好连续"时测试全过，一上生产就崩。
  - **动手试试**：
    ```python
    import torch
    # 构造一个非连续的 recv_lse：形状 (N, B, H)，但 stride(1) != H
    raw = torch.randn(2, 8, 4)          # (N, H, B)
    recv = raw.transpose(1, 2)          # (N, B, H) 非连续
    print("recv.stride() =", recv.stride())   # 期望 (32, 1, 8) 之类
    out = torch.empty(4, 8)             # (B, H) 新分配，contiguous
    print("out.stride() =", out.stride())     # (8, 1)
    # 对比：用 recv 的 stride 去写 out 会怎样？
    b, h = 2, 3
    wrong_off = b * recv.stride(1) + h * recv.stride(2)
    right_off = b * out.stride(0) + h * out.stride(1)
    print("wrong_off =", wrong_off, " right_off =", right_off)
    ```
  - **预期结果**：你会看到 `wrong_off != right_off`，直观理解为什么"输出必须用输出自己的 stride"。进一步可以读 `test_dcp_lse_combine.py` 里 `test_non_contiguous_recv_lse_return_lse` 的断言。

- **知识点 2：MoE 的 A2A 后端与 DP-local 行读取（来自 Commit 3）**
  - **是什么**：MoE 推理时 token 会被 dispatch 到持有对应专家的 rank。捕获"路由专家"统计时，必须读"本 DP rank 自己的行"，而不是全局行，否则统计全乱。
  - **为什么重要**：Commit 3 把判断从"只认 DeepEP 家族"改成"任何非 none 的 A2A 后端都算分散"，并新增 NIXL 后端的测试。这类 bug 不会让程序崩溃，只会让监控数据悄悄错掉——最难排查的一类。
  - **动手试试**：
    ```python
    # 概念验证：模拟两个 DP rank 的 token 行
    import torch
    dp_size, tokens_per_rank, hidden = 2, 4, 8
    # 每个 rank 只应读自己那 4 行
    full = torch.arange(dp_size * tokens_per_rank).view(dp_size, tokens_per_rank)
    print("rank0 应读:", full[0].tolist())   # [0,1,2,3]
    print("rank1 应读:", full[1].tolist())   # [4,5,6,7]
    # 错误做法：所有 rank 都读 full[0] → 统计重复
    ```
  - **预期结果**：理解"DP-local rows"概念后，再去看 `routed_experts.py` 里 `_is_scattered_a2a_backend()` 的一行改动，会有"原来如此"的感觉。可以试着跑 `test_routed_experts_dp_readback.py`（需要多卡）。

- **知识点 3：量化 fallback 的 reshape 正确性（来自 Commit 16）**
  - **是什么**：NVFP4 把每 16 个元素共享一个 block scale。反量化时要先把 float 值 reshape 成 `(..., n//16, 16)`，再把 scale 广播到最后一维。`unsqueeze(-1)` 和 `reshape(b, m*n//16, 1)` 在形状对齐时结果相同，但在 batch 维度存在时可能出错。
  - **为什么重要**：这类 bug 在 SM100 上有硬件 kernel 不会触发，只在 SM90 fallback 路径暴露。不懂"广播形状"就会写出"只在部分硬件上错"的代码。
  - **动手试试**：
    ```python
    import torch
    b, m, n = 3, 2, 32
    vals = torch.randn(b, m * n // 16, 16)
    scales = torch.randn(b, m * n // 16)
    # 正确：reshape 成 (b, m*n//16, 1) 再广播
    ok = (vals * scales.reshape(b, m * n // 16, 1)).view(b, m, n)
    # 错误：unsqueeze(-1) 在 1D 时等价，但若 scales 形状是 (b, x) 则广播到 (b, x, 1) 也可能"碰巧对"
    print("ok.shape =", ok.shape)   # (3, 2, 32)
    ```
  - **预期结果**：跑通后去读 `test_fp4_kv_cache_quant_method.py` 新增的 `TestNVFP4KVQuantizeUtilSM90Dequantize`，它用 `torch.testing.assert_close(..., rtol=0, atol=0)` 做逐位比对——这就是"fallback 路径必须和参考实现完全一致"的工程标准。

- **知识点 4：CUDA Graph 下的缓冲区生命周期（来自 Commit 15）**
  - **是什么**：`cudaMemcpyAsync` 是异步的，CPU 发起后立即返回，但 GPU 可能还没读完源内存。如果此时 Python 对象被 GC 回收，pinned host buffer 被归还给分配器复用，拷贝就会读到脏数据。
  - **为什么重要**：Commit 15 用 `torch.cuda.Event` 记录"拷贝完成"事件，在事件 query 返回 True 之前一直持有 buffer 引用。这是 CUDA 异步编程的经典模式，几乎所有高性能推理框架都会遇到。
  - **动手试试**：
    ```python
    import torch
    # 模拟：pinned buffer + 异步拷贝 + 提前释放
    pin = torch.empty(1024, dtype=torch.uint8, pin_memory=True)
    gpu = torch.empty(1024, dtype=torch.uint8, device="cuda")
    gpu.copy_(pin, non_blocking=True)   # 异步 H2D
    ev = torch.cuda.Event(); ev.record()
    del pin                              # 危险：若无 fence，可能被复用
    ev.synchronize()                     # 正确做法：等事件完成再释放（或持有引用）
    print("copy done, gpu sum =", gpu.sum().item())
    ```
  - **预期结果**：单次运行看不出问题（因为分配器可能没立刻复用），但理解"event fence"模式后，你就掌握了 Commit 15 里 `_retain_pin_buffer` 的设计意图：用 `deque` 按 stream 持有 `(event, buffer)`，每次调用时清理已完成的事件。

- **知识点 5：新增测试即学习入口（来自 Commit 12/13/17/18/19）**
  - **是什么**：今天多个 commit 附带完整的新测试文件，且测试 docstring 写明了"为什么这个 bug 会发生"。
  - **为什么重要**：新手读源码容易迷路，但读测试能快速知道"这个模块的契约是什么"。例如 Commit 12 的 `test_fla_padded_chunk_tables.py` 用 6 种长度组合（`[1]`, `[BT]`, `[BT+1]`, `[200]`, 混合 batch）验证 padding 不影响结果。
  - **动手试试**：
    ```bash
    # 挑一个 CPU 可跑的测试（无需 GPU）
    cd sglang
    python -m pytest test/registered/unit/debug_utils/test_decode_log_parser.py -v
    python -m pytest test/registered/unit/models/test_deepseek_vl2.py -v
    ```
  - **预期结果**：你会看到测试通过，并能在 30 行内理解"decode log 解析器要兼容行尾无逗号"和"identity projector 必须初始化 self.layers"这两个修复。建议把这两个测试文件当作"如何写回归测试"的模板。

## 🔥 重要更新

- **Commit 3（A2A 后端统一读取 DP-local 行）**：影响面最广的修复之一。所有非 DeepEP 的 A2A 后端（含 NIXL、Ascend）此前可能读到错误 rank 的行，导致路由专家统计失真，且不会报错。新增 NIXL 测试意味着 NIXL 后端进入正式支持序列。
- **Commit 8（gfx942 上启用 MiniMax-M3.1-Flash-Quark-MXFP4）**：AMD CDNA3 没有 FP4 硬件，通过 W4A16 上采样路径让新模型能在老卡上跑，同时严格校验 SwiGLU 变体（clamp 必须配 alpha），避免"静默算错"。
- **Commit 11（并行启动 scheduler 进程）**：把大参数通过 pipe 传给子进程，避免 `mp.Process.start()` 被 pipe buffer 阻塞，多卡启动时间显著缩短——这是"启动慢"用户的直接体感改善。
- **Commit 15（pinned buffer 生命周期 fence）**：修复 PP 多 microbatch / overlap 调度下 H2D 拷贝读到被复用 buffer 的隐蔽 bug，属于"不修就偶发 NaN/乱码"的级别。

## 📋 逐条解读

### 1. [Feat] openai: Serve Qwen4 thinking kwargs, control-token text and tool-call errors
- **代码层面**：改 `protocol.py` 的 `ChatCompletionRequest` 和 `ResponsesRequest`。把 `normalize_reasoning_inputs` 从 `mode="before"` 改成 `mode="wrap"`，这样能拿到构造后的 request 对象，往私有属性 `_enable_thinking_from_effort` 和 `_inline_reasoning_open` 上写标记；同时把 `chat_template_kwargs` 的拷贝从"直接改原 dict"改成"先 `dict()` 复制再改"，避免污染调用方数据。
- **新手概念课堂**：Pydantic 的 `before` 校验器只能看到原始 dict，`wrap` 校验器能包住整个构造过程，像"安检员"从"只看行李"升级成"全程陪同"。
- **对你有什么影响**：用 OpenAI 兼容接口调 Qwen4 时，`reasoning_effort` 参数能正确映射到 `enable_thinking`，且不会覆盖用户显式传入的 `chat_template_kwargs`。

### 2. [Perf] dsv41-flash: Reuse Indexer key tiles for masked verification scoring on Hopper
- **代码层面**：`fp4_indexer.py` 里删掉 `candidate_mask is None` 的快速路径限制，把 `candidate_mask` 和 `mask_stride` 传进 Triton kernel，新增 `HAS_MASK` 编译期常量；kernel 内 `visible = visible & tl.load(mask + ...)` 把 mask 合并进可见性判断。
- **新手概念课堂**：原来只有"无 mask"时才走快速 grouped kernel，有 mask 就退回慢路径。现在把 mask 作为编译期开关塞进同一个 kernel，等于"给高速公路加了个可选的收费站"，不用另修一条路。
- **对你有什么影响**：Hopper 上带 mask 的验证打分（speculative decoding 场景）变快，测试新增 `masked=True/False` 两组参数保证两条路径都对。

### 3. [Fix] routed-experts: Read DP-local rows for every A2A backend
- **代码层面**：`routed_experts.py` 的 `_is_scattered_a2a_backend()` 从 `backend.is_deepep() or is_deepep_v2() or is_ascend_ops()` 改为 `not backend.is_none()`；测试新增 NIXL 后端用例，并设置 `UCX_NET_DEVICES=lo` 等环境变量让单机双卡用 loopback 通信。
- **新手概念课堂**：A2A（All-to-All）像"快递分拣中心"，token 被送到持有专家的 GPU。统计"哪些专家被路由到"时，必须读"本 DP rank 负责的那批 token 行"，而不是全局行——否则像"每个分拣员都统计全公司的包裹"。
- **对你有什么影响**：使用 NIXL / Ascend 等非 DeepEP 后端时，路由专家监控数据不再错乱；测试覆盖更全。

### 4. [Test] [NPU] deepseek_v4_flash: Keep the W8A8 16P GPQA KV pool above max_tokens
- **代码层面**：NPU 精度测试里 `--mem-fraction-static` 从 0.59 提到 0.62；`setUpClass` 里新增请求 `/server_info` 读取 `token_capacity`，断言 `token_capacity > max_tokens + 1024`，否则直接报错并提示调参。
- **新手概念课堂**：KV pool 是"给模型记笔记的草稿纸"，`max_tokens=125000` 意味着每张草稿纸至少要能写 12.5 万字。草稿纸不够大时，服务器不是"写小字"，而是直接拒绝请求（HTTP 400），测试就静默得 0 分。
- **对你有什么影响**：跑 NPU 精度测试时，配置错误会立刻报出真实原因，而不是"跑完得 0 分一脸懵"。

### 5. [Perf] lora: Direct read-modify-write in fused_moe_lora_expand to drop b_intermediate_cache1
- **代码层面**：`fused_moe_lora_kernel.py` 新增 `ADD_TO_OUTPUT` 编译期开关，expand 阶段不再写中间缓存 `b_intermediate_cache1`，而是直接 `tl.load` 目标切片、转 fp32 相加、再存回；新增 `_assert_direct_add_output` 校验输出布局（stride、offset 范围）。
- **新手概念课堂**：原来流程是"算完先放中转站（cache1），再搬到目的地（output）"，现在"直接送货上门"。注释特别强调必须"先 round 到输出 dtype 再 fp32 相加"，否则和旧路径 bitwise 不一致——这是数值可复现性的细节。
- **对你有什么影响**：LoRA + MoE 推理省一块中间显存，且结果与旧实现逐位一致（有测试保证）。

### 6. [Fix] kda: Launch KDA Triton kernels on contiguous storage under torch.compile
- **代码层面**：`kda.py` 和 `fused_sigmoid_gating_recurrent.py` 加 `if torch.compiler.is_compiling(): t = t.contiguous()`；`causal_conv1d_triton.py` 新增 `_is_dense` / `_launch_storage`，用 `guard_or_false` 判断 stride 是否可证连续，必要时 `transpose(-1,-2)` 拿到底层连续存储。
- **新手概念课堂**：torch.compile 可能把"视图"复制成连续 buffer，但 kernel 里 trace 时读到的 stride 还是旧的，就像"导航用旧地图找新修的路"。解决方法是"要么强制连续，要么找到真正的底层存储"。
- **对你有什么影响**：开启 torch.compile 跑 KDA / GDN / Mamba 时不再算错；`guard_or_false` 的用法是处理 unbacked symint 的教科书示例。

### 7. [Fix] [NVIDIA] vision: Keep padded image batches aligned with cu_seqlens in Triton and FA3
- **代码层面**：`vision.py` 新增 `_padded_batch_layout`，检测"cu_seqlens 不是均匀 padding"的情况（如 Idefics2/MiniCPM-V），返回 padded 偏移和真实长度；FA3 路径通过 `_is_fa3_supported` 决定是否走新逻辑。
- **新手概念课堂**：varlen attention 期望"packed"输入（所有图片首尾相接），但有些模型送的是"padded batch"（每张图占固定长度块，短的补零）。直接按 packed 读会"串行"——第 2 张图读到第 1 张图的 padding。
- **对你有什么影响**：MiniCPM-V / Idefics2 类模型的多图推理不再错位；新增 `padded` 分支不影响原有 packed 路径。

### 8. [Fix] [AMD] quark: enable MiniMax-M3.1-Flash-Quark-MXFP4 on gfx942
- **代码层面**：`quark_w4a4_mxfp4_moe.py` 里 `_use_triton_w4a16` 增加 `or _arch == "gfx942"`；新增 `_clamped_swiglu_oai` 实现带 clamp 的 SwiGLU-OAI；严格校验 `gemm1_beta=1`、clamp 必须配 alpha、且禁止与 A2A 后端同用。
- **新手概念课堂**：gfx942（MI300 系列）没有 FP4 硬件单元，只能把 FP4 权重"上采样"成 bf16 再算。SwiGLU-OAI 是 gpt-oss/MiniMax 的特殊激活（带 clamp 和 +1 偏置），普通 SwiGLU 会算错。
- **对你有什么影响**：AMD MI300 上能跑 MiniMax-M3.1-Flash 的 MXFP4 量化版；配置错误会在加载时立刻报错，而不是推理中途崩。

### 9. [Refactor] vision: Share the Qwen-VL patch layout helpers between SRT and diffusion
- **代码层面**：`qwen2_5vl_vision.py` 删掉本地 `_vision_position_ids` / `_vision_window_index` 实现，改为从 `sglang.srt.models.utils` 导入 `compute_cu_seqlens_from_grid_numpy` / `vision_position_ids` / `vision_window_index`。
- **新手概念课堂**：同一套"图像切 patch 后怎么排位置"的逻辑，SRT（推理）和 diffusion（生成）两边各写一份，容易改一处漏一处。抽到公共 utils 是典型的"DRY 重构"。
- **对你有什么影响**：Qwen-VL 系列在两条产品线上的位置编码行为一致，减少"同一个模型两边结果不同"的诡异 bug。

### 10. [Perf] [AMD] linear-attn: Add a fused FlyDSL GDN prefill backend
- **代码层面**：`gdn_backend.py` 把 `FlyDSLGDNKernel()` 换成 `create_flydsl_gdn_kernel(ssm_state_dtype)`；`init_forward_metadata` 用 `logical_forward_mode` 替代 `forward_mode` 判断是否构建 prefill schedule；`gdn_flydsl.py` 新增 `_load_aiter_fused_gdn`（延迟导入 aiter 的 fused kernel）和 `_fill_track_state_from_h`。
- **新手概念课堂**：GDN（Gated Delta Net）是线性注意力的一种，prefill 阶段要处理整段序列。FlyDSL 是 AMD 的 kernel DSL，把多个小 kernel 融合成一个减少启动开销。`logical_forward_mode` vs `forward_mode` 的区分是为了处理"DP attention padding 把 decode 标成 extend"的边界情况。
- **对你有什么影响**：AMD gfx95 + AITER 环境下 GDN prefill 更快；不支持时优雅回退到 Triton kernel。

### 11. [Perf] engine: Start scheduler processes in parallel
- **代码层面**：`engine.py` 的 `_launch_scheduler_processes` 把 `mp.Pipe(duplex=prelaunch_dp_schedulers)` 改成 `duplex=True`，所有进程统一用 `run_scheduler_process_with_init_pipe` 启动，大参数（`server_args` 等）通过 pipe 在 `start()` 之后再发；新增 `_send_scheduler_args` 集中发送。
- **新手概念课堂**：`mp.Process.start()` 会把参数 pickle 进子进程，如果参数大于 pipe buffer（约 64KB），`start()` 会阻塞直到子进程开始读——于是 N 个进程串行启动。改成"先启动空壳进程，再通过 pipe 发参数"，就能并行启动。
- **对你有什么影响**：多卡 / 多 TP 场景下引擎启动时间缩短，尤其是 `server_args` 很大的配置。

### 12. [Perf] [NVIDIA] fla: Skip padded chunks in chunk_o and recompute_w_u
- **代码层面**：`chunk_o.py` 的 `chunk_fwd_kernel_o` 和 `wy_fast.py` 的 `recompute_w_u_fwd_kernel` 开头加 `if i_t * BT >= T: return`，跳过 CUDA Graph 固定容量表里超出序列长度的 padding chunk；新增 311 行测试覆盖 6 种长度组合 + capture 重放。
- **新手概念课堂**：CUDA Graph 需要固定形状，所以 chunk 表会被 padding 到固定容量，尾部填的是"序列 0 末尾之后的一个 chunk"。这些行没有 token，kernel 里 mask 掉本来也写不出东西，但白白消耗算力。直接 `return` 是最省的做法。
- **对你有什么影响**：breakable prefill CUDA Graph 场景下 GDN extend 略快；测试保证 padding 不影响输出和 recurrent state。

### 13. [Fix] gemm/marlin: Fix race on the shared group scale slot
- **代码层面**：`marlin_template.h` 里 `fetch_scales_to_registers` 和 zero-point 读取逻辑，原来用 `(group_blocks / thread_k_blocks) * (pipe / (group_blocks / thread_k_blocks))` 算 shared memory stage 偏移，现在改成"只有 group 起始 tile 才读"（`pipe % (group_blocks / thread_k_blocks) == 0`），偏移直接用 `pipe`。
- **新手概念课堂**：当一个量化 group 跨多个 K tile 时，多个 tile 共享同一个 shared memory scale 槽位，而 `fetch_to_shared()` 会在 group 中途重新填充这个槽——如果非起始 tile 也去读，就会读到"下一组"的 scale，产生 race。
- **对你有什么影响**：GPTQ/AWQ Marlin 量化在 group_size 跨 tile 时结果正确；新增测试 `test_gptq_marlin_gemm_group_spans_two_k_tiles` 保证 bit-identical。

### 14. [Fix] attention: Wait for HiCache loads before DSA KV prefetch and avoid MegaMoE deadlocks
- **代码层面**：`moe/utils.py` 新增 `runs_persistent_kernel()`（MegaMoE / FlashInfer MegaMoE 返回 True）；`dsa_cache_layer_split.py` 的 `prefetch_kv_buffer` 去掉外部传入的 `layer_transfer_counter` / `layer_transfer_idx` 参数，改为内部用 `self.layer_transfer_counter.wait_until(local_idx)`，确保 HiCache 加载完成后再广播。
- **新手概念课堂**：MegaMoE 是"常驻 kernel"——整个 grid 一直占着 GPU 并在 kernel 内跨 rank 同步，如果同时另一个 stream 发起 collective，就会死锁。HiCache 是 KV 缓存的分层加载，prefetch 必须等它完成才能读。
- **对你有什么影响**：使用 HiCache + DSA + MegaMoE 的组合时不再偶发死锁；prefetch 逻辑更内聚。

### 15. [Fix] dsv4: Fence CompressorPrefillPlan pinned host buffer lifetime until H2D copy completes
- **代码层面**：`compress.py` 新增 `_retain_pin_buffer`，用 `torch.cuda.Event` 记录拷贝完成事件，按 `(device_index, stream_ptr)` 维护 `deque[(event, tensor)]`，每次调用时清理已完成的条目；`generate()` 里在 planner 返回后调用它。
- **新手概念课堂**：pinned host buffer 是"锁在内存里不被换出的草稿纸"，`cudaMemcpyAsync` 发起后 CPU 立刻返回，但 GPU 还没读完。如果此时 Python 把 buffer 释放回分配器，另一线程（如 HiCache I/O）可能复用它，拷贝就读到脏数据。
- **对你有什么影响**：PP 多 microbatch / overlap 调度下不再偶发输出乱码；无 host sync，性能无损。

### 16. [Fix] quantization: Reshape NVFP4 block scales in the SM90 dequantize fallback
- **代码层面**：`kvfp4_tensor.py` 的 `dequantize` 里 `block_scales.float().unsqueeze(-1)` 改成 `.reshape(b, m * n // 16, 1)`。
- **新手概念课堂**：NVFP4 每 16 个元素一个 block scale。`unsqueeze(-1)` 在 1D 时和 `reshape(..., 1)` 等价，但当 `block_scales` 形状是 `(b, x)` 时，`unsqueeze` 得到 `(b, x, 1)` 也能广播——只是"碰巧对"。显式 `reshape` 让形状契约清晰，且修复了某些 batch 形状下的广播错位。
- **对你有什么影响**：SM90 上 NVFP4 KV cache 反量化结果正确；新增测试用 `rtol=0, atol=0` 逐位比对。

### 17. [Fix] playground: Honor request count and index zero during dump replay
- **代码层面**：`replay_request_dump.py` 里 `if args.idx:` 改成 `if args.idx is not None:`（修复 `--idx 0` 被当成 falsy 忽略）；`records = records[args.req_start:]` 改成 `del records[:args.req_start]` + `del records[args.req_number:]`（真正生效 `--req-number`）；新增负数校验。
- **新手概念课堂**：Python 里 `0` 是 falsy，`if args.idx:` 会跳过 `--idx 0`。这是经典"truthiness"陷阱。另外原来 `--req-number` 参数根本没被使用，属于"参数存在但无效"。
- **对你有什么影响**：回放请求 dump 时能精确选择"从第 N 条开始的 M 条"和"第 0 条"，调试更可控。

### 18. [Fix] debug_utils: Parse decode logs that end with the queue count
- **代码层面**：`log_parser.py` 的正则 `r"#queue-req:\s*(?P<queue_req>\d+),"` 改成 `r"#queue-req:\s*(?P<queue_req>\d+)(?:,|$)"`，兼容行尾无逗号的情况。
- **新手概念课堂**：日志格式会随版本变化（有时后面还有 `est. decode TFLOPS/s` 指标，有时没有），正则必须兼容"行尾即结束"和"逗号后还有内容"两种情况。
- **对你有什么影响**：日志解析器不再漏掉"queue-req 在行尾"的日志行；新增测试覆盖两种格式。

### 19. [Fix] deepseek_vl2: Initialize self.layers for identity projector
- **代码层面**：`deepseek_vl2.py` 里 `if config.projector_type == "identity": modules = nn.Identity()` 改成 `self.layers = nn.ModuleList([nn.Identity()])`。
- **新手概念课堂**：`forward` 里大概会遍历 `self.layers`，但 identity 分支只赋了局部变量 `modules`，`self.layers` 根本没定义——一调用就 `AttributeError`。`nn.ModuleList([nn.Identity()])` 保证 `self.layers` 存在且行为等价。
- **对你有什么影响**：DeepSeek-VL2 的 identity projector 配置能正常推理；新增 CPU 单测覆盖 identity 直通和未知类型报错。

### 20. [Fix] kernels: use out_lse strides in dcp_lse_combine_triton
- **代码层面**：`dcp_kernels.py` 的 `_dcp_lse_combine_kernel` 里 `out_lse_offset = batch_idx * recv_lse_stride_B + head_idx * recv_lse_stride_H` 改成 `batch_idx * tl.num_programs(1) + head_idx`（因为 `out_lse` 是新分配的 contiguous `(B, H_local)`，grid 就是 `(B, H_local)`）。
- **新手概念课堂**：写输出时用输入的 stride 是经典错误。`out_lse` 是 contiguous，`stride(0) == H_local == tl.num_programs(1)`，直接用 grid 维度算偏移最简单也最安全。
- **对你有什么影响**：`recv_lse` 非连续（如 transpose 视图）时 DCP LSE 合并结果正确；新增测试 `test_non_contiguous_recv_lse_return_lse` 专门构造非连续输入验证。

---
> 🤖 Generated by [daily-llm-tracker](https://github.com/ball-out-of-tune/daily-llm-tracker)