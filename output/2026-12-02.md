# 🚀 vLLM & SGLang 每日更新 — 2026-12-02

> 自动生成于 2026-12-02 23:20 UTC | AI 解读: ✅ 含代码解读

## vllm
## 💡 今日关键词（放在最前面！）

- **关键词：AMD ROCm / AITER 生态大爆发**
  - 一句话通俗解释：AITER 是 AMD 官方为自家 GPU 写的高性能算子库，今天有 4 个 commit 都在把 vLLM 的注意力/MoE 计算切到 AITER 上。
  - 为什么社区在关注：NVIDIA 之外，AMD 的 MI300/MI350 已经能跑大模型推理，vLLM 正在疯狂补齐 ROCm 路径上的性能短板。这说明"异构计算"不再是口号，而是真金白银的工程投入。
  - 对新手意味着什么：如果你只会 CUDA，现在补一手 ROCm/HIP 知识，就是稀缺人才。AMD 的软件栈正处于"野蛮生长"期，参与门槛低、机会多。

- **关键词：推测解码（Speculative Decode）的正确性修复**
  - 一句话通俗解释：让一个"小模型"先猜几个 token，大模型再批量验证，从而加速生成。今天有两个 commit 在修它的边界 bug。
  - 为什么社区在关注：推测解码是当前推理加速的"标配"，但正确性 bug 极其隐蔽——比如 draft 模型词表比 target 小的时候，会悄悄丢掉 target 独有的 token。
  - 对新手意味着什么：这是学习"概率分布对齐""采样正确性"的绝佳案例，比单纯调参有意思得多。

- **关键词：量化（Quantization）与批不变性（Batch Invariance）**
  - 一句话通俗解释：量化是把 FP16 权重压成 INT4/FP8 省显存；批不变性是指"同样的输入，不管 batch 多大，输出必须逐位相同"。
  - 为什么社区在关注：前者是降本刚需，后者是"可复现性"和"评测公平性"的刚需。今天 Humming 内核同时支持两者，是工程上的漂亮结合。
  - 对新手意味着什么：理解"数值确定性"是进阶必经之路，很多线上疑难 bug 都源于此。

- **关键词：Transformers 后端 FX 追踪（Tracing）**
  - 一句话通俗解释：vLLM 现在能直接加载 HuggingFace Transformers 的模型，靠"追踪"把模型的计算图拆开，再塞进 vLLM 的融合算子。
  - 为什么社区在关注：今天有 3 个 commit 在修追踪器，说明"通用模型适配"是 vLLM 的战略方向——不用为每个新模型手写实现。
  - 对新手意味着什么：`torch.fx` 是 PyTorch 生态里被低估的技能，学会它能读懂大量推理框架的底层。

- **关键词：Mamba / 混合状态空间模型**
  - 一句话通俗解释：Mamba 是 Transformer 的挑战者，用"循环状态"代替注意力，长序列更省内存。今天有 commit 把它的状态存进 KV cache page。
  - 为什么社区在关注：纯 Transformer 在超长上下文下成本爆炸，Mamba 混合架构（如 Jamba、Falcon-Mamba）正在被工业界采用。
  - 对新手意味着什么：这是"后 Transformer 时代"的前沿方向，早入场早占坑。

## 🧪 重要知识点 & 动手实验

- **知识点 1：批不变性（Batch Invariance）与量化内核选择**
  - **是什么**：开启 `VLLM_BATCH_INVARIANT=1` 后，同一个 prompt 无论和多少条请求拼成一个 batch，输出都必须逐 bit 一致。因为浮点加法不满足结合律，不同 batch 大小会改变归约顺序，导致结果漂移。
  - **为什么重要**：线上评测、A/B 测试、回归测试都依赖"同输入同输出"。不懂这个坑，你会遇到"本地跑对了、线上跑错了"的玄学 bug。今天 commit 6 让 Humming 内核在批不变模式下被优先选用。
  - **动手试试**：
    ```bash
    # 用一个小模型对比开/关批不变性的输出
    pip install vllm
    python -c "
    from vllm import LLM, SamplingParams
    llm = LLM(model='Qwen/Qwen2.5-0.5B-Instruct', enforce_eager=True)
    p = SamplingParams(temperature=0, max_tokens=20)
    out = llm.generate(['Hello, my name is'], p)
    print(out[0].outputs[0].text)
    "
    # 再跑一次加环境变量
    VLLM_BATCH_INVARIANT=1 python -c "..."  # 同样的脚本
    ```
  - **预期结果**：普通模式下同样 prompt 多次运行可能因 batch 组成不同而微调；批不变模式下结果稳定。你会看到日志里提示选择了 batch-invariant 内核。

- **知识点 2：推测解码 + 词表不匹配的正确性**
  - **是什么**：EAGLE 用一个小 draft 模型猜 token。如果 draft 的词表比 target 小（比如 draft 只有 8193 个 token，target 有 8201 个），draft 永远猜不到 target 独有的 token，直接 argmax 就会丢概率质量。
  - **为什么重要**：这是"分布保持"的核心——正确的推测解码必须保证最终采样分布和纯 target 采样完全一致。今天 commit 10 修的就是这个。
  - **动手试试**：
    ```python
    import torch
    # 模拟：target 分布有 3 个 token 有概率，draft 只能看到前 2 个
    target_probs = torch.tensor([0.5, 0.3, 0.2])
    draft_vocab = 2
    # 错误做法：直接在截断词表上归一化
    wrong = target_probs[:draft_vocab] / target_probs[:draft_vocab].sum()
    print("错误归一化:", wrong)  # [0.625, 0.375]，概率质量被重新分配
    # 正确做法：保留 target 概率，draft 猜不到时用 target 的残差补
    print("正确应保留:", target_probs)  # 第 3 个 token 仍有 0.2 概率
    ```
  - **预期结果**：你会直观看到"截断+重新归一化"会改变分布，理解为什么必须做残差校正。

- **知识点 3：PyTorch FX 追踪与模块边界**
  - **是什么**：`torch.fx.Tracer` 会把模型 `forward` 里的操作记录成一张图。但如果某个模块不在 root 的 `submodule_paths` 里（比如全局函数被包装成 module），默认追踪器会失败。
  - **为什么重要**：vLLM 的 Transformers 后端靠追踪来识别"这是 QKV 投影、这是 attention"，才能替换成融合算子。追踪器写不好，新模型就跑不起来。
  - **动手试试**：
    ```python
    import torch, torch.nn as nn, torch.fx as fx

    class MyTracer(fx.Tracer):
        def call_module(self, module, forward, args, kwargs):
            if module not in self.submodule_paths:
                return forward(*args, **kwargs)  # 直接穿透
            return super().call_module(module, forward, args, kwargs)

    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(4, 4)
        def forward(self, x):
            return self.linear(x) + 1

    m = M()
    graph = MyTracer().trace(m)
    print(graph.code)  # 观察 call_module 节点是否出现
    ```
  - **预期结果**：你会看到生成的 Python 代码里 `linear` 被记录成 `call_module` 节点，理解 vLLM 如何"看穿"模型结构。

- **知识点 4：Mamba 状态与 KV Cache 的融合**
  - **是什么**：Mamba 没有 attention 的 K/V，而是维护一个"循环状态"。vLLM 把这个状态（含 ReplaySSM 的环形追踪器）塞进 KV cache 的 page 里，做成统一的内存管理。
  - **为什么重要**：混合模型（Transformer + Mamba）需要两套状态共存，内存布局设计不好会浪费显存或破坏连续批处理（continuous batching）。
  - **动手试试**：
    ```python
    import torch
    # 模拟一个 page 里塞多种状态：(conv, ssm, x, B, dt, trackers)
    heads, dim, dstate, ring_len = 2, 4, 8, 16
    page = [
        torch.zeros(heads, ring_len, dim),      # conv
        torch.zeros(heads, dim, dstate),        # ssm
        torch.zeros(heads, ring_len, dim),      # x
        torch.zeros(1, ring_len, dstate),       # B
        torch.zeros(heads, ring_len),           # dt
        torch.zeros(2, dtype=torch.int32),      # trackers
    ]
    print("page 总字节:", sum(t.numel() * t.element_size() for t in page))
    # 观察 trackers 放在最后，方便与前面的大块状态分离
    ```
  - **预期结果**：你能算出一个 page 的内存占用，理解为什么 commit 19 要把 dt ring 放最后（对齐/缓存友好）。

- **知识点 5：多模态输入的文件大小前置校验**
  - **是什么**：在真正解码图片/音频之前，先检查压缩后的字节数是否超过上限（默认图片 256 MiB）。避免"先下载 10 GB 再 OOM"的攻击面。
  - **为什么重要**：这是典型的"安全左移"——把校验放在最便宜的地方。不懂这个，你的服务会被恶意大文件打挂。
  - **动手试试**：
    ```bash
    # 启动一个带大小限制的 vLLM 服务
    vllm serve Qwen/Qwen2-VL-2B-Instruct \
      --media-io-kwargs '{"image": {"max_filesize_mb": 1}}'
    # 然后发一个 >1MB 的 base64 图片，观察是否返回 400
    ```
  - **预期结果**：请求被拒绝，错误信息里包含 `max_filesize_mb`，而不是等到解码阶段才崩。

## 🔥 重要更新

- **Commit 6（Humming 量化内核）**：WNA16 线性层从"每次前向都反量化"改成直接用 Humming 混合精度内核，端到端吞吐提升 1.1~3.4 倍，同时支持批不变性。这是今天对普通用户体感最明显的性能更新。
- **Commit 10（推测解码词表修复）**：修复了 draft 词表比 target 窄时丢失 target 独有 token 的 bug。这是正确性问题，影响所有用 EAGLE 且 draft/target 词表不一致的部署。
- **Commit 19（Mamba ReplaySSM 页面化）**：把 Mamba2/GDN 的环形追踪器存进 KV cache page，为推测解码下的 Mamba 混合模型铺路。架构层面的重要铺垫。
- **Commit 1（Kimi K3 专用解码路径）**：为 Kimi K3 做了 TP8×DCP8/DCP16 的低延迟解码路径，步宽扩到 480 行。这是超大 MoE 模型在 NVIDIA 上的深度定制优化。

## 📋 逐条解读

### 1. [Kimi K3][Specialized decode] Low-latency TP8 x DCP8 and DCP16 decode paths
- **代码层面**：新增测试文件 `test_k31_dsa_topk_merge_settle.py`，验证 DCP（decode context parallel）下 top-k 交换合并的"逐对 settle"和"全量 re-poll"两种策略在 16 个模拟 rank 上逐 bit 一致。核心是 `dcp_topk_merge` 模块的 kernel 行为。
- **新手概念课堂**：想象 16 个人各自手里有一叠牌（本地 top-N），要合并出全局 top-N。有人来得早有人来得晚（late ranks），"settle"就是等所有人都到齐再定结果。DCP 就是把一条长上下文切给多个 GPU 并行处理。
- **对你有什么影响**：跑 Kimi K3 这类超长上下文模型时，解码延迟更低、多卡扩展更稳。普通用户感知为"长文本生成更快"。

### 2. [Bugfix][Transformers backend] Trace through modules outside the traced module
- **代码层面**：`fx_utils.py` 里把 `_HeadTracer` 的逻辑抽成通用 `_Tracer`，让 `_AllLeafTracer` 继承它。`call_module` 遇到不在 `submodule_paths` 里的模块时直接穿透执行，而不是报错。
- **新手概念课堂**：FX 追踪像"录屏"，只录 root 模块下的子模块。如果代码里调用了一个全局的、被包装成 module 的函数（比如 `kernels` 库的 wrapper），录屏器不认识它。这个补丁让它"直接执行、不录"。
- **对你有什么影响**：更多 HuggingFace 模型能直接通过 Transformers 后端加载，不用等官方手写适配。

### 3. [KV Connector][NIXL] Make the Mamba checkpoint backoff opt-in
- **代码层面**：新增 `mamba_checkpoint_backoff` 配置项（默认 `false`），控制 prefiller 是否在最后一个 Mamba 前缀缓存 checkpoint 处停下，让 decoder 缓存该状态。同时改了兼容性哈希，push 模式下 P/D 配置不一致会被握手拒绝。
- **新手概念课堂**：P/D 分离（prefill/decode 分离）里，prefiller 算完 KV 传给 decoder。Mamba 模型有"检查点"概念，停在哪决定 decoder 能不能复用状态。默认关闭是为了不改变现有行为。
- **对你有什么影响**：多轮对话场景下，如果后续轮次直接路由到 decoder，开启这个选项能省掉重算整个历史。默认不开启，需要手动配。

### 4. [KV Offload] Register KVCR's kvcr_unserved_blocks metric
- **代码层面**：在 `kvcr/manager.py` 的 `_kvcr_metric_definitions` 里新增 `kvcr_unserved_blocks` 计数器，带 `(scope, reason)` 标签。测试参数化验证两个指标都正确命名空间化到 `vllm:` 前缀。
- **新手概念课堂**：KVCR 是 KV cache 的分层卸载（offload）组件。"unserved blocks"就是"请求了但没给到的块"，是排查卸载失败的关键指标。
- **对你有什么影响**：用 KV offload 时，Prometheus 里能看到哪些块没服务成功，便于定位远端存储问题。

### 5. [Model][Gemma4] Fuse post-attention residual add into pre-FFN RMSNorm
- **代码层面**：`gemma4.py` 和 `gemma4_mtp.py` 里把 `hidden_states + residual` 然后赋值给 residual 的两行，改成调用 `pre_feedforward_layernorm(hidden_states, residual)` 返回 `(hidden_states, residual)` 二元组。
- **新手概念课堂**：Transformer 里 residual connection 是 `x + f(x)`。融合就是让 RMSNorm 内核顺便把加法也做了，省一次显存读写。就像让快递员送快递时顺手把垃圾带下楼。
- **对你有什么影响**：Gemma4 推理略快，显存带宽压力略降。属于"无感但积少成多"的优化。

### 6. [Perf] Use Humming instead of per-forward dequantization for WNA16 linear layers
- **代码层面**：`choose_mp_linear_kernel` 在 `VLLM_BATCH_INVARIANT` 且 CUDA 时优先选 `supports_batch_invariance()` 的内核；`humming.py` 新增该能力并放宽激活类型；`compressed_tensors_wNa16.py` 改成先尝试选内核，失败且批不变时才回退到"反量化+matmul"。
- **新手概念课堂**：WNA16 是"权重 4-bit、激活 16-bit"的量化格式。以前每次前向都要把权重解压成 16-bit 再乘，浪费带宽。Humming 内核直接在混合精度下算，不用解压。
- **对你有什么影响**：跑 AWQ/GPTQ 类量化模型吞吐提升 1.1~3.4 倍。这是今天最实用的性能更新。

### 7. [Bugfix][SM120][MLA] Enable dense prefill for FlashInfer sparse MLA
- **代码层面**：`FlashInferMLASparseSM120Impl` 新增 `supports_dense_mha_prefill` 属性，条件是 `qk_rope_head_dim > 0`。测试验证 rope tail 存在时才启用 dense prefill。
- **新手概念课堂**：MLA（Multi-head Latent Attention）是 DeepSeek 的注意力变体。sparse 版本只算 top-k 位置，dense 版本算全部。SM120（Blackwell 消费级）上之前没开 dense prefill，现在按 rope 维度条件开启。
- **对你有什么影响**：在 RTX 50 系/Blackwell 上跑 DeepSeek V3.2 类模型，prefill 阶段更快。

### 8. [ROCm][Perf][Muse Spark] Run the PTPC FP8 routed experts through AITER
- **代码层面**：`muse_moe_runner.py` 里把 `MuseSparkAiterExperts` 拆成 `MuseSparkAiterFp8Experts` / `MuseSparkAiterMxfp4Experts` / `MuseSparkAiterRouteExperts`，新增 `MuseSparkQuarkFp8MoEQuantConfig`，让 FP8 路由专家走 AITER 后端。
- **新手概念课堂**：MoE（混合专家）里每个 token 只走部分专家。"PTPC"是 per-token-per-channel 量化。AITER 是 AMD 的算子库，用它替代 Triton 实现能榨干 MI 系列 GPU。
- **对你有什么影响**：AMD GPU 上跑 Muse Spark 模型的 FP8 MoE 更快。用 `--moe-backend aiter` 开启。

### 9. [Bugfix] Fix top_k_per_row_decode row ends for (B, 1) seq_lens under MTP
- **代码层面**：`top_k_per_row.cu` 里把 `seqLens.dim() == 2` 的判断改成 `seqLens.numel() == numRows`。因为 `(B, 1)` 形状虽然是 2D，但语义上是"每个请求一个长度"，不是"每个 logit 行一个长度"。
- **新手概念课堂**：MTP（multi-token prediction）一次生成多个 token，所以有 `B * next_n` 行 logits。seq_lens 可能是 `(B,)`、`(B, 1)` 或 `(B*next_n,)`。用 rank 判断会误判 `(B,1)`，用元素数才准确。
- **对你有什么影响**：开 MTP 且 seq_lens 恰好是 `(B,1)` 时，top-k 不再越界读，结果正确。

### 10. [Bugfix][Spec Decode] Preserve target-only tokens with narrower draft vocabularies
- **代码层面**：新增 E2E 测试 `test_eagle_vocabulary_width_preserves_target_distribution`，构造 target 词表 8201、draft 词表 8193 的场景，验证采样分布保持。核心修复在推测解码的采样逻辑里（diff 被截断，但测试暴露了问题）。
- **新手概念课堂**：推测解码的正确性要求"最终分布 = target 分布"。draft 词表窄时，target 独有的 token 概率必须通过残差机制保留，不能简单截断重归一化。
- **对你有什么影响**：用 EAGLE 且 draft 模型词表比 target 小时，不再生成"分布偏移"的文本。正确性修复，影响所有此类部署。

### 11. [ROCm] Use aiter.paged_mqa_logits for the sparse indexer decode logits
- **代码层面**：`rocm_aiter_mla_sparse.py` 里新增 `dcp_world_size` 参数；当 MTP + DCP 时保留 Gluon 内核（因为 FlyDSL 不填 -inf），否则走 `aiter.paged_mqa_logits` 的形状自适应调度。
- **新手概念课堂**：sparse indexer 是 DeepSeek 稀疏注意力的"选 top-k 位置"组件。paged MQA logits 是算这些位置分数的 kernel。DCP 下每行长度被本地化，两个 kernel 的边界处理不同。
- **对你有什么影响**：AMD gfx950 上 DeepSeek 类模型解码更快，同时 MTP+DCP 组合不会读越界。

### 12. [Transformers backend] Infer the attention layer of modules without layer_idx
- **代码层面**：`AttentionFuser.layer_index` 新增 `prefix` 参数，模块没有 `layer_idx` 属性时从模块名（如 `model.layers.3.self_attn`）解析层号。`base.py` 里注册融合时传入 prefix，并在层配置不同时打 warning。
- **新手概念课堂**：有些模型（如 NomicBERT）的 attention 模块不声明自己是第几层。vLLM 需要层号来匹配"这一层用什么 attention 配置"，只能从名字里猜。
- **对你有什么影响**：更多 encoder 类模型能走 Transformers 后端，且层配置不同时会警告你"层号是猜的"。

### 13. [ROCm][Spec Decode] Add get_top_tokens to the GLM-5.2 / DeepSeek-V3.2 AMD MTP drafter
- **代码层面**：`deepseek_v32/amd/mtp.py` 新增 `get_top_tokens` 方法，测试新增 `_make_v32_predictor` 构造 V3.2 的 MTP predictor 并验证与 greedy 选择一致。
- **新手概念课堂**：`get_top_tokens` 是 speculator 探测 draft 模型的"钩子"，用于本地 argmax 归约（避免 all-gather 整个词表 logits）。AMD 上之前只有 V4 有，现在 V3.2/GLM-5.2 也有了。
- **对你有什么影响**：AMD 上跑 DeepSeek V3.2 / GLM-5.2 的 MTP 推测解码更快，通信开销更低。

### 14. [ROCm] gfx950: use aiter.mqa_logits for the sparse indexer prefill
- **代码层面**：`rocm_fp8_mqa_logits` 里新增分支：`get_cdna_version() >= 4` 且 AITER 启用时，直接调 `aiter.mqa_logits.mqa_logits`，传 `clean_logits=False`。测试改成 monkeypatch `aiter_mqa_logits.mqa_logits`。
- **新手概念课堂**：prefill 阶段的 MQA logits 计算量大，AITER 在 gfx950（MI350）上有形状自适应调度（Triton 或 FlyDSL），比手写 dispatch 更优。
- **对你有什么影响**：MI350 上 DeepSeek 类模型 prefill 更快。

### 15. [Bugfix][Model] MiMo-V2.6: apply ViT attention sink as a softmax-only logit
- **代码层面**：`mimo_v2_omni.py` 里 `sinks_bias_key0` 从 `True` 改成 `False`；参考实现改成把 sink 拼到 scores 末尾再 softmax 后丢弃。另外补了 `packed_modules_mapping`。
- **新手概念课堂**：attention sink 是"给 softmax 加一个虚拟 token 吸收多余概率质量"。如果错误地把它加到第一个真实 key 的 logit 上，纯色图片的每个 patch 输出会趋同，语言模型就"看不见"图了。
- **对你有什么影响**：MiMo-V2.6 多模态模型看图更准，不再出现"图片信息丢失"的 bug。

### 16. [Model][Muse Spark] Run online-quantized experts on TRT-LLM MoE under MegaMoE
- **代码层面**：`muse_spark/nvidia/model.py` 里检测 `online_quantization_config`，如果专家是在线量化的，就禁用 MegaMoE（因为 NVFP4 megakernel 需要静态 GEMM2 输入 scale），改走 TRT-LLM MoE。`use_hybrid_moe` 也加上 `self.use_mega_moe` 条件。
- **新手概念课堂**：MegaMoE 是融合多个 MoE 步骤的大 kernel，但要求权重预先量化好（静态 scale）。在线量化（加载后才量化）拿不到静态 scale，只能退回普通 TRT-LLM MoE。
- **对你有什么影响**：用在线量化的 Muse Spark 模型不会崩，但享受不到 MegaMoE 的极致性能。日志会提示原因。

### 17. [Bugfix][Elastic EP] Pass defer_finalize when rebuilding Triton experts on scale
- **代码层面**：`eep_reconfigure.py` 的 `_make_eep_experts` 里，如果构造函数接受 `defer_finalize`，就从源 experts 复制该属性并加入 `generic_arg_names`。
- **新手概念课堂**：Elastic EP（弹性专家并行）在扩缩容时要重建 experts 对象。`defer_finalize` 是"延迟收尾"标志，重建时丢了它会导致状态不一致。
- **对你有什么影响**：弹性扩缩容后 MoE 模型行为正确，不会因为丢了标志而提前 finalize。

### 18. [Bugfix][Transformers backend] Load quantized checkpoints of modules the converters split
- **代码层面**：`base.py` 的权重转换逻辑放宽：融合的 GQA QKV 张量可以 split 进量化模块，只要存储 dtype 和模块权重不同（说明是未量化的存储）。测试新增 `unquantized` 场景验证。
- **新手概念课堂**：有些 checkpoint 把 QKV 融成一个张量，vLLM 要拆成三个投影。如果目标是量化模块，以前直接拒绝；现在允许"未量化存储"的张量拆进去，由量化方法自己处理。
- **对你有什么影响**：更多量化 checkpoint（如 Sarvam-30B 类）能直接加载，不用手动预处理。

### 19. [Mamba] Store ReplaySSM ring trackers in the Mamba page for Mamba2 and GDN
- **代码层面**：把 `_replayssm_ring_start` / `_replayssm_prev_num_accepted` 从 mixer 属性移到 KV cache page 的 `TRACKERS_IDX`（第 5 个槽），page 布局变成 `(conv, ssm, x, B, dt, trackers)`，dt ring 放最后。测试新增 `strided_trackers` 参数验证非单位 stride。
- **新手概念课堂**：ReplaySSM 是 Mamba 推测解码的状态回放机制，需要记录"环从哪开始、提交了多少"。存进 page 意味着它能被 KV cache 管理器统一调度（比如 PagedAttention 的换入换出）。
- **对你有什么影响**：Mamba 混合模型 + 推测解码在连续批处理下更稳，状态不再散落在 Python 对象里。

### 20. [Bugfix][Multimodal] Validate image file sizes before loading
- **代码层面**：新增 `--media-io-kwargs` 支持 `{"image": {"max_filesize_mb": 256}}`，在解码前检查压缩字节数。测试用 16 MiB 限制 + 17 MiB 数据验证返回 400。
- **新手概念课堂**：这是"输入校验前置"。图片解码可能消耗巨大内存（一张 100 MB 的 PNG 解出来可能是几 GB 的位图），必须在解码前用压缩大小挡掉。
- **对你有什么影响**：服务更抗恶意大文件攻击，错误信息明确（含 `max_filesize_mb`），而不是 OOM 崩溃。

## sglang
## 💡 今日关键词

- **关键词：采样屏障（Sampling Barrier）**
  - 一句话解释：在投机解码（speculative decoding）中，让"语法约束/自定义 logits 处理器"和"采样"之间同步的一道闸门；有了它，verify 阶段就能和主流程重叠执行，不必停下来等结果。
  - 为什么社区在关注：Commit 3、6、15、17 都在围绕它重构（`grammar_barrier` → `sampling_barrier`、`plan_verify` → `bind_verify`），说明 sglang 正在把投机解码的流水线打磨到"零同步开销"，这是推理引擎性能竞赛的核心战场。
  - 对新手意味着什么：如果你学 LLM 推理优化，投机解码 + 重叠调度是当下最值钱的方向之一。理解"哪些操作必须同步、哪些可以异步"是设计高性能推理系统的关键思维。

- **关键词：PD 分离（Prefill-Decode Disaggregation）**
  - 一句话解释：把"预填充"和"解码"两个阶段拆到不同机器/进程上跑，各自用最适合的硬件和并行策略。
  - 为什么社区在关注：Commit 2、5、8 都在优化 PD 分离场景下的 KV 传输、小拷贝走哪条通道、请求释放时机——说明 PD 已经从"能用"进入"抠细节性能"的阶段。
  - 对新手意味着什么：大规模推理服务几乎都会走 PD 分离，理解 KV cache 如何在机器间搬运、如何避免拷贝引擎阻塞，是进入推理基础设施团队的门票。

- **关键词：本地媒体路径白名单（Path Allowlist）**
  - 一句话解释：多模态服务允许客户端传本地文件路径或 `file://` URI 时，用白名单限制只能读指定目录，防止任意文件读取漏洞。
  - 为什么社区在关注：Commit 1 是一个安全修复，说明多模态服务在走向生产时，安全边界（SSRF、任意文件读取）成为必须处理的问题。
  - 对新手意味着什么：写服务端代码时，"用户输入即不可信"是铁律。学会用白名单而非黑名单做安全控制，是工程素养的体现。

- **关键词：FlashInfer 自动调优缓存（Autotune Cache）**
  - 一句话解释：FlashInfer 会在启动时对不同 kernel 配置做 profile，把最优策略缓存到 JSON 文件里，下次启动直接加载。
  - 为什么社区在关注：Commit 19 修复了"各 rank 缓存不一致就全部丢弃"的过度保守逻辑，说明分布式场景下缓存一致性是个真实痛点。
  - 对新手意味着什么：性能调优不只是"跑 benchmark"，还要考虑多卡/多进程环境下的确定性。这类问题在分布式系统里非常典型。

- **关键词：LoRA 参数名映射（LoRA Param Name Mapping）**
  - 一句话解释：不同来源（BFL、diffusers、SimpleTuner）保存的 LoRA 权重，模块命名不一样，需要一张"改名表"映射到本地模型的模块名。
  - 为什么社区在关注：Commit 9 为 FLUX.3 补全了 diffusers 格式的映射，说明多模态生成模型生态正在快速扩张，权重格式兼容性是持续投入点。
  - 对新手意味着什么：模型适配工作里，"权重加载"往往比"模型结构"更琐碎。学会读 checkpoint 的 key、写映射规则，是模型工程师的日常。

---

## 🧪 重要知识点 & 动手实验

- **知识点 1：用 SDPA 实现"无 KV 缓存的因果注意力"**
  - **是什么**：`prefill_only.py`（Commit 11）新增了一个 `PrefillOnlyAttnBackend`，它不写 KV cache，而是对每个序列单独调用 `torch.nn.functional.scaled_dot_product_attention` 做因果注意力，只为了拿到 hidden states。
  - **为什么重要**：很多场景（比如扩散模型的文本编码器）只需要一次前向的 hidden states，不需要 KV cache 也不需要 decode。如果复用完整的 ModelRunner，会白白分配大量显存。理解"按需裁剪"是性能优化的基本功。
  - **动手试试**：
    ```python
    import torch
    import torch.nn.functional as F

    def sdpa_causal_attention(q, k, v, seq_lens, scale):
        # q: [tokens, q_heads, dim], k/v: [tokens, kv_heads, dim]
        out = torch.empty((*q.shape[:2], v.shape[-1]), dtype=q.dtype, device=q.device)
        start = 0
        for seq_len in seq_lens:
            rows = slice(start, start + seq_len)
            out[rows] = F.scaled_dot_product_attention(
                q[rows].transpose(0, 1),
                k[rows].transpose(0, 1),
                v[rows].transpose(0, 1),
                is_causal=True,
                scale=scale,
                enable_gqa=q.shape[1] != k.shape[1],
            ).transpose(0, 1)
            start += seq_len
        return out

    # 两个序列长度分别为 3 和 4，4 个 q head，2 个 kv head（GQA）
    q = torch.randn(7, 4, 16)
    k = torch.randn(7, 2, 16)
    v = torch.randn(7, 2, 16)
    out = sdpa_causal_attention(q, k, v, [3, 4], scale=16 ** -0.5)
    print(out.shape)  # 期望: torch.Size([7, 4, 16])
    ```
  - **预期结果**：输出形状为 `[7, 4, 16]`，且每个序列内部是因果的（第 i 个 token 只看到前 i 个）。你可以进一步验证：把第二个序列的 k 改掉，第一个序列的输出不变——说明序列间没有串扰。

- **知识点 2：Triton kernel 里的"空指针跳过"优化**
  - **是什么**：Commit 7 修改了 `write_req_to_token_pool_triton`，当 `prefix_tensors` 里某个元素是空指针（0）时，跳过写 prefix 的循环，因为那一行已经持有正确的 prefix。
  - **为什么重要**：GPU kernel 的循环即使 mask 全 false 也要走一遍指令流水线。用"数据驱动"的方式跳过整段循环，是 Triton/CUDA 优化里非常常见的技巧。不懂这个，你会写出"逻辑正确但慢"的 kernel。
  - **动手试试**：
    ```python
    import torch
    import triton
    import triton.language as tl

    @triton.jit
    def copy_or_skip(src_ptr, dst_ptr, n, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        addr = tl.load(src_ptr + pid)
        if addr != 0:  # 空指针就整段跳过
            src = addr.to(tl.pointer_type(tl.int64))
            offs = tl.arange(0, BLOCK)
            mask = offs < n
            val = tl.load(src + offs, mask=mask)
            tl.store(dst_ptr + pid * BLOCK + offs, val, mask=mask)

    # 构造：第 0 个指针为 0（跳过），第 1 个指向真实数据
    data = torch.arange(8, dtype=torch.int64, device="cuda")
    ptrs = torch.tensor([0, data.data_ptr()], dtype=torch.int64, device="cuda")
    dst = torch.full((2, 8), -1, dtype=torch.int64, device="cuda")
    copy_or_skip[(2,)](ptrs, dst, 8, BLOCK=8)
    print(dst)
    ```
  - **预期结果**：第 0 行保持全 `-1`（被跳过），第 1 行是 `0..7`。这验证了"用指针是否为 0 作为跳过标志"的模式。

- **知识点 3：给子进程加超时，避免启动被卡死**
  - **是什么**：Commit 16 给 `query_rust_toolchain` 加了 `timeout` 参数，`subprocess.run` 使用 `deadline - time.monotonic()` 作为超时，并配合文件锁的 deadline，防止 rustup 卡住导致整个服务启动挂起。
  - **为什么重要**：真实生产里，"某个外部命令卡住"是最隐蔽的故障之一——没有超时，进程会永远等下去。学会给所有外部调用设 deadline，是健壮性设计的基本功。
  - **动手试试**：
    ```python
    import subprocess, time

    def run_with_deadline(cmd, deadline):
        try:
            return subprocess.run(
                cmd, capture_output=True, text=True,
                timeout=max(0.0, deadline - time.monotonic()),
            ).stdout
        except subprocess.TimeoutExpired:
            return "TIMEOUT"

    deadline = time.monotonic() + 1.0
    print(run_with_deadline(["sleep", "5"], deadline))   # 期望: TIMEOUT
    print(run_with_deadline(["echo", "hi"], deadline))   # 期望: hi
    ```
  - **预期结果**：第一条打印 `TIMEOUT`（1 秒后返回），第二条立即打印 `hi`。注意 deadline 是"绝对时间"，多个命令共享同一个 deadline 时，总耗时不会超过它。

- **知识点 4：用 parquet 直接读数据集分片，避免流式下载的退出崩溃**
  - **是什么**：Commit 20 把 `load_dataset(..., streaming=True)` 换成 `hf_hub_download` 下载单个 parquet 分片 + `pyarrow.parquet.read_table` 读取指定行。原因是流式读取提前停止会留下后台下载线程，解释器退出时可能崩溃。
  - **为什么重要**：测试代码的稳定性同样重要。流式 API 很方便，但"提前 break"会留下悬挂资源。理解"下载完整分片再读"这种确定性做法，能避免大量诡异的 CI 崩溃。
  - **动手试试**：
    ```python
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    shard = hf_hub_download(
        "xai-org/RealworldQA",
        "data/test-00000-of-00002.parquet",
        repo_type="dataset",
        revision="17e7f75e092e47169732462ea3cdfebe911105dd",
    )
    table = pq.read_table(shard, columns=["question"])
    for idx in (315, 157):
        print(idx, table.slice(idx, 1).to_pylist()[0]["question"][:60])
    ```
  - **预期结果**：打印两行问题文本（截断到 60 字符）。进程正常退出，没有后台线程报错。对比一下用 `streaming=True` 读两行就 break 的版本，观察退出时是否偶发异常。

- **知识点 5：TP 通信组复用——DCP 与 TP 同宽时直接共享**
  - **是什么**：Commit 4 在 ROCm 上判断"全宽 DCP"（decode context parallel size == TP size）时，直接让 `_DCP = _TP`，复用已有的 TP 通信器，而不是新建一个。
  - **为什么重要**：每个 NCCL/RCCL 通信器都会占用显存和初始化时间。能复用就复用，是分布式推理的常见优化。同时这涉及"通信组 rank 顺序是否一致"的正确性判断——复用不是无脑复用。
  - **动手试试**：
    ```python
    import torch.distributed as dist

    # 单机 2 卡模拟（需要 2 个 GPU）
    # torchrun --nproc_per_node=2 this_script.py
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()

    tp_group = dist.new_group(list(range(world)))  # TP = world
    dcp_size = world
    # 全宽 DCP：rank 顺序与 TP 一致，可直接复用
    dcp_group = tp_group if dcp_size == world else dist.new_group([rank])

    t = torch.tensor([rank + 1.0], device="cuda")
    dist.all_reduce(t, group=dcp_group)
    print(f"rank {rank}: {t.item()}")  # 期望: 3.0（1+2）
    dist.destroy_process_group()
    ```
  - **预期结果**：两个 rank 都打印 `3.0`。你可以再加一个 `dist.new_group` 创建独立 DCP 组对比初始化耗时（用 `time.perf_counter`），体会复用的收益。

---

## 🔥 重要更新

- **Commit 6（[Perf] speculative: Keep overlap scheduling for custom logit processors at verify）**：把"自定义 logits 处理器"从"必须同步"细化为"只有不支持行前缀的处理器才同步"，让更多场景保留重叠调度。这是投机解码性能的实质性提升，影响所有用 grammar/自定义采样的用户。

- **Commit 1（[Fix] multimodal: Restrict local media reads with a path allowlist）**：新增 `--allowed-local-media-paths` 参数，堵住多模态服务的任意本地文件读取漏洞。**任何对外暴露多模态服务的部署都应该关注**，属于安全修复。

- **Commit 5（[Perf] pd: Queue a parked request's last KV send when decode's transfer info arrives）**：PD 分离下，被"停放"的请求在 decode 传输信息到达时立即排队最后一次 KV 发送，减少空闲等待。对 PD 部署的 TTFT/吞吐有直接收益。

- **Commit 17（[Perf] DFLASH: Verify top-k sampled batches on the all-gathered top-k support）**：新增一套 Triton kernel，把 verify 从"全词表稠密扫描"改成"只在 top-k 支撑集上算"，大幅减少显存带宽和计算。这是投机解码采样路径的重要优化（opt-in）。

---

## 📋 逐条解读

### 1. [Fix] multimodal: Restrict local media reads with a path allowlist
- **代码层面**：新增参数 `allowed_local_media_paths`（`fields/mm.py`），在 `serving_hook.py` 里传给媒体 URL 安全配置；`validation_hook.py` 把它加入 Rust server 不支持参数列表；文档同步更新。
- **新手概念课堂**：想象你开了一家打印店，客户说"帮我打印 /etc/passwd 这个文件"。如果你不限制，客户就能读走服务器上任何文件。白名单就是"只允许打印我指定文件夹里的文件"。
- **对你有什么影响**：如果你部署多模态服务并允许 `file://` URI，现在应该显式配置 `--allowed-local-media-paths`，否则在设置了 `--allowed-media-domains` 时本地媒体访问会被禁用。

### 2. [Perf] [PD] decode: keep tiny per-step H2D copies off the copy engine
- **代码层面**：新增 `direct_load_back_ints_to_device`（`forward_batch_info.py`），在 `decode_schedule_batch_mixin.py` 和 `schedule_batch.py` 中替换原来的 `async_h2d` / `torch.tensor(...).to(...)`，让小整数数组走普通 H2D 路径而非拷贝引擎。
- **新手概念课堂**：GPU 有两种"搬数据"的方式：拷贝引擎（DMA，适合大块）和普通 H2D（走 PCIe，适合小块）。用大卡车运一封信，反而要等卡车调度。小拷贝走普通通道更快。
- **对你有什么影响**：PD 分离解码时每步的小张量传输不再占用拷贝引擎，减少与 KV 传输的争抢，解码延迟更稳定。

### 3. [Refactor] speculative: Bind the sampling barrier on the target worker once
- **代码层面**：`tp_worker.py` 的 `TpModelWorker.__init__` 新增 `sampling_barrier` 参数，在 `scheduler.py` 初始化时绑定一次；`run_batch` 里不再每次传 `fwd_kwargs["sampling_barrier"]`。
- **新手概念课堂**：以前每次开会都要现场指定"谁负责敲锤子"，现在开会前就把锤子交给固定的人。减少重复传参，代码更清晰，也避免每步构造 kwargs 的开销。
- **对你有什么影响**：行为不变，但投机解码路径的代码更简洁，后续优化更容易。属于内部重构。

### 4. [Fix] [AMD] distributed: Reuse TP communicators for full-width DCP
- **代码层面**：`parallel_state.py` 中新增 `dcp_can_reuse_tp` 判断（ROCm 专用），全宽 DCP 时 `_DCP = _TP`；同时重构了 `destroy_model_parallel` 的销毁顺序，避免重复销毁共享组。
- **新手概念课堂**：两个部门如果人员完全一样，就没必要各开一间会议室。通信组复用就是"同一批 GPU、同样的顺序，就别再建一个新组"。
- **对你有什么影响**：AMD GPU 上开启全宽 DCP 时，省掉一个通信器的初始化和显存开销，启动更快、显存更省。

### 5. [Perf] pd: Queue a parked request's last KV send when decode's transfer info arrives
- **代码层面**：`SendRecord` 新增 `held` 字段（`common/conn.py`）；Mooncake 的 `add_transfer_request` 先构造 `TransferKVChunk`，若 `_hold_until_transfer_info` 返回 True 则暂存，等传输信息齐全再入队。
- **新手概念课堂**：快递员到了你家门口但你还没填好收货地址，以前是"直接退回"，现在是"在门口等一会儿，地址一到立刻派送"。
- **对你有什么影响**：PD 分离下请求的 KV 传输更早启动，减少空等，提升端到端吞吐。

### 6. [Perf] speculative: Keep overlap scheduling for custom logit processors at verify
- **代码层面**：`grammar_barrier` 全面改名为 `sampling_barrier`；`custom_logit_processor_needs_sync` 增加 `mixed_chunk` 参数并检查 `processor.supports_row_prefix`；`scheduler.py` 中 `should_process_last_batch_early` 逻辑细化。
- **新手概念课堂**：以前只要用了"自定义调料"（logit processor），厨师就必须停下来等调料拌匀才能继续。现在发现有些调料可以提前拌（支持行前缀），就不用停了。
- **对你有什么影响**：使用 grammar 约束或自定义 logits 处理器时，投机解码仍能保持重叠调度，吞吐更高。

### 7. [Perf] mem_cache: Skip the prefix rewrite for requests that already hold their req_to_token row
- **代码层面**：Triton kernel `write_req_to_token_pool_triton` 用"指针是否为 0"决定是否写 prefix；`req.py` 新增 `get_extend_ids()` 避免先拷贝整个 prefix；`allocation.py` 增加批量 gather 阈值。
- **新手概念课堂**：你的笔记本上已经抄好了前 100 行，老师让你"抄前 100 行 + 新 10 行"，你只需要抄新的 10 行，不用把前 100 行再抄一遍。
- **对你有什么影响**：长前缀请求的调度开销降低，尤其在高并发短输出场景下更明显。

### 8. [Perf] scheduler: Send the last decode output before the prefix-cache insert
- **代码层面**：`batch_result_processor.py` 引入 `pending_releases` 列表，把"释放 KV"推迟到"发送输出"之后执行；`_handle_finish_state_updated_req` 增加 `pending_releases` 参数。
- **新手概念课堂**：你退租房子时，先把钥匙交给下一位租客（发送输出），再去物业办退租手续（释放 KV）。顺序反了，下一位租客就要多等。
- **对你有什么影响**：最后一个 decode token 更早到达客户端，降低尾延迟（tail latency），对交互式应用体感明显。

### 9. [Fix] diffusion/flux3: Load diffusers-format FLUX.3 LoRAs
- **代码层面**：`flux3_image.py` 新增 `FLUX3_LORA_PARAM_NAMES_MAPPING`，把 diffusers/SimpleTuner 的模块名（`transformer.`、`single_transformer_blocks.`、`attn.to_q` 等）映射到本地 DiT 模块名；`flux3.py` 修正了 LoRA 激活时 `adaLN_modulation` 的分支判断。
- **新手概念课堂**：不同厂家生产的螺丝钉螺纹方向不一样，你需要一个"转接头"才能装到自己的机器上。LoRA 参数名映射就是这个转接头。
- **对你有什么影响**：可以直接加载 HuggingFace 上 diffusers 格式的 FLUX.3 LoRA，不用手动转换权重。

### 10. [Fix] diffusion/pi05: Validate dtype early and align core precision
- **代码层面**：`pi05_policy.py` 的 `from_pretrained` 在下载模型**之前**就校验 dtype 必须是 bf16/fp32；`pi05_core.py` 的 precision 改为跟随 `torch.get_default_dtype()` 而非配置字符串。
- **新手概念课堂**：点菜前先确认"我们店只做微辣和特辣"，而不是等菜做好了才说"你要的变态辣我们做不了"。早校验省时间也省流量。
- **对你有什么影响**：用错 dtype 时立刻报错，而不是下载完几十 GB 权重才失败；核心精度与策略模型保持一致，避免数值不一致。

### 11. [Feat] srt: Run a model's layer stack over one cache-free prefill
- **代码层面**：新增 `prefill_only.py`，提供 `PrefillOnlyAttnBackend`（不写 KV，用 SDPA 算因果注意力）和 `prefill_only` 上下文管理器，让调用方在自定义并行组下直接跑模型 `forward` 拿 hidden states。
- **新手概念课堂**：你只需要"读一遍文章画个重点"，不需要"边读边做笔记存档"。这个功能就是"只读不存"的前向。
- **对你有什么影响**：扩散模型的文本编码器等场景可以复用 srt 的模型层，但不必承担 KV cache 的显存开销。

### 12. [Fix] diffusion/MAGI: Serve requests on a pipeline without guidance
- **代码层面**：`magi2/encoding.py` 在没有 negative prompt 时显式设置 `batch.do_classifier_free_guidance = False`，即使请求带了 guidance scale > 1。
- **新手概念课堂**：你点了一杯"无糖可乐"，但菜单上默认写"加糖"。这个修复就是"如果客人要无糖，就别按菜单默认加糖"。
- **对你有什么影响**：使用蒸馏版（无 guidance）MAGI 模型时，带 guidance scale 的请求不再报错，能正常出图。

### 13. [Fix] hf_transformers: Restore the tokenizer normalizer a v5 class rebuilds away
- **代码层面**：`_fix_v5_tokenizer_components` 除了修复 `pre_tokenizer` 和 `decoder`，现在也把 `normalizer` 从原始 tokenizer.json 恢复回来（v5 重建类时会丢掉 normalizer 步骤）。
- **新手概念课堂**：Tokenizer 的 normalizer 就像"文本清洗步骤"（比如把连续空格合并成一个）。重建类时这一步被弄丢了，导致 tokenize 结果和原模型不一致。
- **对你有什么影响**：XLM-R 等多语言模型在 v5 transformers 下不再出现"空格处理不一致"导致的输出偏差。

### 14. [Refactor] JIT: Share quant helpers, drop dead code, specialize JIT modules and move host checks to TensorMatcher
- **代码层面**：`kda_fused_decode.cuh` 删除了未使用的 `cp.async` 原语和 `bf16_load/store` 辅助函数，简化模板参数；把 host 端检查移到 `TensorMatcher`；多个 JIT 模块做了特化。
- **新手概念课堂**：大扫除——把仓库里"以为以后会用但从来没用的工具"扔掉，把"每次都要手写检查"改成"用统一的检查器"。
- **对你有什么影响**：编译更快、代码更易维护；对最终用户无行为变化，但 JIT kernel 的编译产物更精简。

### 15. [Fix] dflash: Fix sparse verify after the SamplingPipeline bind_verify rename
- **代码层面**：`dflash_sparse_verify.py` 中 `verify.facts` 改为 `verify.batch.sampling_info.facts`；测试从 `plan_verify` 改为 `bind_verify` + `VerifyRows.block`。
- **新手概念课堂**：API 改名后，调用方没跟着改就会报错。这个 commit 就是"把漏改的调用点补上"。
- **对你有什么影响**：修复了 DFLASH 稀疏 verify 在 API 重命名后崩溃的问题，使用该特性的用户不再遇到运行时错误。

### 16. [Fix] rust_extensions: Bound the Rust toolchain query so a stuck rustup cannot hang startup
- **代码层面**：`query_rust_toolchain` 新增 `timeout` 参数，`_command_version` 用 `subprocess.run(timeout=...)`；`_filesystem_lock` 支持 `deadline`；`tree_core_registry.py` 传入 10 秒超时。
- **新手概念课堂**：给"打电话问路"设一个"等 10 秒没人接就挂断"的规则，而不是一直举着电话等。
- **对你有什么影响**：如果 rustup 因为网络或锁问题卡住，服务启动会在 10 秒后回退到非 Rust 实现，而不是永久挂起。

### 17. [Perf] DFLASH: Verify top-k sampled batches on the all-gathered top-k support (opt-in)
- **代码层面**：新增 `dflash_sparse_verify.py`（Triton kernels：`pack_shard_topk`、`merge_shard_topk`、`sparse_chain_speculative_sampling`），`radix_topk` 增加 `sorted` 参数，`__init__.py` 注册新 kernel。
- **新手概念课堂**：以前 verify 要把整个词表（十几万 token）扫一遍找 top-k；现在每个 TP rank 只打包自己分片的前 W 个候选，all-gather 后合并，只在 top-k 支撑集上采样。就像"只在前 100 名里选冠军"，而不是"给全年级每个人打分"。
- **对你有什么影响**：开启该 opt-in 特性后，top-k 采样场景的 verify 显存带宽和计算大幅下降，投机解码吞吐提升。

### 18. [Fix] cuda-graph: Preserve request IDs in prefill replay
- **代码层面**：`prefill_cuda_graph_runner.py` 在构造 `ForwardBatch` 时补上 `rids=forward_batch.rids`。
- **新手概念课堂**：CUDA Graph 回放时，如果漏传了某个字段，就像"重放录像时忘了声音轨"——大部分正常，但依赖该字段的逻辑会出错。
- **对你有什么影响**：修复 prefill CUDA Graph 回放时请求 ID 丢失的问题，依赖 `rids` 的功能（如日志、追踪、某些调度逻辑）不再异常。

### 19. [Fix] flashinfer-autotune: Stop discarding the autotune cache when per-rank caches differ
- **代码层面**：删除了 `_autotune_cache_digest` 和 `_drop_diverged_autotune_cache`，不再因为各 rank 缓存不一致就全部删除重调。
- **新手概念课堂**：以前发现两个同学笔记不一样，就把两份笔记都撕了重新抄。现在意识到"笔记不一样不代表错"，各自加载即可（FlashInfer 自身保证调优结果一致）。
- **对你有什么影响**：多卡启动时不再因为缓存微小差异而触发全量重新 autotune，启动时间显著缩短。

### 20. [Fix] tests: Read the Qwen parity dataset rows from a downloaded shard
- **代码层面**：`test_qwen_processor_bitwise.py` 把 `load_dataset(streaming=True)` 换成 `hf_hub_download` + `pyarrow.parquet.read_table`，只读取需要的行。
- **新手概念课堂**：流式读取像"边下载边看视频"，你提前关掉播放器，后台下载线程还在跑，退出时可能崩溃。改成"先下载完整一集再看"，干净利落。
- **对你有什么影响**：测试更稳定，CI 不再偶发"解释器退出时崩溃"的诡异失败。对普通用户无直接影响。

---
> 🤖 Generated by [daily-llm-tracker](https://github.com/ball-out-of-tune/daily-llm-tracker)