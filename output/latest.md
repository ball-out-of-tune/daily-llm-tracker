# 🚀 vLLM & SGLang 每日更新 — 2026-12-01

> 自动生成于 2026-12-01 18:02 UTC | AI 解读: ✅ 含代码解读

## vllm
## 💡 今日关键词（放在最前面！）

- **关键词：AMD ROCm 全面开花**
  - 一句话解释：今天 20 个 commit 里有 5 个是 ROCm/AMD 相关（AITER 内核、Kimi-K3 MoE 融合、GLM 稀疏索引器修复、W4A16 profiler 标签、block-FP8 重量化到 int4），覆盖内核、性能、量化、调试全链路。
  - 为什么社区在关注：说明 vLLM 不再只是"跑在 NVIDIA 上顺带支持 AMD"，而是 AMD 团队在深度参与主线开发，异构计算真正成为一等公民。
  - 对新手意味着什么：如果你只会 CUDA，现在补 ROCm/HIP 和 Triton 的性价比极高——AMD 侧的坑还没被填完，机会多、竞争少。

- **关键词：AI Agent 参与开源开发**
  - 一句话解释：多个 commit 的 Co-authored-by 里出现了 `Claude Opus 5.5`、`vllm-agent <claw@inferact.ai>`、`Cursor`、`Copilot App`，同时社区新增了 `AGENTS.md`/`CLAUDE.md` 规范来约束 AI 贡献。
  - 为什么社区在关注：vLLM 一边大量使用 AI 辅助写代码，一边用工程规范（`pr-checklist` skill、CLAUDE.md stub 机制）防止 AI 制造低质量 PR——这是"人机协作"的工程化范本。
  - 对新手意味着什么：学会写清晰的 `AGENTS.md`/`CLAUDE.md` 上下文文件、学会审查 AI 生成的 diff，会成为未来程序员的基础技能。

- **关键词：量化格式的"在线转换"**
  - 一句话解释：今天有两个 commit 在做"加载时把一种量化格式转成另一种"——block-FP8 MoE 重量化成 int4（gfx942）、MXFP4 加入在线量化支持表。
  - 为什么社区在关注：模型发布方的量化格式和你的硬件最优格式往往不一致，在线转换让"下载一个 checkpoint 就能在任意硬件跑最优内核"成为可能。
  - 对新手意味着什么：量化不再是"选一个格式就完事"，而是"格式 × 硬件 × 内核"的三维优化问题，这是当前推理优化的核心战场。

- **关键词：批不变性（Batch Invariance）**
  - 一句话解释：同一段输入，不管它和多少其他请求拼在一个 batch 里，输出必须逐比特一致。
  - 为什么社区在关注：今天有 2 个 commit 在做这个（Qwen3-30B FP8 在 Blackwell 上调参、MoE LoRA 修复），说明这是生产环境（可复现性、评测公平性）的硬需求。
  - 对新手意味着什么：理解"归约顺序决定浮点结果"是进阶必修课，GPU 上 atomics、split-K、tile 配置都会破坏批不变性。

- **关键词：Rust 前端持续补齐**
  - 一句话解释：vLLM 的 Rust 版 API server 今天补了多模态 metadata-only 传输和 LoRA 适配器 tokenize 支持。
  - 为什么社区在关注：Python 前端在高并发下的 GIL/序列化开销是瓶颈，Rust 前端是 vLLM 面向生产网关的重要布局。
  - 对新手意味着什么：Rust + 推理服务是稀缺组合，`tokio`/`axum`/`serde` 这套技能栈在 AI infra 领域越来越值钱。


## 🧪 重要知识点 & 动手实验

- **知识点 1：装饰器与"已存在实例"的兼容性（Python 元编程）**
  - **是什么**：`support_torch_compile` 这个类装饰器会给模型类加上编译逻辑，但如果某个实例在装饰发生之前就已经创建好了（比如协同训练场景里的 trainer 模型），它不该被编译逻辑接管，应该保持原始 `__call__`。
  - **为什么重要**：这是典型的"运行时修改类"陷阱。不改的话，老实例调用 `__call__` 会访问不存在的 `do_not_compile` 属性直接崩溃。任何做插件系统、AOP、热更新的项目都会踩这个坑。
  - **动手试试**：
    ```python
    class Base:
        def __init__(self): self.ready = True
        def __call__(self, x): return f"plain({x})"

    old_instance = Base()          # 装饰前创建

    def decorate(cls):
        old_call = cls.__call__
        def new_call(self, x):
            if "ready" not in self.__dict__:   # 模拟 commit 的守卫
                return old_call(self, x)
            return f"compiled({x})"
        cls.__call__ = new_call

    decorate(Base)
    print(old_instance(1))         # 期望: plain(1)
    print(Base()(1))               # 期望: compiled(1)
    ```
  - **预期结果**：输出 `plain(1)` 和 `compiled(1)`。把守卫那两行删掉再跑，`old_instance` 会报错——你就亲手复现了这个 bug。

- **知识点 2：批不变性为什么会被"归约顺序"破坏**
  - **是什么**：浮点加法不满足结合律，`(a+b)+c ≠ a+(b+c)`。GPU 上不同 batch size 会选不同 tile 配置、用不同数量的 split-K、用 atomic 累加，导致求和顺序变化，末位比特就变了。
  - **为什么重要**：线上服务做 A/B 评测、回归测试、缓存命中校验时，如果 batch 大小影响输出，你根本无法判断"分数变化"是模型问题还是调度问题。
  - **动手试试**：
    ```python
    import torch
    torch.manual_seed(0)
    x = torch.randn(4096, dtype=torch.float32)

    # 顺序求和
    s1 = torch.zeros((), dtype=torch.float32)
    for v in x: s1 = s1 + v

    # 分块求和（模拟不同 tile）
    s2 = x.view(64, 64).sum(dim=1).sum()

    print(s1.item(), s2.item(), s1.item() == s2.item())
    ```
  - **预期结果**：两个数通常只差最后几位，但 `==` 返回 `False`。这就是为什么 commit 10 要给 MoE LoRA 的 shrink 归约切成"8 个固定 K 块、固定顺序相加"，而不是用 atomic。

- **知识点 3：量化格式的"在线重量化"（load-time requant）**
  - **是什么**：checkpoint 里存的是 block-FP8，但 gfx942 上 AITER 的 int4 内核更快，于是在加载权重时把 FP8 反量化再量化成 int4（每 32 通道一个 scale），运行时用 int4 内核。
  - **为什么重要**：模型发布方的格式 ≠ 你的硬件最优格式。不懂这个，你只能"下载什么跑什么"，白白浪费 2-4 倍性能。
  - **动手试试**：
    ```python
    import torch

    # 模拟 block-FP8 → int4(per-group-32) 重量化
    w = torch.randn(256, 256) * 0.02
    w_fp8 = w.to(torch.float8_e4m3fn)
    w_deq = w_fp8.to(torch.float32)          # 反量化

    g = 32
    wg = w_deq.view(256, 256 // g, g)
    scale = wg.abs().amax(-1, keepdim=True) / 7.0   # int4 对称量化范围 [-7,7]
    w_int4 = (wg / scale).round().clamp(-7, 7).to(torch.int8)

    # 反量化验证误差
    w_rt = (w_int4.float() * scale).view(256, 256)
    print("max abs err:", (w_rt - w_deq).abs().max().item())
    ```
  - **预期结果**：误差在 `scale` 量级（约 1e-3）。把 `g` 改成 128 再跑，误差会明显变大——这就是"group size 越小越准、越大越快"的权衡。

- **知识点 4：pre-commit 钩子与"CI 即契约"**
  - **是什么**：commit 12 把自研的 `tools/pre_commit/mypy.py` 换成了官方 `mirrors-mypy` 钩子，并把 mypy 配置收进 `pyproject.toml` 的 `files = ["vllm", "tests"]`。commit 1 则用 pre-commit 自动生成 `CLAUDE.md` stub。
  - **为什么重要**：pre-commit 是"在提交前拦住问题"的最后一道防线。把检查逻辑从脚本迁移到标准钩子，意味着配置更集中、更易维护、新人上手成本更低。
  - **动手试试**：
    ```bash
    pip install pre-commit
    cat > .pre-commit-config.yaml <<'EOF'
    repos:
    - repo: https://github.com/pre-commit/mirrors-mypy
      rev: v1.20.2
      hooks:
      - id: mypy
        files: ^src/
        args: [--python-version, "3.11"]
    EOF
    mkdir -p src && echo 'def f(x: int) -> str: return x' > src/demo.py
    git init -q && git add . && pre-commit run --all-files
    ```
  - **预期结果**：mypy 报 `Incompatible return value type (got "int", expected "str")`，钩子失败。把 `return x` 改成 `return str(x)` 再跑就通过——你体验了"CI 即契约"。

- **知识点 5：多模态"只传元数据"的传输设计**
  - **是什么**：commit 15 给 Rust 前端加了 `"mm_payload": "metadata"`：渲染时丢掉处理好的张量，只保留 `keep_on_cpu` 字段作为 `mm_metadata`；generate 阶段必须配合 `ec_transfer_params` 才能用，否则返回 400。
  - **为什么重要**：多模态张量动辄几十 MB，跨进程/跨节点传输是瓶颈。只传元数据 + 通过 EC connector 走 embedding 缓存，是解耦"预处理"和"推理"的关键设计。
  - **动手试试**：
    ```python
    import json

    features = [
        {"modality": "image", "keep_on_cpu": {"mm_hash": "abc123", "shape": [3, 336, 336]},
         "data": "<10MB tensor bytes>"},
        {"modality": "audio", "keep_on_cpu": {"mm_hash": "def456"}, "data": "<5MB>"},
    ]

    def to_metadata_only(feats):
        return [{"modality": f["modality"], "mm_metadata": f["keep_on_cpu"]} for f in feats]

    meta = to_metadata_only(features)
    print(json.dumps(meta, indent=2))
    print("payload bytes:", len(json.dumps(meta)), "vs original ~15MB")
    ```
  - **预期结果**：输出只有几百字节的 JSON。真实场景下 generate 端若没带 `ec_transfer_params`，服务端会 `bail_invalid_request!` 报错——这就是 commit 里那段校验逻辑。


## 🔥 重要更新

- **#68150 [ROCm] block-FP8 MoE 在 gfx942 上重量化成 int4**：这是"格式 × 硬件"在线优化的标志性 PR，让 AMD MI300 系列能吃到 int4 内核红利，对跑大 MoE 模型的用户是实打实的吞吐提升。
- **#70791 [Bugfix][LoRA] 修复 MoE LoRA 批不变性**：批不变性从 dense 扩展到 MoE+LoRA，直接影响线上评测和回归测试的可信度，属于"不修就永远对不上数"的隐蔽 bug。
- **#70295 [MoE oracle] 把权重转换下沉到 experts 类**：这是 MoE 后端插件化重构的第一步（1/N），把 `convert_fp8_weights` 换成静态 `prepare_fp8_weights`，为后续统一各后端接口铺路，长期影响大。
- **#70922 [MyPy] 用 mirrors-mypy 替换自研脚本**：看似琐碎，但把类型检查从"特殊脚本"变成"标准钩子"，新人 `pre-commit install` 后开箱即用，降低贡献门槛。


## 📋 逐条解读

### 1. [Doc] Import each AGENTS.md from a CLAUDE.md stub (#70869)
- **代码层面**：在仓库根、`csrc/`、`rust/`、`rust/src/bench/`、`tests/` 等目录各新增一个 `CLAUDE.md`，内容只有一行 `@AGENTS.md`；`.gitignore` 加 `CLAUDE.local.md`；`.pre-commit-config.yaml` 把 `CLAUDE.md` 排除在常规检查外（由 `check_agent_files.py` 专门校验）。
- **新手概念课堂**：`CLAUDE.md` 是 Claude Code 这类 AI 编程工具自动读取的"项目说明书"。`@AGENTS.md` 是"导入"语法，相当于说明书里写"详见附件"。为什么要 stub？因为如果开发者自己在上层目录放了 `CLAUDE.md`，Claude Code 会跳过 `AGENTS.md`；用 stub 保证无论谁在什么目录工作，规范都能被加载。
- **对你有什么影响**：如果你用 Claude Code / Cursor 开发 vLLM，AI 会自动读到项目规范（设计原则、核心文件清单、PR 检查清单），减少"AI 乱改核心文件"的概率。

### 2. [ROCm][Kernel] Add AITER Triton MXFP8 linear kernel for CDNA4 (#64089)
- **代码层面**：新增 `AiterTritonMxfp8LinearKernel` 类，放在 `vllm/model_executor/kernels/linear/mxfp8/aiter.py`；内核选择逻辑里加了一条：CDNA4 上如果 AITER 有该 shape 的 tuned config（`is_triton_gemm_afp8wfp8_tuned`），就优先用 AITER Triton，否则回退到 ROCm 原生 MXFP8 内核。
- **新手概念课堂**：MXFP8 是"微缩放 FP8"，每 32 个元素共享一个指数缩放因子，比 per-tensor FP8 更精确。AITER 是 AMD 的算子库，Triton 是写 GPU 内核的 Python DSL。内核选择就像"点外卖"——先看有没有这家店的优惠券（tuned config），有就走这家，没有就换一家。
- **对你有什么影响**：在 MI300X/MI325X 上跑 MXFP8 量化的模型会更快，且是自动的，不需要改任何参数。

### 3. [ROCm][Perf][Kimi-K3] Merge the MoE router, latent, and shared gate_up bf16 GEMMs (#66736)
- **代码层面**：在 `vllm/models/kimi_k3/amd/` 下把原本三次独立的 bf16 GEMM（router 投影、latent 投影、shared expert 的 gate_up）合并成一次大 GEMM；测试里新增 `_check_merged_front_matches_unmerged`，在 64/512/4096/8192 四种 token 数下验证合并前后输出一致。
- **新手概念课堂**：GEMM 是矩阵乘法，是 Transformer 里最耗时的算子。多次小 GEMM 的瓶颈不在算力而在"启动开销"和"显存带宽"——就像快递一次送一个包裹 vs 一次送三个，后者摊薄了跑腿成本。
- **对你有什么影响**：Kimi-K3 在 AMD 上的 prefill 吞吐会提升，尤其是长 prompt 场景。

### 4. [CPU][Zen] Pass f32 weight scales to zentorch dynamic qlinear (#68918)
- **代码层面**：`ZentorchInt8ScaledMMLinearKernel.process_weights_after_loading` 现在会把 per-channel 的 `weight_scale` 统一转成 fp32 并 reshape 成 `(N,)`，和 MoE experts 的约定保持一致；测试覆盖了 bf16/fp32 输入和带/不带尾维 1 两种情况。
- **新手概念课堂**：量化里"scale 用什么精度存"是个隐蔽的坑。bf16 存 scale 会丢精度，导致反量化结果偏差；fp32 存则安全。但很多算子库对 scale 的 shape 有硬性要求（比如必须是一维），所以要 reshape。
- **对你有什么影响**：在 AMD Zen CPU 上跑 int8 量化模型，精度更稳，不会再因为 scale 精度问题出现莫名其妙的输出偏移。

### 5. [Docs] Rework `AGENTS.md` (#70868)
- **代码层面**：把原来 165 行的 `AGENTS.md` 重写成 65 行，删掉了"禁止纯 AI PR""必须跑哪些 gh 命令"等流程性内容，改成"设计原则"导向：核心文件清单（`v1/engine/core.py`、`scheduler.py` 等）、"修 bug 要挖根因不要修症状"、"最小改动"、"稳态路径禁止 CPU/GPU 同步"。
- **新手概念课堂**：这是把"规则清单"升级成"价值观文档"。规则会过时（比如某个 gh 命令变了），但"最小改动、挖根因、核心文件谨慎改"这些原则不会。类比：公司从"员工手册 200 条"改成"我们的工程文化 10 条"。
- **对你有什么影响**：如果你用 AI 辅助开发 vLLM，AI 会更倾向于做小而精的改动，而不是大范围重构——review 起来更轻松。

### 6. [ROCm][Bugfix] Stop post-warmup Triton recompiles and bound kpool tail indices in the GLM sparse indexer (#70549)
- **代码层面**：修复 `rocm_aiter_mla_sparse` 里两个问题：(1) Triton 内核的 cache key 里包含了会变化的 shape 维度，导致 warmup 之后还在反复编译；(2) kpool 的尾部索引可能越界。测试新增 `test_cp_gather_compiles_once_across_chunk_shapes`，覆盖 `num_tokens=1/16/17/100/257` 等 Triton 的整数特化分支。
- **新手概念课堂**：Triton 会为不同的 shape 编译不同版本的内核（类似 C++ 模板特化）。如果 cache key 设计不当，运行时 shape 一变就触发重新编译，表现为"跑着跑着突然卡一下"。这就是"JIT 编译抖动"。
- **对你有什么影响**：GLM 系列模型在 AMD 上长跑时不再有周期性卡顿，尾块处理也不会再报越界错误。

### 7. [Perf][MoE] Tune batch-invariant Qwen3-30B FP8 on Blackwell (#69184)
- **代码层面**：在 `batch_invariant_configs.py` 的 `_MoEConfig` 表里加了一行：`("blackwell", "fp8_w8a8", (128,128), 128, 768, 2048) -> _MoEConfig(64, 128, 128, 4, 4)`，为 Qwen3-30B-A3B-FP8 在 B200 上指定固定的 MoE tile 配置。
- **新手概念课堂**：批不变性要求"不管 batch 多大，内核配置都一样"。但默认情况下 vLLM 会按 batch size 自动选最优 tile——这就破坏了不变性。解法是"查表"：对已知模型/硬件/量化组合，硬编码一套固定配置。
- **对你有什么影响**：在 B200 上跑 Qwen3-30B FP8 且开启 `VLLM_BATCH_INVARIANT=1` 时，性能不再因为固定配置而大幅下降。

### 8. [Bugfix][LoRA] Account for CLIP CLS rows in LLaVA tower mappings (#61799)
- **代码层面**：`llava.py` 的 `get_mm_lora_token_counts` 里新增分支：如果 vision config 是 `CLIPVisionConfig`，就按 CLIP 的规则算出 `num_vision_tokens`（含 CLS token），再根据 `vision_feature_select_strategy` 算出实际选中的 token 数，反推图片数量。
- **新手概念课堂**：CLIP 的 ViT 会在序列最前面加一个 `[CLS]` token 用于分类，它不参与空间特征。LLaVA 做 token 选择时可能丢掉 CLS，导致"实际 token 数"和"图片数 × 每图 token 数"对不上，LoRA 的 token 计数就错了。
- **对你有什么影响**：用 LLaVA + LoRA 做多图推理时，LoRA 的 token 预算计算正确，不会再出现"图多了就报错或效果变差"。

### 9. [ROCm] W4A16: add group size and sym/asym to profiler scope labels (#55742)
- **代码层面**：`rdna_hybrid_w4a16.py` 里两处 `_profile_scope(...)` 的标签从 `wvsplitk_int4 {M}x{N}x{K}` 改成 `... g={group_size} {symmetry}`，其中 `symmetry = "asym" if w_zp is not None else "sym"`。
- **新手概念课堂**：profiler 标签就是给 GPU trace 里的每段 kernel 起个名字。名字里不带 group size 和对称/非对称信息，你就无法在 trace 里区分"到底是哪条量化路径慢"。
- **对你有什么影响**：用 `torch.profiler` 或 `rocprof` 分析 W4A16 模型时，能直接看出不同 group size 的性能差异。

### 10. [Bugfix][LoRA] Fix MoE LoRA batch invariance (#70791)
- **代码层面**：MoE LoRA 原来用"融合内核"（shrink+expand 一起做），在 token 数跨过 `FUSED_MOE_LORA_TWO_KERNEL_MAX_TOKENS` 阈值时会切换归约路径，破坏批不变性。修复方案：批不变模式下强制走"分离的 shrink 和 expand 内核"。测试 `test_fused_moe_lora_batch_invariant_residual` 验证追加 token 不改变已有行的输出。
- **新手概念课堂**：融合内核快但归约顺序不确定；分离内核慢一点但顺序固定。批不变性本质是"用性能换可复现性"——这是一笔必须算清楚的账。
- **对你有什么影响**：开启 `VLLM_BATCH_INVARIANT=1` 跑 MoE + LoRA 模型时，输出真正与 batch 组成无关，回归测试终于可信了。

### 11. [Bugfix][Model] Inkling 2: observe every mbarrier phase in SM100 decode attention (#70200)
- **代码层面**：`inkling2/nvidia/ops/attention.py` 里两处修改：(1) `_verify_mma` 给 `tcgen05_commit` 加了 `mbarrier_preds` 谓词，并且 `num_iters > 0` 才 commit；(2) `_verify_softmax` 把 `mbarrier.wait(o_done, ...)` 从"条件满足才等"改成"每轮都等"，只是把 rescale 操作放在条件里。
- **新手概念课堂**：`mbarrier` 是 Hopper/Blackwell 上的异步屏障，用于协调 TensorCore 和 CUDA Core 的流水。屏障有"相位"概念，必须按顺序每个相位都 observe 一次，跳过就会导致死锁或读到旧数据。就像红绿灯必须每轮都看，不能"这次没车就不看"。
- **对你有什么影响**：Inkling 2 模型在 B200 上做 decode 时不再偶发挂起或输出乱码。

### 12. [MyPy] Replace `tools/pre_commit/mypy.py` with the `mirrors-mypy` hook (#70922)
- **代码层面**：删掉 `tools/pre_commit/mypy.py`，在 `.pre-commit-config.yaml` 里加官方 `mirrors-mypy` 钩子（`files: ^(vllm|tests)/`、`--python-version 3.11`、附带 types 依赖）；`pyproject.toml` 的 `[tool.mypy]` 加 `files` 和 `exclude`；`.pre-commit-config.yaml` 的全局 `exclude` 从三条具体路径简化成正则 `(^|/)third_party/`。
- **新手概念课堂**：自研脚本的问题是"只有维护者懂"，标准钩子的好处是"文档齐全、社区通用"。`exclude` 从三条硬编码路径简化成正则，是典型的"用模式代替枚举"。
- **对你有什么影响**：`pre-commit install` 后 mypy 直接可用，不需要再理解那个自研脚本的参数；类型检查范围明确为 `vllm/` 和 `tests/`。

### 13. [Bugfix][Compile] Keep instances built before support_torch_compile decoration callable (#67686)
- **代码层面**：`decorators.py` 里在 `_support_torch_compile` 中保存 `old_call = cls.__call__`，新的 `__call__` 开头加守卫：如果 `self.__dict__` 里没有 `do_not_compile`（说明这个实例不是被装饰后的 `__init__` 创建的），就直接走 `old_call`。
- **新手概念课堂**：装饰器改的是"类"，但"实例"可能早就存在了。Python 里 `self.__dict__` 是实例自己的属性字典，用 `"xxx" in self.__dict__` 判断"这个实例是否由新 `__init__` 构造"，是一种轻量标记法（比 `hasattr` 更严格，因为不会误判类属性）。
- **对你有什么影响**：如果你在同一个进程里既跑 vLLM 推理又跑训练（协同训练场景），训练侧的模型实例不会再因为装饰器而崩溃。

### 14. [Recipe] Add MiniCPM5-15B-A2.5B deployment recipe (#70990)
- **代码层面**：新增 `recipes/models/openbmb/MiniCPM5-15B-A2.5B.yaml`，包含模型元信息（15B 总参、2.5B 激活、524288 上下文）、两个变体（bf16 / GPTQ int4）、可选特性（tool calling、DSpark 投机解码）、兼容策略（单机 TP / 单机 TEP）。
- **新手概念课堂**：recipe 是"部署配方"，把"用什么模型、什么精度、什么并行策略、开哪些特性"固化成 YAML，用户可以一键复现。这是把"口口相传的调参经验"变成"可版本化的配置"。
- **对你有什么影响**：想部署 MiniCPM5 时不用再翻 issue 找最佳参数，直接照着 recipe 跑。

### 15. [Feature][Rust Frontend] Support mm_payload "metadata" in render and metadata-only features in generate (#68274)
- **代码层面**：`multimodal.rs` 给 `MmField` 加 `keep_on_cpu()` 方法；`generate.rs` 加校验：如果 features 全是 metadata-only 且没带 `ec_transfer_params`，直接 `bail_invalid_request!`；`features.rs` 实现"丢掉张量、保留 metadata"的转换；`README.md` 补充说明。
- **新手概念课堂**：多模态请求分两段——render（预处理成张量）和 generate（推理）。如果两者在不同进程/节点，传张量很贵。"只传 metadata + 走 EC connector 从缓存加载 embedding"是解耦这两段的标准做法。
- **对你有什么影响**：用 Rust 前端做多模态服务的网关时，可以只传几百字节的 metadata，大幅降低跨节点带宽。

### 16. [Bugfix][Rust Frontend] Accept LoRA adapter IDs for tokenization (#67616)
- **代码层面**：`tokenize.rs` 新增 `check_model` 辅助函数，调用 `state.resolve_model_with_loras(model).model_names.check(model)`；`tokenize_completion` 改成 async 并传入 model 名。测试 `tokenize_accepts_loaded_lora_models` 验证 `/tokenize` 和 `/detokenize` 传 LoRA 名时返回和基础模型一致的结果。
- **新手概念课堂**：LoRA 适配器不改变 tokenizer，但 API 层需要"认识"这个 adapter 名字，否则会报 "model not found"。Python 前端的做法是"校验名字存在，但仍用基础模型的 tokenizer"——Rust 前端现在对齐了这个行为。
- **对你有什么影响**：用 Rust 前端 + LoRA 多租户服务时，客户端可以统一传 `model: "alice"`，tokenize 和 generate 都能正常工作。

### 17. [MoE oracle][1/N] Move weight conversion onto the experts classes for the FP8 oracle (#70295)
- **代码层面**：把 `convert_to_fp8_moe_kernel_format(fp8_backend=..., ...)` 的调用改成 `convert_to_fp8_moe_kernel_format(experts_cls=..., ...)`；`FusedMoEExperts` 子类如果定义了静态方法 `prepare_fp8_weights` 就用它，否则原样返回。文档 `plugin_system.md` 同步更新。
- **新手概念课堂**：这是"把 if-else 分发改成多态"的经典重构。原来是用 `Fp8MoeBackend` 枚举做 switch，现在让每个 experts 类自己负责"我的权重该怎么摆"。新增后端时不用改分发逻辑，只需实现一个静态方法——符合开闭原则。
- **对你有什么影响**：插件作者写自定义 MoE 后端时，只需实现 `prepare_fp8_weights`，不用再去改中心化的转换函数。

### 18. [ROCm][Quantization] Re-quantize block-FP8 MoE experts to int4 on gfx942 (#68150)
- **代码层面**：新增 `AiterInt4Experts`（仅 gfx942 支持），从 `AiterMxfp4Experts` 里剥离出 int4 支持；在线量化配置新增 `int4_per_group_32`（对称 int4、每 32 通道一 scale、BF16 激活）；文档 `online.md` 加示例命令。
- **新手概念课堂**：block-FP8 是"每 128×128 块一个 scale"，int4-per-group-32 是"每 32 个输入通道一个 scale"。前者精度高但 int4 内核用不上，后者精度略降但能跑 int4 内核，在 gfx942 上吞吐翻倍。
- **对你有什么影响**：在 MI300 系列上跑 Mistral-Large 这类大 MoE 模型，加 `--quantization-config.moe.weight int4_per_group_32` 就能显著提速，代价是需要验证精度。

### 19. [Doc][Test] Add Azure Blob Storage LoRAResolver example and az:// profiler URI test (#70912)
- **代码层面**：`docs/features/lora.md` 新增一个完整的 `AzureBlobLoRAResolver` 示例（用 `DefaultAzureCredential` + `BlobServiceClient` 异步下载）；`test_gpu_profiler.py` 的 URI 测试表里加 `("az://container/path", True)`。
- **新手概念课堂**：`LoRAResolver` 是"按名字找 LoRA"的插件接口——用户传 `lora_name`，resolver 负责从某个存储（S3、Azure、数据库）拉下来。`az://` 是 Azure 的 URI scheme，profiler 需要识别它才能把 profile 结果上传到 Azure。
- **对你有什么影响**：用 Azure 存 LoRA 的团队可以直接抄这个示例；profiler 输出到 Azure Blob 也能正常工作了。

### 20. [Bugfix][EC] Bound Mooncake control connections and evict disconnected peers (#70459)
- **代码层面**：Mooncake EC connector 的控制连接现在有上限，断开的 peer 会被主动剔除；测试文件从"只测 reset local cache"扩展成"测 cache state + control client 生命周期"，新增 `_run_server_thread` 上下文管理器和 `mooncake_control_server` fixture（起 3 个 ZMQ REP socket 模拟服务端）。
- **新手概念课堂**：EC（Encoder Cache）connector 用于在多模态场景下跨节点共享视觉 embedding。控制连接如果无上限增长，长时间运行会耗尽文件描述符；断开的 peer 不剔除，会导致"往死连接发消息"的超时。ZMQ 的 REQ/REP 模式是请求-应答，测试里用 `zmq.Poller` 同时监听多个 socket。
- **对你有什么影响**：长时间运行的多模态服务（尤其是节点会重启/扩缩容的场景）不会再因为 Mooncake 连接泄漏而变慢或崩溃。

## sglang
## 💡 今日关键词

- **关键词：DSA / 稀疏注意力（Sparse Attention）**
  - 一句话通俗解释：不再让每个 token 都"看"完整上下文，而是先挑出最相关的 512 个区域再算注意力，省算力。
  - 为什么社区在关注：Commit 9 给 Step5 加了 DSA indexer 和稀疏注意力 kernel，Commit 13 又优化了 MLA v_absorb。这说明长上下文推理的"稀疏化"已经从 DeepSeek 一家扩散到更多模型，大家都在给自家模型配稀疏注意力。
  - 对新手意味着什么：如果你在学 LLM 推理优化，稀疏注意力/Indexer 是当下最热的方向之一，会写 Triton kernel 的人非常吃香。

- **关键词：CUDA Graph / Breakable CUDA Graph**
  - 一句话通俗解释：把一串 GPU 计算"录下来"变成一张图，下次直接重放，省掉 Python 调度开销。
  - 为什么社区在关注：Commit 6（Qwen3-VL DeepStack 重放）、Commit 10（SenseNova 图像生成图重放）、Commit 16（FLUX.2 在 breakable graph 里做异步 all-reduce）都在围绕它。说明"图捕获"正从 LLM 扩展到多模态和扩散模型。
  - 对新手意味着什么：CUDA Graph 是推理框架的必修课，理解"静态 shape + 预分配 buffer"是入门关键。

- **关键词：扩散模型推理加速（Diffusion Serving Perf）**
  - 一句话通俗解释：让文生图/文生视频模型跑得更快、启动更短、显存更省。
  - 为什么社区在关注：今天 20 个 commit 里有 6 个（4、5、10、16、17、18、19）都是 diffusion 方向的性能优化，从启动、TP 通信重叠、VAE 解码到 NVFP4 量化全覆盖。说明 SGLang 正在把 LLM 的推理优化经验搬到扩散模型上。
  - 对新手意味着什么：多模态生成是下一个战场，懂 LLM 推理 + 扩散模型的人很稀缺。

- **关键词：工具调用 / 结构化输出（Tool Calling & Grammar）**
  - 一句话通俗解释：让模型按 JSON Schema 输出函数调用，保证格式合法。
  - 为什么社区在关注：Commit 8（保留 function_call_output 里的图片）、Commit 20（修复 $defs 悬空引用）都在这条线上。Agent 应用爆发，工具调用的鲁棒性直接决定产品能不能用。
  - 对新手意味着什么：想做大模型应用（Agent/RAG），JSON Schema、grammar constrained decoding 是必备技能。

- **关键词：异构硬件适配（AMD / Trainium / Blackwell）**
  - 一句话通俗解释：同一份代码要能在 NVIDIA、AMD、AWS 自研芯片上跑。
  - 为什么社区在关注：Commit 1 新增 Amazon Ergo 在 Trainium3 上的部署 cookbook，Commit 13 是 AMD ROCm 的 kernel 优化，Commit 2/19 针对 SM12x（Blackwell）做特化。说明推理框架必须"一次编写，处处运行"。
  - 对新手意味着什么：只懂 CUDA 不够了，Triton 这种跨平台 DSL 越来越重要。

---

## 🧪 重要知识点 & 动手实验

- **知识点 1：Pydantic 的 Tagged Union 与 Discriminator（来自 Commit 12）**
  - **是什么**：当一个字段可能是"单条"或"批量"两种形状的嵌套列表时，用 `Discriminator` 函数先判断类型，只按其中一个分支做校验，而不是两个都试一遍。
  - **为什么重要**：`input_embeds` 可能是 `[[float]]`（单请求）或 `[[[float]]]`（批量）。如果两个 union 成员都校验，Pydantic 会先尝试第一个失败再试第二个，大列表上非常慢。用 Discriminator 一次命中，还避免歧义（比如空列表该归哪类）。不懂这个坑，你的 API 在高并发下会被校验拖垮。
  - **动手试试**：
    ```python
    from typing import Annotated, List, Union
    from pydantic import BaseModel, Discriminator, Tag, TypeAdapter

    def tag(v):
        is_batch = isinstance(v, list) and v and isinstance(v[0], list) and v[0] and isinstance(v[0][0], list)
        return "batch" if is_batch else "single"

    class Req(BaseModel):
        input_embeds: Annotated[
            Union[
                Annotated[List[List[float]], Tag("single")],
                Annotated[List[List[List[float]]], Tag("batch")],
            ],
            Discriminator(tag),
        ] = None

    print(Req(input_embeds=[[1.0, 2.0]]))            # single
    print(Req(input_embeds=[[[1.0, 2.0]], [[3.0]]])) # batch
    ```
  - **预期结果**：两种形状都能正确解析，且不会出现"第一个分支失败再试第二个"的浪费。如果你把 Discriminator 去掉，批量输入会先被当成 single 校验失败再回退，速度慢且报错信息混乱。

- **知识点 2：CUDA Graph 的静态 buffer 与"重放时刷新输入"（来自 Commit 6）**
  - **是什么**：CUDA Graph 捕获时所有 tensor 地址都固定了。重放前必须把新数据 copy 进这些固定地址的 buffer，图里才能读到新输入。Commit 6 给 Qwen3-VL 的 DeepStack 输入专门加了一个 `input_deepstack_embeds` 槽位。
  - **为什么重要**：多模态模型的视觉 embedding 是"额外输入"，如果 graph 捕获时没给它留 buffer，重放时就会读到旧数据或崩溃。这是 prefill CUDA graph 最常见的 bug 来源。
  - **动手试试**：
    ```python
    import torch

    # 模拟：静态 buffer + 每次重放前 copy 新数据
    static_in = torch.zeros(8, 16, device="cuda")
    static_out = torch.zeros(8, 16, device="cuda")

    g = torch.cuda.CUDAGraph()
    # warmup
    for _ in range(3):
        static_out.copy_(static_in * 2)
    torch.cuda.synchronize()
    with torch.cuda.graph(g):
        static_out.copy_(static_in * 2)

    new_data = torch.arange(128, device="cuda", dtype=torch.float32).view(8, 16)
    static_in.copy_(new_data)   # 关键：重放前刷新 buffer
    g.replay()
    torch.cuda.synchronize()
    print(torch.equal(static_out, new_data * 2))  # True
    ```
  - **预期结果**：输出 `True`。如果你不写 `static_in.copy_(new_data)` 直接 replay，`static_out` 永远是第一次捕获时的结果——这就是"图重放读到旧数据"的经典坑。

- **知识点 3：JSON Schema 的 `$defs` / `$ref` 与悬空引用（来自 Commit 20）**
  - **是什么**：JSON Schema 用 `$defs` 定义可复用子 schema，用 `$ref: "#/$defs/Foo"` 引用。如果 `$ref` 指向的 `$defs` 被挪到了外层（hoist），内层引用就"悬空"了。
  - **为什么重要**：工具调用的 grammar 生成依赖 schema 完整性。悬空 `$ref` 会让 grammar 编译失败或生成非法 JSON，Agent 直接挂掉。而且 `default`/`examples` 里也可能出现长得像 `$ref` 的字符串，不能误读。
  - **动手试试**：
    ```python
    import json
    from jsonschema import Draft202012Validator

    schema = {
        "type": "object",
        "properties": {
            "user": {"$ref": "#/$defs/User"}
        },
        "$defs": {
            "User": {"type": "object", "properties": {"name": {"type": "string"}}}
        },
    }
    Draft202012Validator.check_schema(schema)
    print("valid")

    # 模拟 hoist 后忘记更新 ref 的悬空情况
    broken = {
        "type": "object",
        "properties": {"user": {"$ref": "#/$defs/User"}},
        "$defs": {},   # User 被挪走了
    }
    try:
        Draft202012Validator.check_schema(broken)
    except Exception as e:
        print("caught:", type(e).__name__)
    ```
  - **预期结果**：第一个打印 `valid`；第二个抛异常。真实修复（`hoist_json_schema_defs`）会在 hoist 后重写所有 `$ref` 路径，并跳过 `default`/`examples` 里的伪 `$ref`。

- **知识点 4：Triton 里用 stride 支持"转置权重"（来自 Commit 13）**
  - **是什么**：kernel 里加载权重时不再假设连续内存，而是显式传 `sw_k`、`sw_n` 两个 stride，这样 K 维连续或 N 维连续的权重都能高效加载。
  - **为什么重要**：DeepSeek 系 loader 存 `w_vc` 时是转置的（K 维 unit-stride）。如果 kernel 只接受连续权重，就得先 `.contiguous()` 拷一份，白烧显存和带宽。用 stride 直接读，省一次拷贝。
  - **动手试试**：
    ```python
    import torch, triton, triton.language as tl

    @triton.jit
    def copy2d(X, Y, sx0, sx1, sy0, sy1, M: tl.constexpr, N: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
        pid_m, pid_n = tl.program_id(0), tl.program_id(1)
        rm = pid_m * BM + tl.arange(0, BM)
        rn = pid_n * BN + tl.arange(0, BN)
        x = tl.load(X + rm[:, None] * sx0 + rn[None, :] * sx1, mask=(rm[:, None] < M) & (rn[None, :] < N))
        tl.store(Y + rm[:, None] * sy0 + rn[None, :] * sy1, x, mask=(rm[:, None] < M) & (rn[None, :] < N))

    a = torch.arange(64, device="cuda", dtype=torch.float32).view(8, 8)
    b = torch.empty_like(a)
    copy2d[(1, 1)](a, b, a.stride(0), a.stride(1), b.stride(0), b.stride(1), 8, 8, 8, 8)
    print(torch.equal(a, b))  # True

    at = a.t()  # 转置视图，stride 不同
    bt = torch.empty_like(at)
    copy2d[(1, 1)](at, bt, at.stride(0), at.stride(1), bt.stride(0), bt.stride(1), 8, 8, 8, 8)
    print(torch.equal(at, bt))  # True，无需 contiguous()
    ```
  - **预期结果**：两次都打印 `True`。第二次直接读转置视图，没有发生 `.contiguous()` 拷贝——这就是 stride 参数化的价值。

- **知识点 5：用 `ContextVar` + `nn.Module` 包装实现"可重放的注意力"（来自 Commit 10）**
  - **是什么**：把 KV cache 的写入和 attention 调用包成一个 `nn.Module`，用 `ContextVar` 在重放时切换"当前请求/分支"，并用 `@eager_on_graph` 标记哪些部分在 graph 外执行。
  - **为什么重要**：扩散模型的 CFG（classifier-free guidance）要跑条件和无条件两条分支，KV cache 不同。如果用普通全局变量，graph 重放会串数据。`ContextVar` 是 per-context 的，天然适合"每次重放换一份 cache"。
  - **动手试试**：
    ```python
    from contextvars import ContextVar

    current = ContextVar("current", default=None)

    def run():
        return current.get()

    current.set("cond")
    print(run())          # cond

    # 模拟另一次重放切换到 uncond
    current.set("uncond")
    print(run())          # uncond

    # 子上下文隔离
    import contextvars
    ctx = contextvars.copy_context()
    ctx.run(current.set, "isolated")
    print(run())          # 仍是 uncond，子上下文不影响外层
    ```
  - **预期结果**：依次打印 `cond`、`uncond`、`uncond`。理解这个就能看懂 Commit 10 里 `self.cache = ContextVar(...)` 为什么能安全地在重放间切换请求。

---

## 🔥 重要更新

- **Commit 9（Step5 DSA indexer + 稀疏注意力 kernel）**：新增一整套 Step5 专用的 region 级稀疏注意力 kernel（8-token 区域、FP8 存储、top-512 选择），是今天技术含量最高的新增能力，直接影响长上下文推理性能。
- **Commit 20（修复 tool-call grammar 的悬空 `$defs`）**：工具调用是 Agent 的命脉，这个修复避免了 schema hoist 后 `$ref` 断裂导致的 grammar 编译失败，属于"不修就偶发 500"的关键 bug。
- **Commit 6（Qwen3-VL DeepStack 在 prefill CUDA graph 重放中保留）**：多模态 + CUDA Graph 的组合最容易踩"重放读旧数据"的坑，这个修复让 Qwen3-VL 能安全走 prefill graph 加速。
- **Commit 4（多 GPU 扩散服务启动加速）**：懒加载 PyNccl、共享 DiT 拷贝、提前 peer access、持有 NVML，把扩散服务的冷启动时间显著缩短，对生产部署体感明显。

---

## 📋 逐条解读

### 1. [Doc] cookbook: Add Amazon Ergo deployment cookbook and CLI recipes (#54468)
- **代码层面**：只新增了一个文档文件 `docs/cookbook/autoregressive/Amazon/Ergo.mdx`（705 行），描述如何在 GB300/GB200/B200/Vera Rubin 和 AWS Trainium3 上部署 Amazon Ergo（1.1T MoE、1M 上下文）。没有任何运行时代码改动。
- **新手概念课堂**：这就像给一台新家电写"说明书"——告诉你在不同型号的插座（GPU 平台）上怎么插电、用哪个档位（MXFP4/MXFP8/BF16）、开不开"涡轮增压"（DSpark 投机解码）。
- **对你有什么影响**：如果你要用 Amazon Ergo 这个模型，照着 cookbook 抄命令就能跑；不用它的话，这篇文档也是学习"大 MoE 模型多平台部署参数怎么选"的好范本。

### 2. [Perf] [NVIDIA] inkling2: Fold the MTP Markov bias GEMV into the draft step kernel on SM12x (#53303)
- **代码层面**：在 `python/sglang/kernels/ops/speculative/dspark/markov_sample.py` 新增 `_markov_fold_partial_kernel` 等 Triton kernel，把原本单独的 MTP Markov bias GEMV 融合进 draft step kernel；并在 `__init__.py` 注册 `speculative.markov_fold_step`，限定 SM12x（Blackwell）。还加了 `FOLD_STREAMED_MAX_ROWS = 13` 这种基于实测的性能阈值。
- **新手概念课堂**：投机解码里有个"草稿模型"每步要算一个小矩阵乘（GEMV）。单独算要一次 kernel 启动 + 一次读权重；融合进主 kernel 就像"做饭时顺手把调料也拌了"，省一次开火。
- **对你有什么影响**：在 RTX 5090 / Blackwell 上跑带 DSpark 投机解码的模型，draft 阶段会更快；其他架构不受影响（有 capability 门控）。

### 3. [Fix] processor: Regenerate DeepSeek V4 parity fixtures for sgl-deepseek-recipe 0.2.2 (#54423)
- **代码层面**：只改 `rust/sglang-processor/tests/fixtures/parity/*.json` 测试夹具。核心变化：`message_tools` 用例从"能渲染"变成"报错"（V4 不再允许在 messages 里声明 tools），`developer_tools` 用例的期望 prompt 更新为包含完整 Tools 段落。
- **新手概念课堂**：parity fixture 就像"标准答案卷"。上游 recipe 库升级后行为变了（比如不再支持 message 级 tools），标准答案就得跟着改，否则 CI 会一直红。
- **对你有什么影响**：普通用户无感；但如果你在 Rust 侧改 processor，这些 fixture 是你判断"行为是否一致"的基准。

### 4. [Perf] diffusion: Shorten a multi-GPU server's startup (lazy PyNccl, shared DiT copy, early peer access, held NVML) (#51966)
- **代码层面**：`cli/serve.py` 里给 `_detect_diffusion` 加 `@defer_full_gc_for_imports()`，`_run_diffusion` 里 `hold_nvml()` 并延迟导入；`pipeline_configs/base.py` 新增 `ulysses_exchange_over_cuda_ipc()` 钩子；`minimax_h3.py` 等子类实现它，让 worker 启动时提前开 peer access。
- **新手概念课堂**：启动慢的元凶往往是"导入模块时触发大量 GC"和"每个 GPU 各自拷一份大权重"。这就像开餐厅：不要一进门就把所有菜都备好（懒加载），食材大家共用一份（共享 DiT 拷贝），灶台提前点火（early peer access）。
- **对你有什么影响**：多卡跑扩散模型（如 MiniMax H3）时，服务启动时间明显缩短，尤其在大模型 + 多卡场景下体感强烈。

### 5. [Refactor] diffusion: One partial-sum load for every two-rank TP epilogue kernel (#53506)
- **代码层面**：`residual_gate_add.cuh` 里给 kernel 加 `kHasPeer` 模板参数和 `peer` 指针，`load_update<kHasPeer>` 一次加载本 rank 和 peer rank 的 partial sum 并在 fp32 里相加，模拟 all-reduce 的舍入结果；配套 Python 侧调度。
- **新手概念课堂**：TP（张量并行）下每个 rank 只算一半，最后要 all-reduce 求和。原来 epilogue 要"先 all-reduce 再读结果"，现在直接在 epilogue 里"读两份、当场加"，省一次全局内存往返。就像两个人各算一半账，不用先汇总到会计那再拿回来，直接在桌上对一下就行。
- **对你有什么影响**：扩散模型 TP=2 时 epilogue 更快，且数值与"all-reduce 后再算"逐字节一致（bit-exact），不用担心精度漂移。

### 6. [Fix] bcg: preserve Qwen3-VL DeepStack inputs during replay (#33726)
- **代码层面**：`model_config.py` 把 `Qwen3VLForConditionalGeneration` 等加入生成模型列表；`cuda_graph_buffer_registry.py` 的 `build_prefill_registry` 新增 `deepstack_replay_width` 参数和 `input_deepstack_embeds` 槽位；`prefill_cuda_graph_runner.py` 新增 `_SupportsDeepStackReplay` Protocol 和 `_resolve_deepstack_replay_width`，只在 eager-tail 后端（BREAKABLE/FULL）绑定该槽位。
- **新手概念课堂**：Qwen3-VL 的视觉特征（DeepStack）是"额外输入"。CUDA Graph 重放时如果没给它留固定 buffer，就会读到上一次的旧特征——相当于"录像重放时字幕还是上一集的"。
- **对你有什么影响**：Qwen3-VL 走 prefill CUDA Graph 加速时，多图/变长视觉输入不会再串数据，正确性和性能兼得。

### 7. [Perf] [NVIDIA] dp-attention: Route the padding rows of the TP-MoE gather to no expert (#48072)
- **代码层面**：`route_warp.cuh` 的 `Params` 新增 `dp_real_rows`、`dp_rows_per_rank`、`dp_real_rows_i64`，kernel 里根据每个 DP rank 的真实行数把 padding 行路由到 `-1`（无专家）；`fill_padded_rows.py` 新增 `_fill_dp_pad_rows_kernel`。
- **新手概念课堂**：DP attention 下 TP-MoE 要把各 rank 的 token gather 到一起，为了对齐会补 padding 行。以前 padding 行也会被送进专家计算（浪费算力），现在直接标记"无专家"跳过。就像快递分拣时，空箱子直接贴"空"标签扔一边，不占分拣通道。
- **对你有什么影响**：DP attention + TP-MoE 的大模型（如 DeepSeek 系）在高并发下吞吐提升，padding 越多收益越大。

### 8. [Fix] responses: Keep images in function_call_output (#52650)
- **代码层面**：`serving_responses.py` 把 `_flatten_tool_output` 换成 `_tool_output_for_chat`，当 output 数组里含 `input_image`/`image_url` 时保留图片 part 而不是拍平成字符串；新增 `_TOOL_OUTPUT_MEDIA_PART_TYPES` 和"纯 file_id 图片无 URL 则报错"的逻辑；`tool_chat_template_llama4_pythonic.jinja` 增加 `image` 类型渲染 `<|image|>`。
- **新手概念课堂**：Agent 调用工具后，工具可能返回一张图（比如截图）。以前 Responses API 会把图片丢掉只留文字，模型就"看不见"结果。现在图片会作为多模态 part 传给 chat template。
- **对你有什么影响**：用 Responses API 做"工具返回图片"的 Agent（如浏览器截图、图表分析）时，模型能真正看到图了；纯文本模型仍会拍平，不会因图片校验报错。

### 9. [Feat] Step5: Add DSA indexer and sparse-attention kernels (#54038)
- **代码层面**：新增 `step5_dsa_indexer.py`（744 行）和 `step5_dsa_sparse_attention.py`，实现 8-token 区域的 index-key 压缩（按维 softmax 加权、FP8 存储）、norm+RoPE、ring 追加、top-512 区域选择；在 `attention/__init__.py` 注册 4 个 kernel，按 SM 版本门控（SM90/100/103/107）。
- **新手概念课堂**：长上下文注意力太贵，Step5 的做法是"先把 8 个 token 打包成一个区域代表，用代表去和 query 打分，选出最相关的 512 个区域再精算"。类似你先看书的目录（区域代表）挑章节，再精读那几章，而不是每页都读。
- **对你有什么影响**：Step5 模型在长上下文场景下推理更快、显存更省；对做稀疏注意力研究的同学，这是一份完整的 Triton 参考实现。

### 10. [Perf] diffusion: Replay dense SenseNova image predictions with Breakable CUDA Graph (#53990)
- **代码层面**：新增 `generation_graph.py`，用 `ContextVar` 保存当前请求/CFG 分支，`_GenerationStack.attend` 用 `@eager_on_graph` 标记在 graph 外执行，`write_generation_kv` 把 KV 写进固定 cache；文档补充 `--enable-breakable-cuda-graph`、`--warmup-resolutions` 用法。
- **新手概念课堂**：Breakable CUDA Graph 允许"图里有一部分可以跳出图执行"。扩散模型的 attention 要读写随请求变化的 KV cache，不能完全静态，所以用"图 + 跳出点"的方式兼顾速度和灵活性。
- **对你有什么影响**：SenseNova-U1.5 单图生成在预热分辨率下走 graph 重放，延迟降低；未预热的分辨率自动回退 eager，不会报错。

### 11. [Fix] multimodal: Clear the embedding cache in Scheduler.flush_cache (#44859)
- **代码层面**：`mm_schedule.py` 新增 `clear_mm_embedding_cache()`；`scheduler.py` 的 `flush_cache` 在 `empty_cache()` 之前调用它；新增单测验证 flush 后缓存被清空。
- **新手概念课堂**：多模态 encoder 的输出（图片 embedding）会被缓存复用。但权重更新后，旧 embedding 就"过期"了（基于旧权重算的）。flush_cache 时不清它，就像换了菜谱还用旧备菜。
- **对你有什么影响**：热更新权重 / 调用 flush_cache 后，多模态请求不会再用到旧权重算出的 embedding，结果正确性有保障。

### 12. [Perf] io_struct: Validate an input_embeds body against one union member (#48579)
- **代码层面**：`io_struct.py` 把 `input_embeds` 从普通 `Union` 改成带 `Tag` 的 `Union` + `Discriminator(input_embeds_union_tag)`；`field_validators.py` 新增 `input_embeds_union_tag`，根据嵌套深度判断 single/batch。
- **新手概念课堂**：见"知识点 1"。核心是"先判断形状，再只校验一个分支"，避免大列表上两次校验的浪费和歧义。
- **对你有什么影响**：传 `input_embeds` 的 API 请求校验更快，错误信息更准确（不会出现"两个分支都失败"的迷惑报错）。

### 13. [Perf] [AMD] dsa: Run mla_v_absorb on the transposed w_vc that DeepSeek-style loaders keep (#51489)
- **代码层面**：`mla_v_absorb.py` 的 kernel 新增 `sw_k`、`sw_n` stride 参数，`covered()` 放宽为"K 或 N 任一 unit-stride 即可"，block 从 32 列改成 16 列、BLOCK_K 自适应 512/64、`num_warps=2`；新增 ROCm 测试。
- **新手概念课堂**：见"知识点 4"。DeepSeek 系权重存的是转置版，以前 kernel 要求连续就得先拷贝，现在直接用 stride 读转置视图，省一次显存拷贝。
- **对你有什么影响**：AMD ROCm 上跑 DeepSeek 系 MLA 解码时，v_absorb 这步不再有额外拷贝开销，decode 延迟降低。

### 14. [Fix] model_runner: Cast input_embeds to the model dtype (#49114)
- **代码层面**：`model_runner.py` 的 `_extend_forward_kwargs` 把 `input_embeds.bfloat16()` 改成 `.to(self.dtype)`；新增单测覆盖 fp16/bf16/fp32 三种模型 dtype。
- **新手概念课堂**：以前硬编码转 bf16，如果模型是 fp16 或 fp32，embedding 和权重 dtype 不一致会报错或隐式转换变慢。改成跟随模型 dtype 就对了。
- **对你有什么影响**：用 fp16 或 fp32 模型 + `input_embeds` 的请求不再报 dtype 错，fp32 用户也不会被悄悄降精度。

### 15. [Refactor] runtime: Deduplicate tool schema parsing and diffusion weight replies (#54032)
- **代码层面**：主要是 `.agents/skills/code-cleanup/` 下的文档更新（把 `sgl-kernel` 改名为 `sglang-kernel`、路径改到 `python/sglang/kernels/aot/`），以及运行时里工具 schema 解析和扩散权重回复的去重（diff 被截断，主体是重构）。
- **新手概念课堂**：这是"代码大扫除"——同一段逻辑写了两遍就合并，过时的文档路径就更新。对功能无影响，但降低维护成本。
- **对你有什么影响**：普通用户无感；贡献者读代码时不会再被"两份一样的解析逻辑"绕晕。

### 16. [Perf] diffusion: Overlap FLUX.2 row reductions with independent TP projections (#54028)
- **代码层面**：`flux_2.py` 新增 `_can_defer_projection`（检查 TP=2、未量化、bf16、非 graph 捕获等）和 `_project_and_reduce_async`（用 `async_op=True` 发起 all-reduce），`Flux2FeedForward` 里让第二个投影与第一个的 all-reduce 重叠。
- **新手概念课堂**：TP 下两个线性层各要一次 all-reduce。如果串行，就是"算完 A → 等 A 的 all-reduce → 算 B → 等 B 的 all-reduce"。异步化后变成"算完 A 发起 all-reduce → 同时算 B"，通信和计算重叠。像洗衣机洗衣服的同时烧水。
- **对你有什么影响**：FLUX.2 在 TP=2、bf16、非量化配置下生成更快；不满足条件的配置自动走原路径，无副作用。

### 17. [Perf] diffusion: Encode finalized Hy-Nomas frames during offline VAE decoding (#54099)
- **代码层面**：`nomas.py` 的 `merge_windows` 新增 `on_frames` 回调，在合并窗口时把"已确定不会被后续窗口修改"的帧提前交给编码器；`_decode_windows` 支持 `lazy=True` 返回生成器；`decode` 新增 `on_frames` 参数。
- **新手概念课堂**：视频 VAE 分窗口解码再拼接，窗口重叠区会被后一个窗口修正。所以只有"重叠区之前"的帧才是最终版。提前把这些最终帧送去编码，就能让解码和编码流水线并行。像流水线工厂：前面工位一确定成品就立刻传给下一工位，不用等整批做完。
- **对你有什么影响**：Hy-Nomas 离线视频生成（尤其单步）时，VAE 解码和编码重叠，端到端时间缩短。

### 18. [Perf] diffusion: Skip encoded image payloads in persisted URL responses (#54158)
- **代码层面**：`image_api.py` 新增 `_needs_image_bytes`，只有 `b64_json` 或 GLM（需要真实尺寸）才让后端返回图片字节；URL 响应且已落盘时不再生成字节；`_get_response_resize` 对 `output_image_bytes` 为空做保护。
- **新手概念课堂**：返回 URL 时图片已经写文件了，没必要再在内存里编码一份 base64 字节——纯浪费 CPU 和内存。像快递已经发货了，不用再打印一份面单存档。
- **对你有什么影响**：扩散服务返回 URL 时内存占用和 CPU 开销降低，高并发下更稳；GLM 和 b64_json 行为不变。

### 19. [Perf] diffusion: Pack Qwen-Image residual norm outputs for SM120 NVFP4 (#54116)
- **代码层面**：`norm_scale_shift.cuh` 把 `input_bias` 从必需改成 `Optional`，根据有无 bias 选择两个模板实例化；`norm_scale_shift_jit.py` 把 `_blackwell_sm10x` 换成 `_supports_nvfp4_resnorm(device, has_input_bias)`，无 bias 时只在 SM120 启用。
- **新手概念课堂**：NVFP4 量化需要把 norm 的输出打包成特定格式。有些层有 bias 有些没有，以前统一要求 bias 就得造一个零 bias。现在可选，且按是否有 bias 走不同硬件门控，避免在不支持的 SM 上跑错 kernel。
- **对你有什么影响**：Qwen-Image 在 SM120（如 RTX 5090）上 NVFP4 推理更快，无 bias 的层不再多一次无效计算。

### 20. [Fix] tool_call: Resolve dangling $defs refs in tool-call grammar schemas (#46810)
- **代码层面**：`serving_chat.py` 的 `_validate_request` 在 `normalize_json_schema_types` 后调用新增的 `hoist_json_schema_defs`；`function_call/utils.py` 新增 `_SUBSCHEMA_MAP_KEYWORDS`/`_SUBSCHEMA_KEYWORDS`、`_iter_subschemas`、`_resolve_json_pointer` 等，只遍历 schema-bearing 关键字（不碰 `default`/`examples`），hoist 后重写 `$ref`。
- **新手概念课堂**：见"知识点 3"。工具 schema 里 `$defs` 可能在嵌套层，grammar 生成器要求它们在顶层。hoist 时如果只搬定义不改 `$ref`，引用就断了；如果遍历所有键，还会把 `default` 里的伪 `$ref` 误当引用。
- **对你有什么影响**：用复杂嵌套 schema 的工具（带 `$defs`/`$ref`）时，工具调用不再偶发 grammar 编译失败或生成非法 JSON，Agent 稳定性提升。

---
> 🤖 Generated by [daily-llm-tracker](https://github.com/ball-out-of-tune/daily-llm-tracker)