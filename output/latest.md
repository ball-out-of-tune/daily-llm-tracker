# 🚀 vLLM & SGLang 每日更新 — 2026-12-23

> 自动生成于 2026-12-23 07:48 UTC | AI 解读: ✅ 含代码解读

## vllm
## 💡 今日关键词

- **关键词：Blackwell / tcgen05 / TMEM 生命周期修复**
  - 通俗解释：NVIDIA 最新 Blackwell 架构 GPU 上，Tensor Core 的"张量内存（TMEM）"是个稀缺资源，谁分配、谁释放、什么时候读、什么时候写，顺序错一点就会卡死或算错。
  - 为什么社区在关注：今天有 3 个 commit（#77071、#77095、#77118）连续修 Blackwood/Blackwell 内核的 mbarrier 竞态、TMEM 零基址陷阱、缺失的 `wait_ld`，说明新硬件上"底层同步"还很不成熟，是当前性能与正确性的主战场。
  - 对新手意味着什么：GPU 内核的 barrier/内存栅栏/异步拷贝是稀缺技能，懂它能进最核心的 kernel 团队。

- **关键词：KV Connector / 前缀缓存 / Offloading**
  - 通俗解释：vLLM 把"算过的 KV cache"存到 CPU 内存或外部存储，下次命中直接复用，省 GPU 显存和算力。
  - 为什么社区在关注：#66132、#74198、#76877、#68621 四个 commit 都在改 KV 传输/卸载/前缀命中的边界情况（draft 层落后、pin 保护、窗口选择），说明 KV 复用已是吞吐优化的核心战场，而边界条件极复杂。
  - 对新手意味着什么：懂 prefix caching、KV 传输协议、block 管理，是进 vLLM 推理引擎核心的机会。

- **关键词：多模态处理（mm_device_do_normalize / EPD / mm_embeds）**
  - 通俗解释：图像/视频在送进模型前要做归一化、resize 等处理，vLLM 现在把这部分下沉到 GPU 上做（device normalize），并支持把 embedding 传进来而不是原始像素。
  - 为什么社区在关注：#75564、#75973、#76016 三个 commit 分别在做"拒绝非 uint8 像素"、"支持 HyperCLOVA X V2"、"Muse Glimmer 声明 embedding 字段"，说明多模态模型适配是持续需求，且校验/契约越来越严格。
  - 对新手意味着什么：模型适配（model onboarding）是进入 vLLM 最快的入口之一，不需要懂 kernel 也能贡献。

- **关键词：Rust 前端 / 解耦 / 内容能力探测**
  - 通俗解释：vLLM 正在把请求处理、chat template 渲染、prompt block hashing 等逻辑迁到 Rust 前端，与 Python 引擎核心解耦。
  - 为什么社区在关注：#75219 把 hashing 从 EngineCoreRequest 解耦出来，#76923 在 Rust chat renderer 里探测 developer 角色支持，说明 Rust 前端在快速成熟。
  - 对新手意味着什么：Rust 在推理基础设施中的比重在上升，学 Rust + 熟悉 LLM 推理协议是差异化优势。

- **关键词：构建系统重构（CMake / CUDA arch / 扩展合并）**
  - 通俗解释：vLLM 的编译系统把 CUDA 架构选择、FlashMLA 扩展等逻辑收拢到 `cmake/cuda.cmake`，去掉不必要的 Torch 链接。
  - 为什么社区在关注：#77099、#76895、#77103 三个 build 相关 commit，说明编译速度和构建可维护性被重视（大仓库 CI 成本高）。
  - 对新手意味着什么：懂 CMake、CUDA 编译流程，能帮你本地快速编译、排查"为什么我的 GPU 没被编译进去"。

---

## 🧪 重要知识点 & 动手实验

- **知识点 1：CUDA 架构选择与 `TORCH_CUDA_ARCH_LIST`**
  - **是什么**：编译 CUDA 内核时，你要告诉编译器"为哪些 GPU 架构生成机器码（gencode）"，比如 sm_80、sm_90、sm_100。这个列表由 `TORCH_CUDA_ARCH_LIST` 环境变量控制。
  - **为什么重要**：如果列表里没有你的 GPU 架构，编译出来的库跑起来会"没有可用 kernel"或者回退到慢速路径，甚至直接报错。vLLM 今天把这段逻辑统一收进了 `cmake/cuda.cmake`（#76895）。
  - **动手试试**：
    ```bash
    # 查看当前 torch 支持哪些架构
    python -c "import torch; print(torch.cuda.get_arch_list())"
    # 查看自己的 GPU 计算能力
    nvidia-smi --query-gpu=name,compute_cap --format=csv
    # 显式指定架构编译（示例：H100 是 9.0）
    TORCH_CUDA_ARCH_LIST="9.0" pip install -e . --no-build-isolation -v
    ```
  - **预期结果**：编译日志里能看到 `CUDA supported target architectures: 9.0` 之类的输出；如果架构不在支持列表，会看到 `No supported CUDA architectures` 的 FATAL 报错。

- **知识点 2：前缀缓存（Prefix Caching）与 block hash**
  - **是什么**：把 prompt 按固定大小（block_size，比如 16 token）切成块，对每块算 hash，存进 cache。下次相同前缀的请求直接复用已算好的 KV，跳过 prefill。
  - **为什么重要**：多轮对话、few-shot、RAG 场景里前缀重复率极高，prefix caching 能把首 token 延迟降几倍。今天 #66132 修的就是"draft 层命中落后于 full-attention 层"时该怎么对齐。
  - **动手试试**：
    ```python
    from vllm import LLM, SamplingParams
    llm = LLM(model="facebook/opt-125m", enable_prefix_caching=True)
    prompt = "The quick brown fox " * 50
    sp = SamplingParams(max_tokens=16)
    # 第一次：冷启动
    out1 = llm.generate([prompt], sp)
    # 第二次：应该命中前缀缓存
    out2 = llm.generate([prompt], sp)
    print("first:", out1[0].metrics)
    print("second:", out2[0].metrics)
    ```
  - **预期结果**：第二次请求的 `prompt_tokens` 相关指标里，`cached_tokens` 明显大于 0，prefill 时间显著缩短。

- **知识点 3：CustomOp 与 `register_oot`（out-of-tree 覆盖）**
  - **是什么**：vLLM 的算子（如 SiLU、RMSNorm）可以按名字注册，也允许外部代码用 `register_oot` 覆盖某个算子的实现，而 `CompilationConfig.custom_ops` 用 `+op_name`/`-op_name` 开关它们。
  - **为什么重要**：#76263 修的是"覆盖后 canonical name 丢了"，导致 `custom_ops=["all","-test_oot_op"]` 关不掉你覆盖的算子。这类"名字契约"错误非常隐蔽。
  - **动手试试**：
    ```python
    from vllm.model_executor.custom_op import CustomOp

    @CustomOp.register("my_op")
    class MyOp(CustomOp):
        pass

    @MyOp.register_oot
    class MyOpImpl(MyOp):
        pass

    print(MyOpImpl.name)  # 期望是 "my_op"，而不是 "MyOpImpl"
    ```
  - **预期结果**：打印出 `my_op`。如果打印出类名，说明名字没保留，`custom_ops` 开关会失效。

- **知识点 4：多模态输入的 dtype 校验（uint8 vs float32）**
  - **是什么**：开启 `mm_device_do_normalize` 时，vLLM 假设你传进来的是原始 uint8 像素（0-255），归一化在 GPU 上做。如果你传 float32（比如 `qwen_vl_utils` 返回的），会报错。
  - **为什么重要**：#75564 就是为了避免"静默算错"——float32 像素被当成 uint8 归一化会得到垃圾结果。现在改为显式拒绝。
  - **动手试试**：
    ```python
    import numpy as np
    from vllm import LLM
    llm = LLM(model="llava-hf/llava-1.5-7b-hf", enforce_eager=True, load_format="dummy")
    try:
        llm.generate({
            "prompt": "<image>",
            "multi_modal_data": {"image": np.zeros((32, 32, 3), np.float32)},
        })
    except Exception as e:
        print("got error:", e)
    ```
  - **预期结果**：抛出一个 `VLLMValidationError`，提示 `--no-mm-device-do-normalize`，告诉你关掉 device normalize 或改传 uint8。

- **知识点 5：KV Offload 的 pin（钉住）机制**
  - **是什么**：CPU 内存里的 KV cache 块会被 LRU 淘汰。如果某个块刚被"commit_hits"（准备加载），但还没真正加载，就需要"pin"住它，防止中间被别的 store 挤掉。
  - **为什么重要**：#74198 就是给 CPU manager 加 pin，避免"刚确认要加载的块被淘汰"的竞态。KV offload 是高吞吐场景的常用手段，pin 缺失会导致偶发加载失败。
  - **动手试试**（概念性，看测试代码即可）：
    ```python
    # 参考 tests/v1/kv_offload/cpu/test_manager.py 的 test_commit_pin_keeps_a_chunk_through_store_pressure
    # 核心断言：
    # 1. commit_hits 后 pin 住 committed
    # 2. 期间 prepare_store 需要腾空间，不能淘汰 committed
    # 3. 之后 prepare_load 仍能成功
    ```
  - **预期结果**：理解"pin 是引用计数/保护期"的概念；在真实压测中，去掉 pin 会出现"commit 成功但 load 时 key 已不存在"的偶发失败。

---

## 🔥 重要更新

1. **Blackwell 内核三连修（#77071 / #77095 / #77118）**：修 TMEM 基址传播、256 列零基址陷阱、mbarrier 竞态和 warp-wide wait。这是当前最前沿硬件上最影响正确性的修复，跑 Blackwell 的用户务必升级。
2. **KV Connector 前缀命中对齐（#66132）**：修复 draft 层与 full-attention 层命中长度不一致时，可能把不完整的 KV 当完整用的问题，对投机解码 + 前缀缓存组合场景影响大。
3. **MoRIIO 混合 draft 滑动窗口 KV 传输（#68621）**：Mamba/KDA 混合模型 + 投机解码的跨实例 KV 传输现在能正确选窗口，READ/WRITE 双模式都支持，且握手会校验窗口 reach。
4. **多模态 uint8 校验（#75564）**：开启 `mm_device_do_normalize` 时非 uint8 像素直接报错，避免静默算错，升级后可能需要改输入类型。

---

## 📋 逐条解读

### 1. [Bugfix][CustomOp] Preserve canonical op name in register_oot (#76263)
- **代码层面**：改 `tests/model_executor/test_enabled_custom_ops.py`（新增测试）及 `custom_op.py` 的注册逻辑。核心是让 `register_oot` 装饰的子类保留父类注册时声明的 `name`（canonical name），而不是用子类名。
- **新手概念课堂**：就像公司给你分配工号（canonical name），你换了工位（子类实现）工号不能变，否则门禁系统（`custom_ops` 开关）认不出你。
- **对你有什么影响**：如果你在外部覆盖 vLLM 算子，现在 `custom_ops=["all","-your_op"]` 才能正确关掉它；之前可能关不掉。

### 2. [Rust Frontend] Decouple prompt block hashing from engine core request (#75219)
- **代码层面**：`rust/src/engine-core-client/src/prompt_block_hasher.rs` 把 `hash_request(&EngineCoreRequest)` 改成 `hash(HashRequest)`，新增 `HashRequest`/`LoraKey` 结构体，只传必要字段（token_ids、cache_salt、lora、has_mm_features 等）。
- **新手概念课堂**：原来"哈希函数"依赖整个请求对象（耦合），现在只依赖一个精简的输入包（解耦），方便前端独立计算、单元测试、也方便未来前端与引擎分离。
- **对你有什么影响**：普通用户无感知，但 Rust 前端与引擎解耦后，未来"前端先算 hash 再发引擎"的延迟优化成为可能。

### 3. [Bugfix][Test] Fix race condition in test_multi_abort (#75737)
- **代码层面**：`tests/v1/engine/test_async_llm.py` 把 `await asyncio.sleep(1.0)` 换成轮询：等每个待 abort 的请求的 detokenizer 输出 token 数 > 0 再 abort，带 60s 超时。
- **新手概念课堂**：用固定 sleep 等异步事件是经典 flaky test 来源——机器慢一点就失败。改成"等条件满足"才是正确姿势。
- **对你有什么影响**：只影响测试稳定性，但这是个很好的"如何写可靠异步测试"的范例。

### 4. [MoRIIO] Transfer hybrid draft sliding-window KV in READ and WRITE modes (#68621)
- **代码层面**：`docs/features/moriio_connector_usage.md` 加文档；`tests/v1/kv_connector/unit/moriio/test_moriio_hma_scheduler.py` 新增大量测试（不同 prompt 长度、extra_retained_tokens、DCP 分片、READ/WRITE 模式）；连接器实现里按"生产者计算出的 prompt 前缀"选窗口，握手校验 per-group window reach。
- **新手概念课堂**：混合模型（Mamba + 滑动窗口注意力）里，draft 层和 target 层的窗口大小可能不同。传输 KV 时两边必须选"同一个逻辑页"，否则 P 和 D 看到的 KV 不一致。
- **对你有什么影响**：用 MoRIIO 连接器 + 混合模型 + 投机解码的用户，现在 READ 和 WRITE 都支持 draft 滑动窗口 KV 传输；但两端必须用相同 speculative config，否则握手拒绝。

### 5. [Build] Remove unnecessary Torch linkage and consolidate FlashMLA extensions (#77099)
- **代码层面**：`CMakeLists.txt` 给 `spinloop`、`fs_io_C`、`cumem_allocator` 加 `NO_TORCH`；`cmake/external_projects/flashmla.cmake` 把多个 FlashMLA 扩展合并成一个。
- **新手概念课堂**：不是所有 C++ 扩展都需要链接 PyTorch 库。去掉不必要的链接能减小体积、加快链接、减少版本冲突。
- **对你有什么影响**：编译更快、产物体积更小；HIP（AMD）上 `cumem_allocator` 现在正确带 ROCm 宏。

### 6. [3/3][Bugfix][Perf][Blackwell] Fix Zaya SM10x attention mbarrier races and warp-wide mbar_wait (#77118)
- **代码层面**：`vllm/models/zaya/nvidia/cutedsl_highb_decode_attn.py` 里，把 `if lane==0: mbar_wait(...); syncwarp()` 改成所有 lane 都 `mbar_wait`（warp-wide）；在 persistent kernel 结尾加"drain trailing arrivals"逻辑，确保下一轮复用 mbarrier 前所有到达都已消费。
- **新手概念课堂**：mbarrier 像"集合点"，必须所有参与者都到达才能继续。只让 lane 0 等 + syncwarp 存在竞态：lane 0 等到了，其他 lane 可能还没到，syncwarp 后状态不一致。改成全员等更安全。
- **对你有什么影响**：Zaya 模型在 Blackwell 上跑 decode attention 更稳定，减少偶发卡死/结果错误。

### 7. [2/3][Bugfix][Blackwell] Fix 256-col TMEM zero-base trap and missing tcgen05 wait_ld in CuTeDSL kernels (#77095)
- **代码层面**：`kimi_k3/.../kernel.py` 加 `fence_view_async_tmem_load()`；`primitives.py` 删除 `require_zero_tmem` 断言；`experts.py` 里所有 TMEM 列地址改为 `tmem + col`（显式加基址），不再假设基址是 0。
- **新手概念课堂**：TMEM 地址是"基址 + 列偏移"。以前代码假设基址=0，一旦分配器给了非零基址就 trap。现在显式传播基址。
- **对你有什么影响**：Kimi-K3 在 Blackwell 上不再因 TMEM 基址非零而 trap；异步 TMEM load 后加了 fence 保证读到最新值。

### 8. [Bugfix][EPD] Declare embedding fields for Muse Glimmer (#76016)
- **代码层面**：`tests/models/multimodal/processing/test_muse_glimmer.py` 新增测试；`MuseGlimmerMultiModalDataParser` 支持 `image_embeds`/`video_embeds` 字段，`parse_mm_data` 在收到 embeds 但缺 grid_thw 时报错。
- **新手概念课堂**：EPD（Encoder-Prefill-Decode 分离）架构下，encoder 算完 embedding 传给 prefill 节点。模型必须"声明"自己接受哪些字段，否则元数据无法 roundtrip。
- **对你有什么影响**：用 Muse Glimmer + EPD 时，embedding 能正确传递；如果传了 embeds 却没传 grid_thw 会明确报错而不是静默出错。

### 9. [Perf] [Qwen 3.5] [XPU] Support sequence parallelism with Fused AG-GEMM/GEMM-RS for MoE (#73110)
- **代码层面**：`tests/models/qwen3_5/test_sequence_parallel.py` 扩展测试覆盖 MoE 模型和 DP+EP 场景；XPU 上 MoE 层支持序列并行（把 token 分片到各 rank，用 fused all-gather+GEMM 和 GEMM+reduce-scatter）。
- **新手概念课堂**：序列并行 = 把一条长序列切成几段分给不同 GPU，算完再拼。融合 AG/RS 能把通信和计算重叠，减少等待。
- **对你有什么影响**：Intel XPU 上跑 Qwen3.5 MoE 长序列时吞吐提升；DP+EP 组合也能用 SP。

### 10. [Build] Focus Harry Chen's CODEOWNERS reviews on build and packaging (#77103)
- **代码层面**：`.github/CODEOWNERS` 里把 `/.buildkite` 的 owner 从 `@Harry-Chen @khluu` 收窄为 `@khluu`，只保留 nightly index 脚本和 `setup.py` 给 `@Harry-Chen`。
- **新手概念课堂**：CODEOWNERS 决定 PR 需要谁 review。收窄范围让 review 负载更聚焦。
- **对你有什么影响**：只影响贡献者的 review 流程，普通用户无感知。

### 11. [MM] Support mm_device_do_normalize for HyperCLOVA X V2 (#75973)
- **代码层面**：`docs/design/mm_processing.md` 表格加一行；新增 `tests/models/multimodal/generation_ppl_test/test_hyperclovax_vision_v2.py`；`hyperclovax_vision_v2.py` 接入 `build_mm_input_norm`。
- **新手概念课堂**：`mm_device_do_normalize` = 把图像归一化搬到 GPU 上做，省 CPU 时间。模型要"支持"它，意味着它的预处理链路要能接受未归一化的 uint8 输入。
- **对你有什么影响**：HyperCLOVA X V2 用户可以用 GPU 归一化加速预处理；PPL 测试验证数值等价。

### 12. [KV Offload] Remove key positions from ReqContext (#76877)
- **代码层面**：`tests/v1/kv_connector/unit/offloading_connector/test_events.py` 和 `test_scheduler.py` 里 `register_boundary_key(group_idx, b)` 改为 `boundary_key(group_idx, b)` 或 `register_boundary_key(group, b)`；`ReqContext` 不再存 key positions，改为按需查询。
- **新手概念课堂**：`ReqContext` 是请求的"上下文快照"。原来把每个 key 的位置都塞进去，内存大且容易过期；改成"需要时问 scheduler 要"，更轻量。
- **对你有什么影响**：KV offload 内存占用降低；内部 API 变更，外部插件如果直接访问 `ReqContext` 的 key positions 需要适配。

### 13. [Bugfix][Multimodal] Reject non-uint8 pixels with mm_device_do_normalize (#75564)
- **代码层面**：`docs/features/multimodal_inputs.md` 加说明；`tests/entrypoints/unit_tests/llm/test_prompt_validation.py` 新增 `test_require_uint8_pixels_with_device_normalize`；`tests/multimodal/test_processing.py` 参数化测试 dtype × modality × normalize 开关；处理链路里加 dtype 校验。
- **新手概念课堂**：uint8 是 0-255 的整数像素，float32 是 0.0-1.0 的浮点。归一化公式不同，混用会得到错误结果。现在显式拒绝。
- **对你有什么影响**：如果你用 `qwen_vl_utils` 传 float32 帧，需要设 `mm_device_do_normalize=False` 或手动转 uint8；否则会报错（这是好事，避免静默算错）。

### 14. [Bugfix][KV Connector] Reconcile local hits when draft attention lags (#66132)
- **代码层面**：`vllm/v1/core/kv_cache_manager.py` 的 `get_computed_blocks_for_connector` 里，判断条件从"只有某组 hit > full-attention hit"扩展为"或存在 prefix_cacheable 且非 Mamba 的组 hit < full-attention hit"，此时回退到 `get_computed_blocks` 做对齐。
- **新手概念课堂**：混合模型里，full-attention 层和 draft 层可能有不同的 prefix 命中长度。如果 draft 层命中更短，full-attention 的命中边界上 draft KV 是缺失的，不能直接复用。
- **对你有什么影响**：投机解码 + 前缀缓存 + 混合模型组合下，不再出现"用了不完整的 KV 导致输出错乱"；命中长度可能略降但正确性保证。

### 15. [Build] Consolidate CUDA architecture selection and compilation helpers in cmake/cuda.cmake (#76895)
- **代码层面**：`AGENTS.md` 更新指引；`CMakeLists.txt` 里大段 CUDA 架构选择逻辑抽到 `cmake/cuda.cmake` 的 `vllm_check_cuda_toolchain()` / `vllm_configure_cuda_archs()`。
- **新手概念课堂**：把散落在主 CMakeLists 里的逻辑抽成函数，主文件更清晰，也方便单独测试/复用。
- **对你有什么影响**：编译行为不变，但如果你改过 `CMakeLists.txt` 里的架构逻辑，需要去 `cmake/cuda.cmake` 找；文档也指向新位置。

### 16. [Perf][LoRA] Specialize aligned A loads in fused MoE LoRA (#70898)
- **代码层面**：`tests/lora/test_fused_moe_lora_kernel.py` 新增 `test_fused_moe_lora_one_shot_lora_a_alignment`；`fused_moe_lora_op.py` 新增 `_can_use_aligned_lora_a` 判断，对齐时走特化路径（更快的向量化加载），不对齐回退通用路径。
- **新手概念课堂**：GPU 加载内存时，地址对齐（如 16 字节对齐）能用更宽的指令一次搬更多数据。LoRA A 矩阵如果对齐，就能走快路径。
- **对你有什么影响**：MoE + LoRA 场景下吞吐提升；数值结果与通用路径完全一致（测试用 `atol=0, rtol=0` 验证）。

### 17. [1/3][Bugfix][Blackwell] Propagate TMEM base and harden tcgen05 lifecycle across _tcgen05 callers (#77071)
- **代码层面**：`vllm/cute_utils/_tcgen05.py` 的 `alloc` 加 `num_cols` 参数、`dealloc` 加 `tmem_base` 和 `num_cols` 参数；`ld`/`st`/`ld_red_max` 里 `(row<<16) | col` 改成 `(row<<16) + col`（让 ptxas 能折叠常量偏移）；`gemm_rs_ar.py` 等调用方传播基址。
- **新手概念课堂**：TMEM 地址编码是"行号在高 16 位、列号在低 16 位"。用 `|`（按位或）假设列号不溢出到高位；用 `+`（加法）让编译器能重排 `(row<<16) + (base + imm)`，生成更好的 `tmem[UR+imm]` 指令。
- **对你有什么影响**：Blackwell 上 CuTeDSL 内核更稳定；这是三连修的第一环，为后续 #77095、#77118 打基础。

### 18. [XPU] quick fix for mrope (#73011)
- **代码层面**：`vllm/_xpu_ops.py` 新增 `_multimodal_rotary_embedding_impl` 并注册为 `xpu_multimodal_rotary_embedding` 自定义算子；`mrope.py` 的 `forward_xpu` 在 `positions.ndim == 2`（多模态位置）时走 XPU 算子，`ndim == 1`（纯文本）走 `_forward_text_rope`。
- **新手概念课堂**：M-RoPE（多模态 RoPE）对图像/视频的 (t, h, w) 三维位置分别做旋转，和纯文本的一维位置不同。XPU 之前直接复用 CUDA 路径可能有问题，现在有专用算子。
- **对你有什么影响**：Intel XPU 上跑 Qwen2.5-VL 等多模态模型时位置编码正确，不再走错路径。

### 19. [Bugfix][Rust Frontend] Probe typed content in developer messages (#76923)
- **代码层面**：`rust/src/chat/src/renderer/hf/format.rs` 新增 `typed_developer` 能力探测和 `PROBE_DEVELOPER` 常量；`supports_typed_content` 里 `ChatMessage::Developer` 从"一律 false"改为"探测通过且能渲染媒体才 true"。
- **新手概念课堂**：chat template 对 `developer` 角色的支持因模型而异。Rust 前端通过"探测"（用探针消息渲染一次看结果）判断模板是否支持 typed content（结构化内容块），而不是硬编码。
- **对你有什么影响**：用支持 `developer` 角色的模型（如某些新模型）时，developer 消息的结构化内容能正确渲染，不再被降级成纯文本。

### 20. [KV Offload] Reserve a committed load with pins in the CPU manager (#74198)
- **代码层面**：`tests/v1/kv_offload/cpu/test_manager.py` 新增 `test_commit_pin_keeps_a_chunk_through_store_pressure` 等测试；CPU manager 在 `commit_hits` 后对 committed key 加 pin，直到 `prepare_load`/`complete_load` 或调度结束才释放。
- **新手概念课堂**：pin 就像"预订座位"——你说要坐这个位子（commit 要加载），在真正坐下（load 完成）之前，别人（store 腾空间）不能把你预订的位子占走。
- **对你有什么影响**：KV offload 在高压（大量 store + load 并发）下不再出现"commit 成功但 load 时 key 已被淘汰"的偶发失败，稳定性提升。

## sglang
## 💡 今日关键词

- **关键词：异构硬件适配（XPU / NPU / MLU / AMD）**
  - 一句话通俗解释：同一套 SGLang 代码要能在 Intel XPU、华为昇腾 NPU、寒武纪 MLU、AMD MI300/MI355X 等不同芯片上跑起来。
  - 为什么社区在关注：今天 20 个 commit 里至少 7 个是平台适配（XPU graph、NPU DeepSeek-V3.2 部署、MLU sampling、AMD TLX 内核、AMD muse-spark）。这说明推理引擎的竞争已经从"只支持 NVIDIA"变成"全芯片覆盖"。
  - 对新手意味着什么：如果你熟悉某个国产/非 NVIDIA 平台，这类适配工作门槛低、缺口大，是很好的切入点和简历亮点。

- **关键词：投机解码（Speculative Decoding）与采样内核的数值稳定性**
  - 一句话通俗解释：用小模型先"猜"几个 token，大模型再一次性验证，加速生成；而验证过程依赖 softmax、top-k/top-p 重归一化等采样内核。
  - 为什么社区在关注：Commit 20 修了 4096 列全 `-inf` 导致 NaN 的 bug，Commit 11 给 MLU 补了原生采样与投机验证，说明投机解码正在被推到更多硬件、更多边界场景。
  - 对新手意味着什么：数值稳定性（NaN、inf、溢出）是推理内核的常见坑，学会写"边界条件测试"是内核工程师的基本功。

- **关键词：弹性 EP（Elastic Expert Parallelism）与容错**
  - 一句话通俗解释：MoE 模型的专家分布在不同 GPU 上，节点挂了或要扩缩容时，能动态调整专家分布而不重启整个服务。
  - 为什么社区在关注：Commit 18 给 Mooncake 后端加了 scale-down 和故障轮询，Commit 13 让 draft KV ring 在注意力 TP 变化时可复制。这是大规模线上服务"高可用"的刚需。
  - 对新手意味着什么：分布式系统的容错、状态一致性是长期稀缺的技能，值得投入。

- **关键词：MoE 权重搬运性能优化（EPLB）**
  - 一句话通俗解释：MoE 模型在负载均衡时要把专家权重从一张卡搬到另一张卡，今天的 Commit 3 用 Triton 把多次拷贝融合成一次 GPU launch。
  - 为什么社区在关注：MoE 已成为主流架构（DeepSeek 系列），专家重排（EPLB）的搬运开销直接影响服务吞吐。
  - 对新手意味着什么：学会写 Triton kernel 做"融合拷贝"是高性能推理的硬技能。

- **关键词：调度器可扩展性（in-process sink / mixed chunked prefill）**
  - 一句话通俗解释：调度器可以不走 ZMQ 直接把输出交给进程内回调；同时把"新请求 prefill"和"老请求 decode"混在一个 batch 里跑，并支持返回 logprob。
  - 为什么社区在关注：Commit 15、16 都是调度器层面的功能扩展，说明 SGLang 在往"可嵌入、可编程"的方向走。
  - 对新手意味着什么：调度器是推理引擎的大脑，理解它比调参更有长期价值。

## 🧪 重要知识点 & 动手实验

- **知识点 1：Triton 内核的数值稳定性——全 `-inf` 块的 softmax**
  - **是什么**：softmax 计算 `exp(x - max(x)) / sum(...)`。如果一整块输入都是 `-inf`，`max` 也是 `-inf`，`-inf - (-inf) = NaN`，整行结果被污染。
  - **为什么重要**：投机解码、masked logits、padding 场景下经常出现全 `-inf` 块。不懂这个坑，线上会偶发 NaN 导致输出乱码或崩溃。
  - **动手试试**：写一个最小复现脚本，对比"朴素实现"和"安全实现"：
    ```python
    import torch
    # 朴素：全 -inf 块
    x = torch.tensor([[-float("inf"), -float("inf"), 1.0, 2.0]])
    m = x.max(dim=-1, keepdim=True).values
    naive = torch.exp(x - m)
    print("naive:", naive)

    # 安全：对 -inf 的 max 做替换
    safe_m = torch.where(m == -float("inf"), torch.zeros_like(m), m)
    safe = torch.exp(x - safe_m)
    print("safe:", safe)
    ```
  - **预期结果**：`naive` 里出现 `nan`；`safe` 里前两列是 `0.0`、后两列正常。理解"为什么要在 max 为 -inf 时把偏移量置 0"。

- **知识点 2：量化配置的"空字典 vs None"陷阱（ModelOpt `packed_modules_mapping`）**
  - **是什么**：Python 里 `x or {}` 会把"调用方传进来的空 dict"替换成一个新 dict，导致调用方后续往原 dict 里填的内容丢失。
  - **为什么重要**：量化配置经常被模型构造时动态填充（比如融合后的 QKV 名字）。用 `or {}` 而不是 `is None` 判断，会让模型静默地拿不到映射，报 `TypeError: NoneType is not iterable` 或行为错误。
  - **动手试试**：
    ```python
    d = {}
    def f_bad(m): return m or {}
    def f_good(m): return {} if m is None else m

    r_bad = f_bad(d); d["qkv"] = ["q", "k", "v"]
    r_good = f_good(d)
    print("bad  sees:", r_bad)   # {} —— 调用方填的丢了
    print("good sees:", r_good)  # {'qkv': [...]} —— 保留引用
    ```
  - **预期结果**：`bad` 是空字典，`good` 能看到调用方后续填入的键。学会"区分 None 和空容器"这个 Python 惯用法。

- **知识点 3：混合 chunked prefill 中 decode 行的 logprob 起点**
  - **是什么**：把新请求的 prefill 和正在 decode 的老请求混在一个 batch 里时，decode 行只有 1 个 token（上一步的输出），它的 logprob 已经返回过了，所以 `extend_logprob_start_lens` 应该是 `1`（跳过），而不是 `0`。
  - **为什么重要**：如果填 `0`，会把上一步已经返回过的 token 的 logprob 再算一遍，导致 `input_token_logprobs` 长度和 `prompt_tokens` 不一致，客户端校验失败。
  - **动手试试**：跑一下仓库里新增的测试（需要起服务，或直接读测试代码理解断言逻辑）：
    ```bash
    cd test/registered/scheduler
    python -m pytest test_mixed_chunked_prefill.py -v -k test_logprobs
    ```
    重点看测试里这两行断言：
    ```python
    self.assertEqual(len(meta["input_token_logprobs"]), meta["prompt_tokens"])
    self.assertEqual(len(meta["input_top_logprobs"]), meta["prompt_tokens"])
    ```
  - **预期结果**：测试通过，说明每个请求返回的 logprob 数量严格等于 prompt token 数。理解"混合 batch 里每个请求的语义边界"。

- **知识点 4：Triton 融合拷贝——一次 GPU launch 搬多个张量**
  - **是什么**：EPLB 要把专家的多个权重张量（gate/up/down 等）从源槽位搬到目标槽位。朴素做法是每个张量 launch 一次 kernel；Commit 3 用一个 packed buffer 把所有张量对齐到 4KiB 块，一次 launch 完成。
  - **为什么重要**：GPU kernel launch 有固定开销，张量越多、batch 越小，launch 开销占比越高。融合是推理性能优化的常规手段。
  - **动手试试**：读 `python/sglang/kernels/ops/moe/eplb_copy_rows.py` 的 `packed_row_width` 和 `_move`，然后写一个最小 Triton 融合拷贝 demo（需要 CUDA 环境）：
    ```python
    # 伪代码思路：把两个 shape=[N, D1] 和 [N, D2] 的张量打包到 [N, D1_pad+D2_pad]
    # 一次 kernel 同时处理两个张量，用偏移量区分
    import triton, triton.language as tl
    # ... 参考仓库实现
    ```
  - **预期结果**：理解"块对齐（block-aligned）"和"用偏移量在单 kernel 内分发"两个核心技巧。能说出为什么对齐到 1024/4KiB。

- **知识点 5：注意力层注册表——让外部模型接入自定义后端**
  - **是什么**：Commit 14 引入了 `FULL_PREFILL_CUDA_GRAPH_BACKENDS` 和 `PAGE_MAJOR_KV_LAYOUT_BACKENDS` 两个注册表，外部模型/后端可以声明"我支持完整 prefill CUDA graph"或"我读 page-major KV 布局"。
  - **为什么重要**：以前这些支持是硬编码的 `{"fa3", "fa4"}` 集合，外部模型想接入必须改 SGLang 源码。注册表让扩展变成"声明式"，是开源项目可扩展性的标准做法。
  - **动手试试**：在仓库里搜索这两个注册表的使用点，理解它们如何影响启动校验：
    ```bash
    cd python/sglang/srt
    grep -rn "FULL_PREFILL_CUDA_GRAPH_BACKENDS\|PAGE_MAJOR_KV_LAYOUT_BACKENDS" .
    ```
  - **预期结果**：找到 `attention_registry.py` 里的定义和 `kv_cache_hook.py` 里的使用。理解"注册表模式（registry pattern）"如何解耦核心逻辑与扩展。

## 🔥 重要更新

- **Commit 1 & 10（simulator 修复）**：模拟器对 CP/DCP/attention DP/EP 布局和 PP 时序的修正，影响所有用 simulator 做容量规划的用户，尤其是多节点 attention DP 场景。
- **Commit 13（disaggregation draft KV ring）**：允许复制的 draft KV ring 跨不同 attention TP 大小传输，修复了 PD 分离场景下投机解码的兼容性问题。
- **Commit 15（mixed chunked prefill + return_logprob）**：解除了"混合 chunked prefill 不支持 return_logprob"的长期 TODO，对需要 logprob 的 RL/评测场景影响大。
- **Commit 18（Mooncake Elastic EP scale-down + 故障轮询）**：MoE 大规模部署的容错能力增强，支持 scale-down 时复用 CUDA graph。

## 📋 逐条解读

### 1. [Fix] simulator: Preserve CP, DCP, attention DP and EP layouts and correct PP timing (#58780)
- **代码层面**：改的是 `tools/sglang-simulator/README.md` 和 `simulation/sglang/disaggregation.py`。核心是让模拟器在"折叠 worker"（把多个物理 rank 折到一个进程）时，仍按部署拓扑（CP/DCP/attention DP/EP）来算模型大小和 KV 容量；同时修正了 PP（流水线并行）的 hop 计时逻辑——只有所有副本都在 decode 时才用 decode 的通信开销，否则用 prefill 的。
- **新手概念课堂**：模拟器就像"没有真 GPU 也能预演推理"的沙盘。折叠 worker 好比把 8 个工位塞进 2 个房间，但工位编号和分工不能乱，否则沙盘算出来的容量和真实部署对不上。
- **对你有什么影响**：如果你用 simulator 做容量规划，之前多节点 attention DP 的估算可能不准，升级后更贴近真实。

### 2. [Fix] quantization: Default ModelOpt packed_modules_mapping to an empty dict (#56868)
- **代码层面**：改 `modelopt_quant.py` 的 `__init__`，把 `self.packed_modules_mapping = packed_modules_mapping` 改成 `{} if packed_modules_mapping is None else packed_modules_mapping`，避免 `or {}` 破坏调用方传入的空 dict 引用。附带新增单元测试。
- **新手概念课堂**：`or {}` 看似安全，实则会把"空字典"这个合法对象替换掉。就像朋友给你一个空盒子让你往里装东西，你却说"空的不要"换了个新盒子，结果朋友往原盒子里装的东西你永远看不到。
- **对你有什么影响**：直接用 `ModelOptFp4Config.from_config` 且不传 `packed_modules_mapping` 时不再报 `TypeError`。

### 3. [Perf] eplb: FlashRebalance — fuse expert weight copies and pipeline peer-grouped transfers (#59322)
- **代码层面**：新增 `kernels/ops/moe/eplb_copy_rows.py`，用 Triton 把多个专家权重张量的 gather/install 融合成单次 kernel launch，按 4KiB 块对齐打包到 int32 buffer；并 pipeline 化 peer-grouped 传输。
- **新手概念课堂**：GPU 每次启动 kernel 都有"叫号"开销。把 10 次小搬运合成 1 次大搬运，就像把 10 趟快递合并成 1 趟，省的是"叫号"时间而不是搬运时间。
- **对你有什么影响**：MoE 模型做专家重排（负载均衡）时吞吐更高，尤其是频繁 rebalance 的线上服务。

### 4. [Feat] [Intel] cpu: Add W8A8 FP8 GEMM and linear path (#55170)
- **代码层面**：改 `pyproject_cpu.toml` 升级 torch 到 2.15；改 CPU 内核的 CMakeLists 和 `common.h`，从检测 AVX10.2 改为检测 AMX-FP8（Intel 新指令集），新增 W8A8 FP8 GEMM 的 CPU 线性路径。
- **新手概念课堂**：AMX-FP8 是 Intel 给 CPU 加的"矩阵乘法加速器"，类似 GPU 的 Tensor Core。W8A8 指权重和激活都用 8 位 FP8 存储，省内存、提吞吐。
- **对你有什么影响**：Intel CPU 上跑量化模型更快了，但需要较新的 CPU（支持 AMX-FP8）和 torch 2.15。

### 5. [Fix] [SM120] diffusion: Fix Vidu S3 INT8 weight_scale layout and enable TP fused SwiGLU (#56439)
- **代码层面**：改 `vidu_s3_int8.py`，给 `grouped_matmul` 加 `W_SCALE_N`/`W_SCALE_G` 参数修正 weight_scale 的布局（原来是按 `GROUPS` 步长读，实际可能是转置存储）；把 scale 加载提前以掩盖延迟；用 `rcp_rn + FMA 修正` 替代 `div_rn` 加速量化；启用 TP 融合 SwiGLU。
- **新手概念课堂**：weight_scale 是每个权重块的"缩放系数"，布局错了就像把行优先的表格按列优先读，数值全乱。`rcp_rn`（倒数）比 `div_rn`（除法）快，配合一次 FMA 修正精度。
- **对你有什么影响**：视频扩散模型 Vidu S3 在 SM120（RTX 50 系）上 INT8 推理更准更快。

### 6. [Fix] docs: Preserve responsive homepage blog cards during LMSYS sync (#60816)
- **代码层面**：改 `docs/index.mdx`，把 grid 的 `minmax(300px, 1fr)` 改成 `minmax(min(100%, 300px), 1fr)` 防止窄屏溢出；给博客封面图加 `noZoom`；调整日期文字透明度。
- **新手概念课堂**：`min(100%, 300px)` 是 CSS 的"取较小值"，保证卡片在窄屏上不会超过容器宽度。`noZoom` 是文档站自定义属性，禁止点击图片放大。
- **对你有什么影响**：手机上看 SGLang 文档首页，博客卡片不再横向溢出。

### 7. [Fix] [XPU] graph: Complete prefill full/breakable graph and context-aware decode graph support on XPU (#60234)
- **代码层面**：新增 `breakable_xpu_graph_backend.py`；改 `platform_hook.py`，XPU decode graph 只允许 `full`（移除 `breakable`），不支持时直接抛 ValueError 而非警告降级；prefill 支持 full 和 breakable；decode graph 支持 context-aware 变体。
- **新手概念课堂**：CUDA graph 是把一串 kernel 调用录下来一次性回放，省 launch 开销。"breakable" 是在图中间留"断点"（比如 attention/MoE 边界），允许中间插入动态逻辑。
- **对你有什么影响**：Intel XPU 上 prefill 阶段可以开 graph 加速了，decode 的 context-aware graph 让长上下文场景更高效。

### 8. [Doc] [NPU] cookbook: Add Ascend A3 deployment scenarios for DeepSeek-v3.2 (#49167)
- **代码层面**：改 `DeepSeek-V3_2.mdx`，新增 3.3 节 Ascend NPU 部署指南：4 台 A3 服务器做 2P2D（2 prefill + 2 decode），每台 8 卡 16 die，prefill 用 CP16/EP16，decode 用 attention DP16/EP16，镜像 `quay.io/ascend/sglang:v0.5.18-cann9.0.0-a3`。
- **新手概念课堂**：PD 分离是把"读 prompt"（prefill）和"生成 token"（decode）拆到不同机器，各用最适合的并行策略。A3 每张卡有两个 die（芯片裸片），所以 8 卡 = 16 个逻辑设备。
- **对你有什么影响**：在华为昇腾上部署 DeepSeek-V3.2 有了可照抄的配置模板，但文档明确说"未端到端验证"，需自行验证内存和精度。

### 9. [Perf] [AMD] muse-spark: Fuse the split-K QKV and router/pooler GEMMs, add a TLX all-reduce, and TLX attention for full layers (#55498)
- **代码层面**：改 `tlx_runtime.py` 加 `volatile_spin_loops_kept()` 探测（判断 Triton 是否把 spin-wait 优化掉了）；在 `attention/__init__.py` 注册 3 个 TLX 内核（QKV+norm+rope+cache 融合、verify splitkv、extend attention）；融合 split-K QKV 和 router/pooler GEMM。
- **新手概念课堂**：TLX 是 AMD 的 Triton 扩展，提供更底层的控制（比如显式 barrier、all-reduce）。`volatile` 加载是防止编译器把"等待循环"当成死代码删掉。
- **对你有什么影响**：AMD MI355X 上跑 muse-spark 模型更快，尤其是 full attention 层。

### 10. [Fix] simulator: Improve attention-DP latency prediction for uneven r… (#58772)
- **代码层面**：改 simulator 的 `disaggregation.py` 新增 `C_DecodeRetractionHook`（模拟 KV 回收生命周期）；`pyproject.toml` 加 scipy 依赖；README 说明 attention DP 要收集"均衡和不均衡"两种负载来训练 `latency_model_dp.pkl`。
- **新手概念课堂**：attention DP 下每个 rank 处理的请求数可能不均（有的 rank 忙有的闲），整体延迟由最慢的 rank 决定。训练延迟模型时必须喂"不均衡"样本，否则模型学不到最慢 rank 的行为。
- **对你有什么影响**：用 simulator 预测 attention DP 延迟更准，尤其是请求分布不均的场景。

### 11. [Feat] [MLU] sampling: Support native sampling and speculative verification (#57984)
- **代码层面**：在 `sampling/__init__.py` 注册 MLU 的 `top_k_renorm_prob_torch` 和 `top_p_renorm_prob`；`murmur_hash.py` 加 MLU 分支；`speculative/__init__.py` 注册 MLU 的 `chain_speculative_sampling_target_only`。
- **新手概念课堂**：采样是"从概率分布里抽下一个 token"。top-k/top-p 重归一化是先把概率裁剪再归一化。投机验证需要逐 token 比对草稿和目标的概率，是采样内核的复杂用法。
- **对你有什么影响**：寒武纪 MLU 上可以跑投机解码了，之前可能走 fallback 或报错。

### 12. [Fix] hicache: Import is_cuda for the page-first write-back stream test (#60805)
- **代码层面**：在 `test_hicache_page_first_write_back.py` 补 `from sglang.srt.utils import is_cuda`。
- **新手概念课堂**：`NameError` 是最常见的低级 bug——用了没导入的名字。测试文件漏 import 会导致整组 CI 挂掉。
- **对你有什么影响**：无直接功能影响，但说明 CI 测试在持续维护。

### 13. [Fix] disaggregation: Allow replicated draft KV rings across attention TP sizes (#60118)
- **代码层面**：`KVArgs` 加 `draft_kv_ring_whole_heads` 字段；Mooncake `conn.py` 加 `_draft_ring_rows_replicated` 判断——当源和目标都声明"整头复制"且 stride 一致时，直接整行拷贝而不做 head slice；`_validate_peer_state_layout` 和 `maybe_send_extra` 相应放宽校验。
- **新手概念课堂**：draft KV ring 是投机解码小模型的 KV 缓存。如果每个 rank 都存了完整的 draft KV（而不是按 head 分片），那么不同 attention TP 大小的 prefill/decode 之间可以直接整行传，不用做复杂的 head 切片拼接。
- **对你有什么影响**：PD 分离 + 投机解码场景下，prefill 和 decode 的 attention TP 大小可以不同了。

### 14. [Feat] models: Public attention-layer lookup, FA kernel hooks and page-major backend registration for external models (#49681)
- **代码层面**：`kv_cache_hook.py` 引入 `FULL_PREFILL_CUDA_GRAPH_BACKENDS` 和 `PAGE_MAJOR_KV_LAYOUT_BACKENDS` 注册表；full prefill graph 的校验从硬编码 `{"fa3","fa4"}` 改为"注册表 + 无线性注意力层"；page-major KV 布局允许外部注册后端。
- **新手概念课堂**：注册表模式是"插件系统"的基础——核心代码不写死支持谁，而是查表。外部模型想接入，只需在启动时往表里注册自己。
- **对你有什么影响**：第三方模型/后端接入 SGLang 更容易，不用改核心源码。

### 15. [Fix] scheduler: Support return_logprob with mixed chunked prefill (#48627)
- **代码层面**：`schedule_batch.py` 的 `mix_with_running` 把 decode 行的 `extend_logprob_start_lens` 从 `0` 改成 `1`（跳过已返回的 token）；`scheduler.py` 的 `_mix_prefill_with_running` 移除 `not (new_batch.return_logprob or running_batch.return_logprob)` 限制，改为检查 `not any(r.is_prefill_only for r in new_batch.reqs)`；新增并发测试。
- **新手概念课堂**：混合 chunked prefill 是把"新请求的 prompt 处理"和"老请求的 token 生成"拼成一个 batch 提高 GPU 利用率。之前因为 logprob 语义没理清而禁用，现在每个请求的 logprob 边界算对了。
- **对你有什么影响**：开 `return_logprob=True` 时也能享受 mixed chunked prefill 的吞吐提升。

### 16. [Feat] scheduler: in-process output sink (#49667)
- **代码层面**：`Scheduler.__init__` 加 `output_sink: Optional[SchedulerOutputCallback]` 参数；`init_ipc_channels` 透传；`ipc_channels.py` 加 `CallbackSender`，有 sink 时用回调替代 ZMQ 发送。
- **新手概念课堂**：默认调度器通过 ZMQ 把输出发给 tokenizer/detokenizer 进程。in-process sink 允许把调度器当库用——输出直接回调给你，不走进程间通信。
- **对你有什么影响**：嵌入式使用 SGLang（比如在训练循环里调推理）更方便，少一层 IPC，延迟更低。

### 17. [Fix] mem_cache: Pass v_head_dim to the hybrid linear full-attention pool (#48471)
- **代码层面**：`kv_cache_configurator.py` 在构建 `HybridLinearKVPool` 时传 `v_head_dim=self.model_config.v_head_dim`；`memory_pool.py` 的 `HybridLinearKVPool.__init__` 加 `v_head_dim` 参数并传给内部 full KV pool；新增单元测试验证 key buffer 最后一维是 192、v_head_dim 是 128。
- **新手概念课堂**：有些模型（如 MLA 变体）的 Q/K 维度（192）和 V 维度（128）不同。之前 hybrid linear pool 没传 v_head_dim，导致 V 按 Q 的维度分配，浪费显存或形状错误。
- **对你有什么影响**：混合线性注意力模型（Mamba + full attention）的 KV 显存更省，形状正确。

### 18. [Feat] moe: Add Mooncake Elastic EP scale-down and fault polling support (#58644)
- **代码层面**：`exec_.py` 更新 `elastic_ep_reuse_cuda_graph` 说明支持 mooncake；`parallel_hook.py` 放宽校验（mooncake 可复用 CUDA graph，recover 模式要求 `ep_join_rank_offset > 0`）；`elastic_ep.py` 给 mooncake 后端挂上 `_poll_faults_mooncake`。
- **新手概念课堂**：弹性 EP 是"MoE 专家可以动态增减"。scale-down 时如果复用 CUDA graph，graph 里记录的 dispatch 宽度还是旧的，需要传输层把退役 rank 屏蔽掉（mask）。fault polling 是定期检查有没有节点挂了。
- **对你有什么影响**：Mooncake 后端的 MoE 服务支持缩容和故障检测了，大规模部署更稳。

### 19. [Feat] [NPU] deepseek-v4.1: Support encoder and decoder SWA bounded replay for A5 (#53720)
- **代码层面**：`deepseek_v4_hook.py` 加 `_is_npu_arch35()` 判断，把 Ascend 950 加入 encoder SWA bounded replay 的允许硬件；`ascend_backend.py` 在 `full_to_swa_index_mapping is None` 时跳过 SWA block table 构建（encoder replay 场景没有这个映射）。
- **新手概念课堂**：SWA（Sliding Window Attention）只关注最近 N 个 token。"bounded replay" 是 NPU 上的一种图回放优化，把 SWA 限制在请求窗口内。encoder replay 场景下 SWA 不需要从 full attention 映射过来。
- **对你有什么影响**：昇腾 A5（950）上跑 DeepSeek-V4.1 的 encoder/decoder 可以用 SWA bounded replay 加速。

### 20. [Fix] spec: Keep wide_row_softmax_triton finite when a 4096-column block is all -inf (#55692)
- **代码层面**：`multi_layer_eagle.py` 的 `_wide_row_softmax_partials_kernel` 里，`m = tl.max(z, axis=0)` 后加 `safe_m = tl.where(m == -float("inf"), 0.0, m)`，用 `safe_m` 做 `exp(z - safe_m)`；新增 `test_wide_row_softmax.py` 覆盖 masked_block、masked_tail、only_one_block_alive、alternating 等边界。
- **新手概念课堂**：4096 列一块的 softmax，如果某块全是 `-inf`（被 mask 掉或纯 padding），`max` 是 `-inf`，`-inf - (-inf)` 在浮点里是 `NaN`，`exp(NaN)` 还是 `NaN`，整行结果报废。把偏移量在 `-inf` 时换成 `0`，`exp(-inf - 0) = 0`，正确表示"这块没质量"。
- **对你有什么影响**：投机解码在长词表、大量 mask 的场景下不再偶发 NaN 输出。

---
> 🤖 Generated by [daily-llm-tracker](https://github.com/ball-out-of-tune/daily-llm-tracker)