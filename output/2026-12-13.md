# 🚀 vLLM & SGLang 每日更新 — 2026-12-13

> 自动生成于 2026-12-13 14:59 UTC | AI 解读: ✅ 含代码解读

## vllm
## 💡 今日关键词

- **关键词：KV Offload（KV 缓存卸载）**
  - **一句话解释**：把 GPU 显存里放不下的 KV 缓存挪到 CPU 内存或磁盘上，需要时再搬回来，省显存。
  - **为什么社区在关注**：今天 20 个 commit 里有 7 个（#73835、#73777、#73369、#71301、#56928、#73213、#73351）都在改这块，说明长上下文推理的显存瓶颈是当下最痛的痛点之一，同时这也说明这个子系统正在快速成熟、开始补测试和指标了。
  - **对新手意味着什么**：如果你在学 LLM 推理优化，KV cache 管理（分页、前缀缓存、卸载、分层存储）是必修课，而且这块代码还在高速演进，有大量可参与的 issue。

- **关键词：多模态缓存一致性（Multimodal Cache Hashing）**
  - **一句话解释**：多模态输入（图片/视频/音频）做缓存时，要把"解码参数"也算进哈希，否则参数变了却命中旧缓存，结果就错了。
  - **为什么社区在关注**：#67561 和 #73919 都在这条线上，说明多模态 + 缓存的组合正在暴露越来越多"看起来对、其实错"的隐蔽 bug。
  - **对新手意味着什么**：缓存不是简单存 key-value，key 的设计本身就是一门学问。学好后端/系统方向的同学可以重点看这类"哈希口径"问题。

- **关键词：异构平台适配（ROCm / AMD GPU）**
  - **一句话解释**：同一份代码要能在 NVIDIA CUDA 和 AMD ROCm 上跑，很多"只在 CUDA 上成立"的假设要逐个拆掉。
  - **为什么社区在关注**：#72527、#71778 都是 ROCm 相关，加上 #69488 的 batch invariance 也明确标注 CUDA only，说明 AMD 生态正在被认真对待，但仍有大量边角没对齐。
  - **对新手意味着什么**：会写"平台无关"的代码（`is_cuda_alike()` 而不是 `is_cuda()`）是加分项，AMD 相关岗位和贡献机会在变多。

- **关键词：批不变性（Batch Invariance）**
  - **一句话解释**：同一个请求，不管它跟多少其他请求拼在一个 batch 里，输出结果必须逐 bit 相同。
  - **为什么社区在关注**：#69488 把 GDN（GatedDeltaNet）层也纳入了批不变性，说明这个特性正从"少数 dense 模型"扩展到混合架构模型，是 RL 训练/可复现推理的刚需。
  - **对新手意味着什么**：这是理解 GPU 归约顺序、kernel 实现细节的绝佳切入点，也是"确定性推理"这个新兴方向的入口。

- **关键词：稀疏权重更新（Sparse Weight Patch / RL）**
  - **一句话解释**：RL 训练时只把变化的权重（比如 LoRA 或稀疏 delta）推给推理引擎，而不是整个模型重传。
  - **为什么社区在关注**：#66944 修的是"用 NaN 当占位符"这种巧妙的 trick 在特定 loader 下会漏出 NaN 的 bug，说明 RL 与推理引擎的耦合越来越深。
  - **对新手意味着什么**：RLHF/RLVR 工程化是热门方向，理解"权重如何高效同步"比只会调 API 有价值得多。

---

## 🧪 重要知识点 & 动手实验

### 知识点 1：KV Cache 卸载与分层存储（KV Offloading）

- **是什么**：GPU 显存不够放 KV cache 时，把暂时不用的块搬到 CPU 内存（甚至磁盘），需要时再搬回来，用带宽换容量。
- **为什么重要**：长上下文（128K+）场景下 KV cache 能吃掉几十 GB 显存。不懂这套机制，你会遇到"OOM 但 GPU 利用率很低"的诡异现象；调 `cpu_bytes_to_use` 之类的参数时也完全靠猜。
- **动手试试**：
  ```bash
  # 1. 先看看 offloading 相关的测试，理解它的行为契约
  cd vllm
  pytest tests/v1/kv_offload/cpu/test_retention.py -v -k "retain_counts_each_key_per_lease"

  # 2. 跑一个带 offloading 的最小配置（需要 GPU）
  python -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen2.5-0.5B-Instruct \
    --kv-transfer-config '{"kv_connector":"OffloadingConnector","kv_role":"kv_both","kv_connector_extra_config":{"cpu_bytes_to_use": 1073741824}}' \
    --max-model-len 8192

  # 3. 另开终端看指标（commit #73835 新增的）
  curl -s localhost:8000/metrics | grep kv_offload
  ```
- **预期结果**：能看到 `vllm:kv_offload_hint_keys`、`vllm:kv_offload_cpu_cache_usage_perc` 等指标；测试用例通过说明你理解了"每个 lease 对每个 key 只计一次"的语义。

### 知识点 2：多模态缓存的哈希口径（Cache Key Design）

- **是什么**：缓存命中靠哈希比对，但哈希里必须包含"所有影响结果的输入"，包括解码参数（如 RGBA 背景色）。
- **为什么重要**：这是最阴险的一类 bug——不报错、不崩溃，只是偶尔返回旧结果。视频以 JPEG 帧序列传入时，实际用的是 `image` 的解码参数，如果哈希只看 `video` 参数就会漏。
- **动手试试**：
  ```python
  # 复制 commit #67561 的测试逻辑，手写一个最小验证
  import numpy as np
  from vllm.multimodal.processing.inputs import ProcessorInputs
  from vllm.multimodal.parse import MultiModalDataParser

  mm = MultiModalDataParser().parse_mm_data(
      {"video": [np.zeros((2, 8, 8, 3), dtype=np.uint8)]}
  )

  def h(bg):
      return ProcessorInputs(
          prompt=[], mm_data_items=mm, mm_uuid_items={"video": [None]},
          media_io_kwargs={"image": {"rgba_background_color": bg}},
      ).get_mm_hashes("test-model", "blake3")["video"][0]

  print(h([255,255,255]) == h([0,0,0]))  # 修复前 True（bug），修复后 False
  ```
- **预期结果**：修复后输出 `False`，说明背景色变了哈希就变了，缓存不会串味。

### 知识点 3：批不变性（Batch Invariance）

- **是什么**：一个 token 无论单独算还是和其他 token 拼成 batch 一起算，得到的浮点结果必须完全一致（rtol=0, atol=0）。
- **为什么重要**：默认的 GPU kernel 会按 batch 大小改变归约顺序，导致 1 ulp 的差异，进而在长生成中放大成完全不同的输出。RL 训练里这会让 reward 不可复现。
- **动手试试**：
  ```bash
  # 开批不变性开关，跑 GDN 混合模型的测试
  VLLM_BATCH_INVARIANT=1 VLLM_TEST_MODEL=Qwen/Qwen3.5-0.8B \
    pytest tests/v1/determinism/test_batch_invariance.py -k "gdn" -v

  # 对比：不开开关，看同一个测试是否失败或结果不同
  VLLM_TEST_MODEL=Qwen/Qwen3.5-0.8B \
    pytest tests/v1/determinism/test_batch_invariance.py -k "bs1_vs_bsN" -v
  ```
- **预期结果**：开启后 `bs1_vs_bsN` 通过（bs=1 和 bs=N 输出逐 bit 相同）；不开时可能失败。你会直观感受到"归约顺序"这个抽象概念的实际影响。

### 知识点 4：平台无关代码（ROCm 适配）

- **是什么**：用 `current_platform.is_cuda_alike()` 代替 `is_cuda()`，让同一段代码在 NVIDIA 和 AMD 上都能走对分支。
- **为什么重要**：`torch.cuda` 在 ROCm 上也能用（HIP 兼容层），但某些 API（比如 `CudaRTLibrary` 的 pin memory 行为）语义不同。写死 `is_cuda()` 会让 AMD 用户静默走错路径。
- **动手试试**：
  ```python
  # 看看 commit #72527 改的那一行在做什么
  from vllm.platforms import current_platform
  print("is_cuda:", current_platform.is_cuda())
  print("is_cuda_alike:", current_platform.is_cuda_alike())
  print("is_rocm:", current_platform.is_rocm())

  # 搜索仓库里还有多少 is_cuda() 的调用（潜在适配点）
  grep -rn "current_platform.is_cuda()" vllm/ | wc -l
  ```
- **预期结果**：在 NVIDIA 上两者都是 True；在 AMD 上 `is_cuda()` 为 False 而 `is_cuda_alike()` 为 True。grep 出来的数量能让你感受到还有多少适配工作。

### 知识点 5：稀疏权重更新中的 NaN 占位符技巧

- **是什么**：稀疏更新时，未变化的元素填 NaN，然后靠 `Tensor.copy_` 的特性（NaN 不覆盖目标？不，是靠 loader 的 elementwise 语义）只写入变化的元素。
- **为什么重要**：这是一种"用数据格式编码控制流"的 hack，非常巧妙但非常脆弱——一旦 loader 不是逐元素 copy 而是 reshape/重排，NaN 就会被真的写进权重，模型直接输出 NaN。
- **动手试试**：
  ```python
  import torch
  # 模拟：目标权重，和带 NaN 的稀疏 patch
  w = torch.tensor([1.0, 2.0, 3.0, 4.0])
  patch = torch.tensor([float('nan'), 20.0, float('nan'), 40.0])

  # 正确做法：mask 掉 NaN 再写
  mask = ~torch.isnan(patch)
  w[mask] = patch[mask]
  print(w)  # tensor([ 1., 20.,  3., 40.])

  # 错误做法：直接 copy_，NaN 会覆盖
  w2 = torch.tensor([1.0, 2.0, 3.0, 4.0])
  w2.copy_(patch)
  print(w2)  # tensor([nan, 20., nan, 40.]) —— 灾难
  ```
- **预期结果**：看到 NaN 真的会污染权重，理解 commit #66944 为什么要给 loader 加 `elementwise=True` 标记。

---

## 🔥 重要更新

- **#71301 [Perf][KV Offload] Take store copies off the host critical path**：把 KV 卸载的拷贝操作从主机关键路径上挪走，直接关系到长上下文推理的吞吐，是今天最有性能影响的一个。
- **#71778 [ROCm][Muse Spark] Monokernel**：AMD 平台上的大改动，编译一次 launcher、peer 超时 fail-stop，说明 AMD 路径正在从"能跑"走向"跑得好"。
- **#69488 [Feature] Batch invariance for Qwen GatedDeltaNet**：把批不变性扩展到混合架构（GDN），是 RL 可复现推理的重要一步。
- **#73517 [Kernel] Remove gptq_gemm and ExllamaLinearKernel**：删掉旧 kernel，是代码清理但影响面广——用老 GPTQ 格式的用户需要注意兼容性。

---

## 📋 逐条解读

### 1. [Test] Check that hybrid models' packed block size hook is used (#74028)

- **代码层面**：只改了 `tests/v1/worker/test_gpu_model_runner.py`，新增一个测试 `test_packed_hybrid_block_size_hook_sets_the_block_size`。它用 monkeypatch 给 Qwen3.5 模型类塞了一个假的 `get_packed_hybrid_block_size` 钩子，然后调用 `Platform.update_block_size_for_backend`，断言钩子被调了一次、返回的 block size 被采纳、Mamba page 没被 padding。
- **新手概念课堂**：混合模型（hybrid model）指同时有普通注意力层和 Mamba/SSM 层的模型。这些层的"页大小"不一样，需要把每层的页打包进一个 block 行里。这个"打包多大"由模型自己通过钩子回答。测试就是防止有人不小心把"问模型"这一步删掉——删掉不会报错，只会静默用错布局。
- **对你有什么影响**：普通用户无感知。但如果你在用 Qwen3.5 这类混合模型，这个测试保证了 KV cache 布局不会被悄悄改坏。

### 2. [Bugfix][Multimodal] Hash image decode options for video/jpeg frames (#67561)

- **代码层面**：改 `vllm/multimodal/processing/inputs.py`，新增 `_MODALITY_MEDIA_IO_KWARGS` 映射，把 `video` 的哈希参数从"只看 video 参数"改成"看 video + image 参数"。原因是 `video/jpeg` 帧列表实际用 image 的解码参数解码。测试在 `tests/multimodal/test_processing.py`。
- **新手概念课堂**：想象你按"文件名+大小"给文件做指纹，但同一个文件名内容可能被不同的压缩参数改过——指纹就失效了。多模态缓存同理：解码参数（比如 RGBA 背景色）变了，像素结果就变了，哈希必须跟着变。
- **对你有什么影响**：如果你用视频输入 + 多模态前缀缓存，以前可能"命中缓存但结果不对"，现在修好了。

### 3. [KV Offload] Count CPU-tier KV hint key outcomes (#73835)

- **代码层面**：在 `rust/src/metrics/src/scheduler/kv_connector/offloading.rs` 新增指标 `vllm:kv_offload_hint_keys`，标签是 `action_type` 和 `outcome`（applied/not_cached/lease_limit/retained）。文档 `docs/features/kv_offloading_usage.md` 加了说明表，测试 `tests/v1/kv_offload/cpu/test_retention.py` 加了 `test_retain_counts_each_key_per_lease`。
- **新手概念课堂**：这是可观测性（observability）。就像快递系统要统计"每个包裹最终是签收了、退回了还是丢了"，KV 卸载也要统计"每个 key 的 retain/invalidate 请求最终生效了没"。没有指标，出问题只能瞎猜。
- **对你有什么影响**：运维/调优时能通过 `/metrics` 看到卸载行为是否按预期工作，比如 `lease_limit` 高说明 lease 上限设小了。

### 4. [Bugfix][KV Offload] Size a drain's partial store by the chunks it may evict (#73777)

- **代码层面**：改的是 offloading connector 的 scheduler 部分（diff 被截断，但从测试 `test_drain_stores_what_fits_beside_the_requests_own_chunks` 可看出）：请求结束时"排空"（drain）剩余 chunk 到 CPU，原来可能错误地按"全部可用空间"计算能存多少，实际上要扣掉请求自己还占着的 chunk（不能自己驱逐自己）。测试覆盖 async_scheduling 开/关两种。
- **新手概念课堂**：就像搬家时算卡车能装多少，不能把"自己已经占着的车位"也算成空位。资源分配里"可用空间"和"可驱逐空间"是两回事。
- **对你有什么影响**：KV 卸载场景下，请求结束时能更正确地保存剩余 KV，提高缓存命中率，减少重复计算。

### 5. [Bugfix][ROCm][Qwen4Exp] Pin the PLE table at its exact size (#72527)

- **代码层面**：`vllm/models/qwen4_exp/common/ngram_embedding.py` 里把 `current_platform.is_cuda()` 改成 `is_cuda_alike()`，让 AMD 也走"精确大小 pin memory"的路径。测试里的 `if current_platform.is_cuda():` 条件断言被去掉，改成无条件断言。
- **新手概念课堂**：PyTorch 的 pinned memory 分配器为了效率会按 2 的幂分配（要 100MB 可能给 128MB）。Qwen4Exp 的 PLE 表很大，这种浪费不可接受，所以直接用 CUDA runtime 精确分配。这个技巧在 ROCm 上同样适用，只是原代码写死了 `is_cuda()`。
- **对你有什么影响**：AMD 用户跑 Qwen4Exp 时显存不再被浪费。

### 6. [KV Offload] Count CPU-tier KV hint action outcomes (#73369)

- **代码层面**：和 #73835 是姊妹 PR。新增 `vllm:kv_offload_hint_actions` 指标（按 action 计数），而 #73835 是 `hint_keys`（按 key 计数）。改 `parse_cpu_actions` 让它返回 `outcomes` 字典，测试 `test_parse_skips_invalid_actions` 等断言更新。
- **新手概念课堂**：一次 `cpu.retain` 动作可能覆盖 100 个 key。"动作数"和"key 数"是两个不同维度的指标——前者看协议层健康度，后者看缓存层效果。
- **对你有什么影响**：调试 KV hint 协议问题时，能区分"是动作被拒了"还是"动作生效了但 key 不在缓存里"。

### 7. [Perf][KV Offload] Take store copies off the host critical path (#71301)

- **代码层面**：改动较大，涉及 worker 的 store/load 处理。核心是新增 `make_compute_wait` 接口：原来 flush 时调 `worker.wait()` 会阻塞主机，现在改成 `make_compute_wait()` 只在计算流上等待，主机可以继续干别的。还调整了 flush 拷贝的提交顺序（必须先于后台任务）。测试 `test_a_flush_makes_compute_wait_on_the_device_and_not_the_host` 等。
- **新手概念课堂**：想象你在厨房做菜，等水烧开时不该傻站着——应该去切菜。GPU 拷贝（D2H）是异步的，`wait()` 是"傻站"，`make_compute_wait()` 是"把等待挂到计算流上，主机继续调度"。这是异步编程的经典模式。
- **对你有什么影响**：KV 卸载开启时，CPU 不再是瓶颈，整体吞吐提升，尤其是高并发场景。

### 8. [Bugfix][KV Offload] Derive the namespace cache dtype from the KV cache specs (#56928)

- **代码层面**：`vllm/distributed/kv_transfer/kv_connector/v1/offloading/config.py` 里，原来用 `cache_config.cache_dtype` 构造 namespace 身份，现在优先用 KV cache spec 里的 `cache_dtype_str`（worker 进程会规范化它，比如 `fp8` → `fp8_ds_mla`）。如果 spec 里是 `"auto"`，则回退到模型 dtype（fp16/bf16）。新增三个测试。
- **新手概念课堂**：namespace 是缓存的"命名空间"，不同配置的 KV cache 不能混用。问题在于：用 mp executor 时，worker 进程改了 `cache_dtype`，但 scheduler 进程看不到——两边算出的 namespace 不一致，缓存就分裂了。解决方案是让"从 worker 传上来的 spec"成为唯一真相源。
- **对你有什么影响**：用多进程 executor + FP8 稀疏 MLA + KV 卸载的组合时，缓存不再因为 executor 选择而失效。

### 9. [Bugfix][KV Offload] Match HiSparse's KV layout for non-MLA models (#73213)

- **代码层面**：`OffloadingConnector.get_required_kvcache_layout` 原来在 hisparse 配置下无脑返回 `"BLHNC"`，现在改成：MLA 模型返回 `"BLHNC"`，非 MLA 返回 `"BLNHC"`，和 `HiSparseConnector` 保持一致。测试 `test_offloading_matches_hisparse_layout` 参数化验证两者一致。
- **新手概念课堂**：KV cache 的内存布局（哪个维度在最外层）必须全局统一，否则不同 connector 对同一块内存的理解不同。`MultiConnector` 组合多个 connector 时，如果它们要求的布局冲突，直接报错。
- **对你有什么影响**：同时用 HiSparse + Offloading 的用户，之前会因布局不匹配启动失败，现在能正常跑了。

### 10. [Bugfix][KV Offload] Release prior pending commit when lookup returns zero hits (#73351)

- **代码层面**：`tests/v1/kv_connector/unit/offloading_connector/test_scheduler.py` 新增 `test_zero_hit_after_deferred_commit_releases_pins`。场景是：一次 lookup 触发 deferred commit（把 pending 的 chunk 提交并 pin 住），结果这次 lookup 零命中，但 pin 没被释放，导致后续无法驱逐。修复是在零命中路径上释放之前 pending commit 的 pin。
- **新手概念课堂**：pin（钉住）是"这块内存别动"的标记，防止正在读的 KV 被驱逐。但如果 pin 了又不用，就成了内存泄漏。这就像图书馆借书——借了不还，别人就借不到。
- **对你有什么影响**：KV 卸载在高并发下的内存泄漏问题得到修复，长期运行更稳定。

### 11. [KV Cache] Revert #67941: refuse mixed page sizes in a multi-group layer-compact layout (#73321)

- **代码层面**：回滚了 #67941。原来允许在 `LBNHC`（layer-compact）布局下支持混合 page size 的多 group 覆盖，现在改回"拒绝"——因为布局应该由 backend selection 阶段唯一决定，运行时静默翻转是危险的。删除了几个相关测试，`test_layer_compact_layout_rejected_for_overlaid_groups` 恢复为无条件拒绝。
- **新手概念课堂**：这是典型的"feature 回滚"。有时候一个特性看起来能用，但在边界情况下会产生难以调试的问题（布局被静默改掉）。工程上宁可显式报错，也不要静默行为不一致。回滚本身也是一种重要的工程能力。
- **对你有什么影响**：如果你依赖 #67941 的混合 page size 覆盖能力（比如某些 MLA + SWA 混合模型），现在会被拒绝并报错，需要改用 block-outer 布局。

### 12. [KV Connector] Support piecewise prefix loading in MultiConnector (#54240)

- **代码层面**：大改动（diff 被截断到 2150 行）。新增 `load_policy: "range_aware"` 配置，允许 `MultiConnector` 的多个子 connector 分段加载同一个 prefix（比如子 A 加载前 1000 token，子 B 加载后 500 token）。要求子 connector 实现 `supports_load_range` 和 `update_state_after_alloc_for_range`。文档 `docs/features/disagg_prefill.md` 新增章节，还支持混合 cache（SWA 各自独立选源）。
- **新手概念课堂**：想象你有两个仓库，一个存了书的前半部分，另一个存了后半部分。以前只能从一个仓库拿，现在可以拼起来。这对 disaggregated prefill（分离式预填充）场景特别有用——不同 tier 存了不同范围的 KV。
- **对你有什么影响**：分离式部署下，prefix 命中率更高，尤其是有多层存储（GPU/CPU/磁盘）时能各取所长。

### 13. [Bugfix][EC] Fix KeyError when a filesystem read lands after an encoder cache reset (#73919)

- **代码层面**：`tests/v1/ec_connector/integration/test_filesystem_tiering.py` 新增集成测试 `test_cache_reset_during_filesystem_read_keeps_request_running`。场景：文件系统读还在进行中，用户调了 `reset_encoder_cache()`，读完成回来时缓存条目已经没了，触发 KeyError。修复（diff 截断）应该是在回调里检查条目是否还存在。
- **新手概念课堂**：异步操作 + 状态重置是经典的竞态条件（race condition）来源。就像你点了外卖，然后取消了订单，外卖员到了发现订单不存在——程序不能崩，要优雅处理。
- **对你有什么影响**：多模态编码缓存（EC）场景下，动态 reset 缓存不会再导致请求崩溃。

### 14. [ROCm][Muse Spark] Monokernel: compile launchers once, fail-stop on peer timeouts, lower HM / HA fixed costs (#71778)

- **代码层面**：`vllm/models/muse_spark/amd/mono/` 下的改动。新增 `compiled_once` 装饰器（launcher 只 trace 一次）、`HealthWords` 健康检查（peer 超时后 fail-stop 而不是静默挂住）、降低 HM/HA 的固定开销。测试新增 `test_health_poll_raises_after_a_timeout`、`test_compiled_once_traces_the_launcher_once` 等。
- **新手概念课堂**：monokernel 是把多个小 kernel 融合成一个大 kernel，减少启动开销。但融合后一旦某个 peer（多 GPU 协同）超时，整个 kernel 会挂死——所以需要"健康字"机制：每个 CTA 写一个状态字，主机轮询发现超时就抛异常。这是分布式 kernel 的容错设计。
- **对你有什么影响**：AMD MI300/MI355 上跑 Muse Spark 模型，启动更快、出错时能快速失败而不是卡死。

### 15. [Bugfix][Model] Skip unbuilt indexer weights in DeepseekV32Model loaders (#68970)

- **代码层面**：`vllm/models/deepseek_v32/amd/model.py` 和 `nvidia/model.py` 的 `load_weights` 里，当 `index_topk_freq > 1` 时某些层不实例化 indexer，但 checkpoint 里仍有这些权重。原来会 KeyError，现在跳过。新增测试 `tests/models/deepseek_v32/test_indexer_skip.py`，并加入 CI。
- **新手概念课堂**：checkpoint（训练好的权重文件）和模型结构不一定一一对应——有些权重在特定配置下用不上。加载器需要"宽容"地跳过，而不是硬报错。这是模型加载的常见模式。
- **对你有什么影响**：用 DeepSeek V3.2 的稀疏 indexer 配置（`index_topk_freq > 1`）时不再加载失败。

### 16. [Feature] Batch invariance for the Qwen GatedDeltaNet (GDN_ATTN) layers (#69488)

- **代码层面**：涉及 `vllm/models/qwen3_5/nvidia/model.py` 的 `Qwen3_5RMSNorm`、GDN 层的 kernel 实现、`vllm/envs.py` 的 `VLLM_BATCH_INVARIANT` 开关传播。测试新增 `tests/models/qwen3_5/test_gemma_add_rms_norm_quant.py` 里的批不变性测试，CI 加了 `VLLM_TEST_MODEL=Qwen/Qwen3.5-0.8B` 的 determinism 测试。文档 `docs/features/batch_invariance.md` 加入 Qwen3.5/3.6 支持列表（CUDA only）。
- **新手概念课堂**：RMSNorm 这种归约操作，默认 kernel 会按 batch 大小改变 warp 分配，导致浮点求和顺序不同，结果差 1 ulp。批不变性要求强制固定归约顺序（比如固定 16-warp 分块），代价是可能稍慢。GDN 层有 recurrent state，更复杂。
- **对你有什么影响**：用 Qwen3.5/3.6 做 RL 训练或需要可复现推理时，开启 `VLLM_BATCH_INVARIANT=1` 现在能保证 batch 大小不影响输出。

### 17. [Bugfix][EC] Count load completion reports from every Ray rank (#71547)

- **代码层面**：`vllm/distributed/ec_transfer/ec_connector/cpu/scheduler/__init__.py` 里，原来一个 load 完成后只等一份报告就 unpin，但 Ray executor 下每个 TP×PCP rank 都会报一次，导致提前 unpin。改成根据 `distributed_executor_backend` 推导期望报告数。测试 `test_ray_load_needs_every_participant_before_unpin`。
- **新手概念课堂**：分布式系统里"完成"是个集合概念——所有参与者都完成才算完成。少等一份报告就 unpin，可能导致别的 rank 还在读时内存被复用，产生数据损坏。这类 bug 在单机测试中很难发现。
- **对你有什么影响**：用 Ray 后端 + EC（encoder cache）时，多 rank 场景下不再出现数据竞争。

### 18. [Bugfix][EC] Fall back when a remote encoding exceeds the CPU region (#71548)

- **代码层面**：`_start_xfer` 里新增检查：如果远程编码需要的 block 数超过共享 region 的总 block 数，直接抛 `_RemoteUnavailable`（表示"永远装不下"），而不是让 cache 内部断言失败或无限等待。`_admit_item` 里捕获并重新抛出这个特定异常。测试 `test_oversized_remote_encoding_is_rejected_before_alloc`。
- **新手概念课堂**：区分"暂时装不下"（等一等就好）和"永远装不下"（别等了，走 fallback）。前者返回 False 让调度器重试，后者抛异常触发降级路径（比如本地重新编码）。这是错误处理的分层设计。
- **对你有什么影响**：超大图片/视频的远程编码请求不再卡死，会优雅降级到本地计算。

### 19. [Kernel] Remove gptq_gemm and ExllamaLinearKernel (#73517)

- **代码层面**：删除 `csrc/quantization/gptq/q_gemm.cu`（换成 `shuffle.cu`，只保留 shuffle kernel）、`csrc/quantization/gptq/compat.cuh` 等文件，`csrc/ops.h` 移除 `gptq_gemm` 声明，`activation_kernels.cu` 移除不再用的 `silu2(float2)`。Python 侧删除 `ExllamaLinearKernel`。总共删了约 2800 行。
- **新手概念课堂**：这是技术债清理。GPTQ 有多种实现（Exllama、Marlin、GPTQModel 等），旧的 Exllama 路径已被 Marlin 等更快的实现取代，留着只会增加维护成本和编译时间。删代码和写代码一样重要。
- **对你有什么影响**：如果你还在用旧的 GPTQ + Exllama 配置，会报错需要迁移到 Marlin。普通用户无感知，编译时间可能略减。

### 20. [Bugfix][RL] Stop sparse weight patches from storing NaN markers (#66944)

- **代码层面**：`vllm/model_executor/model_loader/` 下，稀疏权重更新时用 NaN 作为"未变化"的占位符，靠 loader 的 `Tensor.copy_` 语义保留原值。但如果 loader 不是逐元素 copy（比如 `composed_weight_loader` 做 reshape/重排），NaN 会被真的写进权重。修复：给 loader 加 `elementwise=True` 标记，只有标记了的才支持稀疏更新，否则抛 `NotImplementedError`。文档 `docs/training/weight_updates/engines/nccl.md` 加了说明。测试 `test_sparse_patch_through_mamba_v2_sharded_loader` 参数化 tp_size 1/2/4。
- **新手概念课堂**：NaN 在浮点里有特殊语义（任何比较都返回 False），常被用作"无数据"标记。但这是隐式契约——依赖下游代码"恰好"忽略 NaN。一旦下游换了实现，契约就破了。显式标记（`elementwise=True`）比隐式约定可靠得多。
- **对你有什么影响**：RL 训练 + 稀疏权重更新 + Mamba2/混合模型时，不再出现"模型输出全是 NaN"的诡异问题。不支持的 loader 会明确报错而不是静默出错。

## sglang
## 💡 今日关键词（放在最前面！）

- **关键词：投机解码（Speculative Decoding）**
  - **一句话解释**：用一个"小模型"先猜几个 token，再让"大模型"一次性验证，猜对了就省时间，猜错了就回退。DSpark 是 DeepSeek 系模型的一种投机解码方案。
  - **为什么社区在关注**：今天至少 3 个 commit（#45554 DSpark Compact 文档、#55712 DSpark draft 量化、#56818 分组解码循环优化）都围绕投机解码展开，说明"用更少的算力换更快的生成速度"是当前推理框架的核心战场。
  - **对新手意味着什么**：如果你在学 LLM 推理优化，投机解码是必学技能——它把"模型算法"和"系统调度"结合在一起，是很好的综合练习场。

- **关键词：量化（Quantization）**
  - **一句话解释**：把模型权重和激活值从高精度（如 BF16）压成低精度（如 FP8、MXFP4、NVFP4），用更少显存跑更大的模型。
  - **为什么社区在关注**：今天 #55712（MXFP4 专家在 SM90/SM120 上服务）、#56874（Mistral-Large-4 混合 NVFP4/FP8 专家）、#54178（AMD MXFP4 潜在 KV 编码器）都在处理量化格式的适配问题。量化格式越来越碎片化，跨硬件适配是真实痛点。
  - **对新手意味着什么**：量化不只是"调个参数"，你需要理解每种格式的数值表示、硬件支持矩阵，以及"哪个层用哪种精度"的取舍。

- **关键词：异构硬件适配（AMD / NPU / Blackwell）**
  - **一句话解释**：同一份代码要跑在 NVIDIA、AMD ROCm、华为昇腾 NPU 等不同硬件上，需要针对每家的指令集和库做适配。
  - **为什么社区在关注**：#54178（AMD DSA MXFP4）、#49283（AMD mHC）、#55560（NPU Mooncake 设备设置）、#57484（NPU flash attention 包名）、#52625（Blackwell packed reads）——今天几乎一半的 commit 都在做多硬件适配。这说明 SGLang 正在从"NVIDIA 优先"走向"全硬件平台"。
  - **对新手意味着什么**：如果你懂 CUDA 又愿意学 ROCm 或 Ascend C，你就是稀缺人才。异构编程是未来 5 年的大方向。

- **关键词：MoE（混合专家）与通信优化**
  - **一句话解释**：MoE 模型每次只激活部分"专家"网络，但专家分布在不同 GPU 上，需要高效的 all-to-all 通信来路由 token。
  - **为什么社区在关注**：#56354（MegaMoE 路由与暂存合并为一次 kernel launch）、#54663（Kimi-K3 共享专家 DWDP）、#56874（混合精度专家）都在优化 MoE 的通信和计算重叠。MoE 是大模型的主流架构，通信是瓶颈。
  - **对新手意味着什么**：学 MoE 要同时懂"模型结构"和"分布式通信"，是很好的全栈训练。

- **关键词：torch.compile 与 kernel 绑定**
  - **一句话解释**：PyTorch 2.x 的 `torch.compile` 会把 Python 代码编译成图，但自定义 Triton kernel 的默认参数会导致编译失败或性能下降。
  - **为什么社区在关注**：#56413（mHC Sinkhorn 残差绑定）、#56818（split-loop 常量折叠）、#56899（compressor_ops 插件绑定）都在处理"如何让自定义 kernel 与编译器和谐共处"。
  - **对新手意味着什么**：如果你写 Triton kernel，一定要学 `torch.compile` 的约束——默认参数、动态 shape、常量传播，这些细节决定性能。

---

## 🧪 重要知识点 & 动手实验

### 知识点 1：投机解码中的"验证循环"与 Triton 常量折叠（来自 #56818）

- **是什么**：Triton kernel 里的 `tl.range(start, end, step)` 如果 `step` 是编译期常量 0，循环只跑一次，编译器可以把循环"折叠"掉，生成和无循环一样的代码。但如果 `start` 是运行时变量，编译器就不敢折叠。
- **为什么重要**：在分组解码（grouped decode）中，每个请求的 KV 长度不同，split 数量也不同。如果循环边界是动态的，GPU 会多执行一次循环开销；如果能让编译器知道"只跑一次"，就能省掉这个开销。不懂这个，你的 kernel 会白白慢 5-10%。
- **动手试试**：
```python
import torch
import triton
import triton.language as tl

@triton.jit
def kernel_dynamic(OUT, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    # 动态边界：编译器无法折叠
    for i in tl.range(pid, N, 1):
        acc += i
    tl.store(OUT + pid * BLOCK + tl.arange(0, BLOCK), acc)

@triton.jit
def kernel_static(OUT, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    # 静态边界：循环只跑一次，编译器折叠
    for i in tl.range(0, 1, 1):
        acc += pid
    tl.store(OUT + pid * BLOCK + tl.arange(0, BLOCK), acc)

out = torch.empty(4 * 128, device="cuda")
kernel_dynamic[(4,)](out, 1, BLOCK=128)
kernel_static[(4,)](out, BLOCK=128)
print("done")
```
- **预期结果**：用 `TRITON_PRINT_AUTOTUNING=1` 或 `torch.profiler` 对比两个 kernel 的耗时，`kernel_static` 应该更短。你也可以用 `triton.compile` 的 `asm["ptx"]` 看 PTX 里循环是否消失。

---

### 知识点 2：量化格式的硬件支持矩阵（来自 #55712）

- **是什么**：MXFP4（Microscaling FP4）是一种 4-bit 浮点格式，但 NVIDIA 的 TRT-LLM 只提供 SM100（Blackwell）的 cubin。在 SM90（Hopper）或 SM120 上跑，需要 fallback 到 CUTLASS 或 Marlin 实现。
- **为什么重要**：模型 checkpoint 里可能混合了 NVFP4 和 MXFP4 权重。如果代码不检查当前 GPU 的计算能力（compute capability），就会在 SM90 上加载 SM100 的 kernel，运行时直接崩溃。这是一个"看起来能跑、实际炸掉"的经典坑。
- **动手试试**：
```python
import torch

def check_gpu():
    if not torch.cuda.is_available():
        print("No CUDA GPU")
        return
    cap = torch.cuda.get_device_capability(0)
    name = torch.cuda.get_device_name(0)
    print(f"GPU: {name}, SM: {cap[0]}.{cap[1]}")
    if cap[0] == 9:
        print("Hopper: MXFP4 需要 CUTLASS/Marlin fallback，不能直接用 TRT-LLM")
    elif cap[0] == 10:
        print("Blackwell: 可以用 TRT-LLM MXFP4")
    elif cap[0] == 12:
        print("SM120: 需要 CUTLASS，且激活缩放走 MXFP8 路径")
    else:
        print("其他架构，需要检查量化支持")

check_gpu()
```
- **预期结果**：你会看到自己 GPU 的 SM 版本，并理解为什么 SGLang 的 `modelopt_quant.py` 里要写 `capability[0] in (9, 12)` 这种分支。

---

### 知识点 3：MoE 的 all-to-all 通信与 DWDP（来自 #54663）

- **是什么**：DWDP（Data-Weight Distributed Parallelism）是一种把"权重"和"数据"都切分的并行策略。Kimi-K3 的共享专家（shared experts）在每个 rank 上只保留 1/N 的权重，运行前通过 NVLink 把整层 gather 过来。
- **为什么重要**：共享专家是所有 token 都要经过的层，如果每个 rank 都存完整权重，显存浪费严重。DWDP 用"通信换显存"，但通信必须走 NVLink（不能走 PCIe），否则反而更慢。不懂这个，你会把 `--shared-experts-dwdp-size` 设成 8 却发现性能下降。
- **动手试试**：
```bash
# 查看 GPU 拓扑，确认 NVLink 连接
nvidia-smi topo -m

# 如果看到 NV# 表示 NVLink，SYS 表示跨 NUMA，PHB 表示 PCIe 桥
# 只有 NV# 的 rank 组才适合开 DWDP
```
- **预期结果**：你会看到类似 `GPU0  GPU1  NV4  NV4  SYS` 的矩阵。如果组内全是 NV#，说明可以开 DWDP；如果有 SYS，说明跨节点，不要开。

---

### 知识点 4：torch.compile 与自定义 kernel 的默认参数陷阱（来自 #56413）

- **是什么**：Triton kernel 的 `@triton.jit` 函数如果某个参数有默认值 `None`，`torch.compile` 在追踪时可能无法确定这个参数是"常量"还是"动态值"，导致编译失败或生成低效代码。修复方法是：调用时显式传入 `None`，让编译器看到明确的常量。
- **为什么重要**：SGLang 大量使用自定义 Triton kernel，`torch.compile` 是默认开启的。一个 `part_mix_residual_ptr=None` 的默认参数就能让整个模型编译失败，而且报错信息往往不直观。
- **动手试试**：
```python
import torch
import triton
import triton.language as tl

@triton.jit
def kernel_bad(X, OUT, SCALE=None, BLOCK: tl.constexpr = 128):
    # SCALE 有默认值 None，torch.compile 追踪时可能出问题
    pid = tl.program_id(0)
    x = tl.load(X + pid * BLOCK + tl.arange(0, BLOCK))
    tl.store(OUT + pid * BLOCK + tl.arange(0, BLOCK), x)

@triton.jit
def kernel_good(X, OUT, SCALE, BLOCK: tl.constexpr = 128):
    # SCALE 必须显式传，编译器知道它是常量
    pid = tl.program_id(0)
    x = tl.load(X + pid * BLOCK + tl.arange(0, BLOCK))
    tl.store(OUT + pid * BLOCK + tl.arange(0, BLOCK), x)

x = torch.randn(128, device="cuda")
out = torch.empty_like(x)

# 模拟 torch.compile 场景：显式传 None
kernel_good[(1,)](x, out, None, BLOCK=128)
print("good kernel ok")

# 如果 kernel_bad 在 torch.compile 下报错，你就复现了 #56413 的问题
```
- **预期结果**：`kernel_good` 正常运行；如果你用 `torch.compile` 包裹 `kernel_bad` 的调用，可能会看到 "Cannot specialize on None" 或类似的错误。

---

### 知识点 5：Mooncake 传输引擎的线程设备上下文（来自 #55560）

- **是什么**：Mooncake 是 SGLang 的 KV cache 传输引擎，用于 PD 分离（Prefill-Decode Disaggregation）。在 Ascend NPU 上，`engine.initialize()` 在一个独立的 deadline 线程里执行，但 NPU 的 Direct 模式需要读取"当前线程"的设备上下文。如果不设置，就会读到错误的设备。
- **为什么重要**：这是一个典型的"多线程 + 设备上下文"坑。在 CUDA 上，`torch.cuda.set_device()` 是线程局部的；在 NPU 上同理。如果你的初始化线程没有设置设备，后续的 DMA 传输可能发到错误的 NPU，导致数据错乱或 hang 住。
- **动手试试**：
```python
import threading
import torch

def worker(device_id):
    # 模拟 Mooncake 初始化线程
    # 在 CUDA 上需要 torch.cuda.set_device(device_id)
    # 在 NPU 上需要 torch.npu.set_device(device_id)
    print(f"Thread {threading.current_thread().name}: device = {device_id}")
    # 如果没有 set_device，这里创建的 tensor 可能在 device 0
    t = torch.zeros(1)
    print(f"  tensor device: {t.device}")

# 主线程设置 device 1
torch.cuda.set_device(1)
print(f"Main thread device: {torch.cuda.current_device()}")

# 子线程不设置 device
t1 = threading.Thread(target=worker, args=(1,), name="no-set")
t1.start()
t1.join()

# 子线程显式设置 device
def worker_set(device_id):
    torch.cuda.set_device(device_id)
    worker(device_id)

t2 = threading.Thread(target=worker_set, args=(1,), name="with-set")
t2.start()
t2.join()
```
- **预期结果**：你会看到 `no-set` 线程里的 tensor 可能落在 device 0（取决于 PyTorch 版本），而 `with-set` 线程里的 tensor 正确落在 device 1。这就是 #55560 修复的问题。

---

## 🔥 重要更新

1. **#55712 [Fix] quant: NVFP4 DeepSeek-V4.1 的 DSpark draft MXFP4 专家在 SM90/SM120 上服务** —— 修复了"在 Hopper 上加载 Blackwell-only kernel 导致崩溃"的严重 bug，影响所有混合量化 checkpoint 的多硬件部署。

2. **#56874 [Feat] mistral-large-4: 模型 fast path、tiled SSMax、KV-sharing PP stages 和混合 NVFP4/FP8 专家** —— 单 commit 覆盖模型适配、kernel 优化、并行策略、量化混合四个方向，是今天最"重"的功能更新。

3. **#54663 [Perf] kimi-k3: 新增 `--shared-experts-dwdp-size`** —— 为纯 TP prefill 场景提供共享专家的 DWDP 优化，直接影响 Kimi-K3 的显存占用和吞吐。

4. **#54178 [Feat] [AMD] dsa: MXFP4 潜在 KV 编码器 + Triton 稀疏 MLA 读取器** —— AMD 平台首次支持 MXFP4 的 DSA（DeepSeek Sparse Attention），标志着 SGLang 在 ROCm 上的量化能力追平 NVIDIA。

---

## 📋 逐条解读

### 1. [Doc] [NPU] deepseek-v4-flash/v4.1-flash: Document DSpark Compact and HiCache deployment (#45554)

- **代码层面**：改的是 `docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/deepseek_v4.1_flash.mdx`。主要变更：把模型 checkpoint 从 `w8a8` 改成 `w4a8`（4-bit 权重、8-bit 激活），新增 DSpark Compact 投机解码的配置说明（`ENABLE_DSPARK=1 SGLANG_RAGGED_VERIFY_MODE=compact`），新增 HiCache L3 的部署说明，补充了依赖版本要求（`sgl_kernel_npu >= 2026.12.0.post3`）。
- **新手概念课堂**：DSpark Compact 就像"考试时先做几道小题热身"——它用置信度估计和 SPS（steps-per-second）成本表，为每个请求选择"猜几个 token"的最优长度，而不是固定猜 N 个。HiCache L3 则是"把 KV cache 存到第三级存储（如 SSD）"，类似电脑的"内存不够用硬盘当 swap"。
- **对你有什么影响**：如果你在昇腾 NPU 上部署 DeepSeek-V4.1-Flash，现在可以用更省的 w4a8 checkpoint，并且能开启 Compact 投机解码加速。但注意：Compact 只支持单节点统一部署，多节点 PD 分离还不支持。

---

### 2. [Perf] [NVIDIA] minimax_m3: Route and stage the NVFP4 MegaMoE inputs in one launch (#56354)

- **代码层面**：新增 `python/sglang/kernels/jit/csrc/moe/megamoe_route_stage.cuh`（256 行 CUDA）。核心是把原来三个独立操作——`route_warp`（路由 top-k）、`mask_topk_ids`（填充 padding 行）、`deep_gemm.mega_moe_pre_dispatch`（NVFP4 量化暂存）——合并成一次 kernel launch。新增 `e2m1_code()` 函数实现 E2M1 格式的舍入（ties to even），并用 `__shfl_xor_sync` 做 warp 内归约。
- **新手概念课堂**：这就像"寄快递时把打包、贴单、称重三个窗口合并成一个"——原来 token 要经过三次 GPU kernel 启动（每次都有启动开销），现在一次搞定。E2M1 是 4-bit 浮点的一种编码，`e2m1_code` 用一串比较和加法实现"就近舍入、平局取偶"，比查表更快。
- **对你有什么影响**：MiniMax-M3 模型在 NVIDIA GPU 上的 decode 延迟会降低，因为省掉了两次 kernel launch 和中间结果的显存读写。普通用户感知为"首 token 之后的生成速度变快"。

---

### 3. [Fix] quant: Serve the DSpark draft's MXFP4 experts of NVFP4 DeepSeek-V4.1 on SM90 and SM120 (#55712)

- **代码层面**：改的是 `python/sglang/srt/layers/quantization/modelopt_quant.py` 的 `get_quant_method`。新增逻辑：如果当前 GPU 是 SM90 或 SM120，且 MoE 宽度不能被 128 整除，就用 `Mxfp4MarlinMoEMethod`；否则用 `Mxfp4FlashinferCutlassMoEMethod`。同时把 `mxfp4_flashinfer_cutlass_moe.py` 里的 `get_platform().is_sm120` 改成 `_worker_device_capability()[0] == 12`，因为 `--base-gpu-id` 场景下 platform flag 描述的是 device 0，不是当前 worker 的 GPU。
- **新手概念课堂**：TRT-LLM 的 MXFP4 kernel 只编译了 SM100（Blackwell）的 cubin，就像"只印了英文说明书"。在 Hopper 上跑会找不到对应指令。修复方案是"准备两套说明书"：CUTLASS 版（要求宽度 128 对齐）和 Marlin 版（自动 padding）。第二个修复更微妙——`--base-gpu-id` 让每个 worker 用不同 GPU，但 `get_platform()` 只看 device 0，会导致"worker 1 以为自己是 Blackwell，实际是 Hopper"。
- **对你有什么影响**：如果你在 H100（SM90）或 RTX 5090（SM120）上跑 DeepSeek-V4.1 的 NVFP4 checkpoint，之前会在 draft 模型图捕获时崩溃，现在能正常启动。这是一个"不修就没法用"的 bug。

---

### 4. [Chore] codeowners: Add Jiminator for parsing, function calls, and the Anthropic API (#57685)

- **代码层面**：改 `.github/CODEOWNERS`，给 `entrypoints/anthropic`、`function_call`、`parser` 三个目录加上 `@Jiminator` 作为共同 owner。
- **新手概念课堂**：CODEOWNERS 是 GitHub 的"自动指派 reviewer"机制，类似"公司里每个模块都有指定负责人"。加人意味着这些目录的 PR 会自动请求 Jiminator review。
- **对你有什么影响**：普通用户无感知。但如果你给这三个目录提 PR，review 会多一个人，可能变慢也可能变快（取决于 Jiminator 的响应速度）。

---

### 5. [Fix] deepseek-v4.1: Bind the mHC Sinkhorn residual for torch.compile (#56413)

- **代码层面**：改 `python/sglang/kernels/ops/layernorm/mhc.py`。把 `_hc_mix_reduce_sinkhorn_kernel` 的 `part_mix_residual_ptr=None` 默认参数去掉，改成必填参数；然后在两个调用点（`hc_mix_stats_sinkhorn` 和 `hc_mix_stats_sinkhorn_bf16x3`）显式传 `part_mix_residual_ptr=None`。
- **新手概念课堂**：`torch.compile` 在追踪 Triton kernel 时，如果参数有默认值 `None`，它无法确定这是"编译期常量"还是"运行时动态值"，可能生成错误的 guard 或直接报错。显式传 `None` 相当于告诉编译器"我确定这是常量，你可以放心优化"。mHC 是 DeepSeek-V4.1 的一种多头压缩结构，Sinkhorn 是一种迭代归一化算法。
- **对你有什么影响**：DeepSeek-V4.1 在开启 `torch.compile` 时不会再因为 mHC 层编译失败而回退到 eager 模式，prefill 性能更稳定。

---

### 6. [Perf] attention: Use constant split-loop bounds in Triton grouped decode when the loop runs once (#56818)

- **代码层面**：改 `python/sglang/kernels/ops/attention/decode_attention.py` 的 `_fwd_grouped_kernel_stage1`。原来 `split_last = split_kv_id + 1` 是运行时值，现在改成 `split_first: tl.constexpr = 0; split_last: tl.constexpr = 1`，并把循环变量从 `split_kv_id` 改名为 `split_iter`，内部用 `split_id = split_kv_id` 保持语义。测试文件新增 `mock` 导入和"单 split 必须编译成无循环"的断言。
- **新手概念课堂**：Triton 的 `tl.range` 如果边界是 `tl.constexpr`，编译器能在编译期展开循环。如果边界是运行时变量，即使实际只跑一次，编译器也会生成循环控制指令（比较、跳转）。这就像"你知道只需要走一步，但编译器还是给你写了个 for 循环"。
- **对你有什么影响**：分组解码（grouped decode）在短序列场景下（每个请求只需一个 split）会有小幅性能提升，因为省掉了循环开销。长序列场景不受影响。

---

### 7. [Feat] deepseek-v4: Add compressor_ops plugin binding to low-ratio compression (#56899)

- **代码层面**：改 `python/sglang/srt/layers/attention/deepseek_v4_backend.py`。新增 `LowRatioCompressorOps` Protocol 类，定义 `project()` 和 `fused_compress_and_index_k()` 两个接口；`forward_low_ratio_sources` 新增 `compressor_ops` 参数并透传到 `_low_ratio_compress`。插件可以通过实现这个 Protocol 来替换默认的压缩实现。
- **新手概念课堂**：Protocol 是 Python 的"鸭子类型 + 静态检查"——只要你的类实现了这两个方法，就能当插件用，不需要继承。这就像"电源插座标准"：不管你是哪个品牌的电器，只要插头形状对就能插。low-ratio compression 是 DeepSeek-V4 的一种 KV cache 压缩技术，把低重要性的 KV 对合并。
- **对你有什么影响**：如果你有自定义的压缩 kernel（比如针对特定硬件的优化版），现在可以通过插件接入，不用改 SGLang 源码。普通用户无感知，但未来可能看到更多第三方压缩插件。

---

### 8. [Fix] simulator: Install transport hooks before init-pipe schedulers import Scheduler (#57549)

- **代码层面**：改 `tools/sglang-simulator/src/sglang_simulator/simulation/sglang/hook_bootstrap.py`。把 `install_simulator_hooks()` 改成 `install_simulator_runtime_hooks()`，注释说明原因是"Scheduler 的 bootstrap 会绑定 Mooncake engine init，必须在 import Scheduler 之前安装 transport hooks"。
- **新手概念课堂**：这是典型的"import 顺序陷阱"。Python 的 `import` 会执行模块顶层代码，如果 Scheduler 模块在 import 时就初始化了 Mooncake，而你的 hook 还没装，hook 就失效了。就像"你先穿了外套再穿衬衫，顺序错了"。simulator 是 SGLang 的模拟器工具，用于在没有真实 GPU 的情况下测试调度逻辑。
- **对你有什么影响**：使用 SGLang simulator 做调度模拟时，transport hook 能正确生效，模拟结果更接近真实环境。普通推理用户无感知。

---

### 9. [Fix] [NPU] Mooncake: Set the Ascend device in the Mooncake initialization thread (#55560)

- **代码层面**：改 `python/sglang/srt/distributed/device_communicators/mooncake_transfer_engine.py`。把 `self.engine.initialize(...)` 包进 `initialize_engine()` 函数，在调用前如果 `use_ascend_transfer and is_npu()`，执行 `get_device_module().set_device(self.gpu_id)`。原因是"Ascend Direct 读取 deadline 线程的设备上下文"。
- **新手概念课堂**：`run_with_deadline` 会把任务丢到一个独立线程里执行（带超时）。在 CUDA/NPU 上，设备上下文是"线程局部"的——主线程设了 device 1，子线程默认还是 device 0。Mooncake 的 Ascend Direct 模式需要知道"当前线程用哪个 NPU"，不设置就会读错。就像"你换了工位但没改工牌，快递还是送到旧工位"。
- **对你有什么影响**：在昇腾 NPU 上做 PD 分离部署时，Mooncake 的 KV cache 传输不会再因为设备上下文错误而失败或传错数据。

---

### 10. [Fix] VLM: Keep Kimi-K2.5/K3 image preprocessing on the GPU on ROCm (#56165)

- **代码层面**：改 `python/sglang/srt/models/kimi_k3.py` 和 `python/sglang/srt/multimodal/cache/preprocess_cache.py`。在 `materialize_item_features` 里，如果 `backend == "gpu"` 且 `is_cuda()`，走原来的 `_gpu_preprocess_images`（用 `mm.resize_rgb`，仅 NVIDIA CUDA 支持）；否则走新的 `preprocess_k3_images`（纯 PyTorch 实现，ROCm 可用）。缓存文件新增 `retain: bool = True` 参数。
- **新手概念课堂**：`mm.resize_rgb` 是 NVIDIA 的 CUDA 扩展，AMD ROCm 上没有。原来的代码在 ROCm 上会直接 import 失败或运行时崩溃。修复方案是"准备一个纯 PyTorch 的备胎实现"，虽然可能慢一点，但至少能跑。这就像"你习惯用某品牌的专用工具，换了个工作环境发现没有，只能用手动工具凑合"。
- **对你有什么影响**：在 AMD GPU 上跑 Kimi-K2.5/K3 的多模态推理时，图片预处理不会再崩溃，但可能比 NVIDIA 上慢一些（因为少了专用 kernel 加速）。

---

### 11. [Fix] tokenizer: Ensure handle loop starts before routed pause/continue control requests (#57502)

- **代码层面**：改 `python/sglang/srt/managers/io_struct.py`、`multi_tokenizer_mixin.py`、`tokenizer_manager.py`。给 `PauseGenerationReqInput`、`ContinueGenerationReqInput`、`PauseContinueBroadcastReq` 新增 `control_id: Optional[str]` 字段；把 `_pause_continue_future`（单个 Future）改成 `_pause_continue_waiters: Dict[str, asyncio.Future]`（按 control_id 索引）；在 `_pause_continue_through_router` 开头调用 `self.auto_create_handle_loop()`，并每次 dispatch 生成新的 uuid 作为 control_id。
- **新手概念课堂**：这是"并发控制请求"的经典问题。假设两个客户端同时发 pause 请求，原来的单个 Future 会被第二个覆盖，第一个永远等不到响应（死锁）。改成字典后，每个请求有自己的 Future，互不干扰。`auto_create_handle_loop()` 则是"确保接收循环已启动"——如果 worker 从没处理过请求，它的接收循环可能还没跑起来，广播确认就没人收。
- **对你有什么影响**：在多 tokenizer worker 的部署中，pause/continue 操作不会再因为并发而 hang 住。普通单 worker 用户感知不到。

---

### 12. [Feat] [AMD] dsa: Add MXFP4 latent KV encoder and Triton sparse MLA readers (#54178)

- **代码层面**：改 `python/sglang/kernels/ops/attention/dsa/triton_sparse_mla.py`。新增 `_prepare_mla_kv_format()` 校验函数（要求 BF16 query、uint8 KV、行 stride 对齐）、`_mxfp4_code_bf16_software()`（纯软件 E2M1/E8M0 解码）、`_mxfp4_pair_bf16_gfx950()`（用 gfx950 的 `v_cvt_scalef32_pk_bf16_fp4` 指令硬件解码）。代码注释引用了 vLLM 的 Apache-2.0 实现。
- **新手概念课堂**：MXFP4 的 KV cache 把每 32 个值压成 4-bit + 一个 8-bit 的 E8M0 scale。解码时要"取 nibble → 查 E2M1 表 → 乘 scale"。gfx950（AMD MI350）有专门的 FP4 转换指令，一条指令转两个值；老 GPU 只能用位运算模拟。这就像"新手机有专门的解压芯片，老手机只能软件解压"。
- **对你有什么影响**：AMD GPU 上的 DeepSeek Sparse Attention 现在支持 MXFP4 KV cache，显存占用降到原来的 1/4 左右，可以跑更长的上下文或更大的 batch。但只有 gfx950 能用硬件加速，其他 AMD GPU 走软件路径会慢一些。

---

### 13. [Perf] kimi-k3: Add --shared-experts-dwdp-size for shared-expert DWDP on pure-TP prefill (#54663)

- **代码层面**：改 `docs/docs/advanced_features/server_arguments.mdx`、`python/sglang/srt/arg_groups/fields/parallel.py`、`parallel_hook.py`。新增 `shared_experts_dwdp_size` 参数，在 `handle_shared_experts_dwdp()` 里校验：不能和 `--dense-dwdp-size` 同时用；需要 attention DP 且能整除；需要 EP all-to-all 后端和 `--shared-experts-tp-size 1`。
- **新手概念课堂**：DWDP 是"每个 rank 只存 1/N 权重，用的时候 gather 过来"。共享专家（shared experts）是所有 token 都要过的层，如果每个 rank 都存完整权重，显存浪费严重。DWDP 用 NVLink 通信换显存。但前提是"组内必须是 NVLink"，跨节点（SYS）会慢到不如不切。
- **对你有什么影响**：Kimi-K3 在纯 TP prefill 场景下，共享专家的显存占用降低到 1/N，可以开更大的 batch 或更长的上下文。但只在 PD 分离的 prefill 节点生效，decode 节点不适用。

---

### 14. [Refactor] server-args: Deprecate --enable-shared-experts-attn-tp in favor of --shared-experts-tp-size (#57640)

- **代码层面**：改多个文档和 `server_arguments_undocumented.txt`。把 `--enable-shared-experts-attn-tp`（bool flag）标记为 deprecated，推荐用 `--shared-experts-tp-size <N>`（int）。文档里的示例从 `--enable-shared-experts-attn-tp` 改成 `--shared-experts-tp-size 8` 或 `16`。
- **新手概念课堂**：bool flag 只能表达"开/关"，int 参数能表达"切几份"。比如 `--shared-experts-tp-size 4` 表示"共享专家切 4 份"，比 `--enable-shared-experts-attn-tp`（隐含"切 attention TP 份"）更灵活。这是 API 设计从"布尔开关"到"参数化"的典型演进。
- **对你有什么影响**：如果你现有脚本用 `--enable-shared-experts-attn-tp`，目前还能跑（deprecated 但没删），但建议改成 `--shared-experts-tp-size <你的 attention TP size>`。未来版本可能删除旧 flag。

---

### 15. [Fix] [NPU] deterministic: Align flash attention import with renamed operator package (#57484)

- **代码层面**：改 `python/sglang/srt/hardware_backend/npu/attention/ascend_backend.py`，两处 `from flash_attn_npu_v3 import flash_attn_with_kvcache` 改成 `from flash_attn_npu_3 import flash_attn_with_kvcache`。
- **新手概念课堂**：这是"包改名"导致的 import 错误。`flash_attn_npu_v3` 改名为 `flash_attn_npu_3`（去掉 `v`），SGLang 没跟上，导致确定性模式（deterministic）下 import 失败。就像"你朋友改了微信号，你还在发旧号，消息发不出去"。
- **对你有什么影响**：在昇腾 NPU 上开 `--enable-deterministic-inference` 时，不会再因为 import 错误而崩溃。普通模式不受影响（走的是另一条分支）。

---

### 16. [Refactor] benchmark: Print results from row tables, read /server_info through one helper, and share the stream parsing (#57598)

- **代码层面**：新增 `python/sglang/benchmark/cache_report.py`（79 行），实现 `calculate_cache_report()` 和 `print_cache_report()`，统计 prefix cache 命中率并按 device/host/storage 分层展示。重构了 benchmark 的结果打印逻辑，统一用 `print_rows()` 和 `print_section()`。
- **新手概念课堂**：这是"代码复用"的典型重构。原来 benchmark 的每个报告（延迟、吞吐、cache）都自己写 print 逻辑，格式不统一。现在抽出一个 `result_table` 模块，所有报告都用同一套表格渲染。cache report 则把"总 prompt tokens、总 cached tokens、命中率、各层命中"结构化输出。
- **对你有什么影响**：跑 `sglang.benchmark` 时，结果表格更整齐，cache 命中率一目了然。如果你写脚本解析 benchmark 输出，可能需要适配新的格式（如果之前是 parse 文本的话）。

---

### 17. [Perf] [NVIDIA] nemotron_decision: Speed up packed reads on Blackwell (#52625)

- **代码层面**：改 `python/sglang/srt/models/nemotron_decision.py`。新增 `_PackedFA4Call`（msgspec.Struct，存 query/key 的指针和长度），`PackedDecisionAttention.__init__` 新增 `use_fa4` 参数，新增 `_plan_fa4()` 和 `_run_fa4()` 方法。在 Blackwell（SM100）上用 FA4（FlashAttention 4）替代 FlashInfer 的 paged KV wrapper。代码注释声明改编自 vLLM

---
> 🤖 Generated by [daily-llm-tracker](https://github.com/ball-out-of-tune/daily-llm-tracker)