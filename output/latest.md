# 🚀 vLLM & SGLang 每日更新 — 2026-12-26

> 自动生成于 2026-12-26 07:47 UTC | AI 解读: ✅ 含代码解读

## vllm
## 💡 今日关键词

- **关键词：KV Connector / 分离式推理（P/D Disaggregation）**
  - 一句话解释：把"算 prompt 的机器"和"生成 token 的机器"拆开，通过连接器把 KV Cache 从 P 传到 D。
  - 为什么社区在关注：今天 20 个 commit 中有 5 个以上围绕 Mooncake/Offloading/Tiering 连接器（#76812、#77820、#77597、#74370、#77720），说明"分离式推理 + KV 缓存分层"已经是 vLLM 的生产主线。
  - 对新手意味着什么：懂 KV Cache 生命周期、连接器协议（lookup/store/load）的人，在推理基础设施岗位上是稀缺人才。

- **关键词：国产/异构硬件适配（Hygon HCU、ROCm/gfx942）**
  - 一句话解释：让 vLLM 在非 NVIDIA 的加速卡上也能跑大模型。
  - 为什么社区在关注：#77814 新增海光 BW1100 配方、#76117 修 gfx942 FNUZ 浮点格式问题，说明"多硬件支持"是持续投入方向。
  - 对新手意味着什么：如果你手上只有 AMD 卡或国产卡，现在参与内核级适配（Triton/CUDA-like kernel）的门槛比两年前低很多。

- **关键词：量化（FP8 / NVFP4 / W8A8）**
  - 一句话解释：用更少的比特表示权重和激活，省显存、提吞吐。
  - 为什么社区在关注：#77094 修 NVFP4 量化内核的 device index、#76117 处理 FP8 FNUZ 的 NaN 字节、#77814/#77850 配方默认 FP8——量化已是"默认选项"而非"实验特性"。
  - 对新手意味着什么：量化内核调试（数值边界、NaN 处理、scale 计算）是很好的切入点，代码量小、反馈快。

- **关键词：多模态 + CUDA Graph 编码器**
  - 一句话解释：把视觉编码器（ViT）也包进 CUDA Graph，减少启动开销。
  - 为什么社区在关注：#74543 给 LLaVA-NeXT 加上 ViT CUDA Graph、#75854 修 Qwen3-VL 视频分块的 M-RoPE 位置，多模态性能优化进入精细化阶段。
  - 对新手意味着什么：多模态推理是需求增长最快的方向之一，理解 M-RoPE、placeholder range、chunked prefill 交互很有价值。

- **关键词：容错与可观测性（Watchdog / collect_stats）**
  - 一句话解释：进程卡死能自检、指标能开关。
  - 为什么社区在关注：#76093 重构 watchdog 支持超时 dump、#77739 让 EC Connector 支持 `collect_stats` 开关，说明大规模部署对"可诊断性"要求变高。
  - 对新手意味着什么：会写"能被观测、能被诊断"的系统代码，比只会写"能跑"的代码更值钱。

---

## 🧪 重要知识点 & 动手实验

### 知识点 1：KV Offload 的 lookup 批量化（分布式/存储方向）

- **是什么**：把"逐个 block 查缓存"改成"一次查一批有序 key"，返回等长的结果列表。
- **为什么重要**：逐块查询在 P2P/多层存储下会产生大量 RPC 往返；批量化能显著降低调度线程开销。不懂的话，你写的 tier 实现会在高并发下成为瓶颈。
- **动手试试**：先看接口契约（commit #74370 的文档说明），自己写一个最小 Fake Tier：

```python
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.base import (
    OffloadingWorker, LookupResult
)

class FakeTier:
    def __init__(self):
        self.store = {"k1": True}

    def lookup(self, keys, ctx):
        # 必须：有序、等长、不中途停止
        return [LookupResult.HIT if k in self.store else LookupResult.MISS
                for k in keys]

tier = FakeTier()
print(tier.lookup(["k1", "k2", "k3"], ctx=None))
```

- **预期结果**：输出 `[HIT, MISS, MISS]`，长度与输入一致。若你尝试在遇到 MISS 时 `break`，就违反了契约——connector 的滑动窗口扫描逻辑会出错。

---

### 知识点 2：FP8 FNUZ 格式与 NaN 字节（量化/数值方向）

- **是什么**：AMD gfx942 用的 `float8_e4m3fnuz` 与 NVIDIA 的 `e4m3fn` 不同：它没有 -0，`0x80` 是 NaN，最大值为 224 而非 448。
- **为什么重要**：把一个在 e4m3fn 里合法舍入成 -0 的数塞进 FNUZ，会变成 NaN，导致注意力打分全变 NaN。不懂格式差异，你的量化内核在 AMD 上会静默出错。
- **动手试试**：

```python
import torch
x = torch.tensor([-1e-6, 1e-5, 2.625], dtype=torch.float32)

fn = x.to(torch.float8_e4m3fn)
print("e4m3fn bytes:", fn.view(torch.uint8).tolist())  # 可能含 0x80 (-0)

fnuz = x.to(torch.float8_e4m3fnuz)
print("e4m3fnuz bytes:", fnuz.view(torch.uint8).tolist())  # 无 0x80
print("is nan:", torch.isnan(fnuz.float()).tolist())
```

- **预期结果**：`e4m3fn` 结果里能看到 `0x80`；`e4m3fnuz` 结果里没有 `0x80`，且 `isnan` 全为 False。若你的量化代码直接用 `e4m3fn` 的 clamp 上限 448 处理 FNUZ，会得到错误 scale。

---

### 知识点 3：PCP（Prefill Context Parallelism）与 warmup key（性能优化方向）

- **是什么**：PCP 把一次 prefill 切成多段分给不同 rank（DualChunkSwap），所以一个本地 batch 最多有 `2 * max_num_seqs` 行 prefill。
- **为什么重要**：Triton 内核按 `block_size` 编译。如果 warmup 只覆盖 `max_num_seqs` 的规模，运行时出现更大的 batch 就会触发 JIT 编译，造成首个请求卡顿（cold start）。
- **动手试试**：直接跑 commit #77788 新增的测试：

```bash
pytest tests/v1/attention/test_sparse_swa_warmup_keys.py -v
```

或者手算验证：

```python
def warmup_block_sizes(max_num_seqs, max_num_batched_tokens, pcp_size):
    mult = 2 if pcp_size > 1 else 1
    n = max(1, min(max_num_seqs * mult, max_num_batched_tokens))
    sizes = []
    s = 1
    while s <= n:
        sizes.append(s); s *= 2
    return sizes

print(warmup_block_sizes(16, 32768, 8))  # PCP=8 -> 上限 32
print(warmup_block_sizes(16, 8192, 1))   # PCP=1 -> 上限 16
```

- **预期结果**：PCP=8 时输出到 32，PCP=1 时输出到 16。理解"为什么 PCP 会翻倍"就掌握了这条 commit 的核心。

---

### 知识点 4：CuMem 的 wake_up 重试与 host backup（显存管理方向）

- **是什么**：`sleep()` 把 GPU 显存内容备份到 CPU；`wake_up()` 再拷回去。若拷贝中途失败，必须只重试失败的那部分，且不能覆盖已有的 host backup。
- **为什么重要**：多进程/多卡环境下 cudart 可能返回非 sticky 错误；如果不重试，显存内容就丢了（模型权重损坏）。如果重试时错误地重新备份，会把已损坏的设备内存写回 CPU backup，永久丢失数据。
- **动手试试**：读 commit #64465 的测试用例，理解"状态机"：

```python
# 伪代码：wake_up 的正确状态语义
# 1. 对每个 asleep 的 data:
#    cudaMemcpy(device, cpu_backup)  # 失败则保留 is_asleep=True
# 2. 全部成功后，清空非 sticky 错误，标记 is_asleep=False
# 3. 再次调用 wake_up 时，只处理仍 is_asleep 的项
```

可运行测试（需 GPU）：

```bash
pytest tests/basic_correctness/memory/cumem/test_cumem.py \
  -k "retries_host_backup" -v
```

- **预期结果**：测试注入一次拷贝失败，验证第一次 `wake_up()` 抛错但 `cpu_backup_tensor` 仍在、`is_asleep` 仍未清除；第二次 `wake_up()` 只补拷失败项，数据与原始一致。

---

### 知识点 5：多模态 M-RoPE 在分块 prefill 中的位置一致性（多模态方向）

- **是什么**：Qwen3-VL 的视频经过剪枝后 token 数变少，chunked prefill 可能在一帧内部切开；每个 chunk 必须使用与"一次性 prefill"相同的 M-RoPE 位置。
- **为什么重要**：M-RoPE 是 3D 位置编码（时间/高/宽）。如果 chunk 边界处位置算错，模型对视频帧的时空理解会错位，输出乱码或答非所问。
- **动手试试**：跑 commit #75854 的测试：

```bash
pytest tests/model_executor/test_qwen3_vl_mrope.py \
  -k "pruned_video_chunked_prefill" -v
```

理解其核心断言：

```python
# 对每个 chunk [lo, hi)，重建的 positions 必须等于
# 一次性 prefill 时对应区间的 positions
torch.testing.assert_close(chunk_positions, expected_positions)
```

- **预期结果**：三个 parametrize 用例（在 timestamp / video / last-frame 处切分）全部通过。若你人为把 `multimodal_ranges` 传成整个视频范围，断言会失败——说明你理解了"range 必须按 chunk 裁剪"。

---

## 🔥 重要更新

1. **#76812 Mooncake P/D 兼容性矩阵文档**：首次系统化列出哪些模型架构 × 哪些特性（spec decode、异构 TP/PP、prefix caching）可用，是部署分离式推理的"避坑手册"。
2. **#74370 KV Offload lookup 批量化**：改变 tier 接口契约（单 key → 有序 key 列表），所有自定义 tier 实现都需要迁移，影响面广。
3. **#76093 Watchdog 容错重构**：新增 `enable` 与 `dump_on_termination` 配置，卡死时能自动 dump 现场，对线上排障意义重大。
4. **#77814 / #77850 新模型配方（GLM-5.3-Flash on Hygon、Ling-3.3-flash）**：说明国产硬件和新 MoE 模型正在被快速纳入官方支持。

---

## 📋 逐条解读

### 1. [Docs][KV Connector] Add a Mooncake P/D compatibility matrix (#76812)

- **代码层面**：新增 `docs/features/mooncake_connector_compatibility.md`，用表格列出"模型类型 × 能力"（Basic P/D、Spec decode、Hetero TP/PP、Prefix caching、Hetero block size）和"传输模式 × 特性"（Request/Layerwise/Pull）。纯文档，无代码逻辑变更。
- **新手概念课堂**：这就像"电器说明书里的兼容性表"——告诉你哪些组合能用、哪些只能部分支持（🟠）、哪些不支持（❌）。P/D 分离推理里，P 和 D 两台机器的配置不一定相同（异构），所以需要一张表说明哪些差异是允许的。
- **对你有什么影响**：如果你要部署分离式推理，先查这张表能省下大量试错时间；如果你要改连接器代码，它是行为契约的参考。

### 2. [Recipes] GLM-5.3-Flash: add Hygon BW1100 8x channel FP8 W8A8 (#77814)

- **代码层面**：修改 `recipes/models/zai-org/GLM-5.3-Flash.yaml`，新增 `bw1100_8x` 硬件条目和 `channel_fp8_w8a8` variant，包含 docker 镜像、pip 配置、`VLLM_HCU_INDEXER_KCACHE_LAYOUT` 环境变量，以及 HCU 上 MTP 用 3 个 draft token（而非 5 个）的 override。
- **新手概念课堂**：Recipe 是"开箱即用的启动配置模板"。`hardware_overrides` 就像"同一道菜在不同灶台上调整火候"——NVIDIA 上用 5 个 draft token，海光卡上因为显存/带宽不同改成 3 个。
- **对你有什么影响**：如果你有海光 HCU，现在可以按这个 YAML 直接起服务，不用自己摸索参数。

### 3. [Rust Frontend] Avoid cloning decoded images before Rust preprocessing (#77964)

- **代码层面**：`rust/src/chat/src/multimodal/image.rs` 中，把 `image_frames.iter().map(|f| f.image().cloned())` 改为先 `image_frames.to_vec()`，再在 `spawn_blocking` 里 `map(|f| f.image())` 取引用。避免在异步线程里克隆整张解码后的图像数据。
- **新手概念课堂**：图像解码后是几 MB 到几十 MB 的像素数组。`cloned()` 会复制一份内存；改成传引用就像"把书递给别人看"而不是"复印一本给别人"。代价是必须保证生命周期，所以用 `to_vec()` 把 frames 的所有权移进闭包。
- **对你有什么影响**：高并发图像请求下，内存峰值和 GC 压力会降低，吞吐略升。普通用户感知不到，但大规模服务会受益。

### 4. [Bugfix][CuMem] Retry the host backup copy in wake_up (#64465)

- **代码层面**：主要新增测试 `test_wake_up_retries_host_backup_after_copy_failure`，通过 monkeypatch `cudaMemcpy` / `_xpu_memcpy_sync` 注入失败，验证：失败后 `is_asleep` 保持、`cpu_backup_tensor` 不被覆盖、重试只补拷失败项、非 sticky 错误被清除。
- **新手概念课堂**：`sleep()`/`wake_up()` 是 vLLM 的显存睡眠机制，把 GPU 权重暂存到 CPU 以腾出显存给其他任务。就像"把行李箱从车上搬到仓库，再搬回来"——中途搬运失败，箱子还在仓库，不能因为一次失败就把仓库里的箱子扔掉。
- **对你有什么影响**：使用 `--enable-sleep-mode` 或多租户显存共享时，`wake_up` 失败不再导致权重静默损坏。

### 5. [HYV4][Cleanup] Remove unreachable HPC iHC ops (#76801)

- **代码层面**：删除 `vllm/model_executor/layers/hpc/hpc_ihc.py`（237 行）及 `__init__.py` 中的导出；`ihc_boundary_supported` 增加 `current_platform.has_device_capability(90)` 判断；更新 `VLLM_ENABLE_HPC_OPS` 的注释说明。
- **新手概念课堂**：这是"清理死代码"型 commit。HPC iHC 内核在 sm100/sm103 上才有意义，但之前判断条件没加 device capability，导致在 sm90 上也可能被误用。现在明确门禁。
- **对你有什么影响**：代码库更干净；如果你之前 import 了 `HpcIHCPre` 等类，会 ImportError——需要迁移。

### 6. [Bugfix][KV Offload] Drain remaining FS completions on failed wait and shutdown (#77820)

- **代码层面**：在 `tests/v1/kv_offload/fs/test_fs_worker.py` 新增 `_ControlledCompletion` 和 `_ScriptedFSWorker`，验证 `wait()` 中某个 completion 失败时，必须先 drain 其余已提交的 I/O 再抛异常；`shutdown` 时也要 drain。
- **新手概念课堂**：线程池里提交了 10 个文件读任务，第 1 个失败了。如果你立刻抛异常返回，剩下 9 个还在后台跑，程序退出时可能访问已释放的内存。正确做法是"等所有在途任务结束再报错"，像"关门前确认所有客人已离开"。
- **对你有什么影响**：KV Offload 到文件系统时，进程崩溃或重启不再出现悬空 I/O 或数据损坏。

### 7. [KV Offload] Support store_trigger="on_preemption" in TieringOffloadingSpec (#77597)

- **代码层面**：`TieringOffloadingSpec` 现在接受 `store_trigger="on_preemption"`，拒绝可写的 `p2p` 二级 tier（允许只读 p2p 和 fs/obj/kvcr）；`offload_prompt_only` 在 on_preemption 模式下强制为 False。文档和测试同步更新。
- **新手概念课堂**：`store_trigger` 决定"什么时候把 KV 存到 CPU/磁盘"。`on_compute` 是"算完就存"（积极），`on_preemption` 是"只在请求被抢占时才存"（省 I/O，但可能来不及）。就像"随时备份"vs"关机前备份"。
- **对你有什么影响**：多级存储（CPU + 二级）场景下，可以用 on_preemption 减少不必要的写放大，同时保留分层能力。

### 8. [Bugfix][Kernel] Pass input device index to get_device_attribute in NVFP4 quant kernels (#77094)

- **代码层面**：`activation_nvfp4_quant_fusion_kernels.cu` 和 `nvfp4_quant_kernels.cu` 中，把 `get_device_attribute(cudaDevAttrMultiProcessorCount, -1)` 改为传 `input.get_device_index()`。
- **新手概念课堂**：多卡机器上，`-1` 表示"当前默认设备"，可能不是你 tensor 所在的卡。查错卡的多处理器数量会导致 grid 大小算错。就像"问错了办公室的打印机型号"。
- **对你有什么影响**：多卡 NVFP4 量化不再因设备不匹配而报错或性能异常。

### 9. [Recipe] Add Ling-3.3-flash (#77850)

- **代码层面**：新增 `recipes/models/inclusionAI/Ling-3.3-flash.yaml`，含 base args（trust-remote-code、expert-parallel、chunked-prefill、deep_gemm 后端）、tool calling/reasoning/spec decoding（DSpark）特性配置、H200/B300 验证标记、VRAM 最低 680GB、TP=8。
- **新手概念课堂**：这是"560B MoE 模型 + 1M 上下文"的官方启动模板。DSpark 是一种投机解码方法，用单独的 draft checkpoint 加速。
- **对你有什么影响**：想跑 Ling-3.3-flash 的话，直接照抄 YAML 即可，不用研究几十个参数。

### 10. [Feat][Frontend] Refactor watchdog for fault tolerance (#76093)

- **代码层面**：`WatchdogConfig` 新增 `enable`（默认 False）和 `dump_on_termination`；`ThreadedWatchDog.handler` 改为 `handlers` 列表；测试改为用负 timeout 保证单调时钟下稳定触发，新增"同一次 stall 只 dump 一次"和"新 feed 后重新计时"的用例。
- **新手概念课堂**：Watchdog 是"看门狗"——主线程定期喂它（`feed()`），超时没喂就 dump 现场并可能终止进程。原来只有一个 handler，现在支持多个（比如同时写日志和发告警）。
- **对你有什么影响**：线上服务卡死时能自动拿到现场（stack dump），排查"偶发 hang"不再靠猜。

### 11. [Bugfix][Multimodal] Preserve Qwen3-VL M-RoPE positions across pruned video chunks (#75854)

- **代码层面**：`Qwen3VLForConditionalGeneration._recompute_mrope_positions` 支持传入 `multimodal_ranges`，按 chunk 边界裁剪；新增 `test_pruned_video_chunked_prefill` 验证在 timestamp/video/last-frame 三种切分点下，chunk 重建的位置与一次性 prefill 一致。文档补充说明。
- **新手概念课堂**：M-RoPE 给每个 token 三个坐标（时间、高、宽）。视频被剪枝后，chunked prefill 可能在帧中间切开；如果 chunk 不知道自己对应原视频的哪一段，位置就算错。就像"拼图被切成两半，每半必须知道自己原来的坐标"。
- **对你有什么影响**：Qwen3-VL 处理长视频 + chunked prefill 时，输出质量不再因切分点不同而波动。

### 12. [KV Offload] Batch manager lookups over ordered key slices (#74370)

- **代码层面**：`lookup()` 接口从"单 key → LookupResult"改为"有序 key 列表 → 等长 LookupResult 列表"；P2P 模式下未解析的 key 返回 `RETRY` 而非 `None`；更新文档、大量测试和调度器调用点（`_maximal_prefix_lookup` 增加 `results` 参数）。
- **新手概念课堂**：把"挨个打电话问有没有货"改成"发一张清单一次问完"。代价是接口契约变严格：必须按顺序返回、不能中途停止、可能被问到不会实际加载的 key（因为要扫描滑动窗口）。
- **对你有什么影响**：自定义 tier 实现需要迁移；迁移后 P2P/多层存储的调度延迟会明显下降。

### 13. [Bugfix][ROCm][GLM-5.3-Flash] Keep the FNUZ NaN byte out of the indexer query on gfx942 (#76117)

- **代码层面**：在 `vllm/models/glm5next/amd/ops/kpool_compress.py` 新增融合的 Hadamard-128 + FP8 量化 Triton kernel（`_fwht_stage` 等），使用 `get_fp8_min_max()` 获取平台正确的 FP8 范围（FNUZ 为 224，FN 为 448）；新增测试验证 FNUZ 下不产生 `0x80` 字节、scale 正确。
- **新手概念课堂**：Hadamard 变换是"把向量旋转一下"让数值更均匀，便于量化。FNUZ 没有 -0，`0x80` 是 NaN——如果量化时把很小的负数舍入成 -0，就会变成 NaN 污染整个注意力打分。
- **对你有什么影响**：在 AMD MI300（gfx942）上跑 GLM-5.3-Flash 不再出现 NaN 输出。

### 14. [Model] Add Ling 3.3 Flash CSA and MLA DSpark support (#77379)

- **代码层面**：新增 `vllm/models/bailing_v3/csa.py`（CSA 索引器抽象）和 `nvidia/ops/csa.py`（Triton 实现：`LingCSAIndexer`、`csa_pool_chunk`、`csa_ring_tail`、`csa_select_tokens` 等），新增 `test_csa.py` 覆盖 ring wrap、chunk 与 one-shot 一致性、平台分发。
- **新手概念课堂**：CSA（Compressed Sparse Attention）是一种稀疏注意力，用环形缓冲区（ring buffer）保存"最近若干组"的状态。DSpark 是投机解码的 draft 模型。这是为新模型 Ling-3.3-flash 铺路的底层算子。
- **对你有什么影响**：Ling-3.3-flash 的稀疏注意力和投机解码在 NVIDIA GPU 上可用；非 CUDA 平台会抛 `NotImplementedError`（测试明确验证了这一点）。

### 15. [Metrics][EC] Honor collect_stats across ECCPU and ECTiering scheduler and worker (#77739)

- **代码层面**：`ECCPUConnector` 和 `ECTieringConnector` 的 scheduler/worker 支持 `set_collect_stats(bool)`；元数据中携带 `collect_stats` 并在 `bind_connector_metadata` 时传播到 worker；关闭时清空已排队统计、跳过后续计数。
- **新手概念课堂**：`collect_stats` 是"要不要记录性能指标"的开关。关闭时不只是不记录，还要清掉已积累的数据并通知 worker 别记，否则指标会"半开半关"导致数据不一致。
- **对你有什么影响**：不需要 EC（Encoder Cache）指标的生产环境可以彻底关掉统计开销，减少 CPU 和内存占用。

### 16. [Bugfix][EC Connector] Skip items that bypass the encoder on the producer (#77611)

- **代码层面**：Mooncake EC scheduler 在构建 push 元数据时，跳过"被 `limit_per_prompt` 限制为 0 的模态"以及 `prompt_embeds`（调用方自带、不走编码器）；测试用 `limit_per_prompt={"video": 0}` 验证 video 和 prompt_embeds 不被 push。文档补充说明。
- **新手概念课堂**：EC Connector 负责把编码器输出的 embedding 从 producer 推到 consumer。如果某个模态被限制为 0 个（比如禁用视频），它根本没有 embedding，但请求里仍会列出这个 media——如果不跳过，consumer 会一直等一个永远不会来的 push，直到超时。
- **对你有什么影响**：混合模态请求（部分模态被禁用）不再出现 consumer 卡死等待超时。

### 17. [MM][CG] Support ViT encoder CUDA Graph for LLaVA-NeXT (#74543)

- **代码层面**：文档兼容性表新增 `LlavaNextForConditionalGeneration`；`examples/generate/multimodal/vision_language_offline.py` 加入 `llava-next`；测试新增 `_llava_next_dummy_hf_overrides`（保持 vision_config 至少 2 层，因为 LLaVA-NeXT 取 `vision_feature_layer=-2`）和 `llava_next` 测试配置（token budget 2880、每 batch 最多 2 个 vision item）。
- **新手概念课堂**：CUDA Graph 是"把一串 kernel 启动录下来，之后一键重放"，省掉每次的 CPU 启动开销。给 ViT 加 CUDA Graph 意味着图像编码也能享受这个加速，但需要预先知道 token budget（因为 graph 大小固定）。
- **对你有什么影响**：LLaVA-NeXT 多图/批量图像推理延迟下降，吞吐提升。

### 18. [CI/Build] Remove PyPI upload step from release pipeline (#77815)

- **代码层面**：删除 `.buildkite/release-pipeline.yaml` 中的 `publish-wheels` group 和 `.buildkite/scripts/upload-release-wheels-pypi.sh` 脚本（80 行），保留 DockerHub 发布步骤。
- **新手概念课堂**：这是发布流程的调整——不再由 Buildkite 自动上传 wheel 到 PyPI（可能改为其他渠道或人工发布）。
- **对你有什么影响**：如果你依赖 Buildkite 自动发布流程，需要了解新的发布路径；普通用户 `pip install vllm` 不受影响。

### 19. [Perf][KVConnector] Enable forward-anchored sends for hybrid Mamba models (#77720)

- **代码层面**：MooncakeConnector 的 `far`（forward-anchored）模式现在对 hybrid MLA+Mamba 模型启用（之前会 fallback 到 `request_finished`）；测试参数化覆盖 prefix-cache aligned / coarser mamba checkpoint backoff / no-prefix-cache 三种情况，验证 `far.enabled` 为 True 且 prompt 长度按 checkpoint 对齐。
- **新手概念课堂**：forward-anchored 发送是"在 prefill 前向过程中就分块发 KV"，而不是等整个请求结束再发，能降低 D 端首 token 延迟。Mamba 模型有 recurrent state（循环状态），之前因为对齐复杂被禁用；现在支持了。
- **对你有什么影响**：混合 Mamba 模型做 P/D 分离时，D 端首 token 延迟降低。

### 20. [Bugfix][Attention] Warm up prefill metadata kernels for PCP segments (#77788)

- **代码层面**：`vllm/v1/attention/backends/mla/sparse_swa.py` 的 `get_warmup_keys` 中，`max_prefills` 的上限从 `max_num_seqs` 改为 `max_num_seqs * pcp_multiplier`（PCP>1 时乘 2，因为 DualChunkSwap 把每个请求切成两段）；新增测试 `test_sparse_swa_warmup_keys.py` 验证。
- **新手概念课堂**：Triton 内核按输入规模编译。warmup 阶段会预先编译一批 `block_size` 对应的 kernel。如果 PCP 让实际 batch 行数翻倍而 warmup 没覆盖，运行时就会触发 JIT 编译，造成首个请求卡顿。
- **对你有什么影响**：开启 PCP（prefill context parallelism）时，首个请求不再出现明显的编译卡顿。

## sglang
## 💡 今日关键词

- **关键词：异构硬件适配（NPU / XPU / MLU）**
  - 一句话解释：让同一套推理框架能在华为昇腾、Intel XPU、寒武纪 MLU 等非 NVIDIA 芯片上跑起来。
  - 为什么社区在关注：20 个 commit 里有 6 个以上直接涉及 NPU/XPU/MLU，说明 SGLang 正在从"CUDA 专用"走向"多硬件后端"，异构计算成为刚需。
  - 对新手意味着什么：如果你熟悉某类国产芯片或非 CUDA 后端，这是稀缺技能；做硬件适配、内核移植、平台兼容性测试都有大量机会。

- **关键词：量化与显存优化（FP4 / Marlin / INT8 KV Cache）**
  - 一句话解释：用更少的比特存权重和 KV 缓存，让大模型能塞进更小的显存。
  - 为什么社区在关注：NVFP4/MXFP4 原地重排把峰值加载内存从 1.56 GiB 降到 0.39 GiB，MLU 新增 INT8 KV cache——显存是推理成本的硬约束。
  - 对新手意味着什么：量化是推理优化的核心赛道，懂 Marlin 布局、block 量化、KV cache 格式能直接参与性能优化。

- **关键词：CUDA Graph / torch.compile 兼容性**
  - 一句话解释：把一串 GPU 操作录制成图再回放，减少启动开销，但和图追踪、hook、动态形状容易打架。
  - 为什么社区在关注：NVTX hook 在 compile 追踪时出错、XPU 默认开启 decode graph、动态 stride 避免每形状编译一个 cubin——都是"图化"带来的真实坑。
  - 对新手意味着什么：理解 CUDA Graph 的捕获/回放机制、动态 vs 静态形状，是做高性能推理的必修课。

- **关键词：Triton 内核调优与配置化**
  - 一句话解释：用 Triton 写 GPU 内核，并通过 JSON 配置文件为不同形状/硬件选最优分块参数。
  - 为什么社区在关注：新增 H100 DeepSeek-V2-Lite MoE 配置、跳过无用统计量、避免 constexpr 过度特化——内核调优是性能提升的主战场。
  - 对新手意味着什么：Triton 门槛低于 CUDA C++，是新手进入 GPU 内核优化的最佳入口。

- **关键词：分布式推理与 PD 分离（Prefill/Decode Disaggregation）**
  - 一句话解释：把"预填充"和"解码"拆到不同机器上跑，KV 缓存跨机传输。
  - 为什么社区在关注：XPU 支持 PD 增量 KV 传输、weight-sync 修复非 CUDA 张量归约——大规模部署的通信细节决定稳定性。
  - 对新手意味着什么：分布式推理是工业级部署的核心，懂 KV 传输、权重同步、IPC 能参与系统级优化。

## 🧪 重要知识点 & 动手实验

- **知识点 1：torch.compile 追踪期间跳过 hook（Commit 1）**
  - **是什么**：`torch.compiler.is_compiling()` 判断当前是否处于编译追踪阶段，若是则提前 return，避免 NVTX 性能标记 hook 干扰图捕获。
  - **为什么重要**：`torch.compile` 会把 Python 代码追踪成图，任何有副作用的 hook（如 NVTX range push/pop）都可能导致追踪失败或生成错误图，进而让 CUDA Graph 预热崩掉。不懂这个坑，你的自定义 hook 会在 compile 模式下莫名报错。
  - **动手试试**：
    ```python
    import torch
    import torch.nn as nn

    class MyHook:
        def __call__(self, module, inp, out):
            if torch.compiler.is_compiling():
                return  # 关键：编译追踪时跳过
            print(f"hook fired: {module.__class__.__name__}")

    model = nn.Sequential(nn.Linear(4, 4), nn.ReLU())
    for m in model.modules():
        m.register_forward_hook(MyHook())

    # 普通 eager 模式：会打印 hook
    model(torch.randn(2, 4))

    # compile 模式：hook 被跳过
    compiled = torch.compile(model)
    compiled(torch.randn(2, 4))
    ```
  - **预期结果**：eager 模式下看到 `hook fired: Linear` 等输出；compile 模式下不打印（或仅在首次追踪外触发），说明你理解了"编译追踪期副作用"的规避方式。

- **知识点 2：原地重排权重降低峰值内存（Commit 3）**
  - **是什么**：`_repack_moe_fp4_weight_for_marlin` 新增 `in_place` 参数，复用原权重张量的内存逐 expert 写入重排结果，而不是先建一个 list 再 `torch.stack` 新分配一份。
  - **为什么重要**：MoE 模型每层权重巨大，非原地重排需要"原权重 + 新权重"两份内存，峰值翻倍。原地重排利用"重排前后字节数相同"这一事实，把峰值从 1.56 GiB 降到 0.39 GiB。不懂内存复用，加载大模型时容易 OOM。
  - **动手试试**：
    ```python
    import torch

    # 模拟：非原地 vs 原地，观察内存
    num_experts, size_n, size_k = 8, 64, 64
    weight = torch.randn(num_experts, size_n, size_k // 2, dtype=torch.uint8)

    # 非原地：需要额外一份
    out1 = torch.empty_like(weight)
    for i in range(num_experts):
        out1[i].copy_(weight[i].flip(-1))  # 模拟重排
    print("非原地后，原 weight 仍占内存")

    # 原地：直接写回
    for i in range(num_experts):
        tmp = weight[i].flip(-1).clone()
        weight[i].copy_(tmp)
    print("原地后，只占一份内存")
    ```
  - **预期结果**：用 `torch.cuda.memory_allocated()`（或 CPU 版 `tracemalloc`）对比两种方式的峰值，原地版峰值明显更低。理解"字节数相同即可原地复用"的判据。

- **知识点 3：log-sum-exp 的数值稳定写法（Commit 6）**
  - **是什么**：`logaddexp(row_log_sum + row_max - next_max, ...)` 改为 `logaddexp(row_log_sum + (row_max - next_max), ...)`，先做减法再相加，避免大数相加时的精度损失。
  - **为什么重要**：beam search 累积 log 概率，数值可能非常小（-1000 级别）。如果先 `row_log_sum + row_max` 再减 `next_max`，中间结果可能溢出或丢精度。括号顺序影响浮点结果的正确性——这是数值计算的基本功。
  - **动手试试**：
    ```python
    import torch

    row_log_sum = torch.tensor([-1e4])
    row_max = torch.tensor([-1e4])
    chunk_log_sum = torch.tensor([-1e4])
    chunk_max = torch.tensor([-1e4])
    next_max = torch.maximum(row_max, chunk_max)

    # 旧写法：先加后减
    old = torch.logaddexp(
        row_log_sum + row_max - next_max,
        chunk_log_sum + chunk_max - next_max,
    )
    # 新写法：先减后加
    new = torch.logaddexp(
        row_log_sum + (row_max - next_max),
        chunk_log_sum + (chunk_max - next_max),
    )
    print("old:", old, "new:", new, "diff:", (old - new).abs())
    ```
  - **预期结果**：在极端数值下 old 与 new 出现差异（甚至 old 为 NaN），new 保持稳定。掌握"先做减法保持数值范围"的技巧。

- **知识点 4：Triton 动态参数避免过度特化（Commit 19）**
  - **是什么**：把 `tokens: tl.constexpr` 改成普通参数并加 `@triton.jit(do_not_specialize=["tokens"])`，让运行时 batch size 不再触发重新编译。
  - **为什么重要**：`tl.constexpr` 会把参数值编进内核，每个不同的 batch size 都编译一个新 cubin，编译缓存爆炸、启动变慢。动态参数让一个内核服务所有形状。不懂这个，你的 Triton 内核会在生产环境疯狂重编译。
  - **动手试试**：
    ```python
    import torch
    import triton
    import triton.language as tl

    @triton.jit(do_not_specialize=["n"])
    def add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        x = tl.load(x_ptr + offs, mask=mask)
        y = tl.load(y_ptr + offs, mask=mask)
        tl.store(out_ptr + offs, x + y, mask=mask)

    x = torch.randn(1000, device="cuda")
    y = torch.randn(1000, device="cuda")
    out = torch.empty_like(x)
    add_kernel[(triton.cdiv(1000, 256),)](x, y, out, 1000, BLOCK=256)
    # 换 n=2000 再跑，不会重新编译
    x2 = torch.randn(2000, device="cuda"); y2 = torch.randn(2000, device="cuda")
    out2 = torch.empty_like(x2)
    add_kernel[(triton.cdiv(2000, 256),)](x2, y2, out2, 2000, BLOCK=256)
    print("两次调用共用同一编译产物")
    ```
  - **预期结果**：第二次调用不触发编译（可通过 `TRITON_PRINT_AUTOTUNING` 或观察首次延迟确认）。理解 `do_not_specialize` 与 `constexpr` 的区别。

- **知识点 5：CUDA IPC 归约补丁的边界保护（Commit 7）**
  - **是什么**：`_reduce_tensor_modified` 在改写归约参数前检查 `output_fn is not reductions.rebuild_cuda_tensor`，非 CUDA 张量走原始路径，避免破坏 CPU 张量序列化。
  - **为什么重要**：monkey-patch 是"打补丁改全局行为"，如果不加条件判断，会误伤不该改的路径（比如 CPU 张量归约）。这是"补丁要精确、只改目标路径"的典型教训。
  - **动手试试**：
    ```python
    import torch
    from torch.distributed import reductions

    # 观察原始归约函数返回的 output_fn
    orig = reductions._reduce_tensor_original
    # 对 CPU 张量调用，看 output_fn 是什么
    t = torch.tensor([1.0, 2.0])
    # 实际调用需分布式环境；核心是理解：
    # patch 前应判断 output_fn 是否为 rebuild_cuda_tensor
    print("补丁应只在 output_fn 是 rebuild_cuda_tensor 时改写参数")
    ```
  - **预期结果**：理解"补丁前先判断目标函数身份"的模式。可在本地用 mock 验证：构造非 CUDA 归约调用，确认补丁不介入。

## 🔥 重要更新

- **Commit 3（FP4 Marlin MoE 原地重排）**：峰值加载内存从 1.56 GiB 降到 0.39 GiB/层，直接决定大 MoE 模型能否在有限显存加载，是实打实的显存优化。
- **Commit 10（XPU 默认开启 decode graph）**：XPU 用户开箱即得图加速，同时加了 PD prefill 角色、DCP、encoder-decoder 等场景的自动禁用保护，兼容性处理很完整。
- **Commit 5（DeepSeek-V4 RoPE 表按 req_to_token 行宽分配）**：修复 speculative decode 越界访问的非法内存访问，属于正确性 bug，影响长上下文场景稳定性。
- **Commit 15（MLU INT8 KV Cache）**：寒武纪平台新增 MHA/GQA/密集 MLA 的 INT8 KV cache，扩展了低精度推理的硬件覆盖面。

## 📋 逐条解读

### 1. fix(nvtx): skip NVTX hooks during torch.compile tracing
- **代码层面**：改 `nvtx_pytorch_hooks.py` 的 `module_fwd_hook` 和 `module_fwd_pre_hook`，开头加 `if torch.compiler.is_compiling(): return`。
- **新手概念课堂**：NVTX 是 NVIDIA 的性能标记工具，像在代码里插"计时书签"。`torch.compile` 会把代码"录像"成图，书签这种有副作用的操作会干扰录像，所以要跳过。
- **对你有什么影响**：使用 `torch.compile` + CUDA Graph 时不再因 NVTX hook 预热失败，普通用户感知为"图模式更稳了"。

### 2. [Test] [NPU] speculative: Stabilize the NGRAM MLA greedy comparison
- **代码层面**：改两个 NPU 测试文件，新增 `enable_tokenizer_batch_encode` 开关，调整测试 prompt 让 greedy 和 NGRAM 用同一 prefill batch。
- **新手概念课堂**：NGRAM 投机解码是"猜下一段词"加速，测试要保证 greedy 和 NGRAM 输入一致才能对比。batch encode 让所有 prompt 一起编码，消除形状差异导致的浮点抖动。
- **对你有什么影响**：NPU 上投机解码测试更稳定，CI 不再随机失败。

### 3. [Perf] quantization: Repack NVFP4/MXFP4 Marlin MoE experts in place
- **代码层面**：`_repack_moe_fp4_weight_for_marlin` 加 `in_place` 参数，复用原张量内存逐 expert 写入；调用处传 `in_place=True`。
- **新手概念课堂**：Marlin 是一种高效量化矩阵乘法布局。重排是"把权重换个摆法"，原地重排像"把书架上的书原地重新排列"，不用再买一个新书架。
- **对你有什么影响**：加载 FP4 MoE 模型时显存峰值大降，更容易加载大模型。

### 4. [Fix] compressed-tensors: Skip catch-all weight-mapper prefix for bare names and regexes
- **代码层面**：`apply_weight_name_mapper` 构造 `non_path_mapper`（去掉空前缀），对不含 `.` 或 `re:` 开头的名字用非路径映射器，避免 catch-all 前缀误匹配。
- **新手概念课堂**：权重名映射像"通讯录改名"，空前缀规则会匹配所有名字，误伤裸名和正则。分类处理才能精确映射。
- **对你有什么影响**：使用 compressed-tensors 量化时权重名映射更正确，减少加载错误。

### 5. [Fix] deepseek-v4: Size the RoPE tables like the req_to_token row
- **代码层面**：`rope_kwargs` 的 `seqlen` 从 `max_position_embeddings` 改为 `get_req_to_token_row_width(max_position_embeddings)`，并加注释说明 speculative decode 会越界。
- **新手概念课堂**：RoPE 是位置编码表，按位置索引。投机解码会"提前用"未来位置，表不够长就越界。req_to_token 行宽已预留余量，RoPE 表对齐它即可。
- **对你有什么影响**：DeepSeek-V4 长上下文 + 投机解码不再触发非法内存访问崩溃。

### 6. [Fix] beam-search: Preserve log-sums across compact SID chunks
- **代码层面**：`_stream_normalizer` 里 `logaddexp` 参数改为先做 `row_max - next_max` 再相加。
- **新手概念课堂**：log-sum-exp 是"对数和"的稳定算法，先减最大值再算指数，避免溢出。括号顺序影响浮点精度。
- **对你有什么影响**：beam search 在长序列下分数更准确，减少数值误差导致的选词偏差。

### 7. [Fix] weight-sync: Preserve non-CUDA tensor reductions in CUDA IPC patch
- **代码层面**：`_reduce_tensor_modified` 加判断，`output_fn` 不是 `rebuild_cuda_tensor` 时直接返回原结果。
- **新手概念课堂**：CUDA IPC 补丁是"给 CUDA 张量归约开小灶"，但补丁是全局的，不判断就会误伤 CPU 张量。加身份检查是精确补丁的标配。
- **对你有什么影响**：权重同步时 CPU 张量不再被误改，序列化正常。

### 8. [Doc] [NPU] docs: update Ascend NPU docs
- **代码层面**：更新贡献指南，重新组织测试目录说明，补充 E2E vs 单元测试、CI 注册方式、`terminate_and_kill_process_tree` 用法。
- **新手概念课堂**：文档是"给新人的地图"，把测试目录、CI suite、清理进程的正确姿势写清楚，减少踩坑。
- **对你有什么影响**：参与 NPU 开发时能按文档正确写测试、注册 CI。

### 9. [Doc] [NPU] docs: Show how to profile and tune Ascend operators
- **代码层面**：重写算子性能优化文档，给出 `msprof op`  profiling 流程、Triton 向量加法示例、读计数器、调 tiling 的步骤。
- **新手概念课堂**：profiling 是"给代码做体检"，msProf 是昇腾的体检仪，能看每个算子耗时和硬件计数器。
- **对你有什么影响**：想优化 NPU 算子时有完整可复制的操作手册。

### 10. [Feat] [XPU] graph: Enable full decode graph by default and harden compatibility
- **代码层面**：XPU 默认 decode graph 从 `disabled` 改为 `full`；新增 `handle_xpu_attention_backend_compatibility`，在 PD prefill、DCP、encoder-decoder、MHA page_size=1 等场景自动禁用。
- **新手概念课堂**：decode graph 是"把解码每步录成图回放"省启动开销。默认开启要配好"哪些场景不能用图"的自动降级。
- **对你有什么影响**：XPU 用户默认享受图加速，特殊场景自动回退 eager 不报错。

### 11. [Feat] [Intel] disaggregation: Support PD incremental KV transfer on XPU
- **代码层面**：`CommonKVManager` 新增 `_success_times` 记录传输完成时间，`_new_success_times` 只在 prefill 且报告延迟时启用；状态更新时打时间戳。XPU 文档补充 decode radix cache 和 WAR barrier 说明。
- **新手概念课堂**：PD 分离是"预填充机器和解码机器分工"，增量 KV 传输是"只传新增的 KV 页"。时间戳记录用于监控传输延迟。
- **对你有什么影响**：XPU 上 PD 分离支持增量传输，减少跨机带宽浪费。

### 12. [Doc] agents: Slim and reorganize repo-native agent context, rules, and skills
- **代码层面**：精简 `.agents/skills/add-jit-kernel/SKILL.md` 等 agent 文档，把冗长教程压缩成要点清单。
- **新手概念课堂**：agent 上下文文档是"给 AI 编程助手的说明书"，精简后 token 更省、要点更突出。
- **对你有什么影响**：使用 AI 辅助开发时上下文更精炼，规则更易遵循。

### 13. [Feat] [NPU] kimi-k3: support KDA DWDP prefill with CANN VMM
- **代码层面**：新增 `kda_vmm.py`（CANN VMM 传输），改 `ascend_kda_backend.py` 用 `ssm_states[gather_indices]` 替代 `index_select`（规避 A5 存储偏移问题），更新 `dense_dwdp_size` 文档。
- **新手概念课堂**：DWDP 是"稠密权重分布式数据并行"，每 rank 存 1/N，运行前聚合成整层。CANN VMM 是昇腾的虚拟内存管理，用于高效跨卡搬运。
- **对你有什么影响**：Kimi-K3 在昇腾 NPU 上 PD prefill 支持 DWDP，显存占用更均衡。

### 14. [Perf] diffusion: Accelerate ERNIE-Image Ministral-3 PE with SM90 FA3 and static KV-cache CUDA Graph decode
- **代码层面**：`pe_loader.py` 新增 `_can_use_ministral3_cuda_graph` 判断（SM90、bf16、无 sliding window、线性层无 bias 等），用 FA3 + 静态 KV cache CUDA Graph 加速 PE 解码。
- **新手概念课堂**：PE 是"prompt encoder"，扩散模型里编码提示词的组件。静态 KV cache + CUDA Graph 让解码每步复用图，省启动开销。
- **对你有什么影响**：ERNIE-Image 在 H100 上 PE 阶段更快，图像生成延迟降低。

### 15. [Feat] [MLU] attention: Add int8 kv cache support
- **代码层面**：`mla_buffer_mlu.py` 内核加 `scale_ptr` 参数做反量化；文档补充 MLU INT8 KV cache 格式说明（MHA/GQA 需 K/V head dim 匹配，密集 MLA 存压缩 KV + RoPE + 每 token 一个 FP32 scale）。
- **新手概念课堂**：INT8 KV cache 是"用 8 位存 KV 缓存"，省一半显存，但需要 scale 还原精度。MHA/GQA/MLA 的存储布局不同。
- **对你有什么影响**：寒武纪 MLU 用户可用 INT8 KV cache 省显存，支持 MHA/GQA/密集 MLA。

### 16. [Perf] [NVIDIA] moe: Add H100 Triton MoE config for DeepSeek-V2-Lite
- **代码层面**：新增 JSON 配置文件 `E=64,N=1408,device_name=NVIDIA_H100_80GB_HBM3.json`，为不同 token 数（1/2/4/.../96）指定 BLOCK_SIZE_M/N/K、GROUP_SIZE_M、num_warps、num_stages。
- **新手概念课堂**：MoE 内核按 token 数选分块参数，小 batch 用小块、大 batch 用大块。JSON 配置是"调优结果的存档"，不用每次自动调。
- **对你有什么影响**：DeepSeek-V2-Lite 在 H100 上 MoE 推理更快，开箱即用最优配置。

### 17. [Fix] [NVIDIA] dsa: Use 32-row KV tiles for BF16 TileLang sparse attention on SM10x above 32 heads
- **代码层面**：`tilelang_kernel.py` 新增分支：SM10x、d_v=512、tail_dim=64、num_heads>32 时用 `block_I=32` 的 v2 内核，因为 64 行 tile 需 231680 字节共享内存超过 231424 上限。
- **新手概念课堂**：共享内存是 GPU 片上高速缓存，有硬上限。tile 太大放不下，就要缩小 tile。SM10x 没有 wgmma，共享内存更紧张。
- **对你有什么影响**：SM10x（如 B200）上多头稀疏注意力不再因共享内存超限报错。

### 18. [Perf] fla: Skip unused gated-norm statistics in the Triton kernel
- **代码层面**：`_layer_norm_fwd_1pass_kernel` 加 `STORE_STATS: tl.constexpr`，`_layer_norm_fwd` 加 `return_stats` 参数，为 False 时不分配 mean/rstd 也不写。
- **新手概念课堂**：layer norm 前向会算 mean/rstd，反向需要它们。如果只做前向（如推理），这些统计量没人用，跳过能省内存和写带宽。
- **对你有什么影响**：gated norm 前向推理更快、显存更省。

### 19. [Fix] dsa: Avoid tl.constexpr for dynamic runtime strides and token counts
- **代码层面**：`cp_split.py` 的 `tokens` 和 `transform_index.py` 的 `page_table_row_stride` 从 `tl.constexpr` 改为普通参数，加 `@triton.jit(do_not_specialize=[...])`。
- **新手概念课堂**：`constexpr` 参数值编进内核，每个值编译一个新 cubin。动态参数让一个内核服务所有形状，避免编译缓存爆炸。
- **对你有什么影响**：DSA 注意力在不同 batch/上下文长度下不再疯狂重编译，启动更快。

### 20. [Perf] [NPU] attention: Keep DeepSeek V4.1 replay sequence lengths on device
- **代码层面**：`_dsv41_qli_kv_lens` 去掉从 CPU `seq_lens_cpu_int` 读取的路径，改用设备端 `actual_seq_lengths_kv`；`_dsv41_live_row_mask` 参数从 `final_kv_lens_cpu` 改为 `final_kv_lens`。
- **新手概念课堂**：CPU↔NPU 数据搬运（D2H）很慢，图回放时更要避免。把序列长度留在设备端，减少同步开销。
- **对你有什么影响**：DeepSeek V4.1 在 NPU 上 verify 图回放更快，减少 host-device 同步。

---
> 🤖 Generated by [daily-llm-tracker](https://github.com/ball-out-of-tune/daily-llm-tracker)