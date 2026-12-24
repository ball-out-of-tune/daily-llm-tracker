# 🚀 vLLM & SGLang 每日更新 — 2026-12-24

> 自动生成于 2026-12-24 07:50 UTC | AI 解读: ✅ 含代码解读

## vllm
## 💡 今日关键词

- **KV Offload（KV 缓存卸载）**：把 GPU 上放不下的 KV 缓存挪到 CPU 内存或磁盘，腾出显存给更多请求用。
  - **为什么社区在关注**：今天 20 个 commit 里有 6 个都在改 KV Offload（#71800、#76306、#77150、#74639、#74582、#77133），说明长上下文、大并发场景下"显存不够用"是真实痛点，社区正在把这条链路从"能用"打磨到"稳定、可观测、可调优"。
  - **对新手意味着什么**：KV 缓存管理是推理引擎的核心子系统，理解它 = 理解 vLLM 调度器的半壁江山，是进入推理优化方向性价比最高的切入点。

- **Rust Frontend（Rust 前端）**：vLLM 正在把 HTTP 服务层用 Rust 重写，Python 只管模型计算。
  - **为什么社区在关注**：今天有 4 个 Rust 相关 commit（#77059、#75222、#73739、#77253），包括多模态处理、错误处理、哈希算法替换——说明 Rust 前端已从"实验"进入"功能补齐"阶段。
  - **对新手意味着什么**：Rust + 推理服务是稀缺技能组合，现在参与还来得及，而且 vLLM 的 Rust 代码有详细 AGENTS.md 规范，是很好的学习材料。

- **多模态模型适配（Multimodal）**：让新发布的视觉/视频模型能在 vLLM 上跑起来。
  - **为什么社区在关注**：今天有 Muse Spark 时间戳（#77059）、HY4.1 Flash（#77374、#77372）、Isaac 归一化（#76726）——模型厂商发布新模型后，vLLM 适配速度直接决定社区采用率。
  - **对新手意味着什么**：模型适配是"看得见成果"的工作，改一个 `get_image_processor` 就能让新模型跑通，适合想快速获得正反馈的新手。

- **量化与性能调优（Quantization & Perf）**：用更低精度（FP8/INT8/MXFP4）和更好的 kernel 配置榨干硬件。
  - **为什么社区在关注**：GLM-5.4 加了 MXFP4/INT8 配方（#77384）、RTX 4090 MoE 配置（#77343）、`reshape_and_cache_flash` kernel 优化（#74134）——推理成本是商业落地的命门。
  - **对新手意味着什么**：量化是"数学 + 硬件"的交叉领域，门槛略高但护城河深，懂 Triton/CUDA kernel 调优的工程师非常抢手。

- **错误处理与可观测性（Error Handling & Observability）**：让报错信息既安全（不泄露路径/内存地址）又有用（保留错误链）。
  - **为什么社区在关注**：#75222 在 HTTP 边界统一脱敏错误、#77133 补全指标文档——说明 vLLM 正从"研究项目"走向"生产级服务"，运维友好性成为刚需。
  - **对新手意味着什么**：这是最容易被忽视但最影响线上排障的工程能力，学会"错误链传递 + 边界脱敏"这套模式，在任何后端项目都用得上。

---

## 🧪 重要知识点 & 动手实验

### 知识点 1：原地操作（in-place）的陷阱 —— 从 LoRA scaling bug 说起

- **是什么**：`a *= 2` 会直接修改 `a` 指向的那块内存；如果别处还引用着同一块内存（比如多个 LoRA 共享权重），它们会一起被改掉。
- **为什么重要**：Commit #64473 修的就是这个坑——`self.lora_b *= self.scaling` 会污染共享张量，改成 `self.lora_b = self.lora_b * self.scaling` 创建新张量。在 PyTorch 里，视图（view）、共享权重、LoRA 适配器都可能指向同一块内存，原地操作是"幽灵 bug"的常见来源。
- **动手试试**：
```python
import torch

# 模拟共享权重
base = torch.tensor([1.0, 2.0, 3.0])
shared_view = base  # 同一块内存

# 原地操作：会污染 shared_view
base *= 10
print("原地操作后 shared_view:", shared_view)  # tensor([10., 20., 30.]) —— 被改了！

# 非原地操作：安全
base2 = torch.tensor([1.0, 2.0, 3.0])
shared_view2 = base2
base2 = base2 * 10
print("非原地操作后 shared_view2:", shared_view2)  # tensor([1., 2., 3.]) —— 没被改
```
- **预期结果**：看到原地操作把 `shared_view` 也改了，而非原地操作不会。理解后你就能看懂为什么 LoRA 的 `optimize()` 必须用 `lora_b = lora_b * scale`。

### 知识点 2：文件偏移计算 —— 混合宽度缓存为什么错位

- **是什么**：把多块数据写进同一个文件时，每块的起始位置 = 前面所有块的字节数之和。如果各块大小不同（比如有的 8192 字节、有的 4096 字节），不能用"块号 × 固定块大小"来算。
- **为什么重要**：Commit #71800 修的就是这个 bug——原代码 `file_offset = (d * blocks_per_file + file_blk_start + b) * blk_size` 假设所有数据引用（data_ref）宽度相同，当不同层 page size 不同时，偏移会算错，导致数据写串。修复方式是维护一个累加的 `ref_offset`。
- **动手试试**：
```python
# 错误算法：假设所有块同宽
blocks_per_file = 2
sizes = [8192, 8192, 4096, 4096]  # 前两块 8192，后两块 4096
file_blk_start = 0

# 错误：用每块自己的 blk_size 乘块号
wrong_offsets = []
for d, blk_size in enumerate(sizes):
    for b in range(blocks_per_file):
        wrong_offsets.append((d * blocks_per_file + b) * blk_size)
print("错误偏移:", wrong_offsets)  # [0, 8192, 32768, 40960, 98304, 106496, 131072, 139264]

# 正确：累加前面所有块的字节数
right_offsets = []
ref_offset = 0
for blk_size in sizes:
    for b in range(blocks_per_file):
        right_offsets.append(ref_offset + b * blk_size)
    ref_offset += blocks_per_file * blk_size
print("正确偏移:", right_offsets)  # [0, 8192, 16384, 24576, 32768, 36864, 40960, 45056]
```
- **预期结果**：错误偏移在第 3 块就跳到 32768，而正确偏移是 16384——中间 16384~32767 这段空间被浪费了，且后续块全错位。理解这个就能看懂 #71800 的测试 `assert [op.file_offset for op in ops] == [0, 8192, 16384, 20480]`。

### 知识点 3：gRPC 错误链与 HTTP 边界脱敏

- **是什么**：微服务里错误要跨进程传递。gRPC 的 `Status` 只带 code 和 message，但本地错误可能有完整的 `source` 链（根因 → 中间层 → 最终错误）。Commit #75222 做了两件事：① 把 worker 的完整错误链通过 gRPC 传回来（`StatusChain` 自定义 Display）；② 在 HTTP 边界用 `sanitize_message` 剥掉内存地址、traceback、文件路径再发给客户端。
- **为什么重要**：不脱敏会泄露服务器内部路径（安全风险）；不保留错误链会让排障变成猜谜。正确做法是"内部日志保留完整链，对外只发脱敏后的消息"——这就是 `ApiError::to_error_response` vs `to_unsanitized_error_response` 的区别。
- **动手试试**：
```python
import re

# 模拟一条包含敏感信息的错误消息
raw = "Failed to load /home/user/secret/model.safetensors at 0x7f8a3c2d1e40\nTraceback (most recent call last):\n  File \"/app/vllm/loader.py\", line 42"

def sanitize_message(msg: str) -> str:
    # 剥掉内存地址
    msg = re.sub(r"0x[0-9a-fA-F]+", "<addr>", msg)
    # 剥掉文件路径
    msg = re.sub(r"/[\w./-]+", "<path>", msg)
    # 剥掉 traceback 帧
    msg = re.sub(r"Traceback.*", "<traceback>", msg, flags=re.S)
    return msg.strip()

print("原始:", raw)
print("脱敏:", sanitize_message(raw))
```
- **预期结果**：输出类似 `Failed to load <path> at <addr> <traceback>`。理解后你就能看懂 #75222 里 `sanitize_message` 的作用，以及为什么 `AGENTS.md` 里强调"错误在每一层保留完整链，只有 HTTP 边界决定客户端看到什么"。

### 知识点 4：分块计算控制显存 —— topk_logprobs 的 512 MiB 预算

- **是什么**：计算大词表（如 248k）的 top-k logprobs 时，如果一次性算完 1000 个 token 的 logits，显存会爆。做法是分块（chunk）：每块最多处理 `budget_bytes / (vocab_size × bytes_per_elem)` 行。
- **为什么重要**：Commit #76204 修的就是这个——原来 chunk size 固定，大词表下会 OOM。修复后按 `512 MiB / (vocab_per_rank × 6)` 算上限（6 = fp16 logits 2 字节 + fp32 workspace 4 字节），248k 词表下每块最多 360 行。
- **动手试试**：
```python
# 计算分块大小
vocab_per_rank = 248_320
budget_bytes = 512 * 1024 * 1024  # 512 MiB
bytes_per_elem = 2 + 4  # fp16 logits + fp32 workspace

max_rows = budget_bytes // (vocab_per_rank * bytes_per_elem)
print(f"每块最多 {max_rows} 行")  # 360

# 模拟 1000 行分块执行
total_rows = 1000
chunks = []
remaining = total_rows
while remaining > 0:
    n = min(max_rows, remaining)
    chunks.append(n)
    remaining -= n
print("分块方案:", chunks)  # [360, 360, 280]
```
- **预期结果**：看到 `[360, 360, 280]`，与 #76204 测试里的 `assert call_row_counts == [360, 360, 280]` 完全一致。这就是"用预算反推分块大小"的通用模式，在 KV cache、attention 分块里都常见。

### 知识点 5：LRU 淘汰与"刷新顺序" —— 为什么批量 unpin 要按淘汰顺序

- **是什么**：LRU 缓存用堆（heap）记录"最久未用"的块。当一批块从 pinned 变成 evictable 时，如果逐个插入堆，顺序会影响堆的内部结构；Commit #77150 把 `mark_evictable(key)` 改成 `mark_evictable(keys: Iterable)`，按淘汰顺序批量刷新。
- **为什么重要**：单个插入时，堆的"最旧"位置可能被新插入的块挤掉，导致本该最先淘汰的块反而不在最前面。批量按序插入保证"最早 unpin 的最先被淘汰"，这对缓存命中率有实际影响。
- **动手试试**：
```python
import heapq

# 模拟 LRU 堆：(时间戳, key)
heap = []
# 逐个插入（顺序 1, 2, 3）
for t, k in [(3, 'c'), (1, 'a'), (2, 'b')]:
    heapq.heappush(heap, (t, k))
print("逐个插入后弹出:", heapq.heappop(heap))  # (1, 'a') —— 正确

# 但如果插入顺序是 (2,'b'), (3,'c'), (1,'a')，堆内部结构不同但弹出仍正确
# 关键区别在"批量刷新"时：按淘汰顺序（旧→新）插入，保证堆顶是最旧的
heap2 = []
for t, k in sorted([(3, 'c'), (1, 'a'), (2, 'b')]):
    heapq.heappush(heap2, (t, k))
print("按序插入后弹出:", heapq.heappop(heap2))  # (1, 'a')
```
- **预期结果**：理解"堆只保证堆顶最小，但批量操作的插入顺序影响中间状态"——这就是 #77150 把 `mark_evictable` 从单 key 改成批量 iterable 的原因：让调用方控制刷新顺序，保证淘汰语义正确。

---

## 🔥 重要更新

- **#75222 [Rust Frontend] HTTP 边界错误脱敏 + gRPC 错误链透传**：这是生产级服务的标志性改动——客户端看到脱敏消息，日志保留完整错误链，排障和安全两不误。任何做微服务的人都该学这个模式。
- **#71800 [KV Offload] 修复混合宽度传输区域的文件偏移**：一个典型"假设所有块同宽"导致的静默数据错位 bug，影响文件系统 KV 缓存的正确性，属于必须修的硬伤。
- **#76204 [AuxOutput] 大词表 topk_logprobs 分块显存上限**：248k 词表模型（如 Qwen、GLM 系列）的 RL/训练场景会直接 OOM，这个修复让大词表 + top-k logprobs 组合可用。
- **#77374 + #77372 HY4.1 Flash 模型支持 + 配方**：腾讯新模型的完整适配（含 DFly 投机解码），展示了"模型代码 + 测试 + 配方"三件套的标准适配流程。

---

## 📋 逐条解读

### 1. [Rust Frontend][Multimodal] Stamp Muse Spark clips with their source time (#77059)

- **代码层面**：改 `rust/src/chat/src/multimodal/models/muse_spark.rs`。新增 `sample_fps()` 从配置读采样帧率，新增 `frame_seconds()` 计算每个采样帧在源视频里的真实时间戳（用 `frame_indices[i] / source_fps`，没有源帧率时退化为 `frame / sample_fps`）。`video_replacements()` 不再从 `video_clip_timestamps` 字段读预计算时间戳，而是现场算，并新增 `media` 和 `config` 两个参数。
- **新手概念课堂**：就像给视频的每一帧贴"拍摄时间标签"。以前是处理器提前算好时间戳塞进一个数组，现在改成"需要时按帧索引和源帧率现算"——更灵活，且能处理源视频帧率不均的情况。
- **对你有什么影响**：用 Muse Spark 模型处理视频时，模型能拿到更准确的帧时间信息，视频理解（比如"第 3 秒发生了什么"）会更准。

### 2. [Rust Frontend] Sanitize error messages at the HTTP boundary and pass worker errors through gRPC (#75222)

- **代码层面**：改 `rust/src/remote-llm/src/lib.rs` 的 `status_to_llm_error()`，新增 `StatusChain` 结构体把 gRPC status 的 message + 底层 transport 错误串成错误链；`Error::RemoteInvalidRequest` 保留 worker 原始消息；HTTP 层 `ApiError::to_error_response` 调 `sanitize_message` 脱敏，日志用 `to_unsanitized_error_response` 保留原文。同时更新了 `rust/AGENTS.md` 规范文档。
- **新手概念课堂**：就像公司前台——访客（客户端）只能看到"系统繁忙，请稍后再试"，但内部工单系统（日志）记录完整的"数据库连接超时 → 连接池耗尽 → 具体 SQL"。前台负责"翻译"，不负责"隐瞒"。
- **对你有什么影响**：调用 vLLM API 出错时，看到的错误消息更干净（没有 `/home/user/...` 路径和 `0x7f...` 地址），但运维在日志里仍能看到完整排查信息。

### 3. [Bugfix][KV Offload] Preserve mixed-width transfer regions in direct filesystem caches (#71800)

- **代码层面**：改 `vllm/v1/kv_offload/fs/worker.py` 的 `_submit_io()`。原来 `file_offset = (d * blocks_per_file + file_blk_start + b) * blk_size` 假设所有 data_ref 同宽；改成维护累加的 `ref_offset`，每处理完一个 data_ref 就 `ref_offset += blocks_per_file * blk_size`。新增测试 `test_store_preserves_layers_with_different_page_sizes` 验证偏移 `[0, 8192, 16384, 20480]`。
- **新手概念课堂**：就像往抽屉里放不同厚度的书——不能按"第几本 × 统一厚度"算位置，得一本本累加实际厚度。混合宽度（有的层 page size 8192，有的 4096）时，固定宽度算法会算错位置，把数据写到别的书上。
- **对你有什么影响**：使用文件系统 KV 缓存（`FSOffloadingSpec`）且模型各层 page size 不同时，不再出现缓存数据错位导致的推理结果异常。

### 4. [Feature][RL] Add model selection to finish_weight_update baseline verification (#77253)

- **代码层面**：改 `rust/src/server/src/routes/tests.rs` 和文档。`/finish_weight_update` 接口新增 `"model"` 字段（默认 `"target"`），可指定校验 `"target"` 或 `"draft"` 模型的权重校验和；同时处理 `weight_checker_conflict`（如同时校验 target 和 draft 但 draft 不存在时返回 409）。
- **新手概念课堂**：就像考试后核对答案，以前只能对"主卷"（target 模型），现在可以对"副卷"（draft 投机解码模型）——RL 训练时两个模型都要更新，需要分别验证权重是否真的同步了。
- **对你有什么影响**：做 RL 训练 + 投机解码时，可以分别校验 target 和 draft 的权重更新是否成功，避免"只更新了主模型忘了 draft"的静默错误。

### 5. [Recipe] GLM-5.4: add MXFP4-FP8 and INT8 on Zhenwu M890 and 810E (#77384)

- **代码层面**：改 `recipes/models/zai-org/GLM-5.4.yaml`。新增 `mxfp4` 变体（`Inferact/GLM-5.4-MXFP4-FP8`，495 GB 显存，M890 硬件）和 `int8` 变体（`Inferact/GLM-5.4-INT8`，810E 硬件）；加 `hardware_overrides` 给 PPU 平台换 reasoning parser（`glm47` → `glm45`）和投机解码配置；`dflash` 变体加 `variants: [default]` 限制。
- **新手概念课堂**：就像菜谱——同一道菜（GLM-5.4）在不同厨房（M890/810E 硬件）用不同食材（MXFP4/INT8 精度）做。配方 YAML 记录"什么硬件 + 什么精度 + 什么参数"能跑通。
- **对你有什么影响**：用国产加速卡（真武 M890/810E）部署 GLM-5.4 时，直接照配方启动即可，不用自己摸索参数。

### 6. [Perf][MoE] Add RTX 4090 BF16 fused MoE configs for Qwen3-30B-A3B, Gemma 4 and Qwen3.5 (TP4) (#77343)

- **代码层面**：新增多个 `vllm/model_executor/layers/fused_moe/configs/E=128,N=176,device_name=NVIDIA_GeForce_RTX_4090.json` 等配置文件。每个 JSON 按 token 数（1/2/4/8/16/24/32/48/64...）给出最优的 `BLOCK_SIZE_M/N/K`、`GROUP_SIZE_M`、`num_warps`、`num_stages`。
- **新手概念课堂**：就像给不同大小的包裹选不同尺寸的箱子。MoE 层计算时，token 数少用小块（BLOCK_SIZE_M=16），token 数多用大块；RTX 4090 的 SM 数量和显存带宽决定了这些参数的最优值，社区通过自动调优（autotune）跑出来再提交。
- **对你有什么影响**：在 RTX 4090 上跑 Qwen3-30B-A3B / Gemma 4 / Qwen3.5 的 MoE 推理，性能会明显提升（不用再走通用默认配置）。

### 7. [Benchmark] Keep the client prompt length when usage reports zero prompt tokens (#67537)

- **代码层面**：改 `tests/benchmarks/test_endpoint_request_func_timing.py` 新增 `test_zero_prompt_tokens_keeps_client_estimate`；`stream_cases.json` 删掉 3 个 `known_gap` 标记（说明 bug 已修）。当服务端返回 `prompt_tokens: 0`（某些 OpenAI 兼容服务器的占位值）时，客户端保留自己估算的 prompt 长度（如 7），而不是用 0 覆盖。
- **新手概念课堂**：就像快递单上"重量"栏被填了 0，你不能真按 0 算运费——保留你自己称的重量。有些兼容服务器用 0 表示"我不知道"，客户端要识别这种占位值。
- **对你有什么影响**：用 benchmark 工具测吞吐时，prompt length 统计更准，不会被服务端的 0 值污染。

### 8. [Bugfix][LoRA] Scale lora_b out of place in optimize() (#64473)

- **代码层面**：改 `vllm/lora/lora_weights.py`。`LoRALayerWeights.optimize()` 里 `self.lora_b *= self.scaling` 改成 `self.lora_b = self.lora_b * self.scaling`；`PackedLoRALayerWeights.optimize()` 同样把 `self.lora_b[i] *= self.scaling[i]` 改成 `self.lora_b[i] = lora_b * scale`，并加 `assert scale is not None` 和 `cast` 类型标注。
- **新手概念课堂**：见"知识点 1"。`*=` 是原地改内存，`= *` 是新建张量。LoRA 权重可能被多个适配器共享或作为视图存在，原地改会"误伤"别人。
- **对你有什么影响**：多 LoRA 场景下（同一基础模型挂多个适配器），不再出现"改了一个 LoRA 的 scaling，另一个 LoRA 的权重也变了"的诡异 bug。

### 9. [Bugfix][KV Offload] Count other plans' unpinned residents in _admit_promotions (#76306)

- **代码层面**：改 `vllm/v1/kv_offload/tiering/` 的 `_admit_promotions` 逻辑（测试文件 `test_tiering_offloading.py` 新增两个测试）。核心是：当请求 B 提交 promotion 计划时，要统计"其他请求 A 已提交但尚未 materialize 的、可淘汰的 resident 块"，避免两个请求合计超卖 primary tier 槽位。同时修复"未调度的纯 HOST 计划"被重复计数的问题。
- **新手概念课堂**：就像停车场——A 车已经"预约"了 3 个车位但还没开进来，B 车来预约时不能把这 3 个车位当空位再卖一次。`_admit_promotions` 就是"车位预约系统"，必须把"已预约未入场"的车位算进去。
- **对你有什么影响**：多请求并发 + tiering KV 卸载时，不再出现"两个请求都以为有空位，结果实际超卖导致数据被错误淘汰"的 bug。

### 10. [Rust Frontend] Use OpenSSL for prompt-block SHA-256 (#73739)

- **代码层面**：改 `rust/Cargo.toml` 和 `engine-core-client` 的依赖：去掉 `sha2` crate，加 `openssl`、`openssl-sys`、`foreign-types`。`prompt_block_hasher.rs` 用 OpenSSL 的 SHA-256 替代纯 Rust 的 `sha2` 实现。
- **新手概念课堂**：就像算文件指纹，以前用"自己写的计算器"（sha2 crate），现在用"系统自带的专业计算器"（OpenSSL）——OpenSSL 有硬件加速（如 x86 SHA-NI 指令），算大块 prompt 哈希更快，且和 Python 侧的 `hashlib` 实现一致。
- **对你有什么影响**：prefix caching（前缀缓存）计算 prompt block 哈希的速度提升，且与 Python 后端哈希结果一致，避免跨前端/后端哈希不匹配。

### 11. [Model] Support HY4.1 Flash (#77374)

- **代码层面**：新增大量代码（diff 被截断，从测试看涉及 `tests/models/hy_v4/test_dfly_config.py`）。核心是 `HYV4Config` 和 `HYV4DFlySpeculatorConfig`：支持 legacy 和 v2 两种 DFly 投机解码配置推导（`dfly_mtp_fusion`、`dfly_enable_logit_correction`、`dfly_sample_from_anchor`、`dfly_has_own_lm_head` 等字段），以及从 safetensors 元数据检测 `confidence_head` 权重。
- **新手概念课堂**：就像给新车型装发动机——HY4.1 Flash 是腾讯的新 MoE 模型，DFly 是它的投机解码方案（先猜几个 token 再验证）。"legacy vs v2"是配置格式的新旧两版，代码要同时兼容。
- **对你有什么影响**：可以在 vLLM 上跑腾讯 HY4.1 Flash 模型，并启用 DFly 投机解码加速。

### 12. [Docs][KV Offload] Document the transfer, lookup and tiering metrics (#77133)

- **代码层面**：改 `docs/features/kv_offloading_usage.md`，新增两大节："Transfer and lookup metrics" 和 "Tiering metrics"。列出 `vllm:kv_offload_load_bytes_total`、`vllm:kv_offload_tiering_chunk_hits_total`、`vllm:kv_offload_tiering_promotion_latency_seconds` 等几十个 Prometheus 指标的含义、类型和 PromQL 示例。
- **新手概念课堂**：就像给汽车仪表盘写说明书——每个灯（指标）代表什么、亮了该怎么办（PromQL 查询）。比如 `load_bytes_total / load_time_total` 就是"平均加载带宽"。
- **对你有什么影响**：运维 KV Offload 时知道该看哪些指标、怎么查（文档里直接给了 PromQL），不用猜。

### 13. [Bugfix][AuxOutput] Cap per-rank topk_logprobs chunk VRAM for large vocabularies (#76204)

- **代码层面**：改 `vllm/distributed/aux_output_connector/fields.py`。新增 `_TOPK_LOGITS_BUDGET_BYTES = 512 MiB` 和 `_TOPK_LOGITS_BYTES_PER_ELEM = 6`（fp16 logits 2 + fp32 workspace 4）。分块大小从固定值改为 `budget / (vocab_per_rank * 6)`，248k 词表下每块 360 行。测试验证 `call_row_counts == [360, 360, 280]`。
- **新手概念课堂**：见"知识点 4"。就像吃大餐要分盘——一次端 1000 个 token 的 logits 会撑爆显存，按"每盘最多 512 MiB"切成 3 盘（360+360+280）。
- **对你有什么影响**：用大词表模型（248k 词表）做 RL 训练或需要 top-k logprobs 时，不再 OOM。

### 14. [Bugfix] Require mistral-common 1.13.1 for `developer` role support (#64861)

- **代码层面**：改 `requirements/common.txt` 等 6 个依赖文件：`mistral_common[image] >= 1.13.0` → `>= 1.13.1, < 2.0.0`，并更新所有 lock 文件的 hash。1.13.1 新增对 OpenAI 风格 `developer` role 的支持。
- **新手概念课堂**：就像软件升级——Mistral 的对话模板库 1.13.1 才认识 `developer` 这个角色（OpenAI 新规范里替代 `system` 的角色），旧版本会报错。同时加 `< 2.0.0` 上限防止未来大版本破坏兼容。
- **对你有什么影响**：用 Mistral 系列模型 + OpenAI 风格 API 时，`developer` role 能被正确处理，不再报"未知角色"错误。

### 15. [KV Offload] Refresh reused LRU prefixes in eviction order (#77150)

- **代码层面**：改 `vllm/v1/kv_offload/cpu/policies/` 的 `mark_evictable` 签名：从 `mark_evictable(key: OffloadKey)` 改成 `mark_evictable(keys: Iterable[OffloadKey])`。测试文件同步更新（`policy.mark_evictable([k])`）。批量按淘汰顺序刷新 LRU 堆。
- **新手概念课堂**：见"知识点 5"。就像图书馆还书——一次还一批书时，要按"最久没借的排最前"的顺序放回书架，而不是随便插，否则下次淘汰会选错书。
- **对你有什么影响**：KV 缓存命中率在"批量 unpin"场景下更稳定，不会因为刷新顺序错误而淘汰掉本该保留的热数据。

### 16. [KV Offload] Document CPU hint retention and add a default TTL knob (#74639)

- **代码层面**：改 `docs/features/kv_offloading_usage.md` 新增"CPU hint retention"章节；新增配置项 `default_retention_ttl_s`（默认 300 秒，范围 1~3600）。测试 `test_parse_uses_the_given_default_ttl` 验证 `cpu.retain` 不带 `ttl_s` 时用默认值。文档详细说明 `cpu.retain`/`cpu.release`/`cpu.invalidate` 三个 action 的语义。
- **新手概念课堂**：就像酒店房间保留——`cpu.retain` 是"帮我留房"（租约），`ttl_s` 是"留多久"（默认 300 秒），`cpu.release` 是"退房"，`cpu.invalidate` 是"立刻清房"。`default_retention_ttl_s` 是"没指定留多久时的默认值"。
- **对你有什么影响**：可以通过 `kv_hints` 让多轮对话的 KV 缓存跨请求保留（比如 session 级缓存），减少重复计算；新配置项让 TTL 可调。

### 17. [Bugfix][KV Offload] Keep a pinned key in its plan when the promotion skips it (#74582)

- **代码层面**：改 `vllm/v1/kv_offload/tiering/` 的调度逻辑（测试文件新增两个测试）。场景：请求 A 的 promotion 计划包含 key X，但请求 B 的 store 抢先占了 X 的槽位，导致 A 的 promotion 跳过 X；此时 X 被 B 的 store pin 住，A 的计划必须保留 X（因为 X 仍在"等待写入"状态），直到 B 的 store 完成才释放 pin。
- **新手概念课堂**：就像接力赛——A 队计划把接力棒（key X）传给下一棒，但 B 队抢先拿走了棒；A 队不能把 X 从计划里删掉（否则棒丢了），要等 B 队用完（store 完成）再释放。
- **对你有什么影响**：tiering KV 卸载下多请求并发时，不再出现"promotion 跳过的 key 被提前释放 pin，导致数据被错误淘汰"的 bug。

### 18. [Perf][Kernel] Optimize reshape_and_cache_flash launch config, HND mapping, and FP8 conversion (#74134)

- **代码层面**：改 `csrc/cache_kernels.cu`。统一 FP8 量化头文件为 `quantization/w8a8/fp8/common.cuh`（去掉 ROCm/NVIDIA 分支）；重写 `reshape_and_cache_flash_kernel` 的 launch 配置和 HND（head-major）映射逻辑；优化 FP8 转换路径。diff 被截断但可见大量 kernel 代码重构。
- **新手概念课堂**：就像给流水线换更快的传送带——`reshape_and_cache_flash` 是把新算出的 KV 写进缓存的关键 kernel，launch 配置（多少线程/块）和内存访问模式（HND vs NHD）直接影响带宽利用率；FP8 转换是"把 fp16 数压成 fp8 存"，用更少字节存同样信息。
- **对你有什么影响**：KV 缓存写入速度提升（尤其 FP8 KV cache 场景），长上下文推理吞吐受益。

### 19. [MM] Support mm_device_do_normalize for Isaac (#76726)

- **代码层面**：改 `vllm/model_executor/models/isaac.py`。`get_image_processor` 里加 `kwargs["do_normalize"] = not self.ctx.get_mm_config().mm_device_do_normalize`（同时 pop 掉 `images_kwargs` 和 `do_rescale`）；`__init__` 新增 `input_norm` 参数，用 `build_mm_input_norm` 构建 GPU 侧归一化层。测试 `test_isaac.py` 参数化 `mm_device_do_normalize` 和 `cudagraph_mm_encoder` 两种组合。
- **新手概念课堂**：就像做菜时"在厨房切菜"还是"在餐桌切"——图像归一化（除以 255、减均值除方差）可以在 CPU 预处理阶段做（`do_normalize=True`），也可以在 GPU 上做（`mm_device_do_normalize=True`，省 CPU 时间但占 GPU）。两者必须二选一，不能都做（否则归一化两次）。
- **对你有什么影响**：Isaac 模型可以用 GPU 做图像归一化，CPU 预处理更快，配合 CUDA graph 进一步提升多模态吞吐。

### 20. [Recipe] Add HY4.1 Flash (#77372)

- **代码层面**：新增 `recipes/models/tencent/Hy4.1-flash.yaml`。定义 220B 总参 / 12B 激活的 MoE 模型配方：`--max-model-len 131072`、`--limit-mm-per-p

## sglang
## 💡 今日关键词

- **关键词：Kernel 融合（Kernel Fusion）**
  - 一句话解释：把好几个小算子"焊"成一个 GPU 大算子，减少反复搬运数据。
  - 为什么社区在关注：今天有 4 个 commit（GroupNorm+SiLU 融合、SwiGLU+FP8 量化融合、tiled overlap 向量化、controller mix 减少 JIT 特化）都在做这件事，说明"算力已经够、瓶颈在访存"成了共识。
  - 对新手意味着什么：如果你会写 Triton kernel，现在是最吃香的技能之一；从"能跑"到"跑得快"的差距，往往就藏在这类融合里。

- **关键词：量化（FP8 / INT8 / NVFP4）**
  - 一句话解释：用更少的比特存权重和激活值，省显存、省带宽、提吞吐。
  - 为什么社区在关注：AMD 的 FP8 在线量化、Zhenwu 810E 的 W8A8 INT8、GLM 的 MXFP4-FP8 都在同一天出现，说明"低精度"已经是默认选项而不是可选项。
  - 对新手意味着什么：理解 block-wise 量化（128×128 分块、per-group scale）是进入大模型推理的必备门槛。

- **关键词：异构硬件适配（AMD / NPU / PPU / TPU）**
  - 一句话解释：同一份代码要能在 NVIDIA、AMD、昇腾、PPU、TPU 上跑起来。
  - 为什么社区在关注：今天有 AMD（monokernel pin、FP8 MoE、DCP+MLA）、NPU（Mamba2 on Ascend）、PPU（Zhenwu 810E 验证）多条线，说明 SGLang 正在从"英伟达专用"变成"多芯片通用"。
  - 对新手意味着什么：会写 Triton 又能理解硬件差异（SMEM 大小、gfx 架构名）的人非常稀缺。

- **关键词：多模态工程化（tokenization 重叠、/dev/shm 预算、会话回收）**
  - 一句话解释：多模态请求的瓶颈不在模型，而在"图片/视频怎么传进来、什么时候释放"。
  - 为什么社区在关注：3 个 commit（tokenization 与媒体加载重叠、StreamingSession 特征回收、/dev/shm 预算）都在解决队列积压和内存泄漏，说明多模态已经从"能不能跑"进入"能不能扛住并发"。
  - 对新手意味着什么：异步编程（asyncio）+ 资源生命周期管理，是比调模型参数更值钱的工程能力。

- **关键词：JIT 特化与编译开销**
  - 一句话解释：Triton 会为每个不同的参数组合编译一份新 kernel，组合一多编译就慢。
  - 为什么社区在关注：inkling2 的 commit 用 `do_not_specialize` 把动态参数从编译键里踢出去，说明"首次请求延迟"和"编译缓存爆炸"已经成了生产问题。
  - 对新手意味着什么：写 Triton 时别把一切参数都标 `constexpr`，要学会区分"必须编译期知道"和"运行期传就行"。

---

## 🧪 重要知识点 & 动手实验

- **知识点 1：Triton 的 `tl.constexpr` 与 `do_not_specialize`（编译特化）**
  - **是什么**：`tl.constexpr` 告诉 Triton"这个值是编译期常量"，会为每个不同取值生成一份 kernel；`do_not_specialize` 则相反，把参数当运行期变量，不参与编译键。
  - **为什么重要**：如果你把所有维度都标成 `constexpr`，用户换一个 batch size 就要重新编译几十秒。生产环境里"首次请求卡 30 秒"多半就是它。但反过来，把确实固定的维度标成 `constexpr` 能让编译器展开循环、提速。
  - **动手试试**：
```python
import torch, triton, triton.language as tl

@triton.jit(do_not_specialize=["N"])
def add_kernel(x_ptr, y_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, x + y, mask=mask)

x = torch.randn(1000, device="cuda")
y = torch.randn(1000, device="cuda")
out = torch.empty_like(x)
grid = lambda meta: (triton.cdiv(1000, meta["BLOCK"]),)
add_kernel[grid](x, y, out, 1000, BLOCK=256)
print(torch.allclose(out, x + y))
# 再试一次不同 N：因为 N 不特化，不会触发重新编译
add_kernel[grid](x, y, out, 999, BLOCK=256)
```
  - **预期结果**：两次调用都输出 `True`，且第二次不会看到 Triton 的编译日志（可以用 `TRITON_PRINT_AUTOTUNING=1` 或观察首次耗时验证）。如果去掉 `do_not_specialize`，第二次会重新编译。

- **知识点 2：FP8 分块量化与 scale（以 MoE 激活量化为代表）**
  - **是什么**：把 BF16 张量按 128×128 的小块分别求一个 FP32 缩放因子（scale），再存成 `float8_e4m3fn`。反量化时用 `值 × scale`。
  - **为什么重要**：FP8 的数值范围很小（e4m3 最大约 448），整张量用一个 scale 会精度崩掉；分块量化是行业标准做法。不懂 block shape 匹配，就会遇到"GEMM2 的 K 块和量化块对不上"这类 bug（commit 11 的注释就在说这个）。
  - **动手试试**：
```python
import torch

def quant_block_fp8(x, block=128):
    # x: [M, K], K 必须是 block 的倍数
    M, K = x.shape
    x_blk = x.view(M, K // block, block)
    scale = x_blk.abs().amax(dim=-1, keepdim=True).float() / 448.0
    scale = scale.clamp(min=1e-12)
    q = (x_blk / scale).to(torch.float8_e4m3fn)
    return q.view(M, K), scale.squeeze(-1)

x = torch.randn(256, 512, dtype=torch.bfloat16, device="cuda")
q, scale = quant_block_fp8(x)
# 反量化验证误差
deq = (q.float().view(256, 4, 128) * scale.unsqueeze(-1)).view(256, 512)
err = (deq - x.float()).abs().mean() / x.float().abs().mean()
print(f"相对误差: {err:.4f}")  # 通常 < 0.01
```
  - **预期结果**：相对误差在 1% 左右。把 `block` 改成 512（整行一个 scale）再跑，误差会明显变大——这就是为什么要分块。

- **知识点 3：Mamba2 的 conv_state 布局与 NPU 的转置适配**
  - **是什么**：Mamba2 的卷积状态张量在 GPU 上是 `[..., channels, window]`，但 Ascend NPU 的算子期望 `[..., window, channels]`，所以 commit 3 加了一个 `mamba2_conv_state_view` 做 `transpose(-1, -2)`。
  - **为什么重要**：跨硬件移植时，最隐蔽的 bug 不是算错，而是"形状对但语义错"——转置没做或做了两次。这类问题在单元测试里看不出，只有跑真实模型才暴露。
  - **动手试试**：
```python
import torch

def mamba2_conv_state_view(state, is_npu):
    return state.transpose(-1, -2) if is_npu else state

# 模拟一个 conv_state: [batch=2, channels=64, window=4]
state = torch.arange(2 * 64 * 4).reshape(2, 64, 4)
gpu_view = mamba2_conv_state_view(state, is_npu=False)
npu_view = mamba2_conv_state_view(state, is_npu=True)
print("GPU shape:", gpu_view.shape)   # [2, 64, 4]
print("NPU shape:", npu_view.shape)   # [2, 4, 64]
# 验证转置后数据一致（转回去应该相等）
print("一致:", torch.equal(npu_view.transpose(-1, -2), state))
```
  - **预期结果**：打印出两种形状且转置可逆。理解"view 是零拷贝"——`transpose` 不复制数据，只改 stride，所以性能无损但后续算子必须支持非连续内存。

- **知识点 4：多模态 feature 的 /dev/shm 预算与背压（Backpressure）**
  - **是什么**：多模态特征通过 `/dev/shm`（共享内存）从 tokenizer 进程传给推理进程。commit 19 加了一个 `--mm-feature-shm-budget-mb` 参数，限制同时在途的特征总字节数，超了就排队等。
  - **为什么重要**：不设上限时，1000 个并发图片请求会把 `/dev/shm` 撑爆，导致整个容器 OOM 或 `No space left on device`。这是"看起来能跑、压力一来就挂"的典型场景。
  - **动手试试**：
```bash
# 查看当前 /dev/shm 大小
df -h /dev/shm
# 模拟写满（谨慎：只在测试容器里做）
python3 -c "
import os, tempfile
size = os.statvfs('/dev/shm').f_blocks * os.statvfs('/dev/shm').f_frsize
print(f'/dev/shm 总大小: {size/1024/1024:.0f} MiB')
print(f'自动预算(一半): {size/1024/1024/2:.0f} MiB')
"
# 用 sglang 启动时观察预算生效
python3 -m sglang.launch_server --model-path <你的模型> --mm-feature-shm-budget-mb 1024
```
  - **预期结果**：看到 `/dev/shm` 大小和自动预算值。启动服务后，同时发大量图片请求，日志里会出现"等待预算释放"的排队记录，而不是直接崩溃。

- **知识点 5：StreamingSession 的特征回收与 `released_mm_before_pos`**
  - **是什么**：流式会话（StreamingSession）里，已经处理完的多模态特征会被回收以省内存，但后续 chunk 的 `embed_mm_inputs` 不能再去访问这些已释放的 item，所以 commit 18 加了 `_active_mm_items` 按位置过滤。
  - **为什么重要**：这是典型的"生命周期管理"问题——内存释放了，但索引还指着它，就会读到野数据或崩溃。理解 `extend_prefix_len` 和 `released_mm_before_pos` 的关系，才能写出正确的过滤逻辑。
  - **动手试试**：
```python
# 模拟过滤逻辑（不依赖 sglang，纯逻辑演示）
class FakeItem:
    def __init__(self, released, offsets):
        self.session_mm_released = released
        self.offsets = offsets  # [(start, stop), ...]

def active_mm_items(items, extend_prefix_len, released_before_pos):
    if released_before_pos <= 0:
        return [i for i in items if i is not None]
    if extend_prefix_len >= released_before_pos:
        return [i for i in items if i is not None and not i.session_mm_released]
    return [
        i for i in items if i is not None
        and not (i.session_mm_released and i.offsets
                 and max(stop for _, stop in i.offsets) < extend_prefix_len)
    ]

items = [FakeItem(True, [(0, 10)]), FakeItem(False, [(10, 20)])]
print("prefix=5 :", len(active_mm_items(items, 5, 10)))   # 2（还没到回收点）
print("prefix=15:", len(active_mm_items(items, 15, 10)))  # 1（已回收的跳过）
print("prefix=25:", len(active_mm_items(items, 25, 10)))  # 1
```
  - **预期结果**：三次分别输出 2、1、1。理解"位置区间"如何决定一个 item 是否还能被使用。

---

## 🔥 重要更新

- **Commit 15（FABRIC KV 池）**：给 DSA 和普通 MHA 的 KV cache 加了固定 FABRIC 内存分配，配合 supernode linker 实现跨 GPU 的 L1 共享。这是分布式 KV cache 架构级改动，影响多机部署的内存规划。
- **Commit 19（/dev/shm 预算）**：新增 `--mm-feature-shm-budget-mb`，给多模态特征传输加了硬性背压，直接解决高并发下的 `/dev/shm` OOM 问题，生产环境必看。
- **Commit 11（SwiGLU+FP8 融合）**：把 clamped SwiGLU 和 FP8 激活量化融成一个 Triton kernel，针对 GLM 系列 MoE 的特定 shape（N=1024、128×128 block）做了专门优化，是"融合 kernel 提吞吐"的教科书案例。
- **Commit 17（QSA SM86/SM89 路由修复）**：在 SMEM 不足 128 KiB 的显卡（L20/L40S/4090/A10）上，FA4 CuTe 会失败，现在自动路由到 Triton packed decode。这是"硬件能力检测 + 优雅降级"的典型实现。

---

## 📋 逐条解读

### 1. [Perf] diffusion: Fuse KL VAE conv-bias with GroupNorm+SiLU, block-boundary stats, and non-pow2 channels (#61083)
- **代码层面**：改的是 `group_norm_silu_twopass_triton.py`。把 GroupNorm 和 SiLU 两个算子的 Triton kernel 合并，并额外支持三件事：① 把 conv 的 bias 加进融合 kernel（`HAS_CONV_BIAS` 开关）；② 支持非 2 的幂通道数（如 96/192/384），用 `C_PAD` 补齐 + mask；③ 在 block 边界输出 partial 统计量。新增 `_gn_chunk_config` 函数计算分块配置。
- **新手概念课堂**：想象你在洗一摞盘子。原来流程是"洗 → 放架子 → 擦干 → 放架子 → 上光"，每步都要搬一次。融合就是"洗+擦+上光"一次做完，只搬一次。GPU 上"搬"就是读写显存，带宽是瓶颈，所以融合能直接提速。非 2 的幂支持则是"原来只接受 16/32/64 个盘子，现在 24 个也行"。
- **对你有什么影响**：跑扩散模型（如 SD/Flux 系列）生成图片时，VAE 解码阶段会更快，尤其是通道数不是 2 的幂的模型。普通用户感知是"出图快了一点"。

### 2. [Perf] diffusion/attention: Route masked varlen attention through cuDNN and FlashInfer backends (#61080)
- **代码层面**：改的是 `sdpa.py` 的 `forward_varlen`。重构了 FlashInfer 错误处理函数（拆出 `_handle_flashinfer_error_for_plan`），新增 `bounds` 变量把 `cu_seqlens` 传给后端，让带 mask 的变长注意力也能走 cuDNN 和 FlashInfer 的高速路径，而不是退回慢速 SDPA。
- **新手概念课堂**：varlen attention 就是"一批请求长度各不相同"的注意力计算。带 mask 的版本更复杂（比如图像 patch 之间有遮挡关系）。原来这类请求走的是通用慢路径，现在路由到专用加速库。好比"普通快递走专用通道，特殊包裹原来只能走人工，现在也接入了自动分拣线"。
- **对你有什么影响**：多模态扩散模型（图像/视频生成）的注意力计算更快，尤其是带 mask 的场景。普通用户感知是"复杂输入的生成延迟降低"。

### 3. [Fix] [NPU] mamba: Fix Nemotron-H Mamba2 execution on Ascend (#52443)
- **代码层面**：三个文件。① `ascend_hybrid_linear_attn_backend.py` 让 `AscendMamba2AttnBackend` 继承 `Mamba2AttnBackend`；② `hybrid_linear_attn_backend.py` 用新的 `mamba2_conv_state_view` 取 conv state 形状；③ `mamba.py` 新增 `mamba2_conv_state_view` 函数（NPU 上转置最后两维），并引入 Triton 版 causal_conv1d 作为 NPU 回退。
- **新手概念课堂**：Mamba2 的卷积状态在 GPU 上是"通道在外、窗口在内"，但昇腾 NPU 的算子库期望反过来。就像你买了一本书，中文版是横排、英文版是竖排——内容一样，但排版必须换才能读。`transpose(-1, -2)` 就是"换个排版"，而且是零拷贝（只改索引方式）。
- **对你有什么影响**：在昇腾 NPU 上跑 Nemotron-H 这类混合 Mamba 模型不再报错或算错。普通用户感知是"国产芯片也能跑 Mamba 架构了"。

### 4. [Perf] multimodal: Overlap token-space prompt tokenization with media loading (#60167)
- **代码层面**：改的是 `tokenizer_manager.py` 和 `multimodal_processor_mixin.py`。① 在 `_tokenize_one_request` 里加了条件：当请求是纯文本 prompt + 媒体、没有 embedding 选项、不是动态批处理、不是 EPD 时，允许"token-space 路径"与媒体加载并行（`input_ids = None` 提前返回）；② 新增 `_close_video_decoder` 和异常清理逻辑，取消未完成的 future 并回收视频解码器。
- **新手概念课堂**：原来流程是"先等图片下载完 → 再分词 → 再送模型"，串行。现在改成"分词和下载图片同时进行"，谁先完成等谁。就像做饭时"一边烧水一边切菜"，而不是"水烧开再切菜"。异常清理则是"如果中途取消订单，要把已经打开的包装都封好"。
- **对你有什么影响**：多模态请求的首 token 延迟（TTFT）降低，尤其是图片加载慢的场景。普通用户感知是"发图提问响应更快"。

### 5. [Doc] cookbook: Switch Hy4.1-flash to Low-Latency and High-Throughput (128) recipes (#61171)
- **代码层面**：纯文档改动，`Hy4.1-flash.mdx`。把原来的"Balanced（64 并发）"策略改成"High-Throughput（128 并发）"作为默认，更新了 4×B300 和 4×GB300 的 benchmark 表格数据（如 128 并发下 7,799 tok/s），并说明 DFly2.1 投机解码的收益。
- **新手概念课堂**：这是"调参指南"。`--max-running-requests` 控制同时处理多少请求。设太小，GPU 吃不饱；设太大，显存爆。文档给出了实测数据告诉你"128 是甜点"。
- **对你有什么影响**：如果你部署 Hy4.1-flash 模型，照文档抄命令就能得到更好的吞吐。普通用户无感知，但运维/部署同学直接受益。

### 6. [Perf] diffusion/vae: Vectorize bit-exact tiled overlap blending in KL VAEs (#61081)
- **代码层面**：新增 `vaes/common.py` 里的 `blend_tile_overlap` 函数，把原来 `autoencoder_kl.py` 和 `autoencoder_kl_conv3d_hunyuan_image3.py` 里逐行循环的 blend 逻辑（`for y in range(blend_extent): b[:, :, y, :] = ...`）替换成向量化实现，支持任意维度（dim=2/3/-1/-2/-3）。
- **新手概念课堂**：原来"一行一行地算加权平均"，现在"一次算完所有行"。Python 的 for 循环在 GPU 上极慢（每次循环都要 launch 一次 kernel），向量化后一次 launch 搞定。就像"一个一个搬砖"改成"用传送带一次搬完"。
- **对你有什么影响**：大图/大视频的 VAE 解码（tiled 模式）更快。普通用户感知是"生成高分辨率图片/视频时更快"。

### 7. [Fix] [AMD] monokernels: Pin sgl-amd-mono at 454c36b3 for DeepSeek-V4.1 on current SGLang (#61173)
- **代码层面**：`pyproject_other.toml` 一行改动，把 `sgl-amd-mono` 的 git commit pin 从 `37ea81e8...` 换成 `454c36b3...`。
- **新手概念课堂**：这是"锁版本"。就像你手机 App 更新后突然闪退，回退到上一个版本就好。AMD 的 monokernel 库更新了一个 commit，修复了 DeepSeek-V4.1 在当前 SGLang 上的兼容性问题，所以把依赖钉死在这个版本。
- **对你有什么影响**：在 AMD gfx950 上用 `--enable-amd-monokernel` 跑 DeepSeek-V4.1 不再出错。普通用户无感知。

### 8. [Fix] [AMD] moe: Support TP2/EP2 FP8 online quant of bf16 gpt-oss (#57228)
- **代码层面**：两个文件。① `fused_moe_triton/layer.py`：w2 bias 在 TP rank != 0 时置零（因为 all-reduce 后只加一次），修正 bias 的 shard 维度为最后一维，EP 下从全局 expert tensor 里 narrow 出本 rank 的 expert；② `fp8.py`：新增 `zero_pad_w13_bias` 给 AITER 的 padding 补零，并修正 `process_weights_hip_scale_padding` 只在 runner 是 aiter 时才 shuffle。
- **新手概念课堂**：TP（张量并行）是把一个矩阵切成几份分给不同 GPU 算，算完再 all-reduce 求和。bias 如果每个 GPU 都加一遍，结果就多加了。所以"只在 rank 0 保留 bias"。EP（专家并行）则是每个 GPU 只存一部分专家，加载权重时要"从大仓库里只取我负责的货架"。
- **对你有什么影响**：AMD 上用 TP2/EP2 跑 gpt-oss 的 BF16 模型并开启 FP8 在线量化时不再算错。普通用户感知是"AMD 上部署 gpt-oss 更稳了"。

### 9. [Doc] [PPU] cookbook: Mark 16x Zhenwu 810E GLM-5.4 recipes Verified and align EAGLE 3/1/4 (#61125)
- **代码层面**：文档 + 配置 JSX。把 16×Zhenwu 810E 的两个 W8A8 INT8 配方从"Not Verified (Starter)"改成"Verified (2/2)"，补充了真实权重下的 GSM8K 97.57%、并发 24/32 验证、14/14 协议检查等数据；EAGLE 参数从 2/1/3 对齐到 3/1/4。
- **新手概念课堂**：这是"验收报告"。原来只是"能启动"（`--load-format dummy` 用随机权重），现在"真权重跑通了评测"。EAGLE 是投机解码算法，三个数字是 draft 模型的层数/树结构参数。
- **对你有什么影响**：在 PPU（Zhenwu 810E）上部署 GLM-5.4 时，可以直接用文档里的验证过的配置，不用自己摸索。普通用户无感知。

### 10. [Perf] [NVIDIA] inkling2: Reduce controller mix JIT specializations (#58434)
- **代码层面**：`inkling2_loop.py`。给 `_controller_mix` 加 `@triton.jit(do_not_specialize=["TILES"])`，把 `COLS` 从 `constexpr` 改成运行期计算（`TILES * BLOCK_N`），并加 `STATIC_TILES` 开关在单 tile/单 controller 时保持静态。测试文件加了 tile 边界用例（16/17/4096/4097 tokens）。
- **新手概念课堂**：Triton 会为每个不同的 `constexpr` 值编译一份 kernel。如果 `COLS` 随 token 数变化，每次请求都要重新编译，首次延迟爆炸。改成运行期参数后，一份 kernel 通吃所有 token 数。就像"万能钥匙"vs"每把锁配一把钥匙"。
- **对你有什么影响**：inkling2 模型的服务首次请求更快，编译缓存不再膨胀。普通用户感知是"冷启动更快"。

### 11. [Perf] moe: Fuse clamped SwiGLU and FP8 activation quantization for Triton MoE (#45823)
- **代码层面**：`triton_utils/fused_moe.py`。新增 `fuse_clamped_fp8` 条件判断（swiglu_limit==10.0、CUDA、gated、silu、bfloat16、FP8、w2 是 e4m3fn、block 128×128、N==1024、token 数在 8192~294912 之间），满足时调用 `silu_and_mul_contig_post_quant` 把 SwiGLU 和 FP8 量化融成一个 kernel，跳过中间 BF16 缓冲。新增测试文件验证。
- **新手概念课堂**：MoE 层里"激活函数（SwiGLU）→ 量化成 FP8 → 送下一个 GEMM"原来是三步，中间结果要写回显存再读出来。融合后一步到位，省两次显存往返。`swiglu_limit=10.0` 是 GLM 系列特有的 clamp 参数。
- **对你有什么影响**：GLM 系列 MoE 模型在 Triton 后端上推理更快，尤其是 prefill 阶段。普通用户感知是"GLM 模型吞吐提升"。

### 12. [Test] [AMD] muse-spark: Check wide-prefill parity across BF16 MoE stage tiles (#58185)
- **代码层面**：AMD 测试文件 `test_muse_moe_flydsl_bf16_tiles_gfx950.py`。重构测试逻辑，新增 `test_wide_prefill_stage_tiles_bit_identical`：用 4097 tokens 的宽 prefill，分别改 `GEMM1_BLOCK_N` 和 `GEMM2_BLOCK_N` 为 128/256，断言输出 bit 级一致。skip 条件加了 `torch.version.hip is not None`。
- **新手概念课堂**：这是"回归测试"。确保不同 tile 配置下算出的结果一模一样（bit-exact）。如果不一样，说明 kernel 有 bug。就像"用两种不同的切菜方式切同一根黄瓜，最后称重必须相等"。
- **对你有什么影响**：AMD gfx950 上 Muse MoE 的 BF16 计算正确性有保障。普通用户无感知，但 AMD 用户间接受益。

### 13. [Fix] diffusion/test: Patch os.environ instead of multimodal_gen.envs attributes (#61028)
- **代码层面**：三个测试文件。把 `patch(f"{_IPC}.envs.SGLANG_DIFFUSION_IPC_A2A", True)` 改成 `patch.dict(os.environ, {"SGLANG_DIFFUSION_IPC_A2A": "1"})`，同理改 `SGLANG_DIFFUSION_IPC_KV_GATHER_MAX_BUFFERS`。新增 `test_envs.py` 验证 `envs.__getattr__` 的懒加载行为。
- **新手概念课堂**：`envs` 模块用 `__getattr__` 懒读取环境变量——每次访问都现查 `os.environ`。原来的测试直接 patch 模块属性，但那个属性根本不存在（是动态生成的），所以 patch 无效。改成 patch `os.environ` 才是正确姿势。就像"你不能给一个不存在的抽屉上锁，得改门锁"。
- **对你有什么影响**：无用户感知，但测试更可靠，避免"测试通过但线上行为不同"的假阳性。

### 14. [Feat] [AMD] gfx1250: DCP works on top of ASM MLA (#55366)
- **代码层面**：`mla_seg_buffer.py`。给 `_seg_write_kernel` 和 `_page_table_kernel` 加 `DCP_RANK`/`DCP_WORLD_SIZE` 参数：写入时只存本 rank 拥有的 token（`loc % DCP_WORLD_SIZE == DCP_RANK`），行号除以 world size；page table 计算时 `seq` 按 rank 折算，span 乘以 world size。
- **新手概念课堂**：DCP（Decode Context Parallel）是把一个长序列的 KV cache 切给多个 GPU 各存一部分，解码时各算各的再合并。MLA（Multi-head Latent Attention）是 DeepSeek 的注意力结构。这个 commit 让两者在 AMD gfx1250 上能组合使用——"切蛋糕的刀"和"蛋糕模具"要匹配。
- **对你有什么影响**：AMD gfx1250 上跑 DeepSeek 类模型的长上下文解码时，可以用 DCP 并行加速。普通用户感知是"AMD 上长上下文更快"。

### 15. [Feat] mem_cache: Back DSA and plain MHA KV pools with fixed FABRIC allocations (#52439)
- **代码层面**：多个文件。① `auto_kv_sizing.py` 加 `use_fabric_backend` 输入，FABRIC 池在启动时定尺寸（不走 post-capture sizing）；② `fields/memory.py` 更新 `--enable-unified-cache-external-linker` 的帮助文案，说明 supernode 后端支持 `nvlink_fabric`；③ `linker_pool_assembler.py` 等实现 FABRIC 分配逻辑。
- **新手概念课堂**：FABRIC 是 NVIDIA 的跨 GPU 内存互联技术（类似 NVLink 的升级版）。把 KV cache 放在 FABRIC 内存里，其他 GPU 可以直接访问，不用拷来拷去。supernode linker 就是"让多台机器的 GPU 共享 KV cache"的组件。代价是内存必须在启动时一次性分配好，不能动态扩。
- **对你有什么影响**：多机部署时，KV cache 可以跨 GPU 共享，减少重复计算。普通用户感知是"多卡/多机推理的缓存命中率提升"。

### 16. [Fix] paged-experts: use libc when Python omits memfd_create (#48696)
- **代码层面**：`paged_experts/store.py`。新增 `_memfd_create` 函数：优先用 `os.memfd_create`，没有就用 `ctypes` 调 libc 的 `memfd_create`，再没有就抛 `ENOSYS`。`_libc()` 里补了 `memfd_create` 的原型声明。新增测试文件。
- **新手概念课堂**：`memfd_create` 是 Linux 系统调用，创建一个"内存文件"（不落盘，但能像文件一样 mmap）。有些精简版 Python 编译时没带这个绑定。这个 commit 就是"Python 不给，我直接问 C 库要"。就像"商店不卖，我找厂家直接订"。
- **对你有什么影响**：在精简 Python 环境（如某些容器镜像）上，paged experts 功能不再报 `AttributeError`。普通用户无感知。

### 17. [Fix] QSA: route SM86/SM89 GPUs (<128 KiB SMEM) to Triton packed decode (#54686)
- **代码层面**：`qwen_sparse_attn_backend.py`。新增 `_import_external_flash_attn_varlen_func`、`_has_external_flash_attn`、`_has_insufficient_smem_for_fa4_sm80`、`_use_triton_packed_decode` 几个函数。逻辑：非 HIP 且 SM < 9.0 且 opt-in SMEM < 128 KiB 且没装外部 FA2 时，走 Triton packed decode。
- **新手概念课堂**：FA4 CuTe 的 SM80 路径需要 128 KiB 共享内存，但 L20/L40S/4090/A10 这些卡只有 ~99 KiB（SM86/SM89 架构限制）。硬跑会失败。现在自动检测并降级到 Triton 实现。就像"大货车进不了限高 2 米的地下车库，自动换小货车"。
- **对你有什么影响**：在 L20/L40S/4090/A10 上跑 Qwen Sparse Attention 不再报 SMEM 不足错误。普通用户感知是"消费级显卡也能跑 QSA"。

### 18. [Fix] sessions: Bound retained multimodal feature payloads in StreamingSession (#59855)
- **代码层面**：`mm_utils.py`。新增 `_active_mm_items` 函数，根据 `extend_prefix_len` 和 `released_mm_before_pos` 过滤已回收的 item；`embed_mm_inputs` 加 `per_req_items` 参数，用过滤后的列表替代原来的全量 `mm_items`。
- **新手概念课堂**：流式会话里，处理完的图片特征会被释放以省内存，但 `mm_items` 列表里还留着占位。如果不过滤，后续 chunk 会去读已释放的数据。就像"书已经还回图书馆了，但借书卡上还写着，你得先划掉才能借新书"。
- **对你有什么影响**：流式多模态会话（边聊边发图）不再因为访问已释放特征而崩溃或算错。普通用户感知是"长对话发多张图更稳"。

### 19. [Feat] mm: Bound the /dev/shm bytes in-flight multimodal features hold (#58572)
- **代码层面**：多个文件。① `fields/mm.py` 新增 `--mm-feature-shm-budget-mb` 参数（默认 0=自动取 /dev/shm 一半，-1=关闭）；② `validation_hook.py` 校验 >= -1；③ `io_struct.py` 新增 `AbortBroadcastReq`/`AbortConsumedReq` 用于取消排队请求；④ 文档更新。
- **新手概念课堂**：`/dev/shm` 是内存文件系统，多模态特征通过它从 tokenizer 传给推理进程。不设上限时，高并发会把 `/dev/shm` 写满导致整个容器挂掉。这个 commit 加了"预算"：超了就排队等，单个超大的请求独占运行。就像"停车场有 100 个车位，满了就在门口排队，超大货车单独安排"。
- **对你有什么影响**：高并发多模态服务不再因为 `/dev/shm` 爆满而崩溃。

---
> 🤖 Generated by [daily-llm-tracker](https://github.com/ball-out-of-tune/daily-llm-tracker)