# 🚀 vLLM & SGLang 每日更新 — 2026-12-21

> 自动生成于 2026-12-21 07:50 UTC | AI 解读: ✅ 含代码解读

## vllm
## 💡 今日关键词

- **关键词：Rust 前端与统一解析器（Unified Parser）**
  - 一句话解释：vLLM 正在把"对话模板解析、工具调用解析、推理内容解析"这些前端逻辑从 Python 迁移到 Rust，并用一个统一的 parser 注册表管理。
  - 为什么社区在关注：多个 commits（#76077、#75217）都在改 `rust/src/chat/`，说明 vLLM 正在推进 Rust 化前端，追求更快的请求解析和更一致的行为。
  - 对新手意味着什么：如果你在学 Rust 或想参与 LLM 推理框架，前端解析器是一个非常友好的切入点——逻辑不涉及 GPU，但直接影响用户体验。

- **关键词：Prefill Context Parallel（PCP）**
  - 一句话解释：把一次长 prompt 的 prefill 计算按序列维度切分到多张卡上并行处理，加速长上下文推理。
  - 为什么社区在关注：两个 bugfix（#75453、#75419）都在修 PCP 相关的 block table 尺寸和 dummy batch 的 positions，说明 PCP 正在从实验走向稳定。
  - 对新手意味着什么：长上下文是当前 LLM 的核心战场，理解并行策略（TP/PP/DP/PCP）是分布式推理的必修课。

- **关键词：量化内核适配（W4A16 / MXFP4）**
  - 一句话解释：把模型权重压到 4-bit 甚至更低，同时保持精度，需要专门的 GPU kernel 来加速。
  - 为什么社区在关注：XPU 新增 Torch 后端 W4A16 kernel（#75111），ROCm 优化 MXFP4 MoE tile（#73645），说明量化内核正在向多硬件平台扩散。
  - 对新手意味着什么：量化是降低推理成本的最直接手段，学会写/调 Triton kernel 在这个方向非常吃香。

- **关键词：显存优化与编译策略**
  - 一句话解释：通过替换算子实现（如用 `F.rms_norm`）、调整编译策略来减少峰值显存。
  - 为什么社区在关注：#76099 用一行改动省了 3.7 GiB 显存，#74909 弃用 `compile_mm_encoder`，说明社区在重新审视"编译 vs 手写融合算子"的取舍。
  - 对新手意味着什么：性能优化不总是写新 kernel，有时是"用对 API"，这是最容易上手的优化技能。

- **关键词：多模态与安全防护**
  - 一句话解释：多模态输入（图片/视频/embedding）的加载和校验，防止恶意 payload 导致内存爆炸。
  - 为什么社区在关注：#75185 强制 `VLLM_MAX_EMBED_DECODE_BYTES`，说明多模态服务的安全边界正在收紧。
  - 对新手意味着什么：做多模态服务部署时，安全校验是容易被忽视但会出大事的环节。

---

## 🧪 重要知识点 & 动手实验

### 知识点 1：MetaTensorMode —— 用"占位符"省掉一次显存分配

- **是什么**：PyTorch 的 `meta` 设备是一个"只记录形状、不分配真实内存"的虚拟设备。`MetaTensorMode` 会拦截 `torch.empty`、`torch.zeros` 等工厂函数，让它们返回 meta tensor。
- **为什么重要**：加载大模型时，如果先分配真实权重再覆盖加载，会白白占用一份显存。用 meta tensor 构造模型骨架，再让 loader 直接往真实设备写权重，可以省掉一整份峰值显存。不懂这个，加载 70B 模型时可能 OOM。
- **动手试试**：

```python
import torch

# 普通方式：分配真实内存
w = torch.empty(1024, 1024)
print("普通 tensor device:", w.device, "is_meta:", w.is_meta)

# meta 方式：只记录形状
w_meta = torch.empty(1024, 1024, device="meta")
print("meta tensor device:", w_meta.device, "is_meta:", w_meta.is_meta)
print("meta tensor 形状:", w_meta.shape)
# 注意：不能对 meta tensor 做数值运算
try:
    _ = w_meta + 1
except Exception as e:
    print("对 meta tensor 运算会报错:", type(e).__name__)
```

- **预期结果**：你会看到普通 tensor 在 CPU 上，`is_meta=False`；meta tensor 的 `device` 是 `meta`，`is_meta=True`，且无法做数值运算。这解释了为什么模型构造阶段可以用 meta tensor 占位。

---

### 知识点 2：用 `F.rms_norm` 替代自定义 RMSNorm 省显存

- **是什么**：`F.rms_norm` 是 PyTorch 内置的 RMSNorm 融合算子，走的是 PyTorch 自己的 fused kernel；而自定义的 `RMSNorm` 类在 Inductor 编译下可能生成"未融合的原生 IR"，产生额外中间张量。
- **为什么重要**：一个看起来等价的算子替换，可能带来几 GiB 的峰值显存差异（commit #76099 省了 3.7 GiB）。不懂这个，你可能会以为"自己写的 norm 更可控"而白白浪费显存。
- **动手试试**：

```python
import torch
import torch.nn.functional as F

x = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
eps = 1e-6

# 方式一：手动实现 RMSNorm（会产生多个中间张量）
def manual_rms_norm(x, eps):
    rms = x.pow(2).mean(-1, keepdim=True).add(eps).sqrt()
    return x / rms

# 方式二：F.rms_norm（融合算子）
y1 = manual_rms_norm(x, eps)
y2 = F.rms_norm(x, (x.shape[-1],), eps=eps)

print("数值差异:", (y1 - y2).abs().max().item())

# 用 torch.cuda.max_memory_allocated 观察峰值显存差异
torch.cuda.reset_peak_memory_stats()
_ = manual_rms_norm(x, eps)
print("手动实现峰值显存 (MB):", torch.cuda.max_memory_allocated() / 1e6)

torch.cuda.reset_peak_memory_stats()
_ = F.rms_norm(x, (x.shape[-1],), eps=eps)
print("F.rms_norm 峰值显存 (MB):", torch.cuda.max_memory_allocated() / 1e6)
```

- **预期结果**：两者数值差异极小（浮点误差级别），但 `F.rms_norm` 的峰值显存明显更低。你会理解"用对 API 就是优化"。

---

### 知识点 3：PCP（Prefill Context Parallel）的 dummy batch 为什么需要正确的 positions

- **是什么**：在 PCP 下，一次 prefill 的序列被切分到多个 rank 上。为了 CUDA graph capture 或 profiling，需要构造"dummy batch"（假输入）。如果 dummy batch 的 `positions` 全填 0，而 `seq_lens` 却是真实长度，就会出现 `seq_lens < query_lens` 的不一致，导致 kernel 越界或结果错误。
- **为什么重要**：CUDA graph 的输入形状必须固定，所以 dummy batch 是必须的；但 dummy batch 的元数据必须和真实 batch 满足同样的不变量（如 `seq_lens >= query_lens`）。不懂这个，你会在 PCP 场景下遇到"profile 正常、真实推理崩溃"的诡异 bug。
- **动手试试**：

```python
import numpy as np

# 模拟一个 dummy prefill batch：3 个请求，总 token 数 20
# 每个请求的 query_len 分别是 6, 7, 7
query_lens = np.array([6, 7, 7])
seq_lens = query_lens.copy()  # 假设都是从位置 0 开始 prefill

# 正确的 positions：每个请求内部从 0 递增
positions = np.concatenate([np.arange(q) for q in query_lens])
print("正确的 positions:", positions.tolist())
print("positions 长度 == 总 token 数:", len(positions) == query_lens.sum())

# 错误示范：positions 全填 0
bad_positions = np.zeros_like(positions)
print("错误的 positions:", bad_positions.tolist())
# 检查不变量：seq_lens >= query_lens
print("不变量 seq_lens >= query_lens:", (seq_lens >= query_lens).all())
# 但 positions 的最大值应该 < seq_lens
print("正确 positions 最大值 < seq_lens:", positions.max() < seq_lens.max())
print("错误 positions 最大值 < seq_lens:", bad_positions.max() < seq_lens.max())
```

- **预期结果**：你会看到正确的 positions 是 `[0,1,2,3,4,5, 0,1,2,3,4,5,6, 0,1,2,3,4,5,6]`，而错误的全 0 版本虽然长度对，但语义完全错误。这解释了 commit #75419 为什么要专门修这个。

---

### 知识点 4：W4A16 量化 —— 4-bit 权重 + 16-bit 激活的计算流程

- **是什么**：W4A16 表示权重用 4-bit 存储（省 4 倍显存），激活值用 16-bit（bf16/fp16）计算。计算时需要先把 4-bit 权重反量化（dequantize）成 16-bit，再做矩阵乘。`zero_points` 决定是否用零点偏移，`group_size` 决定每多少个权重共享一个 scale。
- **为什么重要**：4-bit 量化是让 70B 模型跑在单卡上的关键。理解 dequantize 流程，你才能调试量化后的精度问题（比如为什么某些层输出爆炸）。
- **动手试试**：

```python
import torch

# 模拟一个 4-bit 权重的反量化过程
# 权重形状: (N, K)，这里用 (4, 8) 演示
# 每个 group 有 4 个权重共享一个 scale
K, N = 8, 4
group_size = 4
num_groups = K // group_size

# 原始 fp16 权重
w_fp16 = torch.randn(N, K, dtype=torch.float16)

# 量化：每个 group 取 max abs 作为 scale
w_grouped = w_fp16.view(N, num_groups, group_size)
scales = w_grouped.abs().amax(dim=-1, keepdim=True) / 7.0  # 4-bit 有符号范围 -8..7
w_q = torch.round(w_grouped / scales).clamp(-8, 7).to(torch.int8)

# 反量化
w_dequant = (w_q.float() * scales).view(N, K).to(torch.float16)
print("原始权重:\n", w_fp16)
print("反量化权重:\n", w_dequant)
print("最大误差:", (w_fp16 - w_dequant).abs().max().item())
print("显存节省: 原始", w_fp16.numel() * 2, "字节 vs 量化", w_q.numel(), "字节")
```

- **预期结果**：你会看到反量化后的权重和原始权重接近但不完全相同（有量化误差），且 int8 存储的字节数远小于 fp16。这就是 W4A16 的基本原理。

---

### 知识点 5：多模态 embedding 的安全校验 —— 为什么"只读 header"就能防 OOM

- **是什么**：`.npy` 文件格式在文件开头有一个 header，声明了数组的 shape 和 dtype。如果恶意 payload 声明 `shape=(1000000000,)`，`np.load` 会直接按这个 shape 分配内存，导致 OOM。正确做法是先读 header，检查元素数 × 元素大小是否超过 `VLLM_MAX_EMBED_DECODE_BYTES`，再决定是否加载。
- **为什么重要**：多模态服务接受用户上传的 embedding，如果不做校验，一个几 KB 的恶意文件就能打爆服务。这是生产环境的必修安全课。
- **动手试试**：

```python
import io
import numpy as np

# 构造一个"恶意" npy header：声明巨大的 shape，但实际数据很小
buffer = io.BytesIO()
np.lib.format.write_array_header_1_0(
    buffer, {"descr": "<f4", "fortran_order": False, "shape": (10**9,)}
)
malicious_payload = buffer.getvalue()
print("恶意 payload 大小 (字节):", len(malicious_payload))

# 安全做法：先读 header 检查
def safe_check_npy(payload: bytes, max_bytes: int):
    buf = io.BytesIO(payload)
    version = np.lib.format.read_magic(buf)
    shape, fortran, dtype = np.lib.format._read_array_header(buf, version)
    num_elements = int(np.prod(shape))
    total_bytes = num_elements * dtype.itemsize
    if total_bytes > max_bytes:
        raise ValueError(f"拒绝加载: 声明 {total_bytes} 字节 > 限制 {max_bytes}")
    return shape, dtype

try:
    safe_check_npy(malicious_payload, max_bytes=1024 * 1024)
except ValueError as e:
    print("安全校验拦截:", e)

# 如果不校验直接 np.load，会尝试分配 4GB 内存
# arr = np.load(io.BytesIO(malicious_payload))  # 危险！
```

- **预期结果**：你会看到恶意 payload 只有几十字节，但 header 声明的 shape 会导致 4GB 分配。安全校验在分配前就拦截了它。这就是 commit #75185 的核心思想。

---

## 🔥 重要更新

- **#76099 用 `F.rms_norm` 省 3.7 GiB 显存**：一行算子替换换来巨大显存收益，说明"用对 PyTorch 内置融合算子"是被低估的优化手段，值得所有做模型适配的人学习。
- **#74503 LoRA 模型在 `VLLM_RELOAD_MODE=auto` 下直接重载**：之前 LoRA 模型会被强制回退到 layerwise 重载，现在可以直接重载，训练后热更新权重更快。
- **#74909 弃用 `compile_mm_encoder`**：多模态编码器不再走 torch.compile，改用 eager + 融合 Triton kernel + CUDA graph，这是编译策略的一次重要转向。
- **#75185 多模态 embedding 加载强制大小限制**：安全修复，防止恶意 payload 导致 OOM，生产部署必须关注。

---

## 📋 逐条解读

### 1. [Rust Frontend] Register muse_glimmer unified parser (#76077)

- **代码层面**：在 `rust/src/chat/src/parser/unified.rs` 中新增常量 `MUSE_GLIMMER = "muse_glimmer"`，并把它注册为 `MUSE` parser 的别名（`registry.alias(names::MUSE_GLIMMER, names::MUSE)`）。同时在测试里把 Muse-Glimmer 模型的 parser 选择从 `"muse"` 改成 `"muse_glimmer"`。
- **新手概念课堂**：就像给同一个电器配多个遥控器——`muse_glimmer` 和 `muse` 指向同一套解析逻辑，只是名字不同。这样 Python 侧配置写 `muse_glimmer` 时，Rust 前端也能认出来。
- **对你有什么影响**：如果你用 Muse-Glimmer 模型并配置了 `--tool-call-parser muse_glimmer`，现在 Rust 前端能正确识别，不会报"未知 parser"。

### 2. [Bugfix][PCP] Size kernel block tables for rank-local prefill rows (#75453)

- **代码层面**：在 `tests/v1/worker/test_attn_utils.py` 中给 `parallel_config` 补上 `prefill_context_parallel_size` 字段，并新增测试 `test_kernel_block_table_sized_for_pcp_local_rows`，验证 PCP 下 kernel block table 的行数按 `pcp_size` 正确放大（每个 PCP rank 最多占两行）。
- **新手概念课堂**：block table 就像"图书馆的书架索引"，记录每个 token 的 KV cache 存在哪。PCP 把序列切到多卡后，每张卡需要自己的索引表，表的大小必须按 rank 数放大，否则会越界。
- **对你有什么影响**：使用 PCP 加速长上下文时，不会再因为 block table 太小而崩溃。

### 3. [Bugfix][PCP] Populate positions for sharded dummy prefill batches (#75419)

- **代码层面**：在 `tests/v1/worker/test_gpu_pcp_manager.py` 中新增断言，验证 dummy prefill batch 的 `positions` 是 `[0,1,0,1,2,...]` 而不是全 0；新增 `test_make_dummy_is_prefill_contract` 和 `test_dummy_prefill_positions_preserve_seq_lens` 两个测试。
- **新手概念课堂**：dummy batch 是 CUDA graph 的"假输入"，就像排练时用的道具。道具的尺寸必须和真道具一样，否则正式演出会穿帮。positions 就是道具的关键尺寸之一。
- **对你有什么影响**：PCP 场景下 CUDA graph capture 和真实推理的元数据保持一致，避免"profile 正常、推理崩溃"的诡异问题。

### 4. [LoRA][Model Loader] Reload LoRA models directly in VLLM_RELOAD_MODE=auto (#74503)

- **代码层面**：删除 `vllm/config/vllm.py` 中"auto 模式下 LoRA 强制 layerwise"的判断，删除 `direct.py` 中 `direct_reload_enabled()` 对 LoRA 的拒绝逻辑，更新文档和测试。
- **新手概念课堂**：direct reload 是"直接覆盖权重"，layerwise reload 是"逐层替换"。之前 LoRA 模型只能走慢的 layerwise，现在可以直接覆盖，就像换手机壳而不是拆整机。
- **对你有什么影响**：训练后热更新 LoRA 权重更快，`VLLM_RELOAD_MODE=auto` 下不再回退到慢路径。

### 5. [Model][Perf] Move Bailing V3 to vllm/models and optimize Ling Flash KDA (#75175)

- **代码层面**：把 `bailing_moe_v3` 相关代码从 `vllm/model_executor/models/` 迁移到 `vllm/models/bailing_v3/`，新增 `tests/models/bailing_v3/` 测试目录，优化 KDA（Kernelized Delta Attention）实现，并在 CI 配置中增加对应测试路径。
- **新手概念课堂**：这是"代码搬家 + 性能优化"。把模型代码从 `model_executor` 挪到 `models/` 是新目录规范，方便按模型组织代码；KDA 优化是让注意力计算更快。
- **对你有什么影响**：使用 Bailing V3 / Ling Flash 模型时推理更快，代码结构更清晰。

### 6. [Refactor][MooncakeConnector] Resolve Mooncake P/D settings once per instance (#74913)

- **代码层面**：在 `mooncake` connector 中新增 `resolve_connector_config`、`resolve_worker_config` 等函数，把 P/D（Prefill/Decode）配置解析从"每次调用都解析"改成"每个实例解析一次"；新增 `ConfigMarker`、`ConfigSource` 等数据结构记录配置来源。
- **新手概念课堂**：就像餐厅菜单，之前每点一道菜都要重新看一遍菜单，现在进门时看一次记住就行。配置解析一次缓存起来，避免重复开销。
- **对你有什么影响**：Mooncake KV 传输连接器初始化更快，配置来源可追溯，调试更方便。

### 7. [XPU][Kernel] Add TorchInt4W4A16LinearKernel for --linear-backend=torch (#75111)

- **代码层面**：在 `vllm/model_executor/kernels/linear/` 中新增 `TorchInt4W4A16LinearKernel`，当 XPU 平台且 `--linear-backend=torch` 时选用它；`--linear-backend=auto` 仍用 `XPUwNa16LinearKernel`。新增数值正确性测试，对比反量化后的 FP32 参考。
- **新手概念课堂**：W4A16 是"权重 4-bit、激活 16-bit"的量化方案。这个 commit 给 Intel XPU 加了一个纯 PyTorch 实现的后端，方便没有专用 kernel 时也能跑。
- **对你有什么影响**：在 Intel GPU 上用 `--linear-backend=torch` 可以跑 4-bit 量化模型，兼容性更好。

### 8. [Bugfix][Multimodal] Enforce VLLM_MAX_EMBED_DECODE_BYTES in embedding payload loaders (#75185)

- **代码层面**：在 `vllm/multimodal/media/audio.py` 等 embedding loader 中，加载前先读 npy header 检查声明大小是否超过 `VLLM_MAX_EMBED_DECODE_BYTES`；新增测试覆盖 base64 和 file 两种路径、oversized header 和 view-of-large-storage 两种攻击方式。
- **新手概念课堂**：就像快递员先看包裹单上的"重量声明"，超过限额直接拒收，而不是先搬进仓库再发现搬不动。读 header 检查大小，避免分配巨大内存。
- **对你有什么影响**：多模态服务更安全，恶意 embedding payload 无法打爆内存。

### 9. [Perf][Model] Reduce Muse Glimmer vision peak VRAM by 3.7 GiB via F.rms_norm (#76099)

- **代码层面**：在 `vllm/model_executor/models/muse_glimmer.py` 中删除 `perception_emb_norm` 这个 `RMSNorm` 层，改用 `F.rms_norm(features, (features.shape[-1],), eps=...)` 直接调用 PyTorch 融合算子。
- **新手概念课堂**：自定义 RMSNorm 在 Inductor 编译下可能生成未融合的中间张量，而 `F.rms_norm` 走 PyTorch 自己的 fused kernel，省掉中间张量，峰值显存大降。
- **对你有什么影响**：Muse Glimmer 视觉编码峰值显存降低 3.7 GiB，可以跑更大 batch 或更长视频。

### 10. [Benchmark] Extract shared random-token and latency-stat helpers (#73454)

- **代码层面**：把 `gen_random_prefix`、`gen_random_token_prompt`、`get_allowed_token_ids` 抽到 `vllm/benchmarks/datasets/datasets.py`，把 `compute_tpot`、`summarize_latencies_ms` 抽到 `vllm/benchmarks/lib/utils.py`；新增 `tests/benchmarks/test_bench_utils.py` 和 `test_random_dataset.py` 中的测试。
- **新手概念课堂**：这是"代码去重"——两个 benchmark 脚本之前各自复制了一份随机 token 生成和延迟统计逻辑，现在抽成公共函数，改一处两边生效。
- **对你有什么影响**：写 benchmark 脚本时可以复用这些工具函数，不用重复造轮子。

### 11. [Rust Frontend] Bump llm-multimodal to 2.0.2 plus the MiniMax-M3 video fix (#75217)

- **代码层面**：`rust/Cargo.toml` 中 `llm-multimodal` 从 1.16.0 升到 2.0.2，`Cargo.lock` 新增 `qoi`、`gif`、`rand` 等依赖；`rust/src/chat/src/error.rs` 中 `transform_error_kind` 新增 `ReserveRefused` 和 `CpuBudgetExhausted` 错误类型映射到 `ErrorKind::Internal`。
- **新手概念课堂**：升级依赖库就像给手机装新系统，带来新功能（MiniMax-M3 视频修复）和新错误类型（需要处理）。
- **对你有什么影响**：Rust 前端处理 MiniMax-M3 视频输入更正确，新的错误类型会被正确归类。

### 12. [Multimodal][Deprecation] Deprecate torch.compile for multimodal encoder (#74909)

- **代码层面**：删除 `tests/compile/fullgraph/test_multimodal_compile.py`，在 `docs/design/torch_compile_multimodal.md` 顶部加 deprecated 警告，说明 `compile_mm_encoder` 将在 v0.37.0 移除，多模态编码器改用 eager + 融合 Triton kernel + `cudagraph_mm_encoder`。
- **新手概念课堂**：torch.compile 是"让 PyTorch 自动优化计算图"，但多模态编码器形状多变，编译收益不稳定。社区改用"手写融合算子 + CUDA graph"的路线，更可控。
- **对你有什么影响**：如果你还在用 `compile_mm_encoder=True`，需要迁移到 `cudagraph_mm_encoder`，否则未来版本会失效。

### 13. [Bugfix][Test] Inkling 2: compare the SM12x low-latency GEMM with a float32 reference at both shapes (#75723)

- **代码层面**：在 `tests/models/inkling2/test_core_ops.py` 中，把 SM12x GEMM 的参考实现从"分支判断 k==2304 用特殊路径"简化为统一的 `x.float() @ weight.float().T + bias.float()`，用 `atol=2e-3, rtol=eps/2` 做容差比较。
- **新手概念课堂**：测试参考实现应该"简单且正确"，而不是"和被测实现一样复杂"。用 FP32 参考值做黄金标准，容差覆盖 bf16 舍入误差。
- **对你有什么影响**：Inkling 2 的 GEMM 测试更健壮，不会因为参考实现的分支逻辑而误报。

### 14. [Bugfix][Qwen4Exp] Serve split-K QSA partials from pre-reserved WorkspaceManager (#74773)

- **代码层面**：在 `vllm/models/qwen4_exp/nvidia/ops/qsa.py` 中新增 `alloc_qsa_splitk_partials`、`reserve_qsa_splitk_partials`、`max_qsa_splitk_partial_rows`，从 `WorkspaceManager` 预分配 split-K 的 partial output 和 partial LSE，而不是每次 `torch.empty`；warmup 中根据 `use_nvfp4_triton` 决定是否走 Triton 路径。
- **新手概念课堂**：split-K 是把一次矩阵乘沿 K 维切分到多个 block 并行算，最后合并。partial 结果需要临时显存，预分配避免每次 malloc 的开销和碎片。
- **对你有什么影响**：Qwen4Exp 模型推理时 split-K 路径更快、显存更稳定。

### 15. [ROCm][Perf] Use larger MXFP4 MoE tiles for prefill-sized batches on gfx950 (#73645)

- **代码层面**：在 `gpt_oss_triton_kernels_moe.py` 中新增 `_cdna4_block_m` 函数，根据 `num_rows` 和 `num_experts` 选择 block_m（32/64/128）；新增 `_constrain_cdna_tiles` 在 Triton 3.8 下设置 opt flags；测试覆盖 gfx950/gfx942/CDNA2 各场景。
- **新手概念课堂**：MoE 的每个 expert 处理不同数量的 token，block_m 是每个 tile 处理的行数。prefill 时 token 多，用大 tile（128）吞吐高；decode 时 token 少，用小 tile（32）延迟低。
- **对你有什么影响**：MI355X（gfx950）上 MXFP4 MoE 模型 prefill 更快。

### 16. [Perf] Add SM90 skinny GEMM plans for Muse Glimmer (#75675)

- **代码层面**：在 `skinny_gemm_plans.py` 中新增 `SM90_SKINNY_GEMM_PLANS`，为 Muse-Glimmer-30B 的 QKV、output gate、attention output、MLP down、gate/up 五个投影矩阵配置了 H200 上实测最优的 skinny GEMM 参数（block size、k_unroll、vector_width）。
- **新手概念课堂**：skinny GEMM 是"瘦长矩阵乘"——batch 很小（1/2/4）但矩阵很大，普通 GEMM 效率低。预配置好的 plan 就像"菜谱"，直接告诉 kernel 用什么参数最快。
- **对你有什么影响**：H200 上跑 Muse-Glimmer-30B 的小 batch 推理更快。

### 17. [Bugfix][Muse Spark] Set _half_elements in AllReduceDualNorm for FlashInfer 0.7.7 (#75857)

- **代码层面**：在 `vllm/models/muse_spark/nvidia/ops/all_reduce_dual_norm.py` 的 `__init__` 中新增 `self._half_elements = Int64(0)`，注释说明这是 `LLColumnGather._publish()` 读取的属性，mailbox 模式下没有 push_plane。
- **新手概念课堂**：这是"补一个缺失的属性"——FlashInfer 0.7.7 的某个方法会读 `_half_elements`，但 mailbox 模式没初始化它，导致 AttributeError。补一个 0 值即可。
- **对你有什么影响**：Muse Spark 在 FlashInfer 0.7.7 下不再因缺少属性而崩溃。

### 18. [Core] Improve MetaTensorMode to intercept more tensor factory operations (#33235)

- **代码层面**：增强 `MetaTensorMode`，拦截 `torch.empty/zeros/ones/rand/randn/full/empty_strided` 以及 `*_like`、`new_empty/new_zeros/new_ones/new_full/new_empty_strided` 等工厂函数，让它们在 meta 模式下返回 meta tensor；保留 `out=` 参数的原有行为。新增 `test_meta_tensor_mode_overrides_loader_device`、`test_meta_tensor_mode_redirects_factories`、`test_meta_tensor_mode_preserves_out_tensor` 三个测试。
- **新手概念课堂**：`MetaTensorMode` 是"全局拦截器"，之前只拦截部分工厂函数，现在更全面。就像安检门升级，之前只查大包，现在连小包也查。
- **对你有什么影响**：Tensorizer 等 loader 构造模型时，更多张量会走 meta 设备，进一步省显存。

### 19. [Feature][Benchmark] Break down failed bench serve requests by HTTP status (#74205)

- **代码层面**：在 `vllm/benchmarks/serve.py` 中统计失败请求的 HTTP status（429/503/unknown 等），`--save-result` 输出 `failed_by_status` 字段；新增 `tests/benchmarks/test_serve_failures.py` 用 aiohttp TestServer 模拟各种失败场景。
- **新手概念课堂**：之前 benchmark 只报"失败了多少个"，现在报"每个状态码失败了多少个"。就像医院分诊，不只是"多少人没治好"，而是"多少人因为什么原因没治好"。
- **对你有什么影响**：压测时能快速定位失败原因（限流 429？服务过载 503？连接错误 unknown？）。

### 20. [Spec Decode][ROCm][Ergo] Keep the sharded DSpark Markov route under batch-sharded sampling (#75135)

- **代码层面**：在 `tests/models/ergo/test_amd_markov_fp32.py` 中新增 batch-sharded 场景测试（`SHARDED_MAX_ROWS=24`，ragged batch 行数 1/3/9/17/24），验证每个 rank 只缓存自己验证的请求行，且 drafts 与 replicated cache 一致（除浮点舍入）。更新 `docs/features/amd_kernels.md` 中 `ergo_draft_markov_sharded` 的说明。
- **新手概念课堂**：batch-sharded sampling 是把 batch 里的请求分到不同 rank 上采样。DSpark 的 Markov 链需要访问 draft logits cache，之前假设 cache 是复制的，现在要支持"每个 rank 只存自己那几行"。
- **对你有什么影响**：ROCm 上使用 batch-sharded sampling + DSpark 推测解码时，Markov 链路由正确工作，不会读到错误 rank 的 cache。

## sglang
## 💡 今日关键词

- **关键词：安全加固（trust_remote_code / API 认证）**
  - **一句话通俗解释**：模型加载和接口鉴权这些"门卫"环节正在被逐条补漏，防止用户没有明确授权时就执行远程代码或绕过认证。
  - **为什么社区在关注**：Commit 1 和 Commit 2 都是 Lianmin Zheng 提的安全修复，说明 sglang 正从"功能优先"转向"生产级安全"——大模型推理引擎开始被当作基础设施来对待。
  - **对新手意味着什么**：如果你在学 LLM 部署，理解 `trust_remote_code`、API key 中间件这类"安全边界"比背模型结构更有用，这是生产落地的必备常识。

- **关键词：量化与显存管理（FP8/FP4/W4A8、layerwise offload）**
  - **一句话通俗解释**：把模型权重压缩成更小的数字格式（FP8、FP4、INT8）放进显存，同时用"逐层卸载"技术把暂时不用的层挪到内存里。
  - **为什么社区在关注**：Commit 8、9、13 都在打磨量化缓存、dequant 决策和 MXFP4 快速路径，说明"用更少显存跑更大模型"仍是刚需。
  - **对新手意味着什么**：量化是推理加速最直接的杠杆，学会读 `weight_only_fp8.py` 这类代码，你就掌握了性能优化的核心战场。

- **关键词：多模态与扩散模型（Diffusion / 视频理解）**
  - **一句话通俗解释**：sglang 不再只是文本推理引擎，正在接入图像、视频、扩散生成（MiniMax-H3、Qwen3-VL、VDN-H3）。
  - **为什么社区在关注**：Commit 4、5、6、8、9 大量集中在 `multimodal_gen`，说明多模态生成是当前最活跃的增量方向。
  - **对新手意味着什么**：这是"蓝海"——多模态推理的工程实践资料还很少，早进入就有先发优势。

- **关键词：异构硬件适配（AMD gfx950 / NPU / CPU）**
  - **一句话通俗解释**：同一套代码要能在 NVIDIA、AMD、华为昇腾 NPU、x86 CPU 上跑，每个平台都有专属 kernel 和 bug。
  - **为什么社区在关注**：Commit 12、13、14、17 覆盖 CPU rope、AMD QSA、NPU 分离式 KV，说明"去 NVIDIA 依赖"是明确战略。
  - **对新手意味着什么**：会写跨平台 kernel 的工程师极其稀缺，这是高薪差异化技能。

- **关键词：可观测性与调度优化（tracing / admission wait / overlap）**
  - **一句话通俗解释**：给请求排队、等待、调度过程加上"黑匣子记录"，同时减少 GPU 空转气泡。
  - **为什么社区在关注**：Commit 7、19 分别在解释"为什么请求在等"和"减少 decode 时的 CPU 开销"，说明性能调优进入精细化阶段。
  - **对新手意味着什么**：学会读 trace 和 scheduler 代码，是成为推理性能工程师的必经之路。

## 🧪 重要知识点 & 动手实验

- **知识点 1：`trust_remote_code` 与动态模块加载**
  - **是什么**：Hugging Face 模型可以自带 Python 代码（`auto_map`），加载时会执行这些代码；`trust_remote_code=False` 时应拒绝执行。
  - **为什么重要**：如果门卫没拦住，恶意 checkpoint 可以在你机器上任意执行代码。sglang 之前的多个加载路径（Transformers fallback、processor fallback、ModelOpt）都漏检了。
  - **动手试试**：
    ```python
    # 观察 transformers 的信任检查行为
    from transformers.dynamic_module_utils import resolve_trust_remote_code
    # 伪造一个带远程代码的路径，看它是否抛错
    try:
        resolve_trust_remote_code(
            trust_remote_code=False,
            model_path="some/repo",
            has_local_code=False,
            has_remote_code=True,
        )
    except ValueError as e:
        print("被拦住了:", e)
    ```
  - **预期结果**：你会看到 `ValueError`，提示需要 `trust_remote_code=True`。理解"哪些路径会绕过检查"就是安全审计的核心。

- **知识点 2：API 认证中间件与路由路径匹配**
  - **是什么**：`--fastapi-root-path` 会给每个请求路径加前缀，如果鉴权中间件用"前缀匹配"判断健康检查白名单，攻击者可以构造 `/health../admin` 之类路径绕过。
  - **为什么重要**：这是典型的"路径规范化"漏洞，很多框架都踩过。修复方式是把 `root_path` 剥掉后再精确匹配。
  - **动手试试**：
    ```python
    from starlette._utils import get_route_path
    scope = {"path": "/health/../admin", "root_path": "/health"}
    print("路由匹配用的路径:", get_route_path(scope))
    # 对比原始 scope["path"]
    print("原始 path:", scope["path"])
    ```
  - **预期结果**：你会看到 `get_route_path` 返回去掉 `root_path` 后的路径，理解"为什么必须用规范化路径做安全判断"。

- **知识点 3：量化权重缓存与 dequant 决策**
  - **是什么**：FP8 权重可以"每次前向都反量化"（省显存但慢），也可以"反量化一次缓存成 BF16"（快但占显存）。代码根据显存剩余、是否 W8A8、是否被 offload 管理器托管来做决策。
  - **为什么重要**：决策错了会导致 OOM 或性能腰斩。Commit 9 修复的是"被 layerwise offload 托管的参数不该被替换，否则会脱离管理器"。
  - **动手试试**：
    ```python
    # 模拟一个 FP8 权重模块的决策分支
    import torch
    class FakeModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(4, 4, dtype=torch.float8_e4m3fn))
            self.enable_fused_w8a8 = False
    m = FakeModule()
    m.weight._sglang_layerwise_offloaded = True
    print("被 offload 托管:", getattr(m.weight, "_sglang_layerwise_offloaded", False))
    ```
  - **预期结果**：你会看到标记为 True，理解代码里"如果被托管就跳过缓存决策"的原因。

- **知识点 4：DTensor 与 FSDP 分片权重**
  - **是什么**：FSDP（全分片数据并行）把参数切成 shard 分散到多卡，参数是 `DTensor` 类型，没有普通连续存储。把 q/k/v 权重 `torch.cat` 拼成一个 buffer 的优化在 DTensor 上会失败。
  - **为什么重要**：Commit 10 的修复就是"检测到 DTensor 就跳过融合打包"。不懂这个，你在做分布式训练时会遇到莫名其妙的 load 报错。
  - **动手试试**：
    ```python
    import torch
    from torch.distributed.tensor import DTensor
    # 判断一个 tensor 是否是分片参数
    t = torch.zeros(4, 4)
    print("普通 tensor 是 DTensor:", isinstance(t, DTensor))
    # 融合打包函数应跳过 DTensor
    from sglang.multimodal_gen.runtime.layers.linear import pack_rows_into_one_buffer
    # 传入普通 tensor 可以打包；传入 DTensor 会直接 return
    ```
  - **预期结果**：理解 `isinstance(param, DTensor)` 这个守卫条件如何保护 FSDP 场景。

- **知识点 5：调度器 admission wait 与 tracing**
  - **是什么**：请求被拒绝进入 prefill 批次时（比如 `prefill_max_requests` 满了、或 input token 超出剩余预算），会记录一条 `try_schedule` trace 事件，带原因和计数。
  - **为什么重要**：生产环境里"请求为什么慢"往往不是模型慢，而是排队。有了这些 trace 就能定位是并发上限还是 token 预算卡住。
  - **动手试试**：
    ```python
    # 看 trace 事件的结构（简化版）
    class FakeTraceCtx:
        tracing_enable = True
        def trace_event(self, name, level, ts, payload):
            print(f"[trace] {name} payload={payload}")
    ctx = FakeTraceCtx()
    ctx.trace_event("try_schedule", 4, 0, {"reason": "prefill_max_requests",
                                           "selected_requests": 8, "max_requests": 8})
    ```
  - **预期结果**：你会看到一条结构化事件，理解"每个 reason 只记一次"的去重逻辑（`_prefill_admission_reasons` 集合）。

## 🔥 重要更新

- **Commit 1（安全）**：`--trust-remote-code` 在多个加载路径（Transformers fallback、processor fallback、ModelOpt）之前被忽略，现在统一收紧——这是安全边界的补齐，生产部署必须关注。
- **Commit 2（安全）**：`--fastapi-root-path` 下 API key 校验会被前缀匹配绕过（`/health...` 开头即可免鉴权），修复后改为精确匹配——暴露式部署的用户应立即升级。
- **Commit 19（性能）**：DSpark decode 路径减少 host CPU 开销和 GPU 气泡，新增 pinned D2H 环形缓冲、事件同步——对长上下文 decode 吞吐有直接影响。
- **Commit 13（性能）**：CPU 上新增 MXFP4 W4A8 INT8 快速路径并优化 MoE/GEMM kernel——纯 CPU 推理场景的性能提升，适合无 GPU 环境。

## 📋 逐条解读

### 1. [Fix] security/model_loader: Honor --trust-remote-code on the Transformers fallback, processor fallback and ModelOpt paths (#60100)
- **代码层面**：`ModelConfig` 新增保存 `self.trust_remote_code`；`processor.py` 的 `_build_processor_manually` 在调用 `get_class_from_dynamic_module` 前先调用 `resolve_trust_remote_code` 做检查；`loader.py` 的 `_load_modelopt_base_model` 把硬编码的 `trust_remote_code=True` 全部替换成 `model_config.trust_remote_code`。
- **新手概念课堂**：这就像小区门禁——`trust_remote_code` 是"是否允许外来人员进入"的开关。之前有几个侧门（fallback 路径）没装门禁，现在全部装上。
- **对你有什么影响**：如果你用 `--trust-remote-code` 关闭状态加载带自定义代码的模型，之前可能偷偷执行了远程代码，现在会被正确拒绝（更安全，但某些老模型可能需要显式开启）。

### 2. [Fix] security/auth: Check API keys against the route path under --fastapi-root-path (#60099)
- **代码层面**：`auth.py` 新增 `_route_path()` 用 Starlette 的 `get_route_path` 剥掉 `root_path`；新增 `PROBE_PATHS` 集合和 `is_probe_path()` 做精确匹配；`decide_request_auth` 从"前缀匹配"改为"精确匹配 + `/metrics/` 前缀例外"。
- **新手概念课堂**：就像门卫看的是"去掉大楼前缀后的房间号"，而不是"整串地址"。之前看整串地址，攻击者可以把房间号伪装成"健康检查室"。
- **对你有什么影响**：用 `--fastapi-root-path` 且开启了 API key 的部署，之前存在鉴权绕过风险，升级后堵住。

### 3. [Doc] cookbook: Restore the Muse Spark Open GB300 Dynamo+SGLang AgentX lanes measured by InferenceX #5605 (#60066)
- **代码层面**：更新 `muse-spark-open.jsx` 文档数据，新增 Mooncake 存储配置、环境变量（`DYN_TOKENIZER`、`DYN_DEFAULT_CHAT_TEMPLATE_KWARGS` 等）、更新镜像 SHA 和 provenance 信息。
- **新手概念课堂**：这是"配方文档"——记录某次 benchmark 用的完整配置，方便别人复现。像菜谱里精确到克数和火候。
- **对你有什么影响**：纯文档，不影响代码行为；做复现实验时可参考这些配置。

### 4. [Feat] diffusion: Serve VDN-H3 Ref2VA-like image references (#57138)
- **代码层面**：`MiniMaxH3PipelineConfig` 新增 `zero_shot_tasks()` 方法；`VDNH3PipelineConfig` 重写它返回 `("ref2va",)`；文档说明 FL2VA 权重可零样本处理 Ref2VA-like 请求（带图像引用的 `task: "ref2va"`）。
- **新手概念课堂**：就像一个人只会"看图说话"（FL2VA），但通过特殊提示词（把图片打包成 Ref2VA 格式）也能"参照图片生成视频"——不需要额外训练。
- **对你有什么影响**：用 VDN-H3 模型时，可以零样本支持图像参考视频生成，无需额外权重。

### 5. [Fix] test: Fix MiniMax-H3 step contract test and route diffusion unit tests to diffusion CI stages (#60027)
- **代码层面**：`test_minimax_h3_step_contract.py` 的 CI 注册从 `base-b-kernel-unit` 改到 `base-b-diffusion-unit`；测试 `test_online_adaln_admission_allows_steps_exceeding_slab_capacity` 从"9 步应报错"改为"9 步应通过"（因为现在会分块准备）。
- **新手概念课堂**：这是"测试搬家"——把扩散相关测试从 kernel 测试组挪到 diffusion 测试组，同时修一个过时的断言。
- **对你有什么影响**：CI 基础设施调整，普通用户无感知。

### 6. [Perf] multimodal: split a deferred long Qwen3-VL video on a single GPU (#57319)
- **代码层面**：`mm_schedule.py` 新增 `_is_deferred()` 判断；`_groupable_video_grid` 在 `tp_size == 1` 时允许 deferred 视频参与分帧分组；`_encode_frame_group_request` 在单 GPU 上提前 `reconstruct()` 释放 CUDA IPC 租约。
- **新手概念课堂**：长视频像一大箱货，之前多卡时才能拆分搬运，现在单卡也能拆成小批处理，且提前"归还借来的容器"（IPC 租约）。
- **对你有什么影响**：单 GPU 部署 Qwen3-VL 处理长视频时，内存占用和调度更友好。

### 7. [Feat] tracing: Explain per-request prefill admission waits (#50539)
- **代码层面**：`prefill_admission.py` 在 `prefill_max_requests` 满和 `prefill_input_budget` 不足两处调用 `req.time_stats.record_admission_wait()`；`req_time_stats.py` 新增 `record_admission_wait()`，每个 reason 只发一次 `try_schedule` trace 事件。
- **新手概念课堂**：给排队系统加"排队原因记录器"——谁因为什么原因没被叫号，一目了然。
- **对你有什么影响**：开启 tracing 后，能精确诊断请求延迟是并发上限还是 token 预算导致。

### 8. [Fix] diffusion: Harden MiniMax-H3 online AdaLN gather buffer, signature, and indexed shards (#59977)
- **代码层面**：`_tensor_value_signature` 从"分块 int64 归约"改为"按 4MB 分块完整哈希"（避免碰撞）；`_time_embedder_signature` 增加对单适配器 LoRA 的权威属性检查；其他 AdaLN 相关加固。
- **新手概念课堂**：之前的签名算法像"只统计每行每列的和"——两个不同矩阵可能和相同；现在改成"逐字节哈希"，杜绝碰撞。
- **对你有什么影响**：使用 MiniMax-H3 在线 AdaLN 时，LoRA 更新后的缓存失效判断更准确，避免错误复用旧权重。

### 9. [Fix] diffusion: Keep permanent resident layers eligible for FP8 dequant cache (#60006)
- **代码层面**：`weight_only_fp8.py` 新增 `_dequant_offload_logged` 一次性日志；`layerwise_offload.py` 中 `_named_parameters` 初始化为空 dict（不再预填），改为遍历时按需收集并标记 `_sglang_layerwise_offloaded`。
- **新手概念课堂**：之前 offload 管理器会"提前抓走"所有参数并打标记，导致常驻层也被误判为"被托管"而放弃反量化缓存。现在改为"逐个接管"，常驻层不受影响。
- **对你有什么影响**：FP8 模型配合 layerwise offload 时，常驻层能享受 dequant 缓存加速，性能更好。

### 10. [Fix] diffusion: Skip fused q/k/v packing for FSDP-sharded weights (#50704)
- **代码层面**：`linear.py` 的 `pack_rows_into_one_buffer` 和 `rows_of_one_buffer` 开头增加 `isinstance(param, DTensor)` 检查，命中就跳过/返回 None；新增测试 `test_fsdp_fused_rows.py`。
- **新手概念课堂**：FSDP 把权重切成碎片分散在多卡，`torch.cat` 拼接需要连续存储——碎片拼不起来，所以检测到就跳过。
- **对你有什么影响**：用 FSDP 训练/加载扩散模型时，不会因为 q/k/v 融合打包而报错。

### 11. [Doc] cookbook: Refresh SemiAnalysis AgentX launches with Vera Rubin NVL72 and 7 open InferenceX PRs (#60020)
- **代码层面**：`_agentx.jsx` 新增 `nixl-dram-l3` 块类型支持、`nixl-dram-registry` 占位符、`hwName()` 硬件标签显示、`drop` 集合逻辑重构等。
- **新手概念课堂**：文档生成器新增对"NIXL DRAM L3 池"这种新部署组件的描述能力，像给说明书加新章节模板。
- **对你有什么影响**：纯文档/前端渲染，不影响推理行为。

### 12. [Feat] [CPU] DeepSeek-V4.1-Flash: [2/N] Add interleaved apply_rotary_emb_cpu kernel (#57213)
- **代码层面**：`rope.cpp` 新增 `RopeParams` 单 key 构造、`SplitCosSinRow` 增加 `inverse` 字段、`RotaryEmbedInternal<Interleaved>::apply` 支持向量化（`deinterleave2`/`interleave2`）和 inverse；新增 `apply_rotary_emb_cpu` C++ 入口。
- **新手概念课堂**：RoPE（旋转位置编码）是给 token 加"位置指纹"的操作。CPU 版之前只有非 interleaved 模式，现在补齐了 interleaved 模式并向量化加速。
- **对你有什么影响**：在纯 CPU 上跑 DeepSeek-V4.1-Flash 时，RoPE 计算更快、支持更多模型格式。

### 13. [Perf] [CPU] cpu-kernels: Add MXFP4 W4A8 INT8 fast path and optimize CPU MoE/GEMM kernels (#57155)
- **代码层面**：CMakeLists 增加 `-mavx512vbmi`；`bmm.cpp` 调用改为模板化 `tinygemm_kernel<BFloat16, BFloat16, FP8ScaleMode::PerTensor>`；`common.h` 重写 `parallel_2d` 为自适应 2D/1D 分区算法，最小化每线程 tile 工作量。
- **新手概念课堂**：MXFP4 是 4 位浮点格式，W4A8 表示"权重 4 位、激活 8 位"。CPU 上用 AVX512 指令加速矩阵乘，像用"批量计算器"代替逐个手算。
- **对你有什么影响**：CPU 推理 MoE 模型（如 DeepSeek 系列）时吞吐提升，尤其在支持 AVX512 VBMI 的服务器 CPU 上。

### 14. [Perf] [AMD] qsa: Share compressed-key reads across the four verify rows of a request on gfx950 (#48625)
- **代码层面**：`mqa.py` 的 tilelang kernel 新增 `page_table_grid` 参数，gfx950 上每个 CTA 处理一个 group；`tilelang_qsa_mqa_decode` 新增 `use_grouped` 条件判断（rows_per_request==4、head_dim==128 等）。
- **新手概念课堂**：投机解码（verify）时一次验证 4 行，它们读同一份压缩 KV。之前每行各读一次，现在"共享一次读取"——像四个人看同一份报纸，之前复印四份，现在传阅一份。
- **对你有什么影响**：AMD gfx950（MI350 系列）上 QSA 解码性能提升，投机解码场景收益明显。

### 15. [Fix] mem_cache: Fix AttributeError on post_capture_kv_active in _mamba_sized_after_capture (#59987)
- **代码层面**：`kv_cache_configurator.py` 中 `_mamba_sized_after_capture` 把 `self.post_capture_kv_active` 和 `self.mambaish_config is not None` 的判断顺序调换（先判断 `mambaish_config` 非空）。
- **新手概念课堂**：这是"短路求值"的顺序问题——如果 `mambaish_config` 为 None，后面的属性访问可能不存在。先检查更基础的条件避免 AttributeError。
- **对你有什么影响**：修复 Mamba 类模型在特定配置下的启动崩溃。

### 16. [Fix] test: Set post_capture_kv_active in the KV budget hint test after #59961 (#60019)
- **代码层面**：`test_kv_cache_configurator_budget_hint.py` 的 fixture 中新增 `configurator.post_capture_kv_active = False`。
- **新手概念课堂**：测试用的 mock 对象缺少新属性，补上即可。就像测试假人缺了条腿，装上。
- **对你有什么影响**：CI 测试修复，普通用户无感知。

### 17. [Fix] [NPU] disaggregation: Recompute Ascend split KV after decode retraction (#57150)
- **代码层面**：`common.py` 的 `retraction_needs_rebootstrap` 新增判断：如果是 `NPUMLATokenToKVPool` 且 `pd_host_pool is not None`（即 Ascend split KV），返回 True 需要重新 bootstrap；新增测试 `test_npu_split_kv_retraction_returns_to_prefill`。
- **新手概念课堂**：分离式推理（PD 分离）中，decode 阶段撤回请求时，Ascend 的 split KV 把主 KV 存在物理 token ID 位置，释放页面会同时释放 host KV，无法恢复快照——所以必须回 prefill 重算。
- **对你有什么影响**：NPU 上分离式推理遇到 decode 撤回时，行为正确（之前可能用错误的快照恢复）。

### 18. [Chore] deps: Bump FlashInfer to 0.7.8 (#58892)
- **代码层面**：Dockerfile 的 `FLASHINFER_VERSION` 从 0.7.7 升到 0.7.8；`pyproject.toml` 依赖版本同步；`engine.py` 的版本断言更新；`cutedsl_w4a16.py` 适配新 API（导入 `_uses_dynamic_scheduler`、`get_max_active_clusters`，warm 阶段编译动态调度 kernel）。
- **新手概念课堂**：FlashInfer 是高性能注意力/MoE kernel 库。升级依赖时要同步改版本断言和 API 调用，否则会报"版本不匹配"。
- **对你有什么影响**：安装 sglang 时会要求 FlashInfer 0.7.8；W4A16 CuTe DSL 路径适配新调度器。

### 19. [Perf] dspark: Reduce decode host CPU overhead and inter-graph GPU bubbles (#56519)
- **代码层面**：`environ.py` 新增 `SGLANG_OPT_DSV41_DSPARK_SIM_DRAW_LEAN`；`scheduler.py` 新增 `_order_stream_after()` 辅助、多个 CUDA Event（`_sched_to_fwd_event` 等）、`PinnedSmallD2HRing` 环形缓冲、事件同步逻辑。
- **新手概念课堂**：GPU 像流水线工人，CPU 像调度员。之前调度员和工人之间有"等待气泡"（GPU 空转等 CPU 发指令）。现在用事件和环形缓冲让两者流水线重叠，减少空转。
- **对你有什么影响**：DSpark 投机解码的 decode 阶段吞吐提升，host CPU 开销降低，长序列生成更快。

### 20. [Fix] mimo: Load the MTP head's block-quantized fused QKV under attention DP (#58621)
- **代码层面**：`mimo_v2.py` 的 `_get_ckpt_qkv_shard_sizes` 新增对 `.mtp_block.` 的特殊处理（视为 SWA 层）；`mimo_v2_nextn.py` 的 `load_weights` 新增 `deferred_qkv_scale_inv` 字典，块量化 scale 无法在 attention DP 下重分片时延后到加载后重新量化。
- **新手概念课堂**：MTP（多 token 预测）头是投机解码的"草稿模型"。块量化的 qkv scale 在注意力 DP（张量并行度低于 checkpoint 的融合 TP）下不能直接切分，所以先存起来，加载完再重新量化。
- **对你有什么影响**：MiMo 模型在 attention DP 配置下加载 MTP 头不再失败，投机解码可正常启用。

---
> 🤖 Generated by [daily-llm-tracker](https://github.com/ball-out-of-tune/daily-llm-tracker)