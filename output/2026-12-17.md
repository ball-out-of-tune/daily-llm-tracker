# 🚀 vLLM & SGLang 每日更新 — 2026-12-17

> 自动生成于 2026-12-17 07:44 UTC | AI 解读: ✅ 含代码解读

## vllm
## 💡 今日关键词

- **KV Cache 量化与卸载（NVFP4 / hipFile / GDS）**
  - 一句话：把大模型推理时的"记忆"（KV Cache）压得更小、存到更便宜的存储上，同时保证速度。
  - 为什么社区在关注：今天有 3 个 commit（#63203 NVFP4 MLA、#71409 hipFile、#74371 KV Offload tiering）都在改 KV Cache 的存储格式和分层。这说明长上下文推理受限于显存，社区在从"格式压缩"和"存储分层"两个方向突破。
  - 对新手意味着什么：KV Cache 优化是当前推理引擎最热的性能战场，掌握量化格式（fp8/nvfp4）和 offload 机制，是进入高性能推理岗位的硬通货。

- **异构硬件适配（AMD ROCm / Zen CPU / Intel）**
  - 一句话：同一份代码要在 NVIDIA、AMD、CPU 上都能跑，而且跑得快。
  - 为什么社区在关注：今天有 4 个 commit 直接面向 AMD/CPU（#64429 Zen MXFP4、#72607 ROCm 模型目录、#73566 ROCm MoRIIO、#60317 Triton 优化）。GPU 短缺让 AMD 和 CPU 推理成为刚需。
  - 对新手意味着什么：只会写 CUDA 不够了，Triton、ROCm、CPU 向量化（AVX/at::vec）都是加分项，而且竞争比 CUDA 方向小。

- **MoE / 稀疏专家模型的工程化**
  - 一句话：MoE 模型只有一小部分"专家"被激活，怎么把专家摆到合适的 GPU 上、怎么算得又快又准。
  - 为什么社区在关注：#71108（CPU MoE float32 加权）、#75078（EPLB 专家重排 bug）、#73265（稀疏 NCCL 权重传输）都围绕 MoE。MoE 已是主流大模型架构（DeepSeek、Qwen3、Kimi）。
  - 对新手意味着什么：MoE 的负载均衡（EPLB）、专家并行（EP）、权重更新是稀缺技能，做 RL 训练和推理的人都在抢。

- **前端/接口一致性（Chat Template、工具参数）**
  - 一句话：不同入口（OpenAI API、Anthropic、Cohere）对同一个请求要给出同一套结果。
  - 为什么社区在关注：#74852 统一 chat template kwargs、#75116 修复大整数工具参数。这说明 vLLM 正在从"能跑"走向"生产级兼容"。
  - 对新手意味着什么：做推理服务网关、API 兼容层的人需要吃透这些细节，是应用层的高价值工作。

- **Batch Invariance（批不变性）**
  - 一句话：同一个请求，不管和谁拼成一批，输出都完全一样。
  - 为什么社区在关注：#72734 在 Beam 模型里固定 Triton 归约配置。这是 RL 训练、可复现实验的必要条件。
  - 对新手意味着什么：如果你做 RLHF 或需要严格复现的实验，理解"浮点归约顺序影响结果"是必修课。

---

## 🧪 重要知识点 & 动手实验

### 知识点 1：KV Cache 的量化格式（NVFP4）

- **是什么**：把 KV Cache 里每个数从 16 位浮点压到 4 位浮点（NF4 变体），显存占用降到 1/4。
- **为什么重要**：长上下文（128K+）的 KV Cache 能吃掉几十 GB 显存。不压缩就得买更多卡；压缩格式选错（比如 scale 处理不对）会直接导致输出乱码。Commit #63203 里 `concat_and_cache_mla` 新增了 `nvfp4` 分支和 `scale` 参数，就是在处理量化时的缩放因子。
- **动手试试**：先看 vLLM 里 MLA 的 KV Cache 布局说明，然后跑一个最小对比：

```bash
# 查看 MLA 相关代码和测试
grep -rn "nvfp4_ds_mla" vllm/ | head -20
# 跑 MLA 相关单测（CPU 上能跑的部分）
pytest tests/kernels/attention/ -k mla -x -q 2>&1 | tail -20
```

再自己写个玩具脚本理解"量化 + scale"：

```python
import torch
# 模拟：把 fp16 向量按 block 量化到 4bit 的 scale 概念
x = torch.randn(1024, dtype=torch.float16)
block = 16
x_blocks = x.view(-1, block)
scale = x_blocks.abs().amax(dim=1) / 7.0   # 4bit 有符号范围 [-8,7]
q = (x_blocks / scale[:, None]).round().clamp(-8, 7)
deq = (q * scale[:, None]).view(-1)
print("原始误差:", (x - deq).abs().mean().item())
```

- **预期结果**：你会看到量化后平均误差在 0.01~0.05 量级，说明"每 block 一个 scale"能在 4bit 下保持可用精度。理解了 scale 的作用，再看 #63203 里 `kv_cache_dtype == "nvfp4" ? scale.data_ptr<float>() : nullptr` 就明白为什么 nvfp4 需要传 scale 而 fp8_ds_mla 不需要。

### 知识点 2：MoE 的 top-k 加权累加精度

- **是什么**：MoE 里每个 token 选 top-k 个专家，输出是 `sum(专家输出 * 权重)`。Commit #71108 把"乘权重"从 fp16 挪到 fp32 累加，最后再转回。
- **为什么重要**：如果权重乘法和累加都在低精度做，多个专家叠加会累积舍入误差，导致输出漂移。真实场景里表现为"同一输入两次结果不一致"或"精度评测掉点"。看 diff 里 `weighted_sum_stub` 用 `at::vec::fmadd`（融合乘加）在 float32 里累加，就是标准做法。
- **动手试试**：写个脚本对比两种累加顺序的误差：

```python
import torch
torch.manual_seed(0)
topk, K = 8, 4096
inputs = torch.randn(topk, K, dtype=torch.float16)
weights = torch.rand(topk, dtype=torch.float16)

# 低精度累加（错误示范）
acc16 = torch.zeros(K, dtype=torch.float16)
for t in range(topk):
    acc16 += inputs[t] * weights[t]

# fp32 累加（正确做法）
acc32 = torch.zeros(K, dtype=torch.float32)
for t in range(topk):
    acc32 += inputs[t].float() * weights[t].float()

print("fp16 累加 vs fp32 累加 差异:", (acc16.float() - acc32).abs().max().item())
```

- **预期结果**：差异通常在 1e-2 量级，K 越大越明显。这就是为什么 #71108 要专门写 `weighted_sum_stub` 并在 float32 里做 FMA。

### 知识点 3：EPLB（专家负载均衡）的贪心重排

- **是什么**：MoE 模型把专家分散到多张 GPU，但不同专家热度不同。EPLB 负责把专家重新摆放，让每张卡负载接近。Commit #75078 修了一个边界 bug：当所有"未满"的 GPU 都已经持有目标专家时，原算法会溢出到 GPU -1。
- **为什么重要**：负载不均会让最慢的卡决定整体速度（木桶效应）。这个 bug 会在极端倾斜负载下让整个重排崩溃。看 diff 里新增的 `_relocate_for`：先找一个"满卡但没持有该专家"的 GPU，把它的某个专家挪到未满卡，腾出槽位。
- **动手试试**：模拟一个倾斜负载，观察重排前后最大/最小负载：

```python
import torch
# 模拟 4 GPU, 8 专家, 16 个副本槽位
load = torch.tensor([15.0, 4.0, 1.0, 1.0, 1.0, 1.0, 2.0, 1.0])
# 简单贪心：把最热专家复制到最闲 GPU
print("重排前最大负载:", load.max().item())
# 手工模拟：专家0(15)复制到GPU1(4) -> 分摊
print("理想分摊后:", (load.sum() / 4).item())
```

- **预期结果**：你会看到总负载 26，理想每卡 6.5，而原始最热卡 15 严重超标。理解这个"木桶"后，再看 #75078 的测试 `test_lpt_2d_relocates_when_all_underfilled_gpus_hold_expert` 就清楚它在防什么。

### 知识点 4：Rust 前端的大整数工具参数

- **是什么**：LLM 调用工具时，参数可能是超大整数（比如时间戳、ID）。Commit #75116 把解析从 `i64` 升级到 `i128`，超出范围就保留原始字符串。
- **为什么重要**：JSON 标准里数字没有位数上限，但很多语言默认 i64。如果截断或报错，工具调用就失败。看 diff：`Integer if value.contains(['.','e','E'])` 走浮点路径，否则走 `i128` 整数路径——这是正确的类型分派。
- **动手试试**：用 Python 验证 JSON 大整数的行为，理解边界：

```python
import json
# 9223372036854775808 = 2^63, 刚好超过 i64 上限
s = '{"count": 9223372036854775809}'
d = json.loads(s)
print(type(d["count"]), d["count"])  # Python 自动用任意精度 int
# 但很多语言会溢出，这就是 Rust 前端要处理的问题
```

- **预期结果**：Python 里没问题，但如果你用 Go/Java 解析同样 JSON 就会溢出。理解这个差异后，再看 #75116 的测试 `integers_outside_i64_are_preserved` 就明白为什么超出 `u64::MAX` 时要保留原始文本。

### 知识点 5：Batch Invariance（批不变性）与 Triton 配置

- **是什么**：同一个请求，单独跑和拼进一批跑，输出必须完全相同。Commit #72734 在 `VLLM_BATCH_INVARIANT=1` 时固定 Triton kernel 的 `num_warps`/`tile`，避免不同 batch size 触发不同归约顺序。
- **为什么重要**：浮点加法不满足结合律，`(a+b)+c ≠ a+(b+c)`。Triton kernel 的并行归约顺序随配置变化，batch 大小一变配置就变，结果就漂。RL 训练里这会污染梯度。
- **动手试试**：验证浮点结合律的破坏：

```python
import torch
torch.manual_seed(0)
x = torch.randn(100000, dtype=torch.float32)
# 两种不同顺序的求和
s1 = x.sum()
s2 = x.view(1000, 100).sum(dim=1).sum()
print("直接求和:", s1.item())
print("分组求和:", s2.item())
print("差异:", abs(s1.item() - s2.item()))
```

- **预期结果**：差异通常在 1e-4~1e-2 量级。这就是为什么 #72734 要固定 `num_warps=8`——让归约树形状不随 batch 变化。看 diff 里 `if envs.VLLM_BATCH_INVARIANT: num_warps = 8` 就是干这个。

---

## 🔥 重要更新

- **#63203 NVFP4 KV Cache for dense MLA**：首次为 dense MLA 架构提供 NVFP4 量化 KV Cache，配合 FlashInfer Cake decode，直接把长上下文显存需求砍到 1/4，是长上下文推理的重要一步。
- **#71409 hipFile backend for FSOffloadingSpec**：AMD GPU 也能用 direct storage 把 KV Cache 直接写到 NVMe，绕开 CPU bounce buffer，ROCm 生态的 KV offload 补齐了关键拼图。
- **#74371 KV Offload tiering 只读查找 + 共享主空间准入**：修复了分层 KV 存储在并发提升（promotion）时的竞态，是 KV offload 从"能用"到"稳定"的关键修复。
- **#75116 大整数工具参数保留**：修复了 LLM 工具调用里超出 i64 范围的整数被截断/报错的问题，对需要传时间戳、大 ID 的 agent 应用是刚需。

---

## 📋 逐条解读

### 1. [CPU][Sampler] Size the top-k/top-p row-pass workspace by the splits in use (#73551)
- **代码层面**：改 `csrc/cpu/topk_topp_exact.cpp`。原来 workspace 按 `kMaxSplits`（最大分片数）分配，现在改成按实际使用的 `sh.splits` 分配。`grow(wk.segment, rows * kMaxSplits)` 改成 `grow(wk.segment, items)`，并且只在 `sh.splits > 1 && any_sum` 时才分配。
- **新手概念课堂**：workspace 就像厨房操作台。原来不管做几道菜都摆最大号的台子（浪费内存），现在按实际菜量摆。`splits` 是把一行 logits 切成几段并行处理的分片数。
- **对你有什么影响**：CPU 上跑采样时内存占用降低，尤其是 batch 小、不需要分片时不再浪费。普通用户感知不到，但 CPU 推理的内存峰值会下降。

### 2. [Bugfix][Rust Frontend] Preserve integer tool arguments outside the i64 range (#75116)
- **代码层面**：改 `rust/src/parser/src/tool/parameters.rs`。`convert_integer_text` 从 `parse::<i64>` 改成 `parse::<i128>`；新增条件分支：含 `.`/`e`/`E` 的走浮点路径 `convert_integral_float_text`，否则走整数路径；超出 `Number` 表示范围的保留原始文本。
- **新手概念课堂**：JSON 数字没有位数限制，但 Rust 的 `Number` 类型默认存 i64。就像快递柜只有小格子，大件包裹（大整数）塞不进去，只好贴个标签（原始字符串）说明"这是大件"。
- **对你有什么影响**：如果你用 vLLM 的 Rust 前端做工具调用，传超大整数（如 `9223372036854775809`）不再被截断或报错，agent 应用更可靠。

### 3. [Perf][Attention] Optimize Triton unified attention for head_dim=512 and sliding-window decode (#60317)
- **代码层面**：改 `tests/kernels/attention/test_triton_unified_attention.py`。为 head_dim=512 的 SM90 decode 调整 launch 参数（`num_stages=2, num_warps=4`），并新增一批 Gemma 4 几何形状的测试（prefill/decode/mixed/SWA/MTP/padded）。核心优化在 Triton kernel 的配置选择逻辑。
- **新手概念课堂**：Triton kernel 像流水线工厂，`num_warps` 是工人数，`num_stages` 是流水线级数。不同产品（head_dim=512 vs 256）需要不同工人配置才不浪费。
- **对你有什么影响**：跑 Gemma 4 这类大 head_dim + 滑动窗口模型时，decode 速度提升，测试覆盖也更全（包括 seq_len=0 的 padded 边界）。

### 4. [Perf][RL] Support LoadPlan in-place GPU scatter for sparse_nccl weight transfer (#73265)
- **代码层面**：改 `docs/training/weight_updates/engines/nccl.md` 和 `tests/distributed/test_weight_transfer.py`。新增 `use_load_plan=True` 选项，配合 checkpoint metadata 构建 `LoadPlan`，把收到的稀疏权重直接 scatter 到 rank-local 存储，跳过全量 checkpoint 张量 staging。
- **新手概念课堂**：原来更新权重像"整箱搬运"（O(N) staging），现在像"按地址投递"（只搬变化的元素）。但前提是权重没被重排/量化过，否则地址对不上，会静默写坏。
- **对你有什么影响**：RL 训练时权重更新更快、显存峰值更低。但文档明确警告：用了 FlashInfer/AITER/量化后端就不能用这个模式，否则权重会悄悄损坏。

### 5. [CPU][MoE] Apply top-k weights in float32 in the FP8 W8A16 / MXFP4 fused MoE (#71108)
- **代码层面**：改 `csrc/cpu/sgl-kernels/moe.h` 和 `moe_fp8.cpp`。新增 `weighted_sum_stub`，用 `at::vec::fmadd` 在 float32 里做 top-k 加权累加；stage 2 的 `copy_mul_stub` 改成 `copy_stub`（不再乘权重），权重乘法挪到 stage 3。
- **新手概念课堂**：就像做菜时先把调料称好（fp32 累加）再下锅，而不是边炒边撒（低精度累加）。融合乘加（FMA）既快又准。
- **对你有什么影响**：CPU 上跑 FP8/MXFP4 MoE 模型时，输出精度更高，不会因为权重累加精度低而掉点。

### 6. [Bugfix][Mooncake] Resolve the kernel block split per KV cache group (#67830)
- **代码层面**：改 `tests/v1/kv_connector/unit/test_mooncake_connector.py` 及 Mooncake connector 代码。`_physical_blocks_per_logical_kv_block` 从标量改成按 group 的列表；新增双 attention group 的测试配置。
- **新手概念课堂**：不同 KV cache group（比如不同层）可能有不同的 block 切分方式。原来用"一个全局值"套所有组，就像用同一个鞋码给所有人买鞋。
- **对你有什么影响**：多 attention group 的模型（如混合架构）用 Mooncake KV 传输时不再算错 block 映射，避免传输错位。

### 7. [Bugfix][EC] Free Mooncake receive slots of requests that finish unscheduled (#72012)
- **代码层面**：改 `tests/v1/ec_connector/unit/test_mooncake_unscheduled_loads.py`（新增）和 scheduler 代码。`complete_load` 从按 hash 改成按 transfer id；新增 `_needed_by`/`_needs`/`_dropped` 状态追踪，请求未调度就结束时释放接收缓冲槽位。
- **新手概念课堂**：接收缓冲区像快递柜，每个到达的 embedding 占一格。请求提前取消时如果不清空，柜子会被占满，后续请求进不来。
- **对你有什么影响**：EC（encoder cache）场景下，请求被取消或提前结束时不再泄漏接收槽位，长期运行不会因为槽位耗尽而卡住。

### 8. [Bugfix][Model] Initialize marker embeddings for Qwen3.5 encoder-only pruning (#73785)
- **代码层面**：改 `vllm/model_executor/models/qwen3_5.py`。在 `Qwen3_5ForConditionalGeneration.__init__` 里加 `self._init_marker_embed_tokens(...)`；测试扩展到 Qwen3.5 和 MTP 层的权重映射。
- **新手概念课堂**：视频剪枝后，时间戳和视觉标记 token 的 embedding 也会被保留，encoder-only 模式必须初始化这些"标记词"的 embedding，否则查表时是空的。
- **对你有什么影响**：Qwen3.5 用 `mm_encoder_only=True` + `video_pruning_rate` 时，输出和完整模型一致，不会因为标记 embedding 缺失而乱码。

### 9. [Attention][MLA] Add NVFP4 KV cache for dense MLA with FlashInfer Cake decode (#63203)
- **代码层面**：改 `csrc/cache_kernels.cu` 等多处。`concat_and_cache_mla` 支持 `kv_cache_dtype == "nvfp4"`，新增 `scale` 参数；`cp_gather_and_upconvert_nvfp4_kv_cache` 新增 `kv_cache_dtype` 和 `scale` 参数；SM100 检查放宽到同时支持 `nvfp4_ds_mla` 和 `nvfp4`。
- **新手概念课堂**：MLA（Multi-head Latent Attention）把 KV 压成低秩表示，NVFP4 再把每个数压到 4bit。就像压缩包套压缩包，但需要额外的 scale 记录"解压比例"。
- **对你有什么影响**：dense MLA 模型（如 DeepSeek 系列）可以用 NVFP4 KV Cache，长上下文显存占用大幅下降，配合 FlashInfer Cake decode 保持速度。

### 10. [CPU][Zen] Serve MXFP4 checkpoints through zentorch (#64429)
- **代码层面**：改 `.buildkite/hardware_tests/cpu.yaml`、`zen.yaml` 和新增 `vllm/model_executor/kernels/linear/mxfp4/zentorch.py`。ZENTORCH_VERSION 从 2.14.0.3 升到 2.14.0.4，新增 MXFP4 kernel 和测试。
- **新手概念课堂**：MXFP4 是 AMD 的 4bit 浮点格式，zentorch 是 AMD 为 Zen CPU 做的算子库。就像给特定型号的发动机配专用零件。
- **对你有什么影响**：AMD Zen CPU 上可以直接跑 MXFP4 量化模型，不用再转成其他格式，CPU 推理的模型选择更多。

### 11. [MM] Support mm_device_do_normalize for ERNIE-4.5-VL (#73308)
- **代码层面**：改 `docs/design/mm_processing.md`、`tests/config/test_multimodal_config.py`，新增 `test_ernie45_vl.py`。ERNIE-4.5-VL 加入 `mm_device_do_normalize` 支持列表；新增对 `image_mean`/`image_std`/`rescale_factor` 覆盖的警告测试。
- **新手概念课堂**：`mm_device_do_normalize` 把图像归一化从 CPU 挪到 GPU 做，省掉一次数据搬运。就像把洗菜从厨房挪到灶台边，少走一趟路。
- **对你有什么影响**：ERNIE-4.5-VL 多模态推理更快；如果你手动覆盖了归一化参数，会收到警告提示可能与 GPU 归一化冲突。

### 12. [MM] Support mm_device_do_normalize for the SigLIP2 NaFlex family (#73662)
- **代码层面**：改 `docs/design/mm_processing.md`，新增 `test_lfm2_vl.py`、`test_phi.py`。LFM2-VL、Phi-4-reasoning-vision 加入支持列表，新增 PPL 对比测试。
- **新手概念课堂**：SigLIP2 NaFlex 是一种支持动态分辨率的视觉编码器。GPU 归一化让它和文本处理流水线更紧凑。
- **对你有什么影响**：LFM2-VL 和 Phi-4-reasoning-vision 多模态推理加速，且 PPL 测试保证归一化在 GPU 上做和 CPU 上做结果一致。

### 13. [ROCm][Disagg][CI] Add GLM-5.3 MXFP4 and Kimi-K3.1-Pro to MoRIIO model catalog (#72607)
- **代码层面**：改 `.buildkite/amd-disagg/models.yaml` 和 `pipeline-disagg.yaml`。新增 GLM-5.3-Quark-MXFP4-AttnFP8 和 Kimi-K3.1-Pro 的 PD 分离配置（TP8/EP 参数、KV cache 大小、cudagraph 模式）。
- **新手概念课堂**：PD 分离（Prefill-Decode disaggregation）是把"读 prompt"和"生成 token"放到不同机器上，各干各的最擅长的事。MoRIIO 是 AMD 的 KV 传输框架。
- **对你有什么影响**：AMD MI350 上跑这两个大模型的 PD 分离有了官方 CI 配置参考，部署时可以照抄参数。

### 14. [KV Offload] Make tiering lookup read-only and admit promotions against shared primary space (#74371)
- **代码层面**：改 `tests/v1/kv_connector/unit/offloading_connector/test_events.py`、`test_scheduler.py` 及 scheduler 代码。`make_req_context` 签名改为接受参数；新增 `test_refused_commit_loads_the_primary_tier_hit`，验证 commit 被拒时回退到主 tier 命中。
- **新手概念课堂**：分层存储像图书馆：主 tier 是书架（快但小），次 tier 是仓库（慢但大）。查找（lookup）应该只读不改状态，提升（promotion）要从仓库搬书到书架，得先确认书架有位置。
- **对你有什么影响**：KV offload 分层存储在并发场景下更稳定，不会因为查找时误改状态或提升时抢空间导致数据错乱。

### 15. [Bugfix][EPLB] Relocate expert when all underfilled GPUs hold target in lpt_2d._plan_layer (#75078)
- **代码层面**：改 `vllm/distributed/eplb/policy/lpt_2d.py`，新增 `_relocate_for` 函数。当所有未满 GPU 都持有目标专家时，从"满卡但没持有该专家"的 GPU 挪一个专家到未满卡，腾出槽位。新增两个测试覆盖倾斜负载和放置不变量。
- **新手概念课堂**：就像搬家具进房间，如果所有有空位的房间都已经有这把椅子，就得先把某个房间的别的家具挪到有空位的房间，腾出地方。
- **对你有什么影响**：MoE 模型在极端倾斜负载下做 EPLB 重排不再崩溃（原来会溢出到 GPU -1），专家放置始终合法。

### 16. [Feature][KV Offload][ROCm] Add hipFile backend to FSOffloadingSpec (#71409)
- **代码层面**：改 `docs/features/kv_offloading_usage.md`，新增 `tests/v1/kv_offload/fs/test_direct_io_worker.py` 和 `vllm/v1/kv_offload/fs/hipfile/` 模块。`fs_backend` 新增 `hipfile` 选项，新增 `hipfile_max_io_threads` 参数；启动时 round-trip 一个 KV block 验证 direct path。
- **新手概念课堂**：direct storage 让 GPU 直接读写 NVMe，不经过 CPU 内存中转。hipFile 是 AMD 版的 GPUDirect Storage。就像快递直接从仓库送到你家，不用在小区门口中转。
- **对你有什么影响**：AMD GPU 用户可以把 KV Cache 卸载到本地 NVMe，长上下文推理的显存压力缓解，且启动时会验证 direct path 是否真的生效（不会静默回退到慢速 POSIX I/O）。

### 17. [Frontend] Unify chat template kwargs resolution across entrypoints (#74852)
- **代码层面**：改多个 entrypoint 测试（anthropic/cohere/generate/render）及 `BaseRenderer.resolve_chat_params`。统一 `chat_template_kwargs` 的解析逻辑，`add_generation_prompt`/`continue_final_message` 等字段在所有入口有一致行为。
- **新手概念课堂**：不同 API 入口（OpenAI、Anthropic、Cohere）原来各自处理 chat template 参数，就像不同分店用不同菜单。现在统一成一套规则。
- **对你有什么影响**：通过不同 API 入口发同样的请求，得到的 chat template 渲染结果一致，不会因为入口不同而行为漂移。

### 18. [Perf][Core][KV Connector] Sort allocated KV blocks in ascending order when KV connector is enabled (#74129)
- **代码层面**：改 `vllm/v1/core/block_pool.py`。`get_new_blocks` 返回前按 `block_id` 升序排序（`ret.sort(key=_GET_BLOCK_ID)`），测试里验证分配顺序从 `[5,4,6,...]` 变成 `[1,2,3,...]`。
- **新手概念课堂**：KV 传输时，连续的 block 可以合并成一个大传输（coalesce）。如果分配的 block 是 `[1,2,3]` 就能一次传，`[5,4,6]` 就得传三次。
- **对你有什么影响**：开启 KV connector（P/D 分离、KV offload）时，KV 传输更高效，减少小包传输开销。注意这改变了 eviction 顺序的测试预期，但注释说明"不改变被淘汰的 victim"。

### 19. [Bugfix][ROCm][MoRIIO] WRITE: select sliding-window prompt spans with speculative decoding (#73566)
- **代码层面**：改 `tests/v1/kv_connector/unit/moriio/` 下多个测试，新增 `test_moriio_write_spec_swa.py`。原来 MoRIIO + 投机解码在滑动窗口模型上直接报错（fail closed），现在无 Mamba 时可以工作；有 Mamba 的混合模型仍然拒绝。
- **新手概念课堂**：滑动窗口模型只看最近 N 个 token，投机解码一次生成多个 token。WRITE 模式要把 prefill 的保存列表和 decode 的通知列表对齐，滑动窗口下两边裁剪的 span 必须一致。
- **对你有什么影响**：DeepSeek-V4.1 这类"压缩 KV 全注意力 + 滑动窗口 MLA"的模型，在 MoRIIO WRITE + 投机解码下可以正常工作，不再被一刀切拒绝。

### 20. [Bugfix][Model] Pin Beam Triton reduction configs under VLLM_BATCH_INVARIANT=1 (#72734)
- **代码层面**：改 `vllm/models/beam/amd/attention_ops.py`、`dflash2_conv_ops.py` 和 nvidia 对应文件。在 `beam_qk_norm_rope` 和 `conv_residual_norm` 里，当 `envs.VLLM_BATCH_INVARIANT` 为真时固定 `tile/warps` 配置（如 `num_warps = 8`），不随 batch 大小变化。
- **新手概念课堂**：Triton kernel 的并行归约顺序随 `num_warps` 变化，batch 大小一变配置就变，浮点加法顺序变，结果就漂。固定配置让归约树形状不变，保证批不变性。
- **对你有什么影响**：开启 `VLLM_BATCH_INVARIANT=1` 做 RL 训练或可复现实验时，Beam 模型的输出不再随 batch 组成变化，梯度更干净。代价是可能牺牲一点非不变模式下的性能。

## sglang
## 💡 今日关键词

- **关键词：FlashInfer 自动调优（Autotune）缓存管理**
  - **一句话通俗解释**：GPU 上的算子跑多快，跟参数组合（tactic）有关，FlashInfer 会自动试出最快组合并缓存下来，供下次启动直接复用。
  - **为什么社区在关注**：这次提交让"关闭缓存复用"时也走新目录而不是污染旧缓存，说明自动调优已经从"能用"进入"可运维、可复现"阶段。
  - **对新手意味着什么**：如果你在学推理引擎性能调优，理解"tactic 缓存"是理解 CUDA kernel 自动选型的第一课，也是面试高频题。

- **关键词：异构硬件适配（Intel XPU / Ascend NPU）**
  - **一句话通俗解释**：同一套推理框架要同时跑在 NVIDIA、Intel、华为昇腾等不同芯片上，需要为每种芯片写专门的注意力后端和算子路径。
  - **为什么社区在关注**：今天 20 个 commit 里有 8 个跟 Intel BMG（Arc B 系列）或昇腾 NPU 相关，说明多芯片支持是当下最活跃的战场。
  - **对新手意味着什么**：懂一种非 CUDA 平台的适配，在国产芯片/边缘推理方向是稀缺技能。

- **关键词：结构化输出 / 语法约束（Grammar Constraint）**
  - **一句话通俗解释**：让大模型输出必须符合 JSON Schema、正则或 EBNF 语法，而不是自由发挥。
  - **为什么社区在关注**：今天有 commit 把"工具调用约束"跨请求缓存起来、把语法匹配批量化，说明结构化输出已经从"正确"进入"高并发下也要快"。
  - **对新手意味着什么**：这是 agent / function calling 的底层能力，学懂 xgrammar 匹配器能让你在 AI 应用工程里更有竞争力。

- **关键词：投机解码（Speculative Decoding）**
  - **一句话通俗解释**：先用便宜的方法（如 n-gram 查表）猜几个 token，再让大模型一次性验证，加速生成。
  - **为什么社区在关注**：今天昇腾 NPU 首次支持 NGRAM 投机解码，DFLASH 修复了滑动窗口 KV 的图捕获问题，说明投机解码正在跨平台普及。
  - **对新手意味着什么**：投机解码是当前推理加速最实用的技术之一，值得从 NGRAM 这种"无需额外模型"的简单版本入手。

- **关键词：LoRA 适配层（Adapter）**
  - **一句话通俗解释**：不改动大模型权重，只挂一个小的低秩矩阵（LoRA）来微调模型行为。
  - **为什么社区在关注**：DeepSeek-V4.1 的注意力、压缩器和 MoE 全部支持 LoRA，说明 LoRA 正从"简单线性层"向"复杂架构全链路"扩展。
  - **对新手意味着什么**：LoRA 是低成本定制模型的主流方案，理解 MoE 里的 LoRA 布局（shared vs per-expert）是进阶必修。

## 🧪 重要知识点 & 动手实验

- **知识点 1：GPU 算子自动调优与缓存（FlashInfer Autotune）**
  - **是什么**：同一算子（如 attention）有多种实现参数组合（tactic），自动调优会实测每种组合并缓存最快的那一个，下次启动直接读取。
  - **为什么重要**：不缓存会导致每次启动都重新试一遍，启动慢；缓存目录管理混乱会导致多个进程互相覆盖，出现"时快时慢"的诡异现象。
  - **动手试试**：先看环境变量文档，再观察缓存目录结构。
    ```bash
    # 查看 SGLang 缓存目录结构（默认在 ~/.cache/sglang）
    ls -R ~/.cache/sglang/flashinfer/autotune/ 2>/dev/null | head -50

    # 启动时关闭缓存复用，观察是否生成 runs/<rank>.<timestamp>.<uuid>/ 目录
    SGLANG_FLASHINFER_AUTOTUNE_CACHE=0 python -m sglang.launch_server \
      --model-path meta-llama/Llama-3.1-8B-Instruct --port 30000
    ```
  - **预期结果**：看到 `managed/<model key>/runs/` 下出现带时间戳和 UUID 的新目录，而原来的 canonical 缓存目录保持不变。说明你理解了"关闭复用 = 写新目录、不污染旧缓存"的设计。

- **知识点 2：滑动窗口注意力（Sliding Window Attention）与 CUDA Graph 的冲突**
  - **是什么**：滑动窗口注意力只关注最近 N 个 token，用于省显存；CUDA Graph 是把一次前向固化成一个图来减少启动开销。
  - **为什么重要**：图捕获时如果某个层需要"每批次动态生成的写位置 ID"，图里没有这些 ID 就会写错 KV，导致结果错误。今天 commit 2 就是修这个坑。
  - **动手试试**：读代码理解判断逻辑，然后跑单元测试。
    ```bash
    # 运行 DFLASH 辅助图 runner 的单元测试
    cd sglang
    python -m pytest test/registered/unit/spec/test_dflash_aux_graph_runner.py -v

    # 查看关键判断函数
    grep -n "_draft_writes_window_kv" -A 12 \
      python/sglang/srt/speculative/dflash_worker_v2.py
    ```
  - **预期结果**：测试通过，且能看到 `_draft_writes_window_kv` 遍历 layer router，发现非 plain 且非 owner 的层就返回 True，从而跳过图捕获并打日志。

- **知识点 3：结构化输出的语法约束缓存（Tool Call Constraint Cache）**
  - **是什么**：把工具调用的 JSON Schema 序列化成字符串并缓存，避免每个请求都重新 `model_dump()` + 序列化。
  - **为什么重要**：高并发下，一个 177 个工具的大 schema 序列化一次约 1 MiB，不缓存会拖慢每个请求；缓存又必须限制内存（今天设了 64 MiB 上限）。
  - **动手试试**：写个小脚本模拟缓存命中。
    ```python
    from sglang.srt.entrypoints.openai.tool_call_constraint_cache import (
        ToolCallConstraintCache, tool_call_constraint_key
    )
    cache = ToolCallConstraintCache(max_entries=256, max_bytes=64 << 20)
    # 构造一个约束并缓存
    key = tool_call_constraint_key(("structural_tag", {"type": "json_schema"}))
    print("key:", key)
    # 观察命中/未命中行为（具体 API 以仓库为准）
    ```
  - **预期结果**：能构造出缓存 key，理解"按约束内容哈希 → 命中直接返回字符串"的机制。

- **知识点 4：量化 MoE 的激活函数与 SwiGLU 裁剪（LoRA + MoE）**
  - **是什么**：SwiGLU 是门控激活（`silu(gate) * up`），量化推理时常对 gate/up 做数值裁剪（clamp）防溢出；LoRA 增量也要在裁剪前合并。
  - **为什么重要**：今天 commit 14 的 Triton kernel 把 `SWIGLU_LIMIT` 传进激活函数，如果 LoRA 增量在裁剪后才加，结果会跟非 LoRA 路径不一致，导致精度问题。
  - **动手试试**：读 kernel 注释并跑一个最小对比。
    ```python
    import torch
    from sglang.kernels.ops.lora.moe.activation_delta import act_delta
    gate = torch.randn(4, 128, dtype=torch.float32)
    up = torch.randn(4, 128, dtype=torch.float32)
    out = act_delta(gate, up, activation="silu", swiglu_limit=7.0)
    print(out.shape, out.dtype)
    ```
  - **预期结果**：输出形状正确，且你能指出 `apply_activation` 里先 clamp 再算 SiLU 的顺序——这正是本次修复的核心。

- **知识点 5：NPU 上的投机解码（NGRAM）与同步调度**
  - **是什么**：NGRAM 投机解码从历史 token 里查 n-gram 匹配来猜后续 token，不需要草稿模型；NPU 上用同步调度 + 分页全掩码注意力验证不规则树。
  - **为什么重要**：NPU 生态的图捕获/掩码机制和 CUDA 差异大，不理解"固定地址掩码缓冲区 + 图外 CPU 查表"的分工，会踩到数值不一致的坑。
  - **动手试试**：按文档命令启动（需昇腾环境）。
    ```bash
    python3 -m sglang.launch_server \
      --model-path /path/to/Qwen3-0.6B \
      --device npu \
      --attention-backend ascend \
      --speculative-algorithm NGRAM \
      --speculative-num-draft-tokens 12 \
      --speculative-ngram-max-bfs-breadth 10 \
      --speculative-ngram-match-type BFS
    ```
  - **预期结果**：服务能启动并输出加速后的 token；若报错缺少 `sgl-kernel-npu`，说明你需要更新 NPU kernel 包——这也是文档强调的依赖。

## 🔥 重要更新

- **Commit 14（DeepSeek-V4.1 LoRA 全链路支持）**：注意力、压缩器、MoE 都能挂 LoRA，且明确 shared vs per-expert 布局语义，是 MoE 微调能力的大扩展，影响所有 DeepSeek 系列 LoRA 用户。
- **Commit 18（昇腾 NPU 支持 NGRAM 投机解码）**：首次在 NPU 上支持 MHA/MLA 的 NGRAM 解码，含外部语料 SAM 加载，是国产芯片推理加速的重要一步。
- **Commit 16（FlashInfer SM107 MegaMoE W4A4 MXFP4）**：新增 SM107 上 FP4 专家 MoE 路径并允许 DP attention 下的 SWA bounded replay 自动启用，直接影响 Blackwell 新卡性能。
- **Commit 19（回滚 XPU 图支持）**：XPU 的 breakable prefill 图和 context-aware decode 图被整体回滚，说明该功能有严重回归，XPU 用户暂时只能退回 `full` 后端。

## 📋 逐条解读

### 1. [Feat] flashinfer-autotune: Tune into a fresh managed v2 store when cache reuse is off (#58596)
- **代码层面**：改 `flashinfer_autotune.py`，把"关闭缓存复用"的分支从"返回 False 走 JSON 文件"改成"返回 `managed/<model>/runs/<rank>.<timestamp>.<uuid>/` 新目录"；新增 `_autotune_run_id()` 保证进程内所有查询指向同一目录；`runtime_context.py` 的 `Resources` 加 `flashinfer_autotune_run_id` 字段；同步更新环境变量文档。
- **新手概念课堂**：就像给实验记录本编号——正常模式复用旧记录本（canonical），关闭复用时开一本带日期和随机码的新记录本，旧本子不撕页，方便事后对比。
- **对你有什么影响**：设 `SGLANG_FLASHINFER_AUTOTUNE_CACHE=0` 时，你能在缓存目录里找到本次调优的独立结果，方便排查"为什么这次跑得慢"。

### 2. [Fix] dflash: Skip aux graph capture for drafts that write sliding-window KV (#57432)
- **代码层面**：`dflash_worker_v2.py` 新增 `_draft_writes_window_kv()`，遍历 KV layer router，若发现非 plain 且非 owner 的层（即滑动窗口子池）返回 True；`_init_aux_graph_runner` 里据此跳过图捕获并打日志。测试文件新增 `window` 参数构造带窗口层的 worker。
- **新手概念课堂**：图捕获像是把一段流程录成"录像"反复播放；但滑动窗口层每次要写"第几个位置"，这个位置是每批次动态的，录像里没有，硬播就会写错地方——所以这类层不能进录像。
- **对你有什么影响**：用 DFLASH 草稿模型且带滑动窗口注意力时，不再出现静默的 KV 写错位问题，而是直接跳过图捕获（略慢但正确）。

### 3. [Fix] tools: Restrict artifact loading and copy model files without a shell (#58583)
- **代码层面**：`incident_artifact_tool.py` 把 `pickle.load` 换成 `safe_pickle_load`；多个调优/benchmark 脚本给 `torch.load` 加 `weights_only=True`；`model_truncator.py` 用 `shutil.copy2/copytree` 替代 `os.system("cp -rf ...")`，并检查输出目录不能嵌在源目录里。
- **新手概念课堂**：`pickle` 和 `torch.load` 默认能执行任意代码，加载不可信文件等于给了对方执行权；`weights_only=True` 就是"只读张量，不许带可执行代码"。用 `os.system` 拼 shell 命令则有路径注入风险。
- **对你有什么影响**：加载第三方 .pt/.pkl 文件更安全；模型截断工具在路径含空格或特殊字符时不再出错。

### 4. [Feat] qwen4-exp: Add local and auto/manual remote Engram storage (#47673)
- **代码层面**：Engram 存储文档大改，新增 `deepep_rdma` 远程后端说明：`--hi-engram-config '{"backend":"deepep_rdma","assignment":"auto","group_size":2}'`，支持 auto（按注册顺序分组）和 manual（指定 `group_id`/`shard_id`）；复用 `MOONCAKE_MASTER` 和 `NCCL_IB_HCA` 配置；SGLang 自动注入 caller_id、num_callers、max_lookup_rows 等字段。
- **新手概念课堂**：Engram 是"n-gram 哈希记忆表"，像给模型配一个超大号字典；本地存储是字典放本机内存，远程存储是把字典分片放到多台机器、按 RDMA 网络读取，省显存但依赖网络。
- **对你有什么影响**：跑 Qwen4-exp 且显存紧张时，可以把 Engram 表放到远程存储节点，腾出 HBM 给 KV 缓存。

### 5. [Perf] [NPU] attention: Capture DeepSeek V4.1 DSpark verify metadata in NPUGraph (#54913)
- **代码层面**：`ascend_dsv4_backend.py` 把 verify 行元数据写入抽成 `_write_dsv41_verify_rows`；新增 `init_forward_metadata_in_graph` 在图内刷新位置/缓存槽/页表；`_clear_graph_dsv41_verify_metadata` 在 `dsv41_verify_metadata_in_graph` 标志下提前返回，让图自己重算。
- **新手概念课堂**：验证阶段（verify）要检查草稿模型猜的多个 token，元数据（哪些位置、哪些 KV 槽）原本在 CPU 算好传进去；现在挪进图里用固定地址缓冲重算，省掉每步的 CPU→NPU 搬运。
- **对你有什么影响**：昇腾 NPU 上跑 DeepSeek V4.1 的投机验证更快，且 padding 行和空闲行的长度语义更准确。

### 6. [Perf] glm47: Reduce full-assistant grammar overhead via batched masks, thinking fast path, and shared metadata (#40970)
- **代码层面**：`base_grammar_backend.py` 新增 `wrap_full_assistant_grammar` 钩子，对 `full_assistant_ebnf` 类型包装；`xgrammar_backend.py` 引入 `BatchGrammarMatcher`（批量匹配）、`XGRAMMAR_BATCH_MIN_SIZE=16`、`XGRAMMAR_BATCH_MAX_THREADS=4`，并接入 `glm47_thinking_grammar_prefix` 提供思考模式快路径。
- **新手概念课堂**：语法约束是"每个 token 生成前都要过一遍语法检查"；批量匹配就是把多个请求的检查合并成一次调用，减少 Python 层和 C++ 层来回切换的开销。
- **对你有什么影响**：GLM-4.7 全助手模式（带思考 + 工具调用）在结构化输出场景下延迟明显降低。

### 7. [Doc] [Intel] cookbook: add validated BMG recipes for Llama-3.1-70B and Llama-3.3-70B (#56774)
- **代码层面**：`llama31-deployment.jsx` 重构选择逻辑：新增 `normalizeSelection` 统一约束硬件/量化/优化组合；BMG 从"只允许 8b + instruct"放宽到"允许 70b、允许 instruct 之外的类别"，量化只禁 fp8。
- **新手概念课堂**：cookbook 是"官方验证过的启动配方"，JSX 是交互式文档组件；这次是把"BMG 只能跑小模型"的限制改成"能跑 70B"。
- **对你有什么影响**：用 Intel Arc B 系列 GPU 跑 Llama-70B 时，文档会给出已验证的启动命令。

### 8. [Perf] openai: Cache the serialized tool-call constraint across requests (#47018)
- **代码层面**：`protocol.py` 的 `ToolCallConstraint` 类型允许 `structural_tag` 的值是 `str`（已序列化）；`serving_chat.py` 新增 `_tool_call_constraint` 方法，用 `ToolCallConstraintCache`（256 条 / 64 MiB 上限）缓存序列化结果，命中直接复用。
- **新手概念课堂**：工具调用的 schema 是"每次请求都可能重复的固定字符串"，缓存它就像把常点菜谱提前抄好，不用每次都重新写一遍。
- **对你有什么影响**：同一工具集的高并发请求下，工具调用约束的序列化开销大幅降低。

### 9. [Doc] [Intel] cookbook: Add BMG configs for EmbeddingGemma, ERNIE-4.5, GLM, GPT-OSS, Laguna-XS.2, LLaDA-2.1 (#56775)
- **代码层面**：多个 cookbook mdx 新增"Intel Arc Pro B-Series GPUs (BMG)"小节，给出 `--device xpu --attention-backend intel_xpu` 启动命令；`ernie-45-deployment.jsx` 给 300B 在 `arc_b` 下加 `disabled`。
- **新手概念课堂**：BMG 是 Intel 新一代 GPU 代号（Battlemage）；cookbook 里每加一个硬件小节，就意味着官方在该硬件上跑通了该模型。
- **对你有什么影响**：用 Intel Arc B 系列跑这些模型时，直接照抄文档命令即可。

### 10. [Doc] [Intel] cookbook: Add BMG configs for LiquidAI LFM2.5 and LFM3 (#56776)
- **代码层面**：`lfm2.5.jsx` 把 `arc_b` 的四个 cell 从 `verified: false` 改成 `true`，并补上 `--trust-remote-code`、`--tp 1`、`--tool-call-parser lfm2`、以及 8b-a1b 的 `--reasoning-parser qwen3`；注意力轴在 `arc_b` 下隐藏。
- **新手概念课堂**：`verified: true` 是"官方实测通过"的标记，从 false 变 true 意味着配置被真正验证过。
- **对你有什么影响**：LFM2.5 在 BMG 上跑通并支持工具调用解析，可直接用于 agent 场景。

### 11. [Doc] [Intel] cookbook: Add BMG configs for IFM Jais-3, K2-Horizon, IBM Granite-4.2 (#56777)
- **代码层面**：`jais-3.jsx` 把 `arc_b` 加入 `supportedHardware`，在 `arc_b` 下隐藏 attention/moe/speculative/pdDisagg/hicache 面板，并新增 0.9b 等 BMG cell（含 `--reasoning-parser k2_horizon`）。
- **新手概念课堂**：`showWhen` 控制 UI 上哪些选项可见——在 BMG 上隐藏 MoE/PD 分离等面板，是因为这些特性在 BMG 上未验证或不支持。
- **对你有什么影响**：BMG 上跑 Jais-3 时界面不会给出不支持的选项，减少误配。

### 12. [Doc] [Intel] cookbook: Add BMG configs for Ornith-1.0/1.5, Laguna-XS-2.1, Ling-3.0-Tiny (#56778)
- **代码层面**：`ornith-1.0.jsx` 加入 `arc_b` 硬件项，`runModes` 在 `arc_b` 下只保留 `python`（不提供 docker），新增 35b bf16（TP4）和 fp8（TP2）两个已验证 cell；`ling-3.0-tiny.jsx` 把两个 BMG cell 标为 verified。
- **新手概念课堂**：`runModes` 是启动方式（python 直接跑 vs docker 容器），BMG 只给 python 说明容器镜像还没准备好。
- **对你有什么影响**：BMG 上跑 Ornith-35B 有明确的多卡 TP 配方可抄。

### 13. [Doc] [Intel] cookbook: Add BMG configs for Qwen3.8-27B, Wan-Animate-2, Qwen-Image-2.1 (#56779)
- **代码层面**：`qwen-image-2.1.jsx` 把 `arc_b` 加入 supportedHardware，新增 `arc_b-2-tp` 拓扑（2 卡 TP=2，resident），`autoTopology` 对 `arc_b` 双卡自动选 TP2；`flux.jsx` 去掉 BMG 上多余的 offload 参数；测试里 verified 配方数从 7 改成 8。
- **新手概念课堂**：`autoTopology` 是"根据硬件自动选并行策略"，`resident` 是"所有组件常驻显存"，`offload` 是"部分组件放 CPU 内存"。
- **对你有什么影响**：BMG 双卡跑 Qwen-Image 2.1 会自动选 TP2 常驻，不再需要手动加 offload 参数。

### 14. [Feat] lora: Support DeepSeek-V4.1 attention, compressor and MoE adapters (#58356)
- **代码层面**：`activation_delta.py` 的 `apply_activation` 增加 `SWIGLU_LIMIT` 参数，先对 gate/up 做 clamp 再算 SiLU；`_act_delta_kernel` 把 LoRA 增量合并后再调激活；文档更新 `--experts-shared-outer-loras` 语义（从"强制/自动检测"改为"要求/推断，热加载必须匹配"）。
- **新手概念课堂**：MoE 的 LoRA 有两种布局——shared（所有专家共用一个低秩矩阵，省显存）和 per-expert（每个专家独立，表达力强）。`expert_dim=1` 就是 shared。
- **对你有什么影响**：DeepSeek-V4.1 的 LoRA 微调现在覆盖注意力、压缩器、MoE 全链路；热加载 LoRA 时必须和已选布局一致，否则报错。

### 15. [Fix] [Intel] mla: Use the bf16 upcast bmm for fp8 w_kc/w_vc on XPU (#58615)
- **代码层面**：`forward_mla.py` 两处 `if _is_cpu:` 改成 `if _is_cpu or _is_xpu:`，让 XPU 在 `w_kc`/`w_vc` 是 fp8 时走 bf16 上采样 + `torch.bmm`，而不是调用 CUDA 专用的 `bmm_fp8`。
- **新手概念课堂**：`bmm_fp8` 是 flashinfer 的 CUDA kernel，XPU 上没有；上采样成 bf16 再算虽然慢一点但能跑通，是典型的"跨平台降级路径"。
- **对你有什么影响**：Intel XPU 上跑 MLA（DeepSeek 系列）不再因调用 CUDA kernel 而报错。

### 16. [Perf] [NVIDIA] flashinfer_megamoe: SM107 MegaMoE for W4A4 MXFP4, and decoder SWA bounded replay under DP attention (#51629)
- **代码层面**：`deepseek_v4_hook.py` 允许 `moe_a2a_backend` 为 `flashinfer_megamoe` 时自动启用 SWA bounded replay；`exec_.py` 更新 `enable_w4a4_mxfp4_megamoe` 说明；`moe_hook.py` 新增 `validate_flashinfer_megamoe_w4a4`，要求 FP4 专家 checkpoint 且 SM107 GPU。
- **新手概念课堂**：MegaMoE 是把 MoE 的专家计算融合成一个大 kernel 的优化；W4A4 是权重和激活都量化到 4 位，MXFP4 是一种 FP4 格式；SM107 是 NVIDIA 新架构。
- **对你有什么影响**：Blackwell SM107 卡上跑 FP4 专家模型可以开 `--enable-w4a4-mxfp4-megamoe` 获得更快 MoE；DP attention 下 SWA bounded replay 也能自动启用。

### 17. [Refactor] kernels: Share Gemma and RoPE launch logic and linear attention test fixtures (#58922)
- **代码层面**：`rope.py` 的 `apply_rotary_emb_triton` 把 `batch_size/n_heads/rope_dim` 提取到分支外，简化 `grid` 计算，去掉重复的 `positions is not None` 分支代码；同时重构 Gemma kernel 和线性注意力测试 fixture 共享逻辑。
- **新手概念课堂**：重构是"行为不变、代码更清晰"；这里把两处重复的维度计算合并，减少出错面。
- **对你有什么影响**：无直接功能变化，但 RoPE 相关代码更易读，后续修 bug 更安全。

### 18. [Feat] [NPU] speculative: support NGRAM decoding for MHA and MLA (#43996)
- **代码层面**：文档新增 NPU 上 NGRAM 的完整说明：支持 MHA/GQA（BSH attention）和 dense MLA（latent+RoPE TND），要求更新 `sgl-kernel-npu`，NPU 用同步调度，图路径更新固定地址掩码缓冲；新增外部语料 SAM 参数（`--speculative-ngram-external-corpus-path` 等）；不支持滑动窗口/线性注意力/sparse MLA 等。
- **新手概念课堂**：NGRAM 投机解码像"查字典猜下一个词"，不需要草稿模型；SAM（后缀自动机）是从外部语料里建索引来加速查找；MLA 是 DeepSeek 的多头潜在注意力。
- **对你有什么影响**：昇腾 NPU 上现在可以用 NGRAM 加速 MHA/MLA 模型，无需额外草稿模型；MLA 图回放有已知数值差异，需要精确对比时设 `ASCEND_USE_FIA=true` 或 `--disable-decode-cuda-graph`。

### 19. [Revert] Revert "[Fix] [XPU] graph: Complete prefill full/breakable graph and context-aware decode graph support on XPU" (#58937)
- **代码层面**：删除 `breakable_xpu_graph_backend.py` 整个文件；`platform_hook.py` 从"报错"改回"警告并禁用不支持的 decode 后端"；文档 XPU 表格去掉"context-aware variants"和"segmented graph"描述。
- **新手概念课堂**：revert 是"撤销之前的改动"；breakable graph 是把一次前向切成多段分别捕获，用于 prefill 这种变长场景；回滚说明该功能引入严重回归。
- **对你有什么影响**：Intel XPU 用户暂时不能用 breakable prefill 图和 context-aware decode 图，只能用 `full` 后端；如已升级到含该功能的版本，建议回退或等修复。

### 20. [Fix] release: Update stale install pins when the primary page is current (#58462)
- **代码层面**：`bump_docs_install_version.py` 去掉"版本相同就直接 return"的早退逻辑，改成先跑完所有文件替换，最后若 `updated_count == 0` 才打印"已是最新"；版本号比较为负时仍打警告但继续。
- **新手概念课堂**：发布脚本要给文档里所有 `pip install sglang==X.Y.Z` 的 pin 更新版本；主页面已是最新不代表其他页面也是——旧逻辑会漏更新次级页面的过期 pin。
- **对你有什么影响**：发布新版本后，文档里所有安装命令的版本号都会被正确更新，不会再出现"主页面是新版、其他页面还是旧版"的不一致。

---
> 🤖 Generated by [daily-llm-tracker](https://github.com/ball-out-of-tune/daily-llm-tracker)