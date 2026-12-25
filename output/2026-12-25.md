# 🚀 vLLM & SGLang 每日更新 — 2026-12-25

> 自动生成于 2026-12-25 08:03 UTC | AI 解读: ✅ 含代码解读

## vllm
## 💡 今日关键词

- **关键词：KV Offload / KV Cache 分层卸载**
  - 一句话解释：把注意力计算的 KV 缓存从 GPU 显存挪到 CPU 内存或本地文件系统，腾出显存给更多并发请求。
  - 为什么社区在关注：今天有 3 个 commit（#77546、#67069、#77129）都在修 KV 卸载/传输的正确性问题，说明这条路径正在从"能跑"走向"大规模生产可用"。
  - 对新手意味着什么：KV 缓存管理是推理引擎的核心竞争力，理解 PagedAttention、block、chunk 这些概念是进入 LLM 推理系统的门槛。

- **关键词：Rust 前端（Rust Frontend）**
  - 一句话解释：vLLM 正在把 HTTP 路由、请求解析、tokenizer 等"外围"逻辑用 Rust 重写，提升吞吐和降低延迟。
  - 为什么社区在关注：今天有 4 个 commit（#77481、#75473、#69671、#77711）涉及 Rust 前端，且专门修"Python 和 Rust 行为不一致"的 bug，说明 Rust 前端已进入对齐阶段。
  - 对新手意味着什么：Rust + LLM 基础设施是高薪交叉领域，现在入手正好赶上迁移期。

- **关键词：Kimi K3 / 新模型适配**
  - 一句话解释：月之暗面的 Kimi K3 模型正在被 vLLM 深度优化，涉及 ROCm、PDL、DSpark 投机解码等。
  - 为什么社区在关注：今天有 2 个 commit（#77239、#77681）专门为 Kimi K3 修 bug，说明国产大模型在开源推理框架中的优先级越来越高。
  - 对新手意味着什么：跟着一个具体模型读代码，是理解推理框架最快的路径。

- **关键词：DeepGEMM / FP8 量化内核**
  - 一句话解释：DeepGEMM 是 DeepSeek 开源的 FP8 GEMM 库，vLLM 用它加速 MoE 模型的矩阵乘法。
  - 为什么社区在关注：今天 #69260 和 #75835 两个 commit 都在改 DeepGEMM 的支持逻辑（CUDA 版本门槛、量化融合），说明 FP8 量化已是主流优化手段。
  - 对新手意味着什么：量化 + 内核优化是性能工程师的核心技能，DeepGEMM 代码量不大，适合入门。

- **关键词：分布式通信与并行（TP/PP/EP）**
  - 一句话解释：把一个大模型切分到多张卡上跑，需要张量并行（TP）、流水线并行（PP）、专家并行（EP）等机制协调。
  - 为什么社区在关注：#71133 修 EPLB barrier 作用域、#77239 修 PP 跨阶段传递、#77353 修 PP 缺失层，说明多卡场景的边界条件 bug 是当前痛点。
  - 对新手意味着什么：分布式推理是最难也最值钱的方向，建议先搞懂 TP/PP 的基本概念再读这些 commit。

---

## 🧪 重要知识点 & 动手实验

### 知识点 1：CUDA 设备属性查询的缓存陷阱（来自 Commit 11）

- **是什么**：`cudaDeviceGetAttribute` 是 CUDA 运行时 API，用来查询 GPU 的硬件属性（如 SM 数量、计算能力版本、warp 大小）。vLLM 原本用一个 `static` 变量缓存第一次查询结果，导致后续查询不同属性时返回错误值。
- **为什么重要**：如果缓存了错误的属性，vLLM 可能误判 GPU 能力，选错内核或崩溃。这个 bug 在混合 GPU 集群或动态查询场景下会静默出错，非常难排查。
- **动手试试**：
```python
# 用 PyTorch 直接观察设备属性（不需要 vLLM）
import torch
props = torch.cuda.get_device_properties(0)
print("SM count:", props.multi_processor_count)
print("Compute capability:", props.major, props.minor)
print("Shared mem per block:", props.shared_memory_per_block_optin)
```
- **预期结果**：你会看到自己 GPU 的真实属性。如果同一进程里连续查询不同属性，正确实现应返回不同值——这就是 Commit 11 修复的核心。

---

### 知识点 2：MoE 的专家并行与 EPLB（来自 Commit 7）

- **是什么**：EPLB（Expert Parallel Load Balancing）是 MoE 模型的负载均衡机制。MoE 模型有很多"专家"子网络，不同请求会路由到不同专家，如果某些专家过载就会拖慢整体。EPLB 通过冗余副本和重新排列来平衡负载。
- **为什么重要**：Commit 7 修的是一个"barrier 作用域"bug——原本的同步屏障作用在全局，导致流水线并行（PP）不同阶段之间互相等待，出现死锁。理解 barrier 作用域是分布式编程的基本功。
- **动手试试**：
```python
# 用一个最小例子理解 barrier 的作用域
import torch.distributed as dist
import os

# 启动两个进程模拟两个 PP stage（需要 torchrun）
# torchrun --nproc_per_node=2 your_script.py
def run():
    dist.init_process_group("gloo")
    rank = dist.get_rank()
    # 全局 barrier：所有 rank 都到达才继续
    dist.barrier()
    print(f"rank {rank} passed global barrier")
    # 如果只想让同一组内同步，需要传 group 参数
    # dist.barrier(group=my_group)
    dist.destroy_process_group()
```
- **预期结果**：你会看到两个 rank 都打印后才继续。如果把 `barrier` 换成 `barrier(group=...)` 并只在一个子组内调用，就能模拟 Commit 7 修复的"作用域收窄"效果。

---

### 知识点 3：DeepGEMM 与 CUDA 版本门槛（来自 Commit 8）

- **是什么**：DeepGEMM 的 JIT 编译依赖 nvcc（CUDA 编译器）。在 SM12x（RTX 50 系列等新架构）上，DeepGEMM 的内核需要 CUDA 13.0 以上才能编译成功，否则会直接让引擎崩溃。
- **为什么重要**：这是典型的"硬件/工具链兼容性"问题。新手常遇到"装完就跑不起来"，往往就是这类版本门槛。Commit 8 的做法是检测到不满足条件时优雅降级（fallback），而不是崩溃。
- **动手试试**：
```bash
# 查看你的 nvcc 版本
nvcc --version

# 查看你的 GPU 计算能力（需要 nvidia-smi 或 PyTorch）
python -c "import torch; p=torch.cuda.get_device_properties(0); print(f'SM {p.major}{p.minor}')"
```
- **预期结果**：如果看到 `SM 120` 且 `nvcc` 版本 < 13.0，你会理解为什么 DeepGEMM 会被禁用。这就是 Commit 8 检测的条件。

---

### 知识点 4：Msgpack 序列化与类型化解码（来自 Commit 4）

- **是什么**：msgpack 是一种二进制序列化格式，比 JSON 更紧凑。Commit 4 让 vLLM 的 KV 卸载模块的 `PrepareStoreOutput` 能通过 msgpack 往返（encode 再 decode），并且利用泛型参数告诉解码器该构造哪个具体的 spec 类。
- **为什么重要**：分布式系统里，不同进程之间传数据需要序列化。如果类型信息丢失，接收方就不知道该怎么反序列化。用 `MsgpackDecoder(PrepareStoreOutput[CPULoadStoreSpec])` 这种"带类型参数的解码器"是解决之道。
- **动手试试**：
```python
import msgspec
from dataclasses import dataclass

@dataclass
class MySpec:
    block_ids: list[int]

@dataclass
class MyOutput:
    spec: MySpec
    keys: list[int]

# 编码
out = MyOutput(spec=MySpec([1,2,3]), keys=[4,5])
encoded = msgspec.msgpack.encode(out)
print("encoded bytes:", len(encoded))

# 解码（注意：dataclass 需要 msgspec.Struct 才能自动解码）
class MySpecS(msgspec.Struct):
    block_ids: list[int]

class MyOutputS(msgspec.Struct):
    spec: MySpecS
    keys: list[int]

out2 = MyOutputS(spec=MySpecS([1,2,3]), keys=[4,5])
enc2 = msgspec.msgpack.encode(out2)
dec2 = msgspec.msgpack.decode(enc2, type=MyOutputS)
print("decoded:", dec2)
```
- **预期结果**：你会看到 msgpack 编码后的字节数远小于 JSON，且解码后类型正确还原。这就是 Commit 4 测试里做的事。

---

### 知识点 5：Rust 前端与 Python 后端的请求校验对齐（来自 Commit 6）

- **是什么**：vLLM 有两个入口——Python 实现和 Rust 实现。同一个 HTTP 请求（如 `/weight_checker`），两边应该返回一致的错误码和错误信息。Commit 6 修的是"Python 接受 `model: null` 但 Rust 拒绝"的不一致。
- **为什么重要**：前端重写期间，行为不一致会导致用户困惑和客户端 bug。这类"对齐测试"是迁移期最重要的质量保障。
- **动手试试**：
```bash
# 用 curl 测试一个 vLLM 服务的错误响应（假设服务在 localhost:8000）
curl -X POST http://localhost:8000/weight_checker \
  -H "Content-Type: application/json" \
  -d '{"action": "checksum", "model": null}' \
  -w "\nHTTP status: %{http_code}\n"
```
- **预期结果**：正确实现应返回 HTTP 400，且响应体里 `error.param` 为 `body.model`。如果你同时跑 Python 和 Rust 两个前端，对比两次输出就能验证是否对齐——这正是 Commit 6 的测试思路。

---

## 🔥 重要更新

- **Commit 11（`get_device_attribute` 缓存 bug）**：一个 `static` 变量导致查询不同 CUDA 属性时返回旧值，可能让 vLLM 误判 GPU 能力。修复后每次查询都真实调用 CUDA API，影响所有 NVIDIA GPU 用户。
- **Commit 8（DeepGEMM 在 SM12x 上的 CUDA 13 门槛）**：RTX 50 系列 / DGX Spark 用户如果 nvcc < 13.0，之前会直接崩溃，现在优雅降级。新硬件用户必看。
- **Commit 6（Rust/Python 请求校验对齐）**：`/finish_weight_update` 和 `/weight_checker` 对 `model: null` 的处理统一了，RL 训练场景的客户端不再踩坑。
- **Commit 20（Kimi K3 的 PDL 竞态修复）**：PDL（Programmatic Dependent Launch）是 Hopper/Blackwell 上的新特性，用于让内核启动重叠。这个竞态会导致 RecoverSSM flush 和 KDA verify 之间数据不一致，是 Kimi K3 用户的严重 bug。

---

## 📋 逐条解读

### 1. [Test][EC] Make filesystem eviction order deterministic (#77778)

- **代码层面**：改的是 `tests/v1/ec_connector/unit/tiering/test_manager.py`。测试里创建了两个文件 A 和 B，但文件系统的 mtime（修改时间）可能相同，导致"按 mtime 排序驱逐"的逻辑结果不确定。修复方式是用 `os.utime` 显式设置 A 的 mtime 比 B 旧。
- **新手概念课堂**：文件系统按"最后修改时间"决定谁先被淘汰，就像冰箱里先放进去的食物先过期。但如果两个东西同时放进去，谁先过期就说不准了——测试需要人为制造时间差才能稳定验证。
- **对你有什么影响**：普通用户无感知，但如果你在跑 vLLM 的单元测试遇到 flaky（时好时坏）的失败，这类确定性修复能让你少踩坑。

### 2. [Frontend][Doc] Warn when `vllm download-kernels` finds a non-CUDA PyTorch (#76980)

- **代码层面**：在 `download_kernels` 模块里加了一个检测：如果 `torch.version.cuda is None`（即装的是 CPU 版 PyTorch），就打印警告"is not a CUDA build"。同时更新了多份文档，把 Python 版本从 3.12 提到 3.14，并补充了"需要 C/C++ 编译器"的说明。
- **新手概念课堂**：PyTorch 有 CPU 版和 CUDA 版两种安装包。CPU 版没有 GPU 支持，但很多脚本会误装它（比如 `--torch-backend=auto` 在没有 NVIDIA 驱动的机器上会自动选 CPU 版）。这个警告就像快递员发现你寄的是空盒子时提醒你一句。
- **对你有什么影响**：如果你跑 `vllm download-kernels` 时看到这条警告，说明你的 PyTorch 装错了，需要重装 CUDA 版。

### 3. [XPU] Enable FlashAttention MLA for head size 320 (#77705)

- **代码层面**：改的是 `vllm/v1/attention/backends/mla/flashattn_mla.py` 的 `get_supported_head_sizes` 方法，返回值从 `[576]` 变成 `[320, 576]`。一行改动。
- **新手概念课堂**：MLA（Multi-head Latent Attention）是 DeepSeek 提出的注意力机制，head size 是每个注意力头的维度。之前 XPU（Intel GPU）只支持 576 维，现在也支持 320 维——就像插座从只支持三孔变成三孔两孔都支持。
- **对你有什么影响**：用 Intel GPU 跑 head size 为 320 的 MLA 模型（如某些 DeepSeek 变体）现在能跑起来了。

### 4. [KV Offload] Make store outputs and their specs decodable from msgpack (#77546)

- **代码层面**：在 `tests/v1/kv_offload/test_base.py` 里新增了 `test_prepare_store_output_round_trips_through_vllm_msgpack` 测试，验证 `PrepareStoreOutput[CPULoadStoreSpec]` 和 `PrepareStoreOutput[FSLoadStoreSpec]` 能通过 `MsgpackEncoder` 编码、`MsgpackDecoder` 解码后类型和内容都一致。
- **新手概念课堂**：KV 卸载时，调度器会告诉执行器"把这些 KV 块存到 CPU 或文件系统"，这个指令（`PrepareStoreOutput`）需要在进程间传递。msgpack 是传递的载体，而泛型参数 `[CPULoadStoreSpec]` 就像快递单上的"内件物品类型"，告诉接收方该怎么拆包。
- **对你有什么影响**：KV 卸载在多进程场景下更可靠，减少"收到数据但不知道怎么解析"的错误。

### 5. [KV Offload] Commit only the chunks a chunked-local load reads (#67069)

- **代码层面**：在 `tests/v1/kv_connector/unit/offloading_connector/test_scheduler.py` 里新增了大量测试，覆盖"chunked local attention"（Llama 4 风格的分块局部注意力）场景下的 KV 卸载。核心逻辑是：加载时只"提交"（commit）实际被读取的 chunk，而不是全部。
- **新手概念课堂**：chunked local attention 把长序列分成多个 chunk，每个 token 只关注自己 chunk 和相邻 chunk。卸载时如果只加载需要的 chunk，就能省带宽。就像你只需要第 3 章的内容，不用把整本书都搬过来。
- **对你有什么影响**：用 Llama 4 等 chunked local attention 模型时，KV 卸载效率更高，显存和带宽压力更小。

### 6. [Bugfix][RL] Align Python /finish_weight_update and /weight_checker null model validation with Rust (#77481)

- **代码层面**：在 Rust 和 Python 的测试里都加了 `{"model": None}` 的用例，确保两个前端对 `model: null` 都返回 HTTP 400。Python 侧的测试还验证了错误响应里 `error.param == "body.model"`。
- **新手概念课堂**：RL（强化学习）训练时，训练框架会调用 vLLM 的 `/finish_weight_update` 等接口来同步权重。如果 Python 和 Rust 前端对同一个错误请求返回不同结果，客户端逻辑就会混乱。这个 commit 就是让两边"说同一种语言"。
- **对你有什么影响**：RL 训练用户如果之前遇到"Python 前端正常、Rust 前端报错"的诡异问题，现在统一了。

### 7. [Bugfix][EPLB] Scope the profile-pass barrier to the EP group (#71133)

- **代码层面**：在 `tests/distributed/test_eplb_execute.py` 里新增了 `_test_profile_rearrange_uneven_models_per_pp_stage` 测试，用 60 秒短超时把"跨 stage 死锁"变成可观测的 watchdog 失败。核心修复是让 profile-pass 的同步屏障只作用于 EP 组，而不是全局。
- **新手概念课堂**：分布式训练里，`barrier` 是"所有人到齐才继续"的同步点。如果 barrier 作用域搞错（比如全局 barrier 但只有部分进程调用），就会死锁——就像开会时要求全员到齐，但有人根本没收到通知。
- **对你有什么影响**：用 EPLB 做 MoE 负载均衡 + 流水线并行时，不再出现莫名其妙的卡死。

### 8. [Bugfix] Fall back from DeepGEMM on SM12x when nvcc is older than 13.0 (#69260)

- **代码层面**：在 `vllm/utils/deep_gemm.py` 的 `is_deep_gemm_supported()` 里加了判断：如果 GPU 是 SM12x（计算能力 12.x）且 nvcc 版本 < 13.0，就返回 False（禁用 DeepGEMM）。测试文件新增了 `test_deep_gemm_needs_nvcc_13_on_sm12x`。
- **新手概念课堂**：DeepGEMM 的 JIT 编译在 SM12x 上需要 CUDA 13 的新特性。如果 nvcc 太老，编译会失败并让整个引擎崩溃。修复方式是"检测到不满足条件就优雅降级"，就像电梯检测到超载就不关门，而不是硬撑着运行。
- **对你有什么影响**：RTX 50 系列 / DGX Spark 用户如果 CUDA 工具链较老，之前会崩溃，现在会自动禁用 DeepGEMM 并继续运行（可能慢一点，但不会挂）。

### 9. [Perf][MoE] Fuse local FP8 quantization and UE8M0 scatter for DeepGEMM (#75835)

- **代码层面**：在 `tests/kernels/moe/test_deepgemm.py` 里新增了 `test_deepgemm_moe_permute_fused_quant` 测试，验证 `deepgemm_moe_permute` 在 `pack_fp32_ue8m0=True` 时能同时完成"专家重排 + FP8 量化 + UE8M0 scale 打包"。同时更新了 `.buildkite/test_areas/kernels.yaml` 的测试列表。
- **新手概念课堂**：MoE 模型把 token 路由到不同专家，需要先"重排"（permute）数据。FP8 量化是把浮点数转成 8 位整数以省显存。UE8M0 是一种特殊的指数格式。把这三步融合成一个内核，就像把"洗菜、切菜、炒菜"合并成一个流水线动作，省去中间搬运。
- **对你有什么影响**：MoE 模型（如 DeepSeek、Mixtral）的推理速度提升，显存占用降低。

### 10. [Renderer][Entrypoint] Normalize chat template resolution (#77146)

- **代码层面**：在 `tests/entrypoints/e2e/scale_out/render/test_render.py` 和 `test_tokenize_matches_chat.py` 里新增了测试，验证 `/v1/responses/render` 和 `/tokenize` 对 chat template 的解析一致，特别是"空字符串 template 应该回退到模型默认 template"。
- **新手概念课堂**：chat template 是把对话消息转成模型输入文本的模板（Jinja2 格式）。如果用户传了空字符串 `""`，应该当作"没传"处理，用模型自带的模板。这个 commit 就是统一各处对"空 template"的处理。
- **对你有什么影响**：用 `/tokenize` 和 `/chat/completions` 得到的结果更一致，不会因为传了空 template 而得到不同 prompt。

### 11. [Bugfix] Fix get_device_attribute returning stale cached values (#71609)

- **代码层面**：改的是 `csrc/cuda_utils_kernels.cu` 的 `get_device_attribute` 函数。删除了 `static int value = [=]() {...}()` 这个缓存，改成每次调用都真实执行 `cudaDeviceGetAttribute`。新增了 `tests/kernels/core/test_cuda_utils.py` 测试文件。
- **新手概念课堂**：`static` 变量在 C++ 里只初始化一次，之后一直保留。原代码用 `static` 缓存了第一次查询的结果，导致后续查询不同属性（如先查 SM 数量再查 warp 大小）时返回第一次的值。就像你问前台"今天几号"，前台记住第一次回答后，之后你问"现在几点"她也说"几号"。
- **对你有什么影响**：修复了一个可能导致 vLLM 误判 GPU 能力的隐蔽 bug，特别是在混合 GPU 或多属性查询场景下。

### 12. [Bugfix][Rust Frontend] Load tiktoken files with fastokens so long pieces match tiktoken (#75473)

- **代码层面**：在 `rust/src/text/src/backend/hf/model_files/tests.rs` 里新增了 `tiktoken_real_kimi_k3_long_pieces_match_tiktoken` 测试，验证用 fastokens 后端加载 tiktoken 文件后，长字符串（如 600 个 `=`）的编码结果与 Python tiktoken 完全一致。
- **新手概念课堂**：tiktoken 是 OpenAI 的 tokenizer，有三种 Rust 实现：fastokens、riptoken、tiktoken-rs。它们在处理超长片段时可能有细微差异。这个 commit 确保 fastokens 与 Python 原版行为一致——就像三个翻译对同一句话给出相同译文。
- **对你有什么影响**：Rust 前端处理 Kimi K3 等使用 tiktoken 的模型时，token 化结果与 Python 后端一致，避免"同一个 prompt 得到不同 token 数"的问题。

### 13. [Bugfix][Rust Frontend] Accept multimodal parts in Responses function_call_output (#69671)

- **代码层面**：改的是 `rust/src/server/src/routes/openai/responses/convert.rs`。删除了 `into_text_content` 方法（它只接受文本 part），改用 `convert_content_parts`（接受文本和图片 part）。测试从 `text_parts_reach_the_renderer_as_parts` 改名为 `text_and_image_parts_reach_the_renderer_in_order`。
- **新手概念课堂**：Responses API 的 `function_call_output` 是工具调用的返回值。之前 Rust 前端只允许文本，现在允许图片——就像快递员之前只收信件，现在也收包裹了。
- **对你有什么影响**：用 Responses API 做多模态工具调用（比如让模型"看"工具返回的图片）时，Rust 前端不再报错。

### 14. [Docs] Explain spec-driven TP slicing for KV cache transfers (#77603)

- **代码层面**：新增了 `docs/design/spec_driven_tp_slicing.md`，239 行的设计文档，解释了如何用 `KVCacheSpec` 描述 KV 缓存布局，并通过 `slice_for_tp_transfer` 方法实现"spec 驱动的 TP 切片"。
- **新手概念课堂**：TP（张量并行）把模型切到多张卡上，KV 缓存也要相应切分。之前每个 KV connector（NIXL、Mooncake）都要自己推断怎么切，容易出错。新设计让每个层用 `KVCacheSpec` 描述自己的布局，connector 只需按 spec 匹配——就像快递公司不再自己猜包裹尺寸，而是看寄件人填的规格单。
- **对你有什么影响**：普通用户无感知，但如果你在开发 KV connector 或阅读相关代码，这份文档是必读材料。

### 15. [Rust Frontend] Bump llm-multimodal to 2.1.0 (#77711)

- **代码层面**：`rust/Cargo.toml` 里把 `llm-multimodal` 从 git 依赖（rev `1ca0bd49`）升级到 crates.io 的 2.1.0 版本。测试代码里给几个结构体加了 `..Default::default()` 以适配新版本的字段变化。
- **新手概念课堂**：Rust 的 crate 依赖可以从 git 仓库拉（开发中），也可以从 crates.io 拉（已发布）。从 git 切到 crates.io 说明这个库已经稳定发布——就像从"内测版"升级到"正式版"。
- **对你有什么影响**：Rust 前端的多模态处理能力更新，可能带来新的视频/图像处理特性。

### 16. [ROCm][Kimi-K3] Pass DSpark aux hidden states across pipeline stages (#77239)

- **代码层面**：在 `tests/v1/worker/test_eagle3_aux_hidden_states_pp.py` 里新增了 Kimi K3 的 PP（流水线并行）测试，验证 DSpark 投机解码的辅助隐藏状态（aux hidden states）能跨 PP stage 正确传递。核心是 `relay_aux_hidden_states` 和 `add_upstream_aux_hidden_states` 两个方法。
- **新手概念课堂**：PP 把模型按层切到不同 GPU 上，stage 0 算完传给 stage 1。投机解码（DSpark）需要中间层的隐藏状态来做草稿预测，这些状态必须跨 stage 传递。就像接力赛中，每一棒选手要把接力棒（隐藏状态）准确传给下一棒。
- **对你有什么影响**：在 AMD GPU 上用 Kimi K3 + PP + DSpark 投机解码时，之前可能丢隐藏状态导致输出错误，现在修好了。

### 17. [Bugfix][AuxOutput] Share resolve_lm_head helper for tied, VLM, and PP-missing heads (#77353)

- **代码层面**：在 `vllm/model_executor/models/utils.py` 里新增了 `resolve_language_model` 和 `resolve_lm_head` 两个辅助函数，统一处理"多模态模型解包到语言模型"、"tied embeddings 回退到 embed_tokens"、"PP 缺失层返回 None"三种情况。`aux_output_connector/fields.py` 改用这些辅助函数。
- **新手概念课堂**：LM head 是把隐藏状态转成词表概率的最后一层。有些模型把 lm_head 和 embed_tokens 共享权重（tied），有些 VLM 把语言模型包在 `language_model` 属性里，PP 场景下某些 stage 可能没有 lm_head。之前各处代码各自处理这些情况，容易漏。现在统一成一个函数——就像把"找钥匙"的各种情况（钥匙在口袋、在包里、在车里）写成一个统一的查找流程。
- **对你有什么影响**：用 VLM 或 PP 做辅助输出（aux output）时，不再因为 lm_head 找不到而报错。

### 18. [Bugfix][KV Connector] Handle unequal Mamba scratch counts in Mooncake layerwise transfers (#77129)

- **代码层面**：在 `tests/v1/kv_connector/unit/test_mooncake_connector_hma.py` 里把 `test_get_sw_clipped_blocks` 改名为 `test_get_exchange_clipped_blocks`，新增 `mamba_enabled=True` 场景，验证 layerwise 模式下 Mamba 状态只保留最后一个 block（丢弃之前的 scratch）。
- **新手概念课堂**：Mamba 是状态空间模型（SSM），和 Transformer 的注意力机制不同，它维护一个"状态"而不是 KV 缓存。在 layerwise 传输模式下，只需要传最后一个状态，之前的 scratch（临时状态）可以丢弃。这个 commit 修复了"两个 rank 的 Mamba scratch 数量不一致"时的处理逻辑。
- **对你有什么影响**：用 Mooncake connector 做 Mamba 模型（如 Jamba）的 KV 传输时，不再因为 scratch 数量不匹配而报错。

### 19. [Metrics][EC] Export filesystem queue pressure and I/O failures for ECTieringConnector (#77497)

- **代码层面**：在 `tests/v1/ec_connector/unit/cpu/test_metrics.py` 里新增了 `Gauge` 支持（FakeMetric 加了 `set` 方法），并新增测试验证 `vllm:ec_fs_pending_write_jobs` 等 12 个文件系统指标只在配置了 fs tier 时注册，且 gauge 不参与 reduce 和定期日志。
- **新手概念课堂**：Prometheus 有三种指标类型：Counter（只增）、Gauge（可增可减）、Histogram（分布）。文件系统队列长度是 Gauge（会上下波动），I/O 失败次数是 Counter（只增）。这个 commit 让 ECTieringConnector 暴露这些指标，运维就能监控"文件系统队列是否堆积"。
- **对你有什么影响**：运维可以用 Prometheus 监控 KV 卸载到文件系统时的队列压力和失败率，提前发现磁盘瓶颈。

### 20. [Bugfix][Kimi K3] Fix PDL race between the RecoverSSM flush and the KDA verify (#77681)

- **代码层面**：在 `vllm/models/kimi_k3/nvidia/specialized_decode/cutedsl/kda/` 下的 `fused.py`、`fused_ws.py`、`kernel.py`、`prepared.py` 里，给 `launch` 调用加了 `pdl` 参数（Programmatic Dependent Launch）。在 `prepared.py` 的 `run` 方法里，flush 之后立即启动的 verify 内核设置 `pdl = False`，避免竞态。
- **新手概念课堂**：PDL 是 Hopper/Blackwell 架构的新特性，允许一个内核在另一个内核还没完全结束时就开始启动，从而重叠执行。但如果两个内核有数据依赖（比如 RecoverSSM flush 写的数据要被 KDA verify 读），就必须禁用 PDL 或加同步，否则 verify 可能读到旧数据。就像两个人接力，第二个人必须在第一个人把棒子放稳后才能起跑。
- **对你有什么影响**：用 Kimi K3 的 NVIDIA GPU 用户，投机解码（DSpark）路径下不再出现间歇性的输出错误（PDL 竞态导致的静默数据损坏）。

## sglang
## 💡 今日关键词

- **关键词：AMD ROCm / gfx950 深度优化**
  - 一句话解释：AMD 的 GPU 计算平台（ROCm）及其新一代芯片 gfx950（MI350X 系列）正在被大量针对性调优。
  - 为什么社区在关注：20 个 commit 里有 8 个是 `[AMD]` 或 `[Perf] [AMD]`，覆盖 MLA 注意力、MoE 路由、GEMM 调参、reduce-scatter 等。说明 SGLang 正在把 AMD 当成一线硬件认真投入，异构计算不再是"顺带支持"。
  - 对新手意味着什么：如果你在学 GPU 编程，AMD 生态（HIP、Triton on ROCm、AITER）是正在扩张的蓝海，竞争比 CUDA 小、岗位需求在涨。

- **关键词：投机解码（Speculative Decoding）与 DSpark**
  - 一句话解释：先用小模型"猜"几个 token，再让大模型一次性验证，加速推理。
  - 为什么社区在关注：多个 commit（#59342、#59340、#52765）在打磨 DSpark 投机解码的验证路径——跳过 all-gather、按列偏移读 logits、轻量化 draft step，说明"省通信"是当前推理加速的主战场。
  - 对新手意味着什么：投机解码是 LLM 推理最实用的加速手段之一，理解"验证阶段如何省掉一次集合通信"是进阶分布式推理的绝佳入口。

- **关键词：单元测试准入规则（Unit-Test Admission）**
  - 一句话解释：什么测试配进 CPU CI、什么测试必须放到专用硬件套件，现在有了明确规则文档。
  - 为什么社区在关注：Commit #61446 新增 `AGENTS.md` 和 `unit-test-admission.md`，明确禁止把 AMD/NPU/XPU 测试塞进 `base-a-test-cpu`。说明项目在治理 CI 成本、防止"假 CPU 测试"污染流水线。
  - 对新手意味着什么：写测试不是"能跑就行"，理解测试分层（CPU 契约 vs 硬件套件）是参与大型开源项目的必备素养。

- **关键词：DCP（Decode Context Parallelism）与 KV 缓存融合**
  - 一句话解释：把解码阶段的上下文切分到多卡，同时把 RoPE、量化、KV 写入融合成一个 kernel。
  - 为什么社区在关注：#58459、#57019 都在 DCP 路径上做 kernel 融合和 push-combine reduce，说明长上下文解码的通信开销是瓶颈。
  - 对新手意味着什么：KV cache 管理和通信融合是推理引擎的核心难点，值得作为专项学习方向。

- **关键词：多模态扩散模型（Diffusion）扩展**
  - 一句话解释：SGLang 正在把视频生成模型（ABot-World Iris、MiniMax-H3、Wan）接入统一服务框架。
  - 为什么社区在关注：#61322、#55084、#58689 涉及视频生成 API、LightVAE 解码器、NPU 注意力统一，说明 SGLang 从"LLM 推理"向"多模态生成"扩张。
  - 对新手意味着什么：多模态生成是下一个热点，早期参与者的红利期还在。

## 🧪 重要知识点 & 动手实验

- **知识点 1：Triton 中 NaN 的位运算检测（来自 #55900）**
  - **是什么**：在 Triton kernel 里，`x == x` 检测不出负 NaN，必须用位运算 `(x.to(uint32) & 0x7FFFFFFF) > 0x7F800000` 判断。
  - **为什么重要**：MoE 路由里如果 NaN 混进 top-k 排序，可能选到 padding 列（id 越界），导致崩溃或静默错误。这是"浮点特殊值"的经典坑。
  - **动手试试**：
    ```python
    import torch
    neg_nan = torch.tensor(0xFFC00000 - (1 << 32), dtype=torch.int32).view(torch.float32)
    print("x == x:", (neg_nan == neg_nan).item())  # False，所以 == 检测不出
    bits = neg_nan.view(torch.int32)
    is_nan = (bits & 0x7FFFFFFF) > 0x7F800000
    print("bit test:", is_nan.item())  # True
    ```
  - **预期结果**：看到 `x == x` 返回 False 但位检测返回 True，理解为什么 Triton kernel 要用位运算。

- **知识点 2：用 `torch.no_grad()` 保护测试中的缓存写入（来自 #57917）**
  - **是什么**：测试里如果忘记关梯度，`set_kv_buffer` 之类的操作会构建计算图，可能污染内存或触发意外行为。
  - **为什么重要**：推理引擎的测试经常直接操作张量池，梯度模式开着会悄悄拖慢测试甚至 OOM。
  - **动手试试**：
    ```python
    import torch
    x = torch.randn(4, 4, requires_grad=True)
    with torch.no_grad():
        y = x * 2
    print("y.requires_grad:", y.requires_grad)  # False
    ```
  - **预期结果**：理解 `no_grad` 装饰器放在测试方法上，比在函数体内 `with` 更简洁且不会漏。

- **知识点 3：前缀匹配 vs 精确匹配的请求中止（来自 #58580）**
  - **是什么**：`AbortReq.matches()` 原来用 `rid.startswith(self.rid)` 做前缀匹配，现在加了 `exact_match` 开关，清理时只匹配完全相同的 rid。
  - **为什么重要**：如果请求 ID 是 `req-1` 和 `req-10`，前缀匹配会导致中止 `req-1` 时误杀 `req-10`。这是分布式请求管理的经典 bug。
  - **动手试试**：
    ```python
    def matches(rid, target, exact=False):
        return rid == target if exact else rid.startswith(target)
    print(matches("req-10", "req-1"))        # True，误匹配
    print(matches("req-10", "req-1", True))  # False，精确匹配
    ```
  - **预期结果**：看到前缀匹配的误伤现象，理解为什么清理路径要 `exact_match=True`。

- **知识点 4：Kernel 融合减少 launch 开销（来自 #58459、#55905）**
  - **是什么**：把"RoPE + 量化 + KV 写入"三个 kernel 合成一个 AITER kernel，减少 GPU kernel launch 次数。
  - **为什么重要**：每个 kernel launch 有微秒级开销，decode 阶段每层都要做，累积起来很可观。融合还能减少中间张量的显存读写。
  - **动手试试**：用 PyTorch profiler 观察两个小 kernel 和一个融合 kernel 的 launch 差异：
    ```python
    import torch
    from torch.profiler import profile, ProfilerActivity
    a = torch.randn(1024, device="cuda")
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(100):
            b = a + 1
            c = b * 2
    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=5))
    ```
  - **预期结果**：看到两个独立 kernel 各自的耗时和 launch 次数，理解融合的价值。

- **知识点 5：稳态基准测试的"完成时间"语义（来自 #61270）**
  - **是什么**：当服务端只返回 usage（token 数）而不返回逐 token 时间戳时，用请求完成时间作为 token 时间戳，且不移动未上报的 cap。
  - **为什么重要**：基准测试如果错误地把"请求上限"当成"实际输出"，会虚增吞吐量。
  - **动手试试**：
    ```python
    # 模拟 usage-only 响应
    class Output:
        ttft = 0.0
        itl = []
        output_len_reported = True
        start_time = 0.0
        latency = 3.0
        output_len = 8
    out = Output()
    if out.ttft == 0.0 and not out.itl and out.output_len_reported:
        ts = [out.start_time + out.latency]
    print(ts)  # [3.0]，所有 token 记在完成时刻
    ```
  - **预期结果**：理解 usage-only 模式下时间戳的退化处理，避免基准测试误判。

## 🔥 重要更新

- **#58459（AMD kimi-k2 融合 RoPE+量化+KV 写入）**：DCP 解码路径上把三个 kernel 合成一个 AITER kernel，直接减少 launch 开销，是长上下文解码的实质性能提升。
- **#61231（router 冷 miss 确定性条带分发）**：多副本 router 在 cache_aware 冷 miss 时用确定性条带替代 `power_of_two`，解决副本间负载不均和"惊群"问题，影响大规模部署。
- **#61446（AGENTS.md + 单元测试准入规则）**：首次以文档形式明确"什么测试能进 CPU CI"，对贡献者行为有硬约束，是项目治理里程碑。
- **#60127（独立 EGM KV store 与 kv_peer_read 扩展）**：支持跨 GPU/主机的 KV 页拷贝（NVLink + NUMA EGM），为分布式 KV 共享铺路。

## 📋 逐条解读

### 1. [Doc] rules: Add AGENTS.md and align unit-test admission guidance (#61446)
- **代码层面**：改的是 `.agents/skills/code-cleanup/SKILL.md`、`patterns.md`、`write-sglang-test/SKILL.md` 和新增的 `.claude/rules/unit-test-admission.md`。核心是把"架构门控测试怎么写"从"必须写 CPU 单测"改成"用现有测试或本地探针验证，只有守护非平凡跨家族不变式才新增 CPU 单测"，并明确禁止把 AMD/NPU/XPU 测试塞进 `base-a-test-cpu`。
- **新手概念课堂**：这就像公司规定"报销单必须附发票"——以前大家随便交，现在写清了哪些能报、哪些不能。测试准入规则就是 CI 的"报销规则"。
- **对你有什么影响**：如果你给 SGLang 提 PR，新增测试前要先看这份规则，否则会被 reviewer 打回。硬件相关测试要注册到对应硬件套件。

### 2. [Perf] [AMD] kimi-k2: Fuse RoPE + quant + KV write under DCP on gfx1250 (#58459)
- **代码层面**：在 `forward_mla_rocm.py` 新增 `_dcp_seg_fused_rope_cat_and_cache`，调用 `fused_qk_rope_cat_and_cache_mla` 一个 AITER kernel 完成 RoPE、fp8 量化、KV 写入；`environ.py` 新增 `SGLANG_AITER_MLA_GFX1250_DCP_FUSED_ROPE` 开关（默认关）。`_applies_rope_in_prepare` 在开关打开时返回 False，避免重复做 RoPE。
- **新手概念课堂**：想象你寄快递，以前要分别去"打包→称重→贴单"三个窗口，现在一个窗口全搞定。Kernel 融合就是把多个 GPU 操作合成一次 launch。
- **对你有什么影响**：AMD gfx1250 上跑 kimi-k2 长上下文解码会更快，但默认关闭，需要手动设环境变量开启。

### 3. [Test] srt: Guard FlashInfer SWA prefix cache setup with torch.no_grad() (#57917)
- **代码层面**：`test_flashinfer.py` 里给 `test_full_layer_ragged_prefill_reads_cached_prefix_only` 加了 `@torch.no_grad()` 装饰器，并把函数体内的 `with torch.no_grad()` 去掉，避免重复。
- **新手概念课堂**：`no_grad` 就像"只读模式"开关——打开后 PyTorch 不记录计算图，省内存也省时间。测试里忘了开，可能悄悄拖慢甚至 OOM。
- **对你有什么影响**：普通用户无感，但如果你写推理引擎测试，记得给直接操作张量池的测试加 `no_grad`。

### 4. [Doc] diffusion: Document ABot-World Iris video requests and constraints (#61322)
- **代码层面**：在 `docs/cookbook/diffusion/intro.mdx`、`cli.mdx`、`openai_api.mdx` 补充 ABot-World Iris 模型的文档：WASD/IJKL 键盘动作、4 步去噪、guidance scale 1、TP/SP 必须为 1、不支持 CFG 并行、`action_sequence[]` 表单字段用法。
- **新手概念课堂**：这是"说明书更新"——模型能用了，但用户不知道怎么用、有哪些坑，文档补上。
- **对你有什么影响**：想用 ABot-World Iris 生成"键盘动作控制"视频的人，现在有完整 CLI 和 API 示例可抄。

### 5. [Fix] srt: Limit disconnect cleanup to the exact request ID (#58580)
- **代码层面**：`io_struct.py` 的 `AbortReq` 新增 `exact_match: bool = False`，`matches()` 在 `exact_match` 时用 `rid == self.rid` 而非 `startswith`；`scheduler.py` 的 `process_pending_chunked_abort` 传 `exact_match=True`；`http_server.py` 用新的 `AbortRequest` Pydantic 模型（`extra="forbid"`）替代 `AbortReq`。
- **新手概念课堂**：就像图书馆按"书名开头"找书，`req-1` 会误伤 `req-10`。清理断连请求时必须精确匹配，否则会误杀别人的请求。
- **对你有什么影响**：客户端断连时，不会再误杀 ID 前缀相同的其他请求，多租户场景更安全。

### 6. [Perf] [AMD] DCP: push-combine reduce and Gluon q-replicate GEMMs on the ROCm MLA decode path (#57019)
- **代码层面**：`dcp_push_combine.cuh` 把 `__floats2bfloat162_rn` 换成 `__float22bfloat162_rn`，`__shfl_xor_sync` 用 `device::warp::kFullMask`，设备选项从 `kDLCUDA` 改 `kDLGPU`（兼容 HIP）；`comm.py` 加日志；`unquant_hip.py` 引入 `is_gfx1250_supported` 和 TC piecewise CUDA graph 判断。
- **新手概念课堂**：push-combine 是分布式 reduce 的一种——各卡把部分结果"推"给邻居再合并，比 all-reduce 省带宽。Gluon 是 Triton 的新前端，用来写更底层的 GEMM。
- **对你有什么影响**：AMD ROCm 上 MLA 解码的 DCP 路径更快，且日志会打印 push slot 大小方便排查。

### 7. [Refactor] [NPU] diffusion: Remove legacy attention implementations and unify MindIE-SD integration (#58689)
- **代码层面**：`npu.Dockerfile` 删掉 `attentions*.whl` 安装；文档新增 MindIE-SD 3.3.4 安装说明（含从源码构建）；删掉 Wan-Animate-2 文档里关于 `SGLANG_DIFFUSION_ENABLE_MXFP8_ATTENTION` 的过时说明。大量 legacy 注意力实现被移除，统一走 MindIE-SD。
- **新手概念课堂**：就像家里清理旧电器——以前有好几台老式风扇，现在统一换一台新空调（MindIE-SD），维护成本降下来。
- **对你有什么影响**：NPU 上跑扩散模型需要装 `mindiesd==3.3.4`；用 Laser Attention / `ascend_sparse_attn` / 量化 FlashAttention 必须装，原生 BF16 FlashAttention 可跳过。

### 8. [Chore] router: drop dead PeerRegistry API (#61417)
- **代码层面**：`peers.rs` 删掉 `seed_static` 和 `is_static` 两个没人调用的方法，保留 `seed_static_at`。
- **新手概念课堂**：代码清理就像删掉衣柜里三年没穿的衣服——不影响功能，但让代码更清爽。
- **对你有什么影响**：无感知，纯内部清理。

### 9. [Feat] diffusion: Add MiniMax-H3 LightVAE decoder support (#55084)
- **代码层面**：`light_decoder.py` 新增 `MODEL_LIGHT_DECODER_ARCHS = ("lightvae",)`，`validate_light_decoder_config` 校验 `lightvae` 必须配 MiniMax H3 视频 VAE；`load_light_decoder` 新增 `vae_config`、`disable_autocast` 参数并分派到 `load_minimax_h3_lightvae_decoder`；CLI 文档加 `--light-decoder-arch lightvae --light-decoder-path lightx2v/LightVAE/lightvae-lite-h3-decoder.safetensors`。
- **新手概念课堂**：LightVAE 是"精简版 VAE 解码器"——就像用低分辨率预览图代替原图，速度快、显存省，但画质略降。
- **对你有什么影响**：MiniMax-H3 视频生成可以用 `"vae_decoder": "light"` 加速解码，需用非 INT8 的 decoder 文件。

### 10. [Perf] [AMD] DSpark: Skip the target-logits all-gather on sampled vocab-shard verify (#59342)
- **代码层面**：`environ.py` 新增 `SGLANG_INKLING2_DSPARK_SHARDED_VERIFY`（默认关）；`logits_processor.py` 的 `finish_deferred_gather` 新增 `out` 参数支持写入调用方缓冲区，`_fits_gather_out` 校验形状/dtype/stride，`_DEFERRED_GATHER_CHUNK_ROWS = 512` 控制分块。
- **新手概念课堂**：all-gather 是"所有人把数据广播给所有人"。投机解码验证阶段如果每张卡只关心自己 vocab 分片，就不用广播全部 logits，省一次通信。
- **对你有什么影响**：AMD HIP + TP vocab 分片 + sharded sampling accept 场景下，验证阶段可能跳过 all-gather，加速投机解码。

### 11. [Feat] [AMD] DSpark: Read target logits at a column offset in the sharded accept kernel (#59340)
- **代码层面**：`sharded_accept_hip.py` 新增 `_target_row` Triton 辅助函数，`_stats_kernel` 和 `_accept_kernel` 新增 `TARGET_OFF` 和 `T_ALIGN` 参数，支持从列偏移 `vocab_start` 读 target logits（整词表时）或从 0 读（分片时）。
- **新手概念课堂**：就像读一本书时，以前必须从第一页读，现在可以直接翻到第 100 页开始读——`TARGET_OFF` 就是"起始页码"。
- **对你有什么影响**：配合 #59342，分片验证时 kernel 直接读本卡 vocab 分片，无需先 gather 全词表。

### 12. [Perf] [AMD] inkling2: Tune the gfx950 target-verify attention and prologue launches (#58804)
- **代码层面**：`inkling2_attn_hip.py` 抽出 `_verify_launch` 函数，根据 `window`、`batch`、`kv_heads`、`gfx950` 决定 `splits`（128/16/32）、`block_n`（64/32）、`matrix_instr_nonkdim=16`、`num_warps=2` 等 launch 参数；`inkling2_attn_prologue.py` 引入 `is_gfx95_supported`。
- **新手概念课堂**：kernel launch 参数就像"厨师做菜的火候"——同样的菜谱，火候不同味道差很多。splits 是并行切分数，block_n 是每次处理多少 key。
- **对你有什么影响**：AMD gfx950 上 inkling2 模型的 verify 注意力更快，长前缀小 batch 场景收益明显。

### 13. [Feat] [AMD] quick-reduce: row-block reduce-scatter and all-gather (JIT) (#55911)
- **代码层面**：新增 `quick_all_reduce_codecs.cuh`（411 行），实现 FP、INT4、INT6、INT8 编解码器，`CodecFP` 用 `kCastScaleLog2Fp = 4`（S=16）防 fp16 溢出，`CodecQ4/Q6/Q8` 用块级量化；`kAtoms = 8`、`kTileSize = 32KB`。
- **新手概念课堂**：reduce-scatter 是"每人算一部分再分发"，all-gather 是"收集所有人的部分"。quick-reduce 用低精度量化（INT4/6/8）压缩传输数据，换带宽。
- **对你有什么影响**：AMD 多卡通信更快，尤其 TP4 之外的拓扑；量化编解码器可配置精度/带宽权衡。

### 14. [Perf] [AMD] Inkling-2-Small: tuned BF16 GEMM rows for gfx950 TP8 (#55907)
- **代码层面**：新增 `inkling2_small_tp8.csv`（250 行），记录 gfx950 上 M=1~768、N=1896、K=4608 各形状下最优的 GEMM 实现（torch native / hipblaslt / skinny）及 kernel 名、耗时、TFLOPS。
- **新手概念课堂**：这是"调参记录表"——就像游戏里的"最优配装攻略"，不同 M（batch 大小）用不同 kernel 最快。
- **对你有什么影响**：Inkling-2-Small 在 gfx950 TP8 上跑 BF16 GEMM 会自动选最优 kernel，无需手动调。

### 15. [Perf] [AMD] inkling2: single-read attention residual, stacked norm weights read as a view (#55905)
- **代码层面**：新增 `inkling2_attn_res_1pass_hip.py`（302 行），用 Triton 模板生成 per-source-count 的 kernel，每个 program 只读一次源数据到寄存器，同时算 logits 和加权和；支持 1-3 query、1-9 source，hidden 任意；1 query 且 3-9 source 且 ≤64 行时走 HIP kernel。
- **新手概念课堂**：以前是"读两遍书"（第一遍算权重，第二遍求和），现在"读一遍书同时记笔记"，寄存器当草稿纸。
- **对你有什么影响**：AMD 上 inkling2 的 attention residual 更快，但结果不保证 bitwise 一致（归约顺序变了）。

### 16. [Fix] [AMD] inkling2: Keep router ids in range on non-finite rows (#55900)
- **代码层面**：`inkling2_route.py`、`inkling2_route_hip.py`、`sigmoid_gate_topk_renorm.py` 三处把 NaN 检测从 `x == x` 改成位运算 `(x.to(uint32) & 0x7FFFFFFF) > 0x7F800000`，把 NaN 归为 `-inf`；新增测试 `test_route_topk_metadata_ids_stay_in_range_on_non_finite_rows`。
- **新手概念课堂**：负 NaN（inf - inf）在排序时会排到 `-inf` 下面，导致 top-k 选到 padding 列（id 越界）。位运算才能准确识别 NaN。
- **对你有什么影响**：MoE 路由遇到非有限值时不再选到越界 expert id，避免崩溃。

### 17. [Feat] mem_cache: Add standalone EGM KV store and kv_peer_read extensions (#60127)
- **代码层面**：`kvcache/__init__.py` 注册 `kvcache.gather_pages` 和 `kvcache.scatter_pages`（CUDA_ONLY JIT）；`peer_page_gather.py` 把 `_jit_peer_page_gather_module` 泛化为 `_jit_peer_page_module(load, num_blocks)`，新增 `peer_page_kernel`，支持 peer→local 和 local→peer 双向拷贝；peer 侧可以是 NVLink 映射的 GPU KV pool 或 NUMA 节点上的 EGM 主机内存。
- **新手概念课堂**：EGM（Extended GPU Memory）是把主机内存当 GPU 显存用。kv_peer_read 让一张卡能直接读另一张卡或主机内存里的 KV 页。
- **对你有什么影响**：分布式 KV 共享更灵活，支持跨 GPU/主机的页级拷贝，为大规模 KV cache 池化铺路。

### 18. [Feat] router: stripe cold prefill dispatch deterministically across router replicas (#61231)
- **代码层面**：`ARCHITECTURE.md`、`README.md`、`REFERENCE.md` 更新文档；核心逻辑：`cache_aware` 冷 miss 且有 replica 坐标（`--replica-index`/`--replica-count` 或 `--kv-peer-selector`）时，用 URL 排序的固定池 + Router 本地 in-flight 负载做确定性条带；无坐标副本仍用 `power_of_two`；`balanced` 模式新增 `queue_ms` 指标，gap 默认 1500ms。
- **新手概念课堂**：多个 router 副本像多个前台，以前冷请求都涌向"最闲的"（可能撞车），现在按请求哈希条带分到固定前台，避免惊群。
- **对你有什么影响**：多副本 router 部署时冷 prefill 分发更均匀、可预测；`queue_ms` 模式在共享前缀存储池上更准。

### 19. [Fix] benchmark: Use completion time for usage-only steady-state output (#61270)
- **代码层面**：`steady_state.py` 的 `_token_timestamps` 新增分支：当 `ttft == 0.0`、`itl` 为空、`output_len_reported` 为真时，返回 `[start_time + latency]`（完成时刻）；测试新增 `test_usage_only_tokens_are_counted_at_completion`，验证未上报的 cap 不被移动。
- **新手概念课堂**：服务端只回"用了 8 个 token"不告诉每个 token 何时生成，基准测试只能把 8 个 token 都记在完成时刻——但"请求上限 128"不能被当成实际输出。
- **对你有什么影响**：用 usage-only 模式跑稳态基准时，吞吐量计算更准，不会被 cap 虚增。

### 20. [Perf] [AMD] GLM-5.3-Flash: Lighter NextN draft step on gfx950 (#52765)
- **代码层面**：`fused_eh_norm.py` 新增 Triton kernel `_fused_eh_norm_kernel` 和 `fused_eh_norm_triton`，把 `cat(enorm(inputs_embeds), hnorm(previous_hidden))` 三个操作（两个 RMSNorm + 一个 cat）合成一次 launch；`half = tl.program_id(1)` 区分两部分，`BLOCK = next_power_of_2(hidden_size)`，`num_warps=8`。
- **新手概念课堂**：NextN draft step 是投机解码的"草稿生成"阶段。把两个 norm 和 cat 合成一个 kernel，就像把"洗菜+切菜+装盘"合成一个流水线动作。
- **对你有什么影响**：AMD gfx950 上 GLM-5.3-Flash 的投机解码草稿生成更快，端到端延迟下降。

---
> 🤖 Generated by [daily-llm-tracker](https://github.com/ball-out-of-tune/daily-llm-tracker)