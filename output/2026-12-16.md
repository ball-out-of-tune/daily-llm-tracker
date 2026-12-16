# 🚀 vLLM & SGLang 每日更新 — 2026-12-16

> 自动生成于 2026-12-16 12:51 UTC | AI 解读: ✅ 含代码解读

## vllm
## 💡 今日关键词

- **自定义算子不得返回输入内存（Custom Op Aliasing）**：PyTorch 编译的自定义算子如果直接返回输入张量的存储，会触发警告甚至语义错误。今天 Nemotron Shortcut 的修复就是"split finish 必须拷贝共享专家输出"。
  - **为什么社区在关注**：随着 `torch.compile` 深度参与 vLLM 推理，算子别名（aliasing）规则成为隐藏性能与正确性坑；这类 bug 往往只在 TP=1 等边缘配置下出现，暴露了"测试覆盖不到组合"的问题。
  - **对新手意味着什么**：如果你在写自定义 CUDA/Triton 算子，一定要理解 tensor storage 与 view 的区别，这是从"能跑"到"跑对"的分水岭。

- **Rust 前端接管推理服务（Rust Frontend）**：vLLM 正在把 chat、tokenizer、metrics、logprobs 等核心路径用 Rust 重写，今天有 4 个 Rust 相关 commit（logprobs 解码、增量 UTF-8 解码、metrics 导出）。
  - **为什么社区在关注**：Python GIL 与序列化开销已成为大模型服务吞吐瓶颈；Rust 前端意味着更低延迟、更强类型安全，也是 vLLM 向"生产级推理网关"演进的信号。
  - **对新手意味着什么**：会 Rust + 懂推理协议（OpenAI chat 格式、SSE 流式）的人才正在变得稀缺，是差异化竞争点。

- **KV 缓存分层卸载（KV Offload / Tiering）**：把 KV cache 从 GPU 显存卸载到 CPU、文件系统甚至跨节点 P2P，多级存储池化。
  - **为什么社区在关注**：长上下文 + 高并发下显存永远不够；今天有 3 个 commit 涉及 offloading 调度、EC connector、tiering 状态整合，说明这是 vLLM 的核心竞争力方向。
  - **对新手意味着什么**：理解 KV cache 生命周期、异步调度、一致性（cache hit 后如何 commit）是进入推理系统优化的敲门砖。

- **硬件异构适配（AMD ROCm / Intel XPU / SM90）**：今天有 MI355X 配方更新、Intel Arc B60/B70 MoE 配置重调、SM90 路径恢复。
  - **为什么社区在关注**：单一 NVIDIA 生态不再够用，AMD MI 系列和 Intel GPU 正在成为真实部署选项，配置调优（BLOCK_SIZE、GROUP_SIZE_M）直接影响可用性。
  - **对新手意味着什么**：懂 Triton kernel 参数调优 + 各厂商架构差异，是"能落地"的工程能力，而不是只会调 API。

- **多模态与动态工具（Multimodal + Dynamic Tools）**：DeepSeek-VL2 支持设备端归一化、Kimi-K3 保留 system 消息上的动态 tools。
  - **为什么社区在关注**：Agent 化应用需要模型在对话中动态声明工具，多模态预处理也越来越多下沉到 GPU 以避免 CPU 瓶颈。
  - **对新手意味着什么**：多模态预处理管线（图像归一化、token 对齐）和 tool-calling 协议是 Agent 应用的基础设施，值得深入。

## 🧪 重要知识点 & 动手实验

- **知识点 1：PyTorch 自定义算子与张量别名（aliasing）**
  - **是什么**：自定义 op 若直接返回输入 tensor 的 storage（比如 `return x`），PyTorch 的编译/autograd 系统会认为输出与输入共享内存，可能触发 `may not alias any inputs` 警告，并在某些优化下产生错误结果。
  - **为什么重要**：在 vLLM 中，split MoE finish 在 TP=1 时共享专家输出未经 all-reduce，若直接返回，下游可能读到被覆盖的内存，表现为"偶发数值错误"——极难复现。
  - **动手试试**：
    ```python
    import torch

    @torch.library.custom_op("mylib::identity", mutates_args=())
    def identity(x: torch.Tensor) -> torch.Tensor:
        return x  # 故意返回输入

    x = torch.randn(4)
    y = identity(x)
    print("same storage:", y.untyped_storage().data_ptr() == x.untyped_storage().data_ptr())

    # 正确做法：拷贝
    @torch.library.custom_op("mylib::identity_copy", mutates_args=())
    def identity_copy(x: torch.Tensor) -> torch.Tensor:
        return x.clone()

    z = identity_copy(x)
    print("same storage after clone:", z.untyped_storage().data_ptr() == x.untyped_storage().data_ptr())
    ```
  - **预期结果**：第一次输出 `True`（别名），第二次输出 `False`（拷贝）。理解了这一点，你就能看懂 Commit 1 的测试为什么断言 `out.untyped_storage().data_ptr() != memory`。

- **知识点 2：增量 UTF-8 解码与 U+FFFD 边界**
  - **是什么**：流式生成时，一个多字节 UTF-8 字符可能跨多个 token。增量解码器必须暂存不完整字节，直到凑齐一个完整字符才能释放文本；否则会吐出乱码（U+FFFD）。
  - **为什么重要**：Rust 前端今天修复了"straddling token"问题（Commit 4）。如果处理不当，用户在流式输出里会看到 `�` 乱码，这是 LLM 服务最常见的体验 bug 之一。
  - **动手试试**：
    ```python
    # 模拟一个汉字被切成两半（UTF-8 3 字节）
    text = "你好"
    raw = text.encode("utf-8")
    half1, half2 = raw[:4], raw[4:]  # 故意切在字符中间

    print("half1 decode:", half1.decode("utf-8", errors="replace"))
    print("half2 decode:", half2.decode("utf-8", errors="replace"))

    # 正确做法：累积到完整字符再解码
    buf = b""
    for chunk in [half1, half2]:
        buf += chunk
        try:
            print("accumulated:", buf.decode("utf-8"))
            buf = b""
        except UnicodeDecodeError:
            print("still incomplete, buffering")
    ```
  - **预期结果**：单独解码出现 `�`，累积后正确输出"你好"。这就是 Commit 4 中 `determined_len` 函数在做的事——只释放"后续 token 无法改变"的前缀。

- **知识点 3：KV Cache 的 LRU 与"降级"（deprioritize）语义**
  - **是什么**：KV cache 块池用队列管理空闲块。Commit 16 把 `evict_first` 统一为 `deprioritize_blocks`：被卸载/懒存的缓存块应该排在 LRU 尾部，而新释放的未缓存块应排在队头优先被复用。
  - **为什么重要**：如果顺序乱了，刚卸载的块会被立即重新加载（抖动），或未缓存块被无谓驱逐，导致吞吐骤降。
  - **动手试试**：
    ```python
    from collections import OrderedDict

    class ToyPool:
        def __init__(self):
            self.free = OrderedDict()  # block_id -> is_cached
        def free_block(self, bid, cached):
            self.free[bid] = cached
        def deprioritize(self, bid):
            # 移到队尾（LRU 端）
            self.free.move_to_end(bid)
        def alloc(self):
            bid, cached = self.free.popitem(last=False)  # 从队头取
            return bid, cached

    p = ToyPool()
    p.free_block("uncached_new", False)
    p.free_block("cached_old", True)
    p.deprioritize("cached_old")
    print("alloc1:", p.alloc())  # 应拿到 uncached_new
    print("alloc2:", p.alloc())  # 再拿 cached_old
    ```
  - **预期结果**：`alloc1` 返回 `('uncached_new', False)`，`alloc2` 返回 `('cached_old', True)`。理解了队列顺序，就能读懂 Commit 16 的两个测试断言。

- **知识点 4：Rust 中流式 logprobs 的"历史预览"语义**
  - **是什么**：logprobs 中每个候选 token 的文本必须基于"该 token 之前的历史"解码。如果 decoder 状态已经推进到下一个 token，再解码候选会得到错乱的文本（Commit 3）。
  - **为什么重要**：OpenAI 兼容 API 的 logprobs 是很多下游（幻觉检测、置信度分析）的输入，错位会导致分析结果完全错误。
  - **动手试试**：
    ```python
    # 伪代码：理解"preview on history"
    class Decoder:
        def __init__(self): self.history = ""
        def preview(self, token): return self.history + token  # 基于当前历史
        def push(self, token): self.history += token

    d = Decoder()
    candidates_for_first = [d.preview("a"), d.preview("b")]  # 都在 "" 基础上
    d.push("a")
    candidates_for_second = [d.preview("x"), d.preview("y")]  # 都在 "a" 基础上
    print(candidates_for_first, candidates_for_second)
    ```
  - **预期结果**：第一个 token 的候选是 `["a", "b"]`，第二个是 `["ax", "ay"]`。如果顺序搞反（先 push 再 preview），就会得到 `["aa", "ab"]` 这类错误。

- **知识点 5：Triton Fused-MoE 的 `GROUP_SIZE_M` 参数**
  - **是什么**：在 MoE 的 fused kernel 中，`GROUP_SIZE_M` 控制沿 M（token 数）维度的分块分组大小，影响 L2 cache 命中与负载均衡。Intel Arc B60/B70 的配置今天被重新调优（Commit 12）。
  - **为什么重要**：MoE 层是推理的算力大头，参数不调优可能损失 20-50% 性能；缺失 `GROUP_SIZE_M` 甚至会导致 kernel 行为异常。
  - **动手试试**：
    ```python
    # 观察不同 GROUP_SIZE_M 对 L2 复用的影响（简化模拟）
    M, N, K = 8192, 512, 32
    for group_m in [1, 8, 16]:
        # 每个 group 内 M 块共享权重 tile 的加载
        num_groups = M // group_m
        weight_loads = num_groups * (N // 64) * (K // 32)
        print(f"GROUP_SIZE_M={group_m}: ~{weight_loads} weight tile loads")
    ```
  - **预期结果**：`GROUP_SIZE_M` 越大，weight tile 加载次数越少（复用越高），但过大可能导致分组内并行度不足。这正是 Commit 12 里 B60/B70 配置从 256 调到 128、新增 `GROUP_SIZE_M: 8/16` 的原因。

## 🔥 重要更新

- **Commit 9（Fast Start 权重加载重叠）**：模型共享权重加载与 profiling/CUDA graph capture 重叠执行，直接缩短冷启动时间，对大规模多实例部署收益显著。
- **Commit 14（KV Offload 异步刷新）**：把 deferred P2P lookup 从 scheduler 主循环中移出，避免阻塞调度步，是长上下文高并发场景的关键性能优化。
- **Commit 8（安全修复：重定向读取有界）**：同步 HTTP 媒体抓取遇到重定向时不再读取中间响应体，堵住了潜在的 DoS 攻击面，属于安全公告级别。
- **Commit 17（DeepSeek-V4.1 SM90 路径恢复）**：恢复 Hopper 上的 stock 路径，说明模型适配在"专用优化"与"通用正确"之间反复权衡，值得关注其架构取舍。

## 📋 逐条解读

### 1. [Bugfix][Nemotron Shortcut] Never return the split MoE finish's input (#74692)
- **代码层面**：修改 `tests/models/nemotron_shortcut/moe/test_overlap.py`，新增 `test_split_finish_never_returns_its_input`，断言 `finish_staged_split` 返回的每个输出张量 storage 指针都不同于 `shared_output`。另新增 `test_resid_quant_engine.py` 端到端测试，用 `filterwarnings("error:.*may not alias any inputs")` 把警告升级为错误。
- **新手概念课堂**：想象你把一张纸递给同事，同事说"我处理好了"，但递回来的是同一张纸——你以为拿到的是新结果，其实原件可能已被涂改。自定义算子返回输入内存就是这个道理：上游以为得到了独立结果，实际共享存储。测试就是检查"同事是否真的给了你新纸"。
- **对你有什么影响**：普通用户不会直接感知，但 TP=1 部署 Nemotron Shortcut 模型时，之前可能出现的偶发数值错误/乱码会被消除。

### 2. [Bugfix][Rust Frontend] Report raw token bytes in chat logprobs (#74579)
- **代码层面**：`rust/src/chat/src/stream.rs` 和 `tests/chat.rs` 中，把手工构造 `DecodedTokenLogprob { token_id, token, logprob, rank }` 的代码替换为 `DecodedTokenLogprob::from_text(...)` 工厂方法；`Cargo.toml` 增加 `vllm-text` 依赖（test-util feature）。
- **新手概念课堂**：logprobs 里每个候选 token 的"文本"应该是什么？是原始字节解码后的文本，而不是经过特殊处理（如替换、裁剪）的版本。这就像菜单上写"宫保鸡丁"，你不能因为后厨改名就把它印成"宫保鸡丁（新）"。
- **对你有什么影响**：使用 Rust 前端调用 chat API 并请求 logprobs 时，候选 token 文本更准确，下游的置信度分析工具不会再因为文本错位而报错。

### 3. [Bugfix][Rust Frontend] Decode logprob tokens on the chosen history (#74286)
- **代码层面**：`rust/src/text/src/output/decoded.rs` 中，`decoded_text_event_stream` 在循环里先对每个 position 调用 `decode_position_logprobs(&mut **decoder, position)`（在 push token 之前），再 `push_token`；同时移除原来的 `logprobs.positions.truncate(num_tokens)`，改为在匹配 stop string 时用 `positions` 的当前长度构造 `DecodedLogprobs`。`TokenOnlyDecoder` 新增 `preview_token` 方法返回空串。
- **新手概念课堂**：解码候选 token 就像"在历史记录上打字"：你要先看当前历史，再把候选词接上去看结果。如果先敲了词再看历史，你看到的就是"历史+候选+候选"的错位结果。Commit 3 修的就是这个顺序。
- **对你有什么影响**：流式 chat 的 logprobs 中，每个候选 token 的文本现在正确对应"该 token 之前的历史"，OpenAI 兼容性提升。

### 4. [Bugfix][Rust Frontend] Release each character a straddling token completes (#74285)
- **代码层面**：`rust/src/tokenizer/src/incremental.rs` 新增 `determined_len` 函数，剥离字符串尾部最多 3 个 U+FFFD（对应一个不完整字符最多 3 个待定字节），取"确定长度"；`push_token` 中 `produced_text` 判断从 `!string.ends_with('\u{FFFD}')` 改为 `determined > prefix_len`；`new_chunk` 切片从 `[floor_char_boundary(prefix_len)..]` 改为 `[..determined]`。
- **新手概念课堂**：一个多字节字符像拼图，可能分几次才拼完。之前的逻辑是"只要末尾有 `�` 就什么都不吐"，导致"你好"里的"你"已经完整了也被卡住。新逻辑只卡住真正未完成的部分，完整的字符立即释放。
- **对你有什么影响**：流式输出中文、emoji 等非 ASCII 文本时更流畅，不再出现"整段卡住然后突然吐出"的顿挫感。

### 5. [Test] Support single-GPU hosts in KV offload and EC tiering tests (#74560)
- **代码层面**：`tests/v1/ec_connector/unit/tiering/test_layout.py` 和 `tests/v1/kv_connector/unit/offloading_connector/test_scheduler.py` 中，给 `ParallelConfig` 显式加上 `distributed_executor_backend="mp"`，避免测试在单 GPU 机器上尝试探测本地 GPU 数量或启动 worker。
- **新手概念课堂**：测试里模拟"2 张卡"的配置，但机器只有 1 张卡，就会报错。指定 `mp`（multiprocessing）后端就告诉框架"别真的去找卡，按配置模拟就行"。
- **对你有什么影响**：普通用户无感，但 CI 在单 GPU 机器上跑测试更稳定，社区贡献门槛降低。

### 6. [TieriedOffloading][FS] : Cleanup - Consolidate state (#73467)
- **代码层面**：`tests/v1/kv_offload/tiering/test_fs_tier.py` 中，`tier._job_block_counts` 和 `tier._store_jobs` 统一改名为 `tier._job_records`；新增 `test_fs_finished_store_results` 和 `test_fs_finished_load_results` 参数化测试，覆盖已存块跳过、分配失败、部分读等场景。
- **新手概念课堂**：就像把两个抽屉里的东西合并到一个抽屉，并贴上统一标签。之前 store 和 load 各有一套 job 状态记录，容易不同步；合并后单一数据源，bug 更少。
- **对你有什么影响**：使用文件系统 KV 卸载时，store/load 状态查询更一致，边界场景（如部分成功）行为更可预测。

### 7. [Bugfix][Kimi-K3] Keep dynamic tools declared on system messages (#74088)
- **代码层面**：新增 `vllm/renderers/kimi_k3.py` 中的 `_keep_k3_message_tools` 函数，遍历 `messages` 与 `conversation`，对 role 为 `"system"` 或 `"developer"` 且携带 `tools` 列表的消息，把 `tools` 补回解析后的 `conversation`。新增测试 `test_kimi_k3_dynamic_tools.py`。
- **新手概念课堂**：通用解析器只保留 `developer` 消息上的 `tools`（OpenAI 规范），但 Kimi-K3 允许 `system` 消息也声明工具。这个补丁就像"翻译官发现原话被删了一句，把它补回去"。
- **对你有什么影响**：使用 Kimi-K3 模型并在 `system` 消息里动态声明工具时，工具不会再被静默丢弃，Agent 调用能正常工作。

### 8. [Security] Bound synchronous media redirect reads (#71563)
- **代码层面**：`docs/usage/security.md` 更新说明；`tests/entrypoints/e2e/pooling/embed/test_online_vision.py` 的 `gzip_image_server` fixture 新增 `/redirect` 路径（返回 302 指向 `image.png`），并记录每个请求的客户端端口；测试参数化覆盖直接访问和重定向访问。
- **新手概念课堂**：HTTP 重定向时，服务器先返回一个 302 响应（可能带大 body）。如果客户端傻傻地把中间响应体读完再跳转，攻击者可以返回超大 body 造成 DoS。正确做法是看到重定向就丢弃 body，直接请求新地址。
- **对你有什么影响**：服务端抓取用户提供的图片 URL 时，遇到恶意重定向不会耗尽内存/带宽，安全性提升。

### 9. [2/N][Fast Start][Perf] Overlap model share weight loading with profiling and CUDA graph capture (#74149)
- **代码层面**：`vllm/preload/daemon.py` 引入 `wait_for_async_model_load` 和 `abort_async_model_load`，在 `capture_state` 前等待异步加载完成，异常时 abort；`vllm/preload/ipc_backends/base.py` 的 `TensorKind` 新增 `"deferrable_param"`；`vllm/preload/model_share.py` 实现异步加载逻辑。测试中 `enforce_eager` 改为 `False` 以覆盖 CUDA graph 路径。
- **新手概念课堂**：就像餐厅后厨一边备菜（加载权重）一边摆盘（profiling/CUDA graph capture），两条流水线并行，总出餐时间缩短。
- **对你有什么影响**：多实例共享模型权重启动时，冷启动时间缩短，尤其在大模型多副本部署中收益明显。

### 10. [Bugfix][CI] Give the MNNVL reduce-scatter test fixtures the symm_mem_group attribute (#74912)
- **代码层面**：`tests/distributed/test_custom_all_reduce.py` 中两处 fixture 在设置 `communicator.group` 后，补上 `communicator.symm_mem_group = communicator.group`。
- **新手概念课堂**：测试里用假对象模拟 communicator，但新代码会访问 `symm_mem_group` 属性，假对象没这个字段就报 `AttributeError`。补上就相当于给假人装上缺失的零件。
- **对你有什么影响**：普通用户无感，CI 上 MNNVL 相关测试不再误报。

### 11. [Bugfix][Qwen4Exp][LoRA] Guard fused hc_down_silu path against LoRA-wrapped linear (#71918)
- **代码层面**：`vllm/models/qwen4_exp/nvidia/hyperconnection.py` 的 `_down_and_inject` 中，把 `isinstance(..., MergedColumnParallelLinear)` 提取为 `is_plain_linear`，并用它同时守卫 SM100 融合路径和 cutedsl 融合路径。
- **新手概念课堂**：LoRA 会在模块外层包一层 wrapper，此时模块不再是"纯线性层"。融合 kernel 直接读 `module.weight`，会跳过 LoRA 的增量权重，导致结果错误。守卫就是"先确认没被包裹，再走捷径"。
- **对你有什么影响**：Qwen4Exp 模型启用 LoRA 时，hyperconnection 路径不再静默丢失 LoRA 增量，输出正确。

### 12. [Bugfix][XPU][MoE] Fix missing GROUP_SIZE_M and re-tune Intel Arc Pro B60/B70 fused-MoE configs (#73080)
- **代码层面**：多个 `vllm/model_executor/layers/fused_moe/configs/E=10,N=512,device_name=Intel(R)_Arc(TM)_Pro_B60/B70_Graphics.json` 文件中，为每个 M 档位补上 `GROUP_SIZE_M`（8 或 16），并调整 `BLOCK_SIZE_M/N/K`、`num_warps`、`num_stages`。
- **新手概念课堂**：Triton kernel 的配置就像"炒菜的灶台参数"——火候（num_warps）、锅大小（BLOCK_SIZE）、翻锅频率（GROUP_SIZE_M）都要匹配食材量（M）。缺了 GROUP_SIZE_M 就像不知道一次炒几份，调度会乱。
- **对你有什么影响**：在 Intel Arc Pro B60/B70 上跑 MoE 模型，性能提升且不再因缺参数报错。

### 13. [Rust Frontend] Export `vllm:mm_cache_queries` and `vllm:mm_cache_hits` (#74264)
- **代码层面**：`rust/src/chat/src/multimodal/cache.rs` 中，`MultimodalModelInfo` 的缓存查询逻辑新增 `hits` 计数，在命中已有条目、重复项命中（且已缓存）时累加，最后调用 `cache.record_lookups(count, hits)`；测试新增 `mm_cache_counts` 辅助函数验证计数。
- **新手概念课堂**：就像超市收银台统计"来了多少顾客、多少直接拿现成的"。多模态缓存命中率是评估缓存策略效果的核心指标，必须准确上报。
- **对你有什么影响**：监控面板上能看到 Rust 前端的多模态缓存查询数和命中数，便于排查"为什么图片重复上传还是很慢"。

### 14. [KV Offload] Refresh deferred P2P lookups off the scheduler step (#74382)
- **代码层面**：`tests/v1/kv_connector/unit/offloading_connector/test_scheduler.py` 中，`get_manager` lambda 签名从 `lambda: manager` 改为 `lambda *args, **kwargs: manager`，调用点改为 `spec.get_manager(None)`；新增 `test_refresh_request_resolves_deferred_lookup` 和 `test_refresh_request_after_finish_does_not_commit`，验证 `refresh_request` 在调度步之外把 deferred lookup 转为 committed hit，以及请求结束后 late refresh 不会误提交。
- **新手概念课堂**：调度器就像交通指挥，如果每个路口都停下来等"远处车辆是否到达"的回复，整个路口就堵了。把 P2P lookup 的刷新挪到调度步之外，指挥就能继续放行其他车。
- **对你有什么影响**：使用 KV 卸载 + 异步调度的长上下文场景，调度延迟降低，吞吐提升。

### 15. [Rust Frontend] Export `vllm:kv_offload_hint_actions` (#74263)
- **代码层面**：`rust/src/metrics/src/scheduler/kv_connector/offloading.rs` 的 `DEFINITIONS` 数组新增 `vllm:kv_offload_hint_actions` 计数器定义（labels: `action_type`, `outcome`），测试中补充对应样本和 Prometheus 输出断言。
- **新手概念课堂**：Hint action 是上层告诉 KV 卸载层"这块可以保留/丢弃"的指令。导出"执行了多少次、结果如何（applied/ignored/rejected）"的指标，就像给指令系统装了计数器。
- **对你有什么影响**：运维可以通过 Prometheus 监控 KV 卸载提示的执行情况，排查 hint 被拒绝的原因。

### 16. [Core] Remove evict_first and reuse BlockPool.deprioritize_blocks (#74537)
- **代码层面**：`tests/v1/core/test_kv_cache_utils.py` 新增 `test_block_pool_free_and_deprioritize_blocks_ordering` 验证 `free_blocks` + `deprioritize_blocks` 后队列顺序为 `[uncached, deprioritized, LRU]`；`tests/v1/simple_kv_offload/test_scheduler.py` 新增 `test_lazy_store_preserves_leading_uncached_blocks` 验证懒存场景下未缓存块仍排在最前。
- **新手概念课堂**：空闲块队列像排队领号：新释放的未缓存块应该排最前（马上能用），被卸载的缓存块排中间（保留数据但让位），最久未用的排最后（优先淘汰）。之前的 `evict_first` 逻辑与 `deprioritize_blocks` 重复，统一后语义更清晰。
- **对你有什么影响**：KV 缓存卸载场景下块复用顺序更合理，减少不必要的重加载和抖动。

### 17. [Model][DSv4.1] Restore the stock path on SM90 (#74658)
- **代码层面**：`.buildkite/test_areas/models_basic.yaml` 删除 SM80/SM90 Decode 的 nightly job；`tests/models/deepseek_v41/nvidia/specialized_decode/ampere/test_all_gather.py` 删除 `test_hopper_column_gathers`；删除 `tests/models/deepseek_v41/nvidia/specialized_decode/hopper/test_mhc_all_reduce.py` 整个文件；相关代码路径回退到 stock 实现。
- **新手概念课堂**：就像某条专用高速路（Hopper 专用 kernel）维护成本高、收益不确定，决定先关闭，车辆走通用道路（stock 路径）。这是"专用优化 vs 通用正确"的典型权衡。
- **对你有什么影响**：在 H100（SM90）上跑 DeepSeek-V4.1 时走通用路径，行为更可预测，但可能失去部分专用优化性能。

### 18. [Recipe][ROCm] DeepSeek-V4.1-Flash: MI355X AgentX presets on the main nightly (InferenceX #5603) (#74797)
- **代码层面**：`recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` 更新 `date_updated`，`mi355x_agentx` preset 的 source 从 InferenceX #5195 改为 #5603，image 从分支构建改为 main nightly `a7969e711`，删除 `c2_tp4` 等旧并发点，更新 description 中的并发范围描述。
- **新手概念课堂**：Recipe 就像"菜谱"——告诉用户在特定硬件上用什么镜像、什么参数跑模型。这次更新把"私人定制版镜像"换成"官方 nightly 镜像"，降低了复现门槛。
- **对你有什么影响**：在 AMD MI355X 上部署 DeepSeek-V4.1-Flash 时，可直接用官方 nightly 镜像，无需寻找特定分支构建。

### 19. [MM] Support mm_device_do_normalize for DeepSeek-VL2 (#72717)
- **代码层面**：`docs/design/mm_processing.md` 表格新增 `deepseek-vl2` 行；`tests/models/multimodal/generation_ppl_test/ppl_utils.py` 的 `vqa_ppl_test` 新增 `chat_template` 参数；新增 `tests/models/multimodal/generation_ppl_test/test_deepseek_vl2.py`，包含 DeepSeek-VL2 的 chat template 和 `mm_device_do_normalize` 参数化测试。
- **新手概念课堂**：图像归一化（减均值除方差）传统在 CPU 做，但多模态模型输入量大，CPU 成为瓶颈。`mm_device_do_normalize` 把归一化搬到 GPU，就像"在厨房直接切菜而不是运到客厅再切"。
- **对你有什么影响**：使用 DeepSeek-VL2 模型时，可开启设备端归一化加速图像预处理，PPL 测试保证数值等价。

### 20. [Bugfix][EC] Preserve republished filesystem entries after a read miss (#74540)
- **代码层面**：`tests/v1/ec_connector/unit/tiering/test_filesystem.py` 新增 `test_missing_reads_preserve_republished_entry`，用 `SplitPollExecutor` 逐次投递 I/O 完成事件，模拟"两次读失败后、poll 之前对端重新发布同 key"的场景，断言第一次失败 poll 后索引不包含该 key，重新 lookup 后第二次 poll 失败也不应清除已重新发布的索引。`vllm/distributed/ec_transfer/ec_connector/tiering/executor.py` 相应修改完成事件的索引更新逻辑。
- **新手概念课堂**：就像你点了外卖（读文件），送餐失败（read miss），但邻居同时帮你重新下单了同一份（republish）。如果失败通知把你新下的单也取消了，就白忙一场。修复就是"失败通知只清理它自己对应的那次请求"。
- **对你有什么影响**：使用 EC（弹性缓存）文件系统分层时，并发读写同一 key 不会再因过期失败通知而丢失有效条目，减少重复 I/O。

## sglang
## 💡 今日关键词

- **关键词：PD 分离（Prefill-Decode Disaggregation）**
  - 一句话通俗解释：把"读题算答案"（Prefill）和"逐字写答案"（Decode）拆到两台机器上跑，各自优化。
  - 为什么社区在关注：今天有 4 个 commit（#55984、#43533、#58623、#58680）都在修 PD 分离的传输字节计算、混合 KV 池、模拟器和性能测试，说明 PD 分离已经从"能用"进入"大规模生产调优"阶段。
  - 对新手意味着什么：如果你在做推理系统，PD 分离的 KV 传输、内存布局是必学方向，岗位需求大且门槛高，值得投入。

- **关键词：AMD/ROCm 异构适配**
  - 一句话通俗解释：让同一套代码也能在 AMD 显卡上高效运行。
  - 为什么社区在关注：今天至少 5 个 commit（#58696、#58633、#58076、#57854、#58643）都是 AMD 相关，涵盖融合 kernel、流水线深度、AITER 版本升级，说明 AMD 生态正在快速补齐。
  - 对新手意味着什么：如果你会写 Triton/HIP kernel，AMD 方向竞争比 NVIDIA 少、机会多，是差异化竞争力。

- **关键词：MoE 融合 kernel 优化**
  - 一句话通俗解释：把多个小算子"打包"成一个 GPU 内核一次算完，减少来回读写内存。
  - 为什么社区在关注：#58696、#58633 把 RMSNorm 和加权求和融合，#47502 修 TRT-LLM 路由，说明 MoE 模型的算子融合是性能优化主战场。
  - 对新手意味着什么：学会读 Triton kernel 并理解"融合为什么快"，是进入推理性能优化的最佳切入点。

- **关键词：FP4 量化与 PTX 内联汇编**
  - 一句话通俗解释：用 4 位存一个数（比 16 位省 4 倍内存），并手写 GPU 汇编做超快解码。
  - 为什么社区在关注：#53503 用 PTX 内联汇编把 FP4 键解码成 BF16，说明低比特量化正在从研究走向生产。
  - 对新手意味着什么：量化是模型压缩的核心技能，理解"位操作 + 缩放因子"的数学原理比背 API 更重要。

- **关键词：NPU（昇腾）生态建设**
  - 一句话通俗解释：让模型也能在华为昇腾芯片上跑。
  - 为什么社区在关注：#53667、#58680、#44321 三个 NPU commit，说明国产芯片的推理支持正在系统化。
  - 对新手意味着什么：国内昇腾岗位需求增长快，懂 NPU 后端适配的人才稀缺。

## 🧪 重要知识点 & 动手实验

- **知识点 1：KV 传输字节数为什么要按"每个 state 组件自己的长度"算**
  - **是什么**：PD 分离时，Prefill 机器要把 KV 缓存传给 Decode 机器，需要统计"传了多少字节"用于监控/计费。Commit #55984 修了一个 bug：原来把所有 state 组件的长度加总后乘以索引数，但不同组件（如 DSA 主索引、DSA 尾部、KDA 状态）长度完全不同，混算会算出错误字节数。
  - **为什么重要**：如果字节数算错，监控指标失真、限流/计费出错；更严重的是像 DSA_TAIL 这种"一个 ring row 分两段"的特殊结构，直接按索引数乘会算错几十倍。不懂这个坑，排查"为什么带宽监控对不上"会卡很久。
  - **动手试试**：
    ```python
    # 模拟 commit 的逻辑：按组件分别计算
    kv_item_lens = [128, 128]          # 每个 KV 索引占 128 字节
    state_item_lens = [[64], [32, 32]] # 两个 state 组件，第二个分两段
    state_types = ["DSA", "DSA_TAIL"]

    # 旧逻辑（错误）：所有 state 长度相加再乘索引数
    old_total = sum(x for comp in state_item_lens for x in comp) * 10

    # 新逻辑（正确）：每个组件单独算
    new_total = 0
    for i, comp in enumerate(state_item_lens):
        item_bytes = sum(comp)
        if state_types[i] == "DSA_TAIL":
            num_indices = 10 // 2  # ring_size=2，两段合一条
            item_bytes //= 2
        else:
            num_indices = 10
        new_total += num_indices * item_bytes
    print("旧:", old_total, "新:", new_total)
    ```
  - **预期结果**：看到旧逻辑和新逻辑数字不同，理解"混合结构必须按组件分别计算"。

- **知识点 2：Triton kernel 融合——把 RMSNorm 和加法塞进一次内存读写**
  - **是什么**：RMSNorm 是 `x / sqrt(mean(x²)) * w`，加法是 `a + b`。分开跑要读两次写两次显存；融合后一次读入、一次算出、一次写出。Commit #58633 把"共享专家 RMSNorm + 路由输出相加"合成一个 kernel。
  - **为什么重要**：GPU 瓶颈常是显存带宽而非算力，减少读写次数直接提速。融合时要注意"精度顺序"——commit 里特意写 `.to(tl.bfloat16).to(tl.float32)` 来匹配"先存 BF16 再相加"的原始行为，否则数值会漂移。
  - **动手试试**：
    ```python
    import torch, triton, triton.language as tl

    @triton.jit
    def fused_norm_add(x_ptr, w_ptr, add_ptr, out_ptr, N, eps, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(x_ptr + offs, mask=mask).to(tl.float32)
        w = tl.load(w_ptr + offs, mask=mask).to(tl.float32)
        rms = tl.sqrt(tl.sum(x * x) / N + eps)
        a = (x / rms * w).to(tl.bfloat16).to(tl.float32)
        r = tl.load(add_ptr + offs, mask=mask).to(tl.float32)
        tl.store(out_ptr + offs, (a + r).to(tl.bfloat16), mask=mask)

    N = 1024
    x = torch.randn(N, dtype=torch.bfloat16, device='cuda')
    w = torch.ones(N, dtype=torch.bfloat16, device='cuda')
    add = torch.randn(N, dtype=torch.bfloat16, device='cuda')
    out = torch.empty_like(x)
    fused_norm_add[(1,)](x, w, add, out, N, 1e-6, BLOCK=1024)
    print("融合结果前5个:", out[:5])
    ```
  - **预期结果**：能跑出结果，且对比"分开做 norm 再 add"数值几乎一致。

- **知识点 3：FP4 量化——为什么 4 位能表示一个数**
  - **是什么**：FP4（e2m1）用 1 位符号 + 2 位指数 + 1 位尾数表示一个数，再乘一个共享的块缩放因子（e8m0 指数）。Commit #53503 用 PTX 指令 `prmt`、`fma.rn.bf16x2` 把 4 位码快速解成 BF16。
  - **为什么重要**：FP4 把 KV 缓存压到 1/4，长上下文场景显存直接省 75%。但解码必须"位精确"——commit 注释里强调 `-0.0` 也要一致，否则训练/推理数值对不上。
  - **动手试试**：
    ```python
    # 手动模拟 e2m1 解码（不依赖 GPU）
    def e2m1_decode(code: int) -> float:
        sign = (code >> 3) & 1
        exp = (code >> 1) & 3
        mant = code & 1
        # e2m1: exp==0 -> subnormal, 否则 2^(exp-1) * (1 + mant/2)
        if exp == 0:
            val = 0.5 * mant
        else:
            val = (2 ** (exp - 1)) * (1 + mant * 0.5)
        return -val if sign else val

    for code in range(16):
        print(f"code={code:04b} -> {e2m1_decode(code)}")
    ```
  - **预期结果**：打印出 16 个值，包括 0、±0.5、±1、±1.5、±2、±3、±4、±6，理解"4 位能表达 16 个离散值"。

- **知识点 4：排序的比较函数为什么必须是"全序"**
  - **是什么**：Rust 的 `sort_by` 要求比较函数满足全序（任意两元素可比、传递、反对称），否则会 panic。Commit #58642 修了路由器的负载比较器：有估算队列时间的 worker 按估算比，没估算的按等待 token 比，混在一起就不满足传递性。
  - **为什么重要**：这不是理论问题——混合集群里有些 worker 空闲没上报估算值，排序时直接 panic 导致请求任务崩溃。理解"为什么不能随便写比较函数"能避免线上事故。
  - **动手试试**：
    ```python
    # 演示非全序导致排序不一致
    workers = [
        {"id": "A", "est": 5.0, "waiting": 100},  # 有估算
        {"id": "B", "est": 10.0, "waiting": 50},  # 有估算
        {"id": "C", "est": None, "waiting": 75},  # 无估算
    ]
    def cmp(a, b):
        if a["est"] is not None and b["est"] is not None:
            return -1 if a["est"] < b["est"] else 1
        return -1 if a["waiting"] < b["waiting"] else 1
    # A vs B: A赢(est小); B vs C: B赢(waiting小); A vs C: A输(waiting大) -> 环！
    print("A<B?", cmp(workers[0], workers[1]) < 0)
    print("B<C?", cmp(workers[1], workers[2]) < 0)
    print("C<A?", cmp(workers[2], workers[0]) < 0)  # True -> 循环，违反传递性
    ```
  - **预期结果**：看到 A<B、B<C、C<A 同时成立，理解"比较函数会形成环"。

- **知识点 5：模拟器里的 PP（流水线并行）为什么要把页面字节"还原"成完整模型**
  - **是什么**：PP 把模型层分到多张卡，每张卡只存一部分层。Commit #58623 修了模拟器：计算 KV 传输字节时，单卡只看到自己那部分层的字节，需要按"该阶段占总层数比例"还原成完整模型字节，否则估算带宽偏小。
  - **为什么重要**：模拟器用来预测真实性能，如果字节算错，预测的传输时间就不准，选型/扩容决策会错。
  - **动手试试**：
    ```python
    # 模拟 PP 场景下页面字节还原
    total_layers = 80
    pp_size = 4
    local_page_bytes = 1024  # 单卡上看到的字节
    # 假设每阶段层数相等
    stage_layers = total_layers // pp_size
    full_page_bytes = round(local_page_bytes / (stage_layers / total_layers))
    print(f"单卡看到 {local_page_bytes} 字节 -> 完整模型 {full_page_bytes} 字节")
    ```
  - **预期结果**：看到还原后的字节数 = 单卡字节 × pp_size，理解"分片要还原"。

## 🔥 重要更新

- **#55984（PD 传输字节计算修复）**：修复了混合 state 结构（DSA/DSA_TAIL）下传输字节统计错误，直接影响 PD 分离的监控和限流准确性，生产环境必看。
- **#43533（PD/HiSparse 混合 DSA KV 池支持）**：让 GLM-5.3-Flash 这类混合 DSA/KDA 模型能在 PD 分离下用 HiSparse，把 DSA KV 放主机内存、KDA 状态留 GPU，是长上下文高并发的关键能力。
- **#58642（路由器排序 panic 修复）**：修复了混合集群下 `sort_by` 因比较函数非全序导致的 panic，是线上稳定性问题，用 sgl-router 的团队应关注。
- **#47502（FP8 TRT-LLM 路由修复）**：修了"仅 padding 边界"时错误退回标准路由的性能退化，MoE + FP8 + TRT-LLM 组合的团队受益。

## 📋 逐条解读

### 1. [Fix] pd: Size each state component's transfer bytes by its own item lengths (#55984)
- **代码层面**：改 `disaggregation/common/conn.py`。删掉 `state_item_lens_sum`（所有 state 长度总和），新增 `_transfer_state_bytes` 字段；`_record_transfer_indices` 里改为按每个 state 组件的 `state_types[i]` 和 `state_item_lens[i]` 单独算字节，DSA_TAIL 特殊处理（ring row 两段合一），DSA 分片时只算本 rank 的页。
- **新手概念课堂**：就像寄快递，以前把所有包裹尺寸加总再乘件数（错），现在每个包裹按自己的尺寸算（对）。DSA_TAIL 像"一个箱子拆成两半寄"，要合并算一个。
- **对你有什么影响**：PD 分离的带宽监控数字变准确了，限流/计费不再偏。

### 2. [Feat] model/ergo: Enable guarded Prims-TS attention and probability kernels (#54807)
- **代码层面**：改 `trtllm_mha_backend.py`，新增 `_init_prims_ts` 和 `_prims_ts_kv_layout_compatible`，在满足计算能力、KV 布局、batch size（≤64）、KV head 数（≥4）等条件时才启用 Prims-TS 内核；docs 里删掉两个手动开关环境变量。
- **新手概念课堂**：像"自动挡"——以前要手动拨开关（环境变量）才能用新引擎，现在系统检测路况（硬件、布局、batch）自动决定用不用，避免新手误用导致慢或错。
- **对你有什么影响**：Ergo 模型在合适硬件上自动获得更快注意力内核，不用手动配环境变量。

### 3. [Feat] model/ergo: Add host-backed routed experts for single-node serving (#54788)
- **代码层面**：新增 `host_backed_experts.py`（490 行），`fused_moe_triton/layer.py` 加 `host_backed_weights` 参数，检查与 paged experts/KT-EP/MegaMoE 互斥，用 pinned host memory 存专家权重并通过 CUDA view 访问。
- **新手概念课堂**：GPU 显存不够放所有专家权重时，把不常用的放主机内存（pinned，方便 GPU 直接读），像"书桌放不下，把大部头放书架上，需要时再拿"。
- **对你有什么影响**：单机部署大 MoE 模型时，显存压力降低，能跑更大的模型。

### 4. [Perf] diffusion/qwen-image-2.1: Build the VAE decoder's JIT modules together at mount (#52638)
- **代码层面**：`bias_residual_add_jit.py` 和 `channel_rmsnorm_silu_nhwc_jit.py` 新增 `*_builder` 工厂函数，返回 `functools.partial`，供 `parallel_compile` 并行编译多个 JIT 模块。
- **新手概念课堂**：以前每个 kernel 第一次用时才编译（像"点菜才现做"），现在把菜单一次交给厨房并行做（"预制备餐"），首次请求不卡。
- **对你有什么影响**：Qwen-Image 2.1 的 VAE 解码首次调用更快，冷启动延迟降低。

### 5. [Perf] [NVIDIA] dsv41-flash: Decode paged Indexer fp4 keys to bf16 with packed PTX (#53503)
- **代码层面**：`fp4_indexer.py` 用 `tl.inline_asm_elementwise` 写 PTX 内联汇编，`prmt`/`and`/`mad`/`fma.rn.bf16x2` 把 4 位 FP4 码两两解成 BF16，替代原来的 Triton 逐位运算；加对齐断言（`data_ptr() % 4 == 0`）。
- **新手概念课堂**：FP4 像"压缩饼干"，PTX 汇编像"专用开罐器"——用硬件原生指令一次开两个，比软件逐个拆快得多。
- **对你有什么影响**：DeepSeek V4.1 Flash 的 Indexer 解码更快，长上下文检索提速。

### 6. [Test] dspark_mla: Build the draft reload test's module through its own constructor (#58666)
- **代码层面**：`test_dspark_mla_reload.py` 新增 `_Draft(nn.Module)` 类，借用 `MistralDSparkMLADraftModel.load_weights` 方法，用正常构造函数替代 `__new__` 绕过。
- **新手概念课堂**：以前测试"偷懒"跳过构造函数直接造对象（像"不组装直接拿零件"），现在造个轻量替身（"简化版真车"）跑真实方法，测试更可信。
- **对你有什么影响**：测试更贴近真实行为，减少"测试通过但线上崩"的风险。

### 7. [Test] [AMD] diffusion: Allow for cold AITER builds in the GLM-Image AR test (#58643)
- **代码层面**：`test_ar_models.py` 在 `torch.version.hip` 为真时给服务器命令加 `--srt-encoder-timeout 300`，并修了个 f-string 小问题。
- **新手概念课堂**：AMD 上首次编译 AITER 内核很慢（像"第一次开机要预热"），测试超时从 100 秒放宽到 300 秒，避免误报失败。
- **对你有什么影响**：AMD 用户跑 GLM-Image 测试不再因冷编译超时失败。

### 8. [Feat] PD/HiSparse: Support hybrid DSA KV pools in PD serving (#43533)
- **代码层面**：`hisparse.cuh` 修了 `token_pos < seq_len` 边界检查；docs 更新 GLM-5.3-Flash 支持说明；混合 DSA/KDA 模型下 DSA KV 放主机池、KDA 状态留 GPU，要求 TileLang 后端。
- **新手概念课堂**：HiSparse 像"只把常用的书放桌上"（GPU 热缓冲），其余在书架（主机内存）。混合模型像"两种书（DSA/KDA）"，一种放书架一种留桌上，各得其所。
- **对你有什么影响**：GLM-5.3-Flash 等混合模型能在 PD 分离下用 HiSparse，长上下文并发能力提升。

### 9. [Refactor] sglang-processor: Generalize render_request_with_images to render_request_with_media (#58660)
- **代码层面**：Rust 侧 `render_request_with_images` 改名为 `render_request_with_media`，返回 `MediaPrompt`（含 `MediaRef` 列表和 `MediaPlaceholders`），新增 `media_placeholders()` 查询方法；docs 和 skill 文档同步更新。
- **新手概念课堂**：以前接口只处理"图片"，现在泛化成"媒体"（图片/视频），像"只收信件的窗口改成收所有快递"，为未来扩展留口子。
- **对你有什么影响**：MiniMax-M3 的多模态请求处理更通用，未来支持视频等媒体更顺。

### 10. [Perf] [AMD] ergo: Fuse routed expert RMSNorm and weighted top-k sum (#58696)
- **代码层面**：`kernels/ops/moe/ergo.py` 新增 `_ergo_finalize_local_kernel` Triton kernel 和 `finalize_local_routes` 函数，把 top-k 路由的 RMSNorm 和加权求和融合，按输出列切分（`splits` 最多 8），每 workgroup 算完整行 RMS。
- **新手概念课堂**：以前要"归一化→写回→读出来→加权求和→写回"（多次显存往返），现在一次读完算完写完（"一趟搬完所有砖"）。
- **对你有什么影响**：AMD gfx950 上 Ergo 模型 MoE 层更快，prefill 提速。

### 11. [Perf] [AMD] ergo: Fuse shared expert rmsnorm and routed output addition (#58633)
- **代码层面**：`fused_rmsnorm.py` 的 `fused_rmsnorm_kernel` 加 `post_add_ptr` 参数，在 norm 后直接加 `post_add` 再存；`ergo.py` 在 gfx95 且 BF16 连续时走融合路径。
- **新手概念课堂**：和上一条类似——"归一化"和"加法"两个动作合成一个，省一次显存读写。注意精度顺序：先转 BF16 再转回 FP32 相加，保证和分开做结果一致。
- **对你有什么影响**：AMD 上 Ergo 共享专家路径更快。

### 12. [Test] [NPU] weight-versions: Add e2e test on npu (#53667)
- **代码层面**：新增 `test_npu_weight_version_spans.py`，启动带 `--enable-prefill-weight-versions` 的 NPU 服务器，发两个前缀共享的请求，验证 `POST /update_weight_version` 的 span 归因。
- **新手概念课堂**：权重版本像"书的版次"，更新权重后要能追踪"哪个请求用的是哪版"，测试验证这个追踪在 NPU 上正确。
- **对你有什么影响**：NPU 用户用权重版本功能更有保障。

### 13. [Fix] [AMD] qsa: Run the prefill indexer kernels with one pipeline stage on ROCm (#58076)
- **代码层面**：`qsa/mqa.py` 删掉 `_prefill_num_stages` 动态计算函数，改为 `_PREFILL_NUM_STAGES = 1 if is_hip() else 3`，因为 TileLang HIP 代码生成在 ≥2 阶段且符号 trip count 时会报错。
- **新手概念课堂**：流水线阶段像"工厂流水线工位"，3 工位在 NVIDIA 上没问题，但 AMD 的 TileLang 编译器暂时处理不了"循环次数不固定 + 多工位"，只能先用 1 工位（慢点但能跑），等 TileLang 升级再恢复。
- **对你有什么影响**：AMD 上 QSA prefill 不再编译失败，能跑通了（性能待 TileLang 升级后恢复）。

### 14. [Test] [NPU] glm5.3: align the 32P 128k perf case with ascend_ops and mooncake (#58680)
- **代码层面**：`test_npu_glm_5_3_...py` 大改：加 Mooncake 检测（装了就用 mooncake 后端否则 ascend），更新环境变量（`SGLANG_ENABLE_SPEC_V2`、`DEEPEP_HCCL_BUFFSIZE` 等），调整 PP 层分区，est_time 从 5400 降到 3600。
- **新手概念课堂**：性能测试像"赛前调车"，把轮胎（环境变量）、引擎（后端）都调到和正式比赛（Wiki 记录）一致，测出的成绩才有参考价值。
- **对你有什么影响**：NPU 用户参考该配置能复现 GLM-5.3 PD 分离性能。

### 15. [Refactor] kernels: Share lazy registration, staged MoE dispatch and test helpers (#58453)
- **代码层面**：`fused_op.py` 的 `BACKEND_METHODS` 从手写字典改为按 `KernelBackend` 枚举自动生成（`forward_{name.lower()}`）；`registry.py` 统一 `register_op`；docs 更新注册规范。
- **新手概念课堂**：以前每个后端方法名手写（容易漏、易错），现在"按枚举自动推导名字"，像"用模板生成报表"而不是"手抄"。
- **对你有什么影响**：加新后端更简单，代码更一致，间接减少 bug。

### 16. [Fix] sgl-router: Make the prefill load comparator a total order (#58642)
- **代码层面**：`power_of_two.rs` 更新注释说明；`engine_ranking.rs` 新增 `prefill_queue_ms` 函数：有估算用估算，无估算且无等待任务算 0，无估算但有等待任务算 `INFINITY`（排最后），使比较函数满足全序。
- **新手概念课堂**：比较函数像"裁判规则"，必须任意两人都能分出高下且不循环（A>B、B>C 则 A>C）。以前"有估算的按估算、没估算的按等待"混着比会形成环，Rust 排序直接 panic。
- **对你有什么影响**：混合集群下 sgl-router 不再因排序 panic 导致请求任务崩溃。

### 17. [Fix] moe: Keep FP8 TRT-LLM in-kernel routing for padding-only TopK bounds (#47502)
- **代码层面**：`topk.py` 新增 `needs_select_experts` 属性和 `select_experts_hooks_enabled` 函数；`layer.py` 和 `flashinfer_trtllm.py` 改用 `needs_select_experts` 判断是否退回标准路由，仅 padding 边界时保留内核内路由。
- **新手概念课堂**：以前"只要有任何特殊标记就退回慢路径"，现在"只有真需要 select_experts 的工作（重映射、捕获、记录）才退回"，padding 只是"多余的行，算完丢掉即可"，不必退回。
- **对你有什么影响**：MoE + FP8 + TRT-LLM 在有小 batch padding 时不再性能退化。

### 18. [Fix] simulator: Support PP>1 BLOCKING PD and CP/DCP folding with attention-DP (#58623)
- **代码层面**：`disaggregation.py` 新增 `_full_model_page_bytes`（按 PP 阶段层数比例还原完整模型字节），poll 归约加 `pp_rank == 0` 条件；`parallel.py` 移除 `attn_cp_size`/`dcp_size`/`enable_prefill_cp` 的"不支持"限制，支持 CP/DCP folding。
- **新手概念课堂**：模拟器像"沙盘推演"，以前 PP>1 时只看到单卡字节（低估传输量），现在按层比例还原；以前不支持 CP/DCP，现在支持了，能模拟更多并行配置。
- **对你有什么影响**：用模拟器做容量规划时，PP>1 和 CP/DCP 配置的预测更准。

### 19. [Chore] [AMD] aiter: bump gfx1250 pin to e279372e (#57854)
- **代码层面**：`docker/rocm.Dockerfile` 里 gfx1250 的 `AITER_COMMIT_DEFAULT` 从 `58b435276` 升到 `e279372e`，注释说明包含统一注意力重构和 FlyDSL SwiGLU epilogue 融合。
- **新手概念课堂**：AITER 是 AMD 的算子库，像"显卡的驱动程序升级"，新版本修 bug、加融合内核，Flux.2 等模型受益。
- **对你有什么影响**：AMD gfx1250 用户构建镜像后获得更快内核和修复。

### 20. [Perf] [NPU] DSA: Enable token sharding with DCP KV gathering (#44321)
- **代码层面**：`ascend_backend.py` 的 `_forward_sparse_dcp_gathered` 加 `forward_batch` 和 `dsa_token_shard_plan` 参数，根据 `extend_crop_free` 决定 `sparse_mode`（0 或 3），用 `dsa_token_shard_cumulative_key_lens` 算 KV 长度；`dcp_extend_gather.py` 扩展元数据。
- **新手概念课堂**：DCP（Decode Context Parallel）把长上下文 KV 分到多卡，token sharding 把 token 也分片；两者结合要正确传递"每个请求的 KV 长度"，否则稀疏注意力会读错位置。
- **对你有什么影响**：NPU 上 DSA 模型的长上下文 decode 能同时用 DCP 和 token sharding，并发和吞吐提升。

---
> 🤖 Generated by [daily-llm-tracker](https://github.com/ball-out-of-tune/daily-llm-tracker)