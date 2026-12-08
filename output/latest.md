# 🚀 vLLM & SGLang 每日更新 — 2026-12-08

> 自动生成于 2026-12-08 12:20 UTC | AI 解读: ✅ 含代码解读

## vllm
## 💡 今日关键词

- **关键词：Rust 前端全面铺开**
  - 一句话解释：vLLM 正在把 API 网关层从 Python 迁移到 Rust，一天内 8 个 commit 都在补 Rust 前端的路由/参数兼容性。
  - 为什么社区在关注：说明 vLLM 把"高性能网关"当作核心竞争点，Python 只保留引擎内核。这是"控制面用 Rust、数据面用 C++/CUDA"的架构趋势。
  - 对新手意味着什么：Rust + 推理服务是稀缺组合，会 Rust 又懂 LLM serving 的人非常值钱；现在读 vLLM 的 `rust/src/server` 就是最好的入门材料。

- **关键词：KV Cache 连接器/分层存储**
  - 一句话解释：KV Cache 不再只放 GPU 显存，可以卸载到 CPU、磁盘、S3、Azure Blob，甚至跨节点 P2P 传输。
  - 为什么社区在关注：长上下文 + 大模型让显存成为瓶颈，KV 复用/卸载是降本最直接的手段。今天同时有 Mooncake 连接器修 socket 上限、Azure Blob 后端、握手元数据修复三个 commit。
  - 对新手意味着什么：分布式存储 + 推理系统交叉领域，是当前最热的工程方向之一，懂 RDMA/ZMQ/对象存储会非常吃香。

- **关键词：多模态预处理与截止时间**
  - 一句话解释：图片/视频/音频的下载、解码、预处理都有超时和缓存，今天修了异步抓取没有总 deadline 的 bug，还加了 shm 缓存命中跳过解码。
  - 为什么社区在关注：多模态请求的延迟大头往往不在模型，而在"取图+解码"，这是生产环境最常见的长尾延迟来源。
  - 对新手意味着什么：性能优化不只有 kernel，I/O 与预处理流水线同样重要，这是最容易做出可见收益的方向。

- **关键词：异构硬件后端（XPU / ROCm / Hopper 专用 kernel）**
  - 一句话解释：同一份 vLLM 代码要跑在 NVIDIA、AMD、Intel 上，今天有 ROCm 的 DeepSeek V4.1 修复、Intel XPU_ATTN 新后端、Hopper 专用 FP8 kernel。
  - 为什么社区在关注：推理成本压力下，客户不再只买 NVIDIA，多硬件适配是商业化必需。
  - 对新手意味着什么：写 Triton/CUDA/XPU kernel 的人极度稀缺，从读一个 attention backend 开始切入最实际。

- **关键词：OpenAI/Anthropic 协议兼容性细节**
  - 一句话解释：`refusal` 字段回放、`disable_parallel_tool_use: null`、beam search、`repetition_detection` 缺省值……这些"小字段"决定客户端能不能无缝切换。
  - 为什么社区在关注：vLLM 想吃掉 OpenAI/Anthropic 的存量客户端，协议兼容度就是护城河。
  - 对新手意味着什么：读懂 API 契约、写序列化/反序列化测试，是进入 LLM 基础设施最平缓的入口。

## 🧪 重要知识点 & 动手实验

- **知识点 1：KV Cache 连接器与握手元数据（分布式）**
  - **是什么**：多个 vLLM 实例之间要传 KV Cache（比如 P/D 分离：prefill 机器算完把 KV 传给 decode 机器），双方要先"握手"交换元数据，元数据用 `(pp_rank, tp_rank)` 做 key。
  - **为什么重要**：如果两个 worker 用了同一个 key，元数据会互相覆盖，导致连错对端、传输失败。Commit 3 修的就是 PCP（prefill context parallel）场景下多个 rank 共享 key 的冲突。不懂并行拓扑，你根本看不出这是 bug。
  - **动手试试**：
    ```bash
    # 跑今天新增的握手元数据测试
    cd vllm
    pytest tests/v1/kv_connector/unit/test_handshake_pp_aggregation.py -v
    ```
    再打开 `vllm/v1/worker/gpu_worker.py` 的 `get_kv_connector_handshake_metadata`，看它如何根据 `pcp_rank` / `dcp_size` 决定返回 `None` 还是 `{(0, pcp_rank): meta}`。
  - **预期结果**：三个参数化用例全绿；你能说清"PCP 无 DCP 时，非 0 号 PCP rank 不上报，因为它持有的是 0 号 rank 的副本"。

- **知识点 2：文件描述符上限与 ZMQ socket 耗尽（系统编程）**
  - **是什么**：Linux 每个进程能打开的 fd 有上限（`RLIMIT_NOFILE`）；libzmq 每个 context 默认最多 1023 个 socket。每次 KV pull 要占 2 个 socket。
  - **为什么重要**：600 个并发 pull 就会触发 `EMFILE`（Too many open files），表现为"莫名其妙的传输失败"。这是典型的"压测才暴露、线上才炸"的问题，Commit 2 同时修代码和加了回归测试。
  - **动手试试**：
    ```bash
    # 看当前 shell 的 fd 上限
    ulimit -n
    # 看某个进程实际用了多少 fd
    ls /proc/self/fd | wc -l
    # 临时提高
    ulimit -n 8192 && ulimit -n
    ```
    然后读 `tests/v1/kv_connector/unit/test_mooncake_connector.py` 里新增的 `test_many_concurrent_pulls_do_not_exhaust_zmq_sockets`，注意它如何先检查 hard limit 再 `setrlimit`。
  - **预期结果**：你能解释为什么测试里要先 `resource.getrlimit` 再 `pytest.skip`，以及为什么 finally 里要恢复原值。

- **知识点 3：Attention Backend 抽象与新增硬件后端（性能/硬件）**
  - **是什么**：vLLM 把 attention 计算抽象成可插拔的 backend（FLASH_ATTN、TRITON_ATTN、ROCM_AITER_FA…），用 `--attention-backend` 选择。Commit 19 给 Intel XPU 加了 `XPU_ATTN`。
  - **为什么重要**：不同硬件的 kernel 差异巨大，抽象层让你换硬件不改模型代码。理解 backend 接口（`forward`、`build`、`get_kv_cache_shape`）是写自定义 kernel 的第一步。
  - **动手试试**：
    ```bash
    # 看 backend 注册表
    python -c "from vllm.v1.attention.backends.registry import _ATTN_BACKEND_REGISTRY as r; print(sorted(r.keys()))"
    # 看今天新增的后端文件结构
    sed -n '1,80p' vllm/v1/attention/backends/xpu_attn.py
    ```
    再对比 `vllm/v1/attention/backends/triton_attn.py` 的类结构。
  - **预期结果**：你能列出所有 backend 名字，并说出新增一个 backend 至少要实现哪几个方法。

- **知识点 4：媒体抓取的重试、超时与总 deadline（可靠性）**
  - **是什么**：异步下载图片时，原来每次重试各自算 timeout，重试 N 次总耗时可能远超预期；Commit 6 引入 `deadline`（单调时钟绝对时间），每次尝试的 timeout 取 `min(单次timeout, 剩余时间)`，退避 sleep 也被截断。
  - **为什么重要**：没有总 deadline，一个慢 URL 能让请求卡几分钟，拖垮整个 batch。这是"超时设计"的经典反模式。
  - **动手试试**：
    ```python
    import time
    from vllm.connections import HTTPConnection
    # 观察 deadline 参数如何被 _async_retry 消费
    import inspect
    print(inspect.getsource(HTTPConnection._async_retry))
    ```
    然后跑：
    ```bash
    pytest tests/multimodal/media/ -k deadline -v
    ```
  - **预期结果**：你能画出"单次 timeout vs 总 deadline"的时间轴，并解释 `backoff = max(0.0, min(backoff, deadline - now))` 这行的作用。

- **知识点 5：Serde 缺省值与协议兼容（Rust/API）**
  - **是什么**：Rust 的 `#[serde(default)]` 让 JSON 里缺失的字段用 `Default::default()` 填充。Commit 10 给整个 `RepetitionDetectionParams` 加了 `#[serde(default)]`，于是 `{}` 能解析成功；但显式 `null` 仍然报错（因为字段类型是 `u32` 不是 `Option<u32>`）。
  - **为什么重要**：Python 端 `sampling_params` 是稀疏 map（`omit_defaults`），Rust 端如果要求所有字段必填，就会拒绝合法请求。协议兼容 bug 往往就藏在这里。
  - **动手试试**：
    ```bash
    cd rust
    cargo test -p vllm-engine-core-client repetition_detection_params_default_omitted_fields -- --nocapture
    ```
    然后自己改一版：把 `min_count: u32` 改成 `Option<u32>`，看 `{"min_count": null}` 是否变成合法——体会"默认值"和"可空"的区别。
  - **预期结果**：测试通过；你能说清 `#[serde(default)]` 与 `Option<T>` 的语义差异，以及为什么 `null` 应该被拒绝。

## 🔥 重要更新

- **#69588 XPU_ATTN 后端**：Intel GPU 有了自己的原生 attention backend，并接入 lm-eval 正确性 CI。这是 Intel 平台从"能跑"到"可验证"的关键一步。
- **#71646 Azure Blob 对象存储层**：KV offload 的二级存储从只有 S3 扩展到 Azure，企业落地场景直接受益；文档也重构成了"通用 + 分后端"结构。
- **#64862 Rust 前端支持 beam search**：移除了 CI 里的 `-k "not test_batch_completions"` 排除项，意味着 Rust 前端在功能上进一步追平 Python 前端，是迁移路线上的里程碑。
- **#72236 `/v1/responses/render` 上线**：Rust 前端现在能只加载 tokenizer/processor 就渲染 Responses API 请求，不需要模型权重，这对"前端/后端分离部署"很有价值。

## 📋 逐条解读

### 1. [ROCm][Bugfix][DSv4.1] Keep the amd_kernels indexer route's skip_decode within its own call
- **代码层面**：改 `vllm/models/deepseek_v41/amd/rocm.py` 的 `_sparse_indexer_and_attn`。原来 `akr_indexer.dispatch(...)` 可能把 `indexer_op.skip_decode` 置为 `True` 后没有复位，污染后续调用；现在用 `try/finally` 把 dispatch 包起来，确保调用结束就恢复。测试里用 monkeypatch 模拟 dispatch 设置标志，断言 `super()._sparse_indexer_and_attn` 期间看到 `True`，返回后是 `False`。
- **新手概念课堂**：就像你借了同事的工位贴了张"勿扰"便签，用完必须撕掉，否则下一个人以为你还在用。`skip_decode` 就是这张便签，`try/finally` 是"无论发生什么都要撕掉"的保证。
- **对你有什么影响**：在 AMD GPU 上跑 DeepSeek V4.1 时，解码阶段不会因为残留标志被错误跳过，输出正确性有保障。

### 2. [Bugfix][KV Connector][Mooncake] Raise the ZMQ socket limit so many concurrent KV pulls don't fail with EMFILE
- **代码层面**：主要改 Mooncake KV connector 的 ZMQ context 初始化，提高每 context 的 socket 上限（默认 1023 不够 600 并发 pull × 2 socket）。测试新增 `test_many_concurrent_pulls_do_not_exhaust_zmq_sockets`，先检查 `RLIMIT_NOFILE` hard limit、必要时 `setrlimit`，再起 600 个并发 pull 验证全部能到达对端。
- **新手概念课堂**：ZMQ 的 socket 不是"网络连接"而是"句柄"，每个 pull 需要一对 DEALER+monitor。就像餐厅只有 1023 个餐位，来了 600 桌每桌要 2 个位子，自然坐不下。
- **对你有什么影响**：大规模 P/D 分离部署时，高并发 KV 拉取不再随机失败；同时你会看到测试里对系统资源上限的严谨处理，值得学习。

### 3. [Bugfix][KV Connector] Fix handshake metadata key collision across PCP ranks
- **代码层面**：改 `vllm/v1/worker/gpu_worker.py` 的 `get_kv_connector_handshake_metadata`，在 PCP（prefill context parallel）场景下，非 0 号 PCP rank 若没有 DCP（decode context parallel）就返回 `None`，因为它们持有的是 0 号 rank KV 的副本，不该重复上报。`umbp/connector.py` 的注释同步修正为"不是每个 rank 都上报"。
- **新手概念课堂**：一个班分组做实验，只有组长交报告；其他组员做的是同一份实验的副本，再交一份就会覆盖组长的。PCP rank 0 是组长，其他 rank 在无 DCP 时是副本持有者。
- **对你有什么影响**：使用 PCP 的集群不再因为元数据 key 冲突连错对端，KV 传输稳定性提升。

### 4. [Rust Frontend] Serve /v1/responses/render
- **代码层面**：`rust/src/server/src/routes.rs` 把 `/v1/responses/render` 从 `UNIMPLEMENTED_SCALE_OUT_ROUTES` 移除，加入 `scale_out_routes`，指向 `render::render_responses`；`responses.rs` 把 `prepare_responses_request` 改成 `pub(crate)` 供 render 复用；README 更新路由列表。
- **新手概念课堂**：render 接口只做"把对话变成 token 序列"，不跑模型。就像翻译公司只做"把中文稿转成英文稿"，不需要印刷厂（GPU）。
- **对你有什么影响**：你可以在没有 GPU 的机器上启动 Rust 前端做请求预处理/调试，或做前端与推理后端的分离部署。

### 5. [3/4][Rust Frontend] Skip media fetch and decode on shm mm cache hits
- **代码层面**：`rust/src/chat/src/multimodal.rs` 大改，把 `FetchedMedia` 结构拆成新的 `tracker` 模块（`RawMediaInput`、`TrackedRawMedia`、`AsyncMultiModalTracker`），在 shm 多模态缓存命中时直接复用已解码结果，跳过网络抓取和解码；新增 `MmUuidReference` 错误类型处理 UUID 引用。
- **新手概念课堂**：你昨天做过同一道菜的备菜（洗菜切菜），今天再做就直接从冰箱拿切好的，不用重新洗。shm 缓存就是那个冰箱。
- **对你有什么影响**：重复图片/视频的多模态请求延迟明显下降，尤其在多轮对话反复引用同一张图时。

### 6. [Bugfix][Multimodal] Bound async media fetches by the same total deadline as sync
- **代码层面**：`vllm/connections.py` 的 `_async_retry` 增加 `deadline` 参数：每次尝试 timeout 取 `min(单次, 剩余)`，超时后抛 `MediaFetchDeadlineExceededError`，退避 sleep 也被截断到剩余时间。`connector.py` 的 `load_from_url_async` 传入 `time.monotonic() + 2 * fetch_timeout` 作为总 deadline。
- **新手概念课堂**：你去银行办 3 件事，每件最多等 10 分钟，但你有"总共 25 分钟必须走"的硬约束。第 3 件事只剩 5 分钟，就不能再等 10 分钟。
- **对你有什么影响**：多模态请求不会因为一个慢 URL + 多次重试而无限拖长，P99 延迟更可控。

### 7. [KV Offload][Tiering] Add Azure Blob backend to object storage tier
- **代码层面**：`docs/features/kv_offloading_usage.md` 重构为"通用 Object Store + S3 兼容 + Azure Blob"三节；新增 `client: "nixl-azure-blob"` 配置项和 `container_name`/`account_url`/`connection_string`/`ca_bundle` 字段；`test_obj_tier.py` 的 mock 测试扩展到新后端。
- **新手概念课堂**：KV offload 的"二级存储"就像电脑的硬盘，S3 是西部数据硬盘，Azure Blob 是希捷硬盘，接口不同但都是存东西。
- **对你有什么影响**：用 Azure 的团队可以直接把 KV 卸载到 Blob，不用再搭 S3 兼容网关。

### 8. [XPU][CI/Release] Remove find-links for vllm-xpu-kernels
- **代码层面**：`docs/getting_started/installation/gpu.xpu.inc.md` 和 `requirements/xpu.txt` 删掉 `--find-links=https://vllm-project.github.io/vllm-xpu-kernels/whl/...`，因为 `vllm_xpu_kernels==0.1.18` 已经发布到 PyPI 正常索引。
- **新手概念课堂**：`--find-links` 是 pip 的"额外找包目录"，就像主超市没货时去小卖部找。现在主超市上架了，就不用跑小卖部了。
- **对你有什么影响**：Intel GPU 用户安装 vLLM 的命令变短了，也少了一个可能失效的外部依赖。

### 9. [Model] Count Qwen3-VL video patches with the HF video processor
- **代码层面**：`qwen3_vl.py` 新增 `_get_hf_video_kwargs`，把 vLLM 的 `min_pixels`/`max_pixels` 折叠成 HF 需要的 `size` 字典；`interns1_pro.py` 新增 `_get_num_video_patches`，用 HF 的 `smart_resize` 精确计算视频 patch 数（因为 remote-code 的 video processor 没有 patch counter）。
- **新手概念课堂**：视频进模型前要被切成"小方块"（patch），切多少块决定占多少 token。算错了 token 预算就爆了。就像搬家前要数清楚有多少箱子，才能叫对的车。
- **对你有什么影响**：Qwen3-VL / InternS1Pro 处理视频时 token 预算更准，不再出现"预算够但实际超长"的报错。

### 10. [Bugfix][Rust Frontend] Default omitted repetition_detection fields
- **代码层面**：`sampling.rs` 给 `RepetitionDetectionParams` 加 `#[derive(Default)]` 和 `#[serde(default)]`，移除字段级 `#[serde(default)]`；新增测试验证 `{}`、`{"max_pattern_size":4}` 等能解析，而 `null` 和类型错误仍被拒绝。`routes/tests.rs` 增加三个路由的验证用例。
- **新手概念课堂**：Python 传过来的 JSON 是"只写非默认值"的稀疏表，Rust 如果要求所有字段必填就会拒收。`#[serde(default)]` 相当于"没写的字段按默认值算"。
- **对你有什么影响**：用 Rust 前端时，只传部分 `repetition_detection` 字段不再报 400。

### 11. [Kernel] Update DeepGEMM commit
- **代码层面**：`cmake/external_projects/deepgemm.cmake` 把 `_DEEPGEMM_UPSTREAM_TAG` 从 `e9ba734...` 升到 `11deefd...`，注释说明新增 TRT-LLM MXFP4 ReLU² 权重支持（SM100 FP8/FP4 Mega MoE）。
- **新手概念课堂**：DeepGEMM 是 DeepSeek 开源的高性能 GEMM 库，MoE 模型的计算大头就在 GEMM。升级 commit 就像给发动机换新涡轮。
- **对你有什么影响**：在 SM100（Blackwell）上跑 DeepSeek 系 MoE 模型时，MXFP4 权重路径性能更好。

### 12. [Bugfix][Rust Frontend] Replay the assistant refusal field in chat history
- **代码层面**：`chat_completions/convert.rs` 新增 `assistant_content` 函数：当 assistant 消息的 `content` 为空/缺失但 `refusal` 非空时，把 refusal 转成 `ContentPart::Refusal`；`extract_last_assistant_content` 改为从转换后的 `VllmChatMessage` 提取文本，与 Python 的 `parse_chat_message_content` 行为对齐。
- **新手概念课堂**：模型拒答时内容放在 `refusal` 字段而不是 `content`。多轮对话要把历史原样回放给模型看，漏了 refusal 模型就"失忆"了。
- **对你有什么影响**：多轮对话中模型的拒答历史能被正确回放，上下文一致性更好。

### 13. [Rust Frontend][EPD] Token-level EPD handoff over gRPC Generate
- **代码层面**：`inference.proto` 的 `ResponseOptions` 新增 `prompt_media` 字段，`PromptInfo` 新增 `repeated MediaItem media`；`chat/src/lib.rs` 的 `prepare_media` 支持"无 encoder input 的 inline features"并标记为 metadata-only；新增 `MissingEncoderInput` 错误类型。
- **新手概念课堂**：EPD = Encoder-Prefill-Decode 分离。编码器（处理图片）算完把特征交给 prefill，prefill 算完把 KV 交给 decode。这个 commit 让"只传 CPU kwargs 的媒体元数据"也能跨进程传递。
- **对你有什么影响**：多模态 EPD 分离部署更灵活，编码器和推理引擎可以独立扩缩容。

### 14. [Rust Frontend] Support output logging for /v1/responses
- **代码层面**：`responses.rs` 在 `collect_responses` 和 `responses_event_stream` 里接入 `log_outputs`，收集 `LogprobsDelta` 的 token_ids，在 `Done` 事件时调用 `log_outputs.log(LoggedOutput::Response, ...)`；`ApiServerOptions` 解构出 `log_outputs` 字段。
- **新手概念课堂**：`--log-outputs` 是把模型输出写到日志/文件，用于审计或离线评估。之前 Chat/Completion 有，Responses 没有，现在补齐。
- **对你有什么影响**：用 `/v1/responses` 时也能开启输出日志，便于合规审计和数据集回流。

### 15. [Rust Frontend] Strip Claude Code billing header from system messages
- **代码层面**：`utils` 里抽出公共函数 `strip_billing_header_line` 和 `strip_system_billing_headers`；`anthropic/convert.rs` 复用；`chat_completions/convert.rs` 和 `responses/convert.rs` 在转换 system 消息时调用，剥掉以 `x-anthropic-billing-header:` 开头的行。
- **新手概念课堂**：Claude Code 客户端会在 system prompt 前面塞一行计费标识，模型看到会浪费 token 甚至干扰输出。相当于信封上的邮戳，拆信时要撕掉。
- **对你有什么影响**：用 Claude Code 接 vLLM 时，system prompt 更干净，输出质量和 token 效率都更好。

### 16. [Rust Frontend] Accept null disable_parallel_tool_use on /v1/messages
- **代码层面**：`anthropic/types.rs` 把 `disable_parallel_tool_use: bool` 改成 `Option<bool>`；`convert.rs` 用 `unwrap_or(false)`，即 `null` 等同于省略。测试用 Kimi K2.5 的两个 tool call 输出验证 `null`/`false`/省略都得到 2 个 tool call，`true` 得到 1 个。
- **新手概念课堂**：Anthropic 官方类型是 `bool | None`，客户端可能显式传 `null`。如果 Rust 端用非空 bool 就会 400。就像门禁只认"刷卡/不刷卡"，有人递了张"空卡"你就懵了。
- **对你有什么影响**：Anthropic SDK 客户端传 `null` 不再报错，兼容性提升。

### 17. [Bugfix][Rust Frontend] Preserve decode options on /v1/*/render
- **代码层面**：`render.rs` 的 `lower_render_request` 原来把 `stop`、`include_stop_str_in_output`、`skip_special_tokens` 硬编码为 `None`，现在从 `text_request.decode_options` 透传；`stop_strings` 非空才转成 `StringOrArray::Array`。测试验证 render 出来的 body 提交给 `/inference/v1/generate` 时 stop 生效。
- **新手概念课堂**：render 是"预演"，generate 是"正式演出"。预演时把 stop 词删了，正式演出就不知道什么时候停。
- **对你有什么影响**：用 render 接口做两阶段调用时，解码选项不再丢失。

### 18. [GLM 5.3 Flash Perf] Support hopper fp8 latency specialized kernel, 30% E2E Throughput Improvement
- **代码层面**：`specialized_decode/all_reduce_mhc.py` 的 `AllReduceMHC` 从只支持 TP=4 扩展到 TP=4/8，新增 `rank_groups`、`rank_stride`，`_load_partials`/`_reset_partials`/`_reduce_tp` 支持跨 rank group 聚合；测试参数化 `tp in [4, 8]`。
- **新手概念课堂**：TP=8 时每个 HC stream 要跨两个 rank group 读数据，就像 8 个人分 4 组干活，组长要收两个组的结果再汇总。kernel 里用 `group * rank_stride` 定位不同组的内存。
- **对你有什么影响**：GLM 5.3 Flash 在 Hopper + TP8 下 E2E 吞吐提升约 30%，大 TP 部署更划算。

### 19. [XPU][Attention] Add XPU_ATTN backend
- **代码层面**：新增 `vllm/v1/attention/backends/xpu_attn.py` 和 `vllm/_xpu_ops.py` 相关实现；`.buildkite` 新增 XPU_ATTN 的 lm-eval 正确性 job 和 Qwen2.5-1.5B 配置；`test_lm_eval_correctness.py` 支持从配置读 `attention_backend`；quickstart 文档加上 `XPU_ATTN`。
- **新手概念课堂**：attention backend 是"怎么算注意力"的具体实现。不同硬件有不同的最优算法，XPU_ATTN 是 Intel 为自家 GPU 写的版本。
- **对你有什么影响**：Intel GPU 用户可以用 `--attention-backend XPU_ATTN`，并有 CI 保证正确性。

### 20. [Rust Frontend] Support beam search (use_beam_search, length_penalty)
- **代码层面**：新增 `rust/src/chat/src/beam_search.rs`，`ChatLlm::beam_search` 调用 `vllm_text` 的 beam search，把每个 beam 渲染成独立 choice；`Cargo.toml` 加 `parking_lot`、`tokio-util`、`uuid` 依赖；CI 移除 `-k "not test_batch_completions"` 和 `not test_beam_search_with_lora_adapters` 的排除。
- **新手概念课堂**：beam search 是"同时保留 N 条候选路径，最后选最好的"，比贪心解码质量高但更慢。就像导航同时算 3 条路线，最后选最快的。
- **对你有什么影响**：Rust 前端现在支持 `use_beam_search` 和 `length_penalty`，与 Python 前端功能对齐，beam search 用户可放心迁移。

## sglang
## 💡 今日关键词

- **KV 缓存管理（KV Cache Management）**：把模型推理时算过的"注意力中间结果"存起来复用，避免重复计算。
  - **为什么社区在关注**：今天有 3 个 commit（#56248、#53081、#55195）都在围绕 KV 索引、权重快照、HiCache 做文章，说明**长上下文 + 多轮对话**场景下，KV 缓存已经成为推理引擎的"第二战场"，谁管得好谁就省显存、省时间。
  - **对新手意味着什么**：如果你想做推理优化，KV 缓存是最容易上手、收益最直观的方向——不需要改模型结构，只要理解"存什么、放哪、怎么复用"。

- **流水线并行（Pipeline Parallelism, PP）**：把模型的不同层放到不同 GPU 上，像工厂流水线一样接力计算。
  - **为什么社区在关注**：#55649 修的是 PP 下专家权重加载的 bug，#45769 加了 checkpoint 生命周期路由，说明**大模型单卡放不下**已经是常态，PP 的正确性 bug 会直接影响能不能跑起来。
  - **对新手意味着什么**：分布式推理是刚需技能，但坑很多——"每个 rank 都读全量 checkpoint"这种反直觉设计，不理解就会写出重复加载的代码。

- **异构硬件适配（Heterogeneous Hardware）**：同一套代码要跑在 NVIDIA、AMD、Intel、昇腾 NPU 上。
  - **为什么社区在关注**：#53732（NPU）、#48600（Intel XPU）、#55520/#49563（AMD）、#54069（B200）——今天几乎每个硬件平台都有 commit，说明 SGLang 正在从"英伟达专用"变成"全平台推理框架"。
  - **对新手意味着什么**：如果你在非 NVIDIA 平台工作，现在正是贡献代码的窗口期，很多适配还不完善，小 bug 修起来门槛低、曝光高。

- **Triton 内核调优（Triton Kernel Tuning）**：用 Python 写 GPU 内核，靠配置文件自动选最优参数。
  - **为什么社区在关注**：#54069 给 B200 加了 TMA FP8 MoE 配置，#54322 把多个 kernel 融合成一个，#54733 用 early-release 优化 top-k——**性能优化已经细到"每个 GPU 型号一套参数"**。
  - **对新手意味着什么**：Triton 是进入 GPU 性能优化最低门槛的入口，不需要写 CUDA C++，会 Python 就能开始调。

- **前缀缓存（Prefix Cache）**：相同开头的请求共享已算好的 KV，不用重算。
  - **为什么社区在关注**：#47138 修 Anthropic 接口的 system message 位置，就是为了**不破坏前缀缓存**；#56245 修流式会话恢复，也是围绕缓存一致性。
  - **对新手意味着什么**：多轮对话、Agent 场景下前缀缓存命中率直接决定成本和延迟，理解"什么会破坏前缀"是产品级优化的基本功。

---

## 🧪 重要知识点 & 动手实验

### 知识点 1：流水线并行下的权重加载（来自 #55649）

- **是什么**：PP 把模型切成几段放到不同 GPU，但每个 GPU 都会读**完整**的 checkpoint 文件，只加载自己负责的那几层。
- **为什么重要**：如果不跳过不属于自己的层，会去访问 `PPMissingLayer` 占位符，直接报错或加载错权重。今天这个 bug 就是 gpt-oss 在 PP 下专家权重加载失败。
- **动手试试**：
  ```bash
  # 用任意小模型模拟 PP=2 启动（需要 2 张 GPU）
  python -m sglang.launch_server \
    --model-path Qwen/Qwen2.5-0.5B-Instruct \
    --pp-size 2 \
    --port 30000
  ```
  然后看日志里每个 rank 打印的 `start_layer` / `end_layer`：
  ```
  rank 0: start_layer=0, end_layer=12
  rank 1: start_layer=12, end_layer=24
  ```
- **预期结果**：服务正常启动，两个 rank 各自只加载一半的层。如果你改代码去掉 `_is_on_this_pp_rank` 检查，会看到 `AttributeError: PPMissingLayer has no attribute ...`。

### 知识点 2：Triton 内核的 autotune 配置（来自 #54069）

- **是什么**：Triton 编译 kernel 时可以选不同的 block size、warps 数、pipeline stages，不同组合性能差几倍。SGLang 把这些"最优参数"存成 JSON 文件，按 GPU 型号 + 模型形状查表。
- **为什么重要**：默认参数往往不是最优，尤其在 B200 这种新硬件上，TMA（Tensor Memory Accelerator）用不用差别巨大。
- **动手试试**：
  ```python
  import json
  # 看看今天新增的 B200 配置长什么样
  path = "python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_8_0/E=128,N=384,device_name=NVIDIA_B200,dtype=fp8_w8a8,block_shape=[128, 128].json"
  with open(path) as f:
      cfg = json.load(f)
  # 打印 batch size=64 时的配置
  print(cfg["64"])
  ```
- **预期结果**：你会看到类似 `{"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 128, "USE_TMA": true, ...}`。注意 `"1"` 到 `"8"` 这些小编号没有 `USE_TMA`，说明小 batch 下 TMA 反而慢——这就是"per-shape 调优"的意义。

### 知识点 3：前缀缓存为什么会被"位置"破坏（来自 #47138）

- **是什么**：前缀缓存要求**完全相同的 token 序列开头**才能命中。Anthropic 接口里 `system` 消息如果被搬到开头，后面的 user/assistant 轮次 token 顺序就变了，缓存全失效。
- **为什么重要**：Claude Code 这类 Agent 工具会在对话中间插入 system 提示，如果每次转换方式不一致，缓存命中率会掉到 0，成本翻几倍。
- **动手试试**：
  ```python
  # 模拟两种转换方式，对比 token 序列
  msgs_a = [
      {"role": "user", "content": "hello"},
      {"role": "system", "content": "be brief"},
      {"role": "assistant", "content": "hi"},
      {"role": "user", "content": "how are you"},
  ]
  # 方式 A（旧）：system 全部提到开头
  # 方式 B（新）：中间 system 就地包成 <system>be brief</system> 附在前一条后
  print("A:", ["system:be brief"] + [m["content"] for m in msgs_a if m["role"]!="system"])
  print("B:", [m["content"] if m["role"]!="system" else f"<system>{m['content']}</system>" for m in msgs_a])
  ```
- **预期结果**：方式 B 保留了原始顺序，第二次请求时前面几轮 token 完全一致，前缀缓存能命中；方式 A 每次 system 位置变，前缀就断。

### 知识点 4：CUDA Graph 的"可中断"（Breakable Graph）（来自 #49563、#53732）

- **是什么**：CUDA Graph 把一串 GPU 操作录制成"录像带"，回放时几乎零 CPU 开销。但录像带一旦录好就不能改。Breakable Graph 允许在特定位置"暂停录像"，插入动态逻辑（比如不同 batch size 的 metadata）。
- **为什么重要**：prefill 阶段请求长度千变万化，传统 graph 只能覆盖固定 shape。Breakable 让 graph 覆盖更多场景，又不牺牲性能。
- **动手试试**：
  ```bash
  # 开启 breakable prefill graph
  python -m sglang.launch_server \
    --model-path Qwen/Qwen2.5-0.5B-Instruct \
    --cuda-graph-backend-prefill breakable \
    --cuda-graph-max-bs 8 \
    --port 30000
  ```
  然后发不同长度的请求：
  ```bash
  curl http://localhost:30000/v1/completions -d '{"prompt":"hi","max_tokens":5}'
  curl http://localhost:30000/v1/completions -d '{"prompt":"'$(python -c "print('a '*500)")'","max_tokens":5}'
  ```
- **预期结果**：两个请求都能跑。日志里能看到 prefill graph 被 replay 或 fallback 到 eager 的记录。如果 `max_seq_len` 设太小，长请求会走 eager 路径。

### 知识点 5：HiCache 的分层布局（来自 #48600、#55195）

- **是什么**：HiCache 把 KV 缓存分三层——GPU 显存（L1）、主机内存（L2）、外部存储如 Mooncake（L3）。不同模型（MLA、SWA、GDN）在主机内存里的排布方式不同。
- **为什么重要**：布局选错会导致 I/O 效率极低甚至启动失败。比如 XPU 上必须用 `page_first` 布局 + `triton` attention backend，因为 `intel_xpu` backend 不提供 page-major 布局。
- **动手试试**：
  ```bash
  # 在支持的平台上开启 HiCache
  python -m sglang.launch_server \
    --model-path Qwen/Qwen2.5-7B-Instruct \
    --enable-hierarchical-cache \
    --hicache-ratio 2 \
    --hicache-mem-layout page_first \
    --hicache-io-backend kernel \
    --port 30000
  ```
  然后观察指标：
  ```bash
  curl http://localhost:30000/metrics | grep hicache
  ```
- **预期结果**：能看到 `sglang:hicache_host_used_tokens`、`sglang:hicache_host_total_tokens` 等指标。多轮相同前缀的请求会让 host 端 token 数增长，说明缓存生效。

---

## 🔥 重要更新

1. **#55649 gpt-oss PP 专家权重加载修复**：PP 下每个 rank 会读全量 checkpoint，之前没跳过不属于自己的层，导致加载失败。这是**能不能跑起来**级别的 bug，用 gpt-oss + PP 的用户必须升级。
2. **#47138 Anthropic 接口 system 消息就地保留**：之前把中间 system 提到开头会破坏前缀缓存，现在就地包装成 `<system>` 标签。对 Claude Code 这类 Agent 工具是**成本级**改进，缓存命中率显著提升。
3. **#45769 Checkpoint 生命周期路由**：新增 `/checkpoint/prepare`、`/checkpoint/status`、`/checkpoint/restore` 三个管理接口，支持"外部进程做 checkpoint 时暂停服务"。这是**生产级运维能力**，多租户/弹性调度场景必备。
4. **#54069 B200 TMA FP8 MoE 配置**：给 DeepSeek-V3/R1、Qwen3-MoE 在 B200 上加了 Triton 3.8.0 的调优表，小 batch 不用 TMA、大 batch 用 TMA。**B200 用户开箱即得性能提升**，无需改代码。

---

## 📋 逐条解读

### 1. [Feat] router: add KV indexer placement extensions and Global KVCM backend (4/N)

- **代码层面**：改了 `sgl-router/sgl-kv-indexer/` 下的 `build.rs` 和 proto 文件。新增 `kvcm_meta_service.proto`（对接外部 KV Cache Manager 的元数据服务），并在 `kv_indexer.proto` 里加了 `ACTION_REPORT_PLACEMENT` 动作类型，让 router 能上报"哪些 KV 块在哪个层级"。
- **新手概念课堂**：想象一个图书馆，KV 缓存是书，GPU 显存是书架、主机内存是仓库、外部存储是分馆。这个 commit 是给图书管理员（router）加了一套"书目索引系统"，能查"这本书在哪个馆"。
- **对你有什么影响**：普通用户感知不到，但如果你用多级 KV 存储（HiCache + Mooncake），router 能更智能地把请求路由到"已经有这份 KV"的节点，减少跨节点传输。

### 2. [Fix] gpt-oss: Fix expert weight loading with pipeline parallelism

- **代码层面**：在 `quark/weights.py` 和 `gpt_oss.py` 里新增 `_is_on_this_pp_rank(name)` 方法，加载权重前先判断这个权重属于本 rank 的哪几层，不属于就 `continue` 跳过。还把 `maybe_materialize`（可能触发反量化）挪到 PP 检查之后，避免为丢弃的权重白干活。
- **新手概念课堂**：PP 就像工厂流水线，第 1 车间负责前 10 道工序，第 2 车间负责后 10 道。但原材料仓库是共享的，每个车间都去仓库领料，必须看清单上写的是不是自己那道工序的料。
- **对你有什么影响**：用 gpt-oss + PP 的用户之前会启动失败或加载错权重，升级后正常。**如果你自己写模型加载逻辑，记得加这个检查**。

### 3. [Feat] WeightCache: Define the weight snapshot protocol, schema, and config

- **代码层面**：新增 `weight_cache_mode` 配置项和一系列校验——和 elastic EP、EPLB 互斥（因为这两者会动态改权重，和"权重快照"冲突）。还重构了 `get_pp_layer_partition` 函数，把 PP 层分配逻辑抽出来复用。
- **新手概念课堂**：WeightCache 就像给模型权重拍"快照"，多个推理引擎共享同一份权重，省显存。但如果有进程在偷偷改权重（EPLB 重平衡），快照就失效了，所以必须互斥。
- **对你有什么影响**：想用 WeightCache 省显存的用户，需要关掉 `--enable-eplb` 和 `--elastic-ep-backend`。启动时会明确报错提示，不会静默出错。

### 4. [Fix] [NPU] prefill-graph: Match kernel metadata ABI and AllGather rank widths

- **代码层面**：`dsv4_prefill_graph.py` 里不再用固定的 `_MIN_KERNEL_METADATA_INTS = 1024`，改成按每个 metadata tensor 的实际 `numel()` 分配——因为 CANN 9.2 上不同算子要求的宽度不同（稀疏注意力 2048，lightning indexer 只认 1024）。还删掉了 `breakable_npu_graph_backend.py` 里一个错误的 `capture_one` 覆盖。
- **新手概念课堂**：ABI 就像插座标准，不同电器（kernel）要不同形状的插头（metadata 宽度）。之前强行统一成 1024 孔，有些电器插不进去。
- **对你有什么影响**：昇腾 NPU 用户用 DeepSeek-V4 prefill graph 时不再报 metadata 宽度不匹配。**如果你在适配新硬件，别假设所有算子要一样大的 buffer**。

### 5. [Fix] GDN: Mask unused ReplaySSM history before checkpoint arithmetic

- **代码层面**：`gdn_replayssm_spec_decode.py` 的 Triton kernel 里，之前用 `active_mask = o_t < n_history` 把无效位置的门控值置 0 再算 cumsum；现在改成直接对全部 `gates` 算 cumsum，最后用 `history_mask` 屏蔽输出。同时给 `keys`、`updates`、`key_residual` 都加了 mask，避免无效位置污染 `tl.dot`。
- **新手概念课堂**：cumsum（累加）就像跑步计时，之前是把"没跑的人"时间设成 0 再累加，现在改成所有人都算，最后只取有效的人的成绩。数学上等价，但避免了 0 值参与矩阵乘法带来的数值污染。
- **对你有什么影响**：用 GDN（Gated Delta Net）模型 + ReplaySSM 投机解码的用户，之前可能遇到 checkpoint 数值错误，现在修复。新增了单元测试 `test_gdn_replayssm_compact_commit.py` 覆盖各种 mask 场景。

### 6. [Doc] [CPU] Cookbook: add Intel Xeon CPU recipes for Anima and SANA-Video

- **代码层面**：纯文档，改了 `anima.jsx` 配置，加了 `xeon` 硬件选项，禁用 GPU 专属功能（layerwise offload、cuDNN SDPA、CFG 并行），默认 attention backend 设为 `amx_attn`（Intel AMX 指令集加速）。
- **新手概念课堂**：AMX 是 Intel CPU 上的矩阵运算加速指令，类似 GPU 的 Tensor Core。这个 commit 就是告诉用户"CPU 上也能跑视频生成，但要用对参数"。
- **对你有什么影响**：没有 Intel Xeon 的用户无感；有的用户可以照着 cookbook 跑 Anima / SANA-Video，不用 GPU。

### 7. [Feat] [Intel] HiCache: Support unified-memory HiCache on XPU

- **代码层面**：`band.py` 里把 `torch.cuda.Stream` 改成通用的 `torch.Stream`，`pin_memory` 判断从 `== "cuda"` 改成 `in ("cuda", "xpu")`，`wait_signals` 显式传 `device_module.current_stream()`。文档里说明 XPU 上必须用 `--attention-backend triton`（因为 `intel_xpu` backend 不提供 page-major 布局）。
- **新手概念课堂**：统一内存（Unified Memory）就是 CPU 和 GPU 共享一块地址空间，不用手动拷贝。HiCache 在 XPU 上利用这个特性做分层缓存。
- **对你有什么影响**：Intel GPU 用户可以在 Gemma 4、Qwen3.5、Kimi Linear 等混合模型上开 HiCache 了。**注意必须用 triton backend**，用错 backend 会启动失败。

### 8. [Feat] checkpoint: Process checkpoint lifecycle with prepare/status/restore routes

- **代码层面**：新增 `--checkpoint-prepare-on-startup` 参数，服务启动后先进入"准备 checkpoint"状态，等外部进程做完 checkpoint 再通过 `/checkpoint/restore` 恢复服务。要求同时开 `--enable-memory-saver` 和 `--admin-api-key`（因为是管理接口）。
- **新手概念课堂**：就像餐厅打烊前要"暂停营业"让保洁打扫，打扫完再"恢复营业"。checkpoint 期间服务不接新请求，但进程不退出。
- **对你有什么影响**：需要做在线权重更新、弹性调度的运维人员会用到。普通用户不开这个参数无感。

### 9. [Fix] session: Resume a streaming turn from a tracked state under spec decoding

- **代码层面**：`advance.py` 新增 `forget_previous` 字段和 `tracking_up_to` 函数，处理"forward 还在飞的时候，另一个 slot 的 checkpoint 已经不能命名了"的情况。`streaming_session.py` 里加了对 `mamba_last_track_seqlen != prefix_len` 的检查，不匹配就当作首轮重新匹配。
- **新手概念课堂**：投机解码时，草稿模型和目标模型各写一份 KV，像双缓冲。如果流式会话中途断掉要恢复，必须确认"恢复点"和"已提交的 checkpoint"对得上，否则会读到脏数据。
- **对你有什么影响**：用流式接口 + 投机解码 + Mamba 类模型的用户，之前可能遇到恢复后输出错乱，现在修复。

### 10. [Doc] [NPU] hicache: Document HiCache and Mooncake configuration

- **代码层面**：纯文档。新增"HiCache on Ascend NPU"章节，用表格说明不同模型（DeepSeek-V4、MLA 类、其他）在省略 `--hicache-mem-layout` 时的默认布局，以及 Mooncake + TENT + MemFabric 的环境变量配置。
- **新手概念课堂**：不同模型在主机内存里的 KV 排布方式不同，就像不同大小的书要用不同的书架。文档告诉你"什么模型配什么书架"。
- **对你有什么影响**：昇腾 NPU 用户部署 HiCache 时有明确参考，不用试错。

### 11. [Fix] multimodal: Define the dots video regexes in flatten_runner

- **代码层面**：`flatten_runner.py` 之前从 `video_qa_flattener` 导入 `_VIDEO_KEY_RE` 和 `_VIDEO_MARKER_RE`，现在自己用 `re.compile` 定义。可能是为了避免循环导入或模块耦合。
- **新手概念课堂**：正则表达式就是"文本模式匹配"，`video_(\d+)` 匹配 `video_123` 并捕获 `123`。
- **对你有什么影响**：用 dots-note-omni 视频模型的用户无感，纯代码整洁性修复。

### 12. [Perf] [B200] moe: Add Triton 3.8.0 TMA FP8 MoE configs for DeepSeek-V3/R1 & Qwen3-MoE

- **代码层面**：新增两个 JSON 配置文件（E=128,N=384 和 E=128,N=192），按 batch size 查表选 `BLOCK_SIZE_M/N/K`、`num_warps`、`num_stages`、`USE_TMA`。小 batch（1-4）不用 TMA，大 batch（8+）用 TMA。
- **新手概念课堂**：TMA 是 Hopper/Blackwell 上的"硬件搬运工"，能异步搬数据不占寄存器。但小 batch 时搬的数据太少，开销反而大，所以关掉。
- **对你有什么影响**：B200 上跑 DeepSeek-V3/R1 或 Qwen3-MoE 的用户，MoE 层自动用上最优参数，**无需改代码**。

### 13. [Doc] [AMD] cookbook: Fix the Qwen4-35B-A3B AMD image tag and Docker launch notes

- **代码层面**：纯文档。修正 Docker 镜像 tag 大小写（`qwen4` → `Qwen4`），补充 AMD 上 Docker 启动需要 `--device=/dev/kfd --device=/dev/dri` 等参数。
- **新手概念课堂**：Docker 镜像 tag 区分大小写，写错就 pull 不到。
- **对你有什么影响**：AMD MI350X/MI355X 用户照 cookbook 跑 Qwen4 时不再 pull 失败。

### 14. [Fix] anthropic: attach inline system messages in place to preserve prefix cache

- **代码层面**：`serving.py` 里区分"开头的 system"（合并到 leading system）和"中间的 system"（就地包成 `<system>text</system>`，附在前一条 user/tool 消息后，或单独成一条 user 消息）。`request.rs` 同步改 Rust router 逻辑。
- **新手概念课堂**：前缀缓存要求 token 序列开头完全一致。如果把中间的 system 搬到开头，后面所有 token 位置都变了，缓存全失效。
- **对你有什么影响**：用 Anthropic 接口 + Claude Code 的用户，多轮对话缓存命中率提升，**成本可能降几倍**。

### 15. [Perf] [SM80] deepseek_v4: Fuse the indexer head scores into one kernel on SM80

- **代码层面**：新增 `fused_head_scores` Triton kernel，把之前"算 32 个 head 的分数 → 写 BF16 到显存 → 读回来加权求和"三步合成一步，中间结果不落显存。用 4 个累加器 `acc0~acc3` 模拟原来的累加顺序，保证数值一致。
- **新手概念课堂**：就像做菜时不用把每道工序的半成品都装盘再端回来，直接在锅里完成。省了显存带宽。
- **对你有什么影响**：A100（SM80）上跑 DeepSeek-V4 的用户，indexer 部分性能提升。SM80 用户终于也能享受之前只有 Hopper/Blackwell 才有的融合优化。

### 16. [Perf] [SM80] deepseek_v4: Run the fused decode mHC post + combine + norm on SM80

- **代码层面**：`mhc_post_combine_norm_decode.py` 里加 `_has_clusters` 检查（SM90+ 才支持 thread-block cluster），SM80 上强制 `split=1`（每行一个 CTA）。C++ kernel 加 `static_assert(Split == 1 || SGL_ARCH_HOPPER_OR_GREATER)` 防止误用。
- **新手概念课堂**：Thread-block cluster 是 Hopper 引入的多 CTA 协作机制，SM80 没有。之前这个 kernel 只在 Blackwell 上跑，现在让 SM80 用"降级模式"也能跑。
- **对你有什么影响**：A100 用户跑 DeepSeek-V4 的 decode 阶段，mHC 后处理能用上融合 kernel，不用回退到 PyTorch 实现。

### 17. [Perf] [NVIDIA] minimax-m3: Add an early-release instantiation of the decode radix top-k

- **代码层面**：`minimax_decode_topk.cuh` 加模板参数 `kEarlyRelease`。开启后，trivial 行（`num_blocks <= topk`，直接输出 identity）不等 score producer 就提前退出；选择型 CTA 在等待后立刻触发 PDL 依赖，让下游 consumer 提前开始 prologue。
- **新手概念课堂**：PDL（Programmatic Dependent Launch）是 Hopper 的"流水线启动"机制，下游 kernel 不用等上游完全结束就能开始。early-release 是让"没事干的线程"先走，别占着流水线。
- **对你有什么影响**：MiniMax-M3 用户 decode 阶段 top-k 选择更快，尤其小 batch 场景。

### 18. [Fix] [AMD] dsa: Use two pipeline stages for DCP sparse MLA decode on Triton 3.9

- **代码层面**：新增 `_fp8_lengths_split_pipe_stages()`，在 gfx950 + Triton 3.9.x + FP8 split-K 场景下把 `PIPE_STAGES` 从 3 改成 2。注释详细解释了原因：Triton 3.9.0 的编译器 bug 会让两条不同类型的 MFMA 指令挨太近，缺少硬件要求的等待，导致结果随机错误。两阶段只是改变编译器发射顺序，**不是真正的修复**（真修复在 LLVM #218363）。
- **新手概念课堂**：就像两个工人接力，中间必须有"交接确认"。编译器 bug 让他们靠太近，没确认就传了，结果丢件。改 pipeline 阶段数只是让他们站远点，碰巧能工作。
- **对你有什么影响**：AMD MI350/MI355（gfx950）上用 Triton 3.9 跑 DCP 稀疏 MLA decode 的用户，之前结果随机错误，现在正常。**升级到 Triton 3.10+ 后会自动恢复 3 阶段**。

### 19. [Perf] [AMD] dsv4: Decoder tail graphs and any-context breakable prefill graph for V4.1 on HIP

- **代码层面**：大改动。`deepseek_v4_backend_hip_radix.py` 里新增 decoder tail graph 支持（`_tail_graph_swa_loc` 持久 buffer）、prefill graph 的 late-layer tail 机制（`prefill_graph_tail` 字段、`_bcg_tail_buffers` 等），删掉了固定的 `_PREFILL_GRAPH_DEFAULT_MAX_SEQ_LEN = 16 * 1024`，改成"任意上下文都能用 breakable prefill graph"。
- **新手概念课堂**：之前 AMD 上 prefill graph 只覆盖 16K 以内的上下文，超过就走 eager（慢）。现在任何长度都能用 graph，因为 late-layer 的 tail 部分在 replay 时动态重建 metadata。
- **对你有什么影响**：AMD GPU 上跑 DeepSeek-V4.1 的用户，长上下文 prefill 性能提升明显。

### 20. [Doc] [AMD] cookbook: Add single-GPU Qwen3.8-Flash-Next FP8 AgentX recipe on MI355X

- **代码层面**：纯文档。把原来冗长的内联命令改成用 `AgentX` 组件 + `agentxMi355x` 配置数据驱动，新增 MI355X 单卡 recipe。
- **新手概念课堂**：cookbook 从"手写命令"变成"配置驱动"，用户选硬件/模型/并发数，自动生成命令。
- **对你有什么影响**：AMD MI355X 用户跑 Qwen3.8-Flash-Next Agent 场景时有现成 recipe 可抄。

---
> 🤖 Generated by [daily-llm-tracker](https://github.com/ball-out-of-tune/daily-llm-tracker)