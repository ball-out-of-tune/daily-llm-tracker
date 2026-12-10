# 🚀 vLLM & SGLang 每日更新 — 2026-12-10

> 自动生成于 2026-12-10 15:57 UTC | AI 解读: ✅ 含代码解读

## vllm
## 💡 今日关键词

- **关键词：MoE（混合专家模型）工程化**
  - 一句话通俗解释：把一个"大模型"拆成很多"专家小模型"，每次只激活其中几个，省钱又高效。
  - 为什么社区在关注：今天 20 个 commit 里有 5 个和 MoE 相关（缓冲区、量化、权重转换、LoRA、DP/EP），说明 MoE 已经从"论文玩具"变成了"生产主力"，大家都在抠它的工程细节。
  - 对新手意味着什么：如果你想进大模型推理领域，MoE 的调度、量化、并行是当下最缺人的方向，比单纯学 Transformer 公式更有价值。

- **关键词：ROCm / AMD GPU 适配**
  - 一句话通俗解释：让 vLLM 在 AMD 的 GPU 上也能跑，而不是只认 NVIDIA。
  - 为什么社区在关注：连续出现 ROCm 相关 commit（Triton 量化、LMCache 编译、AITER 通信），说明 AMD 生态正在被"补课"，异构计算不再是口号。
  - 对新手意味着什么：只学 CUDA 会错过一半市场，了解 HIP、Triton、ROCm 编译链会让你在求职时更抢手。

- **关键词：量化（FP8 / INT8 / MXFP4 / UE8M0）**
  - 一句话通俗解释：把模型权重和激活值从 16 位压到 8 位甚至 4 位，显存和带宽都省一半以上。
  - 为什么社区在关注：今天有 4 个 commit 直接做量化融合（silu_mul_quant、attention gating + FP8、INT8 RMSNorm、MXFP4 权重转换），量化已经从"能跑"进化到"融合进 kernel 里少一次访存"。
  - 对新手意味着什么：量化是性价比最高的性能优化手段，学会读 `group_size`、`per-token`、`per-channel` 这些概念，你能立刻看懂一半的推理优化论文。

- **关键词：Rust 前端（vLLM Rust Frontend）**
  - 一句话通俗解释：vLLM 正在用 Rust 重写 API 网关层（路由、错误处理、指标、流式输出）。
  - 为什么社区在关注：今天有 6 个 Rust Frontend commit，从错误定位、指标埋点、DP rank 路由到断连日志，说明 Rust 化是正在进行的大工程。
  - 对新手意味着什么：Rust + 异步 + 高性能网络服务是当下最热门的组合技能，参与这类项目能同时练 Rust 和系统设计。

- **关键词：Kernel 融合（Fusion）**
  - 一句话通俗解释：把好几个小算子（比如 norm、quant、gate）合并成一个 GPU kernel，减少显存往返。
  - 为什么社区在关注：多个 commit 都在做"fuse X into Y"（attention gating + FP8、INT8 + RMSNorm、silu_mul + quant），说明"算子级优化"已经进入红海，融合是下一个战场。
  - 对新手意味着什么：会写 Triton kernel 并懂融合思路，是当前 GPU 性能工程师的核心竞争力。

## 🧪 重要知识点 & 动手实验

- **知识点 1：MoE 的 permute / unpermute 与 scratch buffer**
  - **是什么**：MoE 里每个 token 要被"路由"到不同专家，需要把 token 按专家重新排列（permute），算完再排回来（unpermute）。scratch buffer 就是这块临时工作区。
  - **为什么重要**：如果 buffer 大小算错或初始化时机不对，空输入（0 token）会直接崩，或者触发不必要的显存重分配。Commit 1 就是把 `max_expanded_rows` 默认值从 0 改成 -1，让第一次 `reserve(0)` 也能正确分配。
  - **动手试试**：
    ```python
    # 概念演示：模拟 MoE 的 permute
    import torch
    topk_ids = torch.tensor([[0, 1], [2, 0], [1, 1]])  # 3 个 token，每个选 2 个专家
    num_experts = 3
    # 统计每个专家收到多少 token
    counts = torch.bincount(topk_ids.flatten(), minlength=num_experts)
    offsets = torch.cumsum(counts, dim=0)
    print("每个专家 token 数:", counts.tolist())
    print("专家偏移:", offsets.tolist())
    ```
  - **预期结果**：看到每个专家的 token 数和累积偏移，理解 permute 就是"按偏移把 token 搬到对应专家的槽位"。

- **知识点 2：FP8 / INT8 量化与 per-token 动态缩放**
  - **是什么**：把浮点数压成 8 位整数/浮点，需要一个"缩放因子"把真实值映射回可表示范围。per-token 就是每个 token 单独算一个缩放因子，精度更高。
  - **为什么重要**：Commit 10、11 都在做"把量化融进 norm/gate kernel"，因为量化本身要读一遍数据，融合后能省一次显存往返。不懂缩放因子，你调量化模型时就会遇到精度崩坏却不知道为什么。
  - **动手试试**：
    ```python
    import torch
    x = torch.randn(4, 128) * 10  # 4 个 token，每个 128 维
    # per-token 对称 INT8 量化
    scale = x.abs().amax(dim=-1, keepdim=True) / 127.0
    q = (x / scale).round().clamp(-127, 127).to(torch.int8)
    deq = q.float() * scale
    print("原始 max:", x.abs().max().item())
    print("量化误差:", (x - deq).abs().max().item())
    ```
  - **预期结果**：误差应该在 `scale/2` 量级，理解"缩放因子越大误差越大"。

- **知识点 3：分布式 rendezvous 与 FileStore vs TCPStore**
  - **是什么**：多卡/多进程训练推理时，各进程要先"碰头"交换地址，这个碰头机制叫 rendezvous。可以用 TCP 端口，也可以用共享文件。
  - **为什么重要**：Commit 7 说"用回 file:// rendezvous"，因为端口在探测和绑定之间有竞争窗口（race condition），文件更稳。这是分布式系统里非常经典的坑。
  - **动手试试**：
    ```python
    # 用 PyTorch 演示 file store 的 rendezvous
    import torch.distributed as dist
    import tempfile, os
    path = os.path.join(tempfile.mkdtemp(), "rendezvous")
    store = dist.FileStore(path, world_size=1)
    dist.init_process_group("gloo", store=store, rank=0, world_size=1)
    print("rendezvous 成功，rank:", dist.get_rank())
    dist.destroy_process_group()
    ```
  - **预期结果**：打印 rank 0，理解"文件就是各进程共享的公告板"。

- **知识点 4：Rust 中的 `#[serde(flatten)]` 与错误定位**
  - **是什么**：Serde 是 Rust 的序列化库，`flatten` 能把嵌套 JSON 摊平。但它会让反序列化错误丢失"字段路径"，只告诉你"某处错了"。
  - **为什么重要**：Commit 12 专门为这个写了一个自定义 `Json` extractor，把错误路径还原成 `body.field`。API 网关里错误信息不精确，用户排查会非常痛苦。
  - **动手试试**（需要 Rust 环境）：
    ```rust
    // Cargo.toml 加 serde = { version = "1", features = ["derive"] }, serde_json = "1"
    use serde::Deserialize;
    #[derive(Deserialize, Debug)]
    struct Inner { a: i32 }
    #[derive(Deserialize, Debug)]
    struct Outer { #[serde(flatten)] inner: Inner, b: i32 }
    fn main() {
        let r: Result<Outer, _> = serde_json::from_str(r#"{"a":"not_int","b":1}"#);
        println!("{:?}", r.err());
    }
    ```
  - **预期结果**：错误信息里看不到具体是 `a` 字段出错，这就是 flatten 的坑，也是 Commit 12 要解决的问题。

- **知识点 5：HTTP 连接池与并发读取**
  - **是什么**：HTTP 客户端默认只维护 10 个连接，超过就排队。`max_concurrent_reads` 如果只加在信号量上、没加在连接池上，实际并发会被连接池卡住。
  - **为什么重要**：Commit 14 发现 azure-core 静默忽略了 `connection_pool_maxsize` 参数，导致配置了 32 并发实际只有 10。这类"配置看着生效其实没生效"的 bug 在多模态大文件读取时非常致命。
  - **动手试试**：
    ```python
    import requests
    from requests.adapters import HTTPAdapter
    s = requests.Session()
    adapter = HTTPAdapter(pool_connections=32, pool_maxsize=32)
    s.mount("https://", adapter)
    print(s.get_adapter("https://example.com")._pool_maxsize)  # 32
    ```
  - **预期结果**：打印 32，理解"连接池大小必须显式 mount 到 session 上"。

## 🔥 重要更新

- **Commit 10（[Perf][Qwen] Fuse attention gating with block FP8 quantization）**：把 attention 的 sigmoid gate 和 block FP8 量化融进一个 kernel，直接省一次全量显存读写，对长上下文推理吞吐有明显提升。
- **Commit 11（[Perf][Qwen3.5] Fuse dynamic per-token INT8 input quant into Gemma add-RMSNorm）**：INT8 量化融进 RMSNorm，是"norm + quant"融合路线的又一落地，对低比特推理部署影响大。
- **Commit 7（[ROCm] Use the file:// rendezvous again now that AITER accepts FileStore）**：修掉了一个分布式启动的经典竞态，AMD 用户多机启动会更稳。
- **Commit 19（[Bugfix][Qwen4Exp] Pin the offloaded PLE table at its exact size）**：用 mmap + cudaHostRegister 精确 pin 住 offload 的 embedding 表，避免 PyTorch pinned allocator 按 2 的幂放大占用，对显存/内存紧张的场景很关键。

## 📋 逐条解读

### 1. [Bugfix][MoE] Allocate permute scratch buffers on the first reserve(0)
- **代码层面**：`moe_permute_unpermute.py` 里 `MoEPermuteScratch.max_expanded_rows` 默认值从 `0` 改成 `-1`，并新增测试 `test_moe_prepare_scatter_empty_with_fresh_scratch` 覆盖空输入。
- **新手概念课堂**：想象一个餐厅，`max_expanded_rows=0` 表示"我还没接待过客人，所以桌子数按 0 算"，结果第一批客人（哪怕是 0 个）来了发现没桌子。改成 `-1` 表示"还没初始化，请按需分配"。
- **对你有什么影响**：MoE 模型在空 batch 或 warmup 阶段不再崩溃，用户侧感知是启动更稳。

### 2. [Bugfix] Fail in-flight requests from AsyncLLM.shutdown() instead of the cancelled output handler
- **代码层面**：`tests/entrypoints/launchers/test_shutdown.py` 和 `test_async_llm_shutdown_race.py`，调整 shutdown 时的请求失败路径，新增"handler 被取消也要让在途请求失败"的测试。
- **新手概念课堂**：服务器关机时，正在处理的请求就像"餐厅打烊时还在吃饭的客人"，得有人负责告诉他们"今天到此为止"，而不是让他们干等到超时。
- **对你有什么影响**：服务优雅退出更快，客户端不会收到莫名其妙的挂起。

### 3. [ROCm][MoE] Pack UE8M0 scales directly in Triton silu_mul_quant
- **代码层面**：`batched_deep_gemm_moe.py` 里 Triton kernel `_silu_mul_fp8_quant_deep_gemm` 增加 `ceil_ue8m0` 参数，直接在 kernel 内打包 UE8M0 缩放因子，省掉后处理。
- **新手概念课堂**：UE8M0 是一种"只有指数没有尾数"的 8 位缩放因子格式，像温度计只记"几度"不记"几点几度"。原来要算完再打包，现在边算边打包。
- **对你有什么影响**：AMD 上跑 DeepGEMM 的 MoE 模型会更快，显存占用更小。

### 4. [ROCm] Add include/hipccl to the LMCache HIP build
- **代码层面**：`docker/Dockerfile.rocm` 里给 LMCache 的 HIP 编译加 `-isystem ${ROCM_PATH}/include/hipccl`。
- **新手概念课堂**：新版本 ROCm 的 rocThrust 依赖 libhipcxx，但 LMCache 的构建脚本没加这个头文件路径，就像"新买的零件说明书没告诉你还要另一个配件"。
- **对你有什么影响**：AMD 用户构建 LMCache 镜像不再报头文件缺失。

### 5. [KV Offload] Make ReqContext a frozen, call-scoped value
- **代码层面**：`ReqContext` 改成 frozen dataclass，原来 `req_status.req_context` 属性改成 `make_req_context()` 方法，测试里大量 `SimpleNamespace` 同步更新。
- **新手概念课堂**：frozen 就是"只读"，防止某个函数偷偷改了上下文导致别的模块看到脏数据；call-scoped 就是"每次调用重新造一个"，像每次点菜都给你一张新点菜单。
- **对你有什么影响**：KV offload 场景下多请求并发更不容易串数据。

### 6. [Perf][Qwen4Exp] Use the Triton HC up+gate-mix kernel on SM120 above 32 tokens
- **代码层面**：`hyperconnection.py` 的 `_up_gate_mix` 在 SM120 上，token 数 >32 时走 Triton kernel，≤32 走 cute_dsl small_m kernel。
- **新手概念课堂**：不同 batch 大小适合不同 kernel，小 batch 用精细 kernel 减少启动开销，大 batch 用吞吐 kernel。这是"看菜下饭"。
- **对你有什么影响**：Qwen4Exp 在 SM120（如 RTX 50 系）上长 prompt 推理更快。

### 7. [ROCm] Use the file:// rendezvous again now that AITER accepts FileStore
- **代码层面**：`tests/utils.py` 去掉 `aiter_requires_tcp_store()` 分支，统一用 file://；多个 Rust examples README 删掉 `VLLM_LOOPBACK_IP`。
- **新手概念课堂**：TCP rendezvous 像"约在某个咖啡馆见面"，但咖啡馆可能被别人占了；file rendezvous 像"约在共享文档里留言"，更可靠。
- **对你有什么影响**：AMD 多机启动不再偶发端口冲突。

### 8. [MM] Support mm_device_do_normalize for the InternVL family
- **代码层面**：`docs/design/mm_processing.md` 增加 eagle2.5-vl、h2ovl、llama-nemotron-nano-vl 等模型；`ppl_utils.py` 支持 `image_placeholder` 自定义 prompt 拼接。
- **新手概念课堂**：多模态模型对图像归一化（normalize）的位置有讲究，放 GPU 上做能省 CPU-GPU 往返。这个 commit 就是把更多模型纳入"GPU 侧归一化"名单。
- **对你有什么影响**：InternVL 系列多模态推理更快，新增模型支持。

### 9. [MoE oracle][2/N] Move generic MXFP4 weight conversion onto the experts classes
- **代码层面**：`modular_kernel_tools/common.py` 把 `make_modular_kernel` 拆出 `make_moe_config`，`_maybe_convert_weights_for_experts` 改为传 `experts_cls` 和 `layer`，不再传 `activation`/`use_separated_a4w4` 参数。
- **新手概念课堂**：权重转换逻辑原来散在测试工具里，现在"归位"到 experts 类，就像把散落在各处的菜谱集中到厨师手里。
- **对你有什么影响**：MXFP4 量化 MoE 的权重加载更一致，测试覆盖更真实。

### 10. [Perf][Qwen] Fuse attention gating with block FP8 quantization
- **代码层面**：`fused_sigmoid_gate_mul` 现在返回 `(result, scale)` 元组，支持 `kFp8StaticTensorSym` 和 `kFp8Dynamic128Sym` 两种量化格式，新增 block FP8 测试。
- **新手概念课堂**：attention 里常有 `x * sigmoid(gate)` 的 gating，然后马上要量化。原来两步走要读写显存两次，现在一个 kernel 搞定，像"边切菜边下锅"。
- **对你有什么影响**：Qwen 系列长上下文推理吞吐提升，显存带宽压力下降。

### 11. [Perf][Qwen3.5] Fuse dynamic per-token INT8 input quant into Gemma add-RMSNorm
- **代码层面**：`test_gemma_add_rms_norm_quant.py` 新增 `kInt8DynamicTokenSym` 测试，去掉 SM100+ 限制（INT8 路径不需要），`_gemma_add_rms_norm_quant` 支持 INT8。
- **新手概念课堂**：RMSNorm 是"把向量长度归一化"，量化是"把数值压小"。两者融合就是"归一化的同时顺手压小"，省一次显存往返。
- **对你有什么影响**：Qwen3.5 在 INT8 推理下更快，且能在更多 GPU 上跑（不再限 SM100）。

### 12. [Rust Frontend] Locate malformed fields behind flattened request members
- **代码层面**：新增 `crate::utils::Json` 替代 `axum::Json`，`clippy.toml` 禁用 `axum::Json`，`error.rs` 里用 `path_segments` 还原错误字段路径。
- **新手概念课堂**：`#[serde(flatten)]` 会把嵌套字段摊平，但错误信息就丢了"是哪个字段错了"。这个 commit 相当于给摊平的 JSON 加"GPS 定位"。
- **对你有什么影响**：API 返回的错误信息更精确，比如从"JSON 解析失败"变成"body.messages[0].role 类型错误"。

### 13. [Bugfix][MoE][LoRA] Defer TritonExperts activation quant under DP without EP
- **代码层面**：`test_naive_dp_ep_dbo.py` 新增测试，验证 DP（无 EP）+ FP8 TritonExperts + LoRA 时，输入量化要延后到 dispatch 之后。
- **新手概念课堂**：DP（数据并行）下每个 rank 拿不同数据，LoRA 需要看到全局 token 才能正确算。如果提前量化，LoRA 的映射就对不上了，像"先切菜再分桌"导致每桌菜量不对。
- **对你有什么影响**：MoE + LoRA + DP 组合不再精度异常。

### 14. [Bugfix][Multimodal] Apply max_concurrent_reads to the Azure Blob transport
- **代码层面**：`azure_transport.py` 新增 `_create_transport`，手动 mount `HTTPAdapter` 设置 `pool_connections`/`pool_maxsize`，因为 azure-core 静默忽略 `connection_pool_maxsize`。
- **新手概念课堂**：连接池像"停车场"，配置了 32 个车位但实际只画了 10 个，车多了就得排队。这个 commit 是"真的把车位画够"。
- **对你有什么影响**：多模态大文件从 Azure 读取时并发真正生效，加载更快。

### 15. [Rust Frontend] Record `vllm:request_render_duration_seconds` on the `/render` routes
- **代码层面**：`beam_search.rs`、`lib.rs`、`render.rs` 调整 `observe_request_render_duration` 的调用位置，把 prompt length check 也纳入 render 耗时。
- **新手概念课堂**：指标埋点就像"给每个环节装计时器"，位置不对就会漏算或多算。这里把计时器从"模板渲染完"挪到"prompt 长度检查完"。
- **对你有什么影响**：监控面板上 render 耗时更准确，便于定位慢请求。

### 16. [Rust Frontend] Run decision reads on the requested data parallel rank
- **代码层面**：`decisions.rs` 和 `next_token.rs` 把 `ctx.data_parallel_rank` 传给 `ReadOptions`，原来硬编码 `None` 改成从 `X-data-parallel-rank` header 读取。
- **新手概念课堂**：DP 有多个 engine，请求要指定去哪个 engine 读，就像"点外卖要指定哪个门店出餐"，否则可能读到不一致的状态。
- **对你有什么影响**：多 DP rank 部署下 decision 接口行为与 Python 版一致。

### 17. [Rust Frontend] Refuse an answer constraint that needs calls without a tool grammar
- **代码层面**：多个 `grammar_replay/*.json` 删掉 `auto_schema_content` 用例，`chat` 里对"需要 tool call 但没给 tool grammar"的约束直接拒绝。
- **新手概念课堂**：结构化输出（如 JSON schema）如果依赖模型"先调用工具再回答"，但你没给工具定义，模型就无从下手。这个 commit 是"提前说不行，别浪费算力"。
- **对你有什么影响**：错误配置会立刻报错，而不是生成一堆乱码。

### 18. [Rust Frontend] Log each streamed delta under its request on a client disconnect
- **代码层面**：`event.rs` 注释更新，`unified.rs` 等调整日志 span，去掉 `tracing-futures` 依赖改用 `pin-project-lite`。
- **新手概念课堂**：客户端断连时，服务端还在吐 token，日志如果没绑定到请求 ID，就分不清"哪个请求的哪段输出丢了"。这个 commit 是给每段输出"贴快递单"。
- **对你有什么影响**：流式接口断连排查更容易，日志可读性提升。

### 19. [Bugfix][Qwen4Exp] Pin the offloaded PLE table at its exact size
- **代码层面**：`ngram_embedding.py` 新增 `_registered_host_table` 和 `_unregister_host_table`，用 `mmap` + `cudaHostRegister` 精确 pin 住 PLE 表；测试断言 `pinned_after == pinned_before`。
- **新手概念课堂**：PyTorch 的 pinned allocator 按 2 的幂分配，你要 1GB 它可能给 2GB。这里绕过 PyTorch 直接用 CUDA API 精确 pin，像"自己量体裁衣"而不是"买均码"。
- **对你有什么影响**：Qwen4Exp 的 PLE offload 显存/内存占用更省，不再被分配器放大。

### 20. [Model Refactoring] Move Nemotron-H to vllm/models/nemotron_h/
- **代码层面**：`vllm/model_executor/models/nemotron_h.py` 和 `nemotron_h_mtp.py` 迁移到 `vllm/models/nemotron_h/`，同步更新 `.buildkite/*.yaml` 里的测试路径。
- **新手概念课堂**：这是"搬家"，把模型代码从"大杂烩目录"搬到"独立小区"，方便维护和测试触发。CI 配置里的路径也要跟着改，否则测试不会跑。
- **对你有什么影响**：普通用户无感知，但 Nemotron-H 相关 PR 的 CI 覆盖会更准。

## sglang
## 💡 今日关键词（放在最前面！）

- **关键词：Pinned Memory（锁页内存）**
  - **一句话通俗解释**：GPU 和 CPU 之间搬数据时，普通内存要先"临时中转"，而锁页内存（pinned memory）是提前跟操作系统打好招呼"这块内存别乱挪"的内存，DMA 可以直接高速拷贝，速度能快好几倍。
  - **为什么社区在关注**：Commit 1 把 VLM 大特征张量的 `.to("cpu")` 换成 `copy_to_host`，说明多模态推理里"GPU→CPU 搬运"已经成为瓶颈。大家都在抠数据搬运的每一毫秒。
  - **对新手意味着什么**：如果你在做推理加速，别只盯着 kernel 算得快不快，**数据在设备间怎么走**同样是性能关键。学会用 PyTorch Profiler 看 H2D/D2H 拷贝耗时，是入门性能优化的第一条路。

- **关键词：量化（FP8 / MXFP4 / NVFP4 / W4A16）**
  - **一句话通俗解释**：把模型权重和激活值从 16 位浮点压缩成 8 位、4 位甚至更少，用"精度换速度+省显存"。
  - **为什么社区在关注**：Commit 4、5、7 都在修量化相关的 bug（ROCm MXFP4、SM120 CUTLASS 布局、NVFP4 选哪个 MoE runner）。量化已经从"能跑"进入"每种硬件每种布局都要正确"的精细化阶段。
  - **对新手意味着什么**：量化不是调个参数就完事，**权重在内存里怎么排列（interleaved vs. split）** 会直接决定结果对不对。这是当前最缺人的方向之一。

- **关键词：int64 溢出（32-bit offset overflow）**
  - **一句话通俗解释**：GPU kernel 里用 32 位整数算"第几个元素"的地址，当张量元素数超过 2^31（约 21 亿）时就会算错，读到别的地方去。
  - **为什么社区在关注**：Commit 9、10、17 都在把 `int32` 偏移改成 `int64`。大模型 + 大 KV cache + 长上下文让张量越来越大，这个"沉默的 bug"开始频繁爆雷。
  - **对新手意味着什么**：写 Triton/CUDA kernel 时，**凡是 `program_id * stride` 这种乘法，都要想一想会不会超 int32**。这是一个非常经典的"只在生产大模型上才复现"的坑。

- **关键词：AMD ROCm / 异构硬件适配**
  - **一句话通俗解释**：让同一套代码在 NVIDIA GPU 之外，也能在 AMD GPU（ROCm 软件栈）、NPU 等硬件上高效运行。
  - **为什么社区在关注**：Commit 4、13、14、15、18 全是 AMD 相关（MXFP4、ROCm Conv3d、MHA v4、Triton LayerNorm、MI355X cookbook）。AMD 正在成为 LLM 推理的一等公民。
  - **对新手意味着什么**：只懂 CUDA 已经不够了。**Triton 这种跨厂商的 kernel DSL** 越来越重要，会 Triton 等于同时能写 NVIDIA 和 AMD 的高性能 kernel。

- **关键词：投机解码（Speculative Decoding / MTP / DSpark）**
  - **一句话通俗解释**：让一个小"草稿模型"先猜几个 token，大模型再一次性验证，猜对了就白赚速度。
  - **为什么社区在关注**：Commit 2 给 Ling-3.2 加了原生 MTP 和 DSpark 支持，Commit 18 的 cookbook 也在用 DSpark。投机解码正在从"实验特性"变成"默认配置"。
  - **对新手意味着什么**：这是当前 LLM 推理加速最热的方向之一。理解"草稿-验证"这套范式，是进入推理系统领域的敲门砖。

---

## 🧪 重要知识点 & 动手实验

### 知识点 1：Pinned Memory 与 GPU↔CPU 数据搬运

- **是什么**：GPU 显存和 CPU 内存是两块独立的内存。数据要在两者之间搬，走的是 PCIe/NVLink。普通（pageable）内存搬运时，驱动要先把它拷到一块"锁页"的临时缓冲区再 DMA，多一次拷贝。而 `pin_memory=True` 的张量本身就是锁页的，DMA 引擎可以直接读写。

- **为什么重要**：在多模态推理中，图像特征张量动辄几十上百 MB，每个请求都要从 GPU 搬到 CPU 再送进调度器。如果每次搬运都多一次中转拷贝，延迟和带宽都会显著变差。Commit 1 就是把 `tensor.to("cpu")` 换成 `copy_to_host()`，对大张量走 pinned staging buffer。

- **动手试试**：

```python
import torch, time

N = 64 * 1024 * 1024  # 64M 个 float32 = 256MB

# 普通页内存
cpu_pageable = torch.empty(N, dtype=torch.float32)
gpu = torch.empty(N, dtype=torch.float32, device="cuda")

# 锁页内存
cpu_pinned = torch.empty(N, dtype=torch.float32, pin_memory=True)

def bench(dst, label):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(10):
        dst.copy_(gpu, non_blocking=True)
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / 10
    print(f"{label}: {dt*1000:.2f} ms, {N*4/dt/1e9:.2f} GB/s")

bench(cpu_pageable, "pageable")
bench(cpu_pinned, "pinned  ")
```

- **预期结果**：pinned 版本的带宽通常明显更高（在 PCIe Gen4 上 pageable 约 6-8 GB/s，pinned 可到 12-25 GB/s）。如果你看到 pinned 快 1.5~3 倍，说明你理解了"多一次中转拷贝"的代价。

---

### 知识点 2：量化权重的内存布局（interleaved vs. split）

- **是什么**：MoE 的 gate 和 up 两个投影矩阵，在 checkpoint 里可能是交错存的 `[gate_0, up_0, gate_1, up_1, ...]`，也可能是前后两半存的 `[gate...; up...]`。不同 kernel 要求不同布局，加载时必须按 kernel 的期望重排，否则算出来的结果全错。

- **为什么重要**：Commit 5 的 bug 就是"标准 MXFP4 checkpoint 用的是两半布局，但配置里默认的 interleave 标志没关"，导致 SM120 CUTLASS 路径重排错位。这类 bug **不会崩溃，只会输出乱码**，极难排查。Commit 4 也在处理 AITER 的 gate_mode 与 FP4 payload 的关系。

- **动手试试**：

```python
import torch

E, N, K = 2, 4, 3  # 2 个专家，每个 gate/up 各 4 行，K=3

# 模拟 interleaved 布局: [g0, u0, g1, u1, ...]
interleaved = torch.arange(E * 2 * N * K).reshape(E, 2 * N, K)
print("interleaved 前两行:\n", interleaved[0, :2])

# 错误地当成 split 处理
wrong_gate, wrong_up = interleaved.split(N, dim=1)
print("误当 split 得到的 'gate':\n", wrong_gate[0])

# 正确地按 interleaved 取
right_gate = interleaved[:, 0::2]
right_up   = interleaved[:, 1::2]
print("正确 interleaved 的 gate:\n", right_gate[0])

# 再模拟 split 布局
split = torch.arange(E * 2 * N * K).reshape(E, 2 * N, K)
# 如果 checkpoint 实际是 split，却按 interleaved 取，也会错
print("split 布局按 interleaved 取 gate:\n", split[:, 0::2][0])
```

- **预期结果**：你会看到 `wrong_gate` 和 `right_gate` 完全不同。这直观说明：**布局判断错了，权重加载就全错，而且不会报错**。学会加载后做一次小规模数值对拍（和参考实现比），是防这类 bug 的必备习惯。

---

### 知识点 3：int32 溢出——大模型 kernel 的隐形杀手

- **是什么**：CUDA/Triton kernel 里算地址通常是 `base + row * stride + col`。如果 `row * stride` 用 32 位有符号整数算，超过 2^31 - 1 ≈ 21.5 亿就会回绕成负数，读写到错误位置。

- **为什么重要**：Commit 17 的测试构造了一个超过 2^31 元素的张量来验证；Commit 9、10 在 KDA/线性注意力里把 slot 索引升级成 int64。大模型 + 长序列 + 大 KV cache 让"元素总数超 21 亿"变得很常见（比如 128K 上下文 × 大 hidden × 多请求）。

- **动手试试**：

```python
import numpy as np

# 模拟 kernel 里的 int32 地址计算
row = 1_000_000
stride = 3_000  # 每个 row 有 3000 个元素

# 用 int32 算
addr_i32 = np.int32(row) * np.int32(stride)
print("int32 地址:", addr_i32, "  (实际应为", row*stride, ")")

# 用 int64 算
addr_i64 = np.int64(row) * np.int64(stride)
print("int64 地址:", addr_i64)

# 找临界点
for r in [700_000, 715_000, 716_000]:
    a = np.int32(r) * np.int32(stride)
    print(f"row={r}: int32={a}, 正确={r*stride}, {'溢出!' if a < 0 else 'ok'}")
```

- **预期结果**：你会看到某个 row 之后 int32 结果变成负数。这解释了为什么 kernel 里"小规模测试全对，上生产大模型就出乱码"。**写 kernel 时，凡是 `program_id * stride` 都默认转 `.to(tl.int64)`**，是今天 commit 反复强调的防御性写法。

---

### 知识点 4：投机解码的"草稿-验证"范式

- **是什么**：大模型每生成一个 token 都要跑一次完整前向。投机解码让一个小模型（draft）先连续猜 k 个 token，大模型（target）一次前向并行验证这 k 个，接受前缀匹配的部分。因为大模型一次前向的成本和生成 1 个 token 差不多，猜对越多，加速越明显。

- **为什么重要**：Commit 2 给 Ling-3.2 加了原生 MTP（Multi-Token Prediction）和 DSpark 支持，Commit 18 的 cookbook 用 DSpark。这是当前推理加速的主力手段，理解这套范式是进入推理系统的必修课。

- **动手试试**（用伪代码理解接受逻辑，不需要真模型）：

```python
import random

def speculative_decode(target_probs, draft_probs, k=4):
    """极简演示：draft 猜 k 个 token，target 验证并决定接受几个。"""
    drafted = [max(range(len(draft_probs)), key=lambda i: draft_probs[i])
               for _ in range(k)]
    accepted = []
    for t, tok in enumerate(drafted):
        p_target = target_probs[tok]
        p_draft  = draft_probs[tok]
        # 标准投机采样接受概率: min(1, p_target / p_draft)
        if random.random() < min(1.0, p_target / max(p_draft, 1e-9)):
            accepted.append(tok)
        else:
            break
    return drafted, accepted

# 假设 draft 和 target 分布接近（猜得准）
draft  = [0.1, 0.6, 0.2, 0.1]
target = [0.1, 0.55, 0.25, 0.1]
for _ in range(5):
    d, a = speculative_decode(target, draft, k=4)
    print(f"draft 猜了 {d}，接受 {len(a)} 个: {a}")
```

- **预期结果**：因为 draft 和 target 分布接近，大部分 token 被接受（每次能"白赚"好几个 token）。如果让 draft 分布偏离 target（比如把 draft 改成 `[0.4,0.1,0.1,0.4]`），接受率会明显下降。这直观说明：**draft 模型和 target 越像，加速越大**——这正是 MTP/DSpark 要解决的核心问题。

---

### 知识点 5：JIT kernel 编译与 CUDA Graph 捕获

- **是什么**：SGLang 很多高性能 kernel 是运行时 JIT 编译的（Triton 编译成 PTX，或 C++ 扩展现场 nvcc）。CUDA Graph 则是把一串 kernel 启动"录下来"一次性重放，省掉每次启动的 CPU 开销。两者结合时，JIT 编译必须发生在捕获之前。

- **为什么重要**：Commit 19 优化了 Marlin MoE 的 alignment kernel（减少 launch 次数），Commit 20 修了 quack gemm 接口变更（`gemm_out` 被移除改成 `gemm(out=)`）。这些都跟"kernel 怎么被调用、怎么被捕获"有关。JIT 接口一改，CUDA Graph 捕获就可能失败。

- **动手试试**：

```python
import torch, triton, triton.language as tl

@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, x + y, mask=mask)

n = 1024
x = torch.randn(n, device="cuda")
y = torch.randn(n, device="cuda")
out = torch.empty(n, device="cuda")

# 第一次调用会触发 JIT 编译
add_kernel[(n // 256,)](x, y, out, n, BLOCK=256)
torch.cuda.synchronize()
print("JIT 编译后结果正确:", torch.allclose(out, x + y))

# 用 CUDA Graph 捕获
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    add_kernel[(n // 256,)](x, y, out, n, BLOCK=256)
g.replay()
torch.cuda.synchronize()
print("CUDA Graph 重放结果正确:", torch.allclose(out, x + y))
```

- **预期结果**：第一次调用有明显编译延迟（几十毫秒到几秒），之后调用很快；CUDA Graph 捕获后 replay 几乎无 CPU 开销。如果你把第一次 JIT 调用放进 graph 捕获块里，通常会报错——这就是为什么生产系统要"warmup 后再捕获"。

---

## 🔥 重要更新

1. **Commit 1（VLM pinned memory）**：把多模态大特征张量的 CPU 搬运改成走 pinned staging buffer，直接优化 VLM 推理端到端延迟，是所有多模态部署都能受益的底层改动。

2. **Commit 2（Ling-3.2 VLM + 原生 MTP/DSpark）**：新增一个完整模型支持，并打通了 DSpark 投机解码在 DP attention + DeepEP 下的部署路径，文档给了 8×H200 的完整启动命令，是本周最"重量级"的功能。

3. **Commit 11（KV cache 释放期间挂起请求）**：修了一个会导致进程崩溃的严重 bug——KV cache 被 unmap 后，调度器仍可能调度到 unmapped 内存。新增 `KVReleaseGate` 在释放期间按到达顺序挂起请求，属于稳定性关键修复。

4. **Commit 17 / 9 / 10（int64 偏移修复）**：三个 commit 一起把多个 kernel 的 32 位地址计算升级为 64 位，解决大模型 + 长上下文下"静默算错"的问题，对长序列用户影响直接。

---

## 📋 逐条解读

### 1. [Perf] VLM: Stage large feature copies to host through pinned memory (#55550)

- **代码层面**：改了 `multimodal_processor_mixin.py`、`kimi_k3.py`、`qwen_vl.py` 三个文件，把原来直接调用的 `tensor.cpu()` / `.to("cpu")` 统一替换成新函数 `copy_to_host()`（来自 `transport/host_copy.py`）。这个函数对大张量走 pinned 内存中转，小张量可能仍走普通路径。

- **新手概念课堂**：想象你要把一箱书从楼上搬到楼下。普通内存像"书散放在地上"，你得先装进箱子才能搬；pinned 内存像"书已经在标准箱子里"，叉车（DMA）直接就能叉走。省掉"装箱"这一步，就是省掉一次内存拷贝。

- **对你有什么影响**：跑多模态模型（Qwen-VL、Kimi、GLM-V）时，长图/视频的首 token 延迟会略微降低，GPU 利用率更平滑。你不需要改任何参数，升级即生效。

---

### 2. [Feat] models: Support Ling-3.2 VLM with native MTP and DSpark (#52593)

- **代码层面**：主要在文档 `speculative_decoding.mdx` 增加了 DSpark + DP attention + DeepEP 的部署章节，并给了 8×H200 的完整启动命令；同时改了 `rotary_triton.py` 里的 Ernie4.5 RoPE fused kernel，加了一个 `match_cuda_rope` 编译期开关，让 Triton 版本的浮点运算顺序（fma 形式）和 CUDA 版本严格一致。

- **新手概念课堂**：`match_cuda_rope` 就像"两家工厂生产同一个零件，要求螺丝拧的先后顺序完全一样，否则成品尺寸差一丁点"。浮点加法不满足结合律，`(a*b) - (c*d)` 和 `a*b - c*d` 在不同编译器下结果可能差最后几位，导致投机解码的验证对不上。

- **对你有什么影响**：想跑 Ling-3.2 的用户现在有了官方推荐的 DSpark 部署配方；对普通用户来说，RoPE kernel 的数值一致性修复让不同后端之间的输出更可复现。

---

### 3. [Doc] mm: Clarify when VLM image preprocessing uses native CUDA kernels (#57038)

- **代码层面**：纯文档改动，改了 `server_arguments.mdx` 和 `multimodal_language_models.mdx`。澄清了 `--image-processor-backend`（auto/torchvision/pil）选的是 **Transformers 的 image processor 后端**，不是 SGLang 自己的 CUDA 预处理 kernel；SGLang 的 CUDA kernel（resize/normalize/patchify）是自动启用的，不需要开 CUDA IPC。

- **新手概念课堂**：这就像你去餐厅点菜，`--image-processor-backend` 是"选哪个服务员给你点单"，而 SGLang 的 CUDA kernel 是"后厨用哪口锅炒菜"。两个是不同层面的东西，之前文档让人误以为选了 pil 就关掉了 GPU 加速。

- **对你有什么影响**：如果你之前为了"用 GPU 预处理"去开 `--mm-feature-transport=cuda_ipc`，现在知道没必要了——那是控制特征传输方式的，不是控制预处理的。

---

### 4. [Fix] [AMD] mimo-v2.6: Enable MXFP4 on ROCm (#41573)

- **代码层面**：改了 `moe_runner/aiter.py` 和 `quantization/fp8.py`。核心是 `swiglu_interleave` 的判断逻辑：原来只看 `swiglu_limit > 0` 和环境变量，现在优先读 `fused_moe_kwargs` 里显式传入的 `gate_mode`；并在 `fp8.py` 里把 `fp8_activations` 的判定从只看 `is_fp4_expert` 扩展到"shuffle MoE MXFP4 + interleaved + 无 swiglu limit"的情况。

- **新手概念课堂**：SwiGLU 是 MoE 里的激活函数，AITER 的 fused MoE 有两种 gate 排列模式（INTERLEAVE 和普通）。INTERLEAVE 模式下 AITER 会消费 bf16/fp8 激活而不是打包的 FP4 数据。之前代码只根据"有没有 clamp"来猜模式，现在改成"显式配置优先"，避免猜错。

- **对你有什么影响**：在 AMD ROCm 上跑 mimo-v2.6 的 MXFP4 量化版时，MoE 层不再输出错误结果或崩溃。NVIDIA 用户不受影响。

---

### 5. [Fix] mxfp4: Honor gate/up layout and SwiGLU config in SM120 CUTLASS preprocessing (#53822)

- **代码层面**：改了 `quantization/mxfp4.py` 的 `_process_weights_for_sm120_cutlass`。原来硬编码假设 checkpoint 是 interleaved 布局（`[gate_0, up_0, ...]`），现在根据 `config.gemm1_alpha is not None and config.gate_up_interleaved` 判断；bias 的重排也复用了统一的 `_stack_up_gate_w13`；SwiGLU 的 alpha/beta/limit 参数改为从 `materialize_swiglu_params_for_cutlass` 统一生成，而不是硬编码 1.702。

- **新手概念课堂**：见"知识点 2"。这里的关键是**同一个模型文件在不同 kernel 后端下需要不同的权重布局**，加载时要做"翻译"。翻译错了不会报错，只会输出胡言乱语。

- **对你有什么影响**：在 SM120（RTX 50 系 / Blackwell 消费卡）上跑 GPT-OSS 等 MXFP4 模型时，输出正确性得到修复。之前可能遇到"模型能加载但回答是乱码"的情况。

---

### 6. [Feat] flashinfer-autotune: Use the per-rank managed v2 stores across nodes (#56376)

- **代码层面**：改了 `flashinfer_autotune.py` 的 `_managed_cache_covers_multi_rank()`，去掉了 `parallel.nnodes == 1` 的限制。现在多节点部署也能用 FlashInfer 的 managed autotune cache（每个 rank 存自己的 store，按全局 rank 命名，互不读取）。测试也相应更新。

- **新手概念课堂**：autotune 是"kernel 第一次跑某个 shape 时，试多种实现挑最快的"，结果可以存盘复用。之前多节点部署只能存成 per-rank JSON 文件，现在统一进 managed store，格式更规范、查找更快。

- **对你有什么影响**：多机多卡部署时，重启服务后 autotune 结果能更好地复用，冷启动更快。前提是用 `SGLANG_CACHE_DIR` 且各节点缓存目录独立。

---

### 7. [Doc] cookbook: Use marlin MoE runner for Qwen3.6-35B-A3B NVFP4 on RTX Spark (#54858)

- **代码层面**：纯文档/前端 snippet 改动。把 RTX Spark 上 Qwen3.6-35B-A3B-NVFP4 的推荐 `--moe-runner-backend` 从 `flashinfer_cutlass` 改成 `marlin`，并更新了 `qwen36-deployment.jsx` 生成器。

- **新手概念课堂**：这个 checkpoint 是 `W4A16_NVFP4`（权重 4 位、激活 16 位）。`flashinfer_cutlass` 会把激活也压到 FP4，可能损失精度；`marlin` 保留 16 位激活，更稳。文档还说明用户仍可手动选 `flashinfer_cutlass` 换性能，但会有启动警告。

- **对你有什么影响**：在 RTX Spark 上按 cookbook 部署 Qwen3.6 时，默认配置更准。如果你追求极致速度且能接受精度损失，可以手动改回去。

---

### 8. [Refactor] mem_cache: Match fused-draft sharing to target lifetimes (#56852)

- **代码层面**：在 `mem_cache/kv/decl.py` 新增 `sub_pool_name()`、`target_lifetimes()`、`shared_lifetime()` 三个函数，把原来散落在 `plan.py` 里的 `_SUB_POOL_NAMES` 字典和窗口命名逻辑集中起来。`plan.py` 相应删掉本地副本，改用新函数。核心是让投机解码的 draft 模型根据"生命周期（retention）匹配"来共享 target 的 sub-pool。

- **新手概念课堂**：KV cache 按"活多久"分池：full（整段请求）、mamba（状态）、request（单请求）、window（滑动窗口）。draft 模型的窗口层要和 target 里"保留策略相同"的层共享内存池，否则会浪费或冲突。这个重构把"按生命周期匹配"的规则显式化。

- **对你有什么影响**：用投机解码 + 滑动窗口注意力（如某些混合架构模型）时，显存分配更合理。普通用户感知不到，但能减少 OOM。

---

### 9. [Refactor] linear-attn: Select verify writer rows by the commit's scratch source (#56861)

- **代码层面**：改了 `kda_decode_mtp.py`、`seg_la.py`、`hybrid_linear_attn_backend.py`。核心是把多个 kernel 里的 `s_offset`、`track_state_offset`、`cache_indices`、`scratch_row` 从默认 int32 显式转成 `tl.int64` / `cutlass.Int64`，并重构了 `_request_source_needs()` 的判定逻辑，让 verify 阶段的 writer 行选择依据"commit 的 scratch 来源"。

- **新手概念课堂**：见"知识点 3"。线性注意力（KDA/LA）的状态池每行可能跨越整个 entry，`slot * stride` 很容易超 int32。这里还涉及"verify 阶段写哪一行"的逻辑：MTP 投机解码时，草稿 token 的状态要写到 scratch 行，验证通过后再 commit 到正式行。

- **对你有什么影响**：长上下文 + 线性注意力模型（Kimi-Linear、Bailing KDA、GLM-5-Next）+ 投机解码时，不再出现状态写错位置导致的输出错乱。

---

### 10. [Fix] kda: Reject state pools FlashInfer KDA cannot address (#56698)

- **代码层面**：新增 `_uses_kda_backend()` 判断，并在 `attention_hook.py` 里给 FlashInfer 的使用加上 `not (cfg.enable_unified_memory and _uses_kda_backend(...))` 条件；`kda_backend.py` 新增 `_validate_flashinfer_kda_state_offsets()`，在初始化时检查每个 per-layer view 是否超过 2^31 元素，超了就拒绝并回退到别的后端。

- **新手概念课堂**：FlashInfer 的 `recurrent_kda` 用 32 位算 slot 偏移。unified memory 下状态池的 slot stride 是整个多层 entry，很容易超 2^31。与其"算错"，不如"启动时就拒绝"，让用户换后端。

- **对你有什么影响**：开 `--enable-unified-memory` 跑 KDA 类模型时，如果状态池太大，启动会明确报错而不是运行中静默出错。这是"fail fast"的正确做法。

---

### 11. [Fix] checkpoint: Hold requests in the scheduler while the KV cache is released (#56332)

- **代码层面**：新增 `scheduler_components/kv_release_gate.py`（`KVReleaseGate` 类），在 `scheduler.py` 里 `maybe_init_kv_release_gate()` 初始化，并在 `process_input_requests()` 里用 `self.kv_release_gate.admit(recv_reqs)` 过滤输入。只在 `enable_memory_saver` 时启用。

- **新手概念课堂**：`/pause_generation` 是在 tokenizer 层拦新请求，但多 tokenizer worker 时，广播有延迟，某个 worker 正在 tokenize 的请求可能在 KV cache 被 unmap 之后才到调度器。调度器如果直接调度它，就会访问已释放的显存 → 进程崩溃。`KVReleaseGate` 在调度器内部再拦一道，按到达顺序挂起，KV cache 恢复后再放行。

- **对你有什么影响**：使用 checkpoint / 权重热更新 / 显存释放功能的用户，不再遇到"pause 之后偶发崩溃"。这是稳定性修复，普通推理用户无感。

---

### 12. [Test] [NPU] npu: Only retain accuracy tests for the deepseek-v4-pro model and remove disabled off-CP/off-DSpark variants (#56955)

- **代码层面**：删除了 `.github/workflows/nightly-test-npu.yml` 里一堆被注释掉的测试条目，并删除了对应的 `test_npu_deepseek_v4_flash_..._off_cp.py` 等测试文件（共十几个文件、上千行）。只保留 deepseek-v4-pro 的 accuracy 测试。

- **新手概念课堂**：这是"技术债清理"。off_cp（关掉 context parallel）、off_dspark（关掉 DSpark）这些变体已经被注释禁用很久，留着只会让 CI 配置越来越难读。删掉它们等于"把仓库里的死代码扫干净"。

- **对你有什么影响**：NPU 用户/开发者看 CI 配置更清晰。普通用户无影响。

---

### 13. [Perf] [AMD] diffusion: Run ROCm Wan VAE Conv3d as native BF16 conv3d behind SGLANG_ROCM_VAE_NATIVE_CONV3D (#53042)

- **代码层面**：改了 `platforms/rocm.py` 的 `_conv3d_as_batched_conv2d`，新增 `weight_3d` 参数；当环境变量 `SGLANG_ROCM_VAE_NATIVE_CONV3D=1` 时，保存原始 Conv3d 权重，直接调 `F.conv3d` 而不是"时间维 unfold 成 batched Conv2d"。新增单元测试 `test_rocm_vae_native_conv3d.py`。

- **新手概念课堂**：Conv3d 在 ROCm 上原本被替换成"把时间维展开成 batch 的 Conv2d"，因为老版本 MIOpen 的 Conv3d 慢。但 unfold 会把输入复制 Kt 份（在原始 dtype 下），内存和带宽都浪费。新版 MIOpen 的直接 BF16 Conv3d 更快，所以加了个开关让用户选。

- **对你有什么影响**：在 MI355X 上跑 Wan2.2 T2V 视频生成时，设 `SGLANG_ROCM_VAE_NATIVE_CONV3D=1` 可提速 VAE 解码。默认关闭，因为只在 832x480 上验证过。

---

### 14. [Perf] [AMD] diffusion: Route Wan BF16 head-dim-128 attention to MHA v4 on ROCm behind SGLANG_ROCM_MHA_V4 (#53047)

- **代码层面**：改了 `attention/backends/aiter.py`，新增 `_ROCM_MHA_V4_ENABLED` 环境变量开关；在 `_forward_bf16` 里，当满足"BF16 + head_dim=128 + 非 causal + dropout=0 + q/k 序列等长"时，走 `_flash`（MHA v4）而不是 `aiter.flash_attn_func`。新增单元测试 `test_rocm_mha_v4_dispatch.py`。

- **新手概念课堂**：注意力 kernel 有多个版本（fmha v3、MHA v4），不同版本在不同 shape 上快慢不同。MHA v4 在 BF16 head_dim=128 的 dense attention 上更快，但输出和 v3 在 BF16 舍入上有差异，40 步的 Wan2.2 生成还没完全对齐，所以做成 opt-in。

- **对你有什么影响**：AMD 用户跑 Wan2.2 A14B 视频生成，设 `SGLANG_ROCM_MHA_V4=1` 可提速注意力。默认关闭，因为数值差异可能影响生成质量。

---

### 15. [Perf] [AMD] diffusion: Add opt-in FP32 Triton LayerNorm scale/shift for Wan on ROCm behind SGLANG_ROCM_TRITON_NORM_SCALE_SHIFT (#53044)

- **代码层面**：新增 `kernels/ops/diffusion/norm/rocm_norm_scale_shift_triton.py`，实现一个融合 kernel：`(residual + gate * x) -> LayerNorm -> * (1 + scale) + shift`，FP32 计算、BF16/FP16 存储，对标 CUDA 的 `fused_norm_scale_shift`。通过环境变量 `SGLANG_ROCM_TRITON_NORM_SCALE_SHIFT` 启用。

- **新手概念课堂**：Wan2.2 的 DiT block 里有"残差 + 门控 + LayerNorm + 调制"这一长串逐元素操作。分开跑要读写显存好几次，融合成一个 kernel 只读写一次，带宽省一半以上。这是"算子融合"的经典案例。

- **对你有什么影响**：AMD 用户跑 Wan2.2 视频生成，开启后 LayerNorm 相关部分提速。默认关闭，因为只验证了部分 shape。

---

### 16. [Fix] [MLX] tests: Set vocab size in runner fixtures (#56964)

- **代码层面**：改了 `test_attn_dp_request_capacity.py` 和 `test_max_running_requests.py` 两个测试文件，在 `_stub_for_initialize` / `_hybrid_stub_for_initialize` 里给 stub 配置加上 `vocab_size=32000`。

- **新手概念课堂**：测试用的"假模型配置"（stub）之前没设 vocab_size，新代码某处开始读这个字段，测试就挂了。补上默认值即可。这是"测试夹具随代码演进同步更新"的日常维护。

- **对你有什么影响**：无。纯测试修复，保证 MLX 后端 CI 绿灯。

---

### 17. [Fix] attention: Use int64 token offsets in layernorm_gated and fused_qk_rmsnorm_rope_gate (#47973)

- **代码层面**：改了 `layernorm_gated.py` 的 `row_start = tl.program_id(0).to(tl.int64) * ROWS_PER_BLOCK` 和 `fused_qk_rmsnorm_rope_gate.py` 的 `token = tl.program_id(0).to(tl.int64)`。新增测试 `test_strided_gate_rows_past_int32_offset`，构造超过 2^31 元素的张量验证最后几行正确。

- **新手概念课堂**：见"知识点 3"。这里特别典型：`program_id * ROWS_PER_BLOCK` 看起来人畜无害，但当总行数 × 行宽超过 21 亿时，`program_id * stride` 就溢出。新测试用 `2**31 // width + 2` 个 token

---
> 🤖 Generated by [daily-llm-tracker](https://github.com/ball-out-of-tune/daily-llm-tracker)