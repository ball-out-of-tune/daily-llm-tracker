# 🚀 vLLM & SGLang 每日更新 — 2026-12-14

> 自动生成于 2026-12-14 16:19 UTC | AI 解读: ✅ 含代码解读

## vllm
## 💡 今日关键词

- **关键词：DCP/PCP 并行几何（Context Parallel 的块大小缩放）**
  - **为什么社区在关注**：vLLM 正在把"上下文并行"（DCP/PCP）从"能跑"推进到"每个边界都算对"。今天有 4 个 commit（#73972、#72644、#59325、#73187）都在修并行分片下的块计数、日志复制、生产者完成状态，说明长上下文分布式推理是当前最热的战场。
  - **对新手意味着什么**：如果你在学分布式推理，`block_size × dcp_world_size` 这类"几何缩放"是最容易踩坑的地方。能读懂这些 PR，你就能参与最核心的调度/KV 缓存层。

- **关键词：KV Offload 分层（Tiering）与 promotion 语义**
  - **为什么社区在关注**：#73187 把"promotion（把块从二级存储提升到 CPU 层）"从 lookup 阶段挪到 commit_hits 阶段，#74190 补了大量跨 TP 隔离与重启提升测试。这说明 vLLM 的 KV 缓存体系正在从"GPU 内存"扩展到"GPU + CPU + 磁盘 + 对象存储 + P2P"的多层架构。
  - **对新手意味着什么**：多级缓存（LRU、promotion、pin）是系统工程经典题，这里有一个生产级实现可以照着学。

- **关键词：MoE 稀疏路由与专家投影的"本地化跳过"**
  - **为什么社区在关注**：#73933 让 Nemotron Shortcut 的 Triton kernel 直接 `return` 掉非本地专家的行，#68464 把 Mamba2 的 in_proj 做成"每个 slice 独立量化 + 每种格式一个融合线性层"。MoE 的算力浪费主要来自"路由到了但不在本卡"的空转。
  - **对新手意味着什么**：写 Triton/CUDA kernel 时，"早退（early return）"和"掩码（mask）"的区别是性能分水岭，值得动手验证。

- **关键词：安全校验前移到前端（Rust Frontend）**
  - **为什么社区在关注**：#66237 在 Rust 前端拒绝 `kwargs_data` 里的保留字段 `self`，#73696 修掉"任何含 nano 的模型 ID 都被误判为 nemotron_v3"，#73778 保证引擎死亡时先回完 in-flight 请求再退出。前端正在承担越来越多的"守门人"职责。
  - **对新手意味着什么**：Rust + 服务端工程（gRPC、优雅关闭、输入校验）是 vLLM 新的增长点，门槛比 CUDA 低，机会多。

- **关键词：量化与精度 bug 的"数值正确性"回归**
  - **为什么社区在关注**：#73986 因为 cuBLAS bug 6854729（Blackwell 上 beta≠0 的 GEMM 会算错）在 Docker 里强制覆盖 `nvidia-cublas==13.8.2.12`；#68464 给 Mamba2 做 per-slice 量化。说明"跑得快"之后，"算得对"成了新的关注点。
  - **对新手意味着什么**：量化不是"把权重转成 fp8 就完事"，per-slice/per-group 的粒度、kernel 的数值稳定性都是硬功夫。

## 🧪 重要知识点 & 动手实验

- **知识点 1：块大小 × 并行度 = 有效块大小（DCP 几何缩放）**
  - **是什么**：在 decode context parallel（DCP）下，每个 KV block 覆盖的 token 数不是 `block_size`，而是 `block_size × dcp_world_size`。算"覆盖 N 个已计算 token 需要几个 block"时，除数必须是缩放后的块大小。
  - **为什么重要**：如果用了未缩放的 `group.block_size`，算出来的 `num_valid_blocks` 会偏大，把"lookahead block"（预留给投机解码的额外块）也交给 KV connector，对端没有这个块就会崩溃或读到垃圾。这是典型的"分布式几何不一致"bug。
  - **动手试试**：
    ```bash
    cd vllm
    python -m pytest tests/v1/core/test_prefix_caching.py -k "dcp_block_size" -v
    ```
    再手动验证缩放逻辑：
    ```python
    from vllm.utils.math_utils import cdiv
    block_size, dcp, num_tokens = 16, 4, 62
    print("未缩放:", cdiv(num_tokens, block_size))          # 4
    print("DCP 缩放:", cdiv(num_tokens, block_size * dcp))  # 1
    ```
  - **预期结果**：pytest 通过；手动脚本打印出 4 和 1，你会直观看到"不缩放会多要 3 个块"，从而理解为什么 connector 会拿到不该拿的块。

- **知识点 2：Triton kernel 里的 early return vs mask**
  - **是什么**：Triton 中 `if (expert < BEGIN) | (expert >= END): return` 是整块 program 提前退出；而 `valid = (expert >= BEGIN) & (expert < END)` 加在 `tl.load` 的 mask 里是"照常加载但填 0"。前者省掉整个 tile 的计算，后者仍要跑完循环。
  - **为什么重要**：MoE 里每个 token 只路由到少数专家，EP（专家并行）下大部分 assignment 指向非本地专家。用 mask 会让 GPU 空转；用 early return 能直接跳过，是 MoE kernel 性能的关键。
  - **动手试试**：读 `vllm/models/nemotron_shortcut/nvidia/moe/kernels.py` 的 `_expert_mm`，然后跑：
    ```bash
    python -m pytest tests/models/nemotron_shortcut/moe/test_kernels.py -k "triton_experts_sum_only_local_routes" -v
    ```
    测试里 `ids = [[2, 1], [4, 3], [-1, 4]]`，`BEGIN=2, END=4`，只有 expert 2、3 是本地。你可以把 `return` 改成 mask 版本，观察输出是否仍正确（应该正确）但耗时变长。
  - **预期结果**：测试通过，输出 `[0.25, 6.0, 0.0]`（expert 2 是恒等映射，expert 3 缩放 2²×2）。你会理解"非本地行被跳过且 `_expert_sum` 会把它 mask 掉"。

- **知识点 3：KV Offload 的 lookup / commit_hits 两阶段语义**
  - **是什么**：`lookup` 只做"发现"——告诉调度器哪些块可能命中，不做任何副作用；`commit_hits` 才真正"认领"块并触发 promotion（把二级存储的块提升到 CPU 层）。请求如果被调度器跳过，就什么都不动。
  - **为什么重要**：如果 lookup 就 promotion，被 preempt 或跳过的请求会白白搬数据、占 CPU 内存，还会污染 LRU。两阶段设计保证"要么全提交，要么全不提交"（all-or-nothing）。
  - **动手试试**：
    ```bash
    python -m pytest tests/v1/kv_offload/tiering/p2p/test_manager.py -k "sent_fetch_rounds" -v
    ```
    打开 `tests/v1/kv_offload/tiering/p2p/test_sessions.py` 里 `test_mixed_hit_miss_pending_defers_response_until_aggregate`，看注释：`claim_hits` 被调用时参数从 `(b"hA",)` 变成 `(b"hA", b"hB")`——pending 的 key 也在同一次 claim 里被认领。
  - **预期结果**：测试通过。你会看到"lookup 返回 HIT_PENDING 三次后，commit_hits 才发出唯一一次 PD fetch"，理解副作用与查询分离的价值。

- **知识点 4：量化配置的 per-slice 粒度（Mamba2 in_proj）**
  - **是什么**：Mamba2 的 `in_proj` 是一个大线性层，输出被切成多个 slice（gate、conv、dt 等），每部分对精度要求不同。per-slice 量化允许给每个 slice 指定独立量化格式，并"每种格式融合成一个线性层"以减少 kernel launch。
  - **为什么重要**：整层统一量化会让敏感的 slice（如 dt）精度崩掉；per-slice 既保精度又保速度。融合线性层避免"切 4 份调 4 次 GEMM"的开销。
  - **动手试试**：
    ```bash
    python -m pytest tests/kernels/mamba/test_ssu_dispatch.py -k "replayssm_mixer_selects_mtp_layout" -v
    ```
    注意测试里新增了 `mixer.in_proj_groups = [mod.MAMBA2_IN_PROJ_SLICES]`——这就是 slice 分组。再跑 `tests/model_executor/test_nemotron_h_quantization.py`，看 `Fp8Config()` 如何一路传到 `LMHead`。
  - **预期结果**：测试通过。你会理解"量化配置不是全局开关，而是按层/按 slice 传递的对象"。

- **知识点 5：服务端优雅关闭时"先答完再退出"**
  - **是什么**：引擎死亡时，Rust 前端会把 `shutdown_timeout` 至少提升到 2 秒（`UNHEALTHY_MIN_DRAIN_TIMEOUT`），确保已经在飞的 `/health_generate` 等请求能收到错误响应，而不是连接被直接掐断。
  - **为什么重要**：`--shutdown-timeout 0` 本意是"立刻退"，但会让客户端看到 TCP reset 而不是 HTTP 503，排查困难。区分"正常关闭"和"故障关闭"的最小 drain 时间是生产级服务的基本功。
  - **动手试试**：
    ```bash
    cd rust && cargo test -p vllm-server engine_death_answers_in_flight_requests_before_exit -- --nocapture
    ```
    读 `rust/src/server/src/lib.rs` 里 `serve` 函数：`if !*health.borrow() { shutdown_timeout = shutdown_timeout.max(UNHEALTHY_MIN_DRAIN_TIMEOUT); }`。
  - **预期结果**：测试通过。你会看到 `TestLlm` 的 `check_health` 把 health 置 false 后 sleep 100ms 再返回 `EngineDead`，服务器仍给在飞请求回了错误响应。

## 🔥 重要更新

- **#73986 cuBLAS 版本强制覆盖**：Blackwell/Blackwell Ultra/Rubin 上 `beta != 0` 的 GEMM 在旧 cuBLAS 会算错，CUDA 13 Docker 镜像现在强制 `nvidia-cublas==13.8.2.12`。如果你在 Blackwell 上跑出"偶发数值错误"，先查这个。
- **#73187 KV Offload promotion 语义重构**：lookup 变成纯查询，promotion 归入 commit_hits，且"全提交或全不提交"。这改变了多级缓存的行为契约，写自定义 tier 的开发者必须适配 `claim_hits`。
- **#68464 Mamba2 per-slice 量化**：`in_proj` 不再是一个整体量化层，而是按 slice 分组、按格式融合。影响所有 Mamba2/Nemotron-H 系列模型的量化路径。
- **#66237 多模态输入安全校验**：Python 和 Rust 两个前端都拒绝 `kwargs_data`/`mm_metadata` 里的保留字段 `self`，Qwen2-VL 系列还会校验 grid 与 placeholder 一致性。这是安全加固，不是功能变更。

## 📋 逐条解读

### 1. [Bugfix][Core] Clip computed block ids by the DCP-scaled block size (#73972)
- **代码层面**：改 `vllm/v1/core/kv_cache_manager.py` 的 `get_block_ids_for_computed_tokens`。原来用 `group.block_size` 算 `cdiv(num_computed_tokens, ...)`，现在改成用 `manager.block_size`（来自 `self.coordinator.single_type_managers`），并新增 `test_block_ids_for_computed_tokens_use_dcp_block_size` 测试。
- **新手概念课堂**：把 KV 缓存想成一排储物柜，每个柜子放 `block_size` 个 token。开 DCP 后相当于"4 个人合用一个柜子"，柜子容量变成 `block_size × 4`。算"62 个 token 要几个柜子"时，如果还用 16 而不是 64 去除，就会要 4 个柜子而不是 1 个——多出来的柜子是对端根本没有的。
- **对你有什么影响**：开启 DCP 并使用 KV connector（如 NIXL）时，之前可能因为多传了 lookahead block 导致传输失败或读到无效数据，现在修复。

### 2. [Bugfix][FT] Release stale NCCL communicators after scale-down (#68132)
- **代码层面**：主要改 `vllm/distributed/eplb/eplb_communicator.py`（截断部分）及新增测试 `test_nixl_disconnect_releases_peer_metadata_after_reshuffle` 和 `test_pynccl.py` 相关。核心是 `disconnect_ranks` 释放已下线 rank 的 NIXL remote agent 元数据。
- **新手概念课堂**：NCCL/NIXL 通信器像"群聊"，每个成员保存着其他成员的地址簿。有人退群（scale-down）后，如果地址簿不清，下次 reshuffle 时旧地址会指向已不存在的成员，导致通信挂起或报错。`disconnect_ranks` 就是"删除已退群成员的通讯录条目"。
- **对你有什么影响**：使用弹性扩缩容（fault tolerance）或 EPLB 专家负载均衡时，缩容后不会再因为残留通信器而卡死。

### 3. [Perf][MoE] Skip nonlocal Nemotron Shortcut expert projections (#73933)
- **代码层面**：改 `vllm/models/nemotron_shortcut/nvidia/moe/kernels.py` 的 `_expert_mm`。把原来在 `tl.load` mask 里的 `valid` 条件改成函数开头的 early return：`if (expert < BEGIN) | (expert >= END): return`。新增测试 `test_triton_experts_sum_only_local_routes`。
- **新手概念课堂**：MoE 里每个 token 只路由到 8 个专家中的 2 个，EP=8 时每张卡只持有 1 个专家。所以 7/8 的 assignment 指向"别人家的专家"。用 mask 是"照常跑完整个矩阵乘，只是结果填 0"；用 early return 是"看一眼门牌号不对，直接掉头走"。后者省下大量无用的矩阵乘。
- **对你有什么影响**：Nemotron Shortcut 在专家并行下推理更快，吞吐提升，输出不变。

### 4. [Bugfix][PCP][Spec Decode] Keep DSpark draft logits replicated and reset dummy block tables under PCP (#72644)
- **代码层面**：改 `vllm/v1/worker/gpu/spec_decode/dspark/speculator.py`、`draft_logits.py` 等（diff 截断），新增 `test_dspark_draft_logits_stay_replicated_under_pcp`。关键断言：`(speculator.draft_logits.row_mapping is not None) == (pcp_size == 1)`。
- **新手概念课堂**：PCP（prefill context parallel）下，draft 模型的 logits 需要"复制"到每个 rank，而不是像 TP 那样切分。如果错误地切分（`row_mapping` 非空表示按行映射），每个 rank 只有部分词表的 logits，采样结果就会错。dummy block table 指占位用的块表，PCP 下必须重置。
- **对你有什么影响**：使用 DSpark 投机解码 + PCP 长上下文时，draft 采样结果正确，不再出现乱码或采样偏差。

### 5. [Bugfix][NIXL] Stop clearing finished_sending for replicated-PCP producer ranks (#59325)
- **代码层面**：改 `vllm/distributed/kv_transfer/kv_connector/v1/nixl/` 相关 worker，新增 `make_nixl_pcp_producer` 测试辅助和 `test_replicated_pcp_producer_send_aggregation_completes`。
- **新手概念课堂**：PCP=2 的 producer 里，rank 0 和 rank 1 都持有同一份 KV（replicated）。consumer 只通知 rank 0 "我读完了"，rank 1 只能靠"合成完成"来参与 world_size=2 的聚合。如果 rank 1 提前把 `finished_sending` 清掉，聚合永远凑不齐，请求就卡在"发送中"状态不释放。
- **对你有什么影响**：PCP + NIXL 的 PD 分离部署下，请求完成后能正常释放，不再泄漏。

### 6. [Bugfix][AuxOutput][R3] Size the default routed-experts store for local CPU offload tiers (#71296)
- **代码层面**：改 `docs/training/rollout_artifacts/routed_experts.md` 和 `vllm/distributed/aux_output_connector/store.py`（截断），新增大量 `test_store.py` 测试。默认 `max_bytes` 现在会把本地 CPU offload tier 能容纳的 token 也算进去。
- **新手概念课堂**：routed-experts store 是给训练用的"路由专家记录本"，默认大小按 GPU KV 缓存 token 数算。但如果你开了 CPU offload（KV 块可以换出到 CPU 再换回），CPU 层能装更多块，记录本也得跟着变大，否则换回来的块没地方记，会触发昂贵的 arena 扩容（复制整个 arena）。
- **对你有什么影响**：开启本地 CPU offload 后，训练 rollout 的 routed-experts 记录不再频繁扩容，减少延迟尖峰。

### 7. [Build] Override nvidia-cublas to 13.8.2.12 in CUDA 13 Docker images (#73986)
- **代码层面**：改 `docker/Dockerfile` 新增 `ARG CUBLAS_VERSION=13.8.2.12`，在 `/etc/uv-overrides.txt` 里对 CUDA 13+ 追加 `nvidia-cublas==13.8.2.12`；改 `docker/versions.json`、`.pre-commit-config.yaml`、`requirements/test/kv_connectors_cuda.txt`。
- **新手概念课堂**：cuBLAS 是 NVIDIA 的矩阵乘库。bug 6854729 会让 Blackwell 上 `beta != 0` 的 GEMM（即 `C = alpha*A*B + beta*C`）在并发负载下返回错误结果。torch 依赖的旧版 cuBLAS 有这个问题，所以 Docker 镜像强制覆盖成修复版。`uv-overrides.txt` 是 uv 包管理器的"强制版本"机制。
- **对你有什么影响**：用官方 CUDA 13 Docker 镜像在 Blackwell 上跑推理，不会再遇到偶发数值错误。

### 8. [Recipe] DeepSeek-V4.1-Flash: add the 1214 checkpoint as an opt-in variant (#74276)
- **代码层面**：改 `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml`，新增 `fp8_1214` variant（`model_id: deepseek-ai/DeepSeek-V4.1-Flash-1214`），并在 4 个 preset 的 `variants` 列表里加上它。
- **新手概念课堂**：Recipe 是 vLLM 的"模型部署菜谱"，包含模型 ID、精度、显存要求、硬件 preset。新 checkpoint 用"opt-in variant"方式加入，而不是直接改 `default`，因为 vllm-ascend 的 950DT 配置还 pin 着旧的 `--served-model-name ...-1017`，直接滚动会破坏兼容。
- **对你有什么影响**：想试 DeepSeek-V4.1-Flash 的最新权重（更强的 agentic/coding 能力），现在可以在 recipe 里选 `fp8_1214`；默认行为不变，不影响现有部署。

### 9. [Rust Frontend] Allow disabling the multimodal processor cache without SHM (#73885)
- **代码层面**：改 `rust/src/cmd/src/cli.rs` 的 `validate_mm_processor_cache`：`mm_processor_cache_gb == 0.0` 时不再要求 `--mm-processor-cache-type shm`；同时拒绝 `inf`/`NaN`（`is_finite()` 检查）。新增测试 `serve_args_reject_infinite_mm_shm_cache`。
- **新手概念课堂**：`--mm-processor-cache-gb 0` 表示"关掉多模态处理器缓存"，本来不需要 SHM（共享内存）后端。之前的校验逻辑是"只要不等于默认值就必须配 shm"，把 0 也误伤了。现在 0 是特例放行。`inf` 是非有限数，会让缓存大小计算溢出，必须拒绝。
- **对你有什么影响**：不想用多模态缓存时，直接 `--mm-processor-cache-gb 0` 即可，不用再配 `--mm-processor-cache-type shm`。

### 10. [Bugfix][Rust Frontend] Stop auto-selecting nemotron_v3 for any model ID containing "nano" (#73696)
- **代码层面**：改 `rust/src/chat/src/parser/reasoning/mod.rs`，删掉 `.auto_by_model_id("nano", names::NEMOTRON_V3)` 这一行，只保留 `"nemotron"` 匹配。新增测试 `factory_routes_nemotron_v3_only_for_nemotron_models`。
- **新手概念课堂**：reasoning parser 的自动选择靠模型 ID 子串匹配。"nano" 太宽泛，`nanonets/Nanonets-OCR-s` 这种 OCR 模型也会被误判成 Nemotron V3，然后因为解析器构造失败导致启动报错。改成只匹配 "nemotron" 后，所有 `NVIDIA-Nemotron-3-Nano-*` 仍能命中（因为 ID 里都有 nemotron）。
- **对你有什么影响**：模型 ID 里含 nano 但不是 Nemotron 的模型（如 Nanonets OCR）现在能正常启动，不再被误选解析器。

### 11. [Perf][Kernel] Vectorize BF16/FP16 load_state4/store_state4 to 64-bit uint2 in GDN decode (#72290)
- **代码层面**：改 `csrc/gdn/fused_gdn_decode_kernel.cu`。`load_state4<__nv_bfloat16>` 和 `<__half>` 从两次 32-bit 加载（`__nv_bfloat162` × 2）改成一次 64-bit `uint2` 加载再拆；`store_state4` 对称地合并成一次 `uint2` 存储。shared_state 加 `alignas(16)`。
- **新手概念课堂**：GPU 内存访问有"合并访问"（coalescing）概念——一次读 64 位比读两次 32 位少一半指令、少一半内存事务。`uint2` 是 CUDA 里 64 位（2×32 位）向量类型。`alignas(16)` 保证 shared memory 数组按 16 字节对齐，避免非对齐访问降速。
- **对你有什么影响**：GDN（Gated DeltaNet）decode 阶段 kernel 更快，长序列 decode 延迟略降，数值完全一致。

### 12. [Tests][KV Offload] Add cross-TP isolation and eviction/restart promotion tests for FS and obj tiers (#74190)
- **代码层面**：主要改 `tests/v1/kv_offload/tiering/conftest.py`，新增 `make_gqa_offloading_spec` 等辅助函数，以及大量 FS/obj tier 的隔离和提升测试（diff 截断 761 行）。
- **新手概念课堂**：跨 TP 隔离指 TP=2 时，rank 0 和 rank 1 的 KV 块在二级存储里不能互相覆盖（因为各自持有不同的 head 分片）。eviction/restart promotion 指块被驱逐后再被请求、或引擎重启后块从二级存储被"提升"回 CPU 层。这些是分层缓存的边界场景，之前测试覆盖不足。
- **对你有什么影响**：普通用户无感知，但如果你用 FS/对象存储做 KV offload，这些测试保证了正确性，减少线上数据错乱的 risk。

### 13. [Security] Validate decoded scale-out multimodal features (#66237)
- **代码层面**：改 `rust/src/server/src/mm_wire.rs` 的 `decode_kwargs` 拒绝保留键 `self`；改 `rust/src/server/src/grpc/media.rs` 和 Python 侧校验逻辑；更新 `docs/serving/online_serving/renderer.md`。新增 `protobuf_features_reject_reserved_model_argument` 测试。
- **新手概念课堂**：多模态输入里 `kwargs_data` 是"预处理后的特征包"，`self` 是 Python 方法里的保留参数名，如果客户端传入 `self` 键，反序列化时可能覆盖对象内部状态（类似原型污染）。校验在反序列化入口就拒绝，防止攻击。另外 Qwen2-VL 的 image grid 必须恰好描述 1 帧，否则拒绝。
- **对你有什么影响**：恶意或格式错误的 `mm_metadata`/`kwargs_data` 现在返回 HTTP 400 而不是静默出错或崩溃。正常客户端不受影响。

### 14. [Model] Mamba2: per-slice in_proj quantization, one fused linear per format (#68464)
- **代码层面**：改 `vllm/models/mamba2/` 相关（截断），新增 `MAMBA2_IN_PROJ_SLICES`、`in_proj_groups` 概念；测试 `test_ssu_dispatch.py` 加 `mixer.in_proj_groups = [mod.MAMBA2_IN_PROJ_SLICES]`，`test_nemotron_h_quantization.py` 改用真实 `Fp8Config()` 替代 Mock。
- **新手概念课堂**：Mamba2 的 `in_proj` 输出被切成 gate / conv / dt 等多个 slice，各自用途不同。per-slice 量化允许给每个 slice 单独配量化格式（比如 dt 用高精度、gate 用 fp8），然后按格式把同格式的 slice 融合成一个线性层，避免多次 GEMM launch。`in_proj_groups` 就是"哪些 slice 归一组"。
- **对你有什么影响**：Mamba2 / Nemotron-H 系列模型在量化部署时精度更好（敏感 slice 不被误量化），同时保持性能。

### 15. [Bugfix][Frontend] Hold back one output token when offline generation truncates prompts (#72320)
- **代码层面**：改 `vllm/entrypoints/llm.py`（截断）的截断逻辑，新增 `test_truncation_leaves_room_for_output`：`max_model_len` 下截断后 `prompt_token_ids` 长度应为 `max_model_len - 1`，留 1 个 token 给输出。
- **新手概念课堂**：`max_model_len` 是"prompt + output 总长度上限"。如果 prompt 截断到正好 `max_model_len`，就没有空间生成任何 token，`max_tokens=1` 也会失败。正确做法是截断到 `max_model_len - 1`（至少留 1 个输出位）。`truncate_prompt_tokens=-1` 和 `truncation=True` 两种写法都要处理。
- **对你有什么影响**：离线 `LLM.generate` 传入超长 prompt 并开启截断时，不再报"prompt 太长无法生成"，而是正常输出 1 个 token。

### 16. [KV Offload] Move promotion into commit_hits and make lookup discovery-only (#73187)
- **代码层面**：改 `vllm/v1/kv_offload/tiering/` 下 manager 和 p2p 逻辑（截断 1391 行），更新 `docs/features/kv_offloading_usage.md`。lookup 不再触发 promotion，`commit_hits` 负责认领和提升；"全提交或全不提交"。
- **新手概念课堂**：把"查缓存"和"用缓存"分开。lookup 像"查图书馆目录"（只告诉你有这本书，不搬书）；commit_hits 像"办借阅手续"（真把书从书库搬到阅览室）。如果查目录就搬书，被调度器跳过的请求会白白搬一大堆书、占满阅览室。P2P 场景下，peer 的 lookup 也通过同一个 claim 来 pin 块。
- **对你有什么影响**：多级 KV 缓存（FS + P2P 等）下，被 preempt 或跳过的请求不再浪费 CPU 内存和 IO；行为更可预测。

### 17. [Bugfix][Multimodal] Size multimodal profiling from the processor's effective kwargs (#67111)
- **代码层面**：改 `vllm/multimodal/` 的 profiling/budget 计算（截断 2902 行），新增 `tests/models/multimodal/processing/test_muse_glimmer.py`，改 `test_qwen2_5_vl.py` 的 `limit_mm_per_prompt` 为 `{"image": 0, "video": {"count": 1, "num_frames": 2}}`。
- **新手概念课堂**：多模态 profiling 是"启动时估算每个多模态输入占多少 token/显存"，用来决定 `max_num_batched_tokens` 等。如果用户传了 `mm_processor_kwargs={"max_image_tokens": 8192}` 或 scoped 形式 `{"images_kwargs": {"max_image_tokens": 8192}}`，profiling 必须用"生效后的 kwargs"来算，否则估算偏小，运行时 OOM。`limit_mm_per_prompt` 现在支持嵌套 dict 指定 `num_frames`。
- **对你有什么影响**：自定义 `mm_processor_kwargs`（扁平或 scoped 写法）时，多模态 profiling 更准确，减少启动后 OOM 或预算不足。

### 18. [Bugfix][Benchmark] Pace bench serve probes from each probe's start (#74170)
- **代码层面**：改 `vllm/benchmarks/serve.py`（截断）的 probe 调度逻辑，新增 `tests/benchmarks/test_serve_probes.py` 用 stub OpenAI server 验证。
- **新手概念课堂**：`vllm bench serve --probe-request-rate R` 会以每秒 R 次的频率发"探测请求"测延迟。旧逻辑是"上一个 probe 结束后等 1/R 秒再发下一个"，如果 probe 本身很慢（比如 2 秒），实际采样率就远低于 R。新逻辑是"每个 probe 从自己开始时间算，间隔 1/R"，慢 probe 不会被"少采样"。
- **对你有什么影响**：用 `vllm bench serve` 做压测时，probe 采样频率更准确，延迟分位数（p99 等）统计更可信。

### 19. [Bugfix][Rust Frontend] Answer in-flight `/health_generate` requests before exiting on engine death (#73778)
- **代码层面**：改 `rust/src/server/src/lib.rs`，新增 `UNHEALTHY_MIN_DRAIN_TIMEOUT = 2s`，在 `serve` 的 shutdown 分支里 `if !*health.borrow() { shutdown_timeout = shutdown_timeout.max(2s); }`。新增 `engine_death_answers_in_flight_requests_before_exit` 测试。
- **新手概念课堂**："优雅关闭"（graceful shutdown）是"不再接新请求，但把已经在处理的请求做完再退"。引擎突然死亡属于"故障关闭"，此时在飞请求已经注定失败，但客户端应该收到 HTTP 503 而不是 TCP reset。`--shutdown-timeout 0` 本意是立刻退，但会掐断响应发送，所以故障场景下强制至少 drain 2 秒。
- **对你有什么影响**：引擎崩溃时，正在轮询 `/health_generate` 的客户端能收到明确的错误响应，而不是连接被重置；负载均衡器能正确摘除节点。

### 20. [Refactor][Weight Transfer] Use torch.accelerator.current_stream directly (#73834)
- **代码层面**：改 `vllm/distributed/weight_transfer/` 相关（截断）和测试 `test_weight_transfer.py`、`test_weight_transfer_m2n.py`，把 `torch.cuda.current_stream()` / `torch.cuda.is_available()` 替换为 `torch.accelerator.current_stream()` / `torch.accelerator.is_available()`。
- **新手概念课堂**：`torch.accelerator` 是 PyTorch 2.x 引入的"设备无关"API，CUDA、ROCm、XPU 统一入口。之前写 `torch.cuda.*` 的代码在 AMD/Intel GPU 上会失效。统一到 `torch.accelerator` 后，同一份权重传输代码可以跑在多种加速器上。
- **对你有什么影响**：权重传输（用于 RL 训练、权重热更新）在非 CUDA 平台（如 ROCm）上也能工作；CUDA 上行为不变。

## sglang
## 💡 今日关键词（放在最前面！）

- **关键词：CUDA Graph 复用与重放（Breakable CUDA Graph / BCG）**
  - 一句话解释：把模型前向的固定部分"录下来"，下次直接播放录像，省掉重复调度开销。
  - 为什么社区在关注：今天有 5 个以上 commit（#57594、#57637、#57570、#49469、#57665）都在围绕"重放/共享/缓存"做文章，说明 Diffusion 图像生成正在从"能跑"走向"抠每一毫秒"。
  - 对新手意味着什么：如果你在学推理优化，`torch.cuda.graph` 和"图捕获 vs eager 回退"是必学技能，这是当前最高性价比的加速手段之一。

- **关键词：量化（FP8 / MXFP4 / MXFP8 / W8A16）**
  - 一句话解释：把模型权重和激活从 16 位压到 8 位甚至 4 位，用更少的显存跑更快的矩阵乘。
  - 为什么社区在关注：Commit 3、8、11、14、15、19 都在做量化路径优化或配置调优，量化已经是推理框架的"基本功"。
  - 对新手意味着什么：想进大模型推理团队，理解 `float8_e4m3fn`、block-wise scale、W8A16 这些概念几乎是敲门砖。

- **关键词：分层缓存（HiCache）的异步化与一致性**
  - 一句话解释：把 KV Cache 从显存备份到 CPU/存储，用队列和批处理避免阻塞主请求路径。
  - 为什么社区在关注：Commit 4 和 12 都在修 HiCache 的并发/状态机问题，说明长上下文服务正在成为生产级刚需。
  - 对新手意味着什么：状态机、异步队列、幂等处理这些"后端工程"能力，在推理框架里比算法更吃香。

- **关键词：AMD ROCm / 异构 GPU 适配**
  - 一句话解释：让同一份代码在 NVIDIA 和 AMD（HIP/ROCm）上都能高效运行。
  - 为什么社区在关注：Commit 13、14、15、20 全是 AMD 相关，社区明显在给 AMD 补性能短板。
  - 对新手意味着什么：如果你会写 Triton/FlyDSL kernel 又懂 AMD 架构，市场上非常稀缺。

- **关键词：MoE（混合专家）路由与专家放置**
  - 一句话解释：每个 token 只激活少量专家，用稀疏性换速度；"专家放置"决定哪个专家放哪块 GPU。
  - 为什么社区在关注：Commit 8、11、15、19 都在做 MoE 的 autotune、MegaMoE 适配、专家负载均衡。
  - 对新手意味着什么：MoE 是当前大模型的主流架构，理解 `top_k`、`routing`、`all-to-all` 通信是核心。

---

## 🧪 重要知识点 & 动手实验

- **知识点 1：Triton 的 `constexpr` 与 `next_power_of_2`（来自 Commit 6）**
  - **是什么**：Triton kernel 里有些参数必须在编译期确定（`tl.constexpr`），`next_power_of_2` 是常用的"把块大小对齐到 2 的幂"的工具。如果被重复包装，会导致编译失败或参数类型错误。
  - **为什么重要**：写 Triton kernel 时，`BLOCK_SIZE` 这类参数几乎都要求是 constexpr。不懂这一点，你会遇到一堆 `ValueError: Triton requires constexpr` 或编译缓存不命中的坑。
  - **动手试试**：
    ```python
    import triton
    import triton.language as tl

    # 错误示范：被包装两次
    bad = triton.constexpr_function(triton.next_power_of_2)
    # 正确：直接用
    good = triton.next_power_of_2

    print("next_power_of_2(100) =", good(100))       # 128
    print("next_power_of_2(1024) =", good(1024))     # 1024
    print("type of bad:", type(bad))
    ```
  - **预期结果**：你会看到 `128` 和 `1024`，并观察到 `bad` 是一个被包装过的函数对象（`constexpr_function`），把它再传给 `constexpr_function` 会出问题。

- **知识点 2：HiCache 的"传输在途"判断（来自 Commit 4 & 12）**
  - **是什么**：分层缓存里有多个异步队列（write-through、load-back、prefetch、backup），"是否空闲"必须同时检查所有队列；同时还要防止"被新请求覆盖的旧操作"继续执行。
  - **为什么重要**：如果只检查部分队列，会出现"以为空闲了，实际后台还在写"的数据竞争 bug；如果不管"过期操作"，会导致旧数据覆盖新数据。
  - **动手试试**：写一个最小状态机模拟"过期操作"问题：
    ```python
    import queue

    class Op:
        def __init__(self, op_id, gen):
            self.op_id = op_id
            self.gen = gen

    q = queue.Queue()
    ongoing = {}  # request_id -> 当前有效 op

    # 旧请求入队
    old = Op("r1", gen=1)
    q.put(old)
    ongoing["r1"] = old

    # 新请求覆盖同一个 request_id
    new = Op("r1", gen=2)
    q.put(new)
    ongoing["r1"] = new

    # 消费队列时，检查 op 是否仍是"当前有效"的
    while not q.empty():
        op = q.get()
        if ongoing.get(op.op_id) is not op:
            print(f"跳过过期操作 gen={op.gen}")
            continue
        print(f"执行操作 gen={op.gen}")
    ```
  - **预期结果**：你会看到 `跳过过期操作 gen=1` 和 `执行操作 gen=2`。这正是 Commit 12 里 `info.operation is not operation` 那行判断的本质。

- **知识点 3：FP8 小 M 路径的"资格判断"（来自 Commit 3）**
  - **是什么**：当 batch 很小（M ≤ 16）时，用 W8A16 kernel 比常规 W8A8 更快。但必须严格检查：权重 dtype、形状是否在白名单、是否对齐、是否在确定性模式。
  - **为什么重要**：一个 `if` 判断写错，就可能在某个形状上跑出错误结果或性能退化。这类"资格判断"是量化推理里最容易出 bug 的地方。
  - **动手试试**：
    ```python
    import torch

    def fp8_small_m_eligible(n, k, dtype, contiguous, offset, sm):
        # 模拟 Commit 3 的资格判断
        if sm // 10 != 10:  # 只在 SM10x 上启用
            return False
        shapes = {(6144, 2048), (2048, 4096), (1024, 2048)}
        if (n, k) not in shapes:
            return False
        if dtype != torch.float8_e4m3fn:
            return False
        if not contiguous:
            return False
        if offset % 16 != 0:
            return False
        return True

    print(fp8_small_m_eligible(6144, 2048, torch.float8_e4m3fn, True, 0, 103))   # True
    print(fp8_small_m_eligible(6144, 2048, torch.float8_e4m3fn, True, 8, 103))   # False (offset 不对齐)
    print(fp8_small_m_eligible(6144, 2048, torch.bfloat16, True, 0, 103))        # False (dtype)
    print(fp8_small_m_eligible(6144, 2048, torch.float8_e4m3fn, True, 0, 100))   # True (SM100 也支持)
    ```
  - **预期结果**：输出 `True / False / False / True`。你会理解为什么真实代码里这些判断要写得如此啰嗦。

- **知识点 4：Ulysses 序列并行与交错通信（来自 Commit 7）**
  - **是什么**：Ulysses 是一种把长序列切到多卡上的并行方式，每张卡处理一部分 head，通过 `all_to_all` 交换数据。Commit 7 让"投影计算"和"通信"重叠，用 `async_op=True` 把通信藏进计算里。
  - **为什么重要**：分布式推理里"通信墙"是主要瓶颈。会用 `async_op` + `wait()` 做通信-计算重叠，是性能优化的核心技能。
  - **动手试试**（单机双进程模拟 all_to_all 的异步等待语义）：
    ```python
    import torch
    import torch.distributed as dist
    import os

    # 用 gloo 后端模拟（无需 GPU）
    def run(rank, world_size):
        os.environ["MASTER_ADDR"] = "localhost"
        os.environ["MASTER_PORT"] = "29501"
        dist.init_process_group("gloo", rank=rank, world_size=world_size)
        # 每张卡准备一份数据
        send = torch.full((4,), float(rank))
        recv = torch.empty((4,))
        # 异步 all_to_all_single
        work = dist.all_to_all_single(recv, send, async_op=True)
        # 这里可以插入"计算"——模拟重叠
        compute = send * 2
        work.wait()
        print(f"rank {rank} recv={recv.tolist()} compute={compute.tolist()}")
        dist.destroy_process_group()

    # 用 torchrun 启动两个进程
    # torchrun --nproc_per_node=2 your_script.py
    ```
  - **预期结果**：两个进程打印出对方发来的数据，且 `compute` 在 `wait()` 之前就完成了——这就是"通信-计算重叠"的直觉。真实 Commit 7 里 `pending.append((work, send))` 就是为了保证 send buffer 在 wait 前不被释放。

- **知识点 5：MoE 的 autotune 与"确定性种子"（来自 Commit 8）**
  - **是什么**：MoE 在不同 token 数下最优的 tile 尺寸不同，所以要做 autotune。但 autotune 时如果每个 TP rank 用不同的随机路由，会导致不同卡选到不同 tactic，引发死锁或结果不一致。
  - **为什么重要**：分布式系统里"所有 rank 必须做相同决策"是铁律。Commit 8 里 `torch.Generator(device=device).manual_seed(0)` 就是为此。
  - **动手试试**：
    ```python
    import torch

    def tune_decision(num_tokens, top_k, num_experts, seed=0):
        rng = torch.Generator().manual_seed(seed)
        # 模拟路由
        scores = torch.rand(num_tokens, num_experts, generator=rng)
        expert_ids = torch.topk(scores, top_k, dim=1).indices
        # 用路由结果决定"tactic"（这里用 hash 模拟）
        tactic = hash(tuple(expert_ids.flatten().tolist())) % 4
        return tactic

    # 模拟两个 TP rank
    t0 = tune_decision(128, 8, 64, seed=0)
    t1 = tune_decision(128, 8, 64, seed=0)
    print("rank0 tactic:", t0, "rank1 tactic:", t1, "一致:", t0 == t1)

    # 如果用了不同 seed
    t2 = tune_decision(128, 8, 64, seed=1)
    print("不同 seed 时:", t0, t2, "一致:", t0 == t2)
    ```
  - **预期结果**：相同 seed 时两个 rank 得到相同 tactic；不同 seed 时不一致——这就是为什么 autotune 必须固定种子。

---

## 🔥 重要更新

- **#40363 HiCache 写回异步化**：把 write-through 备份从"请求结束路径"移到后台队列批处理，直接降低尾延迟，是长上下文服务的关键优化。
- **#56626 HiCache 过期 prefetch 防护**：修了一个"被新请求覆盖的旧 prefetch 继续执行"的并发 bug，这类问题在生产环境极难复现，值得所有做异步缓存的人学习。
- **#55074 Amazon Ergo 的 MegaMoE 适配**：新增一个完整的 MoE 后端适配器（450 行新文件），说明 SGLang 正在积极对接各家自研 MoE 硬件方案。
- **#51418 LTX-2 视频帧数对齐**：修了"视频解码帧数和音频长度不匹配"的 bug，是典型的"数学约束没写进配置"问题，对做多模态生成的开发者很有警示意义。

---

## 📋 逐条解读

### 1. [Fix] openai: Align native Qwen4 tool-result media with prompt order (#55562)
- **代码层面**：改了 `serving_chat.py` 的 `_apply_jinja_template` 和 `base_processor.py`、`qwen_vl.py`。新增了一个 `normalize_chat_messages` 钩子方法，让多模态处理器可以在套模板前把消息顺序"归一化"成原生 prompt 顺序；Qwen4 的处理器实现了这个方法。
- **新手概念课堂**：就像你去餐厅点菜，服务员（模板）按菜单顺序上菜，但厨房（处理器）实际做菜顺序可能不同。这个 commit 让厨房先按正确顺序摆好盘子，再交给服务员，避免"图文对不上号"。
- **对你有什么影响**：用 Qwen4 多模态模型调 OpenAI 兼容接口时，工具调用返回的图片/视频不会再和文本错位。

### 2. [Perf] diffusion/sensenova: Replay both CFG branches for a single high-quality image (#57594)
- **代码层面**：改了 `generation_graph.py`。新增 `supports_generation_cache` 检查缓存布局，`attend` 方法支持 `out` 参数（`pass_output=True`），并处理"两个 CFG 分支前缀长度不同"的情况——用 `torch.cat` 分别算而不是 pad。
- **新手概念课堂**：CFG（Classifier-Free Guidance）就像同时问"画一只猫"和"不要画什么"两个问题，然后合成答案。以前两个问题要跑两遍，现在把两个问题打包进一次 CUDA Graph 重放，省一半时间。
- **对你有什么影响**：SenseNova 生成单张高质量图片时更快；文档里也提醒了"两个分支共享 batch 会改变浮点舍入"，所以不是完全 bit-exact。

### 3. [Perf] [NVIDIA] gemm: Reuse small-M W8A16 for Qwen3.6 block-FP8 projections on SM103 (#57971)
- **代码层面**：改了 `fused_a_gemm.py`。新增 `_SM103_FP8_SMALL_M_SHAPES` 白名单（6 个形状），在 `fp8_small_m_eligible` 里加了"配置命名空间是否已发布""是否 batch-invariant 模式""权重/激活地址对齐"等检查。
- **新手概念课堂**：小 batch（M≤16）时，常规 FP8 矩阵乘的 tile 太大浪费算力，改用 W8A16 小 kernel 更快。但必须确认"权重形状在白名单、地址对齐、不在确定性模式"才能用，否则结果可能错。
- **对你有什么影响**：在 B300（SM103）上跑 Qwen3.6-35B-A3B 的 decode 阶段会更快；如果你开了 `--enable-deterministic-inference` 或 batch-invariant 模式，会自动回退到安全路径。

### 4. [Perf] hicache: Queue and batch write-through backups off the request-finish path (#40363)
- **代码层面**：`scheduler.py` 里把"是否空闲"的判断统一成 `tc.transfers_in_flight()`；`hybrid_cache_controller.py` 的 `write()` 新增 `node_ids` 参数和 `flush=False` 延迟提交；`page_interleave.py` 调整了 `need_size==0` 的早返回顺序。
- **新手概念课堂**：以前请求一结束就立刻把 KV 备份到 CPU，像"客人一走就马上洗碗"，阻塞下一位客人。现在改成"把碗放进洗碗机队列，攒一批再洗"，请求路径不再被备份拖慢。
- **对你有什么影响**：长上下文、高并发场景下 P99 延迟下降；`is_fully_idle` 的判断更统一，减少"以为空闲其实还在写"的竞态。

### 5. [Fix] diffusion/ltx2: Round num_frames to 8k+1 so the audio matches the decoded video (#51418)
- **代码层面**：`ltx_2.py` 新增 `adjust_num_frames`（把帧数向下取整到 `8k+1`）和 `get_audio_latent_length`（保证至少 1 帧音频 latent），`prepare_audio_latent_shape` 改用新方法。
- **新手概念课堂**：视频 VAE 只能解码 `(latent-1)*8+1` 帧，但音频长度是按 `num_frames/fps` 算的。比如 128 帧视频实际只解码 121 帧，音频却按 128 帧算，导致"音画不同步"。这个 commit 把输入帧数先对齐，让音画一致。
- **对你有什么影响**：用 LTX-2 生成视频时，音画同步问题修复；如果传入的帧数不合法，会看到一条 warning 日志告诉你被调整到多少。

### 6. [Fix] triton: Add constexpr wrapping for next_power_of_2 and avoid double wrapping (#52061)
- **代码层面**：多个 gluon MoE 文件里把 `triton.constexpr_function(triton.next_power_of_2)` 改回 `triton.next_power_of_2`；`softmax_triton.py` 改用 `sglang.srt.utils.triton_utils.next_power_of_2`。
- **新手概念课堂**：`constexpr_function` 是"编译期函数"的包装器，包两次会出问题。就像给一个已经贴了"易碎品"标签的箱子再贴一次标签，快递员会困惑。
- **对你有什么影响**：AMD gfx950 上的 MoE kernel 和 softmax kernel 编译不再报错；如果你自己写 Triton kernel，注意别重复包装。

### 7. [Perf] diffusion: Overlap Qwen-Image 2.1 projections with two-rank Ulysses exchanges on SM120 (#57555)
- **代码层面**：`attention/layer.py` 新增 `forward_ulysses_kv_prefix`，用 `all_to_all_single(async_op=True)` 异步交换 Q/K/V，同时把 prefix K/V 拷贝到目标位置，最后 `work.wait()` 再算 attention。`qwen_image21.py` 里接入这个路径。
- **新手概念课堂**：Ulysses 并行把序列切到两张卡上，每张卡算一部分 head，然后交换。以前是"算完再交换"，现在是"一边算一边交换"，就像"一边炒菜一边让助手去拿调料"，省时间。
- **对你有什么影响**：Qwen-Image 2.1 在 SM120（如 RTX 50 系）上多卡生成图片更快。

### 8. [Perf] [NVIDIA] kimi-k3: Autotune the routed MoE at the PD-prefill token ceiling (#56011)
- **代码层面**：`flashinfer_trtllm.py` 新增 `_situ_routed_moe_kwargs`（统一 runtime 和 autotune 的参数）、`_dummy_situ_routed_inputs`（用固定种子生成假路由）、`select_trtllm_routed_body` 改用 `uses_trtllm_situ_routed()` 判断。
- **新手概念课堂**：autotune 就像"试穿衣服找最合身的"，但试穿时必须保证所有试衣间（TP rank）拿到的"身材数据"一样，否则选出来的尺码不一致。固定种子就是"统一身材数据"。
- **对你有什么影响**：Kimi-K3 在 PD 分离部署的 prefill 阶段，MoE 会选到更优的 kernel 配置；多卡部署更稳定。

### 9. [Perf] diffusion: Share the MOSS-Image FFN across CFG branches (#57665)
- **代码层面**：`moss_image.py` 把 `forward` 拆成 `_attention_block` 和 `_ffn`，新增 `uncond` 参数：两个 CFG 分支的 attention 分别算（因为 RoPE 和 token 数不同），但 FFN 把两分支 token 拼在一起算一次 GEMM。
- **新手概念课堂**：FFN 是"逐 token 独立计算"的，两分支可以拼 batch；attention 需要知道每个 token 的位置（RoPE）和长度，所以不能拼。就像"两个学生做同一套数学题可以一起批改，但写作文必须分开看"。
- **对你有什么影响**：MOSS-Image 单图 `quality=lossless` 时更快；文档提醒"大 GEMM 会改变浮点舍入"，要 bit-exact 请用 `quality=exact`。

### 10. [Fix] diffusion: Index the caller's modulation tensors in select01 and drop the zero scale-shift fast path (#56285)
- **代码层面**：`scale_shift_triton.py` 删掉了"scale/shift 全零就 copy"的 fast path（因为它会触发同步 `.any().to("cpu")`）；新增 `USE_INT64_OFFSETS` constexpr 处理超大张量偏移；`select01` kernel 不再对输入做 `.contiguous()`（避免多余拷贝）。
- **新手概念课堂**：`.any().to("cpu")` 是"把 GPU 数据拷回 CPU 判断"，会强制同步，破坏流水线。就像"每做一步都要打电话问老板"，效率极低。
- **对你有什么影响**：大分辨率 diffusion 生成时（如 `[2, 432000, 5120]`）不再因 int32 溢出出错；去掉了隐式同步，性能更稳。

### 11. [Feat] model: Add DeepGEMM MegaMoE adapter for Amazon Ergo (#55074)
- **代码层面**：新增 `ergo_mega_moe.py`（450 行），`ergo.py` 里加了一堆校验：必须 SM100、必须 mxfp4/mxfp8、必须 bfloat16、必须 `deep_gemm` runner、不支持 attention DP、不支持 w4a4。
- **新手概念课堂**：MegaMoE 是一种"把 MoE 的所有通信和计算融合进一个大 kernel"的技术。适配新模型就像"给新车装专用充电桩"，接口、电压、协议都得对上。
- **对你有什么影响**：用 Amazon Ergo 模型时可以用 `--moe-a2a-backend megamoe`；配置不对会立刻报清晰的错误，而不是运行时崩溃。

### 12. [Fix] hicache: Guard stale superseded prefetch operations in hit-alloc drain (#56626)
- **代码层面**：`unified_radix_cache.py` 里 `_try_alloc_storage_hit` 和 `_drain_and_alloc_storage_hit` 都加了 `info.operation is not operation` 判断，跳过"已被新请求覆盖的旧 prefetch"。新增了 235 行单元测试。
- **新手概念课堂**：就像你点了外卖，中途又改单，旧订单还在厨房排队。如果不检查"这单还是不是当前订单"，厨师会把旧菜做出来。这个 commit 就是加了这个检查。
- **对你有什么影响**：HiCache 在高并发、频繁重试场景下不再出现"旧 prefetch 覆盖新数据"的诡异 bug；有单元测试保护，回归风险低。

### 13. [Perf] [AMD] muse-spark: Faster dense GEMMs and less per-layer overhead in the decode / verify step (#52816)
- **代码层面**：`muse_verify_balanced.py` 新增 `_forward_plan` 缓存（按 `data_ptr`、`_version`、`numel` 等做 key，避免重复规划）；`swa_verify_flydsl` 支持 `swa_interior` 参数和 `waves_per_eu=2`。
- **新手概念课堂**：`verify_plan` 每次都重新规划"怎么切分任务"很浪费，缓存起来复用。就像"每天上班路线一样，不用每天重新导航"。
- **对你有什么影响**：AMD GPU 上 muse-spark 模型的 decode/verify 阶段更快；`SGLANG_ROCM_MUSE_VERIFY_SWA_INTERIOR` 环境变量可调 SWA 内核参数。

### 14. [Perf] [AMD] muse-spark: Faster prefill-width QKV/O, pooler/unpooler and BF16 expert GEMMs (#52812)
- **代码层面**：`fp8_prefill_gemm.py` 新增 `PRESHUFFLE_CONFIGS`（4 个形状的 tile 配置）和 `preshuffle_weight`（把权重转成 aiter 的 preshuffle 布局）、`_preshuffle_gemm`（延迟加载 FlyDSL kernel）。
- **新手概念课堂**：preshuffle 是"提前把权重按 GPU 喜欢的顺序排好"，就像"把书架按你拿书顺序摆好"，之后每次拿都快。代价是权重加载时要多一步转换。
- **对你有什么影响**：AMD 上 prefill 阶段 QKV/O 投影更快；如果权重形状不在配置表里，自动回退到原 CK kernel，不影响正确性。

### 15. [Perf] [AMD] muse-spark: Expert placement for the gfx950 MXFP4 experts (#52811)
- **代码层面**：`mxfp4_compact_a4_moe.py` 的 `_scatter_body` 新增 `LOAD` 参数（int32，按全局专家累加本次调用的 block 数），`compact_a4_experts` 新增 `load` 参数透传。
- **新手概念课堂**：MoE 里每个专家要处理多少 token 是动态的，"专家放置"就是根据负载决定把专家放哪。`LOAD` 数组就是"负载账本"，每次调用往上记账。
- **对你有什么影响**：AMD gfx950 上 MXFP4 MoE 的专家负载更均衡；这是后续做动态专家迁移的基础设施。

### 16. [Perf] SANA-Video: Compact Masked Cross Attention tokens with Dual Width BCG capture (#49469)
- **代码层面**：`sana_video.py` 定义 `SANA_VIDEO_COMPACT_PROMPT_LENGTH = 64` 和 `DEFAULT = 300`；`model_padders/sana_video.py` 新增 `_resize_sana_video_prompt_kwargs`，支持 64 和 300 两种宽度，BCG 捕获时按需 resize。
- **新手概念课堂**：SANA-Video 默认把 prompt pad 到 300 token，但实际 prompt 可能很短。现在支持 64 和 300 两种"桶"，短 prompt 用 64 桶，cross-attention 少算很多。就像"小包裹不用大箱子"。
- **对你有什么影响**：SANA-Video 用短 prompt 生成视频时更快；CUDA Graph 捕获的签名更少，启动更快。

### 17. [Perf] diffusion: Reuse Qwen-Image 2.1 prefix K/V across cached graph steps (#57570)
- **代码层面**：`model_padders/qwen_image21.py` 用 `torch.inference_mode(False)` 创建 prefix_kv（保证有 version counter），`prefix_pad` 放到 CPU；`runner.py` 新增 `readonly` 字段记录"静态 buffer -> 源张量弱引用/version/地址"，replay 时判断"源没变就不拷贝"。
- **新手概念课堂**：prefix K/V 在 prefill 后就不变了，但以前每次 graph replay 都要拷贝一遍。现在用"弱引用 + version counter"检测"源没变就跳过拷贝"，就像"文件没改就不用重新复制"。
- **对你有什么影响**：Qwen-Image 2.1 多步生成时，每步的 prefix K/V 拷贝开销被省掉；`inference_mode(False)` 的写法值得学习（inference mode 下张量没有 version counter）。

### 18. [Perf] diffusion/sensenova: Replay text prefill for single-image generation (#57637)
- **代码层面**：`generation_graph.py` 新增 `_Prefix` 模块（把 text prefill 包成可捕获的模块），`GenerationGraph` 新增 `self.prefix` 子图，`supports_prefix` 检查模型是否支持（无 sliding layer、RoPE 是 default 类型）。
- **新手概念课堂**：text prefill 是"把 prompt 编码成 KV"的过程，以前每次请求都跑一遍。现在把常见长度的 prefill 也录成 CUDA Graph，下次直接重放。就像"常见问题提前录好答案"。
- **对你有什么影响**：SenseNova 单图 `lossless` 请求的 text prefill 更快；可以通过 `--bcg-extra-warmup-sampling-params` 预热更多 prompt 长度，但每个长度都要占显存和启动时间。

### 19. [Perf] [NVIDIA] moe: Add H20-3e Triton 3.8.0 MoE configs for Qwen4-35B-A3B (FP8 TP1/2/4, BF16 TP2/4) (#56981)
- **代码层面**：新增多个 JSON 配置文件（如 `E=256,N=128,device_name=NVIDIA_H20-3e,dtype=fp8_w8a8,block_shape=[128, 128].json`），每个文件里按 token 数（1、2、4、8、16...）列出最优的 `BLOCK_SIZE_M/N/K`、`GROUP_SIZE_M`、`num_warps`、`num_stages`、`USE_TMA`。
- **新手概念课堂**：这是"调参结果存档"。不同 token 数下最优的 tile 尺寸不同，把这些实测结果存成 JSON，运行时按 token 数查表，不用现场 autotune。就像"菜谱：几成熟用几分钟"。
- **对你有什么影响**：在 H20-3e 上跑 Qwen4-35B-A3B 的 MoE 时，直接命中预调好的配置，启动快、性能好；如果你换硬件，可能需要自己 autotune。

### 20. [Fix] [AMD] deterministic: Keep the causal conv1d prefill on Triton in batch-invariant mode (#57054)
- **代码层面**：`causal_conv1d_triton.py` 的 `forward_flydsl` 里加了 `and not is_batch_invariant_mode_enabled()`，让 batch-invariant 模式下强制走 Triton；新增单元测试验证这个行为。
- **新手概念课堂**：FlyDSL 是否启用取决于"整个 batch 的大小"，这会导致同一个请求在不同 batch 组合下走不同 kernel，结果可能有微小差异。batch-invariant 模式要求"结果与 batch 组成无关"，所以必须禁用这种依赖 batch 的切换。
- **对你有什么影响**：开启 batch-invariant 模式后，AMD 上 causal conv1d 的 prefill 结果更稳定可复现；代价是可能比 FlyDSL 慢一点。

---
> 🤖 Generated by [daily-llm-tracker](https://github.com/ball-out-of-tune/daily-llm-tracker)