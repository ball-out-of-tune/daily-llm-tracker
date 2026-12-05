# 🚀 vLLM & SGLang 每日更新 — 2026-12-05

> 自动生成于 2026-12-05 09:44 UTC | AI 解读: ✅ 含代码解读

## vllm
## 💡 今日关键词

- **关键词：直接重载（Direct Reload）默认开启**
  - 一句话解释：模型权重可以在不销毁重建整个模型对象的情况下直接换掉，省掉大量加载时间。
  - 为什么社区在关注：`VLLM_RELOAD_MODE=auto` 现在默认走直接重载路径，说明这条路径已经足够稳定，可以放心作为默认行为。这反映出 vLLM 在"热更新/快速迭代模型权重"的工程化上越来越成熟。
  - 对新手意味着什么：如果你在做 RL 训练后回灌权重、或多租户模型热切换，可以少写很多"重启服务"的胶水代码了。

- **关键词：DP 预填充保持（Cross-DP Prefill Hold）**
  - 一句话解释：在多 DP 的 MoE 部署里，让各 DP rank 协调着"一起暂停 prefill、一起放行"，避免某个 rank 的长 prefill 拖慢所有 rank 的 decode。
  - 为什么社区在关注：这是典型的"吞吐 vs 交互延迟（ITL）"权衡问题，说明大规模 MoE 服务已经细到要调度跨 rank 的步调了。
  - 对新手意味着什么：分布式推理不只是"切模型"，还涉及跨进程的调度协同，是个值得深入的方向。

- **关键词：量化格式多样化（MXFP4 / FP8 block / fp8_per_channel）**
  - 一句话解释：同一个模型可以有 BF16、FP8、MXFP4 等多种精度版本，各自适配不同硬件和显存预算。
  - 为什么社区在关注：HY4 新增 MXFP4 recipe、ROCm 上 gfx950 支持 online fp8_per_channel，说明低精度量化正在从"可选优化"变成"部署标配"。
  - 对新手意味着什么：懂量化格式（W4A16、block scale、per-channel）会越来越吃香。

- **关键词：睡眠模式内存管理（Sleep Mode / CUDA Graph Pool）**
  - 一句话解释：服务"睡着"时把显存还给系统，醒来时再拿回来，且尽量不重新捕获 CUDA graph。
  - 为什么社区在关注：从"备份到 CPU"改成"直接释放再映射回原地址"，是显存利用率的实质性优化，对 RL/多任务共用 GPU 很关键。
  - 对新手意味着什么：理解 PyTorch 显存池、cuMem、CUDA graph 的生命周期，是进阶必备。

- **关键词：RPC 陈旧回复防护（call_id 标记）**
  - 一句话解释：给每次 worker RPC 打个序号，丢弃过期的回复，防止"上一次请求的回复"被误当成"这一次的"。
  - 为什么社区在关注：这是分布式系统里经典的"消息错配"问题，修好后故障恢复（FT）更可靠。
  - 对新手意味着什么：写任何多进程/多机通信代码，都要考虑消息与请求的对应关系。

---

## 🧪 重要知识点 & 动手实验

- **知识点 1：模型权重的"直接重载"（Direct Reload）**
  - **是什么**：不销毁模型对象，直接把新权重写进已有的参数内存里，从而跳过重建模型、重新分配显存的昂贵过程。
  - **为什么重要**：RL 训练一轮就要把新权重推给推理引擎，如果每次都重建，启动开销巨大。不懂这个机制，你可能在调 `VLLM_RELOAD_MODE` 时困惑为什么行为变了。
  - **动手试试**：
    ```bash
    # 先看当前环境变量默认值
    python -c "from vllm import envs; print(envs.VLLM_RELOAD_MODE)"
    # 跑相关单测（需要装好 vllm 开发环境）
    pytest tests/model_executor/model_loader/test_direct_reload.py -k direct_reload_enabled -v
    ```
  - **预期结果**：你会看到 `no-weight-transfer-config` 这个用例现在期望 `True`（以前是 `False`），说明即使没配 `weight_transfer_config`，auto 模式也默认启用直接重载。

- **知识点 2：多进程 RPC 的"请求-回复配对"**
  - **是什么**：每个发给 worker 的请求带一个自增 `call_id`，worker 回复时也带上，主进程只接受 id 匹配的回复，其余丢弃。
  - **为什么重要**：worker 失败重试时，旧请求的迟到回复可能被误读成新请求的结果，导致数据错乱——这是分布式系统最隐蔽的 bug 之一。
  - **动手试试**：
    ```bash
    pytest tests/v1/executor/test_executor.py -k "ft_rpc_failure_keeps_next_rpc_responses_aligned" -v
    ```
  - **预期结果**：测试会对 `enable_ft` 为 True/False 两种情况都跑，验证"重试必须消费新鲜回复"。看测试里 `_FakeResponseMQ` 的元组从 `(status, payload)` 变成 `(call_id, status, payload)`，就理解机制了。

- **知识点 3：`--max-model-len auto` 的解析逻辑**
  - **是什么**：用户传 `-1` 表示"自动"，以前当配置里没有长度字段时会出问题，现在统一把 `-1` 归一化成 `None` 再走自动推导。
  - **为什么重要**：这是新手最容易踩的坑——传了 `-1` 却报错或得到奇怪的长度。理解"归一化"这种防御式编程思路很有价值。
  - **动手试试**：
    ```bash
    pytest tests/test_config.py -k "test_get_and_verify_max_len_without_length_key" -v
    ```
  - **预期结果**：三个参数化用例（`None`、`-1`、`4096`）分别得到 `2048`、`2048`、`4096`，说明 `-1` 和 `None` 行为一致。

- **知识点 4：多模态编码器的"预算"与 dummy 输入**
  - **是什么**：profiling 阶段用假的多模态输入估算显存，但一个"整条"图片可能超出编码器 token 预算，所以要按处理后的尺寸来计数。
  - **为什么重要**：显存 profiling 不准会导致 OOM 或浪费 KV cache 空间。不懂这个，你可能调 `limit_mm_per_prompt` 时发现显存估算和实际不符。
  - **动手试试**：
    ```bash
    pytest tests/multimodal/test_encoder_budget.py -v
    ```
  - **预期结果**：看到 `num_profile_items` 随 `max_num_seqs` 和图片尺寸变化（25 / 1 / 1），说明预算计数是按"处理后的 dummy"来算的。

- **知识点 5：CUDA graph 池在睡眠时"释放而非备份"**
  - **是什么**：CUDA graph 的显存池里大多是"每次 replay 都会先写后读"的 scratch，所以睡眠时可以直接释放物理页，醒来时映射回原地址即可，不必拷到 CPU。
  - **为什么重要**：备份到 CPU 会占用大量 pinned host memory，还增加拷贝开销。理解"scratch 不需要备份"这个洞察，是显存优化的关键思路。
  - **动手试试**：
    ```bash
    # 需要 CUDA 环境
    pytest tests/basic_correctness/memory/cumem/test_cumem.py -k "test_cudagraph_pool_sleep" -v
    ```
  - **预期结果**：测试会验证"睡眠释放 graph scratch、备份仍需保留的活张量、醒来原地恢复"，文档里也说明了省掉了 pinned host memory 成本。

---

## 🔥 重要更新

- **#71565 直接重载默认开启**：`VLLM_RELOAD_MODE=auto` 下不再要求配置 `weight_transfer_config` 才启用，RL 权重热更新路径更顺滑，是行为层面的默认值变更，值得留意。
- **#66927 跨 DP 预填充保持**：新增 `--enable-prefill-hold` 等参数，在 MoE DP+EP 部署中协调各 rank 一起放行 prefill，直接改善 decode 的 ITL，是大规模服务调优的新旋钮。
- **#59909 CUDA graph 池睡眠释放**：睡眠模式不再把 graph pool 备份到 CPU，而是直接释放物理页、醒来原地映射，显著降低 pinned host memory 占用。
- **#70454 RPC call_id 防陈旧回复**：修复了 worker 重试时"旧回复被误当新回复"的隐患，故障恢复（FT）场景下的正确性提升。

---

## 📋 逐条解读

### 1. [Perf][Model Loader] Enable direct weight reload by default in VLLM_RELOAD_MODE=auto
- **代码层面**：改的是 `vllm/model_executor/model_loader/reload/direct.py` 里的 `direct_reload_enabled()`，把 `config.weight_transfer_config is None` 这个额外条件删掉了；同时更新了测试期望，新增"只有 lora 配置"的用例。
- **新手概念课堂**：把"直接重载"想象成给行驶中的汽车换轮胎——不用停车重建整辆车。以前必须显式声明"我有 weight_transfer_config"才允许换胎，现在自动模式默认就允许了。
- **对你有什么影响**：如果你用 RL 框架回灌权重，默认就会走更快的直接重载路径；但如果你的场景依赖旧的"重建"语义，可能需要显式设置其他模式。

### 2. [Kernel] Update DeepGEMM commit
- **代码层面**：`cmake/external_projects/deepgemm.cmake` 把 DeepGEMM 的上游 tag 从 `44cba7d...` 换到 `e9ba734...`，并新增安装 `deep_gemm/mega_moe/` 目录下的 Python 文件；测试里把 `torch.empty` 改成 `torch.zeros` 以保持 UE8M0 的 fp32 scale 只含指数位。
- **新手概念课堂**：DeepGEMM 是 DeepSeek 开源的高性能 GEMM 库。更新 commit 就像给发动机换新版零件——修了 SM90 Mega MoE 的死锁、加了 SM100 的 relu2 等。scale 用 `zeros` 而非 `empty`，是因为 padding 行也会被打包，未初始化值会污染指数。
- **对你有什么影响**：用 Hopper/Blackwell 跑 FP8 MoE 的用户会获得死锁修复和新的 kernel 能力，但需要重新编译。

### 3. [Perf][CPU] Save Gated DeltaNet checkpoints during BF16 prefill
- **代码层面**：`csrc/cpu/sgl-kernels/fla.cpp` 给 `chunk_gated_delta_rule` 系列 kernel 增加了 `checkpoint_offsets` / `checkpoint_slots` 参数，在 chunk 边界处把中间 state 拷贝到 checkpoint 槽位；并加了形状/边界校验。
- **新手概念课堂**：DeltaNet 是线性注意力的一种，prefill 时按 chunk 递推 state。checkpoint 就像游戏存档——在 chunk 边界存一份，后续可以从中途恢复，避免重算。
- **对你有什么影响**：CPU 上跑 BF16 的 Gated DeltaNet 模型（如 Qwen3.5 系列）prefill 更快，但这是 CPU kernel 层面的优化，普通 GPU 用户感知不到。

### 4. [Bugfix][Core] Tag MultiprocExecutor RPCs with call_id to discard stale worker replies
- **代码层面**：`MultiprocExecutor` 的 RPC 消息元组从 `(status, payload)` 变成 `(call_id, status, payload)`，`handle_output` 增加 `call_id` 参数，主进程按 id 过滤过期回复；测试同步更新。
- **新手概念课堂**：就像寄快递时贴单号，收件人只认自己那单的包裹。没有单号，重试时旧包裹可能被误领。
- **对你有什么影响**：开启容错（FT）后，worker 崩溃重试不会再出现"回复错位"导致的诡异输出，稳定性提升。

### 5. [Recipe] Add HY4 MXFP4 deployment recipe
- **代码层面**：`recipes/models/tencent/Hy4.yaml` 新增 `mxfp4` 变体（`Inferact/Hy4-MXFP4`），显存需求从 BF16 的 1859GB 降到 525GB，新增 4×B200/4×B300 的 TP4 preset，并更新了指南文本。
- **新手概念课堂**：recipe 就像"菜谱"——告诉你这个模型在什么硬件上、用什么参数、跑什么镜像。MXFP4 是 4-bit 微缩放浮点，用更少位宽换更小显存。
- **对你有什么影响**：想在 4 卡 B200/B300 上跑 HY4 的用户现在有官方推荐的配置了，显存门槛大幅降低。

### 6. [Bugfix][RL] Lift and restore extensible KV cache allocator cap in release_physical/recommit
- **代码层面**：`extensible_kv_cache.py` 新增 `_released_torch_memory_limit` 字段；`release_physical()` 时把 torch 分配器上限设为 `None`（解除限制），`recommit()` 时恢复；测试验证重复 release 后仍能分配超额内存。
- **新手概念课堂**：torch 的缓存分配器有个"上限"，睡眠时如果不解除，其他代码（比如 colocated 的其他模型）就分不到显存。就像房间腾空了但门还锁着。
- **对你有什么影响**：RL 场景下同一 GPU 上 colocate 多个组件时，睡眠/唤醒不再因为分配器上限而 OOM。

### 7. [XPU][CI] Patch only get_device_capability in MLA FA4 prefill warmup test
- **代码层面**：`test_mla_prefill_quant_output.py` 把 `patch(current_platform)` 改成只 patch `current_platform.get_device_capability`，返回 `DeviceCapability(10, 0)`。
- **新手概念课堂**：mock 整个对象就像把整台机器换成假的；只 mock 一个方法则保留其他真实行为。后者更精准，避免测试因无关属性缺失而失败。
- **对你有什么影响**：纯测试改动，普通用户无感知，但体现了"最小化 mock"的测试最佳实践。

### 8. [Bugfix] Resolve --max-model-len auto when the config has no length key
- **代码层面**：`vllm/config/model.py` 的 `_get_and_verify_max_len` 开头把 `max_model_len == -1` 归一化为 `None`，后续统一按 `None` 处理；新增测试覆盖无长度键的配置。
- **新手概念课堂**：`-1` 和 `None` 都表示"自动"，但代码里两套判断容易漏。归一化就像先把所有"自动"翻译成同一种语言，再统一处理。
- **对你有什么影响**：传 `--max-model-len -1` 且模型配置里没有 `max_position_embeddings` 时不再报错，会正确推导默认值（如 2048）。

### 9. [Bugfix] Preserve caller prompts during truncation
- **代码层面**：修复了 truncation 时原地修改调用方传入的 prompt 列表的问题，改为复制后再截断；新增同步/异步两个测试验证"截断后原 prompt 不被改短"。
- **新手概念课堂**：这就像借了朋友的书在上面划线——应该复印一份再划。Python 里列表是可变对象，函数内部原地操作会"传染"给调用方。
- **对你有什么影响**：同一个 prompt 对象先截断生成一次、再完整生成一次，第二次不会再拿到被截短的版本。

### 10. [Bugfix][Multimodal] Count encoder profiling items from the processed dummy
- **代码层面**：`encoder_budget.py` 删掉了提前用 `max_items_per_batch` 覆盖的逻辑，改为按处理后的 dummy 尺寸计算 `num_profile_items`；文档补充了"整条计数可能浪费预算"的说明。
- **新手概念课堂**：预算就像行李箱，按"整件衣服"装可能装不满；按实际折叠后的体积算才准。profiling 的 dummy 输入要按处理后的 token 数来算。
- **对你有什么影响**：多模态模型的显存 profiling 更贴近真实，减少 OOM 或过度预留。

### 11. [Bugfix][Scheduler] Admit external encoder cache hits after local compute is exhausted
- **代码层面**：调度器在本地 encoder 计算预算耗尽后，仍允许外部 EC cache 命中的请求被调度（因为不需要本地计算）；测试覆盖 waiting/running 两种位置。
- **新手概念课堂**：EC（encoder cache）就像共享云盘，本地算力用完了，但别人已经算好的结果可以直接拿来用，不该被"本地预算"卡住。
- **对你有什么影响**：多模态服务开启 EC connector 后，缓存命中率更高，prefill 更不容易被本地算力瓶颈拖住。

### 12. [ROCm][Muse Spark] Online fp8_per_channel dense linears on gfx950
- **代码层面**：新增 `vllm/models/muse_spark/amd/fp8_dense.py` 等文件，在 gfx950（MI355）上支持在线 fp8 per-channel 量化 dense 线性层；CI 配置新增对应测试。
- **新手概念课堂**：per-channel 量化是给每个输出通道单独定缩放因子，比 per-tensor 更精细。online 指运行时动态量化，不需要预量化权重。
- **对你有什么影响**：AMD MI355 用户跑 Muse Spark 模型可以用 fp8 加速 dense 层，显存和吞吐都受益。

### 13. [Renderer][Entrypoint] Move merging chat_params defaults into renderer
- **代码层面**：把 `chat_template`、`chat_template_content_format` 等默认值合并逻辑从 entrypoint 的 `OnlineRenderer` 移到 `BaseRenderer.resolve_chat_params`；测试改为 mock `renderer.resolve_chat_template`。
- **新手概念课堂**：这是"职责归位"——渲染相关的默认值该由渲染器自己管，而不是让入口层越俎代庖。就像餐厅点单的默认辣度该由厨房定，不该前台硬编码。
- **对你有什么影响**：自定义 renderer 时行为更一致，Anthropic/OpenAI 等不同入口的 chat template 合并逻辑统一了。

### 14. [Perf][DP] Skip the DP coordinator address wait for IPC sockets
- **代码层面**：`coordinator.py` 把 `_wait_for_zmq_addrs` 从 `__init__` 里拆出来变成 `wait_for_startup()`，IPC socket 场景下可以跳过等待；测试相应改为先构造再调 `wait_for_startup`。
- **新手概念课堂**：IPC（进程间通信）socket 在同一台机器上不需要"等地址就绪"，就像同一个办公室的人不用打电话确认对方在不在。拆出 `wait_for_startup` 让调用方决定何时等。
- **对你有什么影响**：单机 DP 部署启动更快，少了一段无谓的等待。

### 15. [Core] Release the CUDA graph pool on sleep instead of backing it up
- **代码层面**：睡眠模式下 CUDA graph 池不再备份到 CPU，而是释放物理页、醒来映射回原地址；仍存活的张量单独备份；文档重写了这一节。
- **新手概念课堂**：graph 池里的 scratch 就像草稿纸，每次 replay 都会先擦再写，所以睡觉时可以直接扔掉，醒来拿张新纸（同地址）就行，不必把旧草稿复印带走。
- **对你有什么影响**：开启 `sleep_mode_offload_cudagraph` 后不再占用大量 pinned host memory，睡眠/唤醒更省资源。

### 16. [Kimi K3] Support sequence parallelism with pipeline parallelism
- **代码层面**：`kimi_k3` 模型在 PP 非首 stage 时，不再对已收到的 sequence shard 二次切分，而是直接从全尺寸输入缓冲区取本 TP rank 的行；aux hidden states 以未切分形式发送。
- **新手概念课堂**：SP（序列并行）把序列切给不同 TP rank，PP（流水并行）把层切给不同 stage。两者叠加时，后一个 stage 拿到的已经是"别人切好的"，再切就切重了——就像接力赛接棒后不要再掰一半。
- **对你有什么影响**：Kimi K3 可以同时开 SP 和 PP，长序列 + 深层模型的部署组合更灵活。

### 17. [Core][DP] Add a cost-based cross-DP prefill hold
- **代码层面**：新增 `--enable-prefill-hold`、`--prefill-hold-ttft-weight`、`--prefill-hold-max-wait` 等参数；调度器新增 `prefill_hold` 组件，按代价模型协调各 DP rank 一起放行 prefill；新增大量测试和文档。
- **新手概念课堂**：MoE DP 部署里所有 rank 同步跑 forward，一个 rank 的长 prefill 会让所有 rank 的 decode 卡住。prefill hold 就像红绿灯——大家商量好一起停、一起走，减少对 decode 的干扰。
- **对你有什么影响**：大规模 MoE 服务可以用它调 ITL 和 TTFT 的平衡；默认关闭，需要显式开启，且有"每步 DP CPU all-reduce"的开销。

### 18. [Bugfix][Qwen4Exp] Pass quant_config to the MTP lm_head
- **代码层面**：`qwen4_exp` 的 AMD/NVIDIA 模型和 MTP 文件里，`ParallelLMHead` 构造时补上 `quant_config=self.quant_config`。
- **新手概念课堂**：MTP（多 token 预测）的 lm_head 如果没传量化配置，就会用未量化的权重，和主干模型精度/显存不一致——就像全队穿队服，唯独一个人穿便装。
- **对你有什么影响**：Qwen4Exp 开启量化 + MTP 投机解码时，lm_head 也会被正确量化，显存和速度符合预期。

### 19. [Refactor][MoE] Use FlashInfer's public expert-weight accessor
- **代码层面**：`flashinfer_moe_ep.py` 从直接访问 `self._mega_layer._transformed` 改为优先调用 `get_transformed_weights()`，对旧版 FlashInfer（0.7.3–0.7.5）回退到私有属性。
- **新手概念课堂**：访问别人的私有属性（下划线开头）就像翻别人抽屉，随时可能被改。用公开 API 才稳，旧版没有就做兼容回退。
- **对你有什么影响**：升级 FlashInfer 后不会因为内部字段改名而崩，兼容性更好。

### 20. [Spec Decode] Enable adaptive verification for HY4 Flash DFly
- **代码层面**：新增 `tests/v1/spec_decode/test_dfly_adaptive_verification.py`，为 HY4 Flash 的 DFly 投机解码启用自适应验证（根据代价曲线动态决定验证多少 token）；CI 加入 `vllm/models/hy_v4_flash/`。
- **新手概念课堂**：投机解码先"猜"多个 token 再验证。自适应验证就是根据当前代价决定"验证几个"——猜得多不一定划算，要算成本。就像买菜按需称重，不是每次都买一整筐。
- **对你有什么影响**：HY4 Flash 用户开启 DFly 投机解码后，能根据负载自动平衡验证开销和接受率，吞吐更优。

## sglang
## 💡 今日关键词

- **关键词：单卡/单 rank 路径优化**
  - 一句话解释：当整个系统只有一个 GPU 或一个进程时，很多"为了多卡通信准备"的代码其实是纯粹浪费，今天有多个 commit 专门把这些冗余路径砍掉。
  - 为什么社区在关注：说明推理框架开始精打细算到"每个请求的调度线程上多做一次 pickle 都不行"的程度，也说明单卡部署（本地、边缘、小团队）已经成为不可忽视的主流场景。
  - 对新手意味着什么：性能优化不总是"写更快的 kernel"，"在正确的条件下跳过不需要的工作"往往是收益最高、门槛最低的优化，非常适合新手切入。

- **关键词：按层/按模块的混合精度（Mixed Precision）**
  - 一句话解释：不再"整个模型统一量化成一种格式"，而是让不同层用不同精度——重要的层用宽格式，不重要的层用窄格式。
  - 为什么社区在关注：量化已经进入"精细化"阶段，从"能不能量化"变成"怎么量化损失最小、显存最省"。
  - 对新手意味着什么：理解量化不只是调用一个 flag，而是理解每一层对数值误差的敏感度，这是模型压缩方向的核心能力。

- **关键词：逐比特对齐（Bit-exact）的算子重写**
  - 一句话解释：用 Triton/CUDA 重写一个算子时，输出必须和 PyTorch 原版**每一个 bit 都一样**，而不只是"数值接近"。
  - 为什么社区在关注：扩散模型（视频/图像生成）对数值极其敏感，差一点点就会让 50 步采样轨迹漂移到肉眼可见的差异，所以"近似但更快"经常不可接受。
  - 对新手意味着什么：这是学习浮点运算细节（FMA、`ex2.approx`、舍入模式）的绝佳素材，也是 GPU 算子工程师的硬核基本功。

- **关键词：Rust 化服务端 + 崩溃韧性**
  - 一句话解释：SGLang 正在把服务端的一部分（多模态预处理、HTTP 服务）用 Rust 重写，并且今天专门加了"线程 panic 后如何优雅降级"的机制。
  - 为什么社区在关注：Python 在高并发 I/O 和内存安全上有天然短板，Rust 化是推理服务走向生产级（production-grade）的必经之路。
  - 对新手意味着什么：如果你会 Rust，AI 基础设施是一个巨大且相对人少的就业方向。

- **关键词：异构硬件全面适配（NPU / AMD / SM90 / Blackwell）**
  - 一句话解释：同一天里，有华为昇腾 NPU、AMD gfx950、NVIDIA Hopper(SM90)、Blackwell(SM100+) 的专门优化 commit。
  - 为什么社区在关注：GPU 一卡难求的现实下，"能在什么卡上跑"和"跑得多快"同等重要，框架必须做多后端。
  - 对新手意味着什么：只懂 CUDA 已经不够，理解"同一份代码如何在不同后端 dispatch"是稀缺技能。

---

## 🧪 重要知识点 & 动手实验

### 知识点 1：单 rank 时跳过集合通信（分布式入门必知）

- **是什么**：`torch.distributed.all_gather_object` 这类集合通信 API，即使 `world_size == 1`（只有自己一个进程），也会老老实实地做序列化（pickle）和两次内部通信操作。今天 Commit 8 就在 `world_size == 1` 时直接返回本地结果。
- **为什么重要**：在多模态请求路径上，每个请求都要走这个 gather。单卡部署时这就是纯开销，而且发生在调度主线程上，会直接拉高首 token 延迟（TTFT）。不懂这个坑，你会以为"单卡应该最快"，结果发现单卡反而有莫名其妙的固定开销。
- **动手试试**：
```python
import time, torch, torch.distributed as dist
import os, tempfile

# 单进程初始化一个 world_size=1 的进程组
dist.init_process_group("gloo", init_method=f"file://{tempfile.mktemp()}", rank=0, world_size=1)

N = 10000
t0 = time.perf_counter()
for _ in range(N):
    out = [None]
    dist.all_gather_object(out, {"err": None})
t1 = time.perf_counter()
print(f"all_gather_object world_size=1: {(t1-t0)/N*1e6:.1f} us/call")

t0 = time.perf_counter()
for _ in range(N):
    out = [{"err": None}]   # 直接本地返回
t1 = time.perf_counter()
print(f"local shortcut:                 {(t1-t0)/N*1e6:.1f} us/call")
```
- **预期结果**：你会看到 `all_gather_object` 即使只有自己一个 rank，单次也要几十微秒，而本地短路几乎为 0。这直观解释了为什么"省掉一次无意义的 gather"值得单独提一个 PR。

---

### 知识点 2：逐比特对齐 CUDA `expf`（浮点运算硬核入门）

- **是什么**：PyTorch 的 `tl.exp` 在 fp32 下会被编译成 `ex2.approx(x * log2(e))`，而 aten 的 CUDA kernel 调用的是 libdevice 的 `expf`——它先把 `x*log2(e)` 拆成整数部分 `n` 和余数 `z`，再用两次 FMA 计算。两者结果**不逐比特相同**。Commit 16 用内联汇编（`tl.inline_asm_elementwise`）精确复刻了 `expf`。
- **为什么重要**：在扩散模型的 VAE 里，SiLU 激活函数内部就是 `exp`。如果你用近似版本，单步误差极小，但经过几十步去噪累积后，输出图像/视频会出现可见差异。这就是为什么 SGLang 的 diffusion kernel 目录里大量标注"bit-exact"。
- **动手试试**：
```python
import torch, triton, triton.language as tl

@triton.jit
def silu_fast(x):
    return x * tl.sigmoid(x)          # 内部用 tl.exp

@triton.jit
def silu_ref(x):
    return x / (1.0 + tl.exp(-x))

x = torch.randn(1 << 20, device="cuda", dtype=torch.float32)
# 用 torch 的 SiLU 作为"参考真值"
ref = torch.nn.functional.silu(x)

# 手动逐元素比较（示意：用 triton 的 jit 函数需要包成 kernel，这里用 torch 近似对比）
approx = x * torch.sigmoid(x)
exact_mismatch = (approx.view(torch.int32) != ref.view(torch.int32)).sum().item()
print(f"bit-mismatch count: {exact_mismatch} / {x.numel()}")
print(f"max abs diff: {(approx - ref).abs().max().item():.3e}")
```
- **预期结果**：你会看到"数值上几乎一样（1e-7 量级）"但"逐比特比较有大量不相等"。这就是为什么"近似"和"bit-exact"是两个完全不同的工程目标。

---

### 知识点 3：按层混合量化（量化进阶）

- **是什么**：Commit 4 给 diffusion 加了 `--quantization-overrides blocks.0=fp8 '*.ffn.fc_out=fp8'`。默认整个 transformer 用 `mxfp4`（4bit，省显存），但你可以指定某些层（比如第一个 block、所有 FFN 的输出投影）用 `fp8`（8bit，更保真）。规则按顺序匹配，第一条命中生效。
- **为什么重要**：不同层对量化误差的敏感度差异巨大。首层和输出层通常最敏感，中间层可以狠一点。统一量化要么显存浪费，要么质量崩坏。此外，融合层（如 `to_qkv`）必须整体使用一种格式，规则不能只匹配它的一部分——这是一个很实际的工程约束。
- **动手试试**（用 PyTorch 模拟"逐层精度不同"对输出的影响）：
```python
import torch, torch.nn as nn

torch.manual_seed(0)
model = nn.Sequential(*[nn.Linear(256, 256) for _ in range(8)])
x = torch.randn(4, 256)

def quantize_sim(w, bits):
    # 模拟对称量化-反量化
    qmax = 2 ** (bits - 1) - 1
    scale = w.abs().max() / qmax
    return (w / scale).round().clamp(-qmax, qmax) * scale

ref = x
for layer in model: ref = layer(ref)

# 全部 4bit
y = x
for layer in model:
    y = torch.nn.functional.linear(y, quantize_sim(layer.weight, 4), layer.bias)
print("all 4bit  max diff:", (y - ref).abs().max().item())

# 首尾 8bit，中间 4bit
y = x
for i, layer in enumerate(model):
    bits = 8 if i in (0, len(model)-1) else 4
    y = torch.nn.functional.linear(y, quantize_sim(layer.weight, bits), layer.bias)
print("mixed     max diff:", (y - ref).abs().max().item())
```
- **预期结果**：混合精度的误差明显小于全 4bit，而显存占用只比全 4bit 多一点点。这就是"按层混合量化"的价值。

---

### 知识点 4：Marlin 内核与"块级分片"的尺寸陷阱

- **是什么**：Commit 6 把 SM90 上 GPT-OSS 的 MXFP4 MoE 从 `flashinfer_mxfp4` 换成了 `marlin` 内核，并且修了一个隐蔽 bug：MXFP4 是按 32 个元素一个 block 分片的，TP=4 时每个 rank 分到的通道数可能是 736 或 672，而不是 `7200/4=720`。原来的代码用 `intermediate_size_per_partition` 判断，会判断错误。
- **为什么重要**：这是"量化格式的分块粒度"和"张量并行切分"两个正交概念冲突的经典案例。不懂这个，你会写出在 TP=1 时正确、TP=4 时崩溃或走错分支的代码。
- **动手试试**：
```python
# 模拟：intermediate_size=7200，MXFP4 每 32 元素一块，TP=4
intermediate = 7200
block = 32
tp = 4

num_blocks = intermediate // block          # 225 块
print("num_blocks:", num_blocks, "-> per rank:", num_blocks / tp)  # 56.25，不是整数！

# 实际分片：有的 rank 拿 57 块，有的拿 56 块
base, rem = divmod(num_blocks, tp)
for r in range(tp):
    blocks = base + (1 if r < rem else 0)
    print(f"rank {r}: {blocks} blocks = {blocks*block} channels  (naive: {intermediate//tp})")
```
- **预期结果**：你会看到 rank 0 拿到 57*32=1824，其他 rank 拿到 56*32=1792，而 `7200//4=1800`——三者都不相等。这就是为什么代码要用 `loaded_intermediate_size`（实际写入的尺寸）而不是理论值。

---

### 知识点 5：CUDA Graph 捕获与 SM 预留（性能调优）

- **是什么**：Commit 17 给 MiniMax-M3 的 MegaMoE 加了 `min_reserved_num_sms=16`：在跑巨型 MoE kernel 时，主动少用 16 个 SM（流多处理器），把 GPU 计算单元"让"给同时在另一条 stream 上跑的 shared expert kernel，让两个 kernel 真正并行而不是互相抢资源。
- **为什么重要**：GPU 上多个 kernel 并行时，如果第一个 kernel 占满了所有 SM，第二个 kernel 只能排队。适当"让路"反而能提高整体吞吐。这是高级 GPU 性能调优的经典技巧（类似 CPU 的"留一个核给中断处理"）。
- **动手试试**：
```python
import torch, time

# 两个大矩阵乘，模拟两个 kernel
A = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16)
B = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16)

# 串行
torch.cuda.synchronize(); t0 = time.perf_counter()
for _ in range(20): C = A @ B
torch.cuda.synchronize(); print("serial:", time.perf_counter() - t0)

# 两个 stream 并行
s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
torch.cuda.synchronize(); t0 = time.perf_counter()
for _ in range(20):
    with torch.cuda.stream(s1): C1 = A @ B
    with torch.cuda.stream(s2): C2 = A @ B
torch.cuda.synchronize(); print("2-stream:", time.perf_counter() - t0)

props = torch.cuda.get_device_properties(0)
print("SM count:", props.multi_processor_count)
```
- **预期结果**：如果两个 GEMM 都把 SM 占满，2-stream 版本**不会**变快（甚至略慢）。这正好说明：并行 kernel 要真正重叠，必须给彼此留出资源——这就是 `min_reserved_num_sms` 存在的理由。

---

## 🔥 重要更新

1. **Commit 4 — 按层混合量化（diffusion）**：扩散模型第一次支持 `--quantization-overrides`，可以精细控制每层精度，是量化能力的一次质变，对显存紧张的用户直接可用。
2. **Commit 14 — Wan2.2/Cosmos3 VAE 用 Winograd Conv3D 加速**：视频生成里 VAE 解码是显著瓶颈，Winograd 是卷积加速的经典算法，这次落地到 Triton 实现，视频生成端到端延迟有望明显下降。
3. **Commit 18 — Rust server 捕获线程 panic**：服务端从"崩了就全崩"变成"线程死了报 503 健康检查失败、请求 panic 返回 500"，是走向生产可用性的关键一步。
4. **Commit 6 — GPT-OSS 在 SM90 上换用 Marlin MXFP4 MoE**：Hopper 用户跑 GPT-OSS 的 MoE 推理性能会有直接提升，同时修复了一个 TP 分片尺寸的隐蔽 bug。

---

## 📋 逐条解读

### 1. [Chore] ci: Update test est_time values (#53957)
- **代码层面**：只改了 `test/registered/**` 下若干测试文件里 `register_cuda_ci(est_time=...)` 的数字，比如 `test_deterministic.py` 从 285 改成 348，`test_flash_attention_4.py` 从 224 改成 504。这些数字是 CI 调度器用来预估任务耗时的。
- **新手概念课堂**：CI（持续集成）就像一个"自动排课系统"。每个测试相当于一节课，`est_time` 是预计时长。排课系统靠这个数字决定把测试塞进哪个批次、开几台机器。估得不准，要么机器空转，要么排队堵死。
- **对你有什么影响**：普通用户无感知。但如果你给 SGLang 提 PR 并新增测试，需要填一个合理的 `est_time`，否则你的测试可能被排到很晚才跑。

---

### 2. [Doc] cookbook: Qwen4-35B-A3B 改用 `--reasoning-parser auto`
- **代码层面**：改的是 `docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx` 和 `docs/src/snippets/configs/Qwen/qwen4.jsx`，把文档里所有 `--reasoning-parser qwen4` / `--tool-call-parser qwen4` 换成 `auto`。
- **新手概念课堂**：`auto` 就像一个"自动挡"：框架读取模型配置，自己判断该用哪个解析器。显式写 `qwen4` 是"手动挡"，更明确但需要用户知道模型细节。文档推荐 `auto`，说明这个自动识别机制已经足够可靠。
- **对你有什么影响**：以后启动 Qwen4 模型时，直接用 `--reasoning-parser auto --tool-call-parser auto` 即可，不用再记模型对应的 parser 名字。

---

### 3. [Feat] disaggregation: 给 overlap decode loop 加 profiler 标注
- **代码层面**：`python/sglang/srt/disaggregation/decode.py` 的 `event_loop_overlap_disagg_decode` 里，新增了一个 `span(name, step)` 辅助函数，用 `torch.profiler.record_function` 给 `process_result`、`select_batch`、`forward`、`queue_result` 四个阶段打标签。只有开启 detailed annotations 时才生效，否则是 `nullcontext()`（零开销）。
- **新手概念课堂**：PD 分离（Prefill/Decode disaggregation）是把"读题"和"答题"拆到不同机器上。overlap decode loop 是解码时"上一批算结果"和"下一批准备输入"重叠进行的循环。Profiler 标注就像给流水线每个工位装一个计时器，能看出哪个工位是瓶颈。
- **对你有什么影响**：用 `torch.profiler` 分析 PD 分离部署时，能看到更细粒度的阶段划分，方便定位延迟来源。不开 profiler 时性能零影响。

---

### 4. [Feat] quantization: 按层路由到第二种在线量化格式
- **代码层面**：新增 `--quantization-overrides {PATTERN}={METHOD}...` 参数，核心实现在 `python/sglang/multimodal_gen/runtime/layers/quantization/` 下。新增 `MIXED_PRECISION_FORMATS = {"fp8", "mxfp4", "convrot_int8"}`。匹配规则：不含通配符的 pattern 按点分路径边界匹配（`blocks.1` 不会匹配 `blocks.10`），含 `*`/`?`/`[` 的按 glob 匹配整个层前缀。融合层（如 `to_qkv`）必须整体匹配，只匹配部分 shard 会被拒绝。
- **新手概念课堂**：想象你在给一栋楼刷漆，默认全刷便宜的漆（mxfp4），但你可以指定"一楼大厅和所有承重墙刷好漆"（fp8）。规则从上往下匹配，先命中的生效，所以"具体规则要写在宽泛规则前面"。
- **对你有什么影响**：显存紧张时可以用 mxfp4 打底，只把关键层升级到 fp8，在显存和质量之间找到更好的平衡点。启动后会打印每条规则命中了多少层，方便你调试规则写对没有。

---

### 5. [Fix] Diffusion: 单 GPU worker 上避免不必要的通信初始化
- **代码层面**：`group_coordinator.py` 里，当 `global_world_size == 1` 时，`cpu_group` 直接复用 `device_group`，不再额外 `new_group(backend="gloo")`；`barrier()` 在 `world_size <= 1` 时直接返回；`destroy()` 里加了 `cpu_group is not device_group` 的判断避免重复销毁。`parallel_state.py` 里单 rank 时 MoE EP 组直接复用 `_WORLD`。
- **新手概念课堂**：多卡通信需要先"建群"（创建通信组）。单卡时建群毫无意义，还要花时间初始化 NCCL/Gloo。这就像一个人开会还要先拉个微信群——纯属浪费。
- **对你有什么影响**：单卡跑 diffusion 时启动更快、资源占用更少，且不会有隐藏的通信开销。

---

### 6. [Perf] [SM90] gpt_oss: 改用 Marlin MXFP4 MoE runner
- **代码层面**：`model_overrides/gpt_oss.py` 里，SM90 + MXFP4 时 `moe_runner_backend` 从 `flashinfer_mxfp4` 改成 `marlin`。`marlin_utils.py` 的 `check_moe_marlin_supports_layer` 里，`intermediate_size_per_partition` 改为优先读 `layer.loaded_intermediate_size`（如果存在）。
- **新手概念课堂**：Marlin 是专门为低精度（4bit/8bit）矩阵乘优化的 CUDA kernel 家族。"块级分片"指 MXFP4 每 32 个元素共享一个 scale，张量并行切分时可能切在块中间，导致每个 rank 的实际尺寸不等于理论平均值。
- **对你有什么影响**：Hopper（H100/H200）上跑 GPT-OSS 的 MoE 推理会更快。如果你自己写量化 kernel，注意"分块粒度"和"并行切分"可能不整除。

---

### 7. [Doc] cookbook: MiniMax-M3.1 MSA 安装固定到 Dockerfile 的 commit
- **代码层面**：`MiniMax-M3.1.mdx` 里把 `git checkout` 的 commit 从 `c8e1013...` 改成 `1e7bf76...`，并新增 `git submodule update --init --recursive`（拉取 CUTLASS 头文件）。文档说明这个 commit 必须和 `docker/Dockerfile.cu134` 里的 `ARG MSA_COMMIT` 一致，旧 commit 会失败。
- **新手概念课堂**：MSA 是 MiniMax 的稀疏注意力 kernel 库，需要和 SGLang 版本严格配套。`git submodule` 是"仓库里嵌套的仓库"，CUTLASS 是 NVIDIA 的 CUDA 模板库，MSA 编译时需要它的头文件。
- **对你有什么影响**：在 Blackwell（B200/B300/GB300）上部署 MiniMax-M3.1 时，按文档操作能一次成功，不会因为 commit 不匹配而启动失败。

---

### 8. [Perf] scheduler: 单 rank 组跳过多模态错误 gather
- **代码层面**：`scheduler.py` 的 `_gather_vmm_materialization_errors` 里，`get_world_size() == 1` 时直接 `return [local_error]`，跳过 `all_gather_object`。同时新增了单元测试 `test_materialization_errors_gather_only_across_peers`，参数化 `world_size=[1, 2]` 验证行为。
- **新手概念课堂**：多模态请求需要把图片/视频特征放进 GPU 显存池（VMM = 虚拟内存管理）。如果某张图加载失败，需要通知所有 rank。单 rank 时"通知所有人"就是"通知自己"，可以直接返回。
- **对你有什么影响**：单卡跑多模态模型时，每个请求的调度开销降低，首 token 延迟轻微改善。这个改动还配了测试，说明团队很重视"优化不能改变正确性"。

---

### 9. [Fix] test: DSA eager metadata 测试里 stub 掉 ShardQ bounds helper
- **代码层面**：这是一个测试修复，在 DSA（DeepSeek Sparse Attention）的 eager metadata 测试里把 ShardQ 的 bounds 辅助函数替换成 stub（桩函数），避免测试依赖真实实现。
- **新手概念课堂**：Stub（桩）就像电影里的替身演员——测试时用一个假的简单实现替换复杂依赖，让测试只关注它要验证的逻辑。
- **对你有什么影响**：普通用户无感知，是 CI 稳定性维护。

---

### 10. [Refactor] hisparse: 把 allocator 的 extend/last-loc/free 路径提到基类
- **代码层面**：`mem_cache/allocator/hisparse.py` 里新增 `_init_hisparse_device_side`、`_compressed_lens`、`_compressed_rows`、`get_last_loc_compressed`、`get_last_loc_hisparse_device`、`alloc_extend` 等方法到基类，子类通过覆盖 `_compressed_lens` 等钩子来实现差异。
- **新手概念课堂**：HiSparse 是分层稀疏 KV cache，把"完整 KV"和"压缩 KV"分池管理。重构（Refactor）指"不改变行为，只改代码结构"，目的是消除重复代码。模板方法模式：基类定义流程骨架，子类填具体步骤。
- **对你有什么影响**：功能不变，但代码更易维护，未来新的稀疏策略更容易接入。

---

### 11. [Fix] [NPU] kvcache: DeepSeek V4 的 pool 预算对齐物理分配
- **代码层面**：新增 `hardware_backend/npu/dsv4/dsv4_pool_configurator.py`，继承 `DSV4PoolConfigurator`，按 NPU 的 KV layout（V4_FP8/V4_BF16/V41_SWA_FP8/V41_BF16/V41_CMP_FP4）计算每 token 每层的字节数，并处理"预留页"的 padding 开销。
- **新手概念课堂**：KV cache 是推理时的"记忆本"，显存预算算多了会 OOM，算少了浪费显存。NPU（华为昇腾）的 KV 布局和 GPU 不同（比如 FP8 与 BF16 的 row bytes 不一样），必须单独算。V4.1 有 SWA（滑动窗口注意力）和压缩层，每种布局的字节数都不同。
- **对你有什么影响**：在昇腾 NPU 上跑 DeepSeek V4/V4.1 时，显存预算更准确，减少 OOM 或显存浪费。

---

### 12. [Feat] [NPU] mHC: DeepSeek V4.1 在 Ascend A2 上用融合 mHC post kernel
- **代码层面**：`models/deepseek_v4_mhc.py` 的 `post` 函数里，NPU 分支简化：`cfg.pre_from_prev and is_npu_arch35()` 时用 CANN 的 `mhc_post`（A5/950 架构）；否则统一走 `sgl_kernel_npu.operators.hyper_conn.mhc_post_dpskv4`。删掉了原来 A2 上走 `post_torch`（纯 PyTorch 实现）的分支。
- **新手概念课堂**：mHC（multi-head compression？）是 DeepSeek V4 的超连接结构。融合 kernel 把原本多个小算子合成一个，减少 kernel launch 和显存往返。A2/A5 是昇腾的不同芯片代际，算子支持不同。
- **对你有什么影响**：在 Ascend A2 上跑 DeepSeek V4.1 时，mHC 部分从 PyTorch 回退实现升级为专用 kernel，速度提升。

---

### 13. [Perf] moe: 为 GLM-5.3-Flash TP8 添加 H200 block-FP8 MoE 配置
- **代码层面**：新增 JSON 文件 `E=288,N=256,device_name=NVIDIA_H200,dtype=fp8_w8a8,block_shape=[128,128].json`，为不同 batch size（1, 2, 4, 8, 16, 24, 32, 48, 64...）指定 Triton MoE kernel 的 `BLOCK_SIZE_M/N/K`、`GROUP_SIZE_M`、`num_warps`、`num_stages`、`USE_TMA` 等调优参数。
- **新手概念课堂**：Triton kernel 的性能高度依赖 tile 大小等参数，不同 batch size 最优参数不同。这就是"自动调优（autotune）"的产物——把测好的最优参数存成表，运行时按 batch size 查表。`E=288` 是专家数，`N=256` 是中间维度，`block_shape=[128,128]` 是 FP8 的块量化粒度。
- **对你有什么影响**：H200 上跑 GLM-5.3-Flash TP8 时 MoE 层更快，无需手动调参。

---

### 14. [Perf] diffusion: Wan2.2 和 Cosmos3 VAE 用 Winograd Conv3D 加速
- **代码层面**：新增 `kernels/ops/diffusion/conv/winograd_conv3d_triton.py`（360 行），实现空间 Winograd Conv3D：一个 tile 有 16（F2）或 36（F4）个变换坐标，每个坐标是一次 GEMM。新增 CLI 参数 `--enable-vae-conv3d-winograd`，默认只在单卡 FastWan 5B + Hopper + ≥128GiB 时开启，且仅 `quality="high"` 可用（`exact`/`lossless` 永远不用）。
- **新手概念课堂**：Winograd 算法用"变换-逐元素乘-逆变换"替代直接卷积，减少乘法次数（F(2x2,3x3) 能减少约 2.25 倍乘法）。代价是数值误差略大，所以只在高 quality 档开放。Conv3D 是视频 VAE 里处理时间维度的卷积。
- **对你有什么影响**：视频生成（Wan2.2/Cosmos3）的 VAE 解码更快，端到端延迟下降。注意它是近似算法，对画质极敏感的场景可以关掉。

---

### 15. [Refactor] [AMD] kda: gfx950 上改用 SGLang 原生 JIT loader
- **代码层面**：把 `kda_decode_gfx950.cu` 从 `kernels/kda_kernels/csrc/` 移到 `kernels/jit/csrc/attention/`，函数签名从 `torch::Tensor` 改成 `tvm::ffi::TensorView`，用 `CHECK_HOST` 做 dtype 校验，用 `host::LaunchKernel::resolve_device` 获取 stream，不再依赖 `ATen/hip/HIPContext.h` 和 `torch/extension.h`。
- **新手概念课堂**：JIT（即时编译）loader 是 SGLang 自己的 kernel 加载框架，统一了 CUDA/HIP 后端的编译和调用方式。`tvm::ffi::TensorView` 是 TVM 的 FFI 张量视图，比 `torch::Tensor` 更轻量、跨框架。KDA 是 Kimi Delta Attention（一种线性注意力）。
- **对你有什么影响**：AMD gfx950（MI350 系列）上跑 KDA 模型时，kernel 编译和加载走统一路径，更稳定也更容易维护。

---

### 16. [Perf] diffusion/ltx: LTX 视频 VAE 解码的逐比特快速路径
- **代码层面**：`kernels/numerics.py` 新增 `cuda_expf`（用内联 PTX 汇编精确复刻 libdevice 的 `expf`）和 `silu_f32`（`x / (1 + expf(-x))` 的 bit-exact 版本）。新增 `pixel_norm_silu` Triton kernel（融合 mean 归约、平方、eps、sqrt、除法、SiLU、类型转换，直接写入 channels_last 目标）。
- **新手概念课堂**：`tl.exp` 编译成 `ex2.approx`（近似），而 aten 用 `expf`（更精确的分段实现）。两者数值差极小但比特不同。`inline_asm_elementwise` 让你在 Triton 里直接写 PTX 汇编，实现"逐比特复刻"。融合 kernel 把多个操作合成一个，减少显存读写。
- **对你有什么影响**：LTX 视频生成 VAE 解码更快，且输出和原版**完全一致**（bit-exact），不用担心画质变化。

---

### 17. [Perf] minimax-m3: 给 MegaMoE 旁的 shared expert 留出 SM
- **代码层面**：`mega_moe.py` 里 `_mega_moe_max_num_sms` 增加 `min_reserved_num_sms` 参数，`_configure_mega_moe_deep_gemm_num_sms` 透传，`run_mega_routed_experts` 新增同名参数。`minimax_m3.py` 里定义 `_SHARED_OVERLAP_RESERVED_SMS = 16`，在 shared expert 与 MegaMoE 并行时传入。注意 symm buffer 仍按全量 SM 预算分配，避免 CUDA graph 捕获时重新分配 NVSHMEM。
- **新手概念课堂**：MegaMoE 是超大规模 MoE 的融合 kernel，会占满所有 SM。shared expert（所有 token 都走的专家）如果同时在另一条 stream 上跑，会被挤到排队。主动少用 16 个 SM，让两个 kernel 真正重叠执行，总吞吐反而更高。
- **对你有什么影响**：MiniMax-M3 在支持 MegaMoE 的 GPU 上推理吞吐提升。

---

### 18. [Feat] rust-server: 捕获线程 panic（503/500/teardown）
- **代码层面**：`rust_server/server.py` 里 `_fail_startup` 重命名为 `_fail_fatally`，新增 `dump_requests_before_crash()` 调用（受 `CRASH_DUMP_GRACE_SECS` 限制），然后才发 `SIGQUIT`。`_watch_startup_failure` 改名 `_watch_fatal_failure`，监听 `server.wait_fatal_failure()`。Rust 侧新增"线程死亡 → 健康检查返回 503"、"单例 stage 死亡 → teardown"、"请求 panic 被捕获 → 返回 500"。
- **新手概念课堂**：Rust 的 `panic!` 相当于"程序内部爆炸"。默认会杀掉整个进程。新机制是"接住"panic：如果是某个请求处理时爆炸，只让那个请求返回 500；如果是关键线程死了，健康检查报 503 让负载均衡器摘掉这台机器；如果是无法继续服务的单例 stage，就优雅关闭。
- **对你有什么影响**：Rust server 更健壮，单个坏请求不会拖垮整个服务，运维能通过健康检查及时发现异常实例。

---

### 19. [Fix] rust-server: 未发布的多模态特征按 worker 的方式布局
- **代码层面**：`rust/sglang-server/src/multi_modality/worker.rs` 里 `published_features` 新增 `shm` 和 `segment_name` 参数。原来"processor 发布了部分特征，剩下的走 inline"；现在"剩下的走 `place_features` 的布局逻辑"（可能进 shm），和完全没发布时的布局一致。
- **新手概念课堂**：多模态特征可能放在共享内存（shm）里供多个进程读取，也可能直接内联在消息里。原来"部分发布"时剩余特征走 inline，和"完全不发布"时走 shm，两种布局不一致，可能导致下游读取错误。修复后统一布局。
- **对你有什么影响**：多模态请求在 Rust server 上处理时更可靠，特别是 TP 多卡广播场景。

---

### 20. [Feat] rust-server: 每请求媒体字节预算可配置
- **代码层面**：`environ.py` 新增 `SGLANG_MM_RS_MAX_REQUEST_MB = EnvInt(None)`。`rust/sglang-mm/src/driver.rs` 里 `MAX_REQUEST_BYTES` 改名 `DEFAULT_MAX_REQUEST_BYTES`，新增 `max_request_bytes()` 函数用 `OnceLock` 缓存环境变量解析结果：未设置为 1280 MiB，`0` 表示无总预算（只有单源 64 MiB 上限），非

---
> 🤖 Generated by [daily-llm-tracker](https://github.com/ball-out-of-tune/daily-llm-tracker)