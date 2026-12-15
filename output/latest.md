# 🚀 vLLM & SGLang 每日更新 — 2026-12-15

> 自动生成于 2026-12-15 20:51 UTC | AI 解读: ✅ 含代码解读

## vllm
## 💡 今日关键词

- **HiSparse（主机内存 KV 缓存）**：把稀疏注意力模型的 KV 缓存放在主机内存里，让单卡也能跑超长上下文。
  - **为什么社区在关注**：DeepSeek-V3.2、Hy4-flash 等稀疏注意力模型动辄几十万 token 上下文，显存根本放不下完整 KV。把 KV 卸载到主机内存、按 GPU 精确配置主机池大小，是"用内存换显存"的典型工程权衡，说明社区正在为超长上下文探路。
  - **对新手意味着什么**：如果你学推理系统，KV 缓存的分层存储（GPU HBM → 主机 DRAM → SSD）是未来几年的核心课题，值得投入。

- **ROCm / AMD 生态适配**：大量 commit 是 ROCm 专属的 bugfix 和性能优化（AITER、gfx942/gfx950、MI355X）。
  - **为什么社区在关注**：一天 20 个 commit 里近三分之一是 AMD 相关，说明 vLLM 正在把 AMD GPU 当一等公民对待，异构计算不再是"顺便支持"。
  - **对新手意味着什么**：如果你手边只有 AMD 卡，或想进入国产/非 NVIDIA 加速卡生态，这是低竞争高需求的赛道。

- **DCP（Decode Context Parallel）与 ShardQ**：把长上下文解码时的 KV 按序列维度切分到多张卡上，ShardQ 是 query 分片的优化路径。
  - **为什么社区在关注**：长上下文推理的并行策略越来越细（TP/PP/DP 之外还有 CP），多个 commit 在修 DCP 路径上的崩溃和兼容性，说明这套机制正在被真实生产环境打磨。
  - **对新手意味着什么**：分布式推理不只是"多卡跑一个模型"，理解序列并行能让你在长上下文场景里脱颖而出。

- **投机解码 × 水印**：让带水印的生成也能配合投机解码（speculative decoding）加速。
  - **为什么社区在关注**：水印（内容溯源）和投机解码（加速）原本互相冲突，这次让"贪心草稿"也能安全地配合水印，说明合规与性能的平衡正在成为产品级需求。
  - **对新手意味着什么**：AI 内容溯源是监管热点，懂"生成算法 + 水印协议"的工程师很稀缺。

- **多模态模型适配流水线**：Llama 4、Clipstral（Mistral 多模态嵌入）等新模型接连接入，且都带 GPU 端归一化融合开关。
  - **为什么社区在关注**：模型适配已经形成标准化流水线（processor → 视觉塔 → 归一化融合），新模型接入速度越来越快。
  - **对新手意味着什么**：学会"读一个 HF 模型 → 写 vLLM 适配"是能直接变现的技能。

## 🧪 重要知识点 & 动手实验

- **知识点 1：投机解码（Speculative Decoding）**
  - **是什么**：先用一个"小模型/草稿"快速猜几个 token，再用大模型一次性验证，猜对就白赚速度。
  - **为什么重要**：这是当前 LLM 推理加速的主流手段。不懂它，你调 `--speculative-config` 时看到的 `acceptance rate`、`num_speculative_tokens` 全是天书，还会踩"草稿模型和目标模型 tokenizer 不一致导致输出乱码"的坑。
  - **动手试试**：
    ```bash
    # 用 vLLM 跑一个带 MTP 投机解码的模型（需要支持 MTP 的模型）
    vllm serve deepseek-ai/DeepSeek-V3.2 \
      --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
      --max-model-len 4096
    # 另开终端
    curl http://localhost:8000/v1/completions \
      -H "Content-Type: application/json" \
      -d '{"model":"deepseek-ai/DeepSeek-V3.2","prompt":"Hello","max_tokens":50}'
    ```
    观察服务端日志里的 `acceptance rate`（接受率）。
  - **预期结果**：日志中出现 `Speculative decoding` 相关指标，接受率通常 0.5~0.9。接受率越高加速越明显；如果接近 0，说明草稿质量差或配置错了。

- **知识点 2：KV 缓存与主机内存卸载（HiSparse）**
  - **是什么**：注意力计算时要反复读取历史 token 的 Key/Value 向量，这些向量叫 KV 缓存。上下文越长缓存越大，HiSparse 把它放到主机内存，按需搬运。
  - **为什么重要**：这是"显存不够但上下文要长"的标准解法。不懂 KV 缓存，你会误以为 `--max-model-len` 随便设，结果 OOM 报错看不懂；也会不理解为什么 `--gpu-memory-utilization` 调高反而可能启动失败。
  - **动手试试**：
    ```bash
    # 先看显存和 KV 缓存的关系：故意设一个超大上下文
    vllm serve Qwen/Qwen2.5-0.5B-Instruct --max-model-len 32768
    # 观察启动日志里的 "GPU KV cache size: X tokens" 和 "Maximum concurrency"
    ```
    再对比 `--max-model-len 2048`，看两个数字如何变化。
  - **预期结果**：`max-model-len` 越大，KV 缓存能容纳的 token 数越少、并发数越低。你会直观看到"上下文长度"和"并发能力"在抢显存。

- **知识点 3：分布式通信中的 ZMQ 地址解析（网络工具）**
  - **是什么**：vLLM 多进程/多机通信用 ZeroMQ，地址形如 `tcp://127.0.0.1:5555`。`split_zmq_path` 负责把它拆成 scheme/host/port。
  - **为什么重要**：Commit 5 修的是 `tcp://host:0`（端口 0 = 让系统分配临时端口）在 urllib3 < 2 下被误判为"没端口"的 bug。这类解析 bug 会导致多机部署时莫名其妙连不上，且极难排查——因为本地单机测试永远复现不了。
  - **动手试试**：
    ```python
    # 在 vllm 仓库根目录运行
    python -c "
    from vllm.utils.network_utils import split_zmq_path
    print(split_zmq_path('tcp://127.0.0.1:5555'))
    print(split_zmq_path('tcp://10.0.0.1:0'))   # 端口 0 应返回 '0'
    print(split_zmq_path('ipc:///tmp/foo'))
    "
    ```
  - **预期结果**：分别输出 `('tcp', '127.0.0.1', '5555')`、`('tcp', '10.0.0.1', '0')`、`('ipc', '/tmp/foo', '')`。如果第三个参数是空串而不是 `'0'`，说明你的 urllib3 版本触发了旧 bug。

- **知识点 4：多模态处理中的 GPU 端归一化融合**
  - **是什么**：图像进模型前要归一化（减均值除方差）。传统做法在 CPU 上做，慢；`mm_device_do_normalize` 把它挪到 GPU 上并和后续算子融合。
  - **为什么重要**：Commit 2 让 Llama 4 支持这个开关，并写了测试验证"视觉塔收到的 tile 和 HF processor 产出的逐位一致"。不懂这个，你会以为"开了融合一定更快"，结果遇到精度下降——融合会改变浮点运算顺序。
  - **动手试试**：
    ```bash
    # 对比开关前后，跑 Llama 4 视觉输入一致性测试
    pytest tests/models/multimodal/generation/test_llama4.py -k "mm_device_do_normalize" -v
    ```
    如果没下载模型，先看测试代码里 `_record_vision_inputs` 如何用 hook 抓取视觉塔输入。
  - **预期结果**：两个参数化用例（True/False）都通过，说明无论是否融合，视觉塔输入与 HF 参考实现一致。

- **知识点 5：DCP（Decode Context Parallel）与 ShardQ 的坑**
  - **是什么**：长上下文解码时，把 KV 序列切成多份放不同 GPU，每张卡只算自己那份，最后合并结果。ShardQ 进一步把 query 也切分。
  - **为什么重要**：Commit 11 修的是"DCP + 共享 indexer 层"组合下 ShardQ 崩溃，Commit 12 修的是 HiSparse 下 ShardQ 的 top-k 行丢失。这两个 bug 都只在"多卡 + 长上下文 + 特殊模型结构"同时出现时才触发——这正是生产环境的常态。
  - **动手试试**：
    ```bash
    # 跑稀疏 MLA 后端的 ShardQ 相关测试，看它如何构造混合 decode/shard 行
    pytest tests/v1/attention/test_sparse_mla_backends.py \
      -k "shares_shardq_rows" -v
    ```
    读测试里的 `decode_rows` 和 `shard_rows` 构造逻辑，理解"哪些 token 属于 decode、哪些属于 shard"。
  - **预期结果**：参数化用例全部通过。你会看到测试注释明确写着"every layer of the group must reuse both conversions"——这就是修复的核心断言。

## 🔥 重要更新

- **Commit 3（HiSparse 进入稀疏注意力 recipe）**：DeepSeek-V3.2、Hy4-flash 等模型的一键 recipe 新增 HiSparse 选项，按 H100/H200/B200 等硬件精确配置主机池大小（161GB~2091GB）。这意味着超长上下文部署从"手动调参"变成"开箱即用"。
- **Commit 8（水印 × 贪心投机解码）**：默认的贪心草稿现在可以配合任意水印算法，水印强度不打折。这是合规生成与推理加速首次真正和解。
- **Commit 19（新增 Clipstral 模型）**：Mistral 的多模态嵌入模型（文本/图像/视频）正式接入 vLLM pooling，补齐了多模态检索生态。
- **Commit 1（KVConnector 封装重构）**：把 KVCacheManager 的内部结构（`block_pool` 等）藏到接口后面，测试从 910 行大幅精简。这是典型的"为未来扩展铺路"重构，后续 KV 卸载/共享功能会更容易实现。

## 📋 逐条解读

### 1. [Core][KVConnector] Encapsulate KVCacheManager and KVCacheBlocks internals (#74533)
- **代码层面**：改的是 `tests/` 下多个测试文件（`test_store.py`、`test_partial_prefix_cache_hits.py`、`test_aux_objects.py`）。原来测试里直接构造 `SimpleNamespace(block_pool=..., coordinator=...)` 去模拟 KV 管理器内部结构，现在改成只暴露 `group_block_sizes`、`has_cached_block`、`free_blocks` 等高层接口。核心是"测试不再依赖内部实现细节"。
- **新手概念课堂**：就像你去餐厅点菜，以前要告诉厨房"用哪个锅、几号灶、火候多少"，现在只需说"来份宫保鸡丁"。厨房内部怎么改，你都不用管——这就是"封装"。
- **对你有什么影响**：普通用户无感知。但如果你写自定义 KVConnector 插件，接口更稳定了，升级 vLLM 时不容易被内部改动搞崩。

### 2. [MM] Support mm_device_do_normalize for Llama 4 (#73302)
- **代码层面**：新增测试文件 `tests/models/multimodal/generation/test_llama4.py`，用 forward pre-hook 抓取 `vision_model.patch_embedding` 的输入，和 HF `image_processor` 的输出逐位对比；文档 `mm_processing.md` 的模型表里加了 `llama-4` 一行。
- **新手概念课堂**：图像归一化就像"把照片调成标准尺寸和亮度再给模型看"。以前在 CPU 上慢慢调，现在直接让 GPU 在搬运数据时顺手调好——但得验证调完的照片和原来一模一样，否则模型识别会偏。
- **对你有什么影响**：用 Llama 4 做多模态推理时，可以开 `mm_device_do_normalize` 提速，且官方保证精度不变。

### 3. [Recipe] Offer HiSparse on sparse-attention recipes (#74702)
- **代码层面**：改的是 `recipes/models/` 下的 YAML 文件（DeepSeek-V3.2-Exp、DeepSeek-V3.2、Hy4-flash）。新增 `hisparse` feature 定义：`--max-model-len 163840`（或 1048576）、`kv_connector: HiSparseConnector`，并按硬件给 `host_pool_gib` 覆盖值（H100: 161, H200: 344, B200: 805, B300: 2091 等）。
- **新手概念课堂**：recipe 就像"菜谱"——告诉部署工具这道菜需要哪些调料（参数）。HiSparse 这道菜的核心是"把 KV 缓存这口大锅搬到主机内存"，而不同灶台（GPU 型号）能搬多少不一样，所以每台灶给了不同的锅容量。
- **对你有什么影响**：部署 DeepSeek-V3.2 等模型跑 16 万 token 上下文时，直接选 recipe 里的 HiSparse 选项即可，不用自己算主机内存。

### 4. [Recipe][ROCm] Qwen3.8-Flash-Next: prefill CUDA graphs to 16384 tokens on MI355X (#72942)
- **代码层面**：只改了 `recipes/models/Qwen/Qwen3.8-Flash-Next.yaml` 的 `guide` 文档段落，加了 `--compilation-config '{"max_prefill_cudagraph_capture_tokens": 16384}'` 的用法和 MI355X 上的实测数据表。
- **新手概念课堂**：CUDA Graph 像"录播"——把一串 GPU 操作录下来，之后直接回放，省去每次启动的调度开销。prefill 阶段以前只录小批量，现在录到 16384 token，多轮对话里"短 prefill + 缓存前缀"的场景就能回放。
- **对你有什么影响**：在 MI355X 上用 Qwen3.8-Flash-Next 做多轮 agent 对话，加这个 flag 可提升约 6% 吞吐、降低 TTFT，但启动慢 50 秒、占约 16GB KV 缓存。

### 5. [Bugfix] Accept port 0 in split_zmq_path with urllib3 < 2 (#72368)
- **代码层面**：改 `vllm/utils/network_utils.py` 的 `split_zmq_path`：当 scheme 是 `tcp` 且 `parsed.port is None` 时，用 `urlsplit(path).port == 0` 兜底判断，把端口补成 `"0"`。测试新增 `tcp://10.0.0.1:0`、`tcp://[::1]:0` 用例，并加了一个反例 `tcp://127.0.0.1/path:0`（`:0` 在路径里不算端口）。
- **新手概念课堂**：端口 0 就像"随便给我个空座位号"，由系统分配。但旧版 urllib3 把"座位号 0"误读成"没给座位号"，导致解析失败。修复方式是换个更靠谱的解析器确认一下。
- **对你有什么影响**：多机部署时用 `tcp://host:0` 让系统自动选端口的写法，在旧依赖环境下不再报错。

### 6. [ROCm][Bugfix] Fix non-power-of-two sparse MLA split-K reduction (#61774)
- **代码层面**：改 `tests/kernels/attention/test_rocm_triton_attn_dsv4.py`，新增 `_sparse_mla_reference` 参考实现和参数化测试（`num_splits` 取 1/3/32，覆盖非 2 的幂），并在 launch 参数里加 `COMB_BLOCK=HEAD_DIM`。
- **新手概念课堂**：split-K 是把一次大矩阵乘拆成 K 份并行算再合并。当份数不是 2 的幂（如 3 份）时，合并逻辑容易写错——就像把 10 块蛋糕分给 3 个人，每人 3 块还剩 1 块，得有人多拿一块。这个 PR 就是修"多拿一块"的边界。
- **对你有什么影响**：在 ROCm 上跑 DeepSeek-V4 系稀疏 MLA 模型时，非 2 的幂 split 数不再算出错误结果。

### 7. [ROCm] ROCM_RDNA_ATTN: full builds for a window covering max_model_len (#68395)
- **代码层面**：改 `tests/kernels/attention/test_rocm_rdna_hip.py`，把 `variant_for` / `prefill_variant_for` 的调用参数从 `1` 改成 `HND`（KV layout 常量），新增 `test_window_covering_max_model_len_runs_kernels` 测试：Phi-4-mini 的 `sliding_window=262144` 超过 `max_model_len`，应视为全注意力，内核调用数 > 0 且 fallback 数为 0。
- **新手概念课堂**：滑窗注意力像"只看最近 N 个词"。如果窗口比整段文本还长，那等于"看全部"——这时应该走全注意力内核，而不是傻傻地按滑窗编译。这个 PR 确保这种边界情况不退化到慢路径。
- **对你有什么影响**：在 RDNA 显卡（如 gfx115x）上跑 Phi-4-mini 等"窗口超大"的模型时，不会悄悄 fallback 到 Triton 慢路径。

### 8. [Spec Decode][Watermarking] Allow watermarking with greedy drafts (#65961)
- **代码层面**：改的是 `docs/features/watermarking.md` 及配套代码（diff 被截断）。文档明确：贪心草稿（默认）下，草稿被接受当且仅当它等于"非投机水印解码会采样的 token"，因此水印强度不打折；`allow_target_only_watermarking` 只在 `"draft_sample_method": "probabilistic"` 时才有意义。`dual_key_gumbel` 在贪心草稿下保持逐 token 选 key。
- **新手概念课堂**：水印是在生成时偷偷改一点概率分布，让文字带上可检测的"指纹"。投机解码是用小模型猜 token 加速。以前两者冲突（猜的 token 没带指纹），现在设计成"只有猜得和带指纹版本完全一样才接受"，两全其美。
- **对你有什么影响**：开启投机解码加速的同时可以保留水印，不用二选一。

### 9. [Bugfix][ROCm][DeepSeek-V4.1] Fix the QX8B scratch test on gfx942 (#74682)
- **代码层面**：改 `tests/models/test_dsv41_mono_decode.py`，在 `test_index_qx_bytes_sit_last_in_the_scratch` 开头加 `if GFX942: pytest.skip("QX8B is gfx950-only")`。
- **新手概念课堂**：QX8B 是一种量化格式，只有 gfx950 架构的 GPU 硬件支持。测试在 gfx942 上跑必然失败——这不是代码 bug，是"用错了机器"。正确做法是跳过而非硬修。
- **对你有什么影响**：在 gfx942 上跑测试套件不再看到这个假失败。

### 10. [Bugfix][Frontend] Fix Unicode logprob offsets for echoed prompts (#70050)
- **代码层面**：新增 `tests/entrypoints/e2e/openai/completion/test_completion_unicode.py`（423 行），用自定义 tokenizer（含 normalizer/decoder/processor）构造 Unicode 场景，验证 `echo=True` 时 `logprobs.text_offset` 的偏移量正确。
- **新手概念课堂**：`text_offset` 告诉你"第 N 个 token 在返回文本的第几个字符"。Unicode 字符（如 emoji、中文）在 Python 里长度和字节数不一致，如果按字节算偏移就会错位——就像用尺子量布却按"根数"报数。
- **对你有什么影响**：用 `echo=True` + `logprobs` 做 prompt 分析时，含中文/emoji 的 prompt 偏移量不再错乱。

### 11. [Bugfix][DSv3.2] Fix DCP ShardQ crash and keep shared indexer layers on DCP path (#69465)
- **代码层面**：改 `vllm/models/deepseek_v32/attention.py`。`shardq_eligible` 条件加上 `decode_context_parallel_size == 1 or not skip_topk_layers`；`_sparse_indexer_and_attn` 里当 `shardq.gathered_context` 非空时，先对 decode 之后的 token 调 `do_kv_cache_update`；`_forward_sparse_mqa` 里 DCP 下若 `gathered_context` 存在则跳过 `query_gather`。
- **新手概念课堂**：DCP 把长序列切到多卡，ShardQ 再把 query 也切。两者叠加时，"谁负责把新 token 写进 KV 缓存"和"要不要 gather query"会打架。这个修复明确了分工：ShardQ 步骤自己写 KV、自己换 query，不走老路径。
- **对你有什么影响**：用 DeepSeek-V3.2 + DCP 长上下文部署时，不再崩溃。

### 12. [Bugfix][HiSparse] Keep decode top-k rows across ShardQ's token-sharded call (#73601)
- **代码层面**：改 `tests/v1/attention/test_sparse_mla_backends.py` 等多处测试，给 `SimpleNamespace` 补 `topk_start=0` 字段；新增 `test_sparse_mla_index_group_shares_shardq_rows_after_decode_rows`，参数化 `hisparse`/`mixed`/`return_valid_counts`/`shard_fits`，验证 ShardQ 行在 decode 行之后的索引转换复用逻辑。
- **新手概念课堂**：稀疏注意力只算 top-k 个最相关的 token。ShardQ 把 token 切给不同卡，每张卡要自己算"我负责的 token 该看哪些 top-k"。如果 decode token 和 shard token 混在一起，索引转换容易串行——这个测试就是确保"各算各的，别串味"。
- **对你有什么影响**：HiSparse + ShardQ 组合下解码结果正确，不再丢 top-k 行。

### 13. [ROCm][Perf][MLA] Fold the decode RoPE + KV-cache write into the AITER fused decode query (#65717)
- **代码层面**：改 `tests/v1/attention/test_mla_backends.py`，新增 `_kimi_decode_query_inputs`、`_unfused_padded_decode_query`、`_assert_fused_decode_query_close` 等辅助函数，对比"融合 AITER 内核"与"分步 unfused 实现"的输出，容差 `atol=2**-9`、bit 不一致率 < 1%。
- **新手概念课堂**：RoPE（旋转位置编码）给 token 加位置信息，KV 缓存写入是把算好的 K/V 存起来。以前这两步分开做，现在塞进一个融合内核一次搞定——像把"切菜"和"下锅"合并成一个动作，省一次开火。
- **对你有什么影响**：在 ROCm + AITER 上跑 Kimi-K2 等 MLA 模型，decode 阶段更快。

### 14. [Bugfix][Frontend] Treat null `chat_template_kwargs` as unset on every route (#74281)
- **代码层面**：改文档 `reasoning_outputs.md` 和多个测试（`test_custom_chat_template.py`、`test_launch_render.py` 等）。测试从"null 当作显式 False"改为"null 等同未设置，走模板默认"。移除了 `pytest.mark.skip_rust_frontend` 跳过标记。
- **新手概念课堂**：JSON 里 `null` 和"没传这个字段"语义不同。以前 vLLM 把 `{"enable_thinking": null}` 当成"用户明确关闭思考"，现在当成"用户没表态，按模板默认走"。就像点菜时"不要辣"和"没说要不要辣"是两回事。
- **对你有什么影响**：前端传 `chat_template_kwargs: {"enable_thinking": null}` 时，行为符合直觉（用模板默认），不再意外关闭思考模式。

### 15. [Bugfix][Pooling] Apply --default-chat-template-kwargs to the Jina reranker instruction (#74008)
- **代码层面**：改 `vllm/entrypoints/pooling/scoring/io_processor.py` 的 `get_request_factory_online`：若请求里显式有 `instruction` 字段就用请求值（即使是字面量 `"auto"` 也不回退），否则从 `renderer.resolve_chat_params(...)` 读服务器默认的 `instruction`。
- **新手概念课堂**：Jina reranker 需要一个"任务指令"告诉它怎么排序文档。以前只认请求里传的，服务器默认配置被忽略。修复后，请求没传时用服务器默认——但注意"用户明确传了 auto"不能被当成"没传"。
- **对你有什么影响**：用 `--default-chat-template-kwargs '{"instruction": "..."}'` 配置 Jina reranker 时，默认指令真正生效。

### 16. [Bugfix][Nemotron Shortcut] Drop the prebuilt launchers' runtime bit checks (#74566)
- **代码层面**：改 `tests/models/nemotron_shortcut/test_mixed_fast.py`，删掉 `test_sparse_decode_launcher_checks_once_and_raises_on_a_mismatch` 等测试，移除 `monkeypatch.setattr(mixed_fast, "_FMHA_CHECKED", [True])`。
- **新手概念课堂**：预编译的 kernel 启动器为了保险，第一次运行时会和 FlashInfer 官方实现逐位对比，不一致就报错。但这个检查本身有开销且只在首次触发，现在测试覆盖足够，决定去掉运行时检查——就像新车上路前做一次全面质检，之后就不再每次启动都质检。
- **对你有什么影响**：Nemotron Shortcut 模型首次推理少一次额外对比开销，启动略快。

### 17. [Doc] Note that --api-key does not cover the SageMaker LoRA /adapters routes (#67557)
- **代码层面**：只改 `docs/usage/security.md`，在"不需要认证的端点"列表里加上 `POST /adapters` 和 `DELETE /adapters/{adapter_name}`，并注明需要 `--enable-lora` + `VLLM_ALLOW_RUNTIME_LORA_UPDATING=True` 才存在；警告段落也补上这两个路由。
- **新手概念课堂**：`--api-key` 是门卫，但有些后门（SageMaker 兼容路由）门卫管不到。文档明确告诉你"这些门要自己加锁"——就像家里前门装了锁，但后门没装，得自己注意。
- **对你有什么影响**：如果你在生产环境开了动态 LoRA 加载，务必用反向代理或网络隔离保护 `/adapters` 路由，别只依赖 `--api-key`。

### 18. [ROCm][Perf][Attention] AITER gluon attention backend for Qwen3.8-27B (#65248)
- **代码层面**：新增测试 `tests/v1/attention/test_rocm_aiter_fa_gluon.py`（185 行），参数化测试 `pa_gluon_supports`（head 数、KV head 数、head size、KV dtype、shuffle 布局）和选择器逻辑。核心是 `ROCM_AITER_FA_GLUON` 后端在 gfx950 + shuffle KV 布局 + Qwen3.8 配置下被选中。
- **新手概念课堂**：Gluon 是 AMD AITER 库里的高性能注意力内核。它只对特定形状（如 24 heads / 4 KV heads / head_size 256）和特定硬件（gfx950）有效，所以需要一个"选择器"决定何时启用——就像专用工具只对特定螺丝好用。
- **对你有什么影响**：在 MI355X（gfx950）上跑 Qwen3.8-27B 且开启 shuffle KV 布局时，decode 自动走 Gluon 内核提速。

### 19. [Model] Add Clipstral (#74062)
- **代码层面**：改 `docs/design/mm_processing.md`（加 `mistral_contrastive` 一行）、`docs/models/pooling_models/embed.md`（加 `MistralContrastiveModel` 一行）、`examples/pooling/embed/vision_embedding_offline.py`（新增 `run_clipstral` 示例，演示文本/图像/视频嵌入）。
- **新手概念课堂**：Clipstral 是 Mistral 的多模态嵌入模型——把文本、图片、视频映射到同一个向量空间，方便做检索。就像给所有内容发"统一格式的身份证号"，相似内容号码相近。
- **对你有什么影响**：可以用 vLLM 直接部署 `mistralai/Mistral-Multimodal-Embed-1B` 做多模态检索/推荐。

### 20. [Refactor][EEP] Make weight transfer and standby group setup overridable (#72455)
- **代码层面**：改 `vllm/config/parallel.py`（NIXL 检查加 `not current_platform.is_out_of_tree()` 条件）和 `vllm/distributed/elastic_ep/elastic_execute.py`（把模块级函数 `batch_transfer_weights` 改成类方法 `_transfer_non_expert_weights`，便于子类覆盖）。
- **新手概念课堂**：Elastic EP 是"弹性专家并行"——训练/推理时动态增减 GPU 上的专家。权重需要在 GPU 间搬运，以前搬运逻辑写死，现在抽成可覆盖的方法，方便不同平台（如非 CUDA）用自己的通信方式。
- **对你有什么影响**：如果你在树外（out-of-tree）平台或自定义插件里扩展 Elastic EP，可以继承并覆盖权重搬运逻辑，不用改 vLLM 源码。

## sglang
## 💡 今日关键词

- **关键词：AMD/ROCm 异构适配（gfx950、AITER、HIP）**
  - **一句话通俗解释**：让同一套推理代码在 AMD 显卡上也能跑得又快又对，比如把 MoE 专家层的计算交给 AMD 专门的算子库。
  - **为什么社区在关注**：今天至少 3 个 commit（dspark 验证内核、Ergo MXFP4 检查点、HIP warp 数上限）都在修/开 AMD 路径，说明 SGLang 正把 AMD MI350 系列当成一等公民，异构计算不再是"顺便支持"。
  - **对新手意味着什么**：如果你在学 GPU 编程，Triton/HIP 的跨厂商差异（warp 是 64 lane 还是 32 lane、block_m 分块选择）是稀缺技能，能直接参与开源贡献。

- **关键词：投机解码 + 采样验证（Speculative Verification / DFLASH / DSPARK）**
  - **一句话通俗解释**：先让"小模型"快速猜几个 token，再由"大模型"一次性批量验证对不对，猜对就白赚速度。
  - **为什么社区在关注**：Commit 3 让 SynthID 水印能在投机验证路径上工作，Commit 1/11 涉及 DSPARK/DFLASH 的验证内核和默认参数，说明"投机解码要兼容所有采样特性"是当前主战场。
  - **对新手意味着什么**：投机解码是推理加速最热的方向之一，理解"接受/拒绝采样"和"分布一致性"是进入这个领域的门槛，值得动手写个玩具实现。

- **关键词：显存/内存分层管理（Layerwise Offload、HiCache、Auto Residency）**
  - **一句话通俗解释**：模型太大放不进显存时，把权重按层搬到 CPU 内存或磁盘，用的时候再搬回来，像"图书馆借书"。
  - **为什么社区在关注**：Commit 4/5 修的是"分层卸载的字节统计和驻留规划"，Commit 7 是 NPU 上的 HiCache 多机测试——显存永远是瓶颈，谁把搬运算得准谁就快。
  - **对新手意味着什么**：内存管理是推理系统的"隐形性能杀手"，学会读 `untyped_storage().nbytes()` 这类底层细节，能让你在优化时少踩大坑。

- **关键词：量化精度与混合精度（MXFP4、ModelSlim、W8A8）**
  - **一句话通俗解释**：把模型权重从 16 位压到 4 位/8 位，省显存省带宽，但要小心精度掉太多。
  - **为什么社区在关注**：Commit 2 启用 MXFP4 检查点，Commit 14 支持"gate/up 用不同精度"的混合量化，Commit 15 更新量化模型的准确率基线——量化是让大模型跑在消费级硬件上的关键。
  - **对新手意味着什么**：量化是"性价比"最高的优化手段，理解 block scale、E8M0、per-channel/per-tensor 的区别，是进入模型压缩领域的敲门砖。

- **关键词：安全与边界校验（chat template 注入、请求 ID 保留前缀）**
  - **一句话通俗解释**：防止客户端通过特殊请求"越权"，比如塞一个恶意 Jinja 模板或伪造健康检查请求。
  - **为什么社区在关注**：Commit 12 让 `--trust-request-chat-template` 在所有渲染路由生效，Commit 20 拒绝客户端伪造健康检查 rid——服务化部署后，安全边界比性能更致命。
  - **对新手意味着什么**：写服务端代码时，"默认拒绝、显式信任"是黄金法则，这类 commit 是学习如何设计安全 API 的好教材。

## 🧪 重要知识点 & 动手实验

- **知识点 1：投机解码中的"接受/拒绝采样"（Speculative Decoding Verification）**
  - **是什么**：小模型先猜 k 个 token，大模型对每个位置算出概率，用 `min(1, p_target/p_draft)` 的概率决定接受还是拒绝，拒绝时从修正分布重采样。
  - **为什么重要**：这是投机解码数学正确性的核心——如果接受规则写错，输出分布就不再等于大模型的真实分布，水印、logprob 全都会错。Commit 3 就是在保证"水印 + 投机验证"下分布仍正确。
  - **动手试试**：写一个 30 行的玩具验证器，对比"投机验证"和"直接采样"的分布是否一致：
    ```python
    import torch, collections
    torch.manual_seed(0)
    p_target = torch.tensor([0.1, 0.3, 0.4, 0.2])   # 大模型分布
    p_draft  = torch.tensor([0.2, 0.2, 0.3, 0.3])   # 小模型分布

    def speculative(p_t, p_d):
        # 从 draft 采样一个 token
        tok = torch.multinomial(p_d, 1).item()
        # 接受概率 min(1, p_t/p_d)
        accept = torch.rand(1).item() < min(1.0, (p_t[tok]/p_d[tok]).item())
        if accept:
            return tok
        # 拒绝：从 max(0, p_t - p_d) 归一化后的分布重采样
        resid = torch.clamp(p_t - p_d, min=0)
        resid = resid / resid.sum()
        return torch.multinomial(resid, 1).item()

    c_spec = collections.Counter(speculative(p_target, p_draft) for _ in range(20000))
    c_direct = collections.Counter(torch.multinomial(p_target, 1).item() for _ in range(20000))
    print("speculative:", [round(c_spec[i]/20000, 3) for i in range(4)])
    print("direct     :", [round(c_direct[i]/20000, 3) for i in range(4)])
    ```
  - **预期结果**：两组频率都接近 `[0.1, 0.3, 0.4, 0.2]`。如果只做"接受/拒绝"而不做残差重采样，分布会偏向 draft，你会看到偏差——这就理解了为什么 Commit 3 要仔细处理"bonus token 和 correction token"。

- **知识点 2：PyTorch 张量视图与存储（Storage）——为什么"分割的 QKV 只算一次"**
  - **是什么**：`tensor.untyped_storage()` 是底层内存块，多个 view（如 `fused[:n]`、`fused[n:2n]`）共享同一块 storage，`numel()*itemsize` 才是这个视图实际占用的字节。
  - **为什么重要**：Commit 5 修的就是"把三个 view 的 storage 大小各算一遍导致显存预算被高估 3 倍"。不懂这个，写内存统计代码会系统性多算，导致该 pin 的权重没 pin 住。
  - **动手试试**：
    ```python
    import torch
    fused = torch.zeros(24, 8)           # 24*8*4 = 768 字节
    q, k, v = fused[:8], fused[8:16], fused[16:]
    print("fused storage bytes:", fused.untyped_storage().nbytes())   # 768
    print("q storage bytes    :", q.untyped_storage().nbytes())       # 768（错！）
    print("q numel*itemsize   :", q.numel()*q.element_size())        # 256（对）
    # 正确统计三个 view 总占用：
    print("sum of views (正确):", sum(t.numel()*t.element_size() for t in (q,k,v)))  # 768
    ```
  - **预期结果**：`q.untyped_storage().nbytes()` 返回 768（整块 storage），而 `q.numel()*element_size()` 返回 256。你会明白 Commit 5 的 `tensor_bytes = tensor.numel() * dtype.itemsize` 为什么要这样写。

- **知识点 3：Triton 的 warp 数与 AMD/NVIDIA 差异**
  - **是什么**：Triton kernel 启动时 `num_warps` 参数决定每个 workgroup 有多少 warp；NVIDIA 一个 warp 32 线程、最多 32 warp；AMD 一个 warp 64 线程、最多 16 warp。超过上限会编译失败。
  - **为什么重要**：Commit 2 的 `_MAX_WARPS = 16 if is_hip() else 32` 就是硬编码了这个硬件差异。写跨平台 Triton kernel 不处理这个，在 AMD 上会直接报错。
  - **动手试试**：在 NVIDIA GPU 上跑一个最小 Triton kernel，故意设 `num_warps=64` 看报错：
    ```python
    import torch, triton, triton.language as tl

    @triton.jit
    def add_kernel(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        tl.store(y_ptr + offs, tl.load(x_ptr + offs, mask=mask) + 1, mask=mask)

    x = torch.arange(1024, device="cuda", dtype=torch.float32)
    y = torch.empty_like(x)
    add_kernel[(4,)](x, y, 1024, BLOCK=256, num_warps=64)  # 预期报错
    ```
  - **预期结果**：报 `num_warps must be a power of 2` 或超过硬件上限的编译错误；改成 `num_warps=8` 就通过。这让你理解为什么需要 `_MAX_WARPS` 这种平台判断。

- **知识点 4：环境变量 `setdefault` 与"尊重用户配置"**
  - **是什么**：`os.environ["X"] = "8"` 会无条件覆盖用户设置；`os.environ.setdefault("X", "8")` 只在用户没设置时才写入默认值。
  - **为什么重要**：Commit 6 把 `CUDA_DEVICE_MAX_CONNECTIONS` 从强制覆盖改成 `setdefault`。如果用户为了调试 NCCL 特意设了别的值，旧代码会悄悄改掉，导致难以排查的性能问题。
  - **动手试试**：
    ```bash
    python -c 'import os; os.environ["CUDA_DEVICE_MAX_CONNECTIONS"]="16"; os.environ.setdefault("CUDA_DEVICE_MAX_CONNECTIONS","8"); print(os.environ["CUDA_DEVICE_MAX_CONNECTIONS"])'
    # 输出 16（尊重用户）
    python -c 'import os; os.environ.setdefault("CUDA_DEVICE_MAX_CONNECTIONS","8"); print(os.environ["CUDA_DEVICE_MAX_CONNECTIONS"])'
    # 输出 8（用默认值）
    ```
  - **预期结果**：第一条输出 16，第二条输出 8。你会理解"默认值"和"强制值"的语义差别，以及为什么库代码应该用 `setdefault`。

- **知识点 5：MoE 的 ReLU² 专家与"每路由独立归一化"为什么不能融合进 GEMM epilogue**
  - **是什么**：Commit 2 里 Ergo 的专家是 `ReLU(x)²` 的 MLP，且每个专家输出要先做 RMSNorm 再按 top-k 权重求和。因为 RMSNorm 是非线性的，不能先求和再归一化，所以必须每个路由单独算一行。
  - **为什么重要**：这是 MoE 推理的经典陷阱——很多人以为 epilogue 里能顺手做 top-k 加权求和，但遇到非线性后处理就必须拆开。理解这一点能帮你读懂各种 MoE kernel 的"为什么这么设计"。
  - **动手试试**：
    ```python
    import torch
    torch.manual_seed(0)
    # 两个路由的输出
    r1 = torch.randn(4, 8)
    r2 = torch.randn(4, 8)
    w1, w2 = 0.6, 0.4
    def rms(x): return x / x.pow(2).mean(-1, keepdim=True).sqrt().clamp(min=1e-6)
    # 正确：先各自归一化再加权
    correct = w1*rms(r1) + w2*rms(r2)
    # 错误：先加权求和再归一化
    wrong = rms(w1*r1 + w2*r2)
    print("max diff:", (correct - wrong).abs().max().item())
    ```
  - **预期结果**：`max diff` 明显大于 0（约 0.1~0.5），说明两种顺序不等价。这就解释了 Commit 2 为什么要"每路由一行、用 stage-2 的求和当拷贝"。

## 🔥 重要更新

- **Commit 3（SynthID 水印支持投机验证）**：水印和投机解码过去互相排斥，现在 DFLASH/DSPARK/EAGLE 都能带水印，这对需要内容溯源的商用部署是里程碑。
- **Commit 20（拒绝客户端伪造健康检查 rid）**：一个安全修复——过去客户端可以用保留前缀的 rid 干扰调度器，现在只有服务端 mint 的 rid 才被承认，生产环境必须升级。
- **Commit 12（`--trust-request-chat-template` 全路由生效）**：之前只在部分路由校验，存在绕过风险；现在所有渲染 chat template 的入口统一把关，安全边界补齐。
- **Commit 13（LoRA 参数改名 `max_loras_per_batch` → `max_device_loras`，`max_loaded_loras` → `max_host_loras`）**：破坏性改名但语义更清晰（区分 GPU 槽位和 CPU 缓存），升级时需同步改启动脚本。

## 📋 逐条解读

### 1. [Fix] [AMD] dspark: Run the dspark draft block on the draft SWA verify kernel (#58364)
- **代码层面**：`triton_backend.py` 里把 `spec_algorithm.is_dflash()` 改成 `is_dflash_family()`，让 DSPARK 这类"DFLASH 家族"算法也走 AMD 上的 draft SWA 验证内核。
- **新手概念课堂**：SWA = Sliding Window Attention（滑动窗口注意力），只关注最近 N 个 token。draft 模型（小模型）验证时用专门的 kernel 更快，但之前只对 DFLASH 精确匹配开，DSPARK 漏了。
- **对你有什么影响**：AMD 用户跑 DSPARK 投机解码时不再走慢路径，速度提升且结果正确。

### 2. [Feat] [AMD] ergo: Enable ergo mxfp4 checkpoint with tep on gfx950 (#58301)
- **代码层面**：新增 `ergo_relu2_routes.py`，用 AITER 的两阶段 MoE 实现"每路由独立 ReLU² + RMSNorm"，并修正 Triton 的 `_MAX_WARPS` 在 AMD 上为 16。
- **新手概念课堂**：MXFP4 是一种 4 位浮点量化格式（带 E8M0 块缩放因子）；"两阶段 MoE"指先算 up 投影再算 down 投影，中间用 stage-2 的"求和"当拷贝技巧实现每路由一行。
- **对你有什么影响**：在 AMD gfx950 上能加载 Amazon Ergo 的 MXFP4 检查点并正确推理，之前会报错或结果错。

### 3. [Feat] sampling: Support watermarks in sampled speculative verification (#56417)
- **代码层面**：`synthid_triton.py` 增加 `.contiguous()` 保证输入连续；文档更新说明 DFLASH 也支持水印，且 `--speculative-use-rejection-sampling` 不再必需；新增 `CustomSpecAlgo.supports_watermark_block_verify()` 扩展点。
- **新手概念课堂**：水印（watermarking）是在采样时按密钥偏置 token 选择，让检测器能识别"这段文本是 AI 生成的"；投机验证必须保证水印后的分布仍被正确采样，否则水印失效。
- **对你有什么影响**：开启水印后可以用 DFLASH/EAGLE 投机加速，不再被迫关闭水印或关掉投机。

### 4. [Test] diffusion: Add residency planner tests and unpack the four-field layerwise tuning (#58166)
- **代码层面**：`auto_residency.py` 里 `layerwise_tuning_of` 回调返回值从 3 元组改成 4 元组（多解包一个字段），并新增大量单元测试覆盖驻留规划。
- **新手概念课堂**：驻留规划（residency planning）决定"这一层权重放 GPU、放 CPU 还是放磁盘"；四字段调优大概是 `(预取量, ?, 驻留策略, ?)`，多出的字段用于更细粒度控制。
- **对你有什么影响**：diffusion 模型（如 FLUX）的自动显存/内存分层更可预测，测试覆盖提升意味着回归 bug 更少。

### 5. [Fix] diffusion: Count split checkpoint views once in layerwise mapped bytes (#58179)
- **代码层面**：`layerwise_offload.py` 的 `_layer_byte_totals` 改用 `tensor.numel()*dtype.itemsize` 而非 `untyped_storage().nbytes()` 统计映射字节，避免共享 storage 的 view 被重复计算。
- **新手概念课堂**：见"知识点 2"——`untyped_storage()` 是整块内存，多个 view 共享它；统计单个 view 占用必须用 `numel()`。
- **对你有什么影响**：分层卸载时显存预算不再被高估 3 倍，能 pin 更多权重到 CPU，减少重复拷贝，推理更快。

### 6. [Fix] engine: Respect CUDA_DEVICE_MAX_CONNECTIONS at launch (#58257)
- **代码层面**：`engine.py` 把 `os.environ["CUDA_DEVICE_MAX_CONNECTIONS"] = "8"` 改成 `os.environ.setdefault(..., "8")`。
- **新手概念课堂**：见"知识点 4"——`setdefault` 只在变量未设置时写入，尊重用户显式配置。
- **对你有什么影响**：如果你为 NCCL 调试特意设了这个变量，SGLang 不再悄悄覆盖它，排查问题更容易。

### 7. [Test] [NPU] HiCache: add GLM-5.3 1P1D 16P DCP dummy case (#58444)
- **代码层面**：新增 NPU 多机测试文件，用 `--load-format dummy` + `--json-model-override-args` 缩小模型，在 1P1D（1 prefill + 1 decode）拓扑上验证 HiCache 的 L2/L3 缓存命中。
- **新手概念课堂**：1P1D 是"预填充-解码分离"部署；DCP = Decode Context Parallelism，把 decode 的 KV cache 切到多卡；dummy 权重是随机初始化，只测流程不测精度。
- **对你有什么影响**：华为 NPU 用户的 GLM-5.3 多机部署路径有了 CI 保障，回归问题能提前发现。

### 8. [Refactor] kernels: Consolidate registration, runtime dispatch and test matrices (#58085)
- **代码层面**：`kernels/ops/activation/__init__.py` 等大量文件用 `_register_op("group.name", backend)` 替代冗长的 `register_kernel(KernelSpec(...))`，并引入 `CUDA_OR_HIP`、`CUDA_SM12X` 等能力常量。
- **新手概念课堂**：kernel 注册表是"算子名 → 后端实现"的映射；集中注册让"有哪些算子、支持哪些硬件"可被程序检查，避免散落各处难以审计。
- **对你有什么影响**：贡献新 kernel 时写注册代码更简单；用户能通过注册表查某个算子是否支持自己的 GPU。

### 9. [Refactor] env: Share lazy readers and device diagnostics (#58086)
- **代码层面**：`environment_variables.mdx` 从 2562 行 HTML 表格大幅精简为 562 行，共享懒加载读取器和设备诊断逻辑。
- **新手概念课堂**：懒加载（lazy）指"用到时才读环境变量"，避免启动时一次性解析几百个变量；共享读取器让默认值和类型转换只有一处定义。
- **对你有什么影响**：环境变量文档更短更易读，且不同模块读同一变量不会出现不一致的默认值。

### 10. [Doc] cookbook: Add the Amazon Ergo agentic long-context section and refresh SemiAnalysis AgentX launches (#58439)
- **代码层面**：`Ergo.mdx` 新增"Agentic Long-Context Deployment"章节，引入 `AgentX` 组件和自动生成的 `ergo.jsx`（1043 行启动命令）。
- **新手概念课堂**：Agentic 长上下文指 coding agent 这类多轮工具调用场景，前缀会反复增长，需要 KV cache 复用 + 分层卸载 + 路由亲和。
- **对你有什么影响**：想部署 Ergo 跑 agent 场景，直接复制 cookbook 里的完整命令即可，不用自己拼参数。

### 11. [Test] scheduler: Build the components Scheduler stub tests exercise and drop the DFlash use_hc default (#58258)
- **代码层面**：`dflash.py` 删除 `use_hc = False` 类属性；测试不再用 `Scheduler.__new__` 手工 stub，而是构造真实 `ReasoningParser` 等组件。
- **新手概念课堂**：`__new__` 绕过 `__init__` 的 stub 测试很脆——一旦 `__init__` 新增依赖就会静默失效；改用真实组件更可靠但更慢。
- **对你有什么影响**：DFLASH 的 `use_hc` 不再有默认值，依赖它的代码需要显式设置，避免隐式行为。

### 12. [Fix] openai: Apply --trust-request-chat-template on every route that renders a chat template (#58285)
- **代码层面**：`serving_base.py` 新增 `request_chat_template_error()`，检查请求里的 `chat_template` 是否被允许（信任开关打开，或等于 `--default-chat-template-kwargs` 的值）；各路由在合并 kwargs 前先调用它。
- **新手概念课堂**：Jinja 模板是"用代码生成文本"的机制，客户端传自定义模板等于让服务器执行任意模板代码，是注入风险；"默认拒绝"是安全设计原则。
- **对你有什么影响**：之前某些路由可能绕过校验，现在统一拦截；如果你依赖客户端自定义模板，必须显式加 `--trust-request-chat-template`。

### 13. [Refactor] lora: Name the LoRA capacity flags after host and device memory (#58025)
- **代码层面**：`--max-loras-per-batch` 改名为 `--max-device-loras`，`--max-loaded-loras` 改名为 `--max-host-loras`，文档和 benchmark 脚本同步更新。
- **新手概念课堂**：LoRA 是"给冻结的大模型加小适配器"；设备端（GPU）槽位决定同批能混几个适配器，主机端（CPU）缓存决定内存里能存几个。
- **对你有什么影响**：启动脚本里的旧参数名会失效，升级时需要替换；新名字更直观地说明"这个限制管的是哪块内存"。

### 14. [Fix] [NPU] qwen3.5: Support ModelSlim mixed gate/up precision (#44364)
- **代码层面**：`modelslim.py` 新增 `should_split_merged_linear()`，当 checkpoint 里 gate 和 up 投影的量化方案不同时，不融合成一个大线性层而是拆开；日志加上层名方便排查。
- **新手概念课堂**：MoE/MLP 里 gate 和 up 常被融合成一个 `w13` 矩阵省 kernel 启动开销，但如果两者量化精度不同（比如一个 W8 一个 W4），融合会出错，必须拆开。
- **对你有什么影响**：NPU 上加载混合精度的 Qwen3.5 检查点不再报错或精度异常。

### 15. [Test] [NPU] qwen3.6-27b: update GPQA sampling config and accuracy baseline (#58277)
- **代码层面**：测试配置从 `temperature=0, max_tokens=81920` 改成 `temperature=1, top_p=0.95, max_tokens=131072`，准确率基线从 0.878 调到 0.854，并移除 `HCCL_DETERMINISTIC` 相关注释。
- **新手概念课堂**：GPQA 是高难度问答基准；`temperature=0` 是贪心解码（确定性），`temperature=1 + top_p` 是采样解码（更接近官方评测设置）。基线调整通常是因为评测设置变了。
- **对你有什么影响**：只是 CI 测试更新，普通用户无感知；但提示你对比模型准确率时要注意采样参数是否一致。

### 16. [Fix] mamba: Clear a state slot kept across a rematch that loses its COW source (#50631)
- **代码层面**：`mamba.py` 在 `finalize_match_result_in_cache` 里，当 rematch 丢失 COW 源时设置 `req.kv.mamba_needs_clear = req.kv.holds_mamba`；`finalize_load_back` 成功时若 host 命中且持有 mamba 状态则 `_adopt_loaded_state`。
- **新手概念课堂**：COW = Copy-On-Write，多请求共享同一 KV/mamba 状态，写时才复制；如果共享源被驱逐，保留的槽位里是脏数据，必须先清零再写。
- **对你有什么影响**：Mamba 架构模型（如某些混合模型）在多请求并发 + 缓存驱逐场景下不再产生错误的输出。

### 17. [Doc] cookbook: Fix DiffusionGemma JSX tables and frontmatter (#58254)
- **代码层面**：`DiffusionGemma.mdx` 把 markdown 表格改成 JSX `<table>`（Docusaurus 渲染需要），frontmatter 的 `metatags.description` 改成顶层 `description`。
- **新手概念课堂**：Docusaurus/MDX 里 markdown 表格和 JSX 表格行为不同，嵌套在组件里时 markdown 表格可能不渲染；frontmatter 字段名必须匹配 schema。
- **对你有什么影响**：只是文档修复，页面能正常显示表格了。

### 18. [Doc] cookbook: Update Clef install and Docker image to released builds (#58252)
- **代码层面**：`clef.mdx` 删除 nightly wheel 安装说明，改为"用 `sglang>=0.5.22` + 安装指南"；docker 镜像从 `dev-clef` 改成 `latest`。
- **新手概念课堂**：nightly 构建是"每天从主分支打的包"，不稳定；正式发布后应该引导用户用稳定版。
- **对你有什么影响**：按 cookbook 部署 Clef 时用稳定镜像，不再依赖特定 nightly 构建。

### 19. [Doc] cookbook: Clean up Zaya1.5 Docker image and placeholder config (#58251)
- **代码层面**：`zaya1.5.jsx` 删除 `HF_TOKEN` 占位符、改 docker 镜像为 `dev`，并加 `runModes` 让 mi355x 只显示 python 模式。
- **新手概念课堂**：cookbook 的 placeholder 是启动命令里的可替换变量；不需要 HF token 的模型不该显示 token 输入框，减少用户困惑。
- **对你有什么影响**：部署 Zaya1.5 时界面更简洁，AMD 用户不会被误导去用不支持的 docker 模式。

### 20. [Fix] tokenizer_manager: Refuse client rids that carry the health-check prefix (#58159)
- **代码层面**：`http_server.py` 用 `tokenizer_manager.create_health_check_rid()` 生成 rid；`tokenizer_manager.py` 新增 `HealthCheckRids` 类，只承认服务端 mint 的带前缀 rid，客户端伪造的会被拒绝。
- **新手概念课堂**：rid = request id；健康检查请求有保留前缀，调度器看到前缀会"跳过排队、直接确认"，如果客户端能伪造，就能插队或干扰调度。
- **对你有什么影响**：安全修复——恶意客户端无法再用伪造 rid 干扰服务；正常客户端请求不受影响。

---
> 🤖 Generated by [daily-llm-tracker](https://github.com/ball-out-of-tune/daily-llm-tracker)