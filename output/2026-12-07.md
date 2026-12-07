# 🚀 vLLM & SGLang 每日更新 — 2026-12-07

> 自动生成于 2026-12-07 10:29 UTC | AI 解读: ✅ 含代码解读

## vllm
## 💡 今日关键词

- **KV Cache 传输与卸载（KV Connector / Offloading）**
  - 一句话通俗解释：把已经算好的"注意力缓存"（KV Cache）在 GPU、CPU、磁盘、其他机器之间搬来搬去，让 Prefill 和 Decode 分工、让长上下文能复用。
  - 为什么社区在关注：今天 20 个 commit 里有 5 个（#71196、#71862、#71195、#71493、#59410）都在改 KV Connector，说明 PD 分离、KV 复用已经从"能用"进入"安全 + 性能"的深水区。
  - 对新手意味着什么：KV Cache 管理是当前推理引擎最核心的工程战场之一，懂 block 布局、canonical 校验、offload key 生成，是进入 vLLM 核心开发的捷径。

- **异构硬件适配（ROCm / XPU / AITER）**
  - 一句话通俗解释：同一份代码要跑在 NVIDIA、AMD、Intel 的 GPU 上，需要为每家写专门的 kernel 和容错逻辑。
  - 为什么社区在关注：#69700（AMD AITER FlyDSL top-k）、#71195（ROCm 页对齐 padding）、#71475（XPU 测试容差）说明 vLLM 正在系统性"去 NVIDIA 中心化"。
  - 对新手意味着什么：如果你会写 Triton/HIP/CUDA kernel，或者懂某家硬件的内存对齐细节，这是非常稀缺的技能。

- **多模态（MM）处理流水线**
  - 一句话通俗解释：图片、音频、视频进入模型前要做解码、归一化、切块，这些步骤现在越来越多地放到 GPU 上做。
  - 为什么社区在关注：#71612（DeepSeek-OCR 设备端归一化）、#69223（Phi-4 视觉编码器 CUDA Graph）、#71298（GLM-ASR 打包变长音频）、#72071（多声道音频预算）——多模态是当前模型能力扩张的主战场。
  - 对新手意味着什么：多模态预处理是"脏活累活"，但正是这些细节决定吞吐。会写 processor、懂 FusedMMInputNorm，很容易做出可被合并的贡献。

- **权重热更新 / 直接重载（Direct Reload）**
  - 一句话通俗解释：模型服务不停机，直接把新训练的权重写进正在运行的模型里。
  - 为什么社区在关注：#71542、#71546、#71555 三个 commit 都在改 Nemotron Shortcut 和 reload 逻辑，说明"训练-推理一体化"（RLHF、在线微调）是真实生产需求。
  - 对新手意味着什么：懂 CUDA Graph 与权重地址不变的关系、懂 shared weights，是理解在线学习系统的关键。

- **调度器正确性（Scheduler Bugfix）**
  - 一句话通俗解释：调度器决定"这一轮跑哪些请求的哪些 token"，一个引用计数没释放就会导致缓存饿死。
  - 为什么社区在关注：#70242、#59410、#71228 都是"缓存/抢占/释放"时序 bug，这类 bug 极难复现，是高价值贡献区。
  - 对新手意味着什么：读调度器测试（如 `test_scheduler.py`）是学习 vLLM 内部状态机最好的教材。

---

## 🧪 重要知识点 & 动手实验

### 知识点 1：KV Connector 的 "canonical KV" 契约（分布式 / 缓存安全）

- **是什么**：当 KV 块从别的实例（Mooncake 的 P/D 分离）或 CPU 池搬回来时，vLLM 默认"不知道这些字节是不是本引擎自己写出来的"。`canonical_kv=true` 是运维人员的一个"我保证"声明：这些块是规范的，attention backend 可以放心走快路径（如 AITER sparse MLA、FP8 KV cache）。
- **为什么重要**：如果不声明却走了快路径，可能读到"外来字节"导致数值错误甚至崩溃；反过来，如果永远保守，就用不了高性能 kernel。这是一个典型的"性能 vs 安全"的显式契约设计。注意测试里 `{"canonical_kv": "false"}`（字符串）不算 opt-in——只认 JSON 的 `true`，这是防御式编程。
- **动手试试**：
  ```bash
  # 起一个 Mooncake 消费者，观察 canonical_kv 开关对配置解析的影响
  python - <<'EOF'
  from vllm.config import KVTransferConfig
  from vllm.distributed.kv_transfer.kv_connector.utils import kv_connector_may_load_foreign_kv
  # 需要构造一个 vllm_config，这里只演示 extra_config 的解析语义
  for extra in (None, {"canonical_kv": True}, {"canonical_kv": "true"}):
      cfg = KVTransferConfig(kv_connector="MooncakeConnector",
                             kv_role="kv_consumer",
                             kv_connector_extra_config=extra or {})
      print(extra, "->", cfg.kv_connector_extra_config.get("canonical_kv"))
  EOF
  ```
- **预期结果**：只有 `True` 被识别为声明；字符串 `"true"` 保持原样，不会被当作布尔真。你会理解"配置解析严格性"为什么是安全边界。

### 知识点 2：ROCm 页对齐导致的"尾部 padding"容错（硬件适配）

- **是什么**：ROCm 会把共享显存分配向上对齐到页边界，于是 `storage.nbytes()` 可能比 `num_blocks * block_stride` 大一点（比如多 512 字节）。旧代码要求严格相等，于是误判"不是 block-major 布局"。
- **为什么重要**：P（prefill）和 D（decode）两个 rank 如果对布局判断不一致，KV 传输就会错位——这是最难查的一类 bug。修复方式是容忍 `0 <= tail < block_stride`，与 NIXL 的做法对齐。
- **动手试试**：
  ```python
  # 模拟：一个被页对齐撑大的 storage
  num_blocks, packed_row, tail = 4, 1024, 512
  raw = torch.zeros(num_blocks * packed_row + tail, dtype=torch.uint8)
  backing = raw[: num_blocks * packed_row].view(num_blocks, packed_row)
  block_stride = backing.stride(0) * backing.element_size()
  tail_bytes = raw.nbytes() - num_blocks * block_stride
  print("tail:", tail_bytes, "block_stride:", block_stride)
  print("block-major?", 0 <= tail_bytes < block_stride)  # True，旧逻辑会 False
  ```
- **预期结果**：打印 `tail: 512`，并判定为 block-major。你会明白为什么"精确相等"在异构硬件上是陷阱。

### 知识点 3：打包变长（packed varlen）注意力（性能优化 / 多模态）

- **是什么**：以前音频编码器按 `[batch, seq_len, hidden]` 处理，每段音频都要 padding 到最长；现在把多段音频首尾拼成 `[total_tokens, hidden]`，用 `cu_seqlens`（累积长度）告诉 kernel 每段的边界，`max_seqlen` 告诉它最长段。
- **为什么重要**：padding 是纯浪费的算力。变长打包能显著提升小批量、长度差异大的场景（音频、多图）吞吐，同时避免 padding token 污染 attention。
- **动手试试**：
  ```python
  import torch
  # 三段音频，长度 3/5/2
  lens = torch.tensor([3, 5, 2])
  cu_seqlens = torch.nn.functional.pad(lens.cumsum(0), (1, 0))  # [0,3,8,10]
  total = int(cu_seqlens[-1])
  x = torch.randn(total, 8)  # 打包后的 token
  # 还原第 2 段（索引 1）
  start, end = int(cu_seqlens[1]), int(cu_seqlens[2])
  seg2 = x[start:end]
  print("cu_seqlens:", cu_seqlens.tolist(), "seg2 shape:", seg2.shape)
  ```
- **预期结果**：`cu_seqlens: [0, 3, 8, 10]`，`seg2 shape: torch.Size([5, 8])`。这就是 FlashAttention varlen 接口的核心索引方式。

### 知识点 4：多声道音频的"解码预算"核算（多模态 / 内存安全）

- **是什么**：解码多声道 WAV 时，解码器先分配 `frames × channels` 的 PCM，再降混成单声道返回。原来的预算只统计了返回的单声道字节数，导致实际峰值内存被低估 N 倍。
- **为什么重要**：这是 DoS 攻击面——用户上传 8 声道文件，预算以为只占 1 份，实际占 8 份，可能打爆内存。修复是"按解码器实际分配量记账"。
- **动手试试**：
  ```python
  import numpy as np, soundfile as sf
  from io import BytesIO
  frames, ch, sr = 1600, 8, 16000
  data = np.full((frames, ch), 0.1, dtype=np.float32)
  buf = BytesIO(); sf.write(buf, data, sr, format="WAV", subtype="FLOAT")
  audio, sr = sf.read(BytesIO(buf.getvalue()), dtype="float32", always_2d=True)
  print("decoded bytes:", audio.nbytes, "mono bytes:", audio[:,0].nbytes)
  print("ratio:", audio.nbytes // audio[:,0].nbytes)
  ```
- **预期结果**：`ratio: 8`——预算必须乘上声道数。你会理解"资源计费要按峰值而非最终值"。

### 知识点 5：CUDA Graph 与 `gc_disable` 下的 `empty_cache` 补丁（编译 / 性能）

- **是什么**：`torch.cuda.graph.__enter__()` 内部会直接调用 backend 的 `empty_cache()`，而不是走 `torch.accelerator`。当 vLLM 开启 `gc_disable=True` 时，这个调用可能触发非预期行为（如 XPU 后端没有对应实现或行为不一致）。修复是进入 graph 上下文时临时把 `torch.<device_type>.empty_cache` 打成 no-op。
- **为什么重要**：CUDA Graph 捕获期间任何内存分配/释放都会破坏捕获。这类"第三方库内部偷偷调 API"的问题，是编译优化的经典坑。
- **动手试试**：
  ```python
  import torch
  from unittest.mock import patch
  with patch("torch.cuda.empty_cache", lambda *a, **k: None):
      print("empty_cache patched:", torch.cuda.empty_cache())  # None
  print("original restored:", torch.cuda.empty_cache)
  ```
- **预期结果**：上下文内返回 `None`，退出后恢复原函数。你会掌握"用 patch 隔离第三方副作用"的调试技巧。

---

## 🔥 重要更新

- **#71196 / #71862（canonical_kv opt-in）**：给 Mooncake 和 SimpleCPUOffload 加了显式的"规范 KV"声明开关，直接决定能否启用 AITER sparse MLA、FP8 KV 等快路径——影响 P/D 分离部署的性能上限与正确性边界。
- **#59410（Drain preemptions before V2 request updates）**：修复 KV Connector 在 V2 请求更新前未排空抢占事件的时序 bug，属于会导致偶发数据错乱的严重正确性问题。
- **#71542 / #71546（Direct Reload 与 Nemotron Shortcut refit）**：允许 draft-only 重载省略共享权重、允许桶化稀疏 refit，直接服务在线 RL/微调场景，是"训练-推理一体"的关键拼图。
- **#69223 / #71298（多模态编码器 CUDA Graph + 打包变长音频）**：两个大性能特性，分别把视觉编码器和音频编码器推向 graph 化与无 padding 化，多模态吞吐会有明显提升。

---

## 📋 逐条解读

### 1. [Rust Frontend][gRPC] Let the worker match stop strings for GrpcLlm (#71599)
- **代码层面**：`rust/src/llm/src/request.rs` 给 `GenerateRequest` 新增 `stop_strings: Option<StopStrings>` 字段，并导出 `StopStrings` 类型；文档 `token_in_token_out.md` 补充了前端/worker 谁负责匹配 stop string 的规则；`external_engine_smoke.rs` 补了 `stop_strings: None`。
- **新手概念课堂**：stop string 就像"说到这个词就闭嘴"。问题是：如果前端（Rust）和 worker（Python）各用各的 tokenizer，可能前端"看不到"worker 停下来的那个词。新设计让"有 tokenizer 的 worker 自己匹配、自己停"，前端只负责转发，避免跨 tokenizer 的不一致。
- **对你有什么影响**：用 `vllm-rs serve --remote-generation-url` 时，stop string 行为更可预期；但要求两端 tokenizer 和 `VLLM_MAX_STOP_STRINGS` 一致，否则 stop string 可能残留在输出里。

### 2. [KV Connector][Mooncake] Add opt-in canonical_kv for only_restores_canonical_kv (#71196)
- **代码层面**：`mooncake_connector.py` 新增类方法 `only_restores_canonical_kv()`，读 `kv_connector_extra_config.get("canonical_kv") is True`；新增工具函数 `kv_connector_may_load_foreign_kv()` 供 backend 查询；测试覆盖 `None`、`True`、字符串 `"false"` 三种情况。
- **新手概念课堂**：想象你从邻居家借了一箱"标准积木"，但你没法验证他是不是偷偷换了形状。`canonical_kv=true` 就是你对系统说"我保证是标准积木"，系统才敢用"快速拼装器"。
- **对你有什么影响**：P/D 分离部署时，若两端 build、dtype、block size、attention 配置完全一致，可以开启此开关获得更高性能；否则保持默认 `false` 更安全。

### 3. [KV Connector] Add opt-in canonical_kv to SimpleCPUOffloadConnector (#71862)
- **代码层面**：`simple_cpu_offload_connector.py` 实现 `only_restores_canonical_kv()`；文档 `kv_offloading_usage.md` 新增章节，说明仅默认 `cpu` 后端有效，`disk` 后端无效，且在 `MultiConnector` 中每个子连接器都必须声明。
- **新手概念课堂**：CPU offload 像"把不常用的书放到书架上层"，搬上搬下都是自己家的书，所以理论上都是规范的；但如果你用了 disk 后端（相当于借外部的书），就不能保证了。
- **对你有什么影响**：纯 CPU offload 用户可以放心开启以启用快路径；用了 `kv_offload_backend="disk"` 则开关无效，别误以为开了就生效。

### 4. [Bugfix][KV Connector][ROCm] Mooncake: tolerate padded KV storage when picking packed rows (#71195)
- **代码层面**：`register_kv_caches()` 中把 `tensor_blocks * block_stride == storage.nbytes()` 改为 `tail = storage.nbytes() - tensor_blocks * block_stride; 0 <= tail < block_stride`；测试参数化 `tail=0/512` 并调整 `packed_row`。
- **新手概念课堂**：ROCm 的显存分配器像"按整页发纸"，你要 1000 字节它给你 1024 字节。旧代码看到多出的 24 字节就以为"这不是我要的布局"，其实只是纸的边角料。
- **对你有什么影响**：在 MI300/MI325 等 ROCm 设备上跑 Mooncake P/D 分离，不再因页对齐误判布局导致 P/D 不一致。

### 5. [Bugfix][Model] Allow bucketed Nemotron Shortcut sparse refits (#71546)
- **代码层面**：`nemotron_shortcut/nvidia/model.py` 的 `check_sdsa_indexer_loaded()` 现在会检查 `weight_update_active()`（是否处于重载会话中）；测试改为通过 `collective_rpc` 在 worker 上执行 `start_reload`/`finish_reload`，验证会话内可接受部分桶。
- **新手概念课堂**：模型权重像"分批快递"，有的批次先到。以前系统要求"所有批次必须同时到齐"，现在允许"先到的先装，装完再校验"。
- **对你有什么影响**：用 Nemotron Shortcut 做在线权重更新时，可以分桶 refit，不必一次性提交全部 indexer 权重。

### 6. [ROCm][Perf][gfx942] Use AITER's FlyDSL top-k for DSA indexer decode on gfx942 (#69700)
- **代码层面**：`vllm/_aiter_ops.py` 新增 `_GFX942_DSA_FLYDSL_MAX_DECODE_ROWS`、`_GFX942_DSA_FLYDSL_MIN_DECODE_SEQ_LEN` 及 `is_gfx942_dsa_decode_top_k_enabled()`；测试新增 `_force_aiter_dsa_decode_topk()` 强制开启 AITER 并拦截其默认路由，验证与 in-tree kernel 结果一致。
- **新手概念课堂**：top-k 像"从一万人里选前 2048 名"。AMD 的 AITER 库为 gfx942 写了专门的"选人算法"（FlyDSL），比通用实现快，但要保证选出来的人完全一样。
- **对你有什么影响**：在 MI300X/MI325X 上跑 DeepSeek-V3.2/GLM-5 的 DSA decode，indexer top-k 会走更快路径，且测试保证数值一致。

### 7. [Bugfix][Model Loader] Allow draft-only reloads with shared weights (#71542)
- **代码层面**：`reload/direct.py` 的 `_check_update_complete()` 从"必须加载所有参数"改为"必须加载模型自己拥有的参数"，排除被其他模型共享的 tensor 和 level-2 sleep 保留的参数；测试新增 `test_draft_update_only_requires_its_own_parameters`。
- **新手概念课堂**：投机解码里 draft 模型和 target 模型可能共享 embedding。以前 reload draft 时要求"连共享的 embedding 也要发一遍"，现在允许省略——因为那份权重属于 target，不该由 draft 负责。
- **对你有什么影响**：做投机解码 + 在线权重更新时，draft 更新包可以更小，不必重复发送共享权重。

### 8. [Feature] Let models opt into DCP groups spanning KV heads (#72222)
- **代码层面**：`config/parallel.py`（或相关配置校验）新增 `supports_multi_kv_head_dcp` 类属性检查；测试用 `MultiKVDCPTestModel(LlamaForCausalLM)` 注册并参数化验证 TP=16、KV heads=8 时 DCP=4/8 的合法性；文档 `context_parallel_deployment.md` 补充说明。
- **新手概念课堂**：DCP（Decode Context Parallel）是把 KV cache 沿序列切给多张卡。以前限制"每张卡至少分到一个 KV head"，现在模型可以声明"我的 attention kernel 支持跨 head 切"，于是 DCP 可以更大。
- **对你有什么影响**：out-of-tree GQA 模型作者可以通过设置 `supports_multi_kv_head_dcp = True` 解锁更大的 DCP，加速 decode；普通用户需要模型作者声明后才生效。

### 9. [Bugfix][LoRA] Reject tower/connecter LoRA with --mm-encoder-tp-mode data (#72348)
- **代码层面**：`config/lora.py` 的 `verify_with_model_config()` 新增检查：若 `enable_tower_connector_lora` 且 `mm_encoder_tp_mode == "data"`，抛 `ValueError`；文档 `lora.md` 补充说明。
- **新手概念课堂**：`mm_encoder_tp_mode=data` 是"每张卡处理不同的图片子集"，而 tower/connector LoRA 的映射是"覆盖整个 batch"。两者叠加会导致 LoRA 应用到错误的样本上，所以直接拒绝。
- **对你有什么影响**：同时开这两个选项会启动失败并给出明确报错，而不是静默出错。

### 10. [MM] Support mm_device_do_normalize for DeepSeek-OCR (#71612)
- **代码层面**：`deepseek_ocr.py` 的 processor 在 `mm_device_do_normalize=True` 时输出 `uint8` 原始像素，归一化交给 GPU 上的 `FusedMMInputNorm`；文档表格新增 `deepseek-ocr` 和 `unlimited-ocr`；测试对比 CPU 归一化与 `FusedMMInputNorm` 结果。
- **新手概念课堂**：图片归一化（减均值除方差）以前在 CPU 上做，慢且占内存。现在把"原始像素"直接传到 GPU，在 kernel 里顺手归一化，省一次 CPU 往返。
- **对你有什么影响**：DeepSeek-OCR / Unlimited-OCR 的多图推理会更快，且数值与 CPU 路径一致（有测试保证）。

### 11. [Feature][Model] Add ordered Nemotron Shortcut expert sums (#71555)
- **代码层面**：`nemotron_shortcut/nvidia/moe/experts.py` 新增 `select_mxfp8_experts()` 工厂，根据 `additional_config["nemotron_mxfp8_ordered_finalize"]` 或 `VLLM_BATCH_INVARIANT` 选择"有序 finalize"版本；测试参数化 `default/ordered/batch_invariant` 三种模式。
- **新手概念课堂**：MoE 里多个专家的输出要相加，浮点加法顺序不同结果会有微小差异。"有序求和"保证每次加法顺序固定，从而让相同输入得到逐位相同输出（batch invariant）。
- **对你有什么影响**：需要可复现性（如 RL 训练、回归测试）时，可开启 ordered finalize 获得确定性结果，代价是可能略慢。

### 12. [EC] Reuse ready producer CPU encodings after GPU cache misses (#71228)
- **代码层面**：`ec_connector/cpu/scheduler.py` 新增"发布已就绪 CPU entry"逻辑：GPU 缓存 miss 时，若 CPU 上已有相同 hash 的编码，直接发布而不重跑 encoder；文档 `ec_cpu_connector.md` 补充 pin/lease/eviction 语义；`test_scheduler.py` 新增约 600 行测试。
- **新手概念课堂**：多模态编码器算一次很贵。GPU 缓存满了会淘汰，但 CPU 上还留着一份。以前 miss 就重算，现在先看看 CPU 有没有现成的，有就直接用。
- **对你有什么影响**：encoder-only 的 EC P2P 生产者场景下，重复图片的编码延迟显著降低；但要注意 encoder cache reset 会使 CPU entry 失效。

### 13. [Bugfix][Scheduler] Free encoder cache hits on zero-token waiting skip (#70242)
- **代码层面**：`v1/core/scheduler.py` 在 `_reserve_prefill_lookahead` 把 `num_new_tokens` 缩到 0 时，把已从 `freeable` 取出的 encoder cache 命中重新释放（`free_encoder_input`）；测试 `test_waiting_skip_releases_encoder_cache_hits_on_lookahead_zero` 精确复现该时序。
- **新手概念课堂**：你从图书馆借了书（pin 住缓存），结果发现自己这轮不用了，但忘了还——后面的人就永远借不到。这个 bug 就是"忘了还书"导致缓存饿死。
- **对你有什么影响**：长上下文 + 多模态 + lookahead 调度场景下，不再出现"某张图片缓存被永久占住"导致的吞吐下降。

### 14. [Perf][KV Offload] Build offload keys on demand (#71493)
- **代码层面**：`offloading_connector/scheduler.py` 的 `RequestOffloadState.update_offload_keys()` 改为按需构建：只读取 `hashes_per_chunk - 1` 等必要索引，不再遍历整个 `block_hashes`；测试用 `CountingHashes` 断言只发生必要的 `__getitem__`。
- **新手概念课堂**：以前每次生成一个 offload key 都要把请求的所有 hash 扫一遍，O(n²)。现在只取需要的那一个，O(1)。
- **对你有什么影响**：长 prompt + KV offload 场景下，调度器 CPU 开销下降，尤其对高并发小请求友好。

### 15. [Bugfix][Compile] Patch backend empty_cache in CUDAGraphWrapper when gc_disable=True (#71735)
- **代码层面**：`compilation/cuda_graph.py` 在进入 graph 上下文时，额外 patch `torch.<device_type>.empty_cache` 为 no-op（此前只 patch 了 `torch.accelerator` 相关路径）。
- **新手概念课堂**：CUDA Graph 捕获期间，任何"释放显存"的调用都可能让捕获失败。`torch.cuda.graph.__enter__()` 内部偷偷调了 `empty_cache()`，需要把它也堵上。
- **对你有什么影响**：开启 `gc_disable=True` 时，XPU/CUDA Graph 捕获更稳定，不再因第三方库内部调用而失败。

### 16. [XPU][UT] Tolerate top-k near-ties in test_fp32_cache_state (#71475)
- **代码层面**：`test_hybrid.py` 的 `check_logprobs_close` 调用新增 `near_tie_tol=0.1`。
- **新手概念课堂**：HF 用 bf16 算 logits，vLLM 用 fp32 cache，两个几乎相等的候选可能排序互换。测试不该因此失败，所以给"近似平局"一个容差。
- **对你有什么影响**：仅测试层面，XPU CI 不再因浮点精度差异误报；也提醒你写数值测试时要考虑精度差异。

### 17. [Bugfix][KVConnector] Drain preemptions before V2 request updates (#59410)
- **代码层面**：`v1/core/scheduler.py` 在应用 V2 请求更新前，先处理完 pending 的 preemption 事件；`tests/v1/kv_connector/unit/utils.py` 新增 `DeferredReadConnector` 测试桩，模拟"块被复用后才读取已释放 KV"的场景。
- **新手概念课堂**：抢占（preemption）像"临时把某人请出房间"，如果不等他完全离开就重新分配房间，会撞车。这个 bug 就是"没等排空就更新"。
- **对你有什么影响**：高负载 + KV Connector 场景下，偶发的数据错乱/崩溃减少。

### 18. [MM][CG] Add encoder CUDA graph support for Phi-4-reasoning-vision (#69223)
- **代码层面**：`phi4_siglip` 加入 `vision_language_offline.py` 的模型列表；`test_vit_cudagraph.py` 新增 `_phi4siglip_dummy_hf_overrides` 和 `VitCudagraphTestConfig`，配置 `encoder_cudagraph_token_budgets=[3600, 7200]`；文档表格新增一行。
- **新手概念课堂**：视觉编码器（ViT）每次输入尺寸不同，难以用 CUDA Graph。vLLM 的做法是"按 token 预算分桶"（3600、7200），每个桶捕获一张 graph，输入落进哪个桶就走哪张。
- **对你有什么影响**：Phi-4-reasoning-vision 多图推理的 ViT 部分会更快，尤其批量稳定时。

### 19. [Perf] Packed varlen audio encoder for fixed-window transformer encoder (GLM-ASR) (#71298)
- **代码层面**：`glmasr.py` 的 encoder forward 从 `[batch, seq, hidden]` 改为 `[num_tokens, hidden]`，新增 `cu_seqlens`/`max_seqlen` 参数传给 `MMEncoderAttention`；移除 `_flatten_audio_features_by_length` 等 padding 辅助函数；引入 `async_tensor_h2d`。
- **新手概念课堂**：以前每段音频都 padding 到最长，短音频大量算力浪费在 padding 上。现在首尾拼接 + `cu_seqlens` 告诉 kernel 边界，零浪费。
- **对你有什么影响**：GLM-ASR 处理长短不一的音频批次时吞吐提升明显，尤其短音频多的场景。

### 20. [Bugfix][Multimodal] Count the multichannel audio decode in the request budget (#72071)
- **代码层面**：`multimodal/media/audio.py` 的 `_load_with_budget()` 改为 `mono=False` 解码，用 `audio[0].nbytes`（解码器实际分配量）记账，再手动降混为单声道返回；测试新增 `test_decoded_budget_counts_the_multichannel_decode` 和聚合测试。
- **新手概念课堂**：预算是"这次请求最多能用多少内存"。8 声道文件解码时先占 8 份内存再降混，旧代码只记了 1 份，等于预算被绕过 8 倍。
- **对你有什么影响**：上传多声道音频不再能绕过内存预算，服务端更抗 DoS；单声道用户无感知变化。

## sglang
## 💡 今日关键词

- **关键词：PD 分离（Prefill-Decode Disaggregation）内存预算**
  - 一句话解释：把"读 prompt 的 prefill 阶段"和"逐 token 生成的 decode 阶段"拆到不同机器/进程上跑，是当前大模型推理服务降本增效的主流架构。
  - 为什么社区在关注：Commit 2 专门修复了 PD decode 阶段"预分配槽位没被算进 mamba 内存预算"的问题，说明 PD 分离已经从"能跑"进入"内存账要算得分毫不差"的精细化阶段。
  - 对新手意味着什么：如果你只会单机推理，PD 分离是你迈向生产级推理服务的必经门槛；理解"预分配 / 预算 / 槽位"这些词，是读懂 vLLM/SGLang 调度代码的钥匙。

- **关键词：量化格式的"对齐与重排"（Marlin / FP8 / MXFP8）**
  - 一句话解释：把权重从一种存储布局"重新打包"成 GPU 内核最喜欢的布局，才能跑得快。
  - 为什么社区在关注：Commit 10、13、15 三个 commit 同时在做 FP8/MXFP8 权重的重排、对齐、以及"接受已量化输入"，说明量化已经从"支持某种格式"进化到"格式间的互操作与性能榨取"。
  - 对新手意味着什么：量化不再是调个 `--quantization fp8` 就完事，懂 block size、scale 布局、row-major/column-major，才能在面试和实战中脱颖而出。

- **关键词：国产硬件 / 异构后端适配（Ascend NPU）**
  - 一句话解释：让同一套推理框架能在华为昇腾等非 NVIDIA 芯片上跑起来并跑得快。
  - 为什么社区在关注：Commit 3、7、8、11 全是 NPU 相关（融合算子、DCP 校验、MTP 崩溃修复、Cookbook 实测数据），说明 SGLang 正在系统性补齐昇腾生态。
  - 对新手意味着什么：异构计算是明确的增量赛道，会 CUDA 又懂 NPU 适配的人才稀缺，现在入局正是时候。

- **关键词：Kernel 级"去 host 同步"（torch.compile 友好）**
  - 一句话解释：GPU 算完不要把结果搬回 CPU 再判断，否则会把流水线卡住。
  - 为什么社区在关注：Commit 16 专门让 varlen KDA prefill 在 `torch.compile` 下不再触发 host sync，这是"编译期图优化"能否生效的关键。
  - 对新手意味着什么：写 kernel 不只求"算对"，还要"不打断图"；`.item()`、`.tolist()` 这类小操作是性能杀手，值得养成敏感度。

- **关键词：RoPE 与 KV Cache 写入的融合**
  - 一句话解释：把"旋转位置编码"和"把 K/V 写进缓存"两步合成一个 kernel，少一次显存往返。
  - 为什么社区在关注：Commit 19 把 RoPE 的应用权和"是否融合写 KV"的决策权上收到 `RadixAttention`，是典型的"职责重构 + 性能优化"双赢改动。
  - 对新手意味着什么：理解 attention 层的数据流（q/k/v → RoPE → 写 cache → 算 attention），是读懂所有推理框架的通用地图。

---

## 🧪 重要知识点 & 动手实验

- **知识点 1：PD 分离下的内存预算核算（来自 Commit 2）**
  - **是什么**：推理引擎启动时要预估显存，把 KV cache、mamba 状态、投机解码草稿等逐项"记账"；PD 分离时 decode 端会预分配一批槽位，这些槽位也必须计入预算，否则会 OOM。
  - **为什么重要**：预算算少了 → 运行中 OOM 崩溃；算多了 → 可用 KV cache 变少、吞吐下降。不懂这套账，你调 `--mem-fraction-static` 永远只能靠试。
  - **动手试试**：先跑一个最简服务，观察启动日志里的内存分配明细：
    ```bash
    python -m sglang.launch_server \
      --model-path Qwen/Qwen2.5-0.5B-Instruct \
      --mem-fraction-static 0.6 \
      --log-level info 2>&1 | grep -iE "memory|kv cache|budget"
    ```
    然后对比把 `--mem-fraction-static` 改成 0.8 时的日志差异。
  - **预期结果**：你会看到 `KV Cache is allocated. #tokens: xxx, K size: ...` 之类的行；比例越大，能缓存的 token 数越多。理解这条日志，你就摸到了预算模型的入口。

- **知识点 2：KV cache 量化与 dtype 校验（来自 Commit 7、15）**
  - **是什么**：KV cache 可以存成 bf16/fp16，也可以量化成 fp8 来省一半显存；但并非所有 attention 路径都支持 fp8 KV，所以代码里要显式校验并报错。
  - **为什么重要**：不校验就会出现"静默算错"——输出乱码却不报错，排查成本极高。Commit 7 就是在 DCP 稀疏路径上补了这个 `NotImplementedError`。
  - **动手试试**：用一段最小代码感受 fp8 量化的精度损失：
    ```python
    import torch
    x = torch.randn(4, 8, dtype=torch.bfloat16)
    x_fp8 = x.to(torch.float8_e4m3fn)
    x_back = x_fp8.to(torch.bfloat16)
    print("max abs error:", (x - x_back).abs().max().item())
    print("relative error:", ((x - x_back).abs() / x.abs().clamp_min(1e-6)).mean().item())
    ```
  - **预期结果**：max abs error 通常在 0.01~0.1 量级（取决于数值范围）。你会直观感受到"量化省显存但损精度"，也就理解了为什么框架要严格校验哪些路径能用 fp8。

- **知识点 3：权重重排（repack）为什么能提速（来自 Commit 10、13）**
  - **是什么**：GPU 矩阵乘法内核（如 Marlin、Triton GMM）对权重的内存排布有特定偏好；把权重"重排"成内核喜欢的布局，能让访存更连续、更快。
  - **为什么重要**：同一份权重，布局不对可能慢 2~3 倍。Commit 10 把"按策略分支调用不同 repack 函数"统一成"传 block_size 参数"，既修 bug 又便于扩展。
  - **动手试试**：用 PyTorch 感受"连续 vs 非连续"对矩阵乘的影响：
    ```python
    import torch, time
    a = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    b_t = b.t().contiguous().t()  # 转置后再转置回来，布局变了
    def bench(x):
        torch.cuda.synchronize(); t0 = time.time()
        for _ in range(50): torch.mm(a, x)
        torch.cuda.synchronize(); return (time.time() - t0) / 50
    print("contiguous:", bench(b))
    print("transposed-layout:", bench(b_t))
    ```
  - **预期结果**：两者时间会有可见差异（具体取决于 GPU 和 PyTorch 版本，可能 10%~50%）。这就是"布局决定性能"的直观证据。

- **知识点 4：写 kernel 时避免 host 同步（来自 Commit 16）**
  - **是什么**：`.tolist()`、`.item()`、`if tensor.sum() > 0:` 这类操作会把 GPU 数据拷回 CPU，强制同步，打断 `torch.compile` 的图捕获。
  - **为什么重要**：一次 host sync 可能让整个流水线停顿，图编译优化直接失效，性能断崖式下跌。
  - **动手试试**：对比两种写法的编译行为：
    ```python
    import torch
    @torch.compile
    def bad(x):
        n = x.sum().item()          # host sync！
        return x + n
    @torch.compile
    def good(x):
        n = x.sum()                 # 留在 GPU 上
        return x + n
    x = torch.randn(1024, device="cuda")
    print(bad(x).shape, good(x).shape)
    ```
    再用 `TORCH_LOGS=graph_breaks python your_script.py` 观察 `bad` 是否产生 graph break。
  - **预期结果**：`bad` 会打印 graph break 警告（因为 `.item()`），`good` 则能完整编译成一张图。掌握这个，你就懂了 Commit 16 为什么值得单独发一个 PR。

- **知识点 5：RoPE 与 KV 写入的融合（来自 Commit 19）**
  - **是什么**：RoPE 给 q/k 加位置信息，加完后 k 要写进 KV cache；融合 kernel 让"加位置 + 写缓存"一次完成，省一次显存读写。
  - **为什么重要**：KV cache 写入是每层每 token 都发生的热点操作，省一次往返在大 batch 下收益可观。
  - **动手试试**：先理解 RoPE 的数学，再观察融合前后的调用链：
    ```python
    import torch
    # 简化的 RoPE：对偶数维做 cos 旋转，奇数维做 sin 旋转
    def rope(x, pos, base=10000.0):
        d = x.shape[-1]
        freqs = 1.0 / (base ** (torch.arange(0, d, 2, device=x.device) / d))
        angles = pos[:, None] * freqs[None, :]
        cos, sin = angles.cos(), angles.sin()
        x1, x2 = x[..., 0::2], x[..., 1::2]
        return torch.stack([x1*cos - x2*sin, x1*sin + x2*cos], dim=-1).flatten(-2)
    x = torch.randn(2, 8, dtype=torch.float32)
    pos = torch.tensor([0, 5])
    print(rope(x, pos).shape)
    ```
    然后在 SGLang 源码里 grep `fused_set_kv_buffer` 看融合路径的入口。
  - **预期结果**：你会看到 RoPE 输出形状不变（只是数值被旋转），并理解"融合"只是在数据流上把两个相邻步骤并成一个 kernel，数学不变、路径变短。

---

## 🔥 重要更新

- **Commit 2（PD decode 内存预算）**：直接关系到 PD 分离部署会不会 OOM，是生产环境稳定性修复，影响面最大。
- **Commit 10（Marlin FP8/MXFP8 重排统一化）**：把三种量化策略的重排逻辑收敛成一个通用函数，同时修 bug，是量化路径的架构级整理。
- **Commit 19（RadixAttention 接管 RoPE 与融合 KV 写入）**：attention 层职责重构，为后续更多融合优化铺路，属于"地基级"改动。
- **Commit 3（NPU GMM+SwiGLU+量化融合）**：昇腾平台 MoE 性能优化，代表国产硬件生态持续加码。

---

## 📋 逐条解读

### 1. [Fix] test: Give the KDA FP8 projection test's weight updater a weight_scope
- **代码层面**：改的是 `test_glm53_kda_fp8_projection.py` 里的测试代码，给 mock 出来的 `updater` 对象补了一个 `weight_scope=nullcontext` 属性。因为被测代码 `WeightUpdater.end_weight_update` 现在会访问 `updater.weight_scope`，测试的假对象缺这个字段就会报 AttributeError。
- **新手概念课堂**：`nullcontext` 就像"占位的空盒子"——`with` 语句需要一个能进能出的东西，`nullcontext` 就是"进去什么都不做、出来也什么都不做"的空盒子，专门用于"接口要求这里有个上下文管理器，但我其实不需要任何效果"的场合。
- **对你有什么影响**：普通用户无感知，纯测试修复。但它提醒你：给对象加新字段时，所有 mock 它的测试都要跟着改，这是接口演进的成本。

### 2. [Fix] mem_cache: charge PD decode pre-allocated slots in the mamba memory budget
- **代码层面**：改 `kv_cache_configurator.py`。核心是把 `replayssm_ring_memory_charge` 函数加了 `pre_alloc_rows` 参数，并让 `_handle_max_mamba_cache` 在 PD decode 模式下把 `decode_pre_alloc_size` 计入 mamba 内存预算；同时把投机解码的草稿宽度从"初始配置值"改成"自适应最大值"，避免预算算少。
- **新手概念课堂**：显存预算像"装修前的面积测量"。PD 分离时 decode 端会先"预留一批房间"（预分配槽位），如果量面积时忘了算这批房间，实际入住就会爆仓（OOM）。这个 PR 就是把漏算的房间补进测量表。
- **对你有什么影响**：使用 PD 分离 + mamba 类模型（如混合 Mamba-Transformer）时，不再出现"启动正常、跑一会儿 OOM"的诡异问题；预算更精确也意味着能用的 KV cache 更多。

### 3. [Perf] [NPU] moe: Fuse W8A8 and W4A8 GMM1, SwiGLU and quantization
- **代码层面**：改 `npu/quantization/moe_methods.py`，新增 `_NPUInt8MoEMethod` 基类和 `try_apply_fused_gmm1_swiglu` 方法，把 MoE 的第一个分组矩阵乘（GMM1）、SwiGLU 激活、INT8 量化三步融合成一个 NPU 算子；通过新环境变量 `SGLANG_NPU_ENABLE_FUSED_GMM_SWIGLU_QUANT` 开关控制（默认关闭）。
- **新手概念课堂**：融合算子像"一条龙服务"——原本要跑三个窗口（矩阵乘、激活、量化），每个窗口都要排队交接数据；融合后一个窗口全办完，省了两次排队。MoE 里每个 token 只走少数专家，GMM（grouped matmul）就是"按专家分组批量做矩阵乘"。
- **对你有什么影响**：昇腾 A2/A3 上跑 W4A8/W8A8 的 MoE 模型（如 DeepSeek 系列）吞吐会提升；默认关闭说明还在验证阶段，想尝鲜要手动设环境变量。

### 4. [Perf] hicache: Skip the JIT kernel probe when the IO backend is direct
- **代码层面**：改 `hybrid_pool_assembler.py` 等多处，给 `HostPoolOptions` 新增 `io_backend` 字段（默认 `"kernel"`），并在构建 host pool 时把 `hicache_io_backend` 一路传下去。这样当 IO 后端是 `direct` 时，就不再启动 JIT kernel 探测。
- **新手概念课堂**：HiCache 是"把 KV cache 分层放到 CPU 内存/磁盘"的机制。IO 后端有两种：`kernel`（用 GPU kernel 搬数据）和 `direct`（直接 DMA 拷贝）。JIT 探测像"开工前先试运行一遍工具"，如果用的是 direct 后端，这个探测纯属浪费启动时间。
- **对你有什么影响**：开启 HiCache 且用 direct IO 后端时，服务启动更快；其他情况无变化。

### 5. [Fix] diffusion: Prevent silent server warmup failures
- **代码层面**：改 `http_server.py`、`server_warmup.py`。删掉了 `fail_open` 参数——以前 warmup 失败时如果没配 `warmup_resolutions` 就"假装成功继续启动"，现在一律失败即退出（SIGTERM）；同时给失败原因加上 `"Server warmup failed: "` 前缀，并让请求等待逻辑在已有 failure_reason 时不再傻等。
- **新手概念课堂**：`fail_open` 是"门坏了就敞着"（失败也放行），`fail_closed` 是"门坏了就锁死"（失败即拒绝）。推理服务启动时 warmup 失败通常意味着模型加载有问题，fail_open 会让服务"看起来活着但一请求就崩"，反而更难排查。
- **对你有什么影响**：扩散模型（图像/视频生成）服务如果 warmup 失败，会明确报错退出而不是静默带病运行，问题暴露更早、更好定位。

### 6. [Feat] nemotron-decision: Add Nemotron Decision 8B support
- **代码层面**：新增 Cookbook 文档 `Nemotron3.5-Decision.mdx`，并配套大量模型适配代码（截断部分）。这是一个基于 Ministral 3 8B、带双向注意力的"决策模型"，通过 `/v1/systemone` 和 `/v1/decisions` 两个新端点提供"选择题/是非题/打分"能力，不生成文本而是输出概率。
- **新手概念课堂**：普通 LLM 是"续写文本"，决策模型是"做选择题"——输入一段文本和若干选项，直接输出每个选项的概率。因为要看到完整上下文才能判断，所以必须用双向注意力（像 BERT），且每次都要全量 prefill，因此禁用了 prefix cache 和 chunked prefill。
- **对你有什么影响**：想用 NVIDIA 的决策模型做分类、打分、yes/no 判断，现在有官方 Cookbook 和专用 API；但要注意它不支持多 token 生成、不支持会话状态，用错会返回 400。

### 7. [Fix] [NPU] DCP: Validate DCP group sizes and supported KV cache dtypes
- **代码层面**：改 `parallel_hook.py` 增加校验——`attn_tp_size % dcp_size != 0` 时直接抛 `ValueError`（因为 DCP 组是 TP 组的连续切片，除不尽会跨到别的 token 的 rank 上）；改 `ascend_backend.py` 在 DCP 稀疏注意力路径上校验 KV cache dtype 必须是 bf16/fp16，否则抛 `NotImplementedError`。
- **新手概念课堂**：DCP（Decode Context Parallel）是把一条序列的 KV cache 切到多张卡上。想象把 12 个苹果分给 5 个人——分不匀，有人会拿到"别人家的苹果"。代码里用"整除校验"提前拦住这种错误配置。KV dtype 校验则是"这个工具只认两种螺丝刀，别的不认就直接说"。
- **对你有什么影响**：配置错误的 DCP 参数会在启动时明确报错，而不是跑到一半输出乱码；用 fp8 KV cache + DCP 会被明确拒绝。

### 8. [Fix] [NPU] mtp: Fix MTP decode crash for GLM5.2
- **代码层面**：改 `index_topk_share.py`，在 `update` 方法里新增一个分支：当 `npu_indexer_topk_is_local` 为真时，用 `shard.gather` 把本地的 topk 索引汇总成全局索引（原来只处理了 CP 激活的情况）；改 `deepseek_nextn.py` 新增 `self.use_dsa = is_deepseek_dsa(config)` 标记。
- **新手概念课堂**：MTP（Multi-Token Prediction）是投机解码的一种，一次预测多个 token。GLM5.2 在 NPU 上每张卡只算自己那部分 topk 索引（local），但后续层需要全局视图，所以要做一次 gather。少了这步，索引对不上就崩了。
- **对你有什么影响**：昇腾上跑 GLM5.2 + MTP 投机解码不再崩溃，这是可用性修复。

### 9. [Perf] diffusion/flux2: Drop the text encoder layers after the last hidden state read
- **代码层面**：改 `flux.py` 的 pipeline config，把"取第 10/20/30 层 hidden state"的魔法数字提成常量 `FLUX2_TEXT_ENCODER_OUTPUT_LAYERS`，并新增 `text_encoder_output_layers` 属性；改 `text_encoder_loader.py` 在加载时把最后一层用到的层之后的 Transformer 层直接丢掉，不加载进显存。
- **新手概念课堂**：FLUX.2 的文本编码器只读第 10、20、30 层的输出，第 31 层之后的层纯属"白占显存"。这就像搬家时发现新家只用得上三个箱子，剩下的箱子根本不用搬——省时间省空间。
- **对你有什么影响**：跑 FLUX.2 图像生成时文本编码器占用的显存显著减少，启动更快，能腾出显存给更大的 batch。

### 10. [Fix] marlin: Generalize and harden FP8/MXFP8 MoE Marlin weight repacking
- **代码层面**：改 `marlin_utils_fp8.py`，把原来按 `"tensor"/"block"/"channel"/"mxfp8"` 字符串分支的 `repack_moe_fp8_layer_for_marlin` 统一成 `prepare_moe_fp8_layer_for_marlin(layer, block_size, dtype, scales=...)`，用 `block_size` 列表表达不同策略；调用方（compressed_tensors 和 fp8.py）跟着改。
- **新手概念课堂**：Marlin 是 NVIDIA 的高性能量化矩阵乘内核，它要求权重按特定"砖块"排布。"重排"就是按 Marlin 的图纸重新码砖。以前每种量化策略各写一套码砖流程，现在统一成"告诉我砖块尺寸，我来码"。
- **对你有什么影响**：FP8/MXFP8 MoE 模型在 Marlin 路径上的兼容性更好，之前某些 block size 组合可能出错的问题被修复。

### 11. [Doc] [NPU] cookbook: add Qwen3 Ascend recipes and measured A3/A2 results
- **代码层面**：在 `Qwen3.mdx` 新增"3.3 Ascend NPU deployment"章节，包含一个可交互的模型/量化/硬件选择表格，列出 Qwen3-8B/30B-A3B/32B/235B 在 A3/A2 上的实测配置、TP 大小、验证状态。
- **新手概念课堂**：Cookbook 是"照着抄就能跑"的部署配方。这次特别标注了哪些是"实测通过"、哪些是"目标版本未验证"，还纠正了原文档"说两张卡但命令写 TP4"的矛盾——文档诚实度本身也是工程成熟度的体现。
- **对你有什么影响**：在昇腾上部署 Qwen3 有了明确的硬件选型和命令参考，不用自己瞎试；235B 的 A2 方案明确标注"未验证"，避免踩坑。

### 12. [Perf] dsa: Enable K-only short prefill with PCP
- **代码层面**：改 `dsa_indexer.py`。在 `_forward_cuda_k_only` 里判断 CP 是否激活：激活时跳过 fused K 写入 kernel，走普通路径并在写 cache 前调用 `materialize_full_indexer_k_cache` 把分片的 K 还原成全局 K；同时把 `forward_cuda` 里"跳过 topk 计算"的快路径条件从 `not dsa_enable_prefill_cp` 放宽为无条件。
- **新手概念课堂**：DSA（DeepSeek Sparse Attention）的 indexer 要先算 K 再算 topk。PCP（Prefill Context Parallel）把长 prompt 切到多卡上，每张卡只有部分 K。"K-only 路径"是只算 K 不算 Q 的捷径，以前 CP 激活时不敢走（因为 K 是分片的），现在补上"还原成全局 K"这一步就能走了。
- **对你有什么影响**：长上下文 prefill + 上下文并行时，短 prefill 场景能走更快路径，prefill 延迟降低。

### 13. [Perf] moe: Align ModelOpt FP8 intermediate weights for Triton
- **代码层面**：改 `model_config.py` 的 `_is_already_quantized` 改用与权重加载器一致的 `resolve_checkpoint_quant_spec` 查找；改 `quant_utils.py` 的 `has_hf_quant_config` 支持 `revision` 参数；改 `modelopt_quant.py` 新增 `_pad_modelopt_fp8_moe_weights`，把 MoE 中间权重 padding 到 Triton 内核要求的对齐尺寸。
- **新手概念课堂**：Triton kernel 对矩阵维度有对齐要求（比如必须是 16 的倍数），ModelOpt 导出的权重可能不满足，所以要"补齐"（pad）——像装行李箱时用填充物把空隙塞满，防止运输中晃动。
- **对你有什么影响**：ModelOpt 量化的 MoE 模型在 Triton 后端上不再因维度不对齐而回退或报错，性能更稳定。

### 14. [Perf] [NVIDIA] GLM-5.3-Flash: Add opt-in FP8 for the BF16 KDA projections
- **代码层面**：新增一个 Triton GEMM 调优配置文件（`N=24896,K=4096,device_name=NVIDIA_H20,dtype=fp8_w8a8_channelwise.json`），为 GLM-5.3-Flash 的 KDA 投影层在 H20 上提供 FP8 的 block size / warp / stage 调优参数；默认仍是 BF16，需显式开启。
- **新手概念课堂**：KDA（Kimi Delta Attention）是线性注意力的一种。这个 PR 不是改算法，而是给"把 BF16 投影换成 FP8"提供一份 GPU 调优表——就像给同一道菜换了个更快的灶，并附上"这个灶在 H20 上火力调到几档最合适"的说明书。
- **对你有什么影响**：在 H20 上跑 GLM-5.3-Flash 并开启 FP8 KDA 投影时，能获得接近最优的 GEMM 配置，不用自己 autotune。

### 15. [Fix] quant: Accept a pre-quantized input in FlashInfer's block-FP8 GEMM
- **代码层面**：改 `fp8_utils.py` 的 `flashinfer_gemm_w8a8_block_fp8_linear_with_fallback`，去掉 `assert input_scale is None`，支持调用方直接传入"已量化好的 fp8 输入 + fp32 scale"；根据 `input_scale` 是否为 None 决定输出 dtype（有则 bf16，无则跟随输入），并处理 trtllm 后端的 column-major scale 布局转换。
- **新手概念课堂**：以前这个函数只接受"未量化的 bf16 输入，我来帮你量化"；现在也接受"你已经量化好了，我直接用"。省掉一次重复量化，就像餐厅允许自带处理好的食材。
- **对你有什么影响**：上层调用方如果已经量化过输入，可以避免重复量化开销；同时修复了 trtllm 后端在 fallback 到 triton 时 scale 布局不对的问题。

### 16. [Fix] kda: Keep varlen KDA prefill free of host syncs under torch.compile
- **代码层面**：改 `fla/index.py` 的 `prepare_lens` 和 `prepare_chunk_indices`。在 `torch.compiler.is_compiling()` 时走纯张量运算路径（用 `cumsum`、`repeat_interleave`、`arange` 比较等），避免 `.tolist()` 触发 host sync；非编译时保留原来更快的 Python 循环版本；新增 `max_num_chunks` 参数支持静态形状。
- **新手概念课堂**：`torch.compile` 要"录制"整张计算图，一旦遇到 `.tolist()` 这种"需要知道具体数值"的操作，就得停下来等 CPU 读回数据，图就断了。这个 PR 提供了一条"纯 GPU 上算索引"的替代路径。
- **对你有什么影响**：varlen（变长序列）KDA prefill 在开启 `torch.compile` 时能完整编译，不再因 host sync 导致性能回退。

### 17. [Fix] kernels: Fix CuTe DSL GDN dtypes, strides, and input validation
- **代码层面**：改 `cutedsl_gdn.py`。把 `h0_indices[i_n]` 显式转成 `cutlass.Int64` 再做 stride 乘法（防止超过 2^31 元素的池溢出）；把输出类型从硬编码 `cutlass.BFloat16(sum_hq)` 改成 `o.element_type(sum_hq)`（跟随输出张量 dtype）；新增支持的 state dtype（float32）和 index dtype（int32/int64）校验。
- **新手概念课堂**：GDN（Gated Delta Net）是线性注意力的一种。`int32` 最大值约 21 亿，如果池子元素超过这个数，索引乘法会溢出成负数——"门牌号算错，敲到别人家"。显式转 `Int64` 就是换用更大的数字类型。
- **对你有什么影响**：大模型（KV/state 池超过 2^31 元素）上跑 GDN 不再因索引溢出而崩溃；输出 dtype 不再被强制成 bf16，支持更多精度组合。

### 18. [Fix] lfm2_moe: Write back ShortConv state in the first prefill tile
- **代码层面**：改 `lfm_short_conv.py` 的 `_lfm_short_conv_prefill_kernel`。原来由"包含序列最后一个 token 的 tile"负责写回 state，现在改成由"第一个 tile"（`token_block == 0`）负责，并直接读取倒数第二个和最后一个 token 的 b/x 计算最终 state，加 `tl.debug_barrier()` 保证读写顺序。
- **新手概念课堂**：ShortConv（短卷积）是 LFM2-MoE 里的状态型算子，需要把"卷积窗口的最后两个输入"存下来给下一步用。原来让"最后一个 tile"写，但它可能还没读到前面的历史；改成"第一个 tile"写，因为它一定读了历史，写回时数据是完整的。
- **对你有什么影响**：LFM2-MoE 模型在多 tile prefill 时 state 写回正确，长 prompt 不再出现输出错乱。

### 19. [Refactor] attention: Let RadixAttention apply RoPE and decide the fused KV store
- **代码层面**：改 `radix_attention.py`。`RadixAttention.__init__` 新增 `rotary_emb`、`allow_fused_kv_store`、`rope_output_dtype` 参数和 `set_rope` 方法；`forward` 新增 `positions` 参数，有 positions 时自己调 RoPE，并根据条件决定是否走"融合 KV 写入"（`create_fused_set_kv_buffer_arg`），否则普通 RoPE 后再单独写 cache。
- **新手概念课堂**：以前"加 RoPE"和"写 KV cache"分散在模型层和 attention 层两处，现在统一收到 `RadixAttention` 里，由它决定"要不要融合"。像把"切菜"和"下锅"两个动作交给同一个厨师，他能决定什么时候一起做更省事。
- **对你有什么影响**：普通用户无感；但这是为后续更激进的融合优化打地基，长期看 attention 层会更快。

### 20. [Fix] [NVIDIA] attention: trtllm_mha ENCODER_ONLY verify reads the window page table of a fused window draft
- **代码层面**：改 `trtllm_mha_backend.py`。新增 `_encoder_only_reads_swa` 标记和 `_encoder_only_reads_window_table` 检测方法——检查 fused draft 模型里所有 `ENCODER_ONLY` 层是否都在 sliding window 上；如果是，`_encoder_only_page_table` 就返回 `swa_page_table` 而不是 `page_table`；如果既有 window 又有 full 层则直接报错。
- **新手概念课堂**：投机解码的 draft 模型有"验证"阶段，`ENCODER_ONLY` 层（只看上下文不生成）验证时读的是页表。如果 draft 是"融合窗口"结构，正确的页表是滑动窗口页表，读错了就会访问到错误的内存页。这个 PR 就是"确认该读哪本通讯录"。
- **对你有什么影响**：使用 trtllm_mha 后端 + 融合窗口 draft + ENCODER_ONLY 验证的场景不再读到错误页表导致输出错误；配置矛盾时启动即报错，避免静默出错。

---
> 🤖 Generated by [daily-llm-tracker](https://github.com/ball-out-of-tune/daily-llm-tracker)