# 🚀 vLLM & SGLang 每日更新 — 2026-12-19

> 自动生成于 2026-12-19 06:55 UTC | AI 解读: ✅ 含代码解读

## vllm
## 💡 今日关键词

- **多模态 Prompt Embeddings 混用**：用户可以把文字替换成预先算好的向量，跟图片一起喂给模型。
  - **为什么社区在关注**：Qwen3-VL、Cohere Compass 这类视觉语言模型开始支持"图文+向量"混合输入，说明推理引擎正在从"纯文本 API"走向"可编程输入"。
  - **对新手意味着什么**：如果你在做 RAG、多模态 Agent，可以直接把检索到的向量塞进 prompt，省掉重复编码，是一个很实用的优化点。

- **异构硬件适配（ROCm / XPU / Blackwell）**：同一份 vLLM 代码要在 AMD、Intel、NVIDIA 各种卡上跑。
  - **为什么社区在关注**：今天多个 commit 都在改 ROCm Docker 镜像、XPU 测试跳过、Blackwell 专用 decode kernel，说明 vLLM 正在成为"硬件中立"的推理框架。
  - **对新手意味着什么**：如果你手上有非 NVIDIA 的卡（比如 MI300、Intel GPU），现在是参与贡献的好时机，很多适配工作还在早期。

- **投机解码（Speculative Decoding）的细节打磨**：用小模型"猜"大模型的输出，再验证，加速生成。
  - **为什么社区在关注**：今天有 Gemma4 MTP draft 配置修复、early-exit 计数避免 GPU 同步、DSpark 共享 LM head 等多个 spec decode 相关 commit，说明这是性能优化的主战场。
  - **对新手意味着什么**：投机解码是当前 LLM 推理加速最热门的方向之一，理解它的配置和调试技巧很有价值。

- **KV Cache 卸载与复用**：把 GPU 上放不下的 KV 缓存挪到 CPU 内存，下次请求还能用。
  - **为什么社区在关注**：SimpleCPUOffload、Mooncake、NIXL 等多个 KV 连接器都在迭代，说明长上下文和多轮对话场景下 KV 缓存管理是瓶颈。
  - **对新手意味着什么**：如果你做长上下文服务，KV offload 是必须掌握的技能，相关文档和代码正在快速完善。

- **前缀缓存（Prefix Caching）的正确性**：多个请求共享相同前缀时，缓存命中要保证语义正确。
  - **为什么社区在关注**：今天有 hybrid 模型（Mamba+Attention）的前缀缓存驱逐修复，说明混合架构给缓存管理带来了新挑战。
  - **对新手意味着什么**：前缀缓存是提升吞吐的关键，但正确性坑很多，值得深入研究。

## 🧪 重要知识点 & 动手实验

- **知识点 1：Prompt Embeddings 混合输入**
  - **是什么**：把 prompt 里的文字换成预先计算好的 embedding 向量，和图片一起传给模型。
  - **为什么重要**：在 RAG 或多模态场景下，可以复用已编码的向量，避免重复 tokenize 和 embedding 计算；不懂的话可能以为只能传文字。
  - **动手试试**：
    ```python
    import torch
    from PIL import Image
    from vllm import LLM, SamplingParams
    from vllm.multimodal.utils import encode_image_url
    from vllm.utils.serial_utils import tensor2base64

    llm = LLM(model="Qwen/Qwen3-VL-8B-Instruct", enable_prompt_embeds=True)
    text = "What color is the image? Answer with one word."
    ids = llm.get_tokenizer().encode(text, add_special_tokens=False)
    tokens = torch.tensor(ids, device="cuda")
    embeds = llm.model.language_model.embed_input_ids(tokens).cpu()

    url = encode_image_url(Image.new("RGB", (224, 224), "red"))
    image = {"type": "image_url", "image_url": {"url": url}}
    part = {"type": "prompt_embeds", "data": tensor2base64(embeds)}
    messages = [{"role": "user", "content": [image, part]}]
    out = llm.chat(messages, SamplingParams(temperature=0, max_tokens=8))
    print(out[0].outputs[0].text)
    ```
  - **预期结果**：输出 `red`，且和直接传文字的结果 token 完全一致。

- **知识点 2：投机解码的 GPU 同步陷阱**
  - **是什么**：在 GPU 上做 `tensor[idx] = python_scalar` 会触发隐式同步，拖慢流水线。
  - **为什么重要**：投机解码每步都要记录 draft 数量，如果触发同步，GPU 利用率会掉一大截；不懂的话很难定位性能瓶颈。
  - **动手试试**：
    ```python
    import torch
    t = torch.zeros(4, device="cuda")
    idx = torch.tensor([1, 3], device="cuda")
    torch.cuda.set_sync_debug_mode("error")
    try:
        t[idx] = 2          # 会报错：隐式同步
    except RuntimeError as e:
        print("同步被捕获:", e)
    t.index_fill_(0, idx, 2)  # 不会同步
    print(t.tolist())
    ```
  - **预期结果**：第一句抛错，第二句打印 `[0, 2, 0, 2]`，说明 `index_fill_` 是同步安全的写法。

- **知识点 3：前缀缓存与混合架构（Mamba + Attention）**
  - **是什么**：Mamba 层和 Attention 层的 KV 缓存块大小、复用规则不同，驱逐时必须保证所有组都能命中同一前缀。
  - **为什么重要**：混合架构模型（如 Qwen3.5）越来越常见，前缀缓存驱逐策略写错会导致"看起来命中但结果不对"的隐蔽 bug。
  - **动手试试**：
    ```python
    from vllm import LLM, SamplingParams
    llm = LLM(
        model="vllm-project/Qwen3.5-0.8B-text-only",
        enable_prefix_caching=True,
        max_model_len=2048,
    )
    prompt = "The quick brown fox " * 50
    out1 = llm.generate([prompt], SamplingParams(temperature=0, max_tokens=16))
    out2 = llm.generate([prompt], SamplingParams(temperature=0, max_tokens=16))
    assert out1[0].outputs[0].token_ids == out2[0].outputs[0].token_ids
    print("前缀缓存命中，输出一致")
    ```
  - **预期结果**：两次输出完全一致，第二次延迟明显更低。

- **知识点 4：KV Cache 卸载到 CPU**
  - **是什么**：把 GPU 上放不下的 KV 缓存挪到 CPU 内存，下次请求可以复用。
  - **为什么重要**：长上下文场景下 GPU 显存不够，offload 是唯一出路；不懂配置的话会 OOM 或缓存失效。
  - **动手试试**：
    ```python
    from vllm import LLM, SamplingParams
    from vllm.config import KVTransferConfig
    llm = LLM(
        model="vllm-project/Qwen3.5-0.8B-text-only",
        max_model_len=2048,
        enable_prefix_caching=True,
        kv_transfer_config=KVTransferConfig(
            kv_connector="SimpleCPUOffloadConnector",
            kv_role="kv_both",
            kv_connector_extra_config={"cpu_bytes_to_use": 64 << 20},
        ),
    )
    p = "Explain KV cache offloading. " * 30
    print(llm.generate([p], SamplingParams(max_tokens=16))[0].outputs[0].text[:80])
    ```
  - **预期结果**：能正常生成，日志里能看到 CPU offload 连接器初始化。

- **知识点 5：NIXL 双向 KV 传输的限制**
  - **是什么**：NIXL 连接器支持 prefill/decode 双向传 KV，但不能和 host buffer 同时用。
  - **为什么重要**：分离式部署（P/D 分离）是当前主流架构，配置冲突会在启动时报错；不懂的话排查很费劲。
  - **动手试试**：
    ```python
    from vllm.config import KVTransferConfig
    cfg = KVTransferConfig(
        kv_connector="NixlConnector",
        kv_role="kv_both",
        kv_buffer_device="cpu",
        kv_connector_extra_config={"bidirectional_kv_xfer": True},
    )
    # 启动时会抛出 ValueError: use_host_buffer=True
    print("配置已构造，启动引擎时会报错")
    ```
  - **预期结果**：构造配置成功，但真正创建引擎时会看到 `Bidirectional KV transfer is not supported with kv_buffer_device='cpu'` 的错误。

## 🔥 重要更新

- **Qwen3-VL / Cohere Compass 混合图片与 prompt embeddings 修复**（#75729）：修复了图文+向量混合输入时 DeepStack 输出不一致的 bug，多模态 RAG 场景直接受益。
- **Nemotron Colembed 双向注意力修复**（#73801）：之前测试一直 xfail，现在正式支持，多模态 embedding 模型可用性提升。
- **GLM 5.3 Flash TP8 专用 decode kernel**（#69443）：Blackwell 上 TP8 支持专用 decode kernel，E2E 吞吐提升 32.2%，是今天性能收益最大的 commit。
- **SimpleCPUOffload finish-time checkpoint**（#70835）：请求结束时把 Mamba/GDN 状态和部分 attention 块存到 CPU，GPU 缓存驱逐后还能复用，长对话场景受益。

## 📋 逐条解读

### 1. [Bugfix][Model] Fix mixed images and prompt embeddings in Qwen3-VL and Cohere Compass (#75729)
- **代码层面**：在 `cohere_compass.py` 里给模型加了 `DeepStackEmbeddingMixin` 混入类，并新增测试 `test_deepstack_image_with_prompt_embeds`，验证"图片 + prompt_embeds"混合输入时输出和纯文本一致。
- **新手概念课堂**：DeepStack 就像"多层叠汉堡"，模型会把不同层的视觉特征叠加起来；prompt embeddings 则是"把文字提前翻译成向量"。两者混用时如果层数对不上，输出就会错位。
- **对你有什么影响**：用 Qwen3-VL 做多模态 RAG 时，可以放心把检索到的向量和图片一起塞进 prompt，不会再出现结果飘移。

### 2. [ROCm][Docker] Bump AMD_KERNELS_TAG to v20261219.04+092b402 (#75747)
- **代码层面**：只改了 `docker/Dockerfile.rocm` 里的一行 `ARG AMD_KERNELS_TAG`，把 AMD 专用 kernel 包从旧版本升到新版本。
- **新手概念课堂**：这就像手机系统升级——AMD 官方维护了一套专门给 vLLM 用的 kernel 包，Docker 构建时拉最新版。
- **对你有什么影响**：用 ROCm 镜像的用户会拿到更新、更快的 AMD kernel，无需改代码。

### 3. [Bugfix][Model] Run Nemotron Colembed with bidirectional attention (#73801)
- **代码层面**：在 `colqwen3.py` 里新增 `_SkipFinalNorm` 类（跳过最终 RMSNorm），并让 Nemotron 模型走 `Qwen3VLNemotronEmbedModel` 路径；测试里删掉了之前的 `pytest.xfail`。
- **新手概念课堂**：双向注意力就像"读文章时前后都看"，比只看前面的因果注意力更适合做 embedding；跳过 final norm 是因为 Nemotron 的官方实现本来就不做这一步。
- **对你有什么影响**：Nemotron Colembed 模型现在能正确输出 embedding，多模态检索场景可用。

### 4. [Refactor] Consolidate leftover pre-MRV2 v1 modules (#75728)
- **代码层面**：把 `vllm/v1/sample/`、`vllm/v1/spec_decode/` 等旧模块搬到 `vllm/v1/worker/gpu/sample/`、`vllm/v1/metrics/spec_decode.py` 等新位置，同步更新了所有 CI 配置里的路径依赖。
- **新手概念课堂**：就像整理房间——把散落各处的工具按"GPU worker 专用"和"通用 metrics"重新归类，方便以后维护。
- **对你有什么影响**：普通用户无感知，但如果你在写插件或引用内部模块，注意 import 路径变了。

### 5. [XPU][CI] Skip NUMA direct-launch test on XPU (#75427)
- **代码层面**：在 `test_numa_utils.py` 的 `test_direct_launch_leaves_automatic_binding_to_manager` 上加 `@pytest.mark.skipif(current_platform.is_xpu())`。
- **新手概念课堂**：NUMA 是"多路 CPU 的内存分区"，direct launch 是一种启动方式；XPU（Intel GPU）强制 `shutdown_timeout > 0`，所以不走 direct launch。
- **对你有什么影响**：Intel GPU 用户跑测试不会再看到这个无关的失败。

### 6. [Model] Rename Mistral Large 5 to Mistral 5 (#75716)
- **代码层面**：把 `MistralLarge5ForConditionalGeneration` 重命名为 `Mistral5ForConditionalGeneration`，文件和测试同步改名，函数前缀 `ml5_` 改成 `mistral5_`。
- **新手概念课堂**：就像产品改名——代码里所有引用都要跟着改，否则 import 会失败。
- **对你有什么影响**：如果你在配置里写了旧类名，需要更新；文档已同步。

### 7. [ROCm][Perf][DSv4.1] Opt-in FP8 target LM head shared with the DSpark (#73133)
- **代码层面**：在 `dspark/utils.py` 里支持 draft 模型共享 target 的 FP8 量化 LM head；测试参数化验证了 `draft_lm_head_quantization=fp8` 时调用 `use_quantized_lm_head`。
- **新手概念课堂**：LM head 是"把隐藏状态翻译成词表概率"的最后一层；FP8 量化能省显存，但需要 target 和 draft 共享同一份权重才有效。
- **对你有什么影响**：AMD GPU 上跑 DSv4.1 + DSpark 投机解码时，可以开启 FP8 LM head 共享省显存。

### 8. [GLM 5.3 Flash Perf] TP 8 support for specialized decode kernel on Blackwell, 32.2% E2E Throughput Improvement (#69443)
- **代码层面**：在 `glm5next/nvidia/specialized_decode/` 里把专用 decode kernel 的 TP 支持从 TP4 扩展到 TP8；测试从 `test_hopper_default_dispatch` 改名 `test_default_dispatch` 并加 Blackwell 支持。
- **新手概念课堂**：专用 decode kernel 就像"给 decode 阶段定制的赛车引擎"，只在特定硬件（Blackwell）和并行度（TP4/TP8）下启用；TP8 意味着 8 张卡协同。
- **对你有什么影响**：8×GB300 部署 GLM 5.3 Flash 时吞吐提升 32.2%，是今天最实在的性能收益。

### 9. [Revert] Restore separate GPU/CPU worker utils from #74657 (#75727)
- **代码层面**：把之前合并到 `vllm/v1/worker/utils.py` 的 `build_slot_mappings_by_layer`、`LoraState` 等重新拆回 `cpu/attn_utils.py` 和 `cpu/lora_utils.py`。
- **新手概念课堂**：就像之前把两个部门的工具放一个抽屉，现在发现 GPU 和 CPU worker 需求不同，又拆回去各管各的。
- **对你有什么影响**：普通用户无感知，但 CPU worker 的代码独立性恢复了。

### 10. [KV Connector][Mooncake] Use KVCacheMemory for registration (#75166)
- **代码层面**：Mooncake 连接器改用 `KVCacheMemory` 做注册，测试里新增 `_allocate_kv_caches` 辅助函数，用 `get_kv_cache_config_from_groups` + `allocate_kv_cache` 模拟真实分配流程。
- **新手概念课堂**：KVCacheMemory 是"KV 缓存的统一内存抽象"，注册时用它而不是裸 tensor，能让连接器兼容各种布局（LBHNC 等）。
- **对你有什么影响**：Mooncake 用户在多布局 KV 缓存下会更稳定。

### 11. [Bugfix][Attention] Respect padded KV pages in HPC and TurboQuant (#75522)
- **代码层面**：`hpc/rope_norm.py` 的 `_scatter_kv_cache` 改为尊重 padded page（用 `PAD_SLOT_ID` 夹到 null block）；`triton_turboquant_store.py` 新增测试验证 slot 16 写入 block 1 时 block 0 和 padding row 保持全零。
- **新手概念课堂**：KV 缓存按"页"分配，页大小可能大于实际 token 数，多出来的叫 padding；写入时如果越界会踩坏相邻页，就像往书页写笔记不能写到下一页。
- **对你有什么影响**：HPC 和 TurboQuant 量化用户不会再遇到因 padding 导致的隐性数据损坏。

### 12. [Bugfix][NIXL] Reject bidirectional KV transfer when use_host_buffer is enabled (#75323)
- **代码层面**：在 `nixl/base_scheduler.py` 的 `__init__` 里加检查：如果 `is_bidirectional_kv_xfer_enabled` 且 `use_host_buffer` 同时为真，抛 `ValueError`。
- **新手概念课堂**：NIXL 双向传输需要 GPU 直连，host buffer（CPU 内存）会破坏这个假设，所以要在启动时直接拒绝，而不是运行时才崩。
- **对你有什么影响**：配错参数会在启动时立刻报错，省去排查时间。

### 13. [Docs][Distributed] Explain how PP splits layers and sizes prefill chunks (#75703)
- **代码层面**：纯文档更新，`optimization.md` 新增"Balancing pipeline stages"和"Sizing prefill chunks"两节，`arch_overview.md` 更新进程数公式为 `PP × PCP × TP`。
- **新手概念课堂**：PP（流水线并行）把模型层分到不同 GPU，`VLLM_PP_LAYER_PARTITION` 可以手动指定每段层数；prefill chunk 大小由 `--pp-microbatch-min-tokens` 控制下限。
- **对你有什么影响**：部署大模型做 PP 时，可以照着文档调参，避免层数分配不均导致某张卡 OOM。

### 14. [Bugfix][Prefix Caching] Keep hybrid evictions on a prefix every KV cache group can hit (#63851)
- **代码层面**：`scheduler.py` 的延迟释放逻辑改为按前缀对齐驱逐；测试 `test_finish_defers_free_until_inflight_step_done` 新增验证"只剩一个缓存块时，延迟 drain 必须先驱逐尾部"。
- **新手概念课堂**：混合模型（Mamba + Attention）的 KV 缓存分成多组，每组块大小不同；驱逐时必须保证所有组对同一前缀都命中，否则会出现"部分命中"的错误结果。
- **对你有什么影响**：用 Qwen3.5 等混合架构模型开启前缀缓存时，不会再出现输出不一致的隐蔽 bug。

### 15. [ROCm][Perf][Qwen4Exp] QSA sparse attention: stop at the last selected index (#73048)
- **代码层面**：QSA sparse attention kernel 增加"在最后一个有效索引处停止"的逻辑；测试新增 `first_chunk` 参数，验证首个 prefill chunk 时 `-1` padding 的处理。
- **新手概念课堂**：sparse attention 只计算选中的 token，如果选择宽度大于实际可见 token 数，剩下的位置用 `-1` 填充；kernel 应该在这些 `-1` 处提前停止，而不是白算。
- **对你有什么影响**：Qwen4Exp 在 AMD GPU 上做首 chunk prefill 时更快，且结果正确。

### 16. [Bugfix][Test][Mooncake] Remove redundant @patch shadowing monkeypatch in unit tests (#73718)
- **代码层面**：删掉 Mooncake 单元测试里多余的 `@patch(..._load_transfer_engine...)` 装饰器，因为测试内部已经用 `monkeypatch` 设置过。
- **新手概念课堂**：就像"双重保险"——两层 patch 叠在一起，后一层会覆盖前一层，导致测试行为不可预测。
- **对你有什么影响**：普通用户无感知，但 Mooncake 测试更可靠了。

### 17. [Bugfix][Spec Decode] Don't swap the Gemma4 MTP draft into the target's VllmConfig (#56936)
- **代码层面**：`gemma4/speculator.py` 的 `load_draft_model` 不再用 `replace(self.vllm_config, model_config=draft_config)` 构造 draft 配置，而是用 `speculative_config.apply_draft_eplb_overrides(self.vllm_config)`，保持 target 的 `model_config` 不变。
- **新手概念课堂**：draft 模型有自己的配置，但 `VllmConfig` 里 `model_config` 应该指向 target；之前替换会导致 expert parallelism 下校验失败。
- **对你有什么影响**：用 Gemma4 MoE target + dense MTP draft 做投机解码时，EP 配置不再报错。

### 18. [KV Offload] Store finish-time checkpoints with eager SimpleCPUOffload (#70835)
- **代码层面**：`SimpleCPUOffloadConnector` 在 eager 模式下，请求正常结束时会把保留的 checkpoint（Mamba/GDN 状态、部分 attention 块）和已发布的 partial-prefix key 存到 CPU；文档新增一节说明。
- **新手概念课堂**：checkpoint 就像"游戏存档"，请求结束时存一份，下次相同前缀的请求可以直接从 CPU 读档，不用重新计算。
- **对你有什么影响**：长对话或 Mamba 模型场景下，GPU 缓存驱逐后还能从 CPU 复用，省算力。

### 19. [Recipe] Kimi-K3.1-Pro: restore the B300 PD preset to SemiAnalysisAI/InferenceX#5108 (#75066)
- **代码层面**：更新 `Kimi-K3.1-Pro.yaml` 的 B300 PD preset，回退到 InferenceX #5108 的配置：更新 vLLM/Dynamo 镜像版本，移除 `--numa-bind`、`VLLM_MOONCAKE_STORE_KEEP_LOADED_TAIL` 等参数，简化 `MooncakeStoreConnector` 配置。
- **新手概念课堂**：recipe 是"经过验证的部署配方"，包含镜像版本、启动参数、环境变量；回退到旧版本通常是因为新配置在实测中表现不如预期。
- **对你有什么影响**：用 Kimi-K3.1-Pro 在 B300 上做 P/D 分离部署时，直接套用这份 recipe 即可。

### 20. [Bugfix][Spec Decode] Avoid a GPU sync when recording early-exit draft counts (#75613)
- **代码层面**：`draft_early_exit.py` 的 `record_num_drafted` 里，把 `self.num_drafted_per_req[idx_mapping] = num_speculative_tokens` 改成 `index_fill_(0, idx_mapping, num_speculative_tokens)`，避免 Python 标量赋值触发 GPU 同步。
- **新手概念课堂**：在 CUDA 上，`tensor[idx] = scalar` 会隐式把 scalar 拷到 GPU 并同步，而 `index_fill_` 是原地操作，不触发同步；就像"用印章直接盖"比"先写纸条再传过去"快。
- **对你有什么影响**：投机解码在 `num_speculative_tokens=1` 时不再有隐式同步，GPU 利用率更高。

## sglang
## 💡 今日关键词

- **关键词：多模态视频预处理的分块（chunking）与显存边界控制**
  - 一句话通俗解释：把大视频拆成小块一帧帧处理，避免一次性把显存撑爆。
  - 为什么社区在关注：VLM 长视频场景越来越常见，GPU OOM 是实际部署的头号痛点，大家都在给"长输入"加护栏。
  - 对新手意味着什么：如果你在做多模态推理/数据处理，学会"分块 + 流式 + 及时释放"这一套，是能立刻用上的工程能力。

- **关键词：异步 D2H/H2D 与消除 host sync（主机同步）**
  - 一句话通俗解释：让数据在 GPU 和 CPU 之间搬运时不阻塞主线程，GPU 不用停下来等 CPU。
  - 为什么社区在关注：很多"性能优化"其实是在消灭隐式的 `torch.tensor(list)`、索引、`.cpu()` 造成的同步点，这是推理框架调优的主战场。
  - 对新手意味着什么：学会用 `torch.cuda.set_sync_debug_mode("error")` 找同步点，是一个能让你在团队里立刻显得"专业"的技能。

- **关键词：PD 分离（Prefill/Decode Disaggregation）与 KV 传输**
  - 一句话通俗解释：把"读题"（prefill）和"写答案"（decode）拆到不同机器上跑，各自扩容。
  - 为什么社区在关注：这是大规模 LLM 服务降本增效的核心架构，今天有好几个 commit 都在优化它的传输路径和调度。
  - 对新手意味着什么：这是分布式推理最值得学的一块，理解它等于理解了现代推理服务的骨架。

- **关键词：MoE 后端适配（FlashInfer MegaMoE / Rubin / AMD）**
  - 一句话通俗解释：MoE 模型（很多"专家"轮流干活）需要专门的融合 kernel 才能跑得快，不同 GPU 要用不同后端。
  - 为什么社区在关注：新硬件（Rubin、Blackwell、gfx950）不断出现，适配工作量巨大，说明硬件碎片化是现实。
  - 对新手意味着什么：如果你会写 Triton/CUDA kernel 或懂后端选择逻辑，这是稀缺且高薪的方向。

- **关键词：路由器的缓存亲和性（cache affinity）与限流语义（429 vs 503）**
  - 一句话通俗解释：路由器决定"这个请求该发给哪台机器"，以及"队列满了该回什么错误码"。
  - 为什么社区在关注：生产环境里 429（可重试）和 503（过载）的语义差异直接决定上游路由器会不会把节点踢出集群。
  - 对新手意味着什么：服务端工程不只是写模型，理解 HTTP 语义、路由策略、指标埋点，是"能上生产"的分水岭。

## 🧪 重要知识点 & 动手实验

### 知识点 1：异步 H2D 拷贝与"消除隐式同步"

- **是什么**：GPU 运算很快，但 CPU→GPU 的拷贝如果走普通（pageable）内存，会强制 GPU 等待，形成"同步点"。用 pinned memory（锁页内存）+ `non_blocking=True` 可以让拷贝和计算重叠。
- **为什么重要**：一个 `tensor[python_list]` 或 `torch.tensor(list, device="cuda")` 就可能悄悄同步一次；在 decode 循环里每步同步一次，吞吐直接掉一半。不懂这个，你写的"优化代码"可能反而更慢。
- **动手试试**：

```python
import torch

# 1) 打开同步检测：任何隐式同步都会抛错
torch.cuda.synchronize()
torch.cuda.set_sync_debug_mode("error")

try:
    # 这行看似无害，实际会触发同步（pageable H2D）
    idx = torch.tensor([1, 2, 3], dtype=torch.long, device="cuda")
    print("没有同步？")
except RuntimeError as e:
    print("抓到同步点:", e)
finally:
    torch.cuda.set_sync_debug_mode("default")
```

- **预期结果**：你会看到 `RuntimeError` 提示同步，说明列表转 CUDA tensor 是同步的。掌握了这个，你就能像 commit 14 那样，把 token-id 索引改成先拷到 pinned memory 再异步搬运。

### 知识点 2：Triton kernel 的 `num_stages` 与共享内存（LDS）预算

- **是什么**：Triton 的 `num_stages` 表示流水线预取几级数据；每一级都要占共享内存（AMD 叫 LDS）。LDS 装不下就会编译失败或跑错。
- **为什么重要**：在 AMD GPU 上 LDS 只有 64KB/160KB（比 NVIDIA 小很多），写 kernel 时如果照搬 NVIDIA 的 stage 数，会直接炸。commit 7 就是算"能塞几级"。
- **动手试试**（在支持 Triton 的机器上）：

```python
import triton, torch

# 打印设备共享内存上限（NVIDIA/AMD 通用入口）
props = triton.runtime.driver.active.utils.get_device_properties(0)
print("max_shared_mem =", props["max_shared_mem"])

# 手算：一个 (BLOCK_M + BLOCK_N) * BLOCK_K * elem_size 的 tile 占多少字节
BLOCK_M, BLOCK_N, BLOCK_K, elem = 64, 64, 32, 2  # fp16
stage_bytes = (BLOCK_M + BLOCK_N) * BLOCK_K * elem
print("每 stage 字节:", stage_bytes,
      "能塞的 stage 数:", props["max_shared_mem"] // stage_bytes)
```

- **预期结果**：你会得到本机 LDS 上限和"最多能开几级流水线"的估算值。理解这个，你就能读懂 commit 7 里 `fit_num_stages` 的 while 循环。

### 知识点 3：KV Cache 自动定容的"白名单 + 硬条件"设计

- **是什么**：框架可以自动决定 KV cache 占多少显存（而不是让用户手调 `--mem-fraction-static`），但只在"验证过的模型 + 满足条件"时生效。
- **为什么重要**：自动定容能显著提高 KV 容量（commit 9 提到 +6%~+30%），但如果对没验证过的模型盲目启用，可能 OOM 或行为异常。用白名单是工程上"渐进式放量"的经典做法。
- **动手试试**（读代码 + 跑一个最小逻辑）：

```python
# 模拟 commit 9 的白名单判断逻辑（不依赖 sglang，纯 Python）
VALIDATED_ARCHITECTURES = {
    "GptOssForCausalLM",
    "Qwen3NextForCausalLM",
    "DeepseekV3ForCausalLM",
}

def should_auto_kv(arch, user_set_mem_fraction, is_cuda, tp, pp):
    if user_set_mem_fraction:
        return False, "用户显式设置了 mem_fraction"
    if not is_cuda:
        return False, "非 CUDA 设备"
    if pp > 1:
        return False, "PP>1 暂不支持"
    if arch not in VALIDATED_ARCHITECTURES:
        return False, "架构不在白名单"
    return True, "启用自动 KV 定容"

for arch in ["DeepseekV3ForCausalLM", "SomeUnknownForCausalLM"]:
    print(arch, should_auto_kv(arch, False, True, 4, 1))
```

- **预期结果**：白名单内返回 `True`，白名单外返回 `False` 并给出原因。你就理解了"能力条件 + 白名单"的双层门禁设计。

### 知识点 4：PD 分离中的"片段传输"与异步 D2H

- **是什么**：Prefill 机器算完 KV 后要发给 Decode 机器。发送前需要把一些索引/状态从 GPU 拷到 CPU（D2H）。如果每次同步拷，会拖慢整个调度循环。
- **为什么重要**：commit 3 把 `slot = state_ids.ids(...)` 改成切片 `[req_pool_idx : req_pool_idx + 1]` 再异步搬运，本质是"批量、连续、非阻塞"。不懂这个，你在写分布式推理时很容易每步卡一次。
- **动手试试**：

```python
import torch

# 对比：单元素索引 vs 切片 —— 前者可能触发额外同步/拷贝
x = torch.arange(1000, device="cuda")
i = 42

a = x[i]                 # 单元素索引，产生 0-dim tensor
b = x[i:i+1]             # 切片，保持 1-dim，便于批量异步搬运

print(a.shape, b.shape)
print("切片后 contiguous:", b.is_contiguous())

# 异步 D2H 示例
pinned = torch.empty(1, dtype=x.dtype, pin_memory=True)
pinned.copy_(b, non_blocking=True)
torch.cuda.synchronize()
print("异步拷回 CPU:", pinned)
```

- **预期结果**：切片保持维度且连续，pinned memory + `non_blocking=True` 能异步完成。这就是 commit 3/14 里 `_DeviceRows` 和 `async_d2h` 的底层思路。

### 知识点 5：HTTP 429 vs 503 —— 负载卸除（load shedding）的语义

- **是什么**：429 = "你被限流了，稍后重试"；503 = "我过载了，可能把我踢出集群"。上游路由器对两者的处理策略完全不同。
- **为什么重要**：commit 4 新增 `SGLANG_MM_QUEUE_FULL_SHED`，让多模态队列满时返回 429 而不是 503，避免路由器误判节点故障而摘除它。这是生产可用性的细节。
- **动手试试**（用 Python 起一个最小 HTTP 服务模拟两种语义）：

```python
from http.server import BaseHTTPRequestHandler, HTTPServer

class H(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/shed":
            self.send_response(429)
            self.send_header("Retry-After", "1")
        else:
            self.send_response(503)
        self.end_headers()
        self.wfile.write(b"queue full")

HTTPServer(("127.0.0.1", 8081), H).serve_forever()
```

另开终端：

```bash
curl -i http://127.0.0.1:8081/shed   # 看到 429 + Retry-After
curl -i http://127.0.0.1:8081/over   # 看到 503
```

- **预期结果**：你能看到两种状态码和响应头差异。理解这个，你就明白为什么"错误码选错"会让整个集群雪崩。

## 🔥 重要更新

- **Commit 3（异步 D2H）与 Commit 14（pinned memory 索引）**：两处都在消灭 host sync，是 decode 吞吐优化的"隐形大头"，对延迟敏感场景影响明显。
- **Commit 8（PP PD 本地结果，默认开启）**：PD 分离 + 流水线并行的组合进一步省掉一次输出环传输，默认开启意味着这是经过验证的稳定优化。
- **Commit 13（修复 Hopper BF16x3 共享内存竞争）**：这是一个真实的正确性 bug（CUDA Graph 下会算错），对使用 mHC/DeepSeek 类模型的用户是"必须升级"的修复。
- **Commit 17（sleep 模式前先 drain 设备）**：RL 场景下 pause/resume 内存回收的竞态修复，避免"内存还没释放完就被 unmap"导致的崩溃。

## 📋 逐条解读

### 1. [Doc] cookbook: Add Muse Glimmer 1.5 cookbook (#59497)
- **代码层面**：新增 `docs/cookbook/autoregressive/Meta/MuseGlimmer1.5.mdx`，是一篇纯文档，包含安装步骤（pip/Docker）、验证矩阵（B200/H200/RTX 5090 等）、以及 DFlash-2 投机解码的配置说明。
- **新手概念课堂**：Cookbook 就像"菜谱"——告诉你这道菜（模型）用什么锅（硬件）、放多少盐（启动参数）。文档里还写了"Verified"表格，说明哪些组合真的跑通了。
- **对你有什么影响**：如果你要部署 Muse Glimmer 1.5，直接照抄命令即可，不用自己摸索参数。

### 2. [Feat] moe: Enable FlashInfer MegaMoE on Rubin (#57345)
- **代码层面**：改 `moe_hook.py` 和 `flashinfer_megamoe.py`。新增 `get_device_sm() == 107`（Rubin 架构）分支，选用 `Sm107_Mxfp8_Mxfp4_Bf16_Cutedsl_MegaMoeConfig`；同时给 `copy_or_rebind_param` 加上 `match_stride=True`，避免权重 stride 不匹配。
- **新手概念课堂**：MoE 像"专家会诊"，不同 GPU 架构（SM 编号）需要不同的"会诊流程"（kernel 配置）。`match_stride=True` 就像"搬家时要求家具摆放方向一致"，否则新家放不下。
- **对你有什么影响**：在 Rubin 新卡上跑 MoE 模型会更快、更稳；普通用户暂时无感。

### 3. [Perf] pd: Async D2H for prefill EAGLE/MTP draft inputs and DSA/Mamba state indices (#54891)
- **代码层面**：改 `disaggregation/prefill.py`。把 `state_ids.ids(mapping[req_pool_idx])` 改为切片 `mapping[req_pool_idx:req_pool_idx+1]`，把 `suffix_page_indices(...)` 改为 `state_page_indices(req_to_token[...])`，并引入 `MetadataBuffers` 支持"元数据留在设备上"的路径，减少同步 D2H。
- **新手概念课堂**：就像寄快递——以前是"每拿一件货就停下来等快递员确认"，现在是"先把货打包好，快递员一次性拉走"。
- **对你有什么影响**：PD 分离场景下 prefill 阶段的调度循环更快，整体吞吐提升。

### 4. [Feat] rust-server: Opt-in 429 instead of 503 when the multimodal queue is full (#59518)
- **代码层面**：新增环境变量 `SGLANG_MM_QUEUE_FULL_SHED`（默认 False），在 Rust 前端把"多模态队列满"从 `Overloaded`（503）改为 `Shed`（429）。涉及 `environ.py`、`config.py`、`error.rs`、`metrics.rs` 和文档。
- **新手概念课堂**：429 是"你慢点"，503 是"我病了"。路由器看到 503 可能把节点摘掉，看到 429 只会退避重试。
- **对你有什么影响**：多模态高并发时，开启该开关能避免节点被误摘，提升集群稳定性。

### 5. [Refactor] disaggregation: Add a retry hook for time-deferred batches in the prefill overlap loop (#59507)
- **代码层面**：在 `prefill.py` 新增 `_should_retry_disagg_prefill_batch()` 钩子（默认返回 False），并在 overlap 事件循环里把它加入"是否清除 skip_batch_creation"的判断条件。
- **新手概念课堂**：这是"预留接口"——先搭好插座，以后插电器（子类实现具体逻辑）就行。
- **对你有什么影响**：普通用户无感，但为后续"延迟批次自动重试"的功能铺路。

### 6. [Feat] profiler: List per-request extend and prefix lengths in detailed EXTEND step labels (#59495)
- **代码层面**：改 `step_span_utils.py`，在 EXTEND 的标注字符串末尾追加 `ext=[...] prefix=[...]`，列出每个请求的新 token 数和缓存前缀长度；文档同步更新。
- **新手概念课堂**：以前只报"总和"（像只报班级总分），现在报"每个人的分数"，才能分析滑动窗口等逐请求成本。
- **对你有什么影响**：做性能分析时，profiler 标签信息更丰富，能定位到具体请求的差异。

### 7. [Fix] [AMD] inkling2: Fit the split-K partials' pipeline stages to the device LDS (#54493)
- **代码层面**：在 `inkling2_linear.py` 新增 `lds_layout()` 和 `fit_num_stages()`，根据设备 LDS 容量自动降低 `num_stages`；gfx942（64KB）比 gfx950（160KB）少一级流水线。
- **新手概念课堂**：LDS 像"工作台面"，流水线级数像"同时摊开的半成品"。台面小就得少摊几份，否则放不下。
- **对你有什么影响**：AMD GPU 上跑 inkling2 线性层不再因 LDS 超限而失败，结果保持 bitwise 一致。

### 8. [Perf] disagg: PP PD prefill local result without the output ring, on by default (AsyncPP 4/9) (#56605)
- **代码层面**：新增环境变量 `SGLANG_ENABLE_PP_PD_LOCAL_RESULT`（默认 true）。在 Mooncake KV manager 里新增 `pp_local_result_key`、`_on_transfer_info_ready` 等逻辑，让满足条件的 PP prefill 结果留在本地而不经输出环。
- **新手概念课堂**：输出环像"传话游戏"，中间多传一手就多延迟。如果下游已经知道答案在哪，直接本地保留更省事。
- **对你有什么影响**：PP + PD 场景下减少一次传输，延迟和带宽开销都下降；默认开启说明已验证。

### 9. [Feat] server_args: Decide automatic KV sizing in one module with a validated allowlist (4/6) (#55305)
- **代码层面**：新增 `auto_kv_sizing.py`，定义 `VALIDATED_ARCHITECTURES` 白名单（GptOss、Qwen3Next、GlmMoeDsa、KimiK31、DeepseekV3、MuseSpark）和 `AutoKVSizingInputs`/`AutoKVSizingDecision` 结构，集中决定是否启用自动 KV 定容。
- **新手概念课堂**：像"新药上市白名单"——只有经过临床试验（验证）的模型才允许自动调参，其他模型走保守路径。
- **对你有什么影响**：白名单内的模型能自动获得更大 KV 容量（+6%~+30%），无需手调 `--mem-fraction-static`。

### 10. [Perf] KVShard: Eliminate host syncs in extend and KV write planning (#57942)
- **代码层面**：改 `page_interleave_pool.py`。把逐请求的 `req_to_token[req_pool_indices[i]]` 改为批量 `pages = req_to_token[req_pool_indices, :max_len:ps]` 再 `unbind(0)`；新增 `_store_local_rows` 用 Triton kernel 写行，避免 padding 行竞争。
- **新手概念课堂**：以前是"每个请求单独去仓库取货"（每次同步），现在是"列好清单一次取完"（批量异步）。
- **对你有什么影响**：KVShard 场景下 extend 和写规划阶段不再有 host sync，调度更流畅。

### 11. [Fix] cli: Clarify when sglang serve has no bundled Cookbook recipe (#59077)
- **代码层面**：改 `cli/interactive.py`，把 `NO_RECIPE_MESSAGE` 从"Cookbook 还没有命令"改为"使用默认参数，你的版本可能过旧，或 Cookbook 还没收录，请查 URL"。
- **新手概念课堂**：就像导航提示"这条路可能没收录，请自行确认"，而不是简单说"没路"。
- **对你有什么影响**：CLI 提示更友好，避免误以为模型不支持。

### 12. [Feat] sgl-router: Consume per-rank concrete KV-event endpoints for multi-node DP discovery (#59488)
- **代码层面**：改 `sgl-router/src/state/kv_events/discovery.rs`。新增 `RankEndpoints` 结构、`format_tcp_endpoint`（处理 IPv6 方括号）、`EventConfig.rank_endpoints` 字段和 `has_load_stream()`/`resolve_endpoint()` 方法。
- **新手概念课堂**：以前路由器靠"主机名 + 端口基数 + rank 号"猜地址，现在多节点引擎直接告诉它"每个 rank 的完整地址"，不用猜。
- **对你有什么影响**：多节点 DP 部署时 KV 事件订阅更可靠，IPv6 也能正确处理。

### 13. [Fix] [NVIDIA] mHC: Prevent a shared memory race in Hopper BF16x3 projections (#58862)
- **代码层面**：改 `mhc.py` 的 `_hc_mix_stats_bf16x3_kernel`，新增 `TRANSPOSE_DOT` 常量；在 Hopper（sm90）上把 `tl.dot(x, w)` 改成 `tl.dot(w.T, x.T).T`，强制走 `mma.sync` 而非 WGMMA，避免共享内存被下一轮预取覆盖。
- **新手概念课堂**：WGMMA 像"流水线机器手"，下一轮取料时可能还没放开上一轮的料；换成 `mma.sync` 就像"手动一件件来"，慢一点但不会撞车。
- **对你有什么影响**：Hopper 上跑 mHC/DeepSeek-V4 类模型时，CUDA Graph 下不再算错结果，是正确性修复。

### 14. [Perf] logprob: Stage the token-id index through pinned memory (#59491)
- **代码层面**：改 `logprob_processor.py`，把 `logprobs[pt:pt+available_len, token_ids]` 改为先用 `async_h2d(token_ids, dtype=torch.long, ...)` 异步搬到设备再索引；新增测试用 `set_sync_debug_mode("error")` 验证不再同步。
- **新手概念课堂**：Python 列表直接索引 CUDA tensor，会触发一次隐式同步拷贝；先放 pinned memory 再异步搬，就不阻塞 GPU。
- **对你有什么影响**：需要返回 logprobs 的请求延迟更低，decode 循环不再被同步拖慢。

### 15. [Fix] sgl-router: Skip BlockSizeOracle and KV subscriptions for PD decode workers (#59484)
- **代码层面**：改 `discovery.rs` 和 `index.rs`。新增 `fetch_event_config_with_mode` 返回 `(EventConfig, is_decode)`，`ServerInfoResponse` 增加 `disaggregation_mode` 字段；decode worker 的 `subscribe_kv=false`，但仍保留 load 流。
- **新手概念课堂**：decode 节点不负责"查缓存"，所以不用订阅 KV 块事件；但它要报告负载，所以 load 流保留。
- **对你有什么影响**：PD 分离部署时路由器资源开销更小，订阅更精准。

### 16. [Fix] sgl-router: Apply cache-affinity hit thresholds to DP-rank prefix pinning (#59483)
- **代码层面**：改 `config/types.rs` 新增 `AffinityConfig::is_cache_hit()`，`dp_rank.rs` 新增 `filter_prefix_depths()`；在 `cache_aware` 策略下，DP rank 的缓存前缀必须通过最小 token 数和最小命中比例阈值才计入。
- **新手概念课堂**：以前"只要有一点共同前缀就把新会话钉到那个 rank"，导致所有新会话挤在一台机器上；现在要求"共同前缀够长才算命中"。
- **对你有什么影响**：多轮对话路由更均衡，避免"共享系统提示词"把所有流量吸到单个 rank。

### 17. [Fix] RL: drain the device before sleep mode unmaps memory (#51679)
- **代码层面**：改 `torch_memory_saver_adapter.py`，在 `pause()` 前调用 `get_device_module().synchronize()`；新增测试 `test_memory_saver_pause.py` 验证多 stream 场景下 pause 前工作已 drain。
- **新手概念课堂**：sleep 模式像"关灯前先确认没人还在用电器"，否则拔插头会出事（内存被 unmap 时还有 kernel 在读）。
- **对你有什么影响**：RL 训练中 pause/resume 内存回收不再崩溃，稳定性提升。

### 18. [Chore] [AMD] monokernels: Pin sgl-amd-mono at 37ea81e8 (#59323)
- **代码层面**：改 `pyproject_other.toml`，把 `sgl-amd-mono` 的 git pin 从 `db7d6606` 更新到 `37ea81e8`。
- **新手概念课堂**：pin 住版本就像"锁定食谱版本"，保证每次构建用同一份代码，避免上游变动导致构建失败。
- **对你有什么影响**：AMD 用户构建镜像时会更稳定，用到新版 monokernel 修复。

### 19. [Fix] VLM: Bound token-space Qwen3-VL video GPU preprocessing by time chunks (#57288)
- **代码层面**：改 `multimodal_processor_mixin.py` 和 `qwen_vl_media_processing.py`。新增 `_features_go_to_host` 属性；`_resize_frames` 支持 `frames_per_call` 分块；`preprocess_qwen3_vl_video_sync` 按时间块处理，避免一次性处理整段视频导致 GPU OOM。
- **新手概念课堂**：就像"吃大蛋糕要切块吃"，一次性把 10 分钟视频的所有帧 resize 会撑爆显存，分块处理就安全了。
- **对你有什么影响**：长视频 VLM 推理不再轻易 OOM，且结果像素一致（分块不改变输出）。

### 20. [Doc] cookbook: Add Mistral 5 (Nano and Flash) deployment cookbook (#59462)
- **代码层面**：新增 `docs/cookbook/autoregressive/Mistral/Mistral-5.mdx`，介绍 Mistral 5 Nano（95B/7B）和 Flash（422B/24B）的部署，含 MXFP4 量化、1M 上下文、内置 MTP、Blackwell 自动配置等。
- **新手概念课堂**：Cookbook 像"官方食谱"，把复杂的模型架构（GDP 线性注意力 + DSA 稀疏注意力 + MoE + MTP）和硬件组合（GB300/B300/B200/H200）整理成可直接复制的命令。
- **对你有什么影响**：部署 Mistral 5 时可直接照抄，不用从零摸索量化格式和投机解码参数。

---
> 🤖 Generated by [daily-llm-tracker](https://github.com/ball-out-of-tune/daily-llm-tracker)