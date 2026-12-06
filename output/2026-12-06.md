# 🚀 vLLM & SGLang 每日更新 — 2026-12-06

> 自动生成于 2026-12-06 09:26 UTC | AI 解读: ✅ 含代码解读

## vllm
## 💡 今日关键词

- **KV Offload / 分层卸载**：把 KV Cache 从 GPU 显存“卸”到 CPU 内存或磁盘/对象存储，腾出显存给更多并发请求。今天有 6 个 commit 围绕它，说明**长上下文推理的显存瓶颈**是社区最痛的痛点之一。
- **ROCm / AMD 异构适配**：多个 commit 专门为 gfx1151、gfx950、MI355 等 AMD 架构开新路径（OCTAVE KV、FP8 MLA、Qwen4Exp fp16）。说明 **AMD GPU 正在从“能跑”走向“跑得好”**，异构计算已成主流。
- **量化精度（FP8 / MXFP8 / NVFP4）**：KV cache 和 MoE 权重都在往更低精度走。低精度不只是省显存，还涉及“clamp 语义”“scale 粒度”等正确性细节——**量化不只是 cast，是数值契约**。
- **JIT 与编译期固化**：多个 commit 在消除“服务期间触发 Triton JIT 编译”的抖动（gather/scatter、SVE 向量化）。说明**首 token 延迟（TTFT）和尾延迟稳定性**已成为性能优化主战场。
- **进程隔离与 CUDA context**：API server 进程不该初始化 CUDA。说明**多进程架构下的资源边界**越来越被重视，避免“API 进程占显存/建 context”这种隐性 bug。

## 🧪 重要知识点 & 动手实验

- **知识点 1：KV Offload 的“保留集（retention）”与延迟释放**
  - **是什么**：卸载到 CPU 的 KV block 可能被“租借/保留”（lease），即使被驱逐也不能立刻回收；延迟释放时如果忘了从保留集里删掉，统计就会自相矛盾（retained > resident）。
  - **为什么重要**：这类 bug 不会崩，只会让监控指标错乱、容量判断失真，进而导致 OOM 或命中率异常。真实系统里“账本一致性”比功能正确更难保证。
  - **动手试试**：写一个最小“账本”模拟，验证删 key 时必须同步更新保留集。
    ```python
    class Ledger:
        def __init__(self):
            self.resident = set()
            self.retained = set()
        def evict(self, k, deferred=False):
            self.resident.discard(k)
            if not deferred:
                self.retained.discard(k)  # 关键：非延迟释放要删
        def defer_release(self, k):
            self.retained.discard(k)      # 修复点：延迟释放也要删
            # 但 chunk 回收推迟
    L = Ledger()
    L.resident = {1, 2}; L.retained = {1}
    L.evict(1, deferred=True); L.defer_release(1)
    assert len(L.retained) <= len(L.resident)  # 不变式
    print("不变式成立")
    ```
  - **预期结果**：不调用 `defer_release` 时断言失败；调用后通过。体会“不变式”是排查统计类 bug 的利器。

- **知识点 2：Triton kernel 的 specialization（特化）与 JIT 抖动**
  - **是什么**：Triton 默认会按指针对齐、stride 是否常量等生成多个 kernel 变体；输入形状一变就触发重新 JIT，服务期间造成延迟尖刺。
  - **为什么重要**：`do_not_specialize` 能减少变体数量，让“小/大/非对齐/跨步”输入复用同一份编译产物。不懂就会在线上看到莫名的首请求卡顿。
  - **动手试试**：
    ```python
    import torch, triton, triton.language as tl

    @triton.jit(do_not_specialize=["stride"])
    def add_k(x_ptr, y_ptr, n, stride, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < n
        tl.store(y_ptr + offs, tl.load(x_ptr + offs * stride, mask=m), mask=m)

    x = torch.arange(64, device="cuda", dtype=torch.float32)
    y = torch.empty_like(x)
    for s in (1, 1, 1):  # 相同 stride 只编译一次
        add_k[(1,)](x, y, 64, s, BLOCK=64)
    print("kernel 变体数:", len(add_k.device_caches[0][0]))
    ```
  - **预期结果**：变体数为 1（去掉 `do_not_specialize` 后对 stride 变化会增多），直观理解“编译缓存”机制。

- **知识点 3：FP8 量化的“clamp 语义”与后端契约**
  - **是什么**：SwiGLU 有 `swiglu_limit` 时，gate 要 clamp 到上限、up 要 clamp 到 ±limit；某些 AITER 版本接受参数却静默丢弃，结果数值悄悄错。
  - **为什么重要**：量化后端“参数被吞”是最隐蔽的 bug——不报错、不崩溃，只是精度不对。真实项目要靠“能力探测 + 显式拒绝”兜底。
  - **动手试试**：
    ```python
    import torch, torch.nn.functional as F
    def swiglu(gate, up, limit=None):
        if limit is not None:
            gate = gate.clamp(max=limit)
            up = up.clamp(-limit, limit)
        return F.silu(gate) * up
    g = torch.tensor([20.0, -20.0]); u = torch.tensor([20.0, -20.0])
    print("无 clamp:", swiglu(g, u))
    print("有 clamp:", swiglu(g, u, limit=10.0))  # 结果显著不同
    ```
  - **预期结果**：两组数值差异明显，理解“clamp 不是可选项而是数值契约”。

- **知识点 4：进程隔离——别在 API server 里建 CUDA context**
  - **是什么**：`torch.cuda.current_device()` 等调用会隐式初始化 CUDA context，占显存、拖慢 fork、干扰多进程。
  - **为什么重要**：API server 只该做 HTTP/调度；能力查询应走 NVML 或延迟到 worker 进程。否则会出现“明明没跑模型却占了几百 MB 显存”。
  - **动手试试**：
    ```python
    import torch
    print("初始化前:", torch.cuda.is_initialized())
    torch.cuda.current_device()   # 隐式初始化
    print("初始化后:", torch.cuda.is_initialized())
    # 对比：用 NVML 查询能力不建 context（伪代码）
    # import pynvml; pynvml.nvmlInit(); ...
    ```
  - **预期结果**：`False → True`，直观看到“一次查询 = 一个 context”的代价。

- **知识点 5：模型权重映射（WeightsMapper）与 checkpoint 兼容**
  - **是什么**：不同 checkpoint（如 Sirocco vs Cohere ASR）层命名不同，用正则/子串/前缀映射把 HF 权重名翻译成 vLLM 模块名。
  - **为什么重要**：新模型接入 80% 工作量在“名字对不上”。映射写错不会报错，只会随机初始化 → 输出乱码。
  - **动手试试**：
    ```python
    import re
    mapping = {
        r"^(model\.decoder\.layers\.\d+\.)self_attn\.": r"\1first_sub_layer.",
        ".self_attn.q_proj.": ".self_attn.linear_q.",
        ".input_layernorm.": ".layer_norm_1.",
    }
    def translate(name):
        for pat, rep in mapping.items():
            name = re.sub(pat, rep, name)
        return name
    print(translate("model.decoder.layers.3.self_attn.q_proj.weight"))
    ```
  - **预期结果**：输出 `model.decoder.layers.3.first_sub_layer.self_attn.linear_q.weight`，理解“权重名翻译”是模型适配的核心工作。

## 🔥 重要更新

- **#71923（KV Offload 延迟释放漏删保留 key）**：修复统计不变式被破坏的 bug，避免 `retained > resident` 导致容量判断失真——监控可信度的基础修复。
- **#69997（Tiering 二级层后台初始化）**：让引擎在 CPU 卸载未就绪时也能服务请求，显著缩短启动到可服务的窗口，对生产部署体验影响大。
- **#67756（API server 不建 CUDA context）**：修正进程资源边界，避免 API 进程隐性占显存/拖慢多进程，对多进程部署稳定性有实质收益。
- **#68540（LMCache MP connector 同步到 0.5.8）**：默认改用 POSIX fd 导出，扩展 KV cache 开箱即用，减少用户配置踩坑。

## 📋 逐条解读

### 1. [KV Offload] Carry Request.session_id into ReqContext (#70251)
- **代码层面**：`vllm/v1/kv_offload/base.py` 的 `ReqContext` 新增 `session_id` 字段（`kw_only=True`），`scheduler.py` 的 `_create_req_context` 把 `req.session_id` 传进去；测试覆盖“位置参数不被打乱”和“session_id 被保留”。
- **新手概念课堂**：`ReqContext` 像一张“请求档案卡”，以前只记 request_id；现在多记一个“会话号”。用 `kw_only` 是为了避免插在中间把后面的位置参数挤歪——就像排队时新来的人只能站队尾，不能插队。
- **对你有什么影响**：使用 KV 卸载 + 多轮会话时，卸载层能识别同一会话，为后续按会话做缓存/租约策略打基础；普通用户暂时无感。

### 2. [Bugfix][KV Offload] Drop the retained key when a promotion's chunk release is deferred (#71923)
- **代码层面**：`tiering/manager.py` 的 `defer_write_release` 在 `_policy.remove(key)` 后补了一行 `self._retention.on_chunk_evicted(key)`；新增测试验证“延迟释放后保留百分比归零”。
- **新手概念课堂**：想象图书馆“预约保留书架”：书被下架了但预约还在，统计时“保留数”不能超过“在架数”。这里漏删导致账本对不上，监控指标就会撒谎。
- **对你有什么影响**：CPU 卸载的保留率指标恢复可信，容量规划不再被错误数字误导，减少“看着还有空间却 OOM”的困惑。

### 3. [Perf][KV Offload] Stop the stale SWA block scan at the offload limit (#71901)
- **代码层面**：调度器里扫描“过期滑动窗口 block”的循环，在 `offload_prompt_only` 模式下遇到卸载 token 上限就提前停止，不再每步重读解码请求的所有 block；测试用计数列表断言索引读取次数 < 解码 block 数。
- **新手概念课堂**：滑动窗口注意力像“只看最近 N 个词的窗口”。每步都从头扫一遍窗口外的旧 block 是 O(n²) 的无用功——就像每次翻书都从第一页找当前页。
- **对你有什么影响**：长解码 + prompt-only 卸载场景下，每步调度开销显著下降，长输出更流畅。

### 4. [KV Offload] Initialize Tiering secondary tiers in the background (#69997)
- **代码层面**：`async_init` 从“仅单层”扩展到 Tiering；文档新增“后台初始化”章节，说明 P2P/对象存储在 worker 就绪后后台注册内存，FS 层仍同步；新增 `async_init_pin_pace` 参数与大量测试。
- **新手概念课堂**：像餐厅“先开门营业，后厨慢慢备菜”——引擎先能接请求，CPU 卸载没准备好时只是“不命中、不存储”，而不是干等启动。
- **对你有什么影响**：大内存机器启动更快可用；但要注意文档警告：后台准备不减少最终内存需求，容器内存限制太小仍可能 OOM。

### 5. [Bugfix][KV Offload][P2P] Track pending abort acks after a crossed TransferDone (#56471)
- **代码层面**：P2P session 在“abort 与 TransferDone 交叉到达”时，仍跟踪 abort ack 到原始 deadline；新增测试覆盖 ack 到达/超时、ID 复用、对称/PD 两种模式。
- **新手概念课堂**：像快递“已签收”和“取消申请”同时到达——不能因为签收就把取消单丢了，否则对端永远等一个不会来的确认。
- **对你有什么影响**：P2P 卸载在请求取消场景下不再泄漏 session/挂起，长时间运行更稳。

### 6. [ROCm] OCTAVE KV on GFX1151 (#65696)
- **代码层面**：`CMakeLists.txt` 把 `gfx1151` 加入 OCTAVE KV 编译架构；`octave_arch.cuh` 新增 `OCTAVE_WMMA_TARGET` 宏和 host 侧 `is_wmma_arch()`；WMMA decode/prefill kernel 注释与错误信息同步更新。
- **新手概念课堂**：OCTAVE 是低精度 KV 压缩方案，WMMA 是 AMD 的矩阵指令。以前只认 gfx1100/gfx942，现在把 RDNA3.5（gfx1151）也纳入——像给新显卡开了“专用加速通道”。
- **对你有什么影响**：用 Strix Halo 等 gfx1151 设备的用户可启用 OCTAVE KV，省显存、提吞吐。

### 7. [ROCm][DSv4.1] Enable Tensor scale FP8 KV Cache for Sparse MLA of Mono Kernel (#67560)
- **代码层面**：`test_dsv41_mono_decode.py` 新增 `plain_fp8_kv` 标记与参数化测试；Mono 层在 `kv_cache_dtype=fp8_e4m3` 时走 whole-layer kernel，FFN-only 层也记录该标记；CI 增加 fp8 用例。
- **新手概念课堂**：MLA（多头潜在注意力）的 KV 压缩 + FP8 存储，等于“先压缩再降精度”双重省显存。tensor scale 是“整个张量一个缩放因子”，比 per-block 更省元数据。
- **对你有什么影响**：DeepSeek V4.1 在 AMD 上用 FP8 KV cache 可跑 monokernel 快路径，显存占用更低。

### 8. [ROCm][Bugfix] Keep clamped FP8 MoE off AITER builds that drop swiglu_limit (#70626)
- **代码层面**：文档说明 AITER ≥ v0.1.30 才支持 FP8 专家的 SwiGLU clamp；测试新增 `swiglu_limit` 参考实现与多组 clamp 用例；内核选择在旧 AITER 上回退 Triton 或显式报错。
- **新手概念课堂**：SwiGLU 的 clamp 是模型数值契约的一部分。后端“接受参数但静默丢弃”比报错更危险——像餐厅收了“不要辣”的单却照放辣椒。
- **对你有什么影响**：设了 `swiglu_limit` 的模型在旧 AITER 上不会悄悄算错；显式 `--moe-backend aiter` 会直接失败提醒你升级。

### 9. [Tiered-Offloading][Performance] Lazy CPU block allocation for FS tier (#60128)
- **代码层面**：文档规定 `submit_load()` 收到的 `TransferJob` 是“未物化”的，必须调 `job_metadata.materialize()` 才能读 `keys/chunk_ids`；新增 `test_tiering_promotions.py` 验证 CPU 层装不下时的部分加载行为。
- **新手概念课堂**：像搬家时“先下单、后打包”——只有真正要搬的箱子才分配空间，避免为可能失败的提升操作预先占满 CPU 池。
- **对你有什么影响**：FS 二级层提升更省 CPU 内存，命中率与显存利用率更平衡；自定义二级层作者需按新契约实现。

### 10. [Model] Support Sirocco-ASR-v1 checkpoints in Cohere ASR (#71707)
- **代码层面**：`cohere_asr.py` 新增 `HybridAsrForConditionalGeneration`，用 `WeightsMapper` 的正则/子串/前缀规则把 Sirocco 的 HF 权重名映射到 Cohere ASR 模块；注册表与文档同步。
- **新手概念课堂**：不同厂商给同一套结构起不同名字（`q_proj` vs `linear_q`），映射表就是“翻译词典”。翻错一个名字，那层权重就随机初始化，输出直接崩。
- **对你有什么影响**：可直接 `vllm serve AI71ai/Sirocco-ASR-v1` 做语音识别，无需手改权重。

### 11. [Perf][Qwen4Exp] Optimize SM100 decode hc_down_silu PDL prefetch and H=2048 skinny GEMM plans (#71876)
- **代码层面**：`skinny_gemm_plans.py` 为 `(64,2048)`、`(1,2048)`、`(256,2048)` 等形状新增 TP=16 及 Qwen4MoE 的 `(1024,2048)`、`(2048,512)`、`(256,8192)` 计划；测试把 `num_tokens` 参数扩展到 1/2/3/4。
- **新手概念课堂**：skinny GEMM 是“瘦长矩阵乘法”（行少列多），decode 阶段典型形态。为每个形状预置 tile/unroll/vector_width 配置，等于“按菜谱提前配好料”，避免运行时调参。
- **对你有什么影响**：Qwen4 系列在 SM100 上 decode 更快，小 batch 场景收益明显。

### 12. [ROCm][Model] Qwen4Exp: serve the AMD path in fp16 (#60650)
- **代码层面**：`amd/model.py`、`mtp.py` 把 `params_dtype=torch.bfloat16` 改为 `torch.get_default_dtype()`；测试把 `use_fp8` 参数改为 `kv_dtype ∈ {bf16, fp16, fp8}` 三态。
- **新手概念课堂**：硬编码 bf16 会让“用户想用 fp16”失效。改成读默认 dtype，等于“跟随全局设置”，而不是“自作主张”。
- **对你有什么影响**：AMD 上可用 fp16 服务 Qwen4Exp，某些硬件 fp16 吞吐更好；KV cache 三种精度都有测试覆盖。

### 13. [Bugfix][ROCm][Qwen4Exp][1/N] MTP draft inherits the target's --quantization-config (#71967)
- **代码层面**：`mtp/config.py` 新增 `draft_quantization_config()`，当 draft 未单独指定量化时深拷贝 target 的量化配置；新增测试验证“继承但不共享对象”“独立 draft 不继承”。
- **新手概念课堂**：MTP（多 token 预测）草稿头通常和主模型在同一个 checkpoint 里，量化方式应一致。用 `copy` 而非引用，避免两边改配置互相污染。
- **对你有什么影响**：MTP 投机解码在量化模型上不再因配置不一致而报错或精度异常。

### 14. [Perf][ROCm][Qwen4Exp][2/N] --monokernel: Qwen4-35B-A3B decode and MTP verify steps as persistent FlyDSL launches (#71973)
- **代码层面**：新增 `amd_specialized_decode/` 下三个测试文件；`Qwen4ExpModel.mono_forward` 在有多模态 `inputs_embeds` 时仍把 token ids 交给 monokernel，在无 ids 或有 PP 中间张量时拒绝；CI 逐文件列出测试。
- **新手概念课堂**：persistent kernel 是“一次启动、循环干活”的 kernel，省去每步启动开销。monokernel 把 decode 的多个小算子合成一个大 launch，像“一趟车送完所有快递”。
- **对你有什么影响**：Qwen4-35B-A3B 在 gfx950 上 decode/MTP verify 更快；多模态输入也能走快路径。

### 15. [Perf][ROCm][Qwen4Exp][3/N] No Triton JIT during serving for GDN state gather/scatter and QSA index expand (#71992)
- **代码层面**：`gather_initial_states.py` / `scatter_states.py` 的 `@triton.jit` 增加 `do_not_specialize`（state_ptr、stride 等）与 `do_not_specialize_on_alignment`；测试从 `is_cuda()` 放宽到 `is_cuda_alike()` 并新增“所有 batch 布局只产生一个变体”的测试。
- **新手概念课堂**：Triton 默认按对齐/stride 生成多个 kernel 变体，输入一变就重新 JIT。`do_not_specialize` 等于“告诉编译器这些参数别特化”，把变体数压到 1。
- **对你有什么影响**：服务期间不再因 batch 布局变化触发 JIT 编译，尾延迟更稳；ROCm 也能跑这些融合 kernel。

### 16. [Qwen4Exp] Support the NVFP4 KV cache for QSA on SM11x-12x (#72087)
- **代码层面**：新增 `qsa_nvfp4_triton.py` 并在 `qsa.py`/`qsa_indexer.py` 接入；测试新增 `requires_triton_nvfp4` 与 `_dequantize_nvfp4` 参考实现；CI 增加 DGX Spark SM12 用例。
- **新手概念课堂**：NVFP4 是 4-bit 浮点（带 per-16 元素 scale），比 FP8 再省一半显存。SM11x-12x 没有 PrimTS 原生 NVFP4，所以用 Triton 实现兜底。
- **对你有什么影响**：新架构（如 DGX Spark）上 Qwen4 可用 4-bit KV cache，长上下文显存压力大降。

### 17. [CPU] Added SVE128 and SVE256 support to vectorizer backend (#50573)
- **代码层面**：`cpu_extension.cmake` 检测 `sve`，为 `_C_SVE128`/`_C_SVE256` 分别用 `-msve-vector-bits=128/256` 编译；定义 `AT_BUILD_ARM_VEC256_WITH_SLEEF`；`cpu_tanhf_neon.hpp` 移到 `neon/` 子目录。
- **新手概念课堂**：SVE 是 ARM 的可伸缩向量指令，向量宽度可变（128/256/512 位）。按 128/256 分别编译，等于“给不同宽度的车道各修一条专用道”。
- **对你有什么影响**：ARM 服务器（如 Graviton、Grace）上 CPU 推理的向量化 kernel 更快；`sleef` 数学库启用 256 位 SIMD。

### 18. [Refactor][Models] Remove dead code from modeling files (#72092)
- **代码层面**：`dead_code_allowlist.txt` 删除约 200 行“历史遗留未使用属性/方法”条目；`check_dead_code.py` 增加 `PreTrainedConfig` 别名；多个模型文件与测试同步删除死代码。
- **新手概念课堂**：死代码像“衣柜里三年没穿的衣服”——占地方、误导读者、增加维护成本。定期清理能让新贡献者更快读懂。
- **对你有什么影响**：模型文件更干净，读源码时少踩“这个属性到底谁在用”的坑；无功能变化。

### 19. [Bugfix] Do not create CUDA contexts in API server processes (#67756)
- **代码层面**：`platforms/cuda.py` 的 `is_arch_support_pdl` 从 `torch.cuda.current_device()` 改为不建 context 的查询；`deep_gemm` 的 `has_deep_gemm_sparse_mqa` 延迟到 CUDA 已初始化后再 `set_pdl`；新增 spawn 进程测试断言“查询后 CUDA 仍未初始化”。
- **新手概念课堂**：CUDA context 像“进 GPU 机房的通行证”，建一次就占显存、影响 fork。API server 只该做 HTTP，不该进机房。
- **对你有什么影响**：API 进程不再隐性占显存、fork 更轻；多进程部署更干净。

### 20. [KV Connector] Sync the builtin LMCache MP connector with LMCache v0.5.8 (#68540)
- **代码层面**：`requirements/kv_connectors.txt` 与 ROCm Dockerfile 升到 `lmcache==0.5.8`；文档新增 MP 模式配置表（`server_urls`、`mq_timeout`、`eager_prefetch` 等）；默认改为 POSIX fd 导出，`use_vmm_api: false` 才回退 legacy IPC。
- **新手概念课堂**：MP（多进程）模式下 LMCache server 与 vLLM 分进程，KV cache 要通过共享内存/fd 传递。默认从 CUDA IPC 换成 POSIX fd，等于“换一种更通用的共享方式”，让扩展 KV cache 开箱即用。
- **对你有什么影响**：升级 LMCache 后默认配置即可配合 `--enable-extensible-kv-cache`；跨节点多 server 可用 `server_urls` 指定。

## sglang
## 💡 今日关键词（放在最前面！）

- **关键词：插件化（Plugin）** —— 把"可插拔的扩展点"做成运行时加载的模块，不改主程序就能扩展功能。
  - **为什么社区在关注**：Commit 1 把插件加载补进了 tokenizer worker 进程，说明 sglang 正在把"多进程架构"和"可扩展性"两个目标同时推进——插件系统要覆盖所有子进程，而不是只覆盖主进程。
  - **对新手意味着什么**：如果你在学 Python 的 `importlib.metadata` / entry points 机制，这就是真实工业级用法；学会写一个"注册钩子"的插件，就能给推理框架加自定义行为。

- **关键词：异构计算（Heterogeneous Computing）** —— 同一份代码要跑在 NVIDIA GPU、AMD ROCm、华为 Ascend NPU 等不同硬件上。
  - **为什么社区在关注**：今天 20 个 commit 里至少 6 个是 NPU/AMD 相关（Commit 2、5、7、8、19），说明 sglang 已经从"CUDA 优先"转向"多硬件一等公民"。
  - **对新手意味着什么**：只学 CUDA 已经不够了，懂 ROCm/HIP、懂 Ascend CANN、懂"如何抽象出硬件无关层"是稀缺技能。

- **关键词：KV Cache 与显存预算（Memory Budget）** —— 推理时 KV 缓存占多少显存、怎么算、怎么省，是决定吞吐的核心。
  - **为什么社区在关注**：Commit 9 修的是"显存预算提示算错导致启动失败"，Commit 8 是"KV cache 按层切分"，Commit 19 是"KV offload 到主机内存"——三条都在同一个战场。
  - **对新手意味着什么**：想做大模型推理优化，KV cache 管理是必修课，`--mem-fraction-static` 这类参数背后的数学值得亲手推一遍。

- **关键词：请求级动态配置（Per-request Config）** —— 同一个服务实例，不同请求用不同的 LoRA、不同的精度、不同的注意力后端。
  - **为什么社区在关注**：Commit 3（per-request LoRA）、Commit 10（per-step 精度）都在做"服务端一套、请求端千变"。
  - **对新手意味着什么**：这是多租户推理服务的核心设计模式，学会"动态批处理签名（dynamic batch signature）"概念，就理解了为什么不同配置的请求不能合批。

- **关键词：安全与健壮性（Safety & Robustness）** —— 路径穿越防护、安全反序列化、边界条件 clamp。
  - **为什么社区在关注**：Commit 16 防 S3 路径穿越、Commit 11 修 SafeUnpickler 兼容、Commit 13 clamp 索引——说明项目进入"生产可用"阶段，开始认真处理边角 case。
  - **对新手意味着什么**：写业务代码时"happy path 能跑"只是及格线，安全边界和异常路径才是区分工程师水平的标尺。

---

## 🧪 重要知识点 & 动手实验

- **知识点 1：插件钩子机制（Hook Registry + entry points）**
  - **是什么**：主程序在关键位置留"钩子"，第三方包通过 Python 的 entry points 声明"我要挂到这个钩子上"，运行时动态加载。Commit 1 就是让 tokenizer 子进程也执行 `load_plugins()`。
  - **为什么重要**：多进程架构里，主进程加载了插件不代表子进程也加载了——子进程是 `fork`/`spawn` 出来的新解释器，模块状态不共享。不懂这点，你会遇到"主进程好好的，worker 里插件没生效"的诡异 bug。
  - **动手试试**：
    ```python
    # 1. 建一个最小插件包
    mkdir -p myplugin/myplugin && cd myplugin
    cat > pyproject.toml <<'EOF'
    [project]
    name = "myplugin"
    version = "0.1.0"
    [project.entry-points."sglang.plugins"]
    my-hook = "myplugin.main:register"
    EOF
    cat > myplugin/main.py <<'EOF'
    def register():
        print("[myplugin] hook registered in PID", __import__("os").getpid())
    EOF
    pip install -e .

    # 2. 用 importlib.metadata 枚举并加载（模拟 sglang 的做法）
    python -c "
    from importlib.metadata import entry_points
    for ep in entry_points(group='sglang.plugins'):
        print('found:', ep.name, '->', ep.value)
        ep.load()()
    "
    ```
  - **预期结果**：看到 `found: my-hook -> myplugin.main:register` 和 `[myplugin] hook registered in PID xxxx`。如果你再用 `multiprocessing.Process` 起一个子进程并在里面调 `load_plugins()`，会看到不同的 PID——这就是 Commit 1 要解决的问题。

- **知识点 2：显存预算的数学（mem-fraction-static）**
  - **是什么**：`--mem-fraction-static` 表示"模型权重加载完后，允许 KV cache 等动态分配使用剩余显存的百分比"。Commit 9 修的是：当预算不够时给出的"建议值"没把多模态预留和 draft KV ring 算进去，导致建议值本身也启动失败。
  - **为什么重要**：这个参数设小了浪费显存、设大了 OOM。公式本质是 `可用 = 总显存 × fraction - 权重 - 固定预留`，漏掉任何一项固定预留，建议值就是错的。
  - **动手试试**：
    ```python
    # 复现 Commit 9 的数学：为什么旧公式会建议一个仍然失败的 fraction
    total_gb = 80.0        # A100 80GB
    weights_gb = 3.4       # 模型权重
    mm_reserve_gb = 2.0    # 多模态预留（不随 fraction 缩小）
    draft_ring_gb = 1.5    # draft KV ring（不随 fraction 缩小）

    # 旧公式：只考虑权重
    available = total_gb - weights_gb
    old_min = 1 - available / total_gb
    print(f"旧建议 fraction = {old_min:.3f}")

    # 新公式：把固定预留也扣掉
    new_min = 1 - (available - mm_reserve_gb - draft_ring_gb) / total_gb
    print(f"新建议 fraction = {new_min:.3f}")

    # 验证：用旧建议值算实际可给 KV 的显存
    kv_old = total_gb * old_min - weights_gb - mm_reserve_gb - draft_ring_gb
    kv_new = total_gb * new_min - weights_gb - mm_reserve_gb - draft_ring_gb
    print(f"旧建议下 KV 可用 = {kv_old:.2f} GB  (负数=启动失败)")
    print(f"新建议下 KV 可用 = {kv_new:.2f} GB")
    ```
  - **预期结果**：旧建议下 KV 可用为负数（正是 Commit 9 描述的"0.08 仍然失败"），新建议下刚好为 0 附近。你就理解了为什么"固定预留项"必须从分母里扣。

- **知识点 3：安全反序列化（SafeUnpickler 与 `__reduce_ex__`）**
  - **是什么**：`pickle.loads` 能执行任意代码，所以生产环境用白名单版 `SafeUnpickler`。Commit 11 发现 CPython 3.11.0–3.11.4 的 `Enum.__reduce_ex__` 会生成 `(getattr, (cls, name))`，而 `getattr` 被白名单拦了，于是枚举反序列化失败。
  - **为什么重要**：跨进程/跨机器传对象（多模态数据、RPC 参数）都靠 pickle。安全白名单和标准库实现细节的冲突，是典型的"版本兼容坑"。
  - **动手试试**：
    ```python
    import pickle
    from enum import Enum

    class Modality(Enum):
        IMAGE = 1
        # 关键修复：按值重建，而不是按名字 getattr
        def __reduce_ex__(self, protocol):
            return type(self), (self.value,)

    m = Modality.IMAGE
    blob = pickle.dumps(m)
    print("pickle 里是否含 b'getattr':", b"getattr" in blob)
    print("反序列化结果:", pickle.loads(blob))

    # 对比：去掉 __reduce_ex__ 再看
    class Plain(Enum):
        IMAGE = 1
    blob2 = pickle.dumps(Plain.IMAGE)
    print("默认实现含 b'getattr':", b"getattr" in blob2)
    ```
  - **预期结果**：自定义 `__reduce_ex__` 的版本输出 `False` 且能正常 round-trip；默认版本在部分 Python 版本上含 `getattr`。这就解释了 Commit 11 的修复逻辑。

- **知识点 4：路径穿越防护（Path Traversal）**
  - **是什么**：从 S3 下载文件时，key 是任意字符串，如果 key 是 `../../etc/passwd`，直接 `os.path.join` 会写到模型目录外面。Commit 16 用 `os.path.realpath` 校验目标路径必须在 `local_dir` 之下。
  - **为什么重要**：这是 OWASP Top 10 级别的漏洞。任何"用户可控的路径拼接"都必须做规范化 + 前缀校验，而不是简单 `startswith`（因为 `/a/bc` 会误匹配 `/a/b`）。
  - **动手试试**：
    ```python
    import os, tempfile

    local_dir = tempfile.mkdtemp()
    base = "s3://bucket/model/"

    def safe_join(local_dir, base, key):
        dest = os.path.join(local_dir, key.removeprefix(base))
        # 注意末尾的 os.sep，防止 /a/bc 误匹配 /a/b
        if not os.path.realpath(dest).startswith(os.path.realpath(local_dir) + os.sep):
            raise ValueError(f"key {key!r} escapes local dir")
        return dest

    for key in ["s3://bucket/model/config.json", "s3://bucket/model/../../etc/passwd"]:
        try:
            print("OK:", safe_join(local_dir, base, key))
        except ValueError as e:
            print("BLOCKED:", e)
    ```
  - **预期结果**：第一个 key 通过，第二个抛 `ValueError`。再试试把 `+ os.sep` 去掉，构造 `local_dir="/tmp/abc"`、key 解析到 `/tmp/abcd/x`，你会发现 `startswith` 误判——这就是为什么必须加分隔符。

- **知识点 5：动态批处理签名（Dynamic Batch Signature）**
  - **是什么**：推理服务会把多个请求合成一个 batch 提升吞吐。但两个请求如果"配置不同"（不同 LoRA、不同注意力后端、不同精度计划），就不能合批。Commit 3 和 Commit 10 都强调"参与 dynamic-batch signature"。
  - **为什么重要**：这是"服务端灵活性"和"批处理吞吐"之间的核心权衡。理解 signature 包含哪些字段，才能预测什么时候吞吐会掉。
  - **动手试试**：
    ```python
    from dataclasses import dataclass, field

    @dataclass(frozen=True)
    class Request:
        prompt: str
        lora: tuple = ()            # 参与签名
        attn_backend: str = "fa"    # 参与签名
        max_tokens: int = 128       # 不参与签名（不影响计算图）

    def signature(r: Request):
        # 只有影响"计算图/权重"的字段进签名
        return (r.lora, r.attn_backend)

    reqs = [
        Request("a", lora=("anime",), attn_backend="fa"),
        Request("b", lora=("anime",), attn_backend="fa"),
        Request("c", lora=("pixel",), attn_backend="fa"),
        Request("d", lora=("anime",), attn_backend="sage_attn"),
    ]
    from collections import defaultdict
    batches = defaultdict(list)
    for r in reqs:
        batches[signature(r)].append(r.prompt)
    for sig, ps in batches.items():
        print(f"batch sig={sig} -> prompts={ps}")
    ```
  - **预期结果**：输出 3 个 batch：`a,b` 合批；`c` 单独；`d` 单独。你就直观理解了为什么"per-request LoRA 会让不同 LoRA 的请求无法合批"。

---

## 🔥 重要更新

- **Commit 18 + Commit 6（sgl-router 重试默认开启）**：`--retry-max-attempts` 默认从 1 改成 2，即"默认重试一次"，并且没有未尝试的 worker 时跳过退避等待。这是行为变更，所有用 sgl-router 的部署都会受影响——好处是瞬时故障自动恢复，坏处是延迟敏感场景可能多一次往返。
- **Commit 3（diffusion 请求级 LoRA）**：扩散模型服务现在支持每个请求自己选 LoRA，还带 LRU 淘汰（`--max-loaded-loras` 默认 8）。这是多租户图像生成服务的关键能力，但要注意"请求级 LoRA 必须走 dynamic merge 模式"，与已合并的 server LoRA 互斥。
- **Commit 19（NPU 原生 LIM + CopySFA KV offload）**：Ascend 上新增 KV cache 卸载到主机内存的原生算子，并升级了 kernel 版本。对国产硬件部署是重大利好，但依赖特定 sgl-kernel-npu wheel 版本。
- **Commit 9（显存预算提示修正）**：修的是"按报错提示改参数、改了还是报错"的死循环，属于体验级但很扎心的 bug。

---

## 📋 逐条解读

### 1. [Fix] http_server: Load plugins in tokenizer workers (#54329)
- **代码层面**：`python/sglang/srt/entrypoints/http_server.py` 的 `init_multi_tokenizer()` 里，在 `suppress_noisy_warnings()` 之后加了一行 `load_plugins()`。因为多 tokenizer 模式下 worker 进程是独立启动的，不会重跑 launcher 模块，之前插件只在主进程生效。同时新增了单测 `test_http_tokenizer_worker_plugins.py`。
- **新手概念课堂**：想象一家连锁餐厅，总部（主进程）贴了"今日特供"海报，但分店（worker 进程）是独立开门营业的，看不到总部海报。这个 commit 就是让每家分店开门时也贴一遍海报。
- **对你有什么影响**：如果你用插件给 sglang 加自定义行为，并开了 multi-tokenizer 模式，之前插件在 tokenizer 侧静默失效，现在会正常工作。

### 2. [Feat] [AMD] weight-cache: Add HIP VMM support to vmm_fd (#54956)
- **代码层面**：`arg_groups/fields/model.py` 更新了 `vmm_fd` 的帮助文案（CUDA 或 HIP）；`unquant.py` 把 aiter MoE 预 shuffle 的判断抽成 `aiter_unquantized_moe_preshuffle_enabled()` 函数；`weight_checker.py` 在 weight cache 激活时禁止 `reset_tensors`（因为 HIP vmm_fd 映射是只读的）。核心改动在 VMM 文件描述符传递层，让 AMD ROCm 也能用 `vmm_fd` 传输权重。
- **新手概念课堂**：VMM（Virtual Memory Management）就像"先租一块虚拟地址，再把物理内存贴上去"。`vmm_fd` 是把这块映射通过文件描述符传给另一个进程——CUDA 和 HIP 各自的 API 不同，但语义一致。只读映射意味着"你可以读，但不能原地改"，所以 weight checker 的"原地写"操作必须禁止。
- **对你有什么影响**：AMD 用户现在可以用 weight cache 的 `vmm_fd` 模式（daemon 退出后 engine 仍能保留权重）；但开了 weight cache 就不能用 weight reset 功能。

### 3. [Feat] diffusion/lora: Select LoRA adapters per request (#55146)
- **代码层面**：扩散服务新增 `--lora-paths NAME=PATH`、`--max-loaded-loras`、`--allow-request-lora-paths` 三个参数；请求体新增 `lora` 字段（支持单个对象或列表，含 `name`/`path`/`scale`/`target`）。`/v1/images/generations`、`/v1/images/edits`、`/v1/videos` 都支持。文档明确列出互斥组合：与 merge 模式、torch.compile、disaggregation 等不兼容。
- **新手概念课堂**：以前 LoRA 像"餐厅固定菜单"，换菜要重启服务；现在像"自助点餐"，每个顾客（请求）自己选。但厨房（GPU）一次只能同时备几道菜，所以有 `--max-loaded-loras` 的 LRU 淘汰，且"不同点餐的顾客不能拼桌"（不同 LoRA 请求不合批）。
- **对你有什么影响**：做图像/视频生成的多租户服务，不用为每个 LoRA 起一个实例了；但要注意请求级 LoRA 必须用 `--lora-merge-mode dynamic`，且开了 `--enable-torch-compile` 会启动失败。

### 4. [Fix] diffusion/minimax-h3: Accept --task, --target and --conditions in sglang generate (#55631)
- **代码层面**：`minimax_h3.py` 的 `MiniMaxH3PipelineConfig` 新增 `add_pipeline_cli_args()` 静态方法，注册 `--task`（t2va/fl2va/ref2va）、`--target`（JSON）、`--conditions`（JSON 列表）三个 CLI 参数，值与 HTTP 视频请求字段一致。文档同步更新。
- **新手概念课堂**：CLI 和 HTTP API 是"同一份配置的两个入口"。之前 HTTP 能传 task/target，CLI 传不了，就像"App 能下单、电话不能下单"。这个 commit 让两个入口对齐。
- **对你有什么影响**：用 `sglang generate` 跑 MiniMax-H3 时可以直接指定任务类型和分辨率/时长，不用再改配置文件。

### 5. [Feat] [NPU] Engram: offload DSV4.1 tables to the memfabric acc_offload host pool(A3/A5) (#52723)
- **代码层面**：`engram.mdx` 文档大改，新增 `pool` 配置项和"Ascend host pools"章节；代码层引入 MemFabric 的 `Offload.join()`/`synchronize()`，支持 A3（mapped codes/scales）和 A5（`entry_gather` + 可选 URMA 跨节点）两种 offload 路径。支持 `per_node` 复制和跨实例共享池。
- **新手概念课堂**：Engram 表像"字典"，原来放 GPU 显存（贵、小），现在可以放到主机内存池（便宜、大），GPU 按需读取。MemFabric 是华为的"内存编织"框架，让多台机器的内存看起来像一块。跨节点用 URMA 就像"远程直接读别人家内存"。
- **对你有什么影响**：Ascend A3/A5 用户可以把 DeepSeek-V4.1 的 Engram 表卸载到主机内存，省出 HBM 给 KV cache；但需要 `memfabric-hybrid` 和匹配的 kernel 版本，且不支持 PP。

### 6. [Fix] sgl-router: Skip the retry backoff with no untried worker (#55699)
- **代码层面**：`_agentx.jsx` 和 `agentx_common.py` 调整 flag 映射：`--disable-retries` 不再被丢弃，而是映射成 `--retry-max-attempts 1`，且优先级高于 `--retry-max-retries`。`REFERENCE.md` 同步说明"没有未尝试的 worker 时不退避"。
- **新手概念课堂**：重试前要"等一会儿"（backoff），但如果所有 worker 都试过了，再等也没用——就像打电话给 3 个朋友都没接，再等 5 分钟重拨还是没人接，不如直接报错。
- **对你有什么影响**：router 在"所有 worker 都失败"时能更快返回错误，而不是无谓等待；`--disable-retries` 的语义在文档生成器里也正确了。

### 7. [Fix] [NPU] attention: Copy the packed KDA gate into contiguous memory (#54559)
- **代码层面**：`ascend_kda_backend.py` 两处 `fused_kda_gate(g.flatten(-2), ...)` 改成 `g.flatten(-2).contiguous()`。因为 `flatten` 可能返回非连续视图，NPU 融合算子要求连续内存。
- **新手概念课堂**：PyTorch 的 `flatten`/`view` 常常只是"改形状标签"，底层内存还是原来那块（非连续）。就像把一本书的目录重排，但书页还是原来顺序——某些"必须按页顺序读"的机器（NPU 算子）就会出错。`.contiguous()` 就是"真的把书页按新目录重印一遍"。
- **对你有什么影响**：Ascend 上跑 KDA 注意力模型时，之前可能因非连续内存报错或结果错误，现在修好了。

### 8. [Feat] [NPU] dsv4: Adapt to support the cache layer-split feature (#53724)
- **代码层面**：`model_hook.py` 放宽 `--enable-dsa-cache-layer-split` 的模型检查，允许 DeepSeek-V4 压缩 KV 家族（但仅限 NPU）；`mooncake/conn.py` 在 KV layout 不匹配检查里加入 `enable_dsa_cache_layer_split`；`prefill.py` 处理 DSV4 draft 的 wire 组件注册逻辑。
- **新手概念课堂**：KV cache 按层切分，就像"把一本大字典按字母分给几个人保管"，每人只存一部分层。好处是单卡显存压力小，坏处是跨节点传输时要小心"你缺的那部分在谁那儿"，所以 layout 校验和 wire 注册都要跟着改。
- **对你有什么影响**：NPU 上跑 DeepSeek-V4 可以用 layer-split 省显存；GPU 上仍不支持（会明确报错）。

### 9. [Fix] mem_cache: Count the multimodal and draft KV ring reservations in the KV budget hint (#53286)
- **代码层面**：`kv_cache_configurator.py` 的 `_profile_available_bytes()` 里，计算"建议 mem-fraction-static"时把 `mm_reservation_gb`（多模态预留）和 `draft_kv_ring_gb`（draft KV ring）从分子里扣掉。新增单测验证"按建议值能启动"。
- **新手概念课堂**：见"知识点 2"。核心是"固定预留项不随 fraction 缩放"，所以必须从 `available` 里减掉，而不是只算权重。
- **对你有什么影响**：之前报错提示"请把 mem-fraction-static 调到 0.079"，你调了还是失败；现在提示值是真的能启动的值。

### 10. [Feat] diffusion: Per-step precision for quality="high" requests (#55149)
- **代码层面**：新增 `step_precision` 采样参数，支持 `high_precision_steps`（`{"first": n, "last": m}` / 列表 / `"0-1,48-49"` 范围字符串）、`low_precision_attention`/`high_precision_attention`、`high_precision_linear`。仅 `quality="high"` 请求可用，参与 dynamic-batch signature。
- **新手概念课堂**：扩散模型去噪像"先画轮廓、再上色、最后描细节"。第一步定构图、最后几步定细节，这两段最怕精度损失；中间步骤量化一点没关系。所以"首尾用 16 位、中间用 8 位"是性价比最高的策略。
- **对你有什么影响**：图像/视频质量要求高的请求，可以在不换模型的情况下，只对关键步用高精度，兼顾质量和速度；但与 breakable CUDA graphs / torch.compile 不兼容。

### 11. [Fix] multimodal: Use value-based pickling for Modality under SafeUnpickler (#54664)
- **代码层面**：`modality.py` 给 `Modality` 枚举加 `__reduce_ex__`，返回 `(type(self), (self.value,))`，按值重建而非按名字 `getattr`。新增单测模拟 CPython 3.11.0–3.11.4 的行为。
- **新手概念课堂**：见"知识点 3"。pickle 的默认枚举序列化在旧版 Python 用 `getattr(cls, name)`，而 `SafeUnpickler` 白名单不允许 `getattr`，于是反序列化失败。改成按值重建就绕开了。
- **对你有什么影响**：在 Python 3.11.0–3.11.4 上，多模态数据跨进程传输不再因 SafeUnpickler 报错。

### 12. [Fix] parser: Load a Jinja chat template without a tokenizer (#55473)
- **代码层面**：`template_manager.py` 的 `_load_jinja_template()` 加 `if tokenizer_manager.tokenizer is not None:` 判断。因为 `--skip-tokenizer-init` 时 tokenizer 是 None，之前直接赋值会 `AttributeError`。
- **新手概念课堂**：`--skip-tokenizer-init` 是"我不需要分词，只要模板"的模式（比如只做路由或只做 chat template 渲染）。就像"我只想用菜谱，不想买食材"——但代码假设你买了食材，一碰就崩。
- **对你有什么影响**：用 `--skip-tokenizer-init` + Jinja 模板启动服务不再失败。

### 13. [Fix] disaggregation: Clamp routed_experts_start_len to prompt length on PD decode (#51942)
- **代码层面**：`batch_result_processor.py` 的 `_maybe_collect_routed_experts()` 里，PD decode 模式下把 `start_len` clamp 到 `max(start_len, len(req.origin_input_ids))`。因为 decode 节点没跑过 prompt token，host cache 里那些位置是脏数据。
- **新手概念课堂**：PD 分离（Prefill/Decode 分离）就像"前台点单、后厨做菜"。Decode 节点只负责"出菜"（生成 token），没参与"备菜"（prefill），所以它本地的"备菜记录"（routed experts host cache）在 prompt 段是空的/脏的。收集 routed experts 时必须从 prompt 之后开始。
- **对你有什么影响**：PD 分离 + 需要 routed experts 输出（如 MoE 可视化/调试）时，之前会返回脏数据或形状不匹配，现在正确。

### 14. [Fix] xing4_0: Skip out-of-stage mHC weights during pipeline parallel loading (#53906)
- **代码层面**：`xing4_0.py` 的 `load_weights()` 里，当 `pp_group.world_size > 1` 时用 `filter_pp_weights(hc_weights, start_layer, end_layer)` 过滤掉不属于当前 PP stage 的层权重。注意只在 PP>1 时过滤，否则"超出层数的 id"应该报错。
- **新手概念课堂**：流水线并行（PP）把模型切成几段，每张卡只负责一段。加载权重时，每张卡只该加载自己那段的权重——就像"分章节印书，第 2 章印刷机不该去印第 5 章"。但如果不分章（PP=1），"第 999 章"就该报错而不是静默跳过。
- **对你有什么影响**：Xing4_0 模型在 PP>1 时不再因加载到不属于自己的权重而报错/浪费显存。

### 15. [Fix] speculative: DSpark RoPE head-count under TP>1 (#53025)
- **代码层面**：`dspark_minimax.py` 的 `apply_k_rope()` 里，dummy query 从 `(seq, head_dim)`（1 头）改成 `k.shape`（与 K 同形状）。因为 TP>1 时 rotary embedding 要求 `num_q_heads == num_kv_heads`，1 头会不匹配。
- **新手概念课堂**：RoPE（旋转位置编码）要同时作用于 Q 和 K。为了"少算 Q"，代码用了个假 Q（dummy）。但 TP 切分后，K 的头数被切了，假 Q 还按 1 头构造，两边头数对不上——就像"配对跳舞，一边 4 人一边 1 人"。
- **对你有什么影响**：DSpark 投机解码在 TP>1 时不再报 head 数不匹配。

### 16. [Fix] connector: Keep S3 downloads within the local model directory (#53039)
- **代码层面**：`s3.py` 的 `list_files()` 给 prefix 补末尾 `/`（避免 `model` 匹配 `model-other/`）；`pull_files()` 用 `os.path.realpath(dest).startswith(os.path.realpath(local_dir) + os.sep)` 校验，越界抛 `ValueError`。
- **新手概念课堂**：见"知识点 4"。S3 key 是任意字符串，`../../etc/passwd` 这种 key 会让 `os.path.join` 写到模型目录外。修复用"规范化 + 前缀 + 分隔符"三重保险。
- **对你有什么影响**：从 S3 加载模型更安全；恶意/错误的 key 会明确报错而不是静默写到奇怪位置。

### 17. [Fix] models: Keep the checkpoint name in Qwen2 legacy weight loading fallback (#53030)
- **代码层面**：`qwen2.py` 的 `_legacy_load_weights()` 里，原来直接 `name = name.replace(weight_name, param_name)` 会改写后续 fallback 用的 `name`；改成用局部变量 `mapped_name`，保留原 `name`。同时补了 `packed_modules_mapping`。
- **新手概念课堂**：`"up_proj"` 是 `"gate_up_proj"` 的子串。代码想"把 checkpoint 里的 `up_proj` 映射到模型的 `gate_up_proj`"，但 `replace` 把名字改了之后，后续"按原名找参数"就找不到了——就像"你把'张三丰'改名成'张三'，再按'张三丰'查档案就查不到"。
- **对你有什么影响**：加载已预融合（prefused）的 Qwen2 checkpoint 时不再丢权重或报"参数不存在"。

### 18. [Feat] sgl-router: Retry a failed request once by default (#55696)
- **代码层面**：`config/types.rs` 的 `ProxyConfig::default()` 把 `max_attempts` 从 `NonZeroU32::MIN`（=1）改成 2；`cli.rs` 更新帮助文案；测试里显式把 max_attempts 设为 1 以避免重试干扰 breaker 测试。
- **新手概念课堂**：重试是"再试一次"，但默认值从"不重试"改成"重试一次"是行为变更。好处是网络抖动、瞬时 5xx 自动恢复；坏处是延迟敏感场景多一次往返，且可能掩盖真实故障。
- **对你有什么影响**：升级 sgl-router 后，失败请求会自动重试一次（换一个未尝试的 worker）。如果你依赖"失败即返回"的语义，需要显式 `--retry-max-attempts 1`。

### 19. [Feat] [NPU] attention: Add native LIM and CopySFA KV offload (#47383)
- **代码层面**：新增 `npu_copy_sfa.py`（Copy-SFA 算子适配器）；Dockerfile 和 CI 把 `SGLANG_KERNEL_NPU_TAG` 从 `2026.11.0.post18` 升到 `2026.12.0.post1`；新增 LIM（Layer-wise Importance Management？）和 CopySFA KV offload 相关代码。
- **新手概念课堂**：KV offload 是"把不常用的 KV cache 挪到主机内存，需要时再搬回 GPU"。CopySFA 是 Ascend 上的稀疏 FlashAttention 变体，配合 offload 做"按需搬运"。就像"书架放不下，把不常看的书放储藏室，看的时候再取"。
- **对你有什么影响**：Ascend A3 上可以用 KV offload 跑更长上下文；但依赖新的 sgl-kernel-npu wheel，升级时注意版本匹配。

### 20. [Feat] sgl-router: Default --chat-routing to reorg (#55467)
- **代码层面**：`sgl-router` 的 `--chat-routing` 默认值改为 `reorg`（重组）。大量 cookbook/文档删掉了显式的 `--policy round_robin`（因为新默认更合适）。具体实现改动在 router 的 chat 路由逻辑里。
- **新手概念课堂**：`--chat-routing` 决定"多轮对话请求怎么路由"。`reorg` 大概是"重组/重排"策略——把同一会话的请求尽量路由到同一 worker 以复用 KV cache。默认值改变意味着"不配置也能拿到更好的缓存命中"。
- **对你有什么影响**：升级后多轮对话的缓存命中率可能提升；如果你之前依赖 `round_robin` 的负载均衡行为，需要显式指定。

---
> 🤖 Generated by [daily-llm-tracker](https://github.com/ball-out-of-tune/daily-llm-tracker)