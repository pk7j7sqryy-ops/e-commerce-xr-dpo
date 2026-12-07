# LLM 推理优化 · 面试笔记

> 素材：SM/Tensor Core 硬件层级（小红书）+ 本窗口 MHA/MQA/GQA/MLA、FlashAttention、KV Cache、四层优化、手写 GPT 串讲  
> 总纲口诀：**两个层级、两堵墙、四把刀、一个例外**



---

## 1. GPU 硬件层级（SM / Tensor Core）

**层级链**：1 块 GPU → N 个 SM → 每个 SM 内含 {一堆 CUDA Core + 若干 Tensor Core + Shared Memory (SRAM) + 寄存器堆}；GPU 外挂 HBM 显存。

**车间类比**：SM = 车间；Tensor Core / CUDA Core = 两种机床；Shared Memory = 车间内高速工作台；Register File = 手边托盘（更快更小）；HBM = 车间外大仓库。

**任务分工**（LLM 场景）：

| 计算            | 跑在                      | 例子                               |
| ------------- | ----------------------- | -------------------------------- |
| 矩阵乘（GEMM）     | Tensor Core             | Q@Kᵀ、x@W 的 QKV 投影、FFN            |
| 逐元素 / 规约 / 比较 | CUDA Core               | softmax、mask、加法、dropout、残差       |
| tiling 小块驻留   | Shared Memory（本 SM 内共享） | FlashAttention 的 Q/K/V 分块        |
| 极小中间量         | Register File           | online softmax 的 running max/sum |

**易错点（面试别说错）**：

1. ❌ SM = Tensor Core → ✅ Tensor Core 是 SM 的组成部分，不存在脱离 SM 的 Tensor Core
2. 不同 SM 不能互访对方的 Shared Memory，数据互通只能走 HBM
3. Tensor Core 只会做矩阵乘加，控制流、比较、非线性都是 CUDA Core 的活

---

## 2. 两堵墙（阶段瓶颈）

|      | Prefill（吃下 prompt）    | Decode（逐 token 生成）                   |
| ---- | --------------------- | ------------------------------------ |
| 计算形态 | N token 并行，大 GEMM     | 每步 1 个 token 的 Q，全量重读 KV Cache       |
| 瓶颈   | **算力墙** compute-bound | **带宽墙** memory-bound                 |
| 硬件视角 | Tensor Core 打满        | Tensor Core 闲置（FLOPs/Byte 极低）        |
| 对症刀  | FlashAttention（实现层）   | GQA/MLA（结构层）+ KV 量化 + PagedAttention |

**为什么 Decode 连 Tensor Core 都救不了**：每生成 1 个 token 要从 HBM 读一遍全部权重 + KV Cache，算的量却只有 GFLOPs 级。H100 ≈ 1000 TFLOPS / 3.35 TB/s，roofline 上 decode 远在带宽侧——瓶颈在搬运，不在计算。

**数字锚**：7B 模型、32k 上下文、FP16 → KV Cache ≈ **16 GB**（0.5 MB/token），比模型权重还大，batch 开不大。

**头冗余**：多头之间高度重叠（"Are Sixteen Heads Really Better than One?"），W_q/W_k/W_v 参数花得不值——这是 MQA/GQA 的动机之一。

---

## 3. 四把刀（正交叠加，不是替代）

| 层   | 代表              | 动刀对象                           | 治什么                                 | 有损？                     |
| --- | --------------- | ------------------------------ | ----------------------------------- | ----------------------- |
| 结构层 | MQA / GQA / MLA | W_k、W_v 投影矩阵的组织方式              | KV Cache 容量 + 带宽                    | GQA 近无损；MQA 有损；MLA 无损反超 |
| 实现层 | FlashAttention  | kernel：tiling + online softmax | prefill 的 O(N²) 读写（激活显存 O(N²)→O(N)） | 无损（数学等价）                |
| 调度层 | PagedAttention  | KV Cache 的显存管理                 | 碎片、并发吞吐                             | 无损                      |
| 数值层 | FP8/INT8 KV 量化  | cache 的 dtype                  | 直接缩容量                               | 低精度下有损                  |

**结构层三兄弟**：

- **MQA**：全头共享 1 组 KV，压到 1/H，表达力损失明显（早期 PaLM/StarCoder，现已基本弃用）
- **GQA**：分 G 组共享，压缩比 **G/H**（8 组/32 头 = 1/4）。G 是旋钮：G=H 退化 MHA，G=1 退化 MQA。代表：Llama-2-70B/3、Mistral、Qwen。MHA→GQA 可 **uptraining**（重排 W_k/W_v + 再训约 5% token）近乎无损转换
- **MLA**（DeepSeek-V2/V3）：K、V 联合低秩压缩成 latent（512 维 + 64 维 RoPE = 576 维/层/ token，对照 MHA 32768 维 → **≈1.8%，压掉 98%**），效果反超 GQA。代价：RoPE 与低秩压缩冲突 → 解耦 RoPE；标准 FlashAttention 套不上 → 专用 **FlashMLA**；V2 实际做法 prefill 用 Naive、decode 用 Absorbed 混合

**其他**：SWA 滑窗（窗口外看不到）、稀疏注意力（DeepSeek-V3.2 DSA / NSA）、KV 量化；工程第二战线"省着读"：FlashAttention + PagedAttention 与结构改造正交，生产叠加用。

**叠加公式**：Llama-3 = GQA + FlashAttention；vLLM 生产 = GQA + FA + Paged + FP8 四件套；DeepSeek-V3 = MLA + FlashMLA（**唯一例外**：实现层 kernel 必须适配结构层）。

---

## 4. 数字锚（背两个大数 + 三个小数）

| 数字                      | 含义                                                                 |
| ----------------------- | ------------------------------------------------------------------ |
| **16 GB**               | 7B / 32k / FP16 的 KV Cache（0.5 MB/token × 32k）                     |
| **≈1.8%**               | MLA 相对 MHA 的缓存占比（576 vs 32768 维/层/token，压掉 98%）；⚠️ 不是"7%"（早期口误已修正） |
| 1/4                     | GQA 8 组/32 头的压缩比（G/H）                                              |
| 5%                      | GQA uptraining 所需 token 量                                          |
| 1000 TFLOPS / 3.35 TB/s | H100 算力/带宽，roofline 论据                                             |

---

## 5. 代码题锚点（手写 GPT / TokenDataset）

**核心等式**：causal mask（答案不泄漏）与 y = x 右移一位（监督信号自动生成）是同一枚硬币两面 → "为什么 LLM 不需要标注数据"的标准答案。

- **TokenDataset**：y 比 x 右移 1；`__len__ = N - L` 是 **y 的边界**（不是 x 的）；分词一次性放 `__init__`（性能）；滑动窗口随机起点 ≈ 数据增强
- **Dataset 协议**：`__len__` + `__getitem__` = 鸭子类型契约，DataLoader 只调 `len()` 和 `[]`；流式须显式继承 `IterableDataset`
- **手写 MHA 常见坑**：`embed_dim % n_head == 0` 要 assert；mask 用 register_buffer 缓存切片，别每次 forward 重建；pre-LN 结构要配 final LayerNorm；transpose 后 view 前要 contiguous()；scale 用 sqrt(d_k)；残差输出投影 init std/sqrt(2·n_layer)；weight tying（lm_head.weight = embed.weight）
- **target_modules 映射**：LoRA 匹配的是**属性名后缀**（`k_proj/v_proj`），自定义类叫 `W_k` 时配置就得写 `"W_k"`

---

## 6. 面试题库（10 秒答法 → 追问）

**Q1 SM 和 Tensor Core 什么关系？**  
包含关系：SM 是完整的计算集群（车间），Tensor Core 是 SM 内专职矩阵乘的硬件子单元，和 CUDA Core、Shared Memory、寄存器堆同级并存于 SM 内。不存在脱离 SM 的 Tensor Core。

**Q2 Tensor Core 这么强，为什么 Decode 还是慢？**  
Decode 是 memory-bound：每步只算 1 个 token 的量，却要把整个 KV Cache + 权重从 HBM 读一遍，FLOPs/Byte 极低，Tensor Core 大部分时间在等数据。瓶颈在带宽不在算力。

**Q3 MHA 的局限？**  
两堵墙 + 冗余：prefill 的 O(N²) 算力墙、decode 的 KV Cache 带宽墙（16 GB@7B/32k）、多头学习高度重叠。

**Q4 MQA/GQA/MLA 怎么选怎么答？**  
都动 W_k/W_v：MQA 全共享（1/H，有损）→ GQA 分组共享（G/H，G 是旋钮，近无损，工业主流）→ MLA 低秩联合压缩（≈1.8%，无损反超，工程复杂）。

**Q5 FlashAttention 省 KV Cache 吗？**  
一字节不省。它是实现层 IO 优化：tiling 进 SRAM + online softmax，避免物化 N×N 矩阵，激活显存 O(N²)→O(N)、速度更快；KV Cache 要靠 GQA/MLA/量化。

**Q6 优化之间是替代还是叠加？**  
正交叠加：结构层存什么、实现层怎么算、调度层怎么放、数值层多省存。生产全叠着用（GQA+FA+Paged+FP8）。唯一例外：MLA 结构特殊，FA 标准 kernel 套不上，要 FlashMLA。

**Q7 MLA 为什么难？**  
RoPE 位置旋转压进低秩 latent 会破坏位置信息 → 解耦 RoPE（主 latent 不带位置 + 64 维位置旁路）；kernel 要专门写；且 prefill/decode 各用一套算法（Naive/Absorbed）。

**Q8 PagedAttention 解决什么？**  
操作系统分页思想管理 KV Cache：按块分配消灭显存碎片，并发吞吐翻倍级；不减 cache 量。

**Q9 手写 causal attention 的 5 个要点？**  
① scale 除 sqrt(d_k) ② tril 因果 mask 后 -inf ③ softmax 后 attn dropout 再乘 V ④ transpose→contiguous→view 合并头 ⑤ pre-LN + final LayerNorm。

**Q10 为什么 y 是 x 右移一位，len = N−L？**  
next token prediction：位置 t 的输入预测 t+1 的 token，标签免费自动生成（自监督）。约束卡在 y 的右边界：idx 最大 N−L−1，否则 y 越界。

**Q11 为什么 GQA 说"显存接近 MQA"不严谨？**  
GQA 压缩比是 G/H（8/32=1/4），MQA 才是 1/H；只有 G 很小时才"接近 MQA"。严谨说法：G 是显存与表达力的连续旋钮。

**Q12 两堵墙的正确表述？（防追问陷阱）**  
别说"N²、KV Cache、头冗余三个痛点并列"——N² 卡 prefill/训练（算力），KV Cache 卡 decode（带宽），阶段不同；FlashAttention 治前者，GQA/MLA 治后者。

---

## 7. 开场总纲 + 口诀汇总

**面试开场（定框架用）**：

> "MHA 的问题是推理时的两堵墙，硬件上体现为 prefill 算力墙与 decode 带宽墙；工业界优化是四把刀，刀与刀正交可叠加，唯一例外是 MLA 需要专用 kernel。"

**口诀**：

- 两堵墙、四把刀、一个例外
- SM 是车间，Core 是机床，SRAM 是工作台，HBM 是仓库
- 乘加找 Tensor，控制找 CUDA，分块放 SRAM，互通只能走 HBM
- y 右移一，长度减个 L
- 数字锚：**16 GB**（KV Cache）、**1.8%**（MLA）
