# KV Cache入门
KV Cache 能大幅优化 attention 的计算。其显存占用会随序列长度线性增长，对于Agent类的长任务，上下文可能达到1M。多并发场景下，KV Cache可能会成为推理的瓶颈。优化 KV Cache 对大模型推理至关重要

本文介绍decode 阶段为什么需要 KV Cache？以及 KV Cache 的生命周期管理，数据如何组织等等。

## Attention 中的 KV Cache
KV Cache 就是 Attention 中的 Key 和 Value，通过缓存避免 Decode 阶段对历史 Token 的重复计算。

### KV Cache 从哪来
Attention 计算之前，Token 通过线性投影得到 QKV
- Q：token希望从上下文获取的信息。用于与各 token 的 key 计算匹配度
- K：token具备的信息
- V：token 实际携带的信息，经过注意力分数加权求和后，形成当前 token 的上下文表示

#### prefill
prefill 阶段中对整个输入序列做一次前向计算：
- 文本经 tokenizer 转为 token ID
- 经 embedding 转为 hidden state
- 每一层根据hidden state计算全部token的QKV
- 执行因果attention，随后保存各层的K和V，形成KV Cache

![Prefill 构建初始 KV Cache 的流程](./images/prefill-kv-cache.svg)

Q 无需缓存，因为其仅用于当前 token计算上下文信息。后文的token只关心从前文的token中能获取到什么信息，而不关心前文token需要什么信息

#### decode
decode 阶段，每步将上一步采样得到的 token 作为输入，在每一层计算其 QKV
- 新的 KV 拼接到对应层的历史KVcache后
- 新Q与全部K做因果注意力，再对全部V做加权求和，得到当前token的注意力输出

![Decode 逐步更新 KV Cache 的流程](./images/decode-kv-cache.svg)

#### 总结
KV cache来源于
- prefill 一次性计算完整序列的 KV
- decode 仅计算新 token 的 KV，并不断追加到 KV Cache 里

![一次推理请求中 KV Cache 的构建、读取与追加](./images/kv-cache-prefill-decode.svg)

## KV Cache 极简版
下面用一个极简的例子手动模拟一次完整请求中 KV Cache 的构建、读取与追加。更直观理解 KV Cache 的工作方式

本例子中，词表大小为 10，每个 token 表示为 4 维向量；模型只有 1 层 transformer，并采用单头注意力。

### tokenizer
输入 Prompt, 用户输入 “I love AI”，经 tokenizer 、 embedding 后得到 3 个向量：
- Token 1（“I”）： [1, 0, 1, 0]
- Token 2（“love”）： [0, 1, 1, 0]
- Token 3（“AI”）： [1, 1, 0, 1]

### prefill
prefill一次处理 prompt 的全部 token。输入矩阵 $X \in \mathbb{R}^{3 \times 4}$ 为：

$$
X=
\begin{bmatrix}
1 & 0 & 1 & 0 \\
0 & 1 & 1 & 0 \\
1 & 1 & 0 & 1
\end{bmatrix}
$$


经过线性投影 $Q_{1:3}=X W_Q$ ， $K_{1:3}=X W_K$ ， $V_{1:3}=X W_V$  （为简化计算，$W_Q = W_K = W_V = 单位矩阵I$），得：

$$
Q_{1:3}=K_{1:3}=V_{1:3}=X
$$

模型将 $K_{1:3}$ 和 $V_{1:3}$ 写入当前请求的 KV Cache，再做带因果掩码的自注意力：

$$
S=\frac{Q K^\top}{\sqrt{d_h}}+M
$$

其中 $d_h=4$ ， $M$ 为因果掩码（确保每个token只看到前文），保证不能看到未来 token。代入数值得：

$$
S=
\begin{bmatrix}
1 & -\infty & -\infty \\
0.5 & 1 & -\infty \\
0.5 & 0.5 & 1.5
\end{bmatrix}
$$

对每一行做 Softmax，得到注意力权重：

$$
A=\text{softmax}(S)=
\begin{bmatrix}
1 & 0 & 0 \\
0.378 & 0.622 & 0 \\
0.212 & 0.212 & 0.576
\end{bmatrix}
$$

注意力输出 $O$ 为：

$$
O=A V=
\begin{bmatrix}
1 & 0 & 1 & 0 \\
0.378 & 0.622 & 1 & 0 \\
0.788 & 0.788 & 0.424 & 0.576
\end{bmatrix}
$$

用最后一个位置的隐藏状态  $h_3$ 预测下一token ：

$$
z = W_{\mathrm{LM}} h_3,\quad z \in \mathbb{R}^{10}
$$

$z$是词表上的logits，经过softmax得到概率分布。假设部分结果为

| 候选 token | 概率 |
|---|---|
| are | 0.05 |
| great | 0.08 |
| models | 0.12 |
| very | 0.63 |

采用贪心解码，取概率最高的’very‘成为第一个生成的token。

至此，prefill完成了两件事
- 为prompt全部token构建kv cache
- 用prompt最后一个位置的hidden state预测第一个新token

![极简 Prefill 算例，从输入矩阵到 KV Cache 和首个生成 token](./images/kv-cache-minimal-prefill.svg)

### decode
把刚刚得到的token 作为下一步输入。进入attention计算之前，需要把token ID经embedding得到向量

$$
x_4=\text{embedding}(\text{“very”})=
\begin{bmatrix} 0.82 & 0.726 & 0.548 & 0 \end{bmatrix}
$$

在 $x_4$ 本次设定中经过权重投影得到：

$$
q_4=k_4=v_4=x_4=
\begin{bmatrix} 0.82 & 0.726 & 0.548 & 0 \end{bmatrix}
$$

将新算出的 $k_4$ 、 $v_4$ 追加到历史 KV Cache：

$$
K_{1:4}=
\begin{bmatrix}
1 & 0 & 1 & 0 \\
0 & 1 & 1 & 0 \\
1 & 1 & 0 & 1 \\
0.82 & 0.726 & 0.548 & 0
\end{bmatrix}
,\quad
V_{1:4}=K_{1:4}
$$

当前 $q_4$ 与缓存中截至位置 4 的全部 Key 计算注意力，再对全部 Value 加权：

$$
a_4=\text{softmax}\left(\frac{q_4 K_{1:4}^\top}{\sqrt{d_h}}\right),\quad
o_4=a_4 V_{1:4}
$$

$o_4$ 经后续处理得到 $h_4$ ，再经 LM Head 与采样得到第 5 个 token（文中假设为 “much”）。之后每生成一个新 token，都重复：

$$
\text{新 token id}
\rightarrow
\text{embedding}
\rightarrow
q_t,k_t,v_t
\rightarrow
\text{追加 }k_t,v_t
\rightarrow
\text{用 }q_t\text{ 读历史 KV}
\rightarrow
\text{计算预测下一个 token}
$$

![极简 Decode 算例，从追加第四行 KV 到预测下一个 token](./images/kv-cache-minimal-decode.svg)

注意：
- decode时，当前token只能看到历史token的kv，无需额外加掩码。
- 真实环境中，前缀缓存、投机解码、kv cache分级和淘汰等机制可能会涉及kv cache分页、共享或回收，此时kv cache并不是一块连续增长的显存。

![KV Cache 的逻辑块与 GPU 物理页映射，以及页面的共享、迁移和回收](./images/kv-cache-page-lifecycle.svg)

### 请求结束
以下任意条件会结束本次生成
- 生成EOS
- 达到最大输出长度
- 请求被取消

此时推理引擎会减少该请求所持有的kv block/page（kv cache的分页管理单位）的引用计数。引用计数为0时将归还到GPU空闲池。

若启用了 Prefix Caching、RadixAttention 等优化方法，缓存结构会继续引用可复用前缀对应的 block（含本请求新写入、可供后续请求命中的 KV）

![请求结束后，前缀索引保留 KV block 供后续请求命中](./images/kv-cache-prefix-reuse.svg)

## KV cache显存占用计算
- $B$ ：请求数，即 batch size；
- $T$ ：每个请求的有效 token 数；
- $L$ ：transformer 层数；
- $n_{\mathrm{kv}}$ ：KV 头数；
- $d_h$ ：每个头的维度；
- $s$ ：每个数据元素占用的字节数；
- $l$ ：Decode阶段生成序列长度。

### prefill阶段
每一层每一个 token 都要保存一份 K 和一份 V。其总显存占用表示为

$$
\text{KV}_{bytes} = B \times T \times L \times 2 \times n_{\mathrm{kv}} \times d_h \times s
$$

### decode阶段
每一层每一个新生成的 token 都要保存一份 k 和一份 v

$$
KV_{bytes} = B \times l \times L \times 2 \times n_{\mathrm{kv}} \times d_h \times s
$$

所以，请求结束后总KV cache占用为

$$
KV_{bytes} = B \times (T + l) \times L \times 2 \times n_{\mathrm{kv}} \times d_h \times s
$$

### 分析
以Qwen3-4B-Thinking-2507为例，L=36，kv头数=8，每个头维度=128，数据类型为bf16
- prefill阶段，处理1个请求，序列长度T=100，kv cache占用

$$
\mathrm{Size_{prefill}} = 2 \times 36 \times 100 \times 8 \times 128 \times 2 = 14{,}745{,}600\ \mathrm{B} \approx 14.06\ \mathrm{MB}
$$

- decode阶段，每生成1个新token，即l=1，新增显存占用为

$$
\mathrm{Size_{new}} = 2 \times 36 \times 1 \times 8 \times 128 \times 2 \approx 0.141\ \mathrm{MB}
$$

假设 Decode 阶段最终生成长度为 $l=200$ ，则 KV Cache 总占用为：

$$
\mathrm{Size_{total}} = 2 \times 36 \times (100+200) \times 8 \times 128 \times 2 \approx 42.19 \ \mathrm{MB}
$$

若同时处理8个32k上下文请求，仅kv cache就需要36GB显存。而模型权重越为7.45GB。当上下文很长或请求较多时，kv cache会成为显存主导。

## KV cache管理
真实场景中，推理服务通常会持续运行并处理多个请求。KV cache需要长期占用。有效管理 KV Cache，对推理性能优化、稳定性至关重要。

单请求可以用一块连续张量保存 KV Cache。多个请求并发时，序列长度和生命周期各不相同，为每个请求单独维护一块可增长的连续显存会遇到以下问题。

| 问题 | 详细描述 | 方案 |
| --- | --- | --- |
| 显存碎片与预留浪费 | 请求长度和结束时间不同，动态分配与释放容易留下大小不匹配的空闲区。按最大上下文长度预留会提前占用尚未生成的 token 所需的显存，连续区域扩容也可能触发重新分配和数据复制。 | 将 KV Cache 按固定大小的 block/page 分配，请求通过页表把逻辑块映射到物理页。按需申请新页，释放后归还空闲池，扩容时无需搬移已有 KV。 |
| 无法共享重复前缀 | 多个请求可能使用相同的 system prompt 或对话前缀。独立的 Cache 会重复保存同一段 K、V，公共前缀越长，重复占用越多。 | 用 Prefix Caching 或 RadixAttention 查找可复用的前缀，让命中的请求引用同一组 KV block，仅为未命中的后缀计算和分配 KV。 |
| 调度与回收复杂 | 请求的加入、退出、抢占和恢复都需要跟踪可用显存、Cache 位置、请求优先级和延迟目标。扩容或迁移还会增加数据搬移和元数据管理的开销。 | 由页表、空闲页池和引用计数统一跟踪各页的位置、可用状态与共享关系。调度器按可用页数、请求优先级和延迟目标安排请求，并根据策略回收或迁移页面。 |
| 不利于高效支持 Continuous Batching | 每轮 Decode 都可能加入新请求或移除已完成的请求。变长请求需要维护各自的地址和有效长度。如果内核按矩形张量处理，补齐到批内最长序列会浪费空间和计算，重新组织为紧凑布局也可能引入 gather、重排或复制。 | 调度器每轮更新活跃请求列表，将各请求的页表和有效长度交给支持变长输入的分页注意力内核。内核直接读取各请求的有效 KV，无需把整批历史 KV 补齐到同一长度或搬到连续缓冲区。 |

总的来说，不能把每个请求的kv cache视为独立、连续的张量，而需要更细粒度的block/page分配、回收、调度。