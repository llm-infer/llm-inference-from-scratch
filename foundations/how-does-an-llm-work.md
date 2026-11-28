# 大模型工作原理
大模型把文字转为 token，通过 attention捕获文字之间的语义关系，然后预测下一个文字。本文介绍
- 文字如何转为 token
- 大模型的内部架构
- 推理的两个阶段：prefill、decode

## 什么是 Token
Token 是大模型推理中的最小数据单元。token 可以是一个词，一个子词，或者一个字符，取决于tokenizer。每个大模型有自己的一套tokenizer机制。

![cl100k_base 分词示例。hello 是一个整词 token，unhappy 切成 un 和 happy，语句「你好」切成「你」和「好」。](./images/token-granularity.svg)

每个大模型都有一个词表。词表存储 token id 跟 token 的对应关系。Tokenizer 阶段会把 token 转化为 token ID。

大模型不认识文本，只认识 token ID。所以，模型计算之前需要把文本转为 token。

## 大模型内部架构
现代大语言模型通常是 decode only Transformer模型架构，包含三大组件
- Embedding：将 token id 转为数值向量。模型还会引入位置信息，从而区分 token 的先后关系，帮助捕捉正确语义
- 多个Transformer层
  - 自注意力模块：让不同的token之间交换信息
  - 前馈网络：把每个 token 已获得的上下文重新组合，更进一步挖掘token信息
- 输出头：将最终的隐藏状态投影为 logit，也就是词表中每个 token id 的得分。模型通过分数采样选出下一个 token

![仅解码器 Transformer 架构。Token ID 经过 Embedding、多层自注意力和前馈网络，再经输出头与采样得到下一个 token。](./images/decoder-only-transformer.svg)

### 注意力机制
将 token 理解为文字。一个文字在句子中的含义与句子有关。例如，小明今天输给小李100块，他很开心。这个“他”到底指的是小明还是小李？

注意力机制就是用来捕获各token之间的关系，让每个token都可以感知到完整的上下文。

大模型在训练中学到三个权重矩阵，分别是查询权重 WQ、键权重 WK 和值权重 WV。他们把一个 token分别表示为三个向量
- 查询Q：当前 token 想获得什么信息
- 键K：一个 token 能提供哪些信息
- 值V：一个 token 实际提供的信息

注意力机制将当前 token 的 Q 向量与它能关注到的的所有 token 的 K 向量做点积，得到所关注的各个向量与自己的分数（衡量相关程度）。

接着用 Softmax 函数对分数做归一化，得到一组总和为1的注意力权重，每个权重决定对应的值向量对当前token 有多大贡献。

然后将注意力权重与各个 token 的 V 向量做加权求和，得到汇总的信息。这样当前 token 就能按照权重融入其他 token 提供的信息。

### 因果注意力掩码
因果注意力掩码的作用是让模型用无标注文本学习预测下一个 token，同时保证每个token的预测只基于前面的token（只能往前看卷子，不能往后翻答案）。

假设一条语料分词后是 我 / 喜欢 / 吃 / 苹果。训练时，文本本身就提供了答案。把目标向右错开一个位置，就能从一条文本得到多个训练目标。
```text
当前位置       能关注的输入             要预测的下一个 token
我            我                      喜欢
喜欢          我  喜欢                 吃
吃            我  喜欢  吃             苹果
```

因果掩码会在 softmax 之前把未来位置的注意力分数设为负无穷。经过 softmax 后，这些位置的权重为 0，后面位置的信息就不会传到前面。
```text
查询 ↓ / 键 →    我   喜欢   吃   苹果
我              ✓     ·     ·     ·
喜欢            ✓     ✓     ·     ·
吃              ✓     ✓     ✓     ·
苹果            ✓     ✓     ✓     ✓
✓ 可关注    · 已屏蔽
```

## 推理的两个阶段
decode only 架构的模型整个推理过程分为两个阶段：
- prefill
- decode

### Prefill
用户提交请求后，Tokenizer 会把 prompt 转为一串 token，随后进入 prefill 阶段
- 生成embedding向量：把每个 token ID 映射成一个数值向量，作为模型计算的输入
- 经过多层Transformer：每层的自注意力模块为每个 token 计算 QKV。然后计算 token 之间的注意力权重，并与 v 向量做加权求和。得到汇总后的上下文信息
- 建立 KV Cache：把每一层每个 token 的 k 和 v 存入缓存，供后续 decode 阶段直接读取复用

prefill 属于计算密集型，往往能让 GPU 接近满载。实际利用率取决于序列长度、批次大小。

衡量 prefill 表现一个关键指标是 TTFT，即从提交 prompt 到首个 token 生成的耗时。

![alt text](images/ttft.png)

### Decode
prefill 完成之后，大模型进入 decode 阶段。每一步生成一个新 token。

每一步，模型根据 prompt 和此前生成的所有 token 计算概率分布，再从中采样，选出下一个 token。

模型先用 $T_0$ 到 $T_{n-1}$ 生成 $T_n$，再用 $T_0$ 到 $T_n$ 生成 $T_{n+1}$，以此类推。

![「今天天气真」的单步解码示意。模型输入已生成的「好」，复用提示词的键值缓存，并从示例概率分布中采样得到「！」。](./images/decode-next-token.svg)

每生成一个新 token，模型会把它追加到当前序列的末尾，一直循环，直到满足以下任一条件
- 达到token数量的上限
- 生成的 token 是 eos（代表输出结束）

相比 prefill，decode 更容易受内存带宽的限制。因为每次循环都要读取模型的权重。和不断增长的 KV Cache。

KV cache
- 何时写入：每次循环会把当前生成的 k 和 v 存储到 KV Cache 里
- 如何使用：生成后续 token 时，模型只需要计算本步输入的 k 和 v。然后复用此前的缓存好的 KV 计算当前 token 的上下文信息。
- 好处：省去了大量的重复计算，加快了推理性能
- 弊端：增加了内存占用，生成序列越长，缓存越大。显存很可能成为瓶颈。
- 优化：
  - 减少显存占用：压缩或量化 KV Cache；将暂时不用的 KV Cache 移到成本更低的内存或者SSD 里
  - 减少内存碎片和过度预留：将kv cache划分为固定大小的块
  - 提高整体命中率：越靠后的kv cache优先淘汰，把显存留给命中率高的kv cache

衡量 decode 的一个关键指标是 ITL（Inter-Token Latency），即相邻两个 token 之间的耗时。

## TTFT vs ITL vs E2EL

![同一次流式请求的三个延迟指标。TTFT 从请求发出到首个 token 到达，ITL 对应相邻 token 的到达间隔，E2EL 覆盖从请求发出到响应结束的全部时间。](./images/llm-latency-metrics.svg)

以下从客户端视角计时。图中的 T1–T6 是依次收到的 6 个输出 token。

| 指标 | 起点 → 终点 | 图中示例 |
| --- | --- | --- |
| **TTFT（Time to First Token）** | 发出请求 → 收到首个 token | 207 ms |
| **ITL（Inter-Token Latency）** | 收到一个 token → 收到下一个 token | T1 到 T2 相隔 24 ms |
| **E2EL（End-to-End Latency）** | 发出请求 → 完整响应结束 | 327 ms |

图中首个 token 在 207 ms 到达，后面 5 段 ITL 均为 24 ms，响应在第 6 个 token 到达时结束，因此 `E2EL = 207 + 5 × 24 = 327 ms`。实际请求的各段 ITL 可以不同，响应也可能在最后一个 token 到达后才结束。

## 推理引擎同时做Prefill和Decode
prefill 和 decode 无法完全并行执行，会相互干扰。GPU在同一时刻只能执行其中一个阶段，当GPU执行prefill时，decode就得等待，导致ITL上升，反过来，decode 占用 GPU 时，prefill 也得等待。

业界常用的做法是将 prefill 和 decode分离部署，也就是 PD 分离。PD 分离会在后续详细介绍。

## 上下文窗口
上下文窗口表示一次请求中可处理的 token 数量，等于prompt token数量 + generate token数量

大模型本身不会记住上一轮对话。多轮会话中，为了延续上下文信息，每一轮都需要把此前的对话历史重新发给模型（由agent自动完成），换句话说，对话的连贯性依赖于每次请求都通过输入提示重建上下文。

![两轮对话的上下文窗口。第二轮带入第一轮的提问和回复，轮末占用从 532 增至 1,186 token。](./images/context-window-two-rounds.svg)

这些历史消息也会占用上下文窗口。随着对话轮次不断累加，上下文窗口已占用的空间也会增长。

本轮对话的prefill阶段，会复用上一轮产生的kv cache。即使不同的请求之间也能复用共同的前缀KV Cache，所以kv cache通常按照前缀缓存的方式去管理。

## 一种新的大模型架构：Diffusion LLMs
模型的自回归生成方式存在一个瓶颈，它需要逐个生成token，速度慢，计算开销也大。

Diffusion LLMs采用另一种生成方式，它借鉴Stable Diffusion等图像生成模型，通过多步去噪并行生成整段回复。基本过程如下
- 模型从一份噪声表示开始，它相当于待生成内容的粗略草稿
- 经过多轮去噪，模型逐渐把噪声转化为连贯的文本
- 最终答案整体呈现就像一幅图像逐渐变清晰

这种并行生成方式绕开了逐 token 生成的瓶颈，也允许模型在生成过程中不断纠错。

当前比较成熟的Diffusion LLMs 包括Inception AI 的 Mercury，和 Google 的 Gemini Diffusion。

目前，自回归大模型仍是主流架构。不过，dLLM 是下一代推理系统最有前景的方向之一。