# 大模型推理入门

## 推理与训练的差异
推理和训练都需要前向计算，但计算方式不同：
- 推理：自回归。需要前i-1个token，生成第i个token
- 训练：并行化。将语料库转为“输入-目标”的数据集，可并行训练

![训练并行处理 token 与推理自回归生成的对比](./images/train-vs-inference.png)

## Prefill
prefill对当前调度到的prompt（可以是单个完整请求、chunked或多个请求打包成的batch）进行一次完整的前向。模型并行处理所有token，构建kv cache，并得到每个请求第一个token的logits。

以LLaMA-7B的prefill为例
- 处理2个请求，总 token 数 $N = 3000$
- 模型层数 $L = 32$，隐藏层维度 $d = 4096$，FFN 中间维度按 $\frac{8}{3}d \approx 10923$ 估算，注意力头数为 32

### 计算量估算
一次前向的主要计算包括
- QKV 和输出投影：4 个投影层，共 $4 \times 2Nd^2 = 8Nd^2$ FLOPs
  - 输入形状为 $N \times d$，权重形状为 $d \times d$，输出形状为 $N \times d$
  - 输出有 $Nd$ 个数
  - 每个数由 $d$ 次乘法和 $d - 1$ 次加法得到，估算时记作 $2d$ 次运算。
  - 所以一次投影约为 $Nd \times 2d = 2Nd^2$ FLOPs
- FFN：2 个升维投影和 1 个降维投影，共 $3 \times 2 \times N \times d \times \frac{8}{3}d = 16Nd^2$ FLOPs
- Attention：计算 $QK^{\top}$，再用注意力权重乘 $V$，共 $2 \times 2N^2d = 4N^2d$ FLOPs

单层总共 $24Nd^2 + 4N^2d$ FLOPs。代入 $N = 3000$ 和 $d = 4096$，单位为 FLOPs/层。

$$
\begin{aligned}
\text{Linear + FFN}:\quad &24 \times 3000 \times 4096^2 \approx 1.21 \times 10^{12} \\
\text{Attention}:\quad &4 \times 3000^2 \times 4096 \approx 1.47 \times 10^{11}
\end{aligned}
$$

prefill计算量与N有关。在中等长度（几千 token）时，计算量基本随近似线性增长；当 Prompt 变得很长时，Attention 的二次项会让计算量加速上涨。此时计算量由attention主导。

### 数据搬运量估算
LLaMA-7B FP16权重约占14GB。prefill阶段显存搬运的数据主要是
- 将权重读取到计算核心：14GB
- KV Cache 写入：每个 token 保存 K 和 V，共 $2 \times 32 \times 4096 \times 2 = 524{,}288$ 字节，按每个 FP16 元素占 2 字节计算。每个 token 约 0.5 MB，处理 3000 个 token 约需写入 1.5 GB
- 激活值：较少，可忽略

### prefill为什么是算力瓶颈
prefill阶段总显存流量约16GB，总算力43.4TFLOPs。用H100 SXM判断

| 工作 | 总量 | H100 峰值 | 理论耗时 |
|---|---:|---:|---:|
| 做计算 | 43.4 TFLOPs | 989 TFLOP/s | **43.9 ms** |
| 搬显存数据 | 16 GB | 3.35 TB/s | **4.8 ms** |

如果上下文增长，计算量增长比流量更快
- 计算阶段：线性投影和FFN 计算量呈线性增长，attention计算量呈平方增长
- 显存流量：权重读取流量不变，kv cache增长随N线性增长

所以prefill节点算力很容易成为瓶颈

## Decode
### 计算量预估
基于prefill已生成的kv cache，逐个生成后续token。

| 每层计算 | Prefill（$N$ 个 token） | Decode（1 个新 token） | 为什么 |
|---|---:|---:|---|
| QKV、输出投影、FFN | $24Nd^2$ | $24d^2$ | 只对新 token 做投影和 FFN |
| Attention | $4N^2d$ | $4Sd$ | 只有 1 个新 Query，但它要和 $S$ 个位置做注意力 |

以某一步 Decode 为例，当前 Query 处理 $S = 3000$ 个 KV 位置。每层计算量如下，单位为 FLOPs/层。

$$
\begin{aligned}
\text{Linear + FFN}:\quad &24 \times 4096^2 \approx 4.03 \times 10^8 \\
\text{Attention}:\quad &4 \times 3000 \times 4096 \approx 4.92 \times 10^7
\end{aligned}
$$

32 层总计算量约 14.46 GFLOPs。

### 数据搬运量预估
生成1个token所需
- 权重读取: 14GB
- KV cache读：1.5GB
- 新 token的kv写入：0.5MB
- 激活值：忽略不计

### 分析

| 工作 | 每步总量 | H100 峰值 | 理论耗时下限 |
|---|---:|---:|---:|
| 做计算 | 14.46 GFLOPs | 989 TFLOP/s | **0.0146 ms** |
| 搬显存数据 | 15.6 GB | 3.35 TB/s | **4.66 ms** |

每生成1个token，数据搬运时间更长，GPU计算单元无法得到充分利用。所以decode阶段，显存容量（不断增长的kv）、带宽（生成1个token需要读一次权重、kv）很容易成为瓶颈。
