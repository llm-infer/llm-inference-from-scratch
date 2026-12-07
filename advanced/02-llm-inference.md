# 大模型推理入门

## 推理与训练的差异
推理和训练都需要前向计算，但计算方式不同：
- 推理：自回归。需要前i-1个token，生成第i个token
- 训练：并行化。将语料库转为“输入-目标”的数据集，可并行训练

![alt text](images/train-vs-inference
.png)

## Prefill
prefill对当前调度到的prompt（可以是单个完整请求、chunked或多个请求打包成的batch）进行一次完整的前向。模型并行处理所有token，构建kv cache，并得到每个请求第一个token的logits。

以LLaMA-7B的prefill为例
- 处理2个请求，总token数N=3000
- 模型层数L=32，隐藏层维度d=4096，FFN中间维度约 
$\frac{8}{3}$ d = 10923，注意力头数 heads=32

### 计算量估算
一次前向的主要计算包括
- QKV+输出投影：4个投影层，共 4 * 2$$Nd^2 = $8Nd^2$
  - 输入 [N, d]  ×  权重 [d, d]  →  输出 [N, d]
  - 输出有 Nd 个数
  - 每个数由 d 次乘法、d-1 次加法得到，估算时记作 2d 次运算。
  - 所以一次投影约为 Nd * 2d = $2Nd^2$ FLOPs
- FFN：2个升维+1个降维，共 $2*3*\frac{8}{3}d*Nd = 16Nd^2$
- Attention：$QK^T$和score*V 共 $2*2*N^2d=4N^2d$

单层总共 $24Nd^2$ + $4N^2d$，代入N=3000，d=4096
- 线性投影+FFN主导：$24*3000*4096^2=1.21*10^{12}$ FLOPs/层
- attention：$4*3000^2*4096=1.47*10^{11}$ FLOPs/层

prefill计算量与N有关。在中等长度（几千 token）时，计算量基本随近似线性增长；当 Prompt 变得很长时，Attention 的二次项会让计算量加速上涨。此时计算量由attention主导。

### 数据搬运量估算
LLaMA-7B FP16权重约占14GB。prefill阶段显存搬运的数据主要是
- 将权重读取到计算核心：14GB
- KV Cache写入：每个token的KV cache大小是 2（K+V） * 32层 * 4096 * 2 byte(FP16) = 0.5MB，处理3000个token，需要写入1.5GB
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

假如prompt长度3000，生成第一个输出，每一层所需计算量
- 线性投影+FFN：$24*4096^2=4*10^8FLOPs$
- Attention：$4*3000*4096=4.9*10^7FLOPs$

32层总计算量约14.4GFLOPs。

### 数据搬运量预估
生成1个token所需
- 权重读取: 14GB
- KV cache读：1.5GB
- 新 token的kv写入：0.5MB
- 激活值：忽略不计

### 分析
| 工作 | 每步总量 | H100 峰值 | 理论耗时下限 |
|---|---:|---:|---:|
| 做计算 | 14.4 GFLOPs | 989 TFLOP/s | **0.0146 ms** |
| 搬显存数据 | 15.6 GB | 3.35 TB/s | **4.66 ms** |

每生成1个token，数据搬运时间更长，GPU计算单元无法得到充分利用。所以decode阶段，显存容量（不断增长的kv）、带宽（生成1个token需要读一次权重、kv）很容易成为瓶颈。