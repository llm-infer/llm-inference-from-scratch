# 什么是大模型推理
大模型推理指的是使用训练好的大模型（GPT-5、GLM-5），根据用户的输入计算输出结果。输出结果可以是文本、视频、图片、代码块、总结或者翻译。

计算过程

- Prompt：What is LLM inference?
- Tokenizer 将 prompt 切成有序的 token，再从词表中查出每个 token 的 ID

![分词示例。按列从左到右读取，模型收到的 token ID 序列是 3923、374、445、11237、45478、30。](./images/tokenizer-example.svg)
- Scheduling：申请 KV Block，将请求放到队列里等待prefill调度
- Prefill：六个 token在一次 forward 里全部处理，生成一个token。Attention 的 keys 和 values都写到了KV Cache

![Prefill 一次处理六个 token，每个注意力层按输入位置将六组 K 和 V 写入本层的 KV Cache。](./images/prefill-kv-cache.svg)

- Decode：把prefill生成的token追加到prompt token 后执行decode生成下一个 token，循环直到生成结束

![Decode 每步输入上一个 token 并生成下一个 token，循环直到生成结束。](./images/decode.svg)

## 什么是推理服务
推理服务是一个用来管理模型推理的组件。负责
- 加载模型权重
- 申请资源
- 与硬件交互，比如 GPU 
- 处理用户请求

大规模、可拓展的LLM 服务具备以下特性
- 批处理：同时处理多个请求，提高 GPU 利用率
- 流式响应：实时返回 token，降低服务延迟
- 可拓展：根据需求动态调整副本数
- 监控：提供监控指标，用来分析排查性能瓶颈

## 什么是推理优化
推理优化是让模型推理更快、更便宜的技术。在不损失模型精度的情况下，降低延迟，提高吞吐。以下是几种常见的优化方向
- 连续批处理：动态将多个请求合并到一个 batch 里
- kv cache：复用 Attention KV，减少计算量
- 投机解码：使用一个更小的草稿模型加速token生成
- 量化：低精度运行模型，节省显存和算力
- 前缀缓存：复用相同的前缀。避免重复计算
- 多GPU并行：将模型切分到多个 GPU 上，计算更长的上下文

## 模型推理关键指标
- TTFT：从发送请求到首个token输出的耗时
- TPOT：生成一个 token 需要的时间