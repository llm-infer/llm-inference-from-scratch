# 从零开始学大模型推理

循序渐进的大模型推理学习指南：涵盖基础、进阶、模型架构、动手实验与推理引擎源码解读。

## 基础

- [大模型推理简介](./foundations/introduce-llm-inference.md) · 从一次请求出发，了解推理流程、服务硬件、常见优化和关键指标。
- [大模型工作原理](./foundations/how-does-an-llm-work.md) · 从 token 和 Transformer 架构出发，理解注意力、Prefill、Decode 和上下文窗口。
- [大模型推理关键指标](./foundations/key-metrics-for-llm-inference.md) · 用首 token 延迟、逐 token 延迟和有效吞吐量衡量推理服务。
- [大模型部署方案设计](./foundations/planning-your-deployment.md) · 选择模型和 GPU，估算显存，了解推理框架的部署方式。

## 进阶

- [深入理解 Transformer](./advanced/01-transformer_in_depth.ipynb) · 从 Transformer 架构和多头注意力出发，动手拆解 token 生成、KV Cache、Prefill、Decode 和批处理。
- [大模型推理入门](./advanced/02-llm-inference.md) · 对比训练和推理，估算 Prefill 与 Decode 的计算量和数据搬运量，分析各自的性能瓶颈。
- [GPU 入门](./advanced/03-gpu.md) · 了解 GPU 架构、线程执行模型，以及计算时如何从显存和缓存中读取数据。
- [KV Cache入门](./advanced/04-kv-cache.md) · 用 Prefill 和 Decode 算例理解缓存的构建与追加，再了解显存占用、分页和前缀复用。

## 推理原理与优化

- [量化](./inference/quantization/)
  - [大模型量化介绍](./inference/quantization/introduce-llm-quantization.md) · 权重、激活值与 KV Cache 量化，以及 AWQ、SmoothQuant 和 GPTQ 的区别。

## 推理框架源码

- [SGLang](./frameworks/sglang/)
  - [SGLang 整体架构](./frameworks/sglang/1.architecture.md) · 沿着一次推理请求，梳理服务端、调度器和模型组件之间的调用链。
