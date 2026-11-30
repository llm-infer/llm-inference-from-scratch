# 从零开始学大模型推理

循序渐进的大模型推理学习指南：涵盖基础、进阶、模型架构、动手实验与推理引擎源码解读。

## 基础

- [大模型推理简介](./foundations/introduce-llm-inference.md) · 从一次请求出发，了解推理流程、服务硬件、常见优化和关键指标。
- [大模型工作原理](./foundations/how-does-an-llm-work.md) · 从 token 和 Transformer 架构出发，理解注意力、Prefill、Decode 和上下文窗口。
- [大模型推理关键指标](./foundations/key-metrics-for-llm-inference.md) · 用首 token 延迟、逐 token 延迟和有效吞吐量衡量推理服务。
- [大模型部署方案设计](./foundations/planning-your-deployment.md) · 选择模型和 GPU，估算显存，了解推理框架的部署方式。

## 模型架构

Transformer、Attention、MoE、多模态架构。

## 推理原理与优化

- [执行流程](./inference/execution/)：从分词到 Prefill，再到逐 token 采样与 Decode。
- [KV Cache](./inference/kv-cache/)：KV 布局、PagedAttention、Prefix Cache、缓存卸载。
- [请求调度](./inference/scheduling/)：Continuous Batching、Chunked Prefill、请求抢占。
- [并行策略总览](./inference/parallelism/README.md)：各策略切分什么、在哪里通信、怎样组合。
  - [数据并行（DP）](./inference/parallelism/data-parallelism.md)：请求级 DP、DP Attention、MLA 的 KV Cache 复制问题。
  - [张量并行（TP）](./inference/parallelism/tensor-parallelism.md)：矩阵行切分与列切分，Embedding、MLP 和 Residual 的跨卡通信。
  - [流水线并行（PP）](./inference/parallelism/pipeline-parallelism.md)：按层划分 stage、跨 stage 传递激活、流水线气泡。
  - [上下文并行（CP）](./inference/parallelism/context-parallelism.md)：Prefill CP、Decode CP、长上下文推理。
  - [专家并行（EP）](./inference/parallelism/expert-parallelism.md)：MoE 的 token 分发与结果合并（dispatch/combine）、专家负载均衡。
  - [混合并行](./inference/parallelism/hybrid-parallelism.md)：TP × PP、DP Attention + EP 等组合。
- [大模型量化介绍](./inference/quantization/introduce-llm-quantization.md) · 权重、激活值与 KV Cache 量化，以及 AWQ、SmoothQuant 和 GPTQ 的区别。
- [解码策略](./inference/decoding/)：采样、约束解码、投机解码、EAGLE、DFLASH。
- [分离式推理](./inference/disaggregated-serving/)：Prefill/Decode 分离、KV Cache 传输、节点间路由。
- [性能分析](./inference/performance/)：TTFT、TPOT、吞吐量、SLO、压测与瓶颈分析。

## 系统基础

- [GPU 与存储层次](./systems/gpu-and-memory/)：GPU 架构、存储层次、显存带宽、Roofline 模型。
- [算子与编译器](./systems/kernels-and-compilers/)：CUDA、Triton、Mojo、FlashAttention、算子融合。
- [跨卡通信](./systems/communication/)：NCCL、AllReduce、AllGather、ReduceScatter、AllToAll。

## 推理框架源码

按项目整理源码阅读入口、调用链、版本与关键代码位置。

- [SGLang](./frameworks/sglang/)
- [vLLM](./frameworks/vllm/)
- [TensorRT-LLM](./frameworks/tensorrt-llm/)
- [Modular MAX](./frameworks/modular-max/)
- [精简推理引擎](./frameworks/minimal-engines/)：nano-vLLM、mini-SGLang 等教学实现。

## 评测

模型能力、推理质量、安全性与评测方法。

## 生产部署

服务部署、弹性扩缩容、监控、容错、成本与容量规划。
