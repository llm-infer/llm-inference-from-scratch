# LLM Inference from Scratch · 从零开始学大模型推理

从生成第一个 token，到部署多机多卡推理服务。

一份循序渐进的大模型推理学习指南，收录技术博客、书籍、动手教程与源码解读。内容从分词、Transformer 和单卡推理起步，逐步深入 KV Cache、请求调度、量化、分布式并行和 GPU 算子，再结合 vLLM、SGLang 等框架，学习性能评测、优化与生产部署。

## 基础 · [foundations/](./foundations)

分词、Embedding、矩阵计算、数值精度。

## 模型架构 · [architectures/](./architectures)

Transformer、Attention、MoE、多模态架构。

## 推理原理与优化 · [inference/](./inference)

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
- [量化](./inference/quantization/)：权重、激活与 KV Cache 量化，量化格式与权重加载。
- [解码策略](./inference/decoding/)：采样、约束解码、投机解码、EAGLE、DFLASH。
- [分离式推理](./inference/disaggregated-serving/)：Prefill/Decode 分离、KV Cache 传输、节点间路由。
- [性能分析](./inference/performance/)：TTFT、TPOT、吞吐量、SLO、压测与瓶颈分析。

## 系统基础 · [systems/](./systems)

- [GPU 与存储层次](./systems/gpu-and-memory/)：GPU 架构、存储层次、显存带宽、Roofline 模型。
- [算子与编译器](./systems/kernels-and-compilers/)：CUDA、Triton、Mojo、FlashAttention、算子融合。
- [跨卡通信](./systems/communication/)：NCCL、AllReduce、AllGather、ReduceScatter、AllToAll。

## 推理框架源码 · [frameworks/](./frameworks)

按项目整理源码阅读入口、调用链、版本与关键代码位置。

- [SGLang](./frameworks/sglang/)
- [vLLM](./frameworks/vllm/)
- [TensorRT-LLM](./frameworks/tensorrt-llm/)
- [Modular MAX](./frameworks/modular-max/)
- [精简推理引擎](./frameworks/minimal-engines/)：nano-vLLM、mini-SGLang 等教学实现。

## 评测 · [evaluation/](./evaluation)

模型能力、推理质量、安全性与评测方法。

## 生产部署 · [production/](./production)

服务部署、弹性扩缩容、监控、容错、成本与容量规划。