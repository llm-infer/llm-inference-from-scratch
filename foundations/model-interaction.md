# 如何调用大模型
大模型服务运行起来后，需要用标准的方式与它交互。

## OpenAI-compatible API
大模型服务最主流接口，广泛用于推理引擎如vllm、sglang，token供应商、以及各种智能体框架。支持
- HTTP、SDK调用
- 流式返回
- /v1/models 列出可用模型

## Anthropic-compatible API
Anthropic API 已成为与大模型交互的另一种主流接口，尤其常见于基于 Claude 的应用和智能体工作流。同样支持
- HTTP、SDK调用
- 流式返回
- /v1/models 列出可用模型

## Function Calling
当任务需要从外部获取数据时，告诉大模型能提供的函数列表。大模型根据意图选择需要调用的函数以及参数，实际函数的执行由应用负责。

![天气查询的函数调用时序图。大模型从可用函数中选出 get_weather 并给出城市参数，应用查询天气服务，将结果回传给模型，再向用户展示回答。](./images/function-calling-weather.svg)

## Structured Outputs
让大模型按照特定的格式（JSON、XML）输出响应，供下游系统解析

获得结构化输出主要有三种方式
- serveless API：在API请求中直接指定模式（Schema）或 JSON 结构
- Re-prompting
  - 向模型发送提示词，描述所需格式
  - 由库校验模型响应是否符合要求
  - 校验失败时，库会把具体错误反馈给模型，让它重新生成
  - 重复这个过程，直到输出通过校验，或达到重试上限
- Constrained Decoding：最可靠的方法之一。在生成token时就应用格式规则，只允许采样符合既定格式的token。vllm/sglang都已集成

  ![约束解码示例：JSON 字段 ok 需要布尔值。屏蔽不合法的候选 token 后，true 和 false 的采样概率分别为 75% 和 25%。本步采到 false，下一步生成右花括号。](./images/constrained-decoding.svg)

## MCP

MCP（Model Context Protocol，模型上下文协议）让应用用统一的方式发现和调用外部工具。以“北京现在多少度？”为例，应用内的 MCP 客户端通过 `tools/list` 向天气服务端获取工具名称、用途和参数定义。应用把这些定义连同用户问题一起发给大模型。

![MCP 天气查询时序图。应用内的客户端向 MCP 服务端发现和调用工具，大模型选择工具和参数，并根据查询结果回答用户。](./images/mcp-weather.svg)

## 调用参数
控制模型如何生成响应。
| 参数 | 控制什么 | 常见用途 |
|---|---|---|
| `temperature` | 选择 token 时的随机性 | 降低温度让回答更稳定，提高温度让创作更多样 |
| `top_p` | 采样候选所覆盖的累计概率 | 将采样范围限制在概率较高的一组 token 内 |
| `top_k` | 候选 token 的最大数量 | 排除排名靠后的 token |
| `max_tokens` | 输出 token 数的上限 | 控制延迟和成本 |
| `min_tokens` | 输出 token 数的下限 | 避免响应过早结束 |
| `stop` / `stop_token_ids` | 触发停止的文本或 token ID | 在分隔符、章节或工具调用边界处停止 |
| `presence_penalty` | 根据 token 是否已经出现施加惩罚 | 鼓励引入新话题或新措辞 |
| `frequency_penalty` | 根据 token 出现的次数施加惩罚 | 减少词语或短语的反复出现 |
| `repetition_penalty` | 对提示词或输出中出现过的 token 施加惩罚 | 在开源推理服务中常用于抑制重复 |
| `seed` | 采样使用的随机种子 | 提高测试的可复现性 |
| `logprobs` | token 的对数概率信息 | 调试、评分或检查生成结果 |
| `n` / `best_of` | 候选输出的数量 | 生成多个备选结果，同时增加开销 |

## 确定性推理
每次向大模型发送相同请求，都会得到相同的回答。

大多数推理服务默认无法做到这一点。即使设置了 temperature=0，反复发送同一个提示词，也可能收到不同的回答。

### 为什么 temperature=0 仍可能产生不同输出
- 由于浮点数的精度有限，每一步计算都可能发生舍入。因此，同样三个数，先加哪两个可能影响最终结果。
$$
(a+b)+c \ne a+(b+c)
$$

- 批次不同，推理引擎可能会采用不同的kernel或执行策略，对结果产生影响

### 什么时候需要确定性推理
- 调试和回归测试：复现异常输出
- 强化学习训练：
- 生产环境中的一致性：有些应用要求同一个输入得到一致的结果，例如客服工单分类、结构化信息提取，或将请求路由到不同的系统
- 审计与合规：在受监管的环境中，团队可能需要解释系统是如何得出某个结果的。能够复现推理结果，有助于调试、审计和调查异常行为。

### 如何启用
要解决 batch 大小改变求和顺序的问题，可以使用具有批次不变性的算子。启用方式如下
- vllm：环境变量 VLLM_BATCH_INVARIANT=1
- sglang：启动参数 --enable-deterministic-inference