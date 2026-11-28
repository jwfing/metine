# HTTP 服务（T7.1）

```
metine serve --models inkling=models/inkling-2-mini-mtw,qwen=models/qwen3.8-27b-mtw [--port 8080] [--ctx 32768]
```

只监听 127.0.0.1。启动时加载列表里第一个模型；一次只驻留一个模型，请求的 `model` 不同就先释放当前模型再加载（T7.2）。请求逐个处理，不并发（PRD“以后再说”）。

## 接口

- `GET /health`：`{"status":"ok","model":<当前模型>}`。
- `GET /v1/models`：列出 `--models` 里的名字。
- `POST /v1/chat/completions`：
  - 读取：`model`、`messages`（`role`、`content` 为字符串或文本片段数组、助手消息可带 `reasoning_content`）、`stream`、`stream_options.include_usage`、`max_tokens` / `max_completion_tokens`（默认 2048）、`temperature`、`top_p`、`top_k`、`min_p`、`presence_penalty`、`repetition_penalty`、`seed`、`reasoning_effort`。
  - `reasoning_effort`：Inkling 取 none、minimal、low、medium、high、xhigh、max（不给时 0.9）；Qwen 的 none 关闭思考，low、medium、xhigh 原样，high 与不给时按 xhigh。
  - 默认采样：Inkling temperature 1、top_p 1；Qwen 思考时 1.0 / 0.95 / top_k 20，不思考时 0.7 / 0.8 / presence 1.5（同 `metine run`）。
  - 回复：`choices[0].message.content` 与 `reasoning_content` 分开；`finish_reason` 为 stop（遇到 EOS）或 length；`usage`。
  - `stream: true`：SSE，先发 `role`，再逐段发 `reasoning_content` 或 `content` 增量，最后一块带 `finish_reason`，以 `data: [DONE]` 结束。`stream_options.include_usage` 为 true 时，`[DONE]` 前多发一块，`choices` 为空，带 `usage`。

流式时发送失败（客户端断开）就停止生成，日志记 `finish client disconnected`。生成在多字节字符中间停下（达到 max_tokens 或遇到特殊 token）时，不完整的尾部字节丢弃并记日志，不进 JSON。`max_tokens` 须在 1 到上下文长度之间，`seed` 须是非负整数，采样参数越界（如 top_p > 1）回 400。

思考与正文的切分按特殊 token：Qwen 的 `<think>` / `</think>`（模板以 `<think>\n` 结尾，所以开始时处于思考段），Inkling 的 `<|content_thinking|>` / `<|content_text|>`；其它特殊 token（`<|message_model|>`、`<|end_message|>` 等）不输出。正文开头的换行去掉。

生成路径：Inkling 预填充除最后一个 token 外的提示，再逐 token 解码（贪心用 GPU argmax 并在 GPU 上施加惩罚，否则 CPU 抽样）。Qwen 预填充同样处理；贪心且无惩罚时用 MTP 推测解码（草稿长度按置信度自适应、最多 7，T10.7 起；同 `metine run` 的快速路径：预填充时同时填 MTP 层的 KV），其余贪心按 16 个一批，采样用 CPU。

## 错误

请求解析与检查阶段（JSON、消息角色、模型名、上下文长度、参数范围）的错误回 400，正文 `{"error":{"message":...}}`，服务继续运行。做法：`METINE_FAIL` 在线程局部标志 `metine_throw` 置位时抛 `MetineError`，只在解析与检查时置位；加载模型、预填充、生成中的错误仍打印原因并退出。每个请求在 stderr 记一行（模型、提示 token 数、生成数、耗时、结束原因）。

## 测试

`tests/check_server.py` 启动服务（端口 18081，两个模型），检查：模型列表；top_p 越界、负 seed 回 400；max_tokens 3–12 截断多字节字符（🦜 与埃及象形文字）时 JSON 仍合法；流式客户端读 200 字节后断开，服务 0.1 s 内可再响应；两个模型的非流式回答（17 + 25 = 42）、思考字段、usage；流式增量拼起来与非流式结果逐字相同；Qwen 采样请求；坏 JSON、未知角色、未知模型、超出上下文都回 400 且服务仍可用；模型加载与切换 < 3 s。实测全部通过，加载 0.44 s（Inkling）、切换到 Qwen 0.79 s。

## 模型切换（T7.2）

一次只驻留一个模型：请求的 `model` 与当前不同时，先析构当前的 `QwenGpu` / `InklingGpu`（释放 GPU 缓冲、解除权重映射），再加载新模型并预热。加载后日志记 GPU 已分配内存（`MTLDevice.currentAllocatedSize`）。

修过的问题：`Gpu` 的方法在 C++ 主循环里调用 Metal，没有自动释放池，Metal 内部自动释放的对象一直不回收，连带分配的缓冲不释放：每加载一次模型 GPU 内存多约 1.93 GB（另起进程复现：同一个 `InklingGpu` 建、毁三次，毁后 0.63 → 1.22 → 1.82 GB）。现在 `Gpu` 的构造、析构、分配、映射、`begin`、`dispatch`、`barrier`、`end_and_wait` 各包一层 `@autoreleasepool`，毁后回到 0.03 GB；解码速度不变（tg64 49.1 tok/s，提交开销 1.57%）。

`tests/check_server.py` 依次切换 inkling → qwen → inkling → qwen：

| 指标 | 结果 |
|---|---|
| 加载与切换耗时（6 次，热缓存） | 0.37–0.50 s |
| 加载后 GPU 内存（ctx 8192） | Inkling 18.08 / 18.09 / 18.10 GB，Qwen 16.71 / 16.71 / 16.72 GB |

每次切换仍多约 0.01 GB，原因未定位（推测是设备级的管线与着色器缓存），测试的门限是同一模型几次加载之间相差 < 0.05 GB、单个模型 ≤ 24 GB。

## 工具调用（T7.3）

请求里的 `tools`（OpenAI 格式）与消息里的 `tool_calls`（`arguments` 为 JSON 字符串，服务端解析成对象；解析失败回 400）、`role: "tool"`（`tool_call_id`、`name`）按各模型的 `chat_template.jinja` 渲染：

- Qwen：工具定义按 `tojson`（默认分隔符、不排序、非 ASCII 原样）列在系统段的 `<tools>` 里，后接模板里的格式说明；助手的调用写成 `<tool_call>\n<function=名>\n<parameter=参>\n值\n</parameter>\n</function>\n</tool_call>`（值是字符串原样，否则 `tojson`）；连续的工具结果合进一条 user 消息，各自包在 `<tool_response>` 里。
- Inkling：开头一条 `<|message_system|>tool_declare<|content_xml|>`，内容是各工具 `{description, name, parameters, type}` 的紧凑、递归排序 JSON；工具结果的头是 `<|message_tool|>` 加函数名（取 `name`，没有时按 `tool_call_id` 找助手消息里的调用）；助手的调用写成 `<|message_model|>名<|content_invoke_tool_json|>{"name":…,"args":{…}}<|end_message|>`（参数按键排序、值紧凑）。

JSON 序列化用新加的 `json_dump`（紧凑或默认分隔符、可递归排序键，与 Python `json.dumps(ensure_ascii=False)` 一致）。`tests/check_tokenizer.py` 加了 4 组带工具的对话（只问、带 system、一次调用加结果、带思考与内容的两次调用加两条结果再提问），Qwen 14 组、Inkling 18 组对话与 transformers 的 `apply_chat_template(tools=…)` 逐字一致，编码逐 token 一致。

输出解析：
- Qwen：`<tool_call>` 与 `</tool_call>` 之间的文字不作正文，解析出函数名与各参数；参数在工具 schema 里声明为 string 时保留字符串，否则按 JSON 解析，解析不了按字符串。
- Inkling：`<|message_model|>` 之后、内容标记之前的头部文字不输出；`<|content_invoke_tool_json|>` 到 `<|end_message|>` 之间按 JSON 解析出 `name` 与 `args`。
- 解析不了的调用文字记日志并原样放回正文，不丢弃。
- 回复：`message.tool_calls`（`id`、`type: function`、`function.name`、`function.arguments` 为 JSON 字符串），有调用且无正文时 `content` 为 null，`finish_reason` 为 `tool_calls`；流式在结束块之前发一个带全部 `tool_calls` 的增量（带 `index`）。

`tests/check_server.py` 对两个模型：贪心问巴黎天气，得到 `get_weather({"city": "Paris"})`、`finish_reason: tool_calls`；流式得到同样的调用；把调用与工具结果（“Sunny, 21 degrees Celsius”）送回后，回答里含 21，`finish_reason: stop`。全部通过。
