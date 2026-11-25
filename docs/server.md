# HTTP 服务（T7.1）

```
m5e serve --models inkling=models/inkling-2-mini-m5w,qwen=models/qwen3.8-27b-m5w [--port 8080] [--ctx 32768]
```

只监听 127.0.0.1。启动时加载列表里第一个模型；一次只驻留一个模型，请求的 `model` 不同就先释放当前模型再加载（T7.2）。请求逐个处理，不并发（PRD“以后再说”）。

## 接口

- `GET /health`：`{"status":"ok","model":<当前模型>}`。
- `GET /v1/models`：列出 `--models` 里的名字。
- `POST /v1/chat/completions`：
  - 读取：`model`、`messages`（`role`、`content` 为字符串或文本片段数组、助手消息可带 `reasoning_content`）、`stream`、`max_tokens` / `max_completion_tokens`（默认 2048）、`temperature`、`top_p`、`top_k`、`min_p`、`presence_penalty`、`repetition_penalty`、`seed`、`reasoning_effort`。
  - `reasoning_effort`：Inkling 取 none、minimal、low、medium、high、xhigh、max（不给时 0.9）；Qwen 的 none 关闭思考，low、medium、xhigh 原样，high 与不给时按 xhigh。
  - 默认采样：Inkling temperature 1、top_p 1；Qwen 思考时 1.0 / 0.95 / top_k 20，不思考时 0.7 / 0.8 / presence 1.5（同 `m5e run`）。
  - 回复：`choices[0].message.content` 与 `reasoning_content` 分开；`finish_reason` 为 stop（遇到 EOS）或 length；`usage`。
  - `stream: true`：SSE，先发 `role`，再逐段发 `reasoning_content` 或 `content` 增量，最后一块带 `finish_reason`，以 `data: [DONE]` 结束。

流式时发送失败（客户端断开）就停止生成，日志记 `finish client disconnected`。生成在多字节字符中间停下（达到 max_tokens 或遇到特殊 token）时，不完整的尾部字节丢弃并记日志，不进 JSON。`max_tokens` 须在 1 到上下文长度之间，`seed` 须是非负整数，采样参数越界（如 top_p > 1）回 400。

思考与正文的切分按特殊 token：Qwen 的 `<think>` / `</think>`（模板以 `<think>\n` 结尾，所以开始时处于思考段），Inkling 的 `<|content_thinking|>` / `<|content_text|>`；其它特殊 token（`<|message_model|>`、`<|end_message|>` 等）不输出。正文开头的换行去掉。

生成路径：Inkling 预填充除最后一个 token 外的提示，再逐 token 解码（贪心用 GPU argmax 并在 GPU 上施加惩罚，否则 CPU 抽样）。Qwen 预填充同样处理；贪心且无惩罚时用 MTP 推测解码（k = 2，同 `m5e run` 的快速路径：预填充时同时填 MTP 层的 KV），其余贪心按 16 个一批，采样用 CPU。

## 错误

请求解析与检查阶段（JSON、消息角色、模型名、上下文长度、参数范围）的错误回 400，正文 `{"error":{"message":...}}`，服务继续运行。做法：`M5E_FAIL` 在线程局部标志 `m5e_throw` 置位时抛 `M5eError`，只在解析与检查时置位；加载模型、预填充、生成中的错误仍打印原因并退出。每个请求在 stderr 记一行（模型、提示 token 数、生成数、耗时、结束原因）。

## 测试

`tests/check_server.py` 启动服务（端口 18081，两个模型），检查：模型列表；top_p 越界、负 seed 回 400；max_tokens 3–12 截断多字节字符（🦜 与埃及象形文字）时 JSON 仍合法；流式客户端读 200 字节后断开，服务 0.1 s 内可再响应；两个模型的非流式回答（17 + 25 = 42）、思考字段、usage；流式增量拼起来与非流式结果逐字相同；Qwen 采样请求；坏 JSON、未知角色、未知模型、超出上下文都回 400 且服务仍可用；模型加载与切换 < 3 s。实测全部通过，加载 0.44 s（Inkling）、切换到 Qwen 0.79 s。
