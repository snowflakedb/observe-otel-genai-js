# Semantic conventions mapping

Every span attribute, event, and metric this library emits, and when each is set. Names follow the [OTel GenAI semantic conventions](https://opentelemetry.io/docs/specs/semconv/gen-ai/) where they exist. Library-specific attributes use the `genai.*` prefix, kept apart from the standard `gen_ai.*` namespace.

"Generation spans" below means `chat`, `text_completion`, and `generate_content` spans. Empty strings are never written, unless a row says otherwise.

## Span attributes

### Identity / routing

| Attribute | Type | Where |
|---|---|---|
| `gen_ai.operation.name` | string | every span: `chat`, `text_completion`, `generate_content`, `embeddings`, `execute_tool`, `invoke_agent`, `invoke_workflow`, `create_agent`, or `retrieval` |
| `genai.sdk.name` | string | every span, always `"observe-otel-genai-js"` |
| `gen_ai.conversation.id` | string | every span except `create_agent`, when set (see [Identity resolution](#identity-resolution)) |
| `genai.conversation.title` | string | generation and `execute_tool` spans, when set. Under `metadata_only` it is written as an empty string. |
| `genai.conversation.turn_index` | int | generation spans, when `turnIndex` is set |
| `genai.conversation.turn_role` | string | generation spans, when `turnRole` is set |
| `gen_ai.agent.name` | string | every span except `invoke_workflow`, when set |
| `gen_ai.agent.version` | string | with the agent name it belongs to |
| `gen_ai.agent.id` | string | `invoke_agent` and `create_agent` spans, when set |
| `gen_ai.agent.description` | string | `invoke_agent` and `create_agent` spans, when set |
| `user.id` | string | every span, when set |
| `genai.generation.id` | string | generation spans; generated when the caller does not supply one |
| `genai.parent_generation_ids` | string[] | generation and `invoke_agent` spans, when `parentGenerationIds` is set. Span links are also added (see [Span links](#span-links)). |

### Caller attributes

Values of your own, such as a tenant, a feature, or an experiment arm, go in `attributes` and `metricAttributes`. Every start call (`startGeneration`, `startStreamingGeneration`, `startEmbedding`, `startToolExecution`, `startRetrieval`, `invokeAgent`, `invokeWorkflow`, `createAgent`) takes both, and so does each integration: `deriveOptions` or the wrapper options for the Vercel AI SDK, `withMetadata` for OpenAI and Anthropic, `deriveOptions` for the OpenAI Agents SDK, and the handler or `wrapQuery` options for LangChain and the Claude Agent SDK. An integration puts them on every span and metric it records for the call, its `execute_tool` spans included. The OpenAI Agents integration also hands them to the run's OpenAI model calls, whose `chat` spans `OpenAIInstrumentation` records.

- `attributes` are written on the span, after the library's own attributes, so a key here wins over the library's value for it. A recorder's `setAttributes(...)` works the same way. They are never metric attributes.
- `metricAttributes` are added to every data point the operation records (see [Metrics](#metrics)), and a recorder's `setMetricAttributes(...)` adds more. They are never written on the span.

Keys are written as given, with no prefix. Use a semantic-convention key where one exists (`user.id`, `gen_ai.conversation.id`) and a namespace of your own otherwise (`acme.tenant.id`). Values that hold for the whole process, such as a deployment or a region, belong on the OpenTelemetry resource instead. Neither is handed down to spans started inside. Under `allow_list` only keys on the list are kept, of both; see [content-retention.md](content-retention.md).

The `tags` and `metadata` fields that the start calls and integrations also accept are deprecated, and are not written anywhere.

### Identity resolution

The agent name, conversation id, conversation title, and user id each take the first value set by: the span's own value, then the enclosing scope (a `withX(...)` helper, or the span it runs under), then the `Client` config. An `invoke_agent` span that none of these names takes its `fallbackAgentName`, which each integration sets to its own name. Spans inside it take the same name; another agent inside it does not. The agent version comes only with the agent name it belongs to. The full rules, and where each integration reads these values, are in [Identity](integrations.md#identity).

### Model

| Attribute | Type | Where |
|---|---|---|
| `gen_ai.provider.name` | string | generation, `embeddings`, `execute_tool`, `retrieval`, `invoke_agent`, and `create_agent` spans, when the provider is known |
| `gen_ai.request.model` | string | the same spans, when the model is known |
| `gen_ai.response.model` | string | generation and `embeddings` spans, when the provider reports it |
| `gen_ai.response.id` | string | generation spans, when the provider reports it |
| `server.address` | string | generation and `embeddings` spans, when `serverAddress` is set. The OpenAI integration (Chat Completions, Responses, embeddings) takes it from the client's `baseURL`. |
| `server.port` | int | generation and `embeddings` spans, when `serverPort` is set. The OpenAI integration uses the `baseURL` port, else 443 for `https` and 80 for `http`. |

### Request controls

On generation spans, when the call sets them, unless noted.

| Attribute | Type | Notes |
|---|---|---|
| `gen_ai.request.max_tokens` | int | |
| `gen_ai.request.temperature` | float | |
| `gen_ai.request.top_p` | float | |
| `gen_ai.request.frequency_penalty` | float | |
| `gen_ai.request.presence_penalty` | float | |
| `gen_ai.request.stop_sequences` | string[] | |
| `gen_ai.request.seed` | int | |
| `gen_ai.request.choice.count` | int | the `n` parameter |
| `gen_ai.request.tool_choice` | string | |
| `gen_ai.request.thinking.enabled` | bool | |
| `gen_ai.request.thinking.budget_tokens` | int | |
| `gen_ai.request.stream` | bool | `true` on streaming generations; not written otherwise |
| `gen_ai.output.type` | string | requested output type: `text`, `json`, `image`, or `speech`. The OpenAI integration sets `json` or `text` from `response_format` (Chat Completions) or `text.format` (Responses). |
| `gen_ai.request.encoding_formats` | string[] | `embeddings` spans only |
| `gen_ai.request.reasoning.level` | string | the reasoning effort requested, as sent. OpenAI: `reasoning_effort` (Chat Completions) or `reasoning.effort` (Responses). Anthropic: `output_config.effort`. Vercel AI SDK: the effort in the model provider's `providerOptions` entry (`reasoningEffort`, Anthropic's `effort`, or Google's `thinkingConfig.thinkingLevel`); the provider-neutral `reasoning` setting is not recorded. Claude Agent SDK: the `effort` option, on `invoke_agent` and the main thread's generation spans. |

### Response / usage

| Attribute | Type | Where |
|---|---|---|
| `gen_ai.response.finish_reasons` | string[] | generation spans; a one-item list holding the stop reason |
| `gen_ai.usage.input_tokens` | int | generation and `embeddings` spans |
| `gen_ai.usage.output_tokens` | int | generation spans |
| `gen_ai.usage.cache_read.input_tokens` | int | generation spans |
| `gen_ai.usage.cache_write.input_tokens` | int | generation spans. Anthropic `cache_creation_input_tokens`, AI SDK `cacheWrite`, and OpenAI `cache_write_tokens` all map here. |
| `gen_ai.usage.reasoning.output_tokens` | int | generation spans |
| `gen_ai.response.time_to_first_chunk` | double (s) | streaming generation spans; same value as the `gen_ai.client.time_to_first_token` metric |
| `gen_ai.conversation.compacted` | bool | Claude Agent SDK: `true` on the `invoke_agent` span and later generation spans once the CLI compacts the conversation |
| `genai.usage.is_partial` | bool | `true` on a generation span without the final token count: a Claude Agent SDK call whose usage is a mid-reply snapshot, or an OpenAI or Anthropic stream the caller stopped reading before the count arrived. The output count is left out rather than reported low. Also on a Claude Agent SDK `invoke_agent` span when any of its own calls is partial. |

On generation spans, token counts of zero are left out. The Claude Agent SDK also puts each agent's own input and output token sums on its `invoke_agent` span.

### Embedding-only

| Attribute | Type | Where |
|---|---|---|
| `gen_ai.embeddings.input_count` | int | when the result reports it |
| `gen_ai.embeddings.dimension.count` | int | when the request or result gives it |
| `gen_ai.embeddings.input_texts` | string[] | only with `embeddingCapture.captureInput: true` and a mode other than `metadata_only` or `allow_list`. Keeps the first `maxInputItems` texts (default 20), each cut to `maxTextLength` characters (default 1024). |

### Tool-execution-only

| Attribute | Type | Where |
|---|---|---|
| `gen_ai.tool.name` | string | when known; the span name uses `unknown` otherwise |
| `gen_ai.tool.call.id` | string | when known |
| `gen_ai.tool.type` | string | when known |
| `gen_ai.tool.description` | string | when known |
| `gen_ai.tool.call.arguments` | string (JSON) | `full` mode only |
| `gen_ai.tool.call.result` | string (JSON) | `full` mode only |

### Retrieval-only

`retrieval` spans record a context fetch from a vector database or search system.

| Attribute | Type | Where |
|---|---|---|
| `gen_ai.data_source.id` | string | the index or collection queried, when known |
| `gen_ai.retrieval.top_k` | int | number of documents requested, when known |
| `gen_ai.retrieval.query.text` | string | `full` mode only |
| `gen_ai.retrieval.documents` | string (JSON) | `full` mode only. An array of `{ id?, content?, score?, metadata? }`. |

### Agent-invocation-only

`invoke_agent` spans carry the agent's input, output and instructions, under the same content rules as generation spans:

| Attribute | Type | Source |
|---|---|---|
| `gen_ai.input.messages` | string (JSON) | `AgentInvocationStart.input`, or `recorder.setInput(...)` |
| `gen_ai.output.messages` | string (JSON) | `recorder.setOutput(...)` |
| `gen_ai.system_instructions` | string (JSON) | `AgentInvocationStart.systemPrompt`, or `recorder.setSystemPrompt(...)` |

### Agent-creation-only

`create_agent` spans carry `gen_ai.operation.name`, `genai.sdk.name`, the agent name, id, version, and description, and the provider, model and user id when set. The user id comes from `AgentCreationStart.userId`, else the `withUserId(...)` scope, else the client config. They carry no conversation id or messages, since those belong to an invocation, not to the agent.

### Workflow

`client.invokeWorkflow(...)` records an `invoke_workflow <workflow name>` span: steps chained together that decide nothing on their own, so it has no agent name. It carries `gen_ai.operation.name`, `genai.sdk.name`, `gen_ai.workflow.name` when given, the conversation id and user id (its own, else the scope, else the client config), and the input and output messages under the usual content rules. A failed workflow's `error.type` is the error's class name, else `_OTHER`. Spans started inside it take its conversation id and user id, and keep the enclosing agent's name, if any. It records `gen_ai.invoke_workflow.duration` with the workflow name.

### OpenAI Agents workflow

Each OpenAI Agents run gets an `invoke_workflow <workflow name>` span above its `invoke_agent` spans. It has no agent name. It records `gen_ai.invoke_workflow.duration` with the workflow name.

| Attribute | Type | Where |
|---|---|---|
| `gen_ai.operation.name` | string | `invoke_workflow`, whether the run uses one agent or several |
| `genai.sdk.name` | string | always |
| `gen_ai.workflow.name` | string | the trace name (`RunConfig.workflowName`, or the `withTrace` name). For a run given none, the agent passed to `run()`. |
| `gen_ai.conversation.id` | string | the `conversationId` passed to `run()`, else the SDK's `Trace.groupId` |
| `user.id` | string | the `withUserId(...)` scope the trace opens in, else the client config |
| `error.type` | string | when the run fails: the SDK's error class name, else `_OTHER` |
| `genai.metadata.<key>` | string / number / bool | one per string, number, or boolean entry in the SDK's `Trace.metadata`, unless `deriveOptions` is set. Deprecated: map `Trace.metadata` to [caller attributes](#caller-attributes) with `deriveOptions` instead. |

### Errors

Set only when the operation fails.

| Attribute | Type | Values |
|---|---|---|
| `error.type` | string | see below |
| `error.category` | string | `timeout`, `rate_limit`, `auth_error`, `server_error`, `client_error`, or `sdk_error` (when nothing more specific matches). |

Default `error.type` by span:

| Span | `error.type` |
|---|---|
| generation | `provider_call_error`, `mapping_error` (the response could not be read), or `validation_error` |
| `embeddings` | `provider_call_error` or `validation_error` |
| `execute_tool` | `tool_execution_error` |
| `invoke_agent`, `retrieval` | `provider_call_error` |
| `create_agent` | `validation_error` |
| `invoke_workflow` | the error's class name, such as `TypeError`, else `_OTHER` |

An integration can replace the default with a more precise name through `recorder.setErrorType(...)`. The OpenAI Agents integration does this with the SDK's own error class (for example `InputGuardrailTripwireTriggered`), but only for class-like names ending in `Error`, `Exception`, or `TripwireTriggered`. Free-form error text never becomes `error.type`, so it cannot blow up metric cardinality.

A failed span also gets status `ERROR` and an `exception` event. Under `metadata_only`, a failed call records no exception event and the status message is just the error category. `no_tool_content` does the same for an error from a tool or a retriever, on that span and on every parent span the same error reaches. If your code copies the error's text into a new error, set the original as its `cause` so the new one is recognized.

### Span links

A generation or `invoke_agent` span with `parentGenerationIds` gets a link to each parent it can resolve, with link attribute `gen_ai.relationship = "depends_on"`. A parent given as a span context always resolves. A parent given as a generation id resolves only if that generation started in the same process recently (by default within 5 minutes, set by `spanLinkMap`). Ids that do not resolve still appear in `genai.parent_generation_ids`.

## Content capture

Content is written as span attributes in the OTel GenAI 1.37+ structured message shape. OpenTelemetry JS has no nested attribute values, so each structured value is a JSON string. The default mode is `metadata_only`, which writes none of the attributes below. `allow_list` drops them all as well; see [content-retention.md](content-retention.md). `contentCapture.enabled: false` turns all of them off in every mode, except embedding input texts, which follow `embeddingCapture.captureInput` instead.

| Attribute | Spans | `no_tool_content` | `full` |
|---|---|---|---|
| `gen_ai.system_instructions` | generation, `invoke_agent` | yes | yes |
| `gen_ai.input.messages` | generation, `invoke_agent`, `invoke_workflow` | yes, with tool arguments and results removed | yes |
| `gen_ai.output.messages` | generation, `invoke_agent`, `invoke_workflow` | yes, with tool arguments and results removed | yes |
| `gen_ai.tool.definitions` | generation, when the request lists tools (OpenAI Chat Completions and Responses, LangChain, the Vercel AI SDK telemetry integration, the Claude Agent SDK main thread with names only) | `type` and `name` only | adds `description` and `parameters` |
| `gen_ai.tool.call.arguments`, `gen_ai.tool.call.result` | `execute_tool` | no | yes |
| `gen_ai.retrieval.query.text`, `gen_ai.retrieval.documents` | `retrieval` | no | yes |
| `gen_ai.embeddings.input_texts` | `embeddings` | yes, if `embeddingCapture.captureInput` is on | same |

Size: each value is capped at 1,048,576 characters by default (`DEFAULT_MAX_CONTENT_LENGTH`). Set `contentCapture.maxContentLength` to change the cap, or to `0` to turn it off. `gen_ai.embeddings.input_texts` is not covered; it has its own limits in `embeddingCapture`. A value over the cap is trimmed:

- Message, system instruction, and document attributes stay valid JSON. Text values (`content`, `arguments`, `response`, `text`) are shortened first, and structural fields such as `role`, `type`, and `id` are kept. If that is not enough, whole entries are dropped: the oldest messages, or the lowest-ranked documents.
- Tool definitions drop `parameters`, then `description`, then whole entries from the end.
- Plain string values (tool arguments and results, the retrieval query) are cut using `contentCapture.truncationStrategy` (`middle`, `end`, or `head_tail`).

A cut value also gets `<attribute>.truncated = true` and `<attribute>.original_size_bytes`.

## Metrics

All six are histograms.

| Name | Unit | Recorded for | Buckets |
|---|---|---|---|
| `gen_ai.client.operation.duration` | s | generation, `embeddings`, `invoke_agent`, `create_agent`, `retrieval` | powers of 2, 0.01 s to 81.92 s |
| `gen_ai.invoke_workflow.duration` | s | `invoke_workflow`, which the GenAI conventions give a histogram of its own, since a workflow often runs for minutes | 1, 5, 10, 30, 60, 120, 300, 600, 1800, 3600, 7200 s, as the conventions advise |
| `gen_ai.client.token.usage` | token | generation (all token types), `embeddings` (`input` only); counts of zero are not recorded | powers of 4, 1 to 67,108,864 |
| `gen_ai.client.time_to_first_token` | s | streaming generations, from `setFirstTokenAt` or `setTimeToFirstToken` | powers of 2, 0.01 s to 81.92 s |
| `gen_ai.client.tool_calls_per_operation` | count | every generation, including zero | OTel SDK default |
| `gen_ai.client.tool_execution.duration` | s | `execute_tool` (kept separate so `gen_ai.tool.name` does not multiply the other series) | powers of 2, 0.01 s to 81.92 s |

Attributes on each data point:

| Attribute | On |
|---|---|
| `gen_ai.operation.name`, `gen_ai.provider.name`, `gen_ai.request.model`, `gen_ai.agent.name` | every metric except `invoke_workflow.duration`: a workflow has none of these |
| `error.type`, `error.category` | `operation.duration`, `tool_execution.duration` and `invoke_workflow.duration`, when the operation failed |
| `gen_ai.tool.name` | `tool_execution.duration` |
| `gen_ai.workflow.name` | `invoke_workflow.duration`, when the workflow has a name |
| `gen_ai.token.type` | `token.usage`: `input`, `output`, `cache_read`, `cache_write`, or `reasoning` |
| `gen_ai.conversation.id` | opt-in, see below |
| `user.id` | opt-in, see below |
| the caller's `metricAttributes` | every metric of the operation (see [Caller attributes](#caller-attributes)) |

The always-present attributes are written as empty strings when unknown. `error.type` and `error.category` are set only when the operation failed, as the GenAI conventions ask; a successful data point has neither. String values are trimmed, as they are on spans. A key in the caller's `metricAttributes` wins over the library's value for it, except `error.type`, `error.category`, and `gen_ai.token.type`. Each distinct value adds a time series, so keep them low cardinality. Only `input` and `output` are well-known `gen_ai.token.type` values in the spec; the others are library extensions.

`gen_ai.conversation.id` and `user.id` are off by default, because each adds one time series per conversation or per user. Turn them on with `new Client({ metricAttributes: { conversationId: true, userId: true } })` (either one alone works). They are then added to every data point whose span has a value that is not blank: generation, `embeddings`, `invoke_agent`, `invoke_workflow`, `execute_tool`, and `retrieval`. `create_agent` data points can carry the user id, but never the conversation id.

## Span kinds and names

| Operation | SpanKind | Span name |
|---|---|---|
| Generation (streaming or not) | `CLIENT` | `{operation} {model}` |
| Embeddings | `CLIENT` | `embeddings {model}` |
| Retrieval | `CLIENT` | `retrieval {data source id}` |
| Tool execution | `INTERNAL` | `execute_tool {tool name}` |
| Agent invocation | `INTERNAL` | `invoke_agent {agent name}` |
| Agent creation | `INTERNAL` | `create_agent {agent name}` |
| Workflow | `INTERNAL` | `invoke_workflow {workflow name}` |

When the second part is empty, the name is the operation alone (tool spans use `execute_tool unknown`).

## Instrumentation scope

Spans and metrics from a `Client` you create use the scope name `@snowflake/observe-otel-genai`. The OTel-native instrumentations use their own scope names, such as `@snowflake/observe-otel-genai/openai-agents/instrumentation`, unless you pass them a `client`.
