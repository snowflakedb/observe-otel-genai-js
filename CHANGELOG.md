# Changelog

All notable changes to this project will be documented in this file. The
format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Versions follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed
- Content attributes are capped at 1,048,576 characters each by default. Longer
  content is trimmed and marked with `.truncated` and `.original_size_bytes`.
  Releases 0.1.0 to 0.3.0 had no default cap. `DEFAULT_MAX_CONTENT_LENGTH` changes
  from 32,768 to this value and is now applied by default. Set
  `contentCapture: { maxContentLength: 0 }` to turn the cap off, or another value
  to change it. Nothing changes under the default `metadata_only` mode, which
  records no content.
- `ClientConfig.contentCapture` accepts a partial object, so
  `{ maxContentLength: 8192 }` is enough; unset fields keep their defaults.

### Fixed
- An unknown or empty content capture mode, such as a typo in an environment
  variable, now records no content and logs a warning when it is set on the
  `Client`. It used to record all content.
- `no_tool_content` leaves out the text of an error from a tool or a retriever, on
  its own span and on the parent spans it reaches. The text often repeats the
  arguments or the output. `error.type` and `error.category` are still recorded.
- LangChain: under `no_tool_content`, a chain or graph input or output that has no
  `messages`, `input`, `question`, `text` or `output` to read is no longer recorded
  as JSON, since it can hold tool results and retrieved documents. A string `answer`
  in the output is still recorded.
- OpenAI and Anthropic: options set with `withMetadata`, including `contentCapture`,
  now apply to every call made with the same params object, to copies of it, and to
  the OpenAI SDK's `.stream()` helpers. They used to apply to the first call only,
  so a per-call `metadata_only` could be lost on the next one.
- `wrapAnthropic` passes the second argument of `messages.create` (`signal`,
  `timeout`, `headers`, `maxRetries`) on to the SDK. It used to be dropped, so an
  abort signal or a timeout had no effect.
- Trimming content with many small parts, such as tens of thousands of short
  messages, no longer blocks the event loop for seconds. The trimmed output is
  unchanged.

## [0.3.0] - 2026-12-04

### Added
- `invoke_agent` spans carry the agent's instructions as `gen_ai.system_instructions`,
  as semconv 1.37 allows. Set them with `AgentInvocationStart.systemPrompt` or
  `recorder.setSystemPrompt(...)`. The Vercel AI SDK integration takes them from the
  operation's `instructions` (`system` for `generateObject` and `streamObject`),
  the Claude Agent SDK from a string or custom `systemPrompt` (root span only),
  and OpenAI Agents from the `instructions` of the agent's first Responses call.
  They follow the same content capture rules as on `chat` spans.
- `systemPrompt` (on `GenerationStart`, `Generation` and `AgentInvocationStart`)
  also takes a list of strings, written as one `gen_ai.system_instructions` part
  each. The new `SystemPrompt` type is exported.
- Vercel AI SDK: each step runs with its operation's `invoke_agent` span active,
  so spans the step starts outside a tool parent under the agent. A nested
  `generateText` in `repairToolCall`, or in `generateText`'s `prepareStep`, used to
  parent under whatever was active when the operation started, next to the agent
  rather than inside it, and its own `invoke_agent` span read as a second turn of
  the conversation. `streamText` runs `prepareStep` outside the step, so a call
  there still parents as before. The integration binds the context manager's
  `AsyncLocalStorage` to the AI SDK's `ai:telemetry` tracing channel while an
  operation with an `invoke_agent` span is open; it needs Node and an
  `AsyncLocalStorage` context manager, and otherwise does nothing.
- `GenaiContextManager` (`@snowflake/observe-otel-genai/context-manager`), an
  `AsyncLocalStorageContextManager` that exposes its storage. Register it in place
  of the default one (`new NodeSDK({ contextManager: new GenaiContextManager() })`);
  the integration also finds the default manager's storage, but only through its
  private field. It needs `@opentelemetry/context-async-hooks` 2.x or 3.x, a new
  optional peer dependency.
- Caller attributes: every start call and integration takes `attributes`,
  written on the span, and `metricAttributes`, added to every metric data point
  the operation records. Keys are written as given, so a tenant or a feature
  can use a semantic-convention key or a namespace of its own. A caller key wins
  over the library's value for it, except `error.type`, `error.category` and
  `gen_ai.token.type`. Recorders gain `setMetricAttributes(...)`, and an
  attribute set with `setAttributes(...)` now also wins over the library's
  value at the end of the span. The Vercel AI SDK, OpenAI, Anthropic, LangChain
  and Claude Agent SDK integrations pass both to every span and metric of a
  call, its `execute_tool` spans included. `withMetadata` merges them over the
  instrumentation config's key by key. Under `allow_list` only keys on the list
  are kept, of both. `CallerAttributes` is exported.
- OpenAI Agents: `deriveOptions(trace)` on `OpenAIAgentsInstrumentation` and
  `GenAIOtelTracingProcessor` returns a run's `attributes` and
  `metricAttributes`, for example from `trace.metadata`. They go on the run's
  `invoke_workflow`, `invoke_agent`, `execute_tool` and AI SDK `chat` spans and
  their metrics, and on the `chat` spans and token usage `OpenAIInstrumentation`
  records for the run's model calls. Code inside a tool does not get them.
  `DeriveTraceOptions` is exported.
- `gen_ai.request.reasoning.level` on generation spans from the OpenAI,
  Anthropic and Vercel AI SDK integrations, holding the reasoning effort the
  request sent: OpenAI `reasoning_effort` or `reasoning.effort`, Anthropic
  `output_config.effort`, and for the Vercel AI SDK the effort in the model
  provider's `providerOptions` entry. Before, only the Claude Agent SDK
  integration recorded it.

### Deprecated
- `tags` and `metadata` on the start calls, the generation result, the client
  config and the integration options. They were never written to spans or
  metrics; use `attributes` or `metricAttributes`.
- OpenAI Agents: writing `Trace.metadata` as `genai.metadata.<key>` on the
  workflow span. It still happens when `deriveOptions` is unset; use
  `deriveOptions` to map the metadata to caller attributes.

### Fixed
- `gen_ai.system_instructions` keeps separate system messages as separate parts
  instead of joining them into one: Anthropic `system` text blocks (joined with
  `\n` before), and AI SDK system messages (joined with `\n\n` before).
- Vercel AI SDK: `instructions` / `system` given as a `SystemModelMessage` or a
  list of them is now recorded. Before, only a plain string was.
- System messages that are part of the chat history are kept in
  `gen_ai.input.messages`, as semconv asks, instead of being dropped or moved to
  `gen_ai.system_instructions`:
  - Vercel AI SDK: system messages in `prompt` / `messages` (with
    `allowSystemInMessages`). Only the call's `instructions` / `system` go to
    `gen_ai.system_instructions`, also on `generateObject` and `streamObject`,
    which used to move every system message there.
  - OpenAI Agents, Chat Completions and AI SDK paths: every system message in
    the request, the agent's instructions included, since they can't be told
    apart. Before, Chat Completions dropped them, and AI SDK `chat` spans moved
    them to `gen_ai.system_instructions`.
- With `@openai/agents` 0.23 or later, a failed `Runner.run()` set `error.type`
  to `_OTHER` on its `invoke_workflow` span and workflow duration metric,
  instead of the error's class, such as `AuthenticationError`. From 0.23 the
  SDK ends the trace before `run()` rejects, so the span closed before the
  error reached it.

## [0.2.0] - 2026-11-10

### Added
- Support for OpenTelemetry JS SDK 3.x: the `@opentelemetry/instrumentation`
  peer range is now `>=0.200.0 <0.400.0`. Before, npm refused to install the
  package into an app that had `@opentelemetry/instrumentation` 0.300. CI runs
  the tests on both SDK 2.x and 3.x.

### Removed
- **Breaking:** the `@snowflake/observe-otel-genai/bootstrap` entry point and
  `bootstrapOtel()`. Start the standard OpenTelemetry SDK instead, for example
  `new NodeSDK({ serviceName: 'my-agent' }).start()` from
  `@opentelemetry/sdk-node` 0.209.0 or later. Earlier versions export only
  traces unless `OTEL_METRICS_EXPORTER=otlp` is set, and `bootstrapOtel()`
  always exported metrics, so do not pin an earlier version. `NodeSDK` reads
  the same `OTEL_EXPORTER_OTLP_*` variables, plus `OTEL_RESOURCE_ATTRIBUTES`
  and the resource detectors that `bootstrapOtel()` skipped. `bootstrapOtel()`
  also read `OTEL_SERVICE_VERSION` and `OTEL_DEPLOYMENT_ENVIRONMENT_NAME`,
  which are not standard; set
  `OTEL_RESOURCE_ATTRIBUTES=service.version=...,deployment.environment.name=...`
  instead.
- The optional peer dependencies only the bootstrap entry point used:
  `@opentelemetry/sdk-trace-node`, `@opentelemetry/sdk-trace-base`,
  `@opentelemetry/sdk-metrics`, `@opentelemetry/resources`,
  `@opentelemetry/exporter-trace-otlp-http`,
  `@opentelemetry/exporter-metrics-otlp-http` and
  `@opentelemetry/semantic-conventions`, and `@opentelemetry/context-async-hooks`,
  which nothing used.

### Fixed
- OpenAI: `gen_ai.provider.name` comes from the client's base URL host, so an
  OpenAI client pointed at Snowflake Cortex, Azure, Bedrock, Groq, DeepSeek, xAI,
  Mistral or Gemini no longer reports `openai`. Unknown hosts still report
  `openai`.
- LangChain adapter: a `ChatOpenAI` built with a `configuration.baseURL` reports
  the provider of that host the same way.
- Claude Agent SDK: with no routing flag set, `gen_ai.provider.name` is the
  provider of `ANTHROPIC_BASE_URL`, such as `snowflake` for Snowflake Cortex.
- Vercel AI SDK: models from `createBedrockMantle` (`bedrock-mantle.*`) and
  `createBedrockAnthropic` (`bedrock.anthropic.messages`) report `aws.bedrock`
  instead of the raw AI SDK provider id.

## [0.1.0] - 2026-11-02

First release.

### Added
- Spans for model calls, embeddings, tool calls, retrievals, agent runs,
  workflow runs and agent creation, and six GenAI histograms, following the
  GenAI semantic conventions.
- Instrumentations for the OpenAI SDK, OpenAI Agents SDK, LangChain.js and
  LangGraph, Claude Agent SDK and Vercel AI SDK, and a client wrapper for the
  Anthropic SDK.
