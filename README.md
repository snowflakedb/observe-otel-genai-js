# @snowflake/observe-otel-genai

OpenTelemetry tracing and metrics for AI agents, following the [GenAI semantic conventions](https://opentelemetry.io/docs/specs/semconv/gen-ai/).

The library records a span for each model call, embedding, tool call, retrieval, agent run, workflow run and agent creation, plus six GenAI histograms (operation duration, token usage, time to first token, tool calls per operation, tool execution duration, workflow duration). It writes through the standard OpenTelemetry API, so the data goes wherever your app's exporter sends it: Observe, Tempo, Honeycomb, Jaeger, Datadog, or any other OTLP backend.

The core entry point depends only on `@opentelemetry/api`. It does not register providers, open network connections, or start background work; your OpenTelemetry setup does that.

## Install

Requires Node.js 22 or later. The package ships both ESM and CommonJS.

```bash
pnpm add @snowflake/observe-otel-genai @opentelemetry/api @opentelemetry/sdk-node @opentelemetry/instrumentation
```

Both OpenTelemetry JS SDK 2.x and 3.x work. SDK 3.x (`@opentelemetry/sdk-node` 0.300 and later) needs Node.js 22.15 or later.

If your app already sets up OpenTelemetry, skip `@opentelemetry/sdk-node` and add the instrumentations below to your existing setup.

## Add the instrumentation for your framework

Each framework has an instrumentation that traces your app without changing its code. Each framework package is an optional peer dependency.

| Framework | Instrumentation |
|---|---|
| [OpenAI SDK](docs/integrations.md#openai-sdk) | `new OpenAIInstrumentation()` from `@snowflake/observe-otel-genai/openai/instrumentation` |
| [OpenAI Agents SDK](docs/integrations.md#openai-agents-sdk) | `new OpenAIAgentsInstrumentation()` from `@snowflake/observe-otel-genai/openai-agents/instrumentation`, together with `OpenAIInstrumentation` for the model calls |
| [LangChain.js and LangGraph](docs/integrations.md#langchainjs--langgraph) | `new LangChainInstrumentation()` from `@snowflake/observe-otel-genai/langchain/instrumentation`. Under ESM, also call its `manuallyInstrument(...)` (see the link) |
| [Claude Agent SDK](docs/integrations.md#claude-agent-sdk) | `new ClaudeAgentSdkInstrumentation()` from `@snowflake/observe-otel-genai/claude-agent-sdk/instrumentation` |
| [Vercel AI SDK](docs/integrations.md#vercel-ai-sdk) | `new VercelAiSdkInstrumentation()` from `@snowflake/observe-otel-genai/vercel-ai-sdk/instrumentation`, or `registerTelemetry(genaiTelemetryIntegration(client))` from `@snowflake/observe-otel-genai/vercel-ai-sdk` |
| [Anthropic SDK](docs/integrations.md#anthropic-sdk) | No instrumentation: wrap the client with `wrapAnthropic(client, new Anthropic())` from `@snowflake/observe-otel-genai/anthropic` |

Each link shows the setup for that framework. Usually it is a preload file that starts the OpenTelemetry SDK and registers the instrumentation, with the app started as `node --import ./preload.mjs app.mjs`. Each model call then becomes a `chat` span, with token usage and duration metrics, sent where the standard `OTEL_*` environment variables, such as `OTEL_EXPORTER_OTLP_ENDPOINT`, point: see [docs/exporting.md](docs/exporting.md).

To give spans an agent name, conversation id and user id, run the code inside `withAgent(name, fn)`, `withConversationId(id, fn)` or `withUserId(id, fn)`, or set a default agent name and user id in the `Client` config. See [Identity](docs/integrations.md#identity).

### Without auto-instrumentation

To trace only some calls, or to skip the loader hook, wrap a client instead: `wrapOpenAI(client, new OpenAI())` from `@snowflake/observe-otel-genai/openai` traces every call made through that client. See [docs/integrations.md](docs/integrations.md) for the wrapper of each framework.

For a model or framework without an integration, record each call with the `Client` directly: `client.startGeneration(...)`, then `rec.setResult(...)` and `rec.end()` (or `await using rec = ...`). [examples/basic-chat](examples/basic-chat/index.ts) shows the full pattern, and the other `Client` methods cover embeddings, tools, retrievals, agents and workflows.

A recorder started this way does not become the parent of spans started after it. To nest spans under an agent, use the callback form `client.invokeAgent(seed, async (rec) => { ... })`, or `rec.withActiveContext(fn)`. Nesting and the `with*` helpers need an OpenTelemetry context manager; `NodeSDK` and `NodeTracerProvider.register()` install one.

## Configure content capture

**Prompts, completions and tool payloads are not recorded by default.** The default mode, `metadata_only`, keeps the model, token usage, timing and error type, but no content. To change it, give each instrumentation a `Client` with another mode, in the preload file:

```js
import { Client } from '@snowflake/observe-otel-genai';

// After the OpenTelemetry SDK has started.
const client = new Client({ contentCaptureMode: 'no_tool_content' });
registerInstrumentations({ instrumentations: [new VercelAiSdkInstrumentation({ client })] });
```

Create the `Client` after the OpenTelemetry SDK starts (`sdk.start()`), and register the instrumentations after it: a `Client` created before records spans but no metrics.

| Mode | What is recorded |
|---|---|
| `metadata_only` (default) | no content |
| `no_tool_content` | prompts and completions, but no tool arguments, results or error text |
| `full` | all content, including tool arguments and results |
| `allow_list` | no content, and only the attributes on a fixed, reviewed list; see [content-retention.md](docs/content-retention.md) |

Each content attribute is capped at 1,048,576 characters. To change the cap, set `contentCapture: { maxContentLength: <characters> }` on the `Client`; `0` turns it off.

Content often holds personal data. To set the mode for a single call, or to redact fields before export, see [Content capture](docs/integrations.md#content-capture).

## Documentation

- [docs/integrations.md](docs/integrations.md): setting up each framework, and what each one records.
- [docs/semconv-mapping.md](docs/semconv-mapping.md): every span attribute, metric and span kind.
- [docs/content-retention.md](docs/content-retention.md): the `allow_list` mode, which keeps only a fixed set of reviewed attributes.
- [docs/exporting.md](docs/exporting.md): exporter setup, smoke test, redacting content, resource detectors.
- [docs/blueprint.md](docs/blueprint.md): design goals and decisions.
- [examples/](examples/README.md): runnable examples.
- [CHANGELOG.md](CHANGELOG.md): changes in each release.
- [CONTRIBUTING.md](CONTRIBUTING.md): development setup and tests.

## Status

Pre-1.0. APIs may change; check [CHANGELOG.md](CHANGELOG.md) before upgrading.

## License

Copyright (c) Snowflake Inc. All rights reserved.

Licensed under the [Apache 2.0 license](LICENSE).
