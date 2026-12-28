# Framework integrations

`@snowflake/observe-otel-genai` ships adapters for the common TypeScript LLM SDKs and agent frameworks. Each adapter has its own subpath export, so you only load what you import.

| Framework | Subpath | Peer dependency |
|---|---|---|
| Vercel AI SDK | `@snowflake/observe-otel-genai/vercel-ai-sdk`, `@snowflake/observe-otel-genai/vercel-ai-sdk/instrumentation` | `ai` ^7.0.0 |
| OpenAI SDK | `@snowflake/observe-otel-genai/openai`, `@snowflake/observe-otel-genai/openai/instrumentation` | `openai` ^4, ^5, ^6 or ^7 |
| OpenAI Agents SDK | `@snowflake/observe-otel-genai/openai-agents/instrumentation` (processor only: `@snowflake/observe-otel-genai/openai-agents`) | `@openai/agents` >=0.14.0 <1 |
| Anthropic SDK | `@snowflake/observe-otel-genai/anthropic` | `@anthropic-ai/sdk` >=0.30.0 <1 |
| LangChain.js / LangGraph | `@snowflake/observe-otel-genai/langchain`, `@snowflake/observe-otel-genai/langchain/instrumentation` | `@langchain/core` ^0.3 or ^1 |
| Claude Agent SDK | `@snowflake/observe-otel-genai/claude-agent-sdk/instrumentation`, `@snowflake/observe-otel-genai/claude-agent-sdk` | none declared; supports `@anthropic-ai/claude-agent-sdk` >=0.3.142 <0.4.0 |

All peer dependencies are optional, so installing the core does not pull them in. The `/instrumentation` subpaths also need `@opentelemetry/instrumentation`.

## Capability matrix

Messages and tool definitions appear only once [content capture](#content-capture) is on.

| Capability | Vercel AI SDK | OpenAI | OpenAI Agents | Anthropic | LangChain | Claude Agent SDK |
|---|---|---|---|---|---|---|
| Input and output messages | yes, except `wrapGenerateObject` | yes | yes | yes | yes | yes, rebuilt from the message stream |
| Tool definitions (`gen_ai.tool.definitions`) | telemetry integration only | yes | OpenAI model paths, from `OpenAIInstrumentation` | — | yes | names only, main thread |
| Request parameters (`temperature`, `top_p`, …) | yes | yes | OpenAI model paths, from `OpenAIInstrumentation` | yes | — | partial: system prompt, effort, thinking |
| `execute_tool` spans | telemetry integration only | no, tool calls stay in the messages | yes | no, tool calls stay in the messages | yes | yes |
| Time to first token on streams | `streamText`, `streamObject` and `wrapStreamText` | yes | yes | yes | yes | with `includePartialMessages` |
| Per-call `attributes` and `metricAttributes` | `deriveOptions` or wrapper options | `withMetadata` or instrumentation config | `deriveOptions` in the instrumentation config | `withMetadata` | handler options | `wrapQuery` options or instrumentation config |
| `invoke_agent` spans | telemetry integration | — | yes | — | top-level chains, agent graphs, named nested graphs | yes |
| Nested `invoke_agent` for subagents | a call made inside a tool | — | agents used as tools | — | named LangGraph graphs | yes |
| OpenTelemetry instrumentation class | yes | yes | yes | — | yes | yes |

For identity (agent name, conversation id, user id), see [Identity](#identity).

## Content capture

Content capture is off by default. The `Client` default mode is `metadata_only`: adapters record model, usage, timing and errors, but no prompts, completions or tool payloads.

The mode comes from the first of these that is set:

1. The integration's `contentCapture` option: per call through `withMetadata` (OpenAI, Anthropic), on the handler (LangChain), in `wrapQuery` options (Claude Agent SDK), or in an instrumentation's config.
2. A `withContentCaptureMode(mode, fn)` scope around the call.
3. The `Client`'s `contentCaptureMode`.

The scope in effect when a span starts sets its mode. A span started inside `withContentCaptureMode('full', ...)` keeps its content even if it ends after the scope exits; a span started before the scope is not affected.

The Vercel AI SDK adapter ignores a `contentCapture` option, so use a scope or the `Client` there.

| Mode | What is recorded |
|---|---|
| `metadata_only` (default) | no content on any span |
| `no_tool_content` | prompts and completions; no tool arguments, results or error text, no retrieval query, documents or error text |
| `full` | all content, including tool arguments and results and retrieval content |
| `allow_list` | no content, and only attributes on a fixed list; see [content-retention.md](content-retention.md) |

Content lands in `gen_ai.input.messages`, `gen_ai.output.messages` and `gen_ai.system_instructions` (see [semconv-mapping.md](semconv-mapping.md#content-capture)). To redact single fields, register a redacting `SpanProcessor`; see [exporting.md](exporting.md#redacting-content).

## Identity

Spans carry an agent name and version, a conversation id and a user id; chat and
tool spans also carry a conversation title. Each takes the first value set by:

1. **The span's own value**: what the framework says about this call (a LangChain
   `runName`, an OpenAI Agents `Agent.name`), or what you pass for this one call
   (`withMetadata`, the Vercel wrapper options, `wrapQuery`, `deriveOptions`, or the
   start call in manual instrumentation).
2. **The enclosing scope**: `withAgent(name, version?)`, `withConversationId`,
   `withConversationTitle`, `withUserId` or `withContext` around the call, or the
   span the call runs under (inside `client.invokeAgent(seed, fn)`,
   `client.invokeWorkflow(seed, fn)` or a recorder's
   `withActiveContext(fn)`). The innermost scope that sets a value wins.
3. **The `Client` config**: `agentName`, `agentVersion`, `userId`.
4. **The integration's own name**, for an agent span's name only (see below).

Empty strings count as unset, at every level.

The agent name and version travel together:

- The version comes from the first level that gives the span's agent name together
  with a version. With `new Client({ agentName: 'shop-bot', agentVersion: '2' })`, a
  span named `shop-bot` gets version `2`; a span named `checkout` by a scope gets no
  version.
- A scope that names an agent replaces the outer scope's version, even when it gives
  none. So `withAgent('inner', fn)` inside `withAgent('outer', '1', fn)` has no
  version.

A span passes down to the spans started under it only its own and inherited values,
never the `Client` config; those spans fall back to the `Client` on their own. So a
sub-agent named `helper` under agent `checkout` version `1` has no version, and
neither do the spans under it. `create_agent` spans take their user id like any
other span and everything else only from what you pass to `createAgent`. They pass
down only their user id: spans started inside `createAgent(seed, fn)`, or inside its
recorder's `withActiveContext(fn)`, get that user id but keep the enclosing agent's
name. `invoke_workflow` spans have no agent name. They pass down their conversation
id and user id, so spans inside `invokeWorkflow(seed, fn)` keep the enclosing
agent's name.

Scopes live in the OpenTelemetry context, next to the active span, so code that saves
and restores a context restores both. Like span nesting, they need a registered
context manager (`NodeSDK` and `NodeTracerProvider.register()` install one);
without it, scopes do nothing.

An agent span that the first three levels leave unnamed takes its integration's
name: `langchain` for a LangChain agent, `ai-sdk` for a Vercel AI SDK call, and
`claude-agent-sdk` for the Claude Agent SDK main agent (subagents always have their
own name). The spans under it take the name too, but another agent under it does
not: an unnamed Claude Agent SDK run inside a Vercel AI SDK tool is still named
`claude-agent-sdk`, not `ai-sdk`. A real name, from the framework, a scope or the
`Client`, passes to agents inside it. With the `Client` directly,
pass `invokeAgent({ fallbackAgentName })`. Workflow spans never get a default.

Instrumentations take no identity options; use a scope or the `Client`.

The table shows where each integration reads the span's own value. A `withX(...)`
scope and the `Client` work everywhere, and are the only way to set a field marked
"–". The exceptions are `invoke_workflow` spans, which have no agent name. The OpenAI
Agents one also has no conversation title, and takes its conversation id only from
the run's `conversationId` or `groupId`. Its user id comes from the scope the trace opens in: for
`withTrace(...)`, the scope around that call, not one inside it.

| Integration | Agent name | Agent version | Conversation id | Conversation title | User id |
|---|---|---|---|---|---|
| LangChain / LangGraph | `runName`, `createAgent({ name })`, a compiled graph's name (not on a workflow, see [LangChain](#langchainjs--langgraph)) | – | `thread_id` | – | `metadata.user_id` |
| OpenAI Agents | `Agent.name` | – | `conversationId` passed to `run()`, else `groupId` | – | – |
| Vercel AI SDK telemetry | `deriveOptions` (by default `functionId`, then `runtimeContext.agent`) | `deriveOptions` | `deriveOptions` (by default `runtimeContext.conversationId`) | `deriveOptions` | `deriveOptions` (by default `runtimeContext.userId`) |
| Vercel AI SDK wrappers | wrapper options | wrapper options | wrapper options | wrapper options | wrapper options |
| Claude Agent SDK | `wrapQuery` options; subagents: `subagent_type` | `wrapQuery` options | `wrapQuery` options; the CLI session id as a last fallback | `wrapQuery` options | `wrapQuery` options |
| OpenAI | `withMetadata` | `withMetadata` | `withMetadata`, then the Responses request's `conversation` | `withMetadata` | `withMetadata` |
| Anthropic | `withMetadata` | `withMetadata` | `withMetadata` | `withMetadata` | `withMetadata` |

## Vercel AI SDK

Two ways in: the telemetry integration, registered once for the whole process (directly, or through `VercelAiSdkInstrumentation`), or wrappers around single calls. Use one or the other for a given call; both on the same call trace it twice.

### Telemetry integration (recommended)

`genaiTelemetryIntegration(client, options?)` is an AI SDK v7 telemetry integration. Register it once and every `generateText`, `streamText`, `generateObject`, `ToolLoopAgent`, `embed` and `embedMany` call in the process is traced:

```ts
import { openai } from '@ai-sdk/openai';
import { generateText, registerTelemetry } from 'ai';
import { Client } from '@snowflake/observe-otel-genai';
import { genaiTelemetryIntegration } from '@snowflake/observe-otel-genai/vercel-ai-sdk';

const client = new Client();
registerTelemetry(genaiTelemetryIntegration(client));

await generateText({
  model: openai('gpt-4o'),
  prompt: 'What is OpenTelemetry?',
  runtimeContext: { conversationId: 'conv-1', userId: 'user-1' },
  telemetry: {
    functionId: 'support-bot',
    includeRuntimeContext: { conversationId: true, userId: true },
  },
});
```

Options:

- `deriveOptions(event)`: returns the identity, `attributes` and `metricAttributes` for one call, from its `functionId` and `runtimeContext`. The default reads `functionId` (or `runtimeContext.agent`) as the agent name, and `runtimeContext.conversationId` and `runtimeContext.userId`. The AI SDK passes on only the `runtimeContext` fields you list in `telemetry.includeRuntimeContext`. The call's `invoke_agent`, `chat`, `execute_tool` and `embeddings` spans each get the `attributes`, and their metrics the `metricAttributes` (see [Caller attributes](semconv-mapping.md#caller-attributes)).
- `emitOperationSpan` (`boolean | (event) => boolean`, default `true`): whether each call gets an `invoke_agent` span above its steps. Pass a function to keep it for real agents and drop it for one-shot calls. Without it, `execute_tool` spans sit under the `chat` span that asked for them.

The integration sees every AI SDK v7 call, except one that sets its own `telemetry.integrations` (which replace the registered ones) or `telemetry.isEnabled: false`. Calls through AI SDK v6 or older are not traced.

The same integration also comes as an OpenTelemetry instrumentation, for setups that list their instrumentations in one place:

```ts
import { registerInstrumentations } from '@opentelemetry/instrumentation';
import { VercelAiSdkInstrumentation } from '@snowflake/observe-otel-genai/vercel-ai-sdk/instrumentation';

registerInstrumentations({ instrumentations: [new VercelAiSdkInstrumentation()] });
```

- It takes the same options, plus an optional `client`. The options are read when it is enabled. Without a `client`, one is built from the tracer and meter providers the instrumentation is given, on the first AI SDK call, and its spans carry the scope name `@snowflake/observe-otel-genai/vercel-ai-sdk/instrumentation`. Providers set after that first call are not picked up.
- Nothing is patched, so it works the same under CommonJS and ESM, with no loader hook and no `manuallyInstrument` step, whenever `ai` is loaded.
- `disable()` stops tracing; `await instrumentation.shutdown()` also shuts down a `Client` it built.
- Use it instead of `registerTelemetry(genaiTelemetryIntegration(...))`, not with it: both together trace every call twice.

What gets recorded:

- One `invoke_agent` span per call, one `chat` span per step (`generate_content` for `generateObject`), and one `execute_tool` span per tool call.
- One `embeddings` span per embedding model call of `embed` and `embedMany`, which splits large inputs into several calls. A call the AI SDK retries leaves no failed span; a failed call gets one. When one call of an `embedMany` fails, the AI SDK gives up on the others, so those still running are recorded as failed too.
- `chat` and `execute_tool` spans sit side by side under `invoke_agent`. A `chat` span ends when the model replies, so its duration does not include the step's tools.
- `gen_ai.output.messages` holds what the model returned: a `chat` span's is its step's text, reasoning and tool calls, and the `invoke_agent` span's is the final step's. The AI SDK runs the app's tools inside a step, after its model call; their results go on the `execute_tool` span and in the next `chat` span's input messages, not in any output. Results of tools the provider runs itself, such as web search, are part of the model's reply and stay in its message.
- Each `chat` and `generate_content` span carries the request parameters its model call used (`temperature`, `maxOutputTokens` and the like), including any `prepareStep` set for that step. `gen_ai.request.reasoning.level` is the effort in the model provider's `providerOptions` entry (`reasoningEffort`, Anthropic's `effort`, or Google's `thinkingConfig.thinkingLevel`). The provider-neutral `reasoning` setting is not recorded: the AI SDK may round it to a level the model supports or turn it into a token budget, so it is not the value sent to the provider. `chat` spans also carry the tool definitions sent to the model. Both carry usage, including cache-read, cache-write and reasoning tokens. Spans of `streamText` and `streamObject` carry time to first token.
- Concurrent calls stay in separate trees.
- Work inside a tool, such as HTTP calls or a nested `generateText`, nests under that tool's `execute_tool` span. A nested `generateText` gets its own `invoke_agent` span there.
- Work a step starts outside a tool, such as a nested `generateText` in `repairToolCall` or in `generateText`'s `prepareStep`, nests under the call's `invoke_agent` span. `streamText` runs `prepareStep` before its step starts, so a call there nests under whatever was active when `streamText` was called. This needs an `AsyncLocalStorage` context manager, which `NodeSDK` and `NodeTracerProvider.register()` install. Registering `GenaiContextManager` from `@snowflake/observe-otel-genai/context-manager` instead (`new NodeSDK({ contextManager: new GenaiContextManager() })`) keeps it working without reading the default manager's private field.
- A failed call marks the `invoke_agent` span as an error, whether the model call failed or something around it, such as `prepareStep`. A model call that fails and then succeeds on retry is not an error.
- The AI SDK's `telemetry.recordInputs: false` and `recordOutputs: false` drop inputs and outputs, whatever the content capture mode.

Limits: the integration does not trace `rerank`, since the GenAI conventions have no rerank span.

### Wrappers

`wrapGenerateText`, `wrapStreamText`, `wrapGenerateObject`, `wrapEmbed` and `wrapEmbedMany` each trace one call. The third argument takes identity, `attributes` and `metricAttributes`:

```ts
import { openai } from '@ai-sdk/openai';
import { Client } from '@snowflake/observe-otel-genai';
import { wrapGenerateText, wrapStreamText } from '@snowflake/observe-otel-genai/vercel-ai-sdk';

const client = new Client();

const result = await wrapGenerateText(
  client,
  { model: openai('gpt-4o'), prompt: 'What is OpenTelemetry?' },
  { agentName: 'demo', conversationId: 'conv-1' },
);
console.log(result.text);

const stream = wrapStreamText(client, { model: openai('gpt-4o'), prompt: 'Stream me.' });
for await (const chunk of stream.textStream) {
  process.stdout.write(chunk);
}
```

Each wrapper emits one `chat`, `generate_content` or `embeddings` span with the model, request parameters, usage, finish reason and response id. `wrapStreamText` also records time to first token.

`wrapGenerateText` and `wrapStreamText` also record the system prompt (`instructions` or `system`, one part per system message), the input messages (`prompt` or `messages`, system messages included when `allowSystemInMessages` lets them in) and the final reply, and follow the AI SDK's `telemetry.recordInputs` / `recordOutputs`. The final reply is the last step's model output, so a call that stops on a tool step records the tool call, not the tool's result.

Limits: `wrapGenerateObject` records no messages, and wrappers emit no `invoke_agent` or `execute_tool` spans.

## OpenAI SDK

### Setup

Wrap a client and use it as usual:

```ts
import OpenAI from 'openai';
import { Client } from '@snowflake/observe-otel-genai';
import { wrapOpenAI, withMetadata } from '@snowflake/observe-otel-genai/openai';

const client = new Client();
const openai = wrapOpenAI(client, new OpenAI());

await openai.chat.completions.create({
  model: 'gpt-4o',
  messages: [{ role: 'user', content: 'hi' }],
});

// Per-call options ride on the params object, and on copies of it, and are not sent to the provider.
await openai.chat.completions.create(
  withMetadata(
    { model: 'gpt-4o', messages: [{ role: 'user', content: 'hi' }] },
    { agentName: 'planner', conversationId: 'conv-1', turnIndex: 0, turnRole: 'assistant' },
  ),
);
```

`wrapOpenAI` traces `chat.completions.create`, `responses.create` and `embeddings.create`. Other methods pass through untouched.

Per-method helpers are available too. Pass them a plain client: a wrapped or auto-instrumented one traces each request twice. `instrumentedChatCompletion` does not accept `stream: true`; use `wrapOpenAI` for streams.

```ts
import { instrumentedChatCompletion, instrumentedEmbedding } from '@snowflake/observe-otel-genai/openai';

const result = await instrumentedChatCompletion(client, new OpenAI(), { /* params */ });
```

### Auto-instrumentation

`OpenAIInstrumentation` traces every OpenAI client in the process, with no wrapping:

```ts
import { registerInstrumentations } from '@opentelemetry/instrumentation';
import { OpenAIInstrumentation } from '@snowflake/observe-otel-genai/openai/instrumentation';

registerInstrumentations({
  instrumentations: [new OpenAIInstrumentation()],
});
```

- The config takes `client`, `contentCapture`, `attributes`, `metricAttributes`, `turnIndex`, `turnRole` and `parentGenerationIds`. These are process-wide defaults; `withMetadata` overrides them per call, except that its `attributes` and `metricAttributes` are merged over the config's key by key. Without a `client`, one is built from the registered providers.
- It covers the same three methods as `wrapOpenAI`. Leaving `wrapOpenAI` in place is fine: it passes the call through to the patched method, metadata included, so each request still produces one span.
- CommonJS needs no extra setup. Under ESM, use the OpenTelemetry loader hook (`node --import` a preload that calls `register('@opentelemetry/instrumentation/hook.mjs', ...)`), or hand the module over once at startup:

  ```ts
  import * as OpenAIModule from 'openai';
  instrumentation.manuallyInstrument(OpenAIModule);
  ```

- `await instrumentation.shutdown()` removes the patch and shuts down a `Client` the instrumentation created. `disable()` only removes the patch.

### When another library instruments `openai` too

`@opentelemetry/instrumentation-openai` patches the same methods, and `@opentelemetry/auto-instrumentations-node` turns it on by default. Whichever patches first wins; the other one steps aside and logs a warning, so you get one span per call. When the other library wins, its spans lack this library's Responses mapping and the conversation id and agent name that the OpenAI Agents integration passes to model calls. Turn one of them off:

```ts
// keep this library's spans: turn the other one off
getNodeAutoInstrumentations({
  '@opentelemetry/instrumentation-openai': { enabled: false },
});
```

```bash
# or by environment. The value is the package name without
# the "@opentelemetry/instrumentation-" prefix.
OTEL_NODE_DISABLED_INSTRUMENTATIONS=openai
```

`OTEL_NODE_DISABLED_INSTRUMENTATIONS` matches nothing if you pass the full package name. The environment variable is the only option when you preload `@opentelemetry/auto-instrumentations-node/register`.

If both stay on, the split can depend on versions: the other library may take your app's own `openai` v6 calls while this one takes the v7 copy that the Agents SDK uses. Turning one off avoids that.

### What gets recorded

- One `chat` span per `chat.completions.create` or `responses.create` call, and one `embeddings` span per `embeddings.create` call.
- Request parameters, including `reasoning_effort` (Chat Completions) or `reasoning.effort` (Responses) as `gen_ai.request.reasoning.level`, tool definitions, `server.address` (from the client's `baseURL`), usage including cache-read, cache-write and reasoning tokens, finish reason, response id and model.
- On `responses.create`, `instructions` becomes `gen_ai.system_instructions`, and the request's `conversation` becomes the conversation id unless `withMetadata` sets one.
- With `stream: true`, the stream is returned unchanged. Time to first token comes from the first chunk (Chat Completions) or the first `*.delta` event (Responses). Final usage on Chat Completions streams needs `stream_options: { include_usage: true }`; without it the span has no token counts.
- Breaking out of a stream early ends the span without an error, with the output read so far. If the final usage had not arrived yet, the span has no token counts and is marked `genai.usage.is_partial`. A stream nobody reads within 10 minutes is ended as a failed call.

## OpenAI Agents SDK

### Setup

```ts
import { registerInstrumentations } from '@opentelemetry/instrumentation';
import { OpenAIAgentsInstrumentation } from '@snowflake/observe-otel-genai/openai-agents/instrumentation';
import { OpenAIInstrumentation } from '@snowflake/observe-otel-genai/openai/instrumentation';

registerInstrumentations({
  instrumentations: [new OpenAIAgentsInstrumentation(), new OpenAIInstrumentation()],
});
```

Register both. On the default OpenAI model paths the `chat` spans come from `OpenAIInstrumentation`; without it, runs show `invoke_agent` and `execute_tool` with no model call beneath them.

The config takes `client`, `contentCapture`, `deriveOptions` (see [Caller attributes](#caller-attributes-for-a-run)) and `maxTracesInFlight` (default 1000; past it, the least recently active trace is ended with the data it has).

CommonJS needs no extra setup. Under ESM, use the OpenTelemetry loader hook, or hand the module namespaces over at startup:

```ts
import * as Agents from '@openai/agents';
import * as AiSdk from '@openai/agents-extensions/ai-sdk';
instrumentation.manuallyInstrument(Agents, AiSdk);
```

Without the loader hook, spans created inside tool functions do not nest under `execute_tool`, and a `withTrace` block that throws stays open until the trace cap or shutdown ends it.

The SDK turns tracing off when `NODE_ENV === 'test'`. Turn it back on before each test, since the switch is process-wide:

```ts
import { setTracingDisabled } from '@openai/agents';

beforeEach(() => setTracingDisabled(false));
```

### What gets a span

| SDK span type | OTel span |
|---|---|
| trace | `invoke_workflow <workflow name>` (see below) |
| `agent` | `invoke_agent <name>` |
| `function` | `execute_tool <name>` |
| `generation` on the AI SDK path (`aisdk(model)`) | `chat <model>` |
| `generation` / `response` on the OpenAI paths | none; `OpenAIInstrumentation` emits the `chat` span |
| `task`, `turn` | none; their errors are recorded on the enclosing span |
| `handoff` | none; the next `invoke_agent` span is the handoff |
| `guardrail`, `custom`, `mcp_tools`, `speech`, `transcription`, `speech_group` | none |

- Model calls and tool calls run inside the OpenTelemetry context of their agent or tool span, so spans from other instrumentations (a `chat` span, a database call inside a tool) nest under them.
- On the AI SDK path the `chat` span is recorded when the model call ends, so spans the provider client creates during the call sit beside it under `invoke_agent`.
- Tools served by an MCP server get `gen_ai.tool.type = mcp`; other tools get `function`.
- Metrics: `gen_ai.invoke_workflow.duration` for the workflow span, `gen_ai.client.operation.duration` for agent spans and AI SDK `chat` spans, `gen_ai.client.tool_execution.duration` for tool spans, and `gen_ai.client.token.usage` from `chat` spans only, so totals are not counted twice. On the AI SDK path, time to first token is measured from the first text, reasoning or tool-argument delta.

### The workflow span

Every run gets one `invoke_workflow <workflow name>` span, even a run with a single agent. Each agent gets its own `invoke_agent <name>` span beneath it, so a run that hands off between agents shows them side by side under one workflow.

- The workflow name is the trace's name: `workflowName` on the `Runner` or `RunConfig`, or the name given to `withTrace`. A run given no name is named after the agent passed to `run()`.
- The conversation id is the `conversationId` passed to `run()` (or kept in a resumed run's state), else the trace's `groupId`.
- `Trace.metadata` is recorded as `genai.metadata.<key>`, unless `deriveOptions` is set (see below). This mapping is deprecated.

Set the name, the group id and the metadata on the `Runner`, since the options passed to `run()` do not carry them:

```ts
const runner = new Runner({
  workflowName: 'triage-workflow',   // span name and gen_ai.workflow.name
  groupId: 'chat-thread-1',          // gen_ai.conversation.id, unless run() gets a conversationId
  traceMetadata: { tenant: 'acme' }, // read by deriveOptions, below
});
```

### Caller attributes for a run

`deriveOptions(trace)` is called once per trace and returns the run's `attributes` and `metricAttributes` (see [Caller attributes](semconv-mapping.md#caller-attributes)). It gets the SDK's `Trace`, so it can read `trace.metadata`, `trace.name` and `trace.groupId`:

```ts
new OpenAIAgentsInstrumentation({
  deriveOptions: (trace) => ({
    attributes: { 'acme.tenant.id': String(trace.metadata?.tenant) },
    metricAttributes: { 'acme.tier': String(trace.metadata?.tier) },
  }),
});
```

- The `attributes` go on the run's `invoke_workflow`, `invoke_agent`, `execute_tool` and AI SDK `chat` spans, and the `metricAttributes` on their metrics.
- The run's model calls on the OpenAI paths get them too, so the `chat` spans and token usage that `OpenAIInstrumentation` records for the run carry them. They sit between that instrumentation's config and the call's own `withMetadata`.
- Code inside a tool does not get them: an OpenAI call a tool makes is not one of the run's model calls.
- When `deriveOptions` is set, `Trace.metadata` is no longer written as `genai.metadata.<key>`. If it throws, the run is traced without caller attributes and a warning is logged.

Resumed runs:

- A run resumed after a tool approval gets its own workflow span, with the same name and conversation id as the first part.
- A run resumed from `result.state` in the same process gets no trace start or end from the SDK, so its workflow span closes when the resumed run's `task` span ends. A run resumed from `RunState.fromString` is traced normally.
- With `tracing: { includeTaskAndTurnSpans: false }` the SDK sends no `task` or `turn` spans: a turn's error is not copied to its agent span, and a resumed run's workflow span stays open until the trace cap or shutdown ends it, and its workflow duration is measured up to then.

The workflow attributes are listed in [semconv-mapping.md](semconv-mapping.md#openai-agents-workflow).

### Agent input and output

When content capture is on, `invoke_agent` spans carry the input of the agent's first model call and the output of its last. On the Responses path, the request's `instructions` also go to `gen_ai.system_instructions` on the `invoke_agent` span. The Chat Completions and AI SDK paths send the instructions as a system message in the request, where they can't be told apart from other system messages, so they stay in `gen_ai.input.messages`, on the AI SDK `chat` span too.

With the SDK's `traceIncludeSensitiveData: false`, AI SDK `chat` spans carry no messages or token counts, and agent spans on the AI SDK and Chat Completions paths carry no messages, whatever the content capture mode. The default Responses path still reports its input and output, so agent spans there keep their messages.

### Identity

The run's conversation id and the current agent's name are passed down to model calls, so the `chat` span from `OpenAIInstrumentation` carries the same `gen_ai.conversation.id` and the right `gen_ai.agent.name`. They are the run's own values, so they win over a `withConversationId(...)` or `withAgent(...)` scope around the run.

### Errors

- A run that rejects, streamed or not, closes the traces it opened with the error on the workflow span. A `withTrace(...)` block that throws is closed the same way.
- A failure the run recovers from fails nothing above it: a model call the SDK retries, or an agent used as a tool whose failure the outer agent handles.
- `error.type` is the error's class name when it looks like one (`BoomError`, `InputGuardrailTripwireTriggered`); otherwise the span's own category, such as `tool_execution_error`, or `_OTHER` on the workflow span.
- Guardrails get no span of their own; a tripwire shows up as the `error.type` above.

### Limits

- No `create_agent` span: the SDK reports nothing when an `Agent` is constructed.
- No `gen_ai.tool.call.id` on tool spans: the SDK's tool span carries no call id.
- No `gen_ai.tool.definitions` on AI SDK path `chat` spans: the SDK reports tool names only.
- On the AI SDK path the SDK does not report why the model stopped, so `chat` spans report `tool_call` when the model asked for a tool and `stop` otherwise.

### Where agent traces go

The SDK's own export to the OpenAI Traces dashboard keeps running next to this integration. To stop it, replace the SDK's processor list; this integration's processor stays registered through any replacement:

```ts
import { setTraceProcessors } from '@openai/agents';

setTraceProcessors([]);
```

### Custom `Model` classes

Automatic patching reaches the SDK's own model classes only. Wrap a hand-written model so spans it creates nest under the agent:

```ts
import { instrumentModel } from '@snowflake/observe-otel-genai/openai-agents/instrumentation';
import { getCurrentSpan } from '@openai/agents';

const model = instrumentModel(new MyModel(), instrumentation.processor, getCurrentSpan);
```

### Supported versions

`@openai/agents` >=0.14.0 <1. CI tests 0.14, 0.16 and the latest release. The floor is 0.14 because error routing relies on its `task` and `turn` spans.

### Shutdown and disable

- `await instrumentation.shutdown()` ends every open span, flushes, and shuts down a `Client` the instrumentation created. A `client` you passed in is left to you.
- `disable()` ends open spans and stops tracing until `enable()`. The processor stays in the SDK's list, since the SDK cannot remove one.
- The SDK also shuts processors down on process signals and whenever its processor list is replaced. This integration only flushes then, so tracing carries on if the process does.

### The processor on its own

`@snowflake/observe-otel-genai/openai-agents` exports `GenAIOtelTracingProcessor` for custom setups:

```ts
import { addTraceProcessor, getCurrentTrace } from '@openai/agents';
import { GenAIOtelTracingProcessor } from '@snowflake/observe-otel-genai/openai-agents';

const processor = new GenAIOtelTracingProcessor({ getCurrentTrace });
addTraceProcessor(processor);
// On shutdown: `stop()` ends open spans; `shutdown()` only flushes.
await processor.stop();
```

Without the instrumentation:

- spans from other instrumentations, such as OpenAI `chat` spans, do not nest under agent spans;
- a run that rejects leaves its workflow span open until the trace cap or `stop()` ends it;
- the processor can be dropped when the SDK's processor list is replaced.

## Anthropic SDK

### Setup

```ts
import Anthropic from '@anthropic-ai/sdk';
import { Client } from '@snowflake/observe-otel-genai';
import { wrapAnthropic, withMetadata } from '@snowflake/observe-otel-genai/anthropic';

const client = new Client();
const anthropic = wrapAnthropic(client, new Anthropic());

await anthropic.messages.create({
  model: 'claude-3-5-sonnet-20241022',
  max_tokens: 256,
  messages: [{ role: 'user', content: 'hi' }],
});

// With per-call options:
await anthropic.messages.create(
  withMetadata(
    {
      model: 'claude-3-5-sonnet-20241022',
      max_tokens: 256,
      messages: [{ role: 'user', content: 'hi' }],
    },
    { agentName: 'responder', conversationId: 'conv-1' },
  ),
);
```

`instrumentedMessageCreate(client, anthropic, params, options?)` traces a single call on a plain client.

### What gets recorded

- One `chat` span per `messages.create` call, with `max_tokens`, `temperature`, `top_p` and `stop_sequences`, and `output_config.effort` as `gen_ai.request.reasoning.level`.
- `system` becomes `gen_ai.system_instructions`, one part per text block; text, thinking, tool-use and tool-result blocks become input and output messages.
- Usage, including `cache_read_input_tokens` and `cache_creation_input_tokens` as the cache-read and cache-write counts, and `output_tokens_details.thinking_tokens` as the reasoning count. `gen_ai.usage.input_tokens` is Anthropic's `input_tokens`, which leaves cached tokens out.
- With `stream: true`, time to first token is taken at the first content block, and the final stop reason and output tokens from `message_delta`.
- Breaking out of a stream before `message_delta` ends the span without an error, with the output read so far. The output token count is left out and the span is marked `genai.usage.is_partial`.

### Limits

- Only `messages.create` is traced; `messages.stream()` is not. Use `messages.create({ stream: true })`.
- The wrapped `messages.create` returns a plain promise, so `.withResponse()` and `.asResponse()` are not available on it.
- There is no auto-instrumentation class.

## LangChain.js / LangGraph

### Setup

Pass `GenAIOtelCallbackHandler` as a callback:

```ts
import { ChatOpenAI } from '@langchain/openai';
import { ChatPromptTemplate } from '@langchain/core/prompts';
import { Client } from '@snowflake/observe-otel-genai';
import { GenAIOtelCallbackHandler } from '@snowflake/observe-otel-genai/langchain';

const client = new Client();
const handler = new GenAIOtelCallbackHandler({ client });

const llm = new ChatOpenAI({ model: 'gpt-4o' });
const prompt = ChatPromptTemplate.fromTemplate('Answer: {q}');
const chain = prompt.pipe(llm).withConfig({ runName: 'support-bot' });

await chain.invoke(
  { q: 'what is otel?' },
  { callbacks: [handler], metadata: { thread_id: 'conv-1', user_id: 'user-1' } },
);
```

LangGraph uses the same callback system, so the same handler works there:

```ts
await graph.invoke(input, {
  callbacks: [handler],
  configurable: { thread_id: 'session-42' },
});
```

Handler options:

- `captureChains` (default `true`): set `false` to skip `invoke_agent` and `invoke_workflow` spans and record only model, tool and retriever spans.
- `contentCapture`, `attributes`, `metricAttributes`, `turnIndex`, `turnRole`. The `attributes` go on every span the handler records and the `metricAttributes` on every metric.

When one handler is reused across many requests, call `await handler.dispose()` on shutdown. It ends runs whose end or error callback never fired, such as abandoned streams.

### Auto-instrumentation

`LangChainInstrumentation` adds the handler to every chain, model and tool run, including runs invoked with no callbacks. Passing the handler by hand as well does not trace twice.

```ts
import { registerInstrumentations } from '@opentelemetry/instrumentation';
import { LangChainInstrumentation } from '@snowflake/observe-otel-genai/langchain/instrumentation';

registerInstrumentations({
  instrumentations: [new LangChainInstrumentation()],
});
```

- The config takes every handler option plus an optional `client`. Without a `client`, one is built from the registered providers, so start the OpenTelemetry SDK first (for example `NodeSDK`).
- **CommonJS**: patched automatically. Call `registerInstrumentations(...)` before the first `require('@langchain/core')` or `require('@langchain/langgraph')`.
- **ESM**: call `manuallyInstrument(...)` once with the modules below, before importing `@langchain/core`. Do the same for bundlers that inline `@langchain/core` (Next.js, some Webpack or esbuild setups) and non-Node runtimes. Do not enable the OpenTelemetry ESM loader hook for `@langchain/core`: it breaks the library's LangSmith interop.

  ```ts
  import { LangChainInstrumentation } from '@snowflake/observe-otel-genai/langchain/instrumentation';
  import * as CallbackManagerModule from '@langchain/core/callbacks/manager';
  import * as PregelModule from '@langchain/langgraph/pregel';

  const instrumentation = new LangChainInstrumentation();
  // Pass PregelModule only when you use LangGraph.
  instrumentation.manuallyInstrument(CallbackManagerModule, PregelModule);
  ```

- With LangGraph, the instrumentation also looks at each graph itself when it starts a run, to tell a `createAgent` graph from one that only inherited its run metadata, such as a graph run started inside a `createAgent` tool with its own `callbacks`. `langchain` 1.4.4 and later mark a `createAgent` graph in its config; for earlier versions, any graph with a `model_request` node counts. Without the patch (no instrumentation, `PregelModule` not passed under ESM, or `@langchain/langgraph` older than 1.0), the handler goes by the run metadata alone, and `langchain` before 1.3 puts nothing there, so its `createAgent` graphs are recorded as workflows.
- Supported `@langchain/core` versions: >=0.3.0 <2 (0.3.x and 1.x). The LangGraph patch covers `@langchain/langgraph` >=1.0.0 <2.
- `await instrumentation.shutdown()` ends open runs and shuts down a `Client` the instrumentation created. `disable()` removes the patch and ends open runs, but does not flush that client; prefer `shutdown()`, or rely on your `TracerProvider` shutdown.

### What gets recorded

All spans from one invocation form one trace:

| LangChain run | Span |
|---|---|
| top-level graph that is an agent: built with `createAgent`, or with "agent" in its name | `invoke_agent [<name>]` |
| any other top-level graph, such as a `StateGraph` that chains steps, or a `createReactAgent` graph whose name has no "agent" in it | `invoke_workflow [<name>]`, with `gen_ai.workflow.name` set to the graph's name |
| any other top-level chain | `invoke_agent [<name>]` |
| nested LangGraph graph with a name (`createAgent({ name })`, `compile({ name })`, `entrypoint(name, …)`) | its own `invoke_agent <name>`; the spans under it take its name |
| any other nested chain | none; its children nest under the nearest span |
| chat model or LLM call | `chat <model>` |
| tool | `execute_tool <name>` |
| retriever | `retrieval`, with any query rewrite nested under it |

- `invoke_agent` and `invoke_workflow` input: a `messages` array maps message by message; a string, or a string `input`, `question` or `text` field, becomes one user message; any other shape is JSON-encoded. The output is the last message of a `messages` array, else a string, `output` or `text` field, else the JSON-encoded result. JSON-encoded inputs and results are left out under `no_tool_content`, because they can hold tool results and retrieved documents; of such a result, only a string `answer` field is kept. Tool results are never output: when a `messages` array ends on tool messages, the output is the AI message that requested them, and a bare `ToolMessage` result records none.
- `chat` spans carry input and output messages, the model's bound tools as `gen_ai.tool.definitions`, usage including cache-read, cache-write and reasoning tokens, the finish reason, response id and served model (`gen_ai.response.model`, for example `gpt-4o-2024-11-20` for a `gpt-4o` request). Streaming calls record time to first token.
- `gen_ai.provider.name` uses the well-known values (`openai`, `anthropic`, `aws.bedrock`, `gcp.gemini`, …). A hosting platform wins over the vendor it hosts, so a Bedrock-hosted Anthropic model reports `aws.bedrock`.
- The tool name is the run's `runName`, else the tool's class name; on success, the name on the returned `ToolMessage` replaces it.
- Retrieval spans carry the query text and documents (subject to content capture). `gen_ai.retrieval.top_k` and `gen_ai.data_source.id` come only from the retriever's serialized config, so they are often missing.

### Identity

- **Agent name**: the agent run's `runName`, set with `withConfig({ runName })`, `createAgent({ name })` or a compiled graph's name. Names LangChain fills in when you set none do not count: the runnable's class name, any `Runnable*` name, and `LangGraph` for an unnamed graph. With `LangChainInstrumentation`, a `createAgent` graph is named only by `createAgent({ name })`, as in the Python library: a `runName` given to one call does not rename it. An unnamed one inside another agent gets its own span, named `langchain`, not the outer agent's name. A top-level graph recorded as a workflow uses its name as the workflow name instead, and has no agent name.
- **Conversation id**: the run's `thread_id`, from `configurable.thread_id` on a LangGraph graph or `metadata.thread_id` on any run. Every span in the run gets it, so all turns of a persisted conversation share one id. On a run that isn't a LangGraph graph, use `metadata.thread_id`: `configurable.thread_id` works there only with `@langchain/core` before 1.1.40, which copied `configurable` keys into the run metadata.
- **User id**: the run's `metadata.user_id`.

These are the run's own values, so they win over an enclosing `withX(...)` scope. LangChain has no field for the agent version or the conversation title; use `withAgent(name, version, fn)` or `withConversationTitle(...)` around the call. The version is used only when the scope names the same agent as the run, or the run has no name of its own. Chat, tool and retriever spans under an agent carry its identity.

### Limits

- Request parameters (`temperature` and the like) are not recorded.
- Retrieval spans have no `gen_ai.provider.name` or `gen_ai.request.model`: those describe the embedding call, which LangChain does not report.

## Claude Agent SDK

The Claude Agent SDK does not run the agent in your process. It starts the Claude Code CLI and streams JSON messages back, so there is no model call to wrap: the adapter rebuilds the span tree from that message stream. Your `query()` options are passed through unchanged, and the returned `Query` keeps all its methods (`interrupt()`, `setModel()`, …).

### Setup

Register it as an OpenTelemetry instrumentation, which needs `@opentelemetry/instrumentation` installed. The SDK ships an ESM build only, so this also needs the OpenTelemetry ESM loader hook, registered before your app first imports the SDK. A preload does that:

```js
// preload.mjs
import { register } from 'node:module';
import { registerInstrumentations } from '@opentelemetry/instrumentation';
import { NodeSDK } from '@opentelemetry/sdk-node';
import { ClaudeAgentSdkInstrumentation } from '@snowflake/observe-otel-genai/claude-agent-sdk/instrumentation';

// Register the hook before the app imports the SDK.
register('@opentelemetry/instrumentation/hook.mjs', import.meta.url);
new NodeSDK({ serviceName: 'my-agent' }).start();
registerInstrumentations({
  instrumentations: [new ClaudeAgentSdkInstrumentation()],
});
```

```bash
node --import ./preload.mjs app.mjs
```

It patches both the package root and the `@anthropic-ai/claude-agent-sdk/core` entry, which the SDK ships from 0.3.282.

The config takes the `wrapQuery` options except identity (`contentCapture`, `attributes`, …), plus an optional `client`; without one, a client is built from the registered providers.

Without the hook, or if the SDK was imported before the hook was registered, nothing is traced and nothing is logged. An app that loads the SDK with `require()` is not patched either; the instrumentation logs a warning then. In either case, or to avoid the hook, wrap the call site instead:

```ts
import { query } from '@anthropic-ai/claude-agent-sdk';
import { wrapQuery } from '@snowflake/observe-otel-genai/claude-agent-sdk';

const tracedQuery = wrapQuery(client, query, { agentName: 'support-bot' });
for await (const msg of tracedQuery({ prompt, options })) { /* ... */ }
```

A query sent through a pre-warmed `startup()` handle does not go through `query`, so wrap `startup` the same way with `wrapStartup(client, startup, options)`. The instrumentation patches both.

`await instrumentation.shutdown()` removes the patch and shuts down a `Client` the instrumentation created; `disable()` only removes the patch.

### Options worth turning on

Two SDK options are off by default. The adapter does not turn them on for you, because both change what your own loop receives.

```ts
options: {
  forwardSubagentText: true,     // subagent model calls and their content
  includePartialMessages: true,  // exact per-call tokens, stop reasons, time to first token
}
```

Without `forwardSubagentText`, the SDK forwards only a subagent's tool calls and tool results, not its text or thinking. The subagent still gets its nested `invoke_agent` span, with a `chat` span for each call that asked for a tool, but its final reply, which is text, never arrives. `includePartialMessages` is covered under [tokens](#tokens-and-time-to-first-token) below.

### Span tree

Each `query()` call gets one `invoke_agent` span, under whatever OpenTelemetry context you call from. Several user turns means several `query()` calls, linked by `gen_ai.conversation.id`.

```
invoke_agent <agentName>          one per query() call; claude-agent-sdk when nothing names it
  chat <model>                    one per API call
  execute_tool Read
  execute_tool Agent              the delegation tool (called Task on older CLIs)
    invoke_agent <subagent_type>  the subagent's own run
      chat <model>
      execute_tool Grep
```

- The CLI sends one assistant message per content block. Messages sharing a `message.id` become one `chat` span.
- Each `chat` span's input is the conversation so far, capped at the latest 40 messages so a long tool loop does not outgrow what an exporter accepts.
- Subagents nest under the delegation that started them, so parallel delegations stay apart.
- A task (a delegation, or `Bash` with `run_in_background`) answers its tool call with a launch receipt right away while the work goes on. Its span stays open until the CLI reports the task finished, so it covers the real work. A task still running when the run ends is closed with its receipt, not as an error.
- The SDK's `result` messages are checkpoints: a background task can keep the run going past the first one. The run ends when the stream does, and its status follows the last result.
- Breaking out of your loop early, or calling `close()`, ends every span without marking an error.
- A failed API call gets a `chat` span of its own, marked with the error.

### Other attributes

- `gen_ai.provider.name` follows the platform the CLI is told to use: `CLAUDE_CODE_USE_BEDROCK` or `CLAUDE_CODE_USE_MANTLE` (`aws.bedrock`), `CLAUDE_CODE_USE_VERTEX` (`gcp.vertex_ai`) or `CLAUDE_CODE_USE_FOUNDRY` (`azure.ai.inference`), else `anthropic`. They are read from `options.env` when you set it (it replaces the CLI's environment), and from the process environment otherwise. As in the CLI, only `1`, `true`, `yes` or `on` count as on.
- `options.effort` becomes `gen_ai.request.reasoning.level` on the run's `invoke_agent` span and the main thread's `chat` spans.
- A string or custom (`{ type: 'custom', prompt }`) `options.systemPrompt`, and `options.thinking`, go on the main thread's `chat` spans only; subagents have their own. The system prompt also goes on the root `invoke_agent` span as `gen_ai.system_instructions`. A preset system prompt is not recorded, since the CLI renders it.
- The main thread's `chat` spans list the tools the CLI reports at the start of each turn as `gen_ai.tool.definitions`. The CLI gives only their names, so there are no descriptions or parameters. MCP tools have type `extension`, as on their `execute_tool` spans. The list is fixed for the turn: it includes tools the CLI holds back behind its tool search, and leaves out MCP tools from a server that connects mid-turn until the next turn.
- A streamed prompt (an async iterable of user messages, passed to `query()` or `streamInput()`) is passed to the SDK unchanged, and the run's input lists every user message. A user message shows up in the `chat` spans' conversation once the SDK has read it, which can be before the call that answers it.
- After the CLI compacts the conversation, the run and every later `chat` span carry `gen_ai.conversation.compacted`. Later `chat` inputs start after the compaction, since the summary never reaches the process. A `/clear` also starts them over, and ends the compacted flag.

### Tokens and time to first token

- Each `invoke_agent` span carries the input and output tokens of its own agent's calls: the sum of its `chat` spans. Cache and reasoning counts stay on the `chat` spans, as the GenAI conventions ask. A subagent's calls count on the subagent's span, not on its caller's, so summing the `invoke_agent` spans of a trace counts each traced call once. Summing `invoke_agent` and `chat` spans together counts tokens twice. The token metric is recorded from `chat` spans only.
- An `invoke_agent` span is marked `genai.usage.is_partial` when any of its calls is. Its output count then leaves those calls out.
- A call with no message in the stream is on no span, so its tokens are not counted anywhere: without `forwardSubagentText`, a subagent's final reply and any other call that asked for no tool; and calls the CLI makes on its own. The subagent's span is then marked `genai.usage.is_partial`.
- Exact per-call counts need `includePartialMessages`. Without it, a `chat` span has only the usage snapshot taken as the reply starts: input and cache figures are kept, the output count is left out rather than reported low, and the span is marked `genai.usage.is_partial`. With it, each call gets its final usage, stop reason, reasoning tokens, time to first token and real start time.
- The SDK does not forward stream events for subagents, so their `chat` spans, and their `invoke_agent` spans, are marked `is_partial`.
- Cached tokens are counted in `gen_ai.usage.input_tokens`, as the GenAI conventions ask. The [Anthropic adapter](#anthropic-sdk) does not do this, so the two report different input counts for the same call.

### Content capture

The [standard modes](#content-capture) apply. Only `full` records tool arguments and results, which here are shell commands, file paths, file bodies and command output. A subagent's prompt and report are the delegation tool's argument and result, so they appear (on its `invoke_agent` span, and as its first `chat` input) only under `full`. What the subagent's model writes is a completion like any other, so its `chat` output appears under `no_tool_content` or `full`.

### Identity

- With the instrumentation, name the agent and set the conversation or user with a `withAgent(...)`, `withConversationId(...)` or `withUserId(...)` scope around the call, or on the `Client`. Options passed to `wrapQuery` have no effect while the instrumentation is on: it has already wrapped `query`, and `wrapQuery` returns that wrapped `query` unchanged.
- With `wrapQuery`, its options are the run's own values and win over a scope.
- When nothing sets a conversation id, the CLI session id is used.
- A subagent's `invoke_agent` span is named after its `subagent_type` and carries no agent version, since the version belongs to the main agent.

### Limits

- No `plan`, `invoke_workflow` or memory spans yet, although the GenAI conventions define them.

## Not covered yet

- Google Gemini SDK (`@google/genai`)
- LlamaIndex.TS (`llamaindex`)
- Mastra
