# Changelog

All notable changes to this project will be documented in this file. The
format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Versions follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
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

### Deprecated
- `tags` and `metadata` on the start calls, the generation result, the client
  config and the integration options. They were never written to spans or
  metrics; use `attributes` or `metricAttributes`.
- OpenAI Agents: writing `Trace.metadata` as `genai.metadata.<key>` on the
  workflow span. It still happens when `deriveOptions` is unset; use
  `deriveOptions` to map the metadata to caller attributes.

### Fixed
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
