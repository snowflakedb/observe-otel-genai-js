/*
 * Copyright 2026 Snowflake Inc.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/**
 * AI SDK v7 `Telemetry` integration for observe-otel-genai.
 *
 * Register once via `registerTelemetry(genaiTelemetryIntegration(client))` and
 * every `generateText` / `streamText` / `ToolLoopAgent` / `generateObject` / `embed`
 * / `embedMany` call in the process emits observe-otel-genai spans — no per-call-site wiring.
 *
 * Span tree (GenAI semconv): `invoke_agent` (operation) → `chat` (per step) and
 * `execute_tool` (per tool), side by side. A `chat` span ends with its model call,
 * before the step's tools run. The operation span is opened in `onStart`, and every
 * child span's *creation* is wrapped in the parent recorder's `withActiveContext`,
 * which installs the parent as the active OTel span, and its identity as the
 * enclosing scope, for the synchronous `startSpan` call. Separately,
 * `executeTool` re-activates the `execute_tool` span for the duration of
 * `tool.execute` so auto-instrumented work inside the tool (HTTP/undici, nested
 * `generateText`, …) parents under that span rather than an ambient ancestor, and
 * each step runs with the `invoke_agent` span active (`_step-context.ts`), so work
 * the step starts outside a tool, such as a nested `generateText` in
 * `repairToolCall` or `prepareStep`, parents under the agent.
 *
 * Correlation: every lifecycle event carries a `callId`; per-operation state is
 * keyed on it, so concurrent operations stay isolated.
 *
 * Runtime decoupling: only the `Telemetry` *type* is imported from `ai` (erased
 * at compile time). Event payloads are read through the loose duck-typed
 * interfaces in `_map.ts`, so this module has no runtime dependency on `ai`.
 */

import { type Context, context } from '@opentelemetry/api';
import type { Telemetry } from 'ai';
import type { Client } from '../../client.js';
import type { SystemPrompt } from '../../models/generation.js';
import { type Message, assistantTextMessage } from '../../models/message.js';
import type { AgentInvocationRecorder } from '../../recorders/agent.js';
import { OP_CHAT, OP_GENERATE_CONTENT, type OperationName } from '../../semconv.js';
import { callerAttributesFromOptions } from '../_common/metadata.js';
import { toolDefinitions } from '../_common/tool-definitions.js';
import {
  type AiAbortEvent,
  type AiEmbedEndEvent,
  type AiEmbedStartEvent,
  type AiErrorEvent,
  type AiLanguageModelCallEndEvent,
  type AiLanguageModelCallStartEvent,
  type AiObjectStepEndEvent,
  type AiObjectStepStartEvent,
  type AiOperationEndEvent,
  type AiOperationStartEvent,
  type AiStepFinishEvent,
  type AiStepStartEvent,
  type AiToolExecutionEndEvent,
  type AiToolExecutionStartEvent,
  instructionCount,
  mapModelMessages,
  mapProviderPrompt,
  mapStepOutput,
  systemPromptTexts,
} from './_map.js';
import {
  type RequestParams,
  type VercelAdapterOptions,
  identityFields,
  mapAiUsage,
  modelRefFromAi,
  normalizeAiSdkProviderName,
  requestParams,
} from './_model.js';
import {
  type StepContextSource,
  addStepContextSource,
  removeStepContextSource,
} from './_step-context.js';

type GenerationRec = ReturnType<Client['startGeneration']>;
type ToolRec = ReturnType<Client['startToolExecution']>;

/** AI SDK operations whose model calls each get an `embeddings` span. */
const EMBED_OPERATIONS = new Set(['ai.embed', 'ai.embedMany']);

/** AI SDK operations that get an `invoke_agent` span; `embed`, `embedMany` and `rerank` do not. */
const TRACED_OPERATIONS = new Set([
  'ai.generateText',
  'ai.streamText',
  'ai.generateObject',
  'ai.streamObject',
]);

/** Operations whose steps are recorded as streamed (`gen_ai.request.stream: true`). */
const STREAMED_OPERATIONS = new Set(['ai.streamText', 'ai.streamObject']);

/** An agent's name when nothing names it, such as a call with no `functionId`. */
const DEFAULT_AGENT_NAME = 'ai-sdk';

/** Event fields the {@link DeriveOptions} mapper reads to build per-turn identity. */
export interface DeriveOptionsEvent {
  /** `telemetry.functionId` for the call, if set. */
  readonly functionId?: string;
  /** The user-defined runtime context (already telemetry-filtered by the SDK). */
  readonly runtimeContext?: unknown;
  /** AI SDK operation id, e.g. `ai.streamText`. */
  readonly operationId?: string;
  readonly provider?: string;
  readonly modelId?: string;
}

/** Maps an operation-start event to observe-otel-genai identity/tags for that turn. */
export type DeriveOptions = (event: DeriveOptionsEvent) => VercelAdapterOptions;

export interface GenaiTelemetryOptions {
  /**
   * Derives per-turn identity/tags from each operation's `functionId` +
   * `runtimeContext`. Defaults to {@link defaultDeriveOptions}, which reads
   * `functionId`/`runtimeContext.agent` → `agentName` and
   * `runtimeContext.{conversationId,userId}`.
   */
  deriveOptions?: DeriveOptions;
  /**
   * Whether to open an `invoke_agent` operation span wrapping the steps. `true`
   * (default) matches the GenAI semantic conventions (and `@ai-sdk/otel`). Pass
   * a predicate to emit it only for some calls (e.g. real agents but not
   * one-shot `generateObject` sites). When suppressed, `chat` spans have no
   * operation parent, and `execute_tool` spans sit under the `chat` span that
   * asked for them.
   */
  emitOperationSpan?: boolean | ((event: DeriveOptionsEvent) => boolean);
}

/** Default identity mapper: functionId → agentName, plus runtimeContext fields. */
export function defaultDeriveOptions(event: DeriveOptionsEvent): VercelAdapterOptions {
  const rc = (event.runtimeContext ?? {}) as Record<string, unknown>;
  const str = (v: unknown): string | undefined => (typeof v === 'string' ? v : undefined);
  return {
    agentName: event.functionId ?? str(rc.agent),
    conversationId: str(rc.conversationId),
    userId: str(rc.userId),
  };
}

interface StepState {
  rec: GenerationRec;
  closedToolCallIds: Set<string>;
  /** The step's `providerOptions`: the AI SDK leaves them off its model call event. */
  providerOptions?: unknown;
}

/** Per-operation state, keyed by the AI SDK `callId`. */
interface OpState {
  agent?: AgentInvocationRecorder;
  options: VercelAdapterOptions;
  /** Request parameters from the start event; each step's span opens with them. */
  request: RequestParams;
  /** How many system messages the instructions add to the front of a generateObject prompt. */
  instructionCount: number;
  streamed: boolean;
  steps: Map<number, StepState>;
  latestStep?: StepState;
  /**
   * Output of the step that finished last. The final step's output is the agent's
   * answer; onEnd's `content` joins every step's, tool results included.
   */
  lastStepOutput?: Message[];
  tools: Map<string, ToolRec>;
  closed: boolean;
}

/**
 * An `embed` or `embedMany` operation. Each model call's span is recorded when the
 * call ends, so a call the AI SDK retried leaves no failed span behind.
 */
interface EmbedOpState {
  options: VercelAdapterOptions;
  calls: Map<string, PendingEmbed>;
}

interface PendingEmbed {
  event: AiEmbedStartEvent;
  startedAt: number;
  /** The context the call started in, which its span parents under. */
  context: Context;
}

/**
 * Owns the per-operation registry and translates AI SDK lifecycle events into
 * observe-otel-genai recorder calls. One instance backs one registered integration.
 */
class GenaiTelemetry {
  private readonly ops = new Map<string, OpState>();
  private readonly embedOps = new Map<string, EmbedOpState>();

  constructor(
    /** Called whenever the `Client` is needed, so an instrumentation can build it late. */
    private readonly getClient: () => Client,
    private readonly deriveOptions: DeriveOptions,
    private readonly emitOperationSpan: boolean | ((event: DeriveOptionsEvent) => boolean),
  ) {}

  private get client(): Client {
    return this.getClient();
  }

  /** The context an operation's steps run in: its `invoke_agent` span's, if it has one. */
  private readonly stepContext: StepContextSource = (callId) =>
    this.get(callId)?.agent?.withActiveContext(() => context.active());

  onStart(event: AiOperationStartEvent): void {
    if (!event.operationId) return;
    const deriveEvent: DeriveOptionsEvent = {
      functionId: (event as { functionId?: string }).functionId,
      runtimeContext: event.runtimeContext,
      operationId: event.operationId,
      provider: event.provider,
      modelId: event.modelId,
    };
    if (EMBED_OPERATIONS.has(event.operationId)) {
      this.embedOps.set(event.callId, {
        options: this.deriveOptions(deriveEvent),
        calls: new Map(),
      });
      return;
    }
    if (!TRACED_OPERATIONS.has(event.operationId)) return;
    const options = this.deriveOptions(deriveEvent);
    const wantAgent =
      typeof this.emitOperationSpan === 'function'
        ? this.emitOperationSpan(deriveEvent)
        : this.emitOperationSpan;

    const instructions = event.instructions ?? event.system;
    let agent: AgentInvocationRecorder | undefined;
    if (wantAgent) {
      const recordInputs = this.recordInputs(event);
      const input = recordInputs ? mapModelMessages(event.messages ?? []) : undefined;
      agent = this.client.invokeAgent({
        agentName: options.agentName,
        fallbackAgentName: DEFAULT_AGENT_NAME,
        agentVersion: options.agentVersion,
        conversationId: options.conversationId,
        userId: options.userId,
        requestProvider: event.provider ? normalizeAiSdkProviderName(event.provider) : undefined,
        requestModel: event.modelId,
        ...callerAttributesFromOptions(options),
        tags: options.tags,
        metadata: options.metadata,
        parentGenerationIds: options.parentGenerationIds,
        startedAt: this.client.now(),
        systemPrompt: recordInputs ? systemPromptTexts(instructions) : undefined,
        ...(input && input.length > 0 ? { input } : {}),
      });
    }

    this.ops.set(event.callId, {
      agent,
      options,
      request: requestParams(event, event.provider),
      instructionCount: instructionCount(instructions),
      streamed: STREAMED_OPERATIONS.has(event.operationId),
      steps: new Map(),
      tools: new Map(),
      closed: false,
    });
    if (agent) addStepContextSource(this.stepContext);
  }

  onStepStart(event: AiStepStartEvent): void {
    const op = this.get(event.callId);
    if (!op) return;
    const recordInputs = this.recordInputs(event);
    const systemPrompt = recordInputs ? systemPromptTexts(event.instructions) : undefined;
    const input = recordInputs ? mapModelMessages(event.messages ?? []) : [];
    this.openStep(
      op,
      event.stepNumber,
      { provider: event.provider, modelId: event.modelId },
      {
        operationName: OP_CHAT,
        systemPrompt,
        input,
        providerOptions: event.providerOptions,
      },
    );
  }

  onObjectStepStart(event: AiObjectStepStartEvent): void {
    const op = this.get(event.callId);
    if (!op) return;
    const recordInputs = this.recordInputs(event);
    const { messages, systemPrompt } = mapProviderPrompt(
      event.promptMessages ?? [],
      op.instructionCount,
    );
    this.openStep(
      op,
      event.stepNumber ?? 0,
      { provider: event.provider, modelId: event.modelId },
      {
        operationName: OP_GENERATE_CONTENT,
        systemPrompt: recordInputs ? systemPrompt : undefined,
        input: recordInputs ? messages : [],
      },
    );
  }

  /**
   * Records what the step's model call is sent: its settings and tool
   * definitions, which `prepareStep` can change from step to step. generateObject
   * sends no such event, so its span keeps the operation's settings. Like
   * onLanguageModelCallEnd, it applies to the latest step.
   */
  onLanguageModelCallStart(event: AiLanguageModelCallStartEvent): void {
    const step = this.get(event.callId)?.latestStep;
    if (!step) return;
    step.rec.setResult(
      requestParams({ ...event, providerOptions: step.providerOptions }, event.provider),
    );
    const tools = this.recordInputs(event) ? toolDefinitions(event.tools) : undefined;
    if (tools) step.rec.setResult({ tools });
  }

  /**
   * Stamps the step's `chat` span with the model call's end time, so it leaves out
   * tool time, and with the time to first token the AI SDK measured, which it sets
   * only for a streamed call. The span ends later, in onStepEnd, which carries the
   * output and usage. The event has no step number; steps run one at a time, so it
   * is the latest step.
   */
  onLanguageModelCallEnd(event: AiLanguageModelCallEndEvent): void {
    const rec = this.get(event.callId)?.latestStep?.rec;
    if (!rec) return;
    rec.setEndedAt(this.client.now());
    const firstOutputMs = event.performance?.timeToFirstOutputMs;
    if (firstOutputMs !== undefined) rec.setTimeToFirstToken(firstOutputMs / 1000);
  }

  onToolExecutionStart(event: AiToolExecutionStartEvent): void {
    const op = this.get(event.callId);
    if (!op) return;
    const rec = this.underToolParent(op, op.latestStep, () =>
      this.client.startToolExecution({
        toolName: event.toolCall.toolName,
        toolCallId: event.toolCall.toolCallId,
        ...callerAttributesFromOptions(op.options),
      }),
    );
    if (this.recordInputs(event)) rec.setResult({ arguments: event.toolCall.input });
    op.tools.set(event.toolCall.toolCallId, rec);
  }

  async onToolExecutionEnd(event: AiToolExecutionEndEvent): Promise<void> {
    const op = this.get(event.callId);
    const rec = op?.tools.get(event.toolCall.toolCallId);
    if (!op || !rec) return;
    op.tools.delete(event.toolCall.toolCallId);
    // Mark handled across all open steps so the onStepEnd fallback doesn't
    // double-record this tool.
    for (const [, step] of op.steps) step.closedToolCallIds.add(event.toolCall.toolCallId);

    const out = event.toolOutput;
    if (out?.type === 'tool-error') {
      rec.setExecError(out.error);
    } else if (out?.type === 'tool-result' && this.recordOutputs(event)) {
      rec.setResult({ result: out.output });
    }
    await end(rec);
  }

  async onStepEnd(event: AiStepFinishEvent): Promise<void> {
    const op = this.get(event.callId);
    if (!op) return;
    const output = this.recordOutputs(event) ? mapStepOutput(event.content) : undefined;
    op.lastStepOutput = output;
    const step = op.steps.get(event.stepNumber);
    op.steps.delete(event.stepNumber);
    if (op.latestStep === step) op.latestStep = undefined;
    if (!step) return;
    step.rec.setResult({
      output,
      usage: mapAiUsage(event.usage),
      stopReason: event.finishReason,
      responseId: event.response?.id,
      responseModel: event.response?.modelId,
    });
    await end(step.rec);
    await this.emitUnhandledTools(op, step, event);
  }

  async onObjectStepEnd(event: AiObjectStepEndEvent): Promise<void> {
    const op = this.get(event.callId);
    if (!op) return;
    const step = op.steps.get(0);
    op.steps.delete(0);
    if (op.latestStep === step) op.latestStep = undefined;
    if (!step) return;
    const output =
      this.recordOutputs(event) &&
      typeof event.objectText === 'string' &&
      event.objectText.length > 0
        ? [assistantTextMessage(event.objectText)]
        : undefined;
    step.rec.setResult({
      output,
      usage: mapAiUsage(event.usage),
      stopReason: event.finishReason,
      responseId: event.response?.id,
      responseModel: event.response?.modelId,
    });
    // streamObject sends no model call events; it reports the time here.
    if (event.msToFirstChunk !== undefined)
      step.rec.setTimeToFirstToken(event.msToFirstChunk / 1000);
    await end(step.rec);
  }

  onEmbedStart(event: AiEmbedStartEvent): void {
    this.embedOps.get(event.callId)?.calls.set(event.embedCallId, {
      event,
      startedAt: this.client.now(),
      context: context.active(),
    });
  }

  async onEmbedEnd(event: AiEmbedEndEvent): Promise<void> {
    const op = this.embedOps.get(event.callId);
    const call = op?.calls.get(event.embedCallId);
    if (!op || !call) return;
    op.calls.delete(event.embedCallId);
    const rec = this.startEmbedding(op, call);
    rec.setResult({
      inputTokens: event.usage?.tokens,
      dimensions: event.embeddings?.[0]?.length,
    });
    await end(rec);
  }

  async onEnd(event: AiOperationEndEvent): Promise<void> {
    // Calls still open here were retried and replaced by a later call.
    if (this.embedOps.delete(event.callId)) return;
    const op = this.get(event.callId);
    if (!op) return;
    if (op.agent && this.recordOutputs(event)) {
      // The agent's answer is the final step's model output: never earlier steps'
      // parts, never the app's tool results.
      const output = op.lastStepOutput?.length
        ? op.lastStepOutput
        : event.text
          ? [assistantTextMessage(event.text)]
          : undefined;
      if (output) op.agent.setOutput(output);
    }
    if (op.agent && event.finishReason) op.agent.setStopReason(event.finishReason);
    await this.closeOp(event.callId, op);
  }

  async onAbort(event: AiAbortEvent): Promise<void> {
    const op = this.get(event.callId);
    if (!op) return;
    op.agent?.setError(event.reason ?? new Error('operation aborted'));
    await this.closeOp(event.callId, op, event.reason ?? new Error('operation aborted'));
  }

  /**
   * Runs `tool.execute` with the matching `execute_tool` span installed as the
   * active OTel span. The AI SDK calls this between `onToolExecutionStart` and
   * `onToolExecutionEnd`, so the recorder is already in `op.tools`. Without this,
   * auto-instrumented work inside the tool (HTTP clients, nested generations)
   * would parent under whatever ambient context was active when the operation
   * started — typically a request/agent ancestor, not the tool span.
   *
   * Falls through to bare `execute()` when the recorder is missing (unknown
   * callId/toolCallId, or a tool path that skipped `onToolExecutionStart`).
   */
  async executeTool<T>(
    callId: string,
    toolCallId: string,
    execute: () => PromiseLike<T>,
  ): Promise<T> {
    const rec = this.ops.get(callId)?.tools.get(toolCallId);
    if (!rec) return await execute();
    return await rec.withActiveContext(() => execute());
  }

  async onError(event: AiErrorEvent): Promise<void> {
    const embedOp = this.embedOps.get(event.callId);
    if (embedOp) {
      this.embedOps.delete(event.callId);
      // embedMany gives up on all its calls when one fails, so all still open fail.
      // A retry sends the same values again, so its attempts make one failed span.
      const lastAttempts = new Map<string, PendingEmbed>();
      for (const call of embedOp.calls.values()) {
        lastAttempts.set(JSON.stringify(call.event.values), call);
      }
      for (const call of lastAttempts.values()) {
        const rec = this.startEmbedding(embedOp, call);
        rec.setCallError(event.error);
        await end(rec);
      }
      return;
    }
    const op = this.get(event.callId);
    if (!op) return;
    await this.closeOp(event.callId, op, event.error);
  }

  // --- internals ---

  private get(callId: string | undefined): OpState | undefined {
    if (callId === undefined) return undefined;
    const op = this.ops.get(callId);
    return op && !op.closed ? op : undefined;
  }

  private openStep(
    op: OpState,
    stepNumber: number,
    model: { provider: string; modelId: string },
    extra: {
      operationName: OperationName;
      systemPrompt?: SystemPrompt;
      input: Message[];
      providerOptions?: unknown;
    },
  ): void {
    const seed = {
      model: modelRefFromAi(model),
      operationName: extra.operationName,
      ...op.request,
      ...identityFields(op.options),
      startedAt: this.client.now(),
      systemPrompt: extra.systemPrompt,
      ...callerAttributesFromOptions(op.options),
      tags: op.options.tags,
      metadata: op.options.metadata,
      parentGenerationIds: op.options.parentGenerationIds,
    };
    const rec = this.underAgent(op, () =>
      op.streamed ? this.client.startStreamingGeneration(seed) : this.client.startGeneration(seed),
    );
    if (extra.input.length > 0) rec.setResult({ input: extra.input });
    const step: StepState = {
      rec,
      closedToolCallIds: new Set(),
      providerOptions: extra.providerOptions,
    };
    op.steps.set(stepNumber, step);
    op.latestStep = step;
  }

  /** Starts the span of an embedding model call that has ended, dated from its start. */
  private startEmbedding(op: EmbedOpState, call: PendingEmbed) {
    const rec = context.with(call.context, () =>
      this.client.startEmbedding({
        model: modelRefFromAi(call.event),
        ...identityFields(op.options),
        ...callerAttributesFromOptions(op.options),
        tags: op.options.tags,
        metadata: op.options.metadata,
        startedAt: call.startedAt,
      }),
    );
    rec.setResult({
      inputCount: call.event.values.length,
      inputTexts: this.recordInputs(call.event) ? call.event.values : undefined,
    });
    return rec;
  }

  /** Emits execute_tool spans for tool calls in the step not seen via onToolExecutionEnd. */
  private async emitUnhandledTools(
    op: OpState,
    step: StepState,
    event: AiStepFinishEvent,
  ): Promise<void> {
    const toolErrors = new Map<string, unknown>();
    for (const part of event.content) {
      if (part.type === 'tool-error' && part.toolCallId)
        toolErrors.set(part.toolCallId, part.error);
    }
    const toolResults = new Map<string, unknown>();
    for (const tr of event.toolResults) toolResults.set(tr.toolCallId, tr.output);

    for (const tc of event.toolCalls) {
      if (step.closedToolCallIds.has(tc.toolCallId)) continue;
      let rec = op.tools.get(tc.toolCallId);
      if (rec) {
        op.tools.delete(tc.toolCallId);
      } else {
        rec = this.underToolParent(op, step, () =>
          this.client.startToolExecution({
            toolName: tc.toolName,
            toolCallId: tc.toolCallId,
            requestModel: event.model?.modelId,
            requestProvider: event.model?.provider
              ? normalizeAiSdkProviderName(event.model.provider)
              : undefined,
            ...callerAttributesFromOptions(op.options),
          }),
        );
        if (this.recordInputs(event)) rec.setResult({ arguments: tc.input });
      }
      if (toolErrors.has(tc.toolCallId)) {
        rec.setExecError(toolErrors.get(tc.toolCallId));
      } else if (toolResults.has(tc.toolCallId) && this.recordOutputs(event)) {
        rec.setResult({ result: toolResults.get(tc.toolCallId) });
      }
      step.closedToolCallIds.add(tc.toolCallId);
      await end(rec);
    }
  }

  private async closeOp(callId: string, op: OpState, error?: unknown): Promise<void> {
    if (op.closed) return;
    op.closed = true;
    this.ops.delete(callId);
    if (![...this.ops.values()].some((o) => o.agent)) removeStepContextSource(this.stepContext);
    // Close any still-open step/tool recorders (error path or abandoned turn).
    for (const [, step] of op.steps) {
      if (error !== undefined) step.rec.setCallError(error);
      await end(step.rec);
    }
    for (const [, rec] of op.tools) {
      if (error !== undefined) rec.setEnclosingError(error);
      await end(rec);
    }
    if (op.agent) {
      if (error !== undefined) op.agent.setError(error);
      await end(op.agent);
    }
  }

  /** Starts a span under the operation's `invoke_agent` span, if it has one. */
  private underAgent<T>(op: OpState, start: () => T): T {
    return op.agent ? op.agent.withActiveContext(start) : start();
  }

  /**
   * Starts a tool span under `invoke_agent`, next to the step's `chat` span. With
   * no `invoke_agent` span it goes under the `chat` span, so the run stays one trace.
   */
  private underToolParent<T>(op: OpState, step: StepState | undefined, start: () => T): T {
    const parent = op.agent ?? step?.rec;
    return parent ? parent.withActiveContext(start) : start();
  }

  private recordInputs(event: unknown): boolean {
    return (event as { recordInputs?: boolean }).recordInputs !== false;
  }

  private recordOutputs(event: unknown): boolean {
    return (event as { recordOutputs?: boolean }).recordOutputs !== false;
  }
}

/** Ends a recorder, swallowing flush errors (mirrors the hook-bag behavior). */
async function end(rec: { end(): Promise<void> }): Promise<void> {
  try {
    await rec.end();
  } catch {
    /* ignore recorder flush errors */
  }
}

/**
 * Builds an observe-otel-genai `Telemetry` integration. Register once at startup:
 *
 *   import { registerTelemetry } from 'ai';
 *   registerTelemetry(genaiTelemetryIntegration(client, { deriveOptions }));
 *
 * The handlers cast each event to a loose duck-typed shape (we read only a safe
 * subset of fields); this is contravariantly sound because we accept the SDK's
 * richer event and narrow inside.
 */
export function genaiTelemetryIntegration(
  client: Client,
  options: GenaiTelemetryOptions = {},
): Telemetry {
  return lazyTelemetryIntegration(() => client, options);
}

/** {@link genaiTelemetryIntegration} with a `Client` that is built on the first event. */
export function lazyTelemetryIntegration(
  getClient: () => Client,
  options: GenaiTelemetryOptions = {},
): Telemetry {
  const impl = new GenaiTelemetry(
    getClient,
    options.deriveOptions ?? defaultDeriveOptions,
    options.emitOperationSpan ?? true,
  );
  return {
    onStart: (e) => {
      impl.onStart(e as unknown as AiOperationStartEvent);
    },
    onStepStart: (e) => {
      impl.onStepStart(e as unknown as AiStepStartEvent);
    },
    onLanguageModelCallStart: (e) => {
      impl.onLanguageModelCallStart(e as unknown as AiLanguageModelCallStartEvent);
    },
    onLanguageModelCallEnd: (e) => {
      impl.onLanguageModelCallEnd(e as unknown as AiLanguageModelCallEndEvent);
    },
    onToolExecutionStart: (e) => {
      impl.onToolExecutionStart(e as unknown as AiToolExecutionStartEvent);
    },
    onToolExecutionEnd: (e) => impl.onToolExecutionEnd(e as unknown as AiToolExecutionEndEvent),
    onStepEnd: (e) => impl.onStepEnd(e as unknown as AiStepFinishEvent),
    onObjectStepStart: (e) => {
      impl.onObjectStepStart(e as unknown as AiObjectStepStartEvent);
    },
    onObjectStepEnd: (e) => impl.onObjectStepEnd(e as unknown as AiObjectStepEndEvent),
    onEmbedStart: (e) => {
      impl.onEmbedStart(e as unknown as AiEmbedStartEvent);
    },
    onEmbedEnd: (e) => impl.onEmbedEnd(e as unknown as AiEmbedEndEvent),
    onEnd: (e) => impl.onEnd(e as unknown as AiOperationEndEvent),
    onAbort: (e) => impl.onAbort(e as unknown as AiAbortEvent),
    onError: (e) => impl.onError(e as AiErrorEvent),
    executeTool: ({ callId, toolCallId, execute }) => impl.executeTool(callId, toolCallId, execute),
  };
}
