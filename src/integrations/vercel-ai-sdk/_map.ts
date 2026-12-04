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
 * Shared, framework-agnostic mapping helpers + duck-typed AI SDK v7 event
 * shapes for the Vercel adapter.
 *
 * These are consumed by both the (transitional) hook-bag API in `hooks.ts` and
 * the `Telemetry` integration in `integration.ts`. They read only the fields we
 * need off each AI SDK event and convert AI SDK message/content shapes into
 * observe-otel-genai `Message` / `Part` values.
 *
 * Keeping them here (rather than in `hooks.ts`) means the integration does not
 * depend on the hook bags, so the hook-bag API can be removed in a later
 * breaking release without touching the integration.
 */

import type { ModelMessage } from 'ai';
import {
  type Message,
  type Part,
  type ToolResult,
  textPart,
  thinkingPart,
  toolCallPart,
  toolResultPart,
  userTextMessage,
} from '../../models/message.js';
import type { AiCallSettings, AiUsage } from './_model.js';

// ---------------------------------------------------------------------------
// Duck-typed AI SDK event shapes — we only read what we need
// ---------------------------------------------------------------------------

export interface AiCallbackModel {
  provider: string;
  modelId: string;
}

export interface AiContentPart {
  type: string;
  text?: string;
  toolCallId?: string;
  toolName?: string;
  input?: unknown;
  output?: unknown;
  error?: unknown;
  /** Set on tool calls and results a provider ran itself (e.g. web search). */
  providerExecuted?: boolean;
}

export interface AiModelMessage {
  role: string;
  content: string | AiContentPart[];
}

/**
 * `onStepStart` event (AI SDK v7). Model info is flat (`provider`/`modelId`),
 * and the system prompt arrives as `instructions` (may be a string or
 * structured `SystemModelMessage`). Carries `callId` for correlation.
 */
export interface AiStepStartEvent {
  callId?: string;
  stepNumber: number;
  provider: string;
  modelId: string;
  messages: AiModelMessage[];
  instructions?: unknown;
  /** The operation's `providerOptions`, with `prepareStep`'s merged in. */
  providerOptions?: unknown;
}

export interface AiToolCall {
  toolName: string;
  toolCallId: string;
  input: unknown;
}

/**
 * `onToolExecutionStart` event (AI SDK v7). Carries the tool call and the
 * messages that led to it; unlike v6 it does not expose `model` or `stepNumber`.
 * Carries `callId` for correlation.
 */
export interface AiToolExecutionStartEvent {
  callId?: string;
  toolCall: AiToolCall;
}

/**
 * `onToolExecutionEnd` event (AI SDK v7). Success/error is discriminated via
 * `toolOutput.type` (`'tool-result'` vs `'tool-error'`); duration is
 * `toolExecutionMs`. Carries `callId` for correlation.
 */
export interface AiToolExecutionEndEvent {
  callId?: string;
  toolCall: AiToolCall;
  toolExecutionMs?: number;
  toolOutput?: { type: 'tool-result'; output?: unknown } | { type: 'tool-error'; error?: unknown };
}

export interface AiToolResult {
  toolCallId: string;
  toolName: string;
  output?: unknown;
}

/**
 * `onStepEnd` event (AI SDK v7) — a `StepResult`. Carries `callId` and
 * `stepNumber` for correlation.
 */
export interface AiStepFinishEvent {
  callId?: string;
  stepNumber: number;
  model: AiCallbackModel;
  content: AiContentPart[];
  text: string;
  toolCalls: AiToolCall[];
  toolResults: AiToolResult[];
  finishReason: string;
  usage: AiUsage;
  response: {
    id?: string;
    modelId?: string;
  };
}

export interface AiChunkEvent {
  chunk: { type: string; text?: string };
}

/**
 * `onLanguageModelCallStart` event (AI SDK v7): the settings this model call uses,
 * and `tools`, the definitions it is sent.
 */
export interface AiLanguageModelCallStartEvent extends AiCallSettings {
  callId: string;
  provider?: string;
  tools?: unknown;
}

/**
 * `onLanguageModelCallEnd` event (AI SDK v7): the step's model call is done, before
 * its tools run. `timeToFirstOutputMs` is set for streamed calls.
 */
export interface AiLanguageModelCallEndEvent {
  callId: string;
  performance?: { timeToFirstOutputMs?: number };
}

/** `onEmbedStart` event (AI SDK v7): one embedding model call of an `embed` or `embedMany`. */
export interface AiEmbedStartEvent {
  callId: string;
  embedCallId: string;
  provider: string;
  modelId: string;
  values: string[];
}

/** `onEmbedEnd` event (AI SDK v7): that model call's result. */
export interface AiEmbedEndEvent {
  callId: string;
  embedCallId: string;
  embeddings?: unknown[][];
  usage?: { tokens?: number };
}

/** `onError` event (AI SDK v7). The SDK types it as `unknown` but passes `{ callId, error }`. */
export interface AiErrorEvent {
  callId: string;
  error: unknown;
}

/**
 * `onStart` operation event (AI SDK v7). Carries `callId`, `operationId`, flat
 * model info, the initial prompt `messages`, `instructions`, and the
 * user-defined `runtimeContext`. Used to open the `invoke_agent` span.
 */
export interface AiOperationStartEvent extends AiCallSettings {
  callId: string;
  operationId?: string;
  provider?: string;
  modelId?: string;
  messages?: AiModelMessage[];
  instructions?: unknown;
  /** generateObject and streamObject carry their instructions here instead of `instructions`. */
  system?: unknown;
  runtimeContext?: unknown;
}

/**
 * `onEnd` operation event (AI SDK v7). Carries `callId`, the aggregated
 * `content` across all steps, `finishReason`, and `usage`. Used to close the
 * `invoke_agent` span.
 */
export interface AiOperationEndEvent {
  callId: string;
  /** Every step's content joined, the app's tool results included. */
  content?: AiContentPart[];
  /** The final step's text. */
  text?: string;
  finishReason?: string;
  usage?: unknown;
  response?: { id?: string; modelId?: string };
  runtimeContext?: unknown;
}

/** `onAbort` event (AI SDK v7). */
export interface AiAbortEvent {
  callId: string;
  reason?: unknown;
}

/** Provider-format message (AI SDK `LanguageModelV4Message`). */
export interface AiProviderMessage {
  role: string;
  content: string | AiProviderPart[];
}

export interface AiProviderPart {
  type: string;
  text?: string;
  toolName?: string;
  toolCallId?: string;
  input?: unknown;
  output?: unknown;
}

/**
 * `onStepStart` event for `generateObject` (AI SDK v7). Model info is flat;
 * input arrives as `promptMessages` in provider format (`LanguageModelV4Prompt`),
 * distinct from the `messages` shape used by streamText/generateText.
 */
export interface AiObjectStepStartEvent {
  callId?: string;
  stepNumber?: number;
  provider: string;
  modelId: string;
  promptMessages?: AiProviderMessage[];
}

/** `onStepEnd` event for `generateObject` (AI SDK v7). */
export interface AiObjectStepEndEvent {
  callId?: string;
  provider?: string;
  modelId?: string;
  objectText?: string;
  finishReason?: string;
  usage?: unknown;
  response?: { id?: string; modelId?: string };
  msToFirstChunk?: number;
}

// ---------------------------------------------------------------------------
// Mappers
// ---------------------------------------------------------------------------

/**
 * Converts AI SDK `ModelMessage[]` (step input) to observe-otel-genai `Message[]`.
 * System messages in the list (allowed with `allowSystemInMessages`) are part
 * of the chat history, so they are kept; `instructions` / `system` arrive apart
 * from the list and ride on the seed's `systemPrompt`.
 */
export function mapModelMessages(messages: AiModelMessage[]): Message[] {
  const result: Message[] = [];
  for (const msg of messages) {
    const role = normalizeRole(msg.role);
    if (typeof msg.content === 'string') {
      result.push({ role, parts: [textPart(msg.content)] });
      continue;
    }
    if (!Array.isArray(msg.content)) continue;
    const parts = mapContentParts(msg.content);
    if (parts.length > 0) result.push({ role, parts });
  }
  return result;
}

/**
 * Maps AI SDK `ModelMessage[]` (the `streamText` / `generateText` input shape)
 * to observe-otel-genai `Message[]`, suitable for `AgentInvocationStart.input` /
 * `gen_ai.input.messages` on an `invoke_agent` span. System messages in the
 * list are kept: the GenAI semantic conventions put instructions that are part
 * of the chat history in `input.messages`, not `system_instructions`.
 */
export function toAgentInputMessages(messages: ModelMessage[]): Message[] {
  return mapModelMessages(messages as unknown as AiModelMessage[]);
}

/** Maps a call's `prompt` (text or messages) or `messages` to input messages. */
export function mapCallPrompt(params: {
  prompt?: string | ModelMessage[];
  messages?: ModelMessage[];
}): Message[] {
  const prompt = params.messages ?? params.prompt;
  if (typeof prompt === 'string') return [userTextMessage(prompt)];
  return prompt ? toAgentInputMessages(prompt) : [];
}

/**
 * Converts `AiContentPart[]` (from a message's content array) to observe-otel-genai `Part[]`.
 */
export function mapContentParts(content: AiContentPart[]): Part[] {
  const parts: Part[] = [];
  for (const c of content) {
    switch (c.type) {
      case 'text':
        if (typeof c.text === 'string') parts.push(textPart(c.text));
        break;
      case 'reasoning':
        if (typeof c.text === 'string') parts.push(thinkingPart(c.text));
        break;
      case 'tool-call':
        parts.push(
          toolCallPart({
            name: c.toolName ?? '',
            id: c.toolCallId,
            inputJson: jsonString(c.input),
          }),
        );
        break;
      case 'tool-result':
        parts.push(
          toolResultPart({
            toolCallId: c.toolCallId,
            name: c.toolName,
            ...unwrapToolOutput(c.output),
          }),
        );
        break;
    }
  }
  return parts;
}

/**
 * Converts `StepResult.content[]` to the step's `gen_ai.output.messages`: at most
 * one assistant message, holding what the model returned (text, reasoning, tool
 * calls, and the results of tools the provider ran itself). A step's
 * `tool-result.output` is what the tool returned, not the `{ type, value }`
 * wrapper model messages use, so it is recorded as is.
 *
 * The AI SDK runs the app's tools inside the step, so `content` also carries
 * their results and errors. The app produced those after the model call ended,
 * so they are left out: they belong on the `execute_tool` span and in the next
 * step's input messages.
 */
export function mapStepOutput(content: AiContentPart[]): Message[] {
  const parts: Part[] = [];

  for (const c of content) {
    switch (c.type) {
      case 'text':
        if (typeof c.text === 'string') parts.push(textPart(c.text));
        break;
      case 'reasoning':
        if (typeof c.text === 'string') parts.push(thinkingPart(c.text));
        break;
      case 'tool-call':
        parts.push(
          toolCallPart({
            name: c.toolName ?? '',
            id: c.toolCallId,
            inputJson: jsonString(c.input),
          }),
        );
        break;
      case 'tool-result':
        if (!c.providerExecuted) break;
        parts.push(
          toolResultPart({
            toolCallId: c.toolCallId,
            name: c.toolName,
            contentJson: jsonString(c.output),
          }),
        );
        break;
      case 'tool-error':
        if (!c.providerExecuted) break;
        parts.push(
          toolResultPart({
            toolCallId: c.toolCallId,
            name: c.toolName,
            contentJson: jsonString(c.error),
            isError: true,
          }),
        );
        break;
    }
  }

  return parts.length > 0 ? [{ role: 'assistant', parts }] : [];
}

/**
 * Converts an AI SDK provider-format prompt (`LanguageModelV4Prompt`, used by
 * generateObject step events) to observe-otel-genai `Message[]` + `systemPrompt`.
 *
 * The AI SDK puts the call's instructions at the front of this prompt as system
 * messages, one per entry, ahead of the chat history, which can hold system
 * messages of its own. The first `instructionCount` messages are returned as
 * `systemPrompt`; the rest, system messages included, are chat history.
 */
export function mapProviderPrompt(
  prompt: AiProviderMessage[],
  instructionCount = 0,
): {
  messages: Message[];
  systemPrompt?: string[];
} {
  const messages: Message[] = [];
  const systemChunks: string[] = [];
  for (const [i, msg] of prompt.entries()) {
    if (i < instructionCount && msg.role === 'system') {
      if (typeof msg.content === 'string') systemChunks.push(msg.content);
      continue;
    }
    const role = normalizeRole(msg.role);
    if (typeof msg.content === 'string') {
      messages.push({ role, parts: [textPart(msg.content)] });
      continue;
    }
    if (!Array.isArray(msg.content)) continue;
    const parts = mapProviderParts(msg.content);
    if (parts.length > 0) messages.push({ role, parts });
  }
  return {
    messages,
    systemPrompt: systemChunks.length > 0 ? systemChunks : undefined,
  };
}

/**
 * How many system messages an AI SDK `instructions` / `system` value becomes at
 * the front of the provider prompt: one for a string or message, one per entry
 * for a list.
 */
export function instructionCount(instructions: unknown): number {
  if (instructions == null) return 0;
  return Array.isArray(instructions) ? instructions.length : 1;
}

/**
 * The text of an AI SDK `instructions` / `system` value: a string, a
 * `SystemModelMessage`, or a list of them. One entry per system message.
 */
export function systemPromptTexts(instructions: unknown): string[] | undefined {
  const items = Array.isArray(instructions) ? instructions : [instructions];
  const texts: string[] = [];
  for (const item of items) {
    if (typeof item === 'string') {
      texts.push(item);
    } else if (item && typeof item === 'object') {
      const content = (item as { content?: unknown }).content;
      if (typeof content === 'string') texts.push(content);
    }
  }
  return texts.length > 0 ? texts : undefined;
}

/** Converts provider-format content parts to observe-otel-genai `Part[]`. */
export function mapProviderParts(content: AiProviderPart[]): Part[] {
  const parts: Part[] = [];
  for (const c of content) {
    switch (c.type) {
      case 'text':
        if (typeof c.text === 'string') parts.push(textPart(c.text));
        break;
      case 'reasoning':
        if (typeof c.text === 'string') parts.push(thinkingPart(c.text));
        break;
      case 'tool-call':
        parts.push(
          toolCallPart({
            name: c.toolName ?? '',
            id: c.toolCallId,
            inputJson: jsonString(c.input),
          }),
        );
        break;
      case 'tool-result':
        parts.push(
          toolResultPart({
            toolCallId: c.toolCallId,
            name: c.toolName,
            ...unwrapToolOutput(c.output),
          }),
        );
        break;
    }
  }
  return parts;
}

export function normalizeRole(role: string): Message['role'] {
  if (role === 'user' || role === 'assistant' || role === 'tool' || role === 'system') return role;
  return 'user';
}

/**
 * Model messages and prompts wrap a tool's output as `{ type, value }`. Records
 * `value`, the output as the tool returned it. Anything else, such as a denied
 * execution, is recorded as is.
 */
function unwrapToolOutput(
  output: unknown,
): Pick<ToolResult, 'content' | 'contentJson' | 'isError'> {
  const { type, value } = (output ?? {}) as { type?: unknown; value?: unknown };
  switch (type) {
    case 'text':
      return { content: jsonString(value) };
    case 'error-text':
      return { content: jsonString(value), isError: true };
    // Always encoded, so a JSON string value stays a string rather than being parsed.
    case 'json':
    case 'content':
      return { contentJson: JSON.stringify(value) };
    case 'error-json':
      return { contentJson: JSON.stringify(value), isError: true };
    default:
      return { contentJson: jsonString(output) };
  }
}

export function jsonString(value: unknown): string | undefined {
  if (value == null) return undefined;
  if (typeof value === 'string') return value;
  try {
    return JSON.stringify(value);
  } catch {
    return undefined;
  }
}
