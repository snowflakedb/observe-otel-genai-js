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
 * Anthropic SDK adapter.
 *
 * Wraps `messages.create` (sync + streaming). Maps Anthropic-specific fields:
 *  - `usage.cache_creation_input_tokens` / `usage.cache_read_input_tokens`
 *  - `stop_reason` / `stop_sequence`
 *  - Content blocks: `text`, `thinking`, `tool_use`, `tool_result`
 *
 * Mirrors the OpenAI adapter's two entry points: a proxy (`wrapAnthropic`) and
 * per-method helpers (`instrumentedMessageCreate`). Metadata attaches via the
 * `withMetadata(params, options)` helper.
 */

import type Anthropic from '@anthropic-ai/sdk';

import type { Client } from '../../client.js';
import type { GenerationStart } from '../../models/generation.js';
import type { Message, Part } from '../../models/message.js';
import { textPart, thinkingPart, toolCallPart } from '../../models/message.js';
import { ATTR_USAGE_IS_PARTIAL, OP_CHAT } from '../../semconv.js';
import {
  type AnthropicBlock as AntBlock,
  type AnthropicMessageParam as AntMessageParam,
  blockToParts,
} from '../_common/anthropic-blocks.js';
import {
  type AdapterCallOptions,
  callerAttributesFromOptions,
  createMetadataAccessor,
  identityFieldsFromOptions,
} from '../_common/metadata.js';
import { wrapProviderStream } from '../_common/stream.js';

export type AnthropicAdapterOptions = AdapterCallOptions;

const accessor = createMetadataAccessor<AnthropicAdapterOptions>(
  '@snowflake/observe-otel-genai/anthropic-metadata',
);
export const withMetadata = accessor.withMetadata;
const readMetadata = accessor.readMetadata;
const resolveParams = accessor.resolveParams;

// -----------------------------------------------------------------------------
// messages.create
// -----------------------------------------------------------------------------

type MessageCreateParams = Anthropic.Messages.MessageCreateParams;
type AnthropicMessage = Anthropic.Messages.Message;

export async function instrumentedMessageCreate(
  client: Client,
  anthropic: Anthropic,
  params: MessageCreateParams,
  options: AnthropicAdapterOptions = {},
): Promise<AnthropicMessage | AsyncIterable<unknown>> {
  const resolved = resolveParams(params, options);
  return runMessageCreate(client, anthropic, resolved.params, resolved.options);
}

async function runMessageCreate(
  client: Client,
  anthropic: Anthropic,
  params: MessageCreateParams,
  options: AnthropicAdapterOptions,
  rest: unknown[] = [],
): Promise<AnthropicMessage | AsyncIterable<unknown>> {
  const create = (): unknown =>
    (anthropic.messages.create as (...a: unknown[]) => unknown).call(
      anthropic.messages,
      params,
      ...rest,
    );
  const isStream = (params as { stream?: boolean }).stream === true;
  const seed: GenerationStart = {
    model: { provider: 'anthropic', name: params.model },
    operationName: OP_CHAT,
    maxTokens: params.max_tokens,
    temperature: params.temperature ?? undefined,
    topP: params.top_p ?? undefined,
    stopSequences: params.stop_sequences,
    reasoningLevel: params.output_config?.effort ?? undefined,
    systemPrompt:
      typeof params.system === 'string'
        ? params.system
        : extractSystemText(params.system as unknown[]),
    ...identityFieldsFromOptions(options),
    contentCapture: options.contentCapture,
    ...callerAttributesFromOptions(options),
    tags: options.tags,
    metadata: options.metadata,
    parentGenerationIds: options.parentGenerationIds,
  };

  if (isStream) {
    const rec = client.startStreamingGeneration(seed);
    rec.setResult({ input: mapAnthropicInput(params.messages) });
    let firstTokenSeen = false;
    let finalUsage: AnthropicUsageShape | undefined;
    let hasFinalUsage = false;
    let finalModel: string | undefined;
    let finalStopReason: string | undefined;
    let finalId: string | undefined;
    const blockAcc = new Map<number, AntBlockAcc>();

    let stream: AsyncIterable<Record<string, unknown>>;
    try {
      stream = (await create()) as AsyncIterable<Record<string, unknown>>;
    } catch (err) {
      rec.setCallError(err);
      await rec.end();
      throw err;
    }

    return wrapProviderStream<typeof stream, Record<string, unknown>>(stream, {
      onChunk: (event) => {
        const t = event.type as string | undefined;
        // TTFT = first content token, not the `message_start` metadata event.
        if (!firstTokenSeen && (t === 'content_block_start' || t === 'content_block_delta')) {
          firstTokenSeen = true;
          rec.setFirstTokenAt(Date.now());
        }
        if (t === 'message_start') {
          const msg = (event as { message?: AnthropicMessage }).message;
          if (msg) {
            finalId = msg.id;
            finalModel = msg.model;
            finalUsage = msg.usage as unknown as AnthropicUsageShape;
          }
        }
        if (t === 'content_block_start') {
          const idx = (event as { index?: number }).index ?? 0;
          const cb = (event as { content_block?: AntBlock }).content_block;
          blockAcc.set(idx, {
            type: cb?.type,
            text: '',
            thinking: '',
            toolId: cb?.id,
            toolName: cb?.name,
            toolJson: '',
          });
        }
        if (t === 'content_block_delta') {
          const idx = (event as { index?: number }).index ?? 0;
          const d = (event as { delta?: AntStreamDelta }).delta;
          const entry = blockAcc.get(idx) ?? { text: '', thinking: '', toolJson: '' };
          if (d?.type === 'text_delta' && typeof d.text === 'string') {
            entry.text += d.text;
            entry.type ??= 'text';
          } else if (d?.type === 'input_json_delta' && typeof d.partial_json === 'string') {
            entry.toolJson += d.partial_json;
            entry.type ??= 'tool_use';
          } else if (d?.type === 'thinking_delta' && typeof d.thinking === 'string') {
            entry.thinking += d.thinking;
            entry.type ??= 'thinking';
          }
          blockAcc.set(idx, entry);
        }
        if (t === 'message_delta') {
          const delta = (event as { delta?: { stop_reason?: string } }).delta;
          if (delta?.stop_reason) finalStopReason = delta.stop_reason;
          const usage = (event as { usage?: AnthropicUsageShape }).usage;
          if (usage) {
            finalUsage = { ...finalUsage, ...usage };
            hasFinalUsage = true;
          }
        }
      },
      onComplete: async () => {
        // A caller that stops before message_delta has only message_start's usage,
        // whose output count is taken as the reply starts, so it is left out rather
        // than reported low.
        const partial = !hasFinalUsage;
        const usage =
          partial && finalUsage ? { ...finalUsage, output_tokens: undefined } : finalUsage;
        rec.setResult({
          responseId: finalId,
          responseModel: finalModel,
          stopReason: finalStopReason,
          usage: mapAnthropicUsage(usage),
          output: buildAnthropicStreamOutput(blockAcc),
        });
        if (partial) rec.setAttributes({ [ATTR_USAGE_IS_PARTIAL]: true });
        await rec.end();
      },
      onError: async (err) => {
        rec.setCallError(err);
        await rec.end();
      },
      onAbandoned: async () => {
        rec.setCallError(new Error('anthropic stream was never consumed'));
        await rec.end();
      },
    });
  }

  await using rec = client.startGeneration(seed);
  rec.setResult({ input: mapAnthropicInput(params.messages) });
  try {
    const result = (await create()) as AnthropicMessage;
    rec.setResult({
      responseId: result.id,
      responseModel: result.model,
      stopReason: result.stop_reason ?? undefined,
      usage: mapAnthropicUsage(result.usage as unknown as AnthropicUsageShape),
      output: mapAnthropicOutput((result as { content?: unknown }).content),
    });
    return result;
  } catch (err) {
    rec.setCallError(err);
    throw err;
  }
}

// -----------------------------------------------------------------------------
// wrapAnthropic(client) — auto-instrument proxy
// -----------------------------------------------------------------------------

/**
 * Returns a Proxy around `anthropic` that auto-instruments `messages.create`.
 */
export function wrapAnthropic<T extends Anthropic>(client: Client, anthropic: T): T {
  return new Proxy(anthropic, {
    get(target, prop, receiver) {
      const value = Reflect.get(target, prop, receiver);
      if (prop === 'messages') return wrapMessages(client, anthropic, value);
      return value;
    },
  });
}

function wrapMessages(client: Client, anthropic: Anthropic, messages: unknown) {
  return new Proxy(messages as object, {
    get(target, prop, receiver) {
      const value = Reflect.get(target, prop, receiver);
      if (prop === 'create') {
        // `rest` is the SDK's request options: `signal`, `timeout`, `headers`, `maxRetries`.
        return (params: MessageCreateParams, ...rest: unknown[]) =>
          runMessageCreate(client, anthropic, params, readMetadata(params), rest);
      }
      return typeof value === 'function' ? value.bind(target) : value;
    },
  });
}

// -----------------------------------------------------------------------------
// Helpers
// -----------------------------------------------------------------------------

interface AnthropicUsageShape {
  input_tokens?: number;
  output_tokens?: number;
  cache_creation_input_tokens?: number;
  cache_read_input_tokens?: number;
  output_tokens_details?: { thinking_tokens?: number } | null;
}

function mapAnthropicUsage(usage: AnthropicUsageShape | undefined) {
  if (!usage) return undefined;
  return {
    inputTokens: usage.input_tokens,
    outputTokens: usage.output_tokens,
    cacheWriteInputTokens: usage.cache_creation_input_tokens,
    cacheReadInputTokens: usage.cache_read_input_tokens,
    reasoningTokens: usage.output_tokens_details?.thinking_tokens,
  };
}

function extractSystemText(blocks: unknown[] | undefined): string[] | undefined {
  if (!Array.isArray(blocks)) return undefined;
  const out: string[] = [];
  for (const b of blocks) {
    if (b && typeof b === 'object') {
      const block = b as { type?: string; text?: string };
      if (block.type === 'text' && typeof block.text === 'string') out.push(block.text);
    }
  }
  return out.length ? out : undefined;
}

// -----------------------------------------------------------------------------
// Content mapping (Anthropic messages/blocks -> observe-otel-genai Message[])
//
// System instructions ride on the separate `system` param (-> systemPrompt ->
// gen_ai.system_instructions), so they are not part of this message mapping.
// Image/document blocks are not modeled and are skipped.
// -----------------------------------------------------------------------------

interface AntStreamDelta {
  type?: string;
  text?: string;
  partial_json?: string;
  thinking?: string;
}
interface AntBlockAcc {
  type?: string;
  text: string;
  thinking: string;
  toolId?: string;
  toolName?: string;
  toolJson: string;
}

/** Maps an Anthropic `messages` array (request side) to `Message[]`. */
function mapAnthropicInput(messages: unknown): Message[] {
  if (!Array.isArray(messages)) return [];
  const out: Message[] = [];
  for (const raw of messages as AntMessageParam[]) {
    if (!raw || typeof raw !== 'object') continue;
    const role = raw.role === 'assistant' ? 'assistant' : 'user';
    const parts: Part[] = [];
    if (typeof raw.content === 'string') {
      if (raw.content) parts.push(textPart(raw.content));
    } else if (Array.isArray(raw.content)) {
      for (const b of raw.content) parts.push(...blockToParts(b));
    }
    if (parts.length > 0) out.push({ role, parts });
  }
  return out;
}

/** Maps an Anthropic response `content` array to a single assistant `Message`. */
function mapAnthropicOutput(content: unknown): Message[] {
  if (!Array.isArray(content)) return [];
  const parts: Part[] = [];
  for (const b of content as AntBlock[]) parts.push(...blockToParts(b));
  if (parts.length === 0) return [];
  return [{ role: 'assistant', parts }];
}

function buildAnthropicStreamOutput(blocks: Map<number, AntBlockAcc>): Message[] {
  const parts: Part[] = [];
  for (const [, b] of [...blocks.entries()].sort((a, c) => a[0] - c[0])) {
    if (b.type === 'text' && b.text) parts.push(textPart(b.text));
    else if (b.type === 'thinking' && b.thinking) parts.push(thinkingPart(b.thinking));
    else if (b.type === 'tool_use')
      parts.push(
        toolCallPart({ name: b.toolName ?? '', id: b.toolId, inputJson: b.toolJson || undefined }),
      );
  }
  if (parts.length === 0) return [];
  return [{ role: 'assistant', parts }];
}
