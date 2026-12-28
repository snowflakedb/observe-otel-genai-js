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
 * Tests for the Anthropic adapter.
 *
 * Uses a fake Anthropic client to verify mapping of content blocks, stop
 * reasons, and cache-token usage onto our `Generation` shape.
 */

import type Anthropic from '@anthropic-ai/sdk';
import { SpanStatusCode } from '@opentelemetry/api';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import {
  instrumentedMessageCreate,
  withMetadata,
  wrapAnthropic,
} from '../../src/integrations/anthropic/index.js';
import {
  ATTR_PROVIDER_NAME,
  ATTR_REQUEST_MODEL,
  ATTR_REQUEST_REASONING_LEVEL,
  ATTR_RESPONSE_ID,
  ATTR_RESPONSE_MODEL,
  ATTR_USAGE_CACHE_READ_INPUT_TOKENS,
  ATTR_USAGE_CACHE_WRITE_INPUT_TOKENS,
  ATTR_USAGE_INPUT_TOKENS,
  ATTR_USAGE_IS_PARTIAL,
  ATTR_USAGE_OUTPUT_TOKENS,
  ATTR_USAGE_REASONING_TOKENS,
} from '../../src/semconv.js';
import { type Harness, createHarness } from '../_harness.js';

function makeFakeAnthropic(reply: () => Promise<unknown>): Anthropic {
  return {
    messages: {
      create: () => reply(),
    },
  } as unknown as Anthropic;
}

describe('Anthropic adapter — instrumentedMessageCreate', () => {
  let h: Harness;
  beforeEach(() => {
    h = createHarness();
  });
  afterEach(async () => {
    await h.shutdown();
  });

  it('maps Anthropic usage including cache tokens onto Generation', async () => {
    const fake = makeFakeAnthropic(async () => ({
      id: 'msg_01abc',
      model: 'claude-3-5-sonnet-20241022',
      role: 'assistant',
      content: [{ type: 'text', text: 'hi back' }],
      stop_reason: 'end_turn',
      usage: {
        input_tokens: 10,
        output_tokens: 4,
        cache_creation_input_tokens: 100,
        cache_read_input_tokens: 50,
        output_tokens_details: { thinking_tokens: 3 },
      },
    }));

    const out = (await instrumentedMessageCreate(h.client, fake, {
      model: 'claude-3-5-sonnet-20241022',
      max_tokens: 256,
      messages: [{ role: 'user', content: 'hi' }],
    })) as { id: string };

    expect(out.id).toBe('msg_01abc');
    const [span] = h.spans.getFinishedSpans();
    expect(span?.attributes[ATTR_PROVIDER_NAME]).toBe('anthropic');
    expect(span?.attributes[ATTR_REQUEST_MODEL]).toBe('claude-3-5-sonnet-20241022');
    expect(span?.attributes[ATTR_RESPONSE_MODEL]).toBe('claude-3-5-sonnet-20241022');
    expect(span?.attributes[ATTR_RESPONSE_ID]).toBe('msg_01abc');
    expect(span?.attributes[ATTR_USAGE_INPUT_TOKENS]).toBe(10);
    expect(span?.attributes[ATTR_USAGE_OUTPUT_TOKENS]).toBe(4);
    expect(span?.attributes[ATTR_USAGE_CACHE_WRITE_INPUT_TOKENS]).toBe(100);
    expect(span?.attributes[ATTR_USAGE_CACHE_READ_INPUT_TOKENS]).toBe(50);
    expect(span?.attributes[ATTR_USAGE_REASONING_TOKENS]).toBe(3);
    expect(span?.attributes['gen_ai.response.finish_reasons']).toEqual(['end_turn']);
  });

  it('records output_config.effort as the reasoning level', async () => {
    const fake = makeFakeAnthropic(async () => ({
      id: 'msg_effort',
      model: 'claude-opus-4-5',
      role: 'assistant',
      content: [{ type: 'text', text: 'hi back' }],
      stop_reason: 'end_turn',
      usage: { input_tokens: 1, output_tokens: 1 },
    }));

    await instrumentedMessageCreate(h.client, fake, {
      model: 'claude-opus-4-5',
      max_tokens: 256,
      messages: [{ role: 'user', content: 'hi' }],
      output_config: { effort: 'medium' },
    });

    const [span] = h.spans.getFinishedSpans();
    expect(span?.attributes[ATTR_REQUEST_REASONING_LEVEL]).toBe('medium');
  });

  it('captures input + output messages as structured attributes', async () => {
    const fake = makeFakeAnthropic(async () => ({
      id: 'msg_content',
      model: 'claude',
      role: 'assistant',
      content: [{ type: 'text', text: 'hi back' }],
      stop_reason: 'end_turn',
      usage: { input_tokens: 1, output_tokens: 1 },
    }));

    await instrumentedMessageCreate(
      h.client,
      fake,
      { model: 'claude', max_tokens: 16, messages: [{ role: 'user', content: 'hi' }] },
      { contentCapture: 'no_tool_content' },
    );

    const [span] = h.spans.getFinishedSpans();
    const input = JSON.parse(span!.attributes['gen_ai.input.messages'] as string);
    expect(input[0].role).toBe('user');
    expect(input[0].parts[0].content).toBe('hi');
    const output = JSON.parse(span!.attributes['gen_ai.output.messages'] as string);
    expect(output[0].role).toBe('assistant');
    expect(output[0].parts[0].content).toBe('hi back');
  });

  it('records the input messages of a call that fails', async () => {
    const fake = makeFakeAnthropic(async () => {
      throw Object.assign(new Error('overloaded'), { status: 529 });
    });

    await expect(
      instrumentedMessageCreate(
        h.client,
        fake,
        { model: 'claude', max_tokens: 16, messages: [{ role: 'user', content: 'hi' }] },
        { contentCapture: 'no_tool_content' },
      ),
    ).rejects.toThrow('overloaded');

    const [span] = h.spans.getFinishedSpans();
    const input = JSON.parse(span!.attributes['gen_ai.input.messages'] as string);
    expect(input[0].parts[0].content).toBe('hi');
  });

  it('captures system prompt from string', async () => {
    const fake = makeFakeAnthropic(async () => ({
      id: 'msg_sys',
      model: 'claude',
      role: 'assistant',
      content: [{ type: 'text', text: 'ok' }],
      stop_reason: 'end_turn',
      usage: { input_tokens: 1, output_tokens: 1 },
    }));

    await instrumentedMessageCreate(
      h.client,
      fake,
      {
        model: 'claude',
        max_tokens: 10,
        system: 'be helpful',
        messages: [{ role: 'user', content: 'hi' }],
      },
      { contentCapture: 'no_tool_content' },
    );

    const [span] = h.spans.getFinishedSpans();
    const system = JSON.parse(span!.attributes['gen_ai.system_instructions'] as string);
    expect(system).toEqual([{ type: 'text', content: 'be helpful' }]);
  });

  it('keeps each system text block as its own part', async () => {
    const fake = makeFakeAnthropic(async () => ({
      id: 'msg_sys_blocks',
      model: 'claude',
      role: 'assistant',
      content: [{ type: 'text', text: 'ok' }],
      stop_reason: 'end_turn',
      usage: { input_tokens: 1, output_tokens: 1 },
    }));

    await instrumentedMessageCreate(
      h.client,
      fake,
      {
        model: 'claude',
        max_tokens: 10,
        system: [
          { type: 'text', text: 'be helpful' },
          { type: 'text', text: 'be brief' },
        ],
        messages: [{ role: 'user', content: 'hi' }],
      },
      { contentCapture: 'no_tool_content' },
    );

    const [span] = h.spans.getFinishedSpans();
    const system = JSON.parse(span!.attributes['gen_ai.system_instructions'] as string);
    expect(system).toEqual([
      { type: 'text', content: 'be helpful' },
      { type: 'text', content: 'be brief' },
    ]);
  });
});

describe('Anthropic adapter — streaming', () => {
  let h: Harness;
  beforeEach(() => {
    h = createHarness({ contentCaptureMode: 'no_tool_content' });
  });
  afterEach(async () => {
    await h.shutdown();
  });

  it('captures TTFT + maps final usage from message_start/message_delta events', async () => {
    const fake = makeFakeAnthropic(async () => {
      async function* gen() {
        yield {
          type: 'message_start',
          message: {
            id: 'msg_stream_1',
            model: 'claude-stream',
            role: 'assistant',
            content: [],
            stop_reason: null,
            usage: { input_tokens: 12, output_tokens: 0 },
          },
        };
        yield { type: 'content_block_delta', delta: { type: 'text_delta', text: 'hi' } };
        yield {
          type: 'message_delta',
          delta: { stop_reason: 'end_turn' },
          usage: { output_tokens: 1, output_tokens_details: { thinking_tokens: 1 } },
        };
        yield { type: 'message_stop' };
      }
      return gen();
    });

    const wrapped = wrapAnthropic(h.client, fake);
    const stream = (await wrapped.messages.create({
      model: 'claude-stream',
      max_tokens: 16,
      stream: true,
      messages: [{ role: 'user', content: 'hi' }],
    } as any)) as unknown as AsyncIterable<unknown>;

    for await (const _e of stream) {
      /* drain */
    }

    const [span] = h.spans.getFinishedSpans();
    expect(span?.attributes[ATTR_RESPONSE_MODEL]).toBe('claude-stream');
    expect(span?.attributes[ATTR_USAGE_INPUT_TOKENS]).toBe(12);
    expect(span?.attributes[ATTR_USAGE_OUTPUT_TOKENS]).toBe(1);
    expect(span?.attributes[ATTR_USAGE_REASONING_TOKENS]).toBe(1);
    expect(span?.attributes[ATTR_USAGE_IS_PARTIAL]).toBeUndefined();
    expect(span?.attributes['gen_ai.response.finish_reasons']).toEqual(['end_turn']);
    const output = JSON.parse(span!.attributes['gen_ai.output.messages'] as string);
    expect(output[0].parts[0].content).toBe('hi');
  });

  it('leaves out the output count when the caller stops before message_delta', async () => {
    const fake = makeFakeAnthropic(async () => {
      async function* gen() {
        yield {
          type: 'message_start',
          message: {
            id: 'msg_stream_2',
            model: 'claude-stream',
            role: 'assistant',
            content: [],
            stop_reason: null,
            usage: { input_tokens: 12, output_tokens: 1 },
          },
        };
        yield { type: 'content_block_delta', delta: { type: 'text_delta', text: 'hi' } };
        yield {
          type: 'message_delta',
          delta: { stop_reason: 'end_turn' },
          usage: { output_tokens: 5 },
        };
      }
      return gen();
    });

    const wrapped = wrapAnthropic(h.client, fake);
    const stream = (await wrapped.messages.create({
      model: 'claude-stream',
      max_tokens: 16,
      stream: true,
      messages: [{ role: 'user', content: 'hi' }],
    } as any)) as unknown as AsyncIterable<{ type: string }>;

    for await (const e of stream) {
      if (e.type === 'content_block_delta') break;
    }

    const [span] = h.spans.getFinishedSpans();
    expect(span?.status.code).not.toBe(SpanStatusCode.ERROR);
    expect(span?.attributes[ATTR_USAGE_INPUT_TOKENS]).toBe(12);
    expect(span?.attributes[ATTR_USAGE_OUTPUT_TOKENS]).toBeUndefined();
    expect(span?.attributes[ATTR_USAGE_IS_PARTIAL]).toBe(true);
    const output = JSON.parse(span!.attributes['gen_ai.output.messages'] as string);
    expect(output[0].parts[0].content).toBe('hi');
  });
});

describe('Anthropic adapter — wrapAnthropic proxy + withMetadata', () => {
  let h: Harness;
  beforeEach(() => {
    h = createHarness();
  });
  afterEach(async () => {
    await h.shutdown();
  });

  it('propagates agent + conversation metadata to the span', async () => {
    const fake = makeFakeAnthropic(async () => ({
      id: 'msg_meta',
      model: 'claude',
      role: 'assistant',
      content: [{ type: 'text', text: 'ok' }],
      stop_reason: 'end_turn',
      usage: { input_tokens: 1, output_tokens: 1 },
    }));

    const wrapped = wrapAnthropic(h.client, fake);
    await wrapped.messages.create(
      withMetadata(
        {
          model: 'claude',
          max_tokens: 8,
          messages: [{ role: 'user', content: 'hi' }],
        },
        {
          agentName: 'responder',
          conversationId: 'conv-anthropic-1',
          attributes: { 'acme.tenant.id': 't-1' },
        },
      ),
    );

    const [span] = h.spans.getFinishedSpans();
    expect(span?.attributes['gen_ai.agent.name']).toBe('responder');
    expect(span?.attributes['gen_ai.conversation.id']).toBe('conv-anthropic-1');
    expect(span?.attributes['acme.tenant.id']).toBe('t-1');
  });

  it.each([false, true])('passes request options on to the SDK (stream: %s)', async (stream) => {
    const create = vi.fn(async (..._args: unknown[]) =>
      stream ? (async function* () {})() : { id: 'm', model: 'claude', content: [] },
    );
    const wrapped = wrapAnthropic(h.client, { messages: { create } } as unknown as Anthropic);
    const params = { model: 'claude', max_tokens: 8, messages: [], stream };
    const requestOptions = { signal: new AbortController().signal, timeout: 1000 };

    const out = await wrapped.messages.create(params, requestOptions);
    if (stream) for await (const _ of out as AsyncIterable<unknown>);

    expect(create.mock.calls).toEqual([[params, requestOptions]]);
    expect(h.spans.getFinishedSpans()).toHaveLength(1);
  });

  it('keeps per-call metadata when the params object is reused or copied', async () => {
    await h.shutdown();
    h = createHarness({ contentCaptureMode: 'full' });
    const fake = makeFakeAnthropic(async () => ({ id: 'm', model: 'claude', content: [] }));
    const wrapped = wrapAnthropic(h.client, fake);
    const params = withMetadata(
      { model: 'claude', max_tokens: 8, messages: [{ role: 'user' as const, content: 'secret' }] },
      { contentCapture: 'metadata_only' },
    );
    await wrapped.messages.create(params);
    await wrapped.messages.create(params);
    await wrapped.messages.create({ ...params, max_tokens: 9 });

    const spans = h.spans.getFinishedSpans();
    expect(spans).toHaveLength(3);
    for (const span of spans) expect(span.attributes['gen_ai.input.messages']).toBeUndefined();
  });
});
