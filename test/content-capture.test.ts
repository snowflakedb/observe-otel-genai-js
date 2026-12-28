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

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { resolveConfig } from '../src/config.js';
import {
  type ContentCaptureMode,
  DEFAULT_MAX_CONTENT_LENGTH,
  defaultContentCapture,
  resolveContentCaptureMode,
  truncate,
} from '../src/content/capture.js';
import {
  ATTR_INPUT_MESSAGES,
  ATTR_OUTPUT_MESSAGES,
  ATTR_SYSTEM_INSTRUCTIONS,
  ATTR_TOOL_DEFINITIONS,
} from '../src/semconv.js';
import { type Harness, createHarness } from './_harness.js';

describe('content capture: truncation strategies', () => {
  it('returns input verbatim when under maxContentLength', () => {
    const { text, truncated } = truncate('short', 100);
    expect(text).toBe('short');
    expect(truncated).toBe(false);
  });

  it('middle strategy keeps head + tail with a marker', () => {
    const input = `${'a'.repeat(50)}BBB${'c'.repeat(50)}`;
    const { text, truncated, truncationStrategy } = truncate(input, 60, 'middle');
    expect(truncated).toBe(true);
    expect(truncationStrategy).toBe('middle');
    expect(text).toContain('...[truncated');
    expect(text.length).toBeLessThanOrEqual(70);
  });

  it('end strategy keeps the head and trims the tail', () => {
    const { text } = truncate('a'.repeat(200), 40, 'end');
    expect(text.length).toBeLessThanOrEqual(40);
    expect(text.endsWith('...')).toBe(true);
  });

  it('head_tail strategy keeps both edges', () => {
    const input = `${'X'.repeat(20)}${'Y'.repeat(80)}${'Z'.repeat(20)}`;
    const { text, truncated } = truncate(input, 80, 'head_tail');
    expect(truncated).toBe(true);
    expect(text).toContain('...[truncated');
  });
});

describe('content capture mode resolution', () => {
  it('per-call value wins over context and client default', () => {
    expect(resolveContentCaptureMode('metadata_only', 'full', 'no_tool_content')).toBe(
      'metadata_only',
    );
  });
  it('context wins over client default when per-call is default', () => {
    expect(resolveContentCaptureMode('default', 'full', 'no_tool_content')).toBe('full');
  });
  it('default mode falls through to metadata_only', () => {
    expect(resolveContentCaptureMode('default', undefined, 'default')).toBe('metadata_only');
  });

  const unknown = ['', 'metadata-only', 'FULL', 'toString'] as unknown as ContentCaptureMode[];

  it.each(unknown)('an unknown client mode %j means metadata_only', (mode) => {
    expect(resolveContentCaptureMode(undefined, undefined, mode)).toBe('metadata_only');
  });

  it('an unknown per-call or context mode does not fall through to a wider one', () => {
    const typo = 'metadata-only' as ContentCaptureMode;
    expect(resolveContentCaptureMode(typo, 'full', 'full')).toBe('metadata_only');
    expect(resolveContentCaptureMode(undefined, typo, 'full')).toBe('metadata_only');
  });

  it.each(unknown)('resolveConfig warns about an unknown mode %j', (mode) => {
    const warn = vi.fn();
    resolveConfig({ contentCaptureMode: mode, logger: { warn } });
    expect(warn).toHaveBeenCalledOnce();
  });

  it('resolveConfig does not warn about a known or unset mode', () => {
    const warn = vi.fn();
    resolveConfig({ contentCaptureMode: 'allow_list', logger: { warn } });
    resolveConfig({ logger: { warn } });
    expect(warn).not.toHaveBeenCalled();
  });

  it('records no content when the client mode is unknown', async () => {
    const h = createHarness({ contentCaptureMode: 'metadata-only' as ContentCaptureMode });
    const rec = h.client.startToolExecution({ toolName: 'lookup' });
    rec.setResult({ arguments: { q: 'secret' }, result: 'secret' });
    rec.setExecError(new Error('secret'));
    await rec.end();
    expect(
      JSON.stringify(h.spans.getFinishedSpans().map((s) => [s.attributes, s.status, s.events])),
    ).not.toContain('secret');
    await h.shutdown();
  });
});

describe('content on span attributes', () => {
  let h: Harness;
  beforeEach(() => {
    h = createHarness({ contentCaptureMode: 'full' });
  });
  afterEach(async () => {
    await h.shutdown();
  });

  it('emits structured gen_ai.input/output.messages as JSON strings (no events)', async () => {
    const rec = h.client.startGeneration({
      model: { provider: 'openai', name: 'gpt-4o' },
      systemPrompt: 'You are helpful',
    });
    rec.setResult({
      input: [{ role: 'user', parts: [{ kind: 'text', text: 'hi there' }] }],
      output: [{ role: 'assistant', parts: [{ kind: 'text', text: 'hello!' }] }],
      stopReason: 'stop',
    });
    await rec.end();

    const [span] = h.spans.getFinishedSpans();
    expect(span!.events.length).toBe(0);

    const input = JSON.parse(span!.attributes[ATTR_INPUT_MESSAGES] as string);
    expect(input).toEqual([{ role: 'user', parts: [{ type: 'text', content: 'hi there' }] }]);

    const output = JSON.parse(span!.attributes[ATTR_OUTPUT_MESSAGES] as string);
    expect(output).toEqual([
      { role: 'assistant', parts: [{ type: 'text', content: 'hello!' }], finish_reason: 'stop' },
    ]);

    const system = JSON.parse(span!.attributes[ATTR_SYSTEM_INSTRUCTIONS] as string);
    expect(system).toEqual([{ type: 'text', content: 'You are helpful' }]);
  });

  const overDefaultCap = 'X'.repeat(DEFAULT_MAX_CONTENT_LENGTH + 1);

  it('trims content longer than the default cap', async () => {
    const rec = h.client.startGeneration({ model: { provider: 'p', name: 'm' } });
    rec.setResult({ input: [{ role: 'user', parts: [{ kind: 'text', text: overDefaultCap }] }] });
    await rec.end();

    const [span] = h.spans.getFinishedSpans();
    const raw = span!.attributes[ATTR_INPUT_MESSAGES] as string;
    expect(raw.length).toBeLessThanOrEqual(DEFAULT_MAX_CONTENT_LENGTH);
    expect(JSON.parse(raw)[0].role).toBe('user');
    expect(span!.attributes[`${ATTR_INPUT_MESSAGES}.truncated`]).toBe(true);
  });

  it('keeps the default cap when only other capture fields are set', () => {
    const config = resolveConfig({ contentCapture: { truncationStrategy: 'end' } });
    expect(config.contentCapture.maxContentLength).toBe(DEFAULT_MAX_CONTENT_LENGTH);
  });

  it.each([0, Number.POSITIVE_INFINITY])('maxContentLength %s turns the cap off', async (cap) => {
    await h.shutdown();
    h = createHarness({ contentCaptureMode: 'full', contentCapture: { maxContentLength: cap } });

    const rec = h.client.startGeneration({ model: { provider: 'p', name: 'm' } });
    rec.setResult({ input: [{ role: 'user', parts: [{ kind: 'text', text: overDefaultCap }] }] });
    await rec.end();

    const [span] = h.spans.getFinishedSpans();
    const parsed = JSON.parse(span!.attributes[ATTR_INPUT_MESSAGES] as string);
    expect(parsed[0].parts[0].content).toBe(overDefaultCap);
    expect(span!.attributes[`${ATTR_INPUT_MESSAGES}.truncated`]).toBeUndefined();
  });

  it('leaf-trims oversized content to fit a finite cap while staying valid JSON', async () => {
    await h.shutdown();
    h = createHarness({
      contentCaptureMode: 'full',
      contentCapture: { ...defaultContentCapture(), maxContentLength: 200 },
    });

    const long = 'X'.repeat(500);
    const rec = h.client.startGeneration({ model: { provider: 'p', name: 'm' } });
    rec.setResult({
      input: [{ role: 'user', parts: [{ kind: 'text', text: long }] }],
    });
    await rec.end();

    const [span] = h.spans.getFinishedSpans();
    const raw = span!.attributes[ATTR_INPUT_MESSAGES] as string;
    expect(raw.length).toBeLessThanOrEqual(200);
    // Still valid JSON with the message structure intact.
    const parsed = JSON.parse(raw);
    expect(parsed[0].role).toBe('user');
    expect(parsed[0].parts[0].type).toBe('text');
    expect(parsed[0].parts[0].content.length).toBeLessThan(500);
    expect(span!.attributes[`${ATTR_INPUT_MESSAGES}.truncated`]).toBe(true);
    expect(span!.attributes[`${ATTR_INPUT_MESSAGES}.original_size_bytes`]).toBeGreaterThan(500);
  });

  it('trims a very long list of short messages without blocking', async () => {
    await h.shutdown();
    h = createHarness({ contentCaptureMode: 'full' });
    const count = 30_000;
    const rec = h.client.startGeneration({ model: { provider: 'openai', name: 'm' } });
    rec.setResult({
      input: Array.from({ length: count }, () => ({
        role: 'user' as const,
        parts: [{ kind: 'text' as const, text: 'hi' }],
      })),
    });
    const startedAt = performance.now();
    await rec.end();
    // Takes about 0.2 s. Encoding the whole list again for each dropped message
    // took over 40 s.
    expect(performance.now() - startedAt).toBeLessThan(5_000);

    const [span] = h.spans.getFinishedSpans();
    const encoded = span!.attributes[ATTR_INPUT_MESSAGES] as string;
    expect(encoded.length).toBeLessThanOrEqual(DEFAULT_MAX_CONTENT_LENGTH);
    const kept = JSON.parse(encoded) as unknown[];
    expect(kept.length).toBeGreaterThan(0);
    expect(kept.length).toBeLessThan(count);
    // One more message would not have fit.
    const messageLength = JSON.stringify(kept[0]).length + 1;
    expect(encoded.length + messageLength).toBeGreaterThan(DEFAULT_MAX_CONTENT_LENGTH);
    expect(span!.attributes[`${ATTR_INPUT_MESSAGES}.truncated`]).toBe(true);
  }, 60_000);

  it('drops the parameters schema but keeps type, name and description when that fits', async () => {
    // Tier 1: shed the large optional schema wholesale (never keyword-mutated)
    // and keep the smaller description alongside the required type + name.
    await h.shutdown();
    h = createHarness({
      contentCaptureMode: 'full',
      contentCapture: { ...defaultContentCapture(), maxContentLength: 120 },
    });

    const bigSchema = {
      type: 'object',
      properties: Object.fromEntries(
        Array.from({ length: 20 }, (_, i) => [`field_${i}`, { type: 'string' }]),
      ),
    };
    const rec = h.client.startGeneration({
      model: { provider: 'p', name: 'm' },
      tools: [
        {
          name: 'lookup',
          type: 'function',
          description: 'Look up a value',
          inputSchemaJson: JSON.stringify(bigSchema),
        },
      ],
    });
    rec.setResult({ input: [{ role: 'user', parts: [{ kind: 'text', text: 'hi' }] }] });
    await rec.end();

    const [span] = h.spans.getFinishedSpans();
    const raw = span!.attributes[ATTR_TOOL_DEFINITIONS] as string;
    expect(raw.length).toBeLessThanOrEqual(120);

    const parsed = JSON.parse(raw);
    expect(parsed).toEqual([{ type: 'function', name: 'lookup', description: 'Look up a value' }]);
    // The schema is dropped as a whole — no corrupted keywords leak through.
    expect(raw).not.toContain('"type":"…"');
    expect(raw).not.toContain('field_');
    expect(span!.attributes[`${ATTR_TOOL_DEFINITIONS}.truncated`]).toBe(true);
    expect(span!.attributes[`${ATTR_TOOL_DEFINITIONS}.original_size_bytes`]).toBeGreaterThan(120);
  });

  it('drops both schema and description down to type + name when neither fits', async () => {
    // Tier 2: an oversized description is dropped wholesale (not trimmed in
    // place), leaving the schema-required type + name.
    await h.shutdown();
    h = createHarness({
      contentCaptureMode: 'full',
      contentCapture: { ...defaultContentCapture(), maxContentLength: 60 },
    });

    const rec = h.client.startGeneration({
      model: { provider: 'p', name: 'm' },
      tools: [
        {
          name: 'get_weather',
          type: 'function',
          description: 'D'.repeat(500),
          inputSchemaJson: JSON.stringify({
            type: 'object',
            properties: { city: { type: 'string' } },
          }),
        },
      ],
    });
    rec.setResult({ input: [{ role: 'user', parts: [{ kind: 'text', text: 'hi' }] }] });
    await rec.end();

    const [span] = h.spans.getFinishedSpans();
    const raw = span!.attributes[ATTR_TOOL_DEFINITIONS] as string;
    expect(raw.length).toBeLessThanOrEqual(60);
    expect(JSON.parse(raw)).toEqual([{ type: 'function', name: 'get_weather' }]);
    expect(span!.attributes[`${ATTR_TOOL_DEFINITIONS}.truncated`]).toBe(true);
  });

  it('drops whole definitions as a last resort, keeping the survivors valid', async () => {
    // Tier 3: when even type + name for every tool overflows, drop whole
    // definitions from the end; each survivor stays a valid { type, name }.
    await h.shutdown();
    h = createHarness({
      contentCaptureMode: 'full',
      contentCapture: { ...defaultContentCapture(), maxContentLength: 45 },
    });

    const rec = h.client.startGeneration({
      model: { provider: 'p', name: 'm' },
      tools: [
        { name: 'alpha', type: 'function' },
        { name: 'bravo', type: 'function' },
        { name: 'charlie', type: 'function' },
      ],
    });
    rec.setResult({ input: [{ role: 'user', parts: [{ kind: 'text', text: 'hi' }] }] });
    await rec.end();

    const [span] = h.spans.getFinishedSpans();
    const raw = span!.attributes[ATTR_TOOL_DEFINITIONS] as string;
    expect(raw.length).toBeLessThanOrEqual(45);
    const parsed = JSON.parse(raw);
    expect(parsed.length).toBeGreaterThanOrEqual(1);
    expect(parsed.length).toBeLessThan(3);
    for (const d of parsed) {
      expect(d.type).toBe('function');
      expect(typeof d.name).toBe('string');
    }
    expect(span!.attributes[`${ATTR_TOOL_DEFINITIONS}.truncated`]).toBe(true);
  });

  it('omits gen_ai.tool.definitions entirely when even an empty array exceeds the cap', async () => {
    // A cap of 1 cannot hold "[]" (2 chars); the attribute must be omitted
    // rather than emitting a value over the documented maximum.
    await h.shutdown();
    h = createHarness({
      contentCaptureMode: 'full',
      contentCapture: { ...defaultContentCapture(), maxContentLength: 1 },
    });

    const rec = h.client.startGeneration({
      model: { provider: 'p', name: 'm' },
      tools: [{ name: 'get_weather', type: 'function', description: 'D'.repeat(50) }],
    });
    rec.setResult({ input: [{ role: 'user', parts: [{ kind: 'text', text: 'hi' }] }] });
    await rec.end();

    const [span] = h.spans.getFinishedSpans();
    expect(span!.attributes[ATTR_TOOL_DEFINITIONS]).toBeUndefined();
    expect(span!.attributes[`${ATTR_TOOL_DEFINITIONS}.truncated`]).toBeUndefined();
    expect(span!.attributes[`${ATTR_TOOL_DEFINITIONS}.original_size_bytes`]).toBeUndefined();
  });

  it('strips all content under metadata_only', async () => {
    await h.shutdown();
    h = createHarness({ contentCaptureMode: 'metadata_only' });
    const rec = h.client.startGeneration({ model: { provider: 'p', name: 'm' } });
    rec.setResult({
      input: [{ role: 'user', parts: [{ kind: 'text', text: 'secret prompt' }] }],
    });
    await rec.end();

    const [span] = h.spans.getFinishedSpans();
    expect(span!.attributes[ATTR_INPUT_MESSAGES]).toBeUndefined();
  });
});
