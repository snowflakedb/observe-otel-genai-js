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
 * `no_tool_content` keeps tool and retriever error text off every span it reaches.
 */

import type { ReadableSpan } from '@opentelemetry/sdk-trace-base';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';

import { type Harness, createHarness } from './_harness.js';

const SECRET = 'no row for ssn 123-45-6789';

describe('error text under no_tool_content', () => {
  let h: Harness;
  beforeEach(() => {
    h = createHarness({ contentCaptureMode: 'no_tool_content' });
  });
  afterEach(async () => {
    await h.shutdown();
  });

  const exported = (span: ReadableSpan) =>
    JSON.stringify([span.attributes, span.status, span.events]);

  /** Runs a failing tool inside a workflow and an agent; `rethrow` maps the error on its way up. */
  async function failInTool(thrown: unknown, rethrow: (err: unknown) => unknown = (err) => err) {
    await expect(
      h.client.invokeWorkflow({ workflowName: 'wf' }, () =>
        h.client.invokeAgent({ agentName: 'agent' }, async () => {
          const tool = h.client.startToolExecution({ toolName: 'lookup' });
          tool.setExecError(thrown);
          await tool.end();
          throw rethrow(thrown);
        }),
      ),
    ).rejects.toBeDefined();
    const spans = h.spans.getFinishedSpans();
    expect(spans).toHaveLength(3);
    return spans;
  }

  it('leaves the text off the tool span and every span the error reaches', async () => {
    for (const span of await failInTool(Object.assign(new Error(SECRET), { status: 429 }))) {
      expect(exported(span)).not.toContain(SECRET);
      expect(span.events).toHaveLength(0);
      expect(span.status.message).toBe('rate_limit');
      expect(span.attributes['error.type']).toBeTruthy();
      expect(span.attributes['error.category']).toBe('rate_limit');
    }
  });

  it('recognizes a tool error through a cause chain', async () => {
    const spans = await failInTool(
      new Error(SECRET),
      (err) => new Error(`step failed: ${SECRET}`, { cause: err }),
    );
    for (const span of spans) expect(exported(span)).not.toContain(SECRET);
  });

  it('survives a circular cause chain', async () => {
    const loop = new Error('loop') as Error & { cause?: unknown };
    loop.cause = loop;
    const rec = h.client.invokeAgent({ agentName: 'agent' });
    rec.setError(loop);
    await rec.end();
    expect(h.spans.getFinishedSpans()[0]?.status.message).toBe('loop');
  });

  it('keeps the text of an outer error that cut a tool short', async () => {
    const err = new Error('stream closed');
    const agent = h.client.invokeAgent({ agentName: 'agent' });
    const tool = h.client.startToolExecution({ toolName: 'lookup' });
    tool.setEnclosingError(err);
    await tool.end();
    agent.setError(err);
    await agent.end();
    const [toolSpan, agentSpan] = h.spans.getFinishedSpans();
    expect(toolSpan?.status.message).toBe('sdk_error');
    expect(agentSpan?.status.message).toBe('stream closed');
  });

  it('leaves a thrown string off the tool span', async () => {
    const rec = h.client.startToolExecution({ toolName: 'lookup' });
    rec.setExecError(SECRET);
    await rec.end();
    expect(exported(h.spans.getFinishedSpans()[0]!)).not.toContain(SECRET);
  });

  it('leaves retriever error text off the retrieval span', async () => {
    const rec = h.client.startRetrieval({ queryText: SECRET });
    rec.setCallError(new Error(`bad query: ${SECRET}`));
    await rec.end();
    expect(exported(h.spans.getFinishedSpans()[0]!)).not.toContain(SECRET);
  });

  it('keeps the text of an error that did not come from a tool', async () => {
    const rec = h.client.startGeneration({ model: { provider: 'openai', name: 'gpt-4o' } });
    rec.setCallError(new Error('model is overloaded'));
    await rec.end();
    const [span] = h.spans.getFinishedSpans();
    expect(span?.status.message).toBe('model is overloaded');
    expect(span?.events).toHaveLength(1);
  });

  it('keeps tool error text under full', async () => {
    await h.shutdown();
    h = createHarness({ contentCaptureMode: 'full' });
    for (const span of await failInTool(new Error(SECRET))) {
      expect(span.status.message).toBe(SECRET);
    }
  });
});
