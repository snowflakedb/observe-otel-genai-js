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

import type { Attributes } from '@opentelemetry/api';
import { afterEach, describe, expect, it } from 'vitest';
import type { Client } from '../src/client.js';
import type { ClientConfig } from '../src/config.js';
import type { CallerAttributes } from '../src/index.js';
import {
  METRIC_INVOKE_WORKFLOW_DURATION,
  METRIC_OPERATION_DURATION,
  METRIC_TIME_TO_FIRST_TOKEN,
  METRIC_TOKEN_USAGE,
  METRIC_TOOL_CALLS_PER_OPERATION,
  METRIC_TOOL_EXECUTION_DURATION,
} from '../src/semconv.js';
import { type Harness, createHarness } from './_harness.js';

const MODEL = { provider: 'openai', name: 'gpt-4o' };
const ATTRIBUTES = { 'acme.tenant.id': 't-1', 'acme.feature': 'chat', 'acme.retries': 2 };
const METRIC_ATTRIBUTES = { 'acme.tier': 'pro' };

/** Starts and ends one span of every kind, each with the same caller attributes. */
async function driveEverySpanKind(
  client: Client,
  given: CallerAttributes = { attributes: ATTRIBUTES, metricAttributes: METRIC_ATTRIBUTES },
) {
  const generation = client.startStreamingGeneration({ model: MODEL, ...given });
  generation.setResult({ usage: { inputTokens: 3, outputTokens: 4 } });
  generation.setTimeToFirstToken(0.1);
  await generation.end();
  await client.startGeneration({ model: MODEL, ...given }).end();
  await client.startEmbedding({ model: MODEL, ...given }).end();
  await client.startToolExecution({ toolName: 'search', ...given }).end();
  await client.startRetrieval({ dataSourceId: 'kb', ...given }).end();
  await client.invokeAgent({ agentName: 'planner', ...given }).end();
  await client.invokeWorkflow({ workflowName: 'rag', ...given }).end();
  await client.createAgent({ agentName: 'planner', ...given }).end();
}

/** Every data point of every metric, with the metric's name. */
async function dataPoints(h: Harness): Promise<{ name: string; attributes: Attributes }[]> {
  const out: { name: string; attributes: Attributes }[] = [];
  for (const rm of await h.collectMetrics()) {
    for (const sm of rm.scopeMetrics) {
      for (const metric of sm.metrics) {
        for (const point of metric.dataPoints) {
          out.push({ name: metric.descriptor.name, attributes: point.attributes });
        }
      }
    }
  }
  return out;
}

describe('caller attributes', () => {
  let h: Harness | undefined;
  afterEach(async () => {
    await h?.shutdown();
    h = undefined;
  });

  function harness(config?: ClientConfig): Harness {
    h = createHarness(config);
    return h;
  }

  it('writes attributes on every span kind and metricAttributes on none', async () => {
    const { client, spans } = harness();
    await driveEverySpanKind(client);

    const finished = spans.getFinishedSpans();
    expect(finished).toHaveLength(8);
    for (const span of finished) {
      expect(span.attributes, span.name).toMatchObject(ATTRIBUTES);
      expect(span.attributes, span.name).not.toHaveProperty('acme.tier');
    }
  });

  it('adds metricAttributes to every metric data point and attributes to none', async () => {
    const h = harness();
    await driveEverySpanKind(h.client);

    const points = await dataPoints(h);
    expect(new Set(points.map((p) => p.name))).toEqual(
      new Set([
        METRIC_OPERATION_DURATION,
        METRIC_TOKEN_USAGE,
        METRIC_TIME_TO_FIRST_TOKEN,
        METRIC_TOOL_CALLS_PER_OPERATION,
        METRIC_TOOL_EXECUTION_DURATION,
        METRIC_INVOKE_WORKFLOW_DURATION,
      ]),
    );
    for (const { name, attributes } of points) {
      expect(attributes, name).toMatchObject(METRIC_ATTRIBUTES);
      expect(attributes, name).not.toHaveProperty('acme.tenant.id');
    }
  });

  it('wins over the library value for a key, except error.type', async () => {
    const h = harness();
    const rec = h.client.startGeneration({
      model: MODEL,
      attributes: { 'gen_ai.request.model': 'span-model', 'error.type': 'mine' },
      metricAttributes: {
        'gen_ai.request.model': 'metric-model',
        'error.type': 'mine',
        'gen_ai.token.type': 'mine',
      },
    });
    rec.setResult({ usage: { inputTokens: 1 } });
    rec.setCallError(new Error('boom'));
    await rec.end();

    const [span] = h.spans.getFinishedSpans();
    expect(span!.attributes['gen_ai.request.model']).toBe('span-model');
    expect(span!.attributes['error.type']).toBe('provider_call_error');

    const points = await dataPoints(h);
    const duration = points.find((p) => p.name === METRIC_OPERATION_DURATION);
    expect(duration?.attributes['gen_ai.request.model']).toBe('metric-model');
    expect(duration?.attributes['error.type']).toBe('provider_call_error');
    const tokens = points.find((p) => p.name === METRIC_TOKEN_USAGE);
    expect(tokens?.attributes['gen_ai.token.type']).toBe('input');
  });

  it('keeps attributes set on the recorder over the library final pass', async () => {
    const { client, spans } = harness();
    const rec = client.startGeneration({ model: MODEL });
    rec.setAttributes({ 'gen_ai.response.model': 'mine' });
    rec.setResult({ responseModel: 'gpt-4o-2024-08-06' });
    await rec.end();

    const [span] = spans.getFinishedSpans();
    expect(span!.attributes['gen_ai.response.model']).toBe('mine');
  });

  it('adds metric attributes set on the recorder', async () => {
    const h = harness();
    const rec = h.client.startToolExecution({ toolName: 'search' });
    rec.setMetricAttributes({ 'acme.outcome': 'hit' });
    await rec.end();

    const [point] = await dataPoints(h);
    expect(point?.attributes['acme.outcome']).toBe('hit');
  });

  it('keeps both under metadata_only, which drops only content', async () => {
    const h = harness({ contentCaptureMode: 'metadata_only' });
    await driveEverySpanKind(h.client);

    for (const span of h.spans.getFinishedSpans()) {
      expect(span.attributes, span.name).toMatchObject(ATTRIBUTES);
    }
    for (const { name, attributes } of await dataPoints(h)) {
      expect(attributes, name).toMatchObject(METRIC_ATTRIBUTES);
    }
  });

  it('keeps only allowlisted keys of both under allow_list', async () => {
    const h = harness({ contentCaptureMode: 'allow_list' });
    await driveEverySpanKind(h.client, {
      attributes: { ...ATTRIBUTES, 'user.id': 'u-1' },
      metricAttributes: { ...METRIC_ATTRIBUTES, 'user.id': 'u-1' },
    });

    for (const span of h.spans.getFinishedSpans()) {
      expect(span.attributes['user.id'], span.name).toBe('u-1');
      for (const key of Object.keys(span.attributes)) {
        expect(key, span.name).not.toMatch(/^acme\./);
      }
    }
    const points = await dataPoints(h);
    expect(points.length).toBeGreaterThan(0);
    for (const { name, attributes } of points) {
      expect(attributes['user.id'], name).toBe('u-1');
      for (const key of Object.keys(attributes)) {
        expect(key, name).not.toMatch(/^acme\./);
      }
    }
  });
});
