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

import { describe, expect, it } from 'vitest';

import {
  embedModelRefFromAi,
  modelRefFromAi,
  normalizeAiSdkProviderName,
  requestParams,
} from '../../src/integrations/vercel-ai-sdk/_model.js';

describe('requestParams reasoning level', () => {
  it.each([
    ['openai.responses', { openai: { reasoningEffort: 'low' } }],
    ['xai.chat', { xai: { reasoningEffort: 'low' } }],
    ['anthropic.messages', { anthropic: { effort: 'low' } }],
    ['google.generative-ai', { google: { thinkingConfig: { thinkingLevel: 'low' } } }],
  ])('records the effort in the %s provider options', (provider, options) => {
    expect(requestParams({ providerOptions: options }, provider).reasoningLevel).toBe('low');
  });

  it('does not read the provider-neutral reasoning setting', () => {
    const settings = { reasoning: 'high' } as Parameters<typeof requestParams>[0];
    expect(requestParams(settings, 'openai.chat').reasoningLevel).toBeUndefined();
    expect(requestParams({}).reasoningLevel).toBeUndefined();
  });

  it("ignores another provider's options", () => {
    const providerOptions = { anthropic: { effort: 'low' } };
    expect(requestParams({ providerOptions }, 'openai.chat').reasoningLevel).toBeUndefined();
    expect(requestParams({ providerOptions }).reasoningLevel).toBeUndefined();
  });

  // createOpenAI({ name: 'snowflake' }) gives `snowflake.responses`, and
  // createAnthropic({ name: 'snowflake' }) gives `snowflake`.
  it.each([
    ['snowflake.responses', { openai: { reasoningEffort: 'low' } }],
    ['snowflake', { anthropic: { effort: 'low' } }],
  ])(
    'records the effort a custom-named %s provider reads from its package key',
    (provider, options) => {
      expect(requestParams({ providerOptions: options }, provider).reasoningLevel).toBe('low');
    },
  );

  it("prefers a custom-named provider's own options", () => {
    const providerOptions = {
      snowflake: { reasoningEffort: 'high' },
      openai: { reasoningEffort: 'low' },
    };
    expect(requestParams({ providerOptions }, 'snowflake.responses').reasoningLevel).toBe('high');
  });

  it('ignores an effort that is not a string', () => {
    const providerOptions = { openai: { reasoningEffort: null } };
    expect(requestParams({ providerOptions }, 'openai.chat').reasoningLevel).toBeUndefined();
  });
});

describe('normalizeAiSdkProviderName', () => {
  it.each([
    ['snowflake', 'snowflake'],
    ['snowflake.chat', 'snowflake'],
    ['snowflake.completion', 'snowflake'],
    ['openai.chat', 'openai'],
    ['openai.responses', 'openai'],
    ['anthropic.messages', 'anthropic'],
    ['amazon-bedrock', 'aws.bedrock'],
    ['amazon-bedrock.chat', 'aws.bedrock'],
    ['bedrock-mantle.chat', 'aws.bedrock'],
    ['bedrock-mantle.responses', 'aws.bedrock'],
    ['bedrock.anthropic.messages', 'aws.bedrock'],
    ['aws.bedrock', 'aws.bedrock'],
    ['aws.bedrock.converse', 'aws.bedrock'],
    ['google.vertex.chat', 'gcp.vertex_ai'],
    ['google-vertex.chat', 'gcp.vertex_ai'],
    ['gcp.vertex_ai', 'gcp.vertex_ai'],
    ['google.generative-ai.chat', 'gcp.gemini'],
    ['gcp.gemini', 'gcp.gemini'],
    ['azure.openai.responses', 'azure.ai.openai'],
    ['azure.ai.openai', 'azure.ai.openai'],
    ['OpenAI.Responses', 'openai'],
    ['AWS.BEDROCK.Converse', 'aws.bedrock'],
    ['acme.custom-api', 'acme.custom-api'],
    ['Acme.Custom-API', 'Acme.Custom-API'],
  ])('maps %s to %s', (provider, expected) => {
    expect(normalizeAiSdkProviderName(provider)).toBe(expected);
  });

  it('uses the longest matching known provider prefix', () => {
    expect(normalizeAiSdkProviderName('azure.ai.openai.responses')).toBe('azure.ai.openai');
  });
});

describe('Vercel AI SDK model references', () => {
  it('normalizes generation and embedding providers identically', () => {
    const model = { provider: 'snowflake.chat', modelId: 'snowflake-arctic' };
    const expected = { provider: 'snowflake', name: 'snowflake-arctic' };

    expect(modelRefFromAi(model)).toEqual(expected);
    expect(embedModelRefFromAi(model)).toEqual(expected);
  });

  it('uses unknown fallbacks for missing model fields', () => {
    expect(modelRefFromAi(undefined)).toEqual({ provider: 'unknown', name: 'unknown' });
    expect(embedModelRefFromAi({})).toEqual({ provider: 'unknown', name: 'unknown' });
  });
});
