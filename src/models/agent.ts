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

import type { ContentCaptureMode } from '../content/capture.js';
import type { CallerAttributes } from './attributes.js';
import type { ParentGenerationRef, SystemPrompt } from './generation.js';
import type { Message } from './message.js';

/**
 * Seed fields used when invoke_agent recording starts. Wraps an agent's
 * overall task so nested LLM/tool calls parent under it via the active span
 * context.
 */
export interface AgentInvocationStart extends CallerAttributes {
  /** When unset, taken from the enclosing scope or the client config, then `fallbackAgentName`. */
  agentName?: string;
  /**
   * The name to use when `agentName`, the enclosing scope and the client config all
   * give none, such as an integration's own name (`claude-agent-sdk`). Spans
   * started inside the agent take it too, but another agent inside it does not:
   * that one takes its own `fallbackAgentName`, or stays unnamed.
   */
  fallbackAgentName?: string;
  agentId?: string;
  agentVersion?: string;
  agentDescription?: string;
  /**
   * The agent's input as structured chat messages. Emitted as the standard
   * `gen_ai.input.messages` attribute (subject to content-capture config).
   */
  input?: Message[];
  /**
   * The agent's instructions, given to its model apart from the chat history.
   * Emitted as `gen_ai.system_instructions` (subject to content-capture config).
   */
  systemPrompt?: SystemPrompt;
  /** Model provider backing the agent (emitted as `gen_ai.provider.name`). */
  requestProvider?: string;
  /** Model the agent requests (emitted as `gen_ai.request.model`). */
  requestModel?: string;
  conversationId?: string;
  userId?: string;
  parentGenerationIds?: ParentGenerationRef[];
  /** @deprecated Not written to spans or metrics; use `attributes` or `metricAttributes`. */
  tags?: Record<string, string>;
  /** @deprecated Not written to spans or metrics; use `attributes` or `metricAttributes`. */
  metadata?: Record<string, unknown>;
  contentCapture?: ContentCaptureMode;
  startedAt?: Date | number;
}

/**
 * Seed fields used when create_agent recording starts. Captures the one-time
 * setup work that happens when an agent is initialized — loading config,
 * registering tools, building the system prompt, etc.
 *
 * Per the OTel GenAI semantic conventions, `create_agent` is a distinct
 * operation from `invoke_agent`. It has no `task` field (creation is the
 * agent definition, not a specific task) and no `conversationId` (creation is
 * per-agent, not per-conversation).
 */
export interface AgentCreationStart extends CallerAttributes {
  agentName: string;
  agentId?: string;
  agentVersion?: string;
  agentDescription?: string;
  /** Model provider backing the agent (emitted as `gen_ai.provider.name`). */
  requestProvider?: string;
  /** Model the agent is configured to use (emitted as `gen_ai.request.model`). */
  requestModel?: string;
  /** Emitted as `user.id`. */
  userId?: string;
  /** @deprecated Not written to spans or metrics; use `attributes` or `metricAttributes`. */
  tags?: Record<string, string>;
  /** @deprecated Not written to spans or metrics; use `attributes` or `metricAttributes`. */
  metadata?: Record<string, unknown>;
  startedAt?: Date | number;
}
