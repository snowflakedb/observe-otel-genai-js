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
 * Content sink — emits a generation's prompt/completion content onto a span as
 * structured `gen_ai.input.messages` / `gen_ai.output.messages` /
 * `gen_ai.system_instructions` attributes (semconv 1.37+ shape).
 *
 * Per the semconv, structured message values MAY be recorded as a JSON string
 * when the SDK does not support complex (nested) attribute values — which is
 * the case for OpenTelemetry JS today — so the values are JSON-encoded here.
 *
 * Size policy: when the encoded value is longer than `maxContentLength`
 * (`DEFAULT_MAX_CONTENT_LENGTH` unless changed), it is trimmed to fit while
 * staying valid JSON — long string leaves (message text, tool
 * arguments/results) are shortened in place so the message structure is
 * preserved and the attribute remains parseable.
 */

import type { Span } from '@opentelemetry/api';
import type { Generation, SystemPrompt } from '../models/generation.js';
import type { Message } from '../models/message.js';
import type { RetrievalDocument } from '../models/retrieval.js';
import {
  ATTR_INPUT_MESSAGES,
  ATTR_OUTPUT_MESSAGES,
  ATTR_RETRIEVAL_DOCUMENTS,
  ATTR_RETRIEVAL_QUERY_TEXT,
  ATTR_SYSTEM_INSTRUCTIONS,
  ATTR_TOOL_DEFINITIONS,
} from '../semconv.js';
import {
  type ContentCapture,
  type ContentCaptureMode,
  applyContentAttribute,
  isContentCapped,
} from './capture.js';
import {
  resolveFinishReason,
  toSemconvInputMessages,
  toSemconvOutputMessages,
  toSystemInstructions,
} from './messages-schema.js';
import { type SemconvToolDefinition, toToolDefinitions } from './tool-definitions-schema.js';

/**
 * Emits a generation's content onto `span` as structured span attributes.
 */
export function emitGenerationContent(
  span: Span,
  generation: Generation,
  capture: ContentCapture,
  mode: ContentCaptureMode,
): void {
  if (!capture.enabled) return;

  const stripTools = mode === 'no_tool_content';
  const input = toSemconvInputMessages(
    stripTools ? stripToolContent(generation.input) : generation.input,
  );
  const output = toSemconvOutputMessages(
    stripTools ? stripToolContent(generation.output) : generation.output,
    resolveFinishReason(generation.stopReason, Boolean(generation.callError)),
  );
  const system = toSystemInstructions(generation.systemPrompt);
  const tools = toToolDefinitions(generation.tools, mode === 'full');

  if (system.length > 0) applyStructuredAttribute(span, ATTR_SYSTEM_INSTRUCTIONS, system, capture);
  if (input.length > 0) applyStructuredAttribute(span, ATTR_INPUT_MESSAGES, input, capture);
  if (output.length > 0) applyStructuredAttribute(span, ATTR_OUTPUT_MESSAGES, output, capture);
  if (tools.length > 0) applyToolDefinitionsAttribute(span, ATTR_TOOL_DEFINITIONS, tools, capture);
}

/**
 * Emits an agent invocation's content onto `span` as structured
 * `gen_ai.input.messages` / `gen_ai.output.messages` attributes, plus
 * `gen_ai.system_instructions` when `systemPrompt` is given. Shares the
 * generation size/truncation policy so a configured `maxContentLength` applies
 * uniformly across span types.
 */
export function emitAgentContent(
  span: Span,
  input: readonly Message[] | undefined,
  output: readonly Message[] | undefined,
  capture: ContentCapture,
  stopReason: string | undefined,
  hadError: boolean,
  mode: ContentCaptureMode,
  systemPrompt?: SystemPrompt,
): void {
  if (!capture.enabled) return;

  // Under `no_tool_content` the agent span mixes plain prompt/completion text
  // (kept) with tool_call / tool_result parts (stripped). The sibling
  // execute_tool span already withholds these, so sanitize here too — keeping
  // tool names/ids for topology while clearing the payloads.
  const sanitizedInput = mode === 'no_tool_content' ? stripToolContent(input) : input;
  const sanitizedOutput = mode === 'no_tool_content' ? stripToolContent(output) : output;

  const inputMessages = toSemconvInputMessages(sanitizedInput);
  const outputMessages = toSemconvOutputMessages(
    sanitizedOutput,
    resolveFinishReason(stopReason, hadError),
  );
  const system = toSystemInstructions(systemPrompt);

  if (system.length > 0) applyStructuredAttribute(span, ATTR_SYSTEM_INSTRUCTIONS, system, capture);
  if (inputMessages.length > 0)
    applyStructuredAttribute(span, ATTR_INPUT_MESSAGES, inputMessages, capture);
  if (outputMessages.length > 0)
    applyStructuredAttribute(span, ATTR_OUTPUT_MESSAGES, outputMessages, capture);
}

/**
 * Emits a retrieval's opt-in content onto `span`: the query text as
 * `gen_ai.retrieval.query.text` and the retrieved documents as the structured
 * `gen_ai.retrieval.documents` attribute. Both share the generation
 * size/truncation policy so a configured `maxContentLength` applies uniformly.
 */
export function emitRetrievalContent(
  span: Span,
  queryText: string | undefined,
  documents: readonly RetrievalDocument[] | undefined,
  capture: ContentCapture,
): void {
  if (!capture.enabled) return;

  if (queryText && queryText.length > 0) {
    applyContentAttribute(span, ATTR_RETRIEVAL_QUERY_TEXT, queryText, capture);
  }
  if (documents && documents.length > 0) {
    // Documents are best-first: truncate from the end (drop lowest-ranked).
    applyStructuredAttribute(span, ATTR_RETRIEVAL_DOCUMENTS, documents, capture, true);
  }
}

/**
 * Returns a deep copy of `messages` with tool payloads cleared for the
 * `no_tool_content` policy: `toolCall.inputJson`, `toolResult.content`, and
 * `toolResult.contentJson` are removed while tool names/ids and the surrounding
 * message structure (roles, plain text, thinking) are preserved. The input is
 * never mutated, since it belongs to the caller.
 */
function stripToolContent(
  messages: readonly Message[] | undefined,
): readonly Message[] | undefined {
  if (!messages || messages.length === 0) return messages;
  if (!messages.some(hasToolContent)) return messages;

  const cloned = structuredClone(messages) as Message[];
  for (const message of cloned) {
    for (const part of message.parts) {
      if (part.toolCall) part.toolCall.inputJson = undefined;
      if (part.toolResult) {
        part.toolResult.content = undefined;
        part.toolResult.contentJson = undefined;
      }
    }
  }
  return cloned;
}

/** True when any part carries a tool argument or tool result payload. */
function hasToolContent(message: Message): boolean {
  return message.parts.some(
    (part) =>
      part.toolCall?.inputJson != null ||
      part.toolResult?.content != null ||
      part.toolResult?.contentJson != null,
  );
}

/**
 * JSON-encodes a structured value and writes it as a span attribute. With no
 * finite cap the full value is emitted. When a cap is set and the value exceeds
 * it, the value is trimmed at the string-leaf level so the emitted attribute is
 * still valid JSON, and `${key}.truncated` / `${key}.original_size_bytes`
 * markers are written.
 *
 * Encoding uses `safeJsonStringify`, which never throws. So if the content
 * contains a value plain `JSON.stringify` would choke on (a bigint, a circular
 * reference, a property getter that throws), the attribute is simply skipped
 * instead of crashing span finalization.
 */
function applyStructuredAttribute(
  span: Span,
  key: string,
  value: unknown,
  capture: ContentCapture,
  dropFromEnd = false,
): void {
  const encoded = safeJsonStringify(value);
  if (encoded === undefined) return;
  const cap = capture.maxContentLength;
  if (!isContentCapped(cap) || encoded.length <= cap) {
    span.setAttribute(key, encoded);
    return;
  }

  // Re-parsing the encoded form gives the truncator plain JSON data to walk.
  const { json, originalSizeBytes } = truncateStructuredToFit(
    JSON.parse(encoded),
    cap,
    encoded,
    dropFromEnd,
  );
  // Even the smallest valid JSON (`[]` / `{}`) can exceed a tiny cap — omit
  // rather than emit a value over the configured limit (matches tool defs).
  if (json.length > cap) return;
  span.setAttribute(key, json);
  span.setAttribute(`${key}.truncated`, true);
  span.setAttribute(`${key}.original_size_bytes`, originalSizeBytes);
}

/**
 * `JSON.stringify` that never throws (returns `undefined` instead): a replacer
 * handles the two values it rejects (bigint, circular refs), and a try/catch
 * swallows values whose access throws (a getter, a revoked Proxy). Everything
 * else defers to native stringify, so `toJSON`, `__proto__`, and non-finite
 * numbers behave normally.
 */
function safeJsonStringify(value: unknown): string | undefined {
  // Ancestor stack rather than a `seen` set, so a repeated but non-circular
  // reference still serializes normally.
  const ancestors: object[] = [];
  try {
    return JSON.stringify(value, function (this: object, _key: string, v: unknown) {
      while (ancestors.length > 0 && ancestors[ancestors.length - 1] !== this) ancestors.pop();
      if (typeof v === 'bigint') return v.toString();
      if (typeof v === 'object' && v !== null) {
        if (ancestors.includes(v)) return '[Circular]';
        ancestors.push(v);
      }
      return v;
    });
  } catch {
    return undefined;
  }
}

/**
 * Writes `gen_ai.tool.definitions` as a span attribute, applying tool-specific
 * truncation when a finite cap is set.
 */
function applyToolDefinitionsAttribute(
  span: Span,
  key: string,
  tools: SemconvToolDefinition[],
  capture: ContentCapture,
): void {
  const encoded = JSON.stringify(tools);
  const cap = capture.maxContentLength;
  if (!isContentCapped(cap) || encoded.length <= cap) {
    span.setAttribute(key, encoded);
    return;
  }

  const { json, originalSizeBytes } = truncateToolDefinitionsToFit(tools, cap, encoded);
  // A cap smaller than the empty array (`[]`, 2 chars) can't hold any valid
  // value — omit the attribute rather than emit something over the cap.
  if (json.length > cap) return;
  span.setAttribute(key, json);
  span.setAttribute(`${key}.truncated`, true);
  span.setAttribute(`${key}.original_size_bytes`, originalSizeBytes);
}

/**
 * Shrinks a `gen_ai.tool.definitions` list to fit `cap` by dropping whole
 * optional fields — `parameters`, then `description`, then whole definitions —
 * so schemas are never corrupted and the required `type` + `name` are kept.
 */
function truncateToolDefinitionsToFit(
  tools: SemconvToolDefinition[],
  cap: number,
  encoded: string,
): { json: string; originalSizeBytes: number } {
  const originalSizeBytes = Buffer.byteLength(encoded, 'utf8');
  const defs = structuredClone(tools) as SemconvToolDefinition[];
  const fits = () => JSON.stringify(defs).length <= cap;

  // 1) Drop the optional parameters schema (never keyword-mutated).
  for (const d of defs) {
    d.parameters = undefined;
  }
  if (fits()) return { json: JSON.stringify(defs), originalSizeBytes };

  // 2) Drop the optional description, keeping the required type + name.
  for (const d of defs) {
    d.description = undefined;
  }
  if (fits()) return { json: JSON.stringify(defs), originalSizeBytes };

  // 3) Last resort: drop whole definitions from the end, down to [].
  dropElementsToFit(defs, cap, true);
  return { json: JSON.stringify(defs), originalSizeBytes };
}

/**
 * Removes whole elements from `arr` (the end when `fromEnd`, else the front)
 * until its JSON fits `cap`. Each element is encoded once and the total is kept
 * as a running sum, so the cost stays linear in the size of the array.
 */
function dropElementsToFit(arr: unknown[], cap: number, fromEnd: boolean): void {
  const lengths = arr.map((element) => JSON.stringify(element).length);
  // Brackets, the elements, and the commas between them.
  let total = 2 + lengths.reduce((n, l) => n + l, 0) + Math.max(0, arr.length - 1);
  let dropped = 0;
  while (dropped < arr.length && total > cap) {
    const index = fromEnd ? arr.length - 1 - dropped : dropped;
    dropped++;
    total -= (lengths[index] ?? 0) + (dropped < arr.length ? 1 : 0);
  }
  if (fromEnd) arr.length -= dropped;
  else arr.splice(0, dropped);
}

interface StringLeaf {
  get(): string;
  set(value: string): void;
}

/**
 * Keys whose string values (and any strings nested beneath them) carry user
 * content and may be trimmed. Structural strings — `role`, `type`, `id`,
 * `name`, `finish_reason` — are never trimmed so the message shape stays intact.
 */
const CONTENT_KEYS = new Set(['content', 'arguments', 'response', 'text']);

/** Collects trimmable string leaves (content-bearing only), with in-place setters. */
function collectStringLeaves(node: unknown, leaves: StringLeaf[], inContent: boolean): void {
  if (Array.isArray(node)) {
    const arr = node as unknown[];
    for (let i = 0; i < arr.length; i++) {
      const v = arr[i];
      if (typeof v === 'string') {
        if (inContent) {
          leaves.push({
            get: () => arr[i] as string,
            set: (s) => {
              arr[i] = s;
            },
          });
        }
      } else if (v && typeof v === 'object') {
        collectStringLeaves(v, leaves, inContent);
      }
    }
  } else if (node && typeof node === 'object') {
    const obj = node as Record<string, unknown>;
    for (const k of Object.keys(obj)) {
      const v = obj[k];
      const childContent = inContent || CONTENT_KEYS.has(k);
      if (typeof v === 'string') {
        if (childContent) {
          leaves.push({
            get: () => obj[k] as string,
            set: (s) => {
              obj[k] = s;
            },
          });
        }
      } else if (v && typeof v === 'object') {
        collectStringLeaves(v, leaves, childContent);
      }
    }
  }
}

const TRUNCATION_MARKER = '\u2026';

/**
 * Trims a structured value's JSON to fit `cap`, staying valid JSON: string
 * leaves are shortened first, then whole top-level array elements are dropped
 * (front-first for messages, end-first when `dropFromEnd`), down to `[]`.
 */
function truncateStructuredToFit(
  value: unknown,
  cap: number,
  encoded: string,
  dropFromEnd = false,
): { json: string; originalSizeBytes: number } {
  const originalSizeBytes = Buffer.byteLength(encoded, 'utf8');
  const clone = structuredClone(value);

  const leaves: StringLeaf[] = [];
  collectStringLeaves(clone, leaves, false);

  const totalLeafChars = leaves.reduce((n, l) => n + l.get().length, 0);
  const structural = encoded.length - totalLeafChars;

  // Distribute the remaining budget across string leaves proportionally.
  const budget = cap - structural;
  if (totalLeafChars > 0 && budget > 0) {
    const factor = budget / totalLeafChars;
    for (const leaf of leaves) {
      const s = leaf.get();
      const keep = Math.floor(s.length * factor) - TRUNCATION_MARKER.length;
      if (keep < s.length) {
        leaf.set(keep <= 0 ? TRUNCATION_MARKER : s.slice(0, keep) + TRUNCATION_MARKER);
      }
    }
  }

  let json = JSON.stringify(clone);

  // Safety pass: escaping and markers can still nudge past the cap. Halve the
  // currently-longest leaf until we fit (bounded iterations). The encoded size
  // is tracked from the one leaf that changed: encoding the whole value again
  // on every step would block the event loop for seconds on large content.
  if (json.length > cap && leaves.length > 0) {
    const lengths = leaves.map((l) => l.get().length);
    let encodedLength = json.length;
    let guard = 0;
    while (encodedLength > cap && guard++ < 500) {
      let longest = 0;
      for (let i = 1; i < lengths.length; i++) {
        if ((lengths[i] ?? 0) > (lengths[longest] ?? 0)) longest = i;
      }
      const leaf = leaves[longest];
      if (!leaf || leaf.get().length <= 1) break;
      const before = leaf.get();
      const after = before.slice(0, Math.max(1, Math.floor(before.length / 2)));
      leaf.set(after);
      lengths[longest] = after.length;
      encodedLength += JSON.stringify(after).length - JSON.stringify(before).length;
    }
    json = JSON.stringify(clone);
  }

  // Last resort: structure alone exceeds the cap — drop whole top-level
  // elements (front for messages, end for documents) until it fits.
  if (json.length > cap && Array.isArray(clone)) {
    dropElementsToFit(clone, cap, dropFromEnd);
    json = JSON.stringify(clone);
  }

  return { json, originalSizeBytes };
}
