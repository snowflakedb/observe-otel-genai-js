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
 * Tracks errors that came out of a tool or a retriever. Their text often repeats
 * the arguments, the query or the output, so `no_tool_content` leaves it out on
 * every span the error reaches, not only on the tool's own.
 */

const toolErrors = new WeakSet<object>();

/**
 * OpenAI Agents errors whose message repeats a tool's error, input or output. The
 * SDK throws them in place of the tool's own error.
 */
const TOOL_ERROR_NAMES: ReadonlySet<string> = new Set([
  'ToolCallError',
  'InvalidToolInputError',
  'InvalidToolOutputError',
]);

/** Remembers `err` as a tool error. A primitive cannot be remembered. */
export function markToolError(err: unknown): void {
  if (typeof err === 'object' && err !== null) toolErrors.add(err);
}

/** True when `err`, or an error in its `cause` chain, came from a tool or a retriever. */
export function isToolError(err: unknown): boolean {
  const seen = new Set<object>();
  let current = err;
  while (typeof current === 'object' && current !== null && !seen.has(current)) {
    if (toolErrors.has(current)) return true;
    if (current instanceof Error && TOOL_ERROR_NAMES.has(current.name)) return true;
    seen.add(current);
    current = (current as { cause?: unknown }).cause;
  }
  return false;
}
