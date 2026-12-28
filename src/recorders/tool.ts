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
 * `ToolExecutionRecorder` — wraps an `execute_tool` span.
 *
 * Tool arguments and results are serialized to JSON and emitted as span
 * attributes (`gen_ai.tool.call.arguments` / `.result`), subject to the
 * content-capture mode.
 */

import type { Span } from '@opentelemetry/api';
import {
  type ContentCaptureMode,
  applyContentAttribute,
  omitsContent,
} from '../content/capture.js';
import type { HandedDown } from '../context.js';
import { markToolError } from '../errors/tool-error.js';
import type { ToolExecutionEnd, ToolExecutionStart } from '../models/tool.js';
import {
  ATTR_CONVERSATION_TITLE,
  ATTR_TOOL_CALL_ARGUMENTS,
  ATTR_TOOL_CALL_RESULT,
  ERR_TYPE_TOOL_EXECUTION,
} from '../semconv.js';
import { applyToolAttributes } from '../spans/attributes.js';
import { toolSpanName } from '../spans/names.js';
import { RecorderBase, type RecorderHostContext } from './base.js';

export class ToolExecutionRecorder extends RecorderBase {
  private readonly seed: ToolExecutionStart;
  private result: ToolExecutionEnd | undefined;

  constructor(
    host: RecorderHostContext,
    span: Span,
    seed: ToolExecutionStart,
    startedAtMs: number,
    perCallContentCapture: ContentCaptureMode,
    handedDown?: HandedDown,
  ) {
    super(host, span, startedAtMs, perCallContentCapture, handedDown);
    this.seed = seed;
    this.setAttributes(seed.attributes);
    this.setMetricAttributes(seed.metricAttributes);
  }

  setResult(end: ToolExecutionEnd): void {
    this.result = { ...(this.result ?? {}), ...end };
  }

  /** Overrides the tool name once known (from the tool-end `ToolMessage`); `finalize` re-derives the span name and `gen_ai.tool.name` from it. Ignored when empty. */
  setToolName(toolName: string | undefined): void {
    if (toolName == null || toolName === '') return;
    this.seed.toolName = toolName;
  }

  /** Overrides `gen_ai.tool.type` when it is only known after the span started. */
  setToolType(toolType: string): void {
    this.seed.toolType = toolType;
  }

  setToolCallId(toolCallId: string | undefined): void {
    if (toolCallId == null || toolCallId === '') return;
    this.seed.toolCallId = toolCallId;
  }

  /** Alias for `setCallError` that reads more naturally for tool executions. */
  setExecError(err: unknown): void {
    this.setCallError(err);
  }

  /** Also marks the error, so `no_tool_content` leaves its text out of every span it reaches. */
  override setCallError(err: unknown): void {
    markToolError(err);
    super.setCallError(err);
  }

  /** The error is this tool's own, so this holds for a thrown string too. */
  protected override withholdsErrorText(_err: unknown, mode: ContentCaptureMode): boolean {
    return mode === 'no_tool_content';
  }

  protected async finalize(): Promise<void> {
    const completedAtMs = this.resolveCompletedAtMs();
    this.completedAtMs = completedAtMs;

    const { mode, config: captureConfig } = this.resolveContentCapture();
    const stripped = omitsContent(mode);
    const allowToolContent = !stripped && mode !== 'no_tool_content';

    this.span.updateName(toolSpanName(this.seed.toolName));

    if (allowToolContent && captureConfig.enabled && this.result) {
      const argsStr = serializeToolPayload(this.result.arguments);
      const resStr = serializeToolPayload(this.result.result);
      if (argsStr) {
        applyContentAttribute(this.span, ATTR_TOOL_CALL_ARGUMENTS, argsStr, captureConfig);
      }
      if (resStr) {
        applyContentAttribute(this.span, ATTR_TOOL_CALL_RESULT, resStr, captureConfig);
      }
    }

    // Apply tool attributes (final pass).
    applyToolAttributes(this.span, this.seed);
    this.applyCallerAttributes();
    if (stripped) {
      // The title is free text, so overwrite the value set at span start.
      this.span.setAttribute(ATTR_CONVERSATION_TITLE, '');
    }

    // Status + metrics.
    this.recordExceptionIfAny(this.callError, mode);
    const classified =
      this.callError != null
        ? this.classify(this.callError, ERR_TYPE_TOOL_EXECUTION, stripped)
        : { errorType: '', errorCategory: '' as const, statusMessage: '' };
    this.setSpanStatus(classified);

    const durationSeconds = Math.max(0, (completedAtMs - this.startedAtMs) / 1000);
    this.host.metrics.recordToolExecutionDuration(durationSeconds, {
      providerName: this.seed.requestProvider ?? '',
      requestModel: this.seed.requestModel ?? '',
      toolName: this.seed.toolName,
      agentName: this.seed.agentName ?? '',
      conversationId: this.seed.conversationId,
      userId: this.seed.userId,
      errorType: classified.errorType,
      errorCategory: classified.errorCategory,
      metricAttributes: this.callerMetricLabels(mode),
    });

    this.span.end(new Date(completedAtMs));
  }

  static applyStartAttributes(span: Span, seed: ToolExecutionStart): void {
    applyToolAttributes(span, seed);
  }
}

function serializeToolPayload(value: unknown): string {
  if (value == null) return '';
  if (typeof value === 'string') {
    const trimmed = value.trim();
    if (trimmed === '') return '';
    try {
      JSON.parse(trimmed);
      return trimmed;
    } catch {
      return JSON.stringify(trimmed);
    }
  }
  if (value instanceof Uint8Array) {
    const text = Buffer.from(value).toString('utf8').trim();
    if (text === '') return '';
    try {
      JSON.parse(text);
      return text;
    } catch {
      return JSON.stringify(text);
    }
  }
  try {
    return JSON.stringify(value);
  } catch {
    return String(value);
  }
}
