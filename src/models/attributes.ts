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

/**
 * The caller's own attributes for one operation, such as a tenant or a feature.
 * Keys are written as given, so use a semantic-convention key where one exists
 * (`user.id`) and a namespace of your own otherwise (`acme.tenant.id`).
 */
export interface CallerAttributes {
  /**
   * Written on the operation's span, after the library's own attributes, so a
   * key here wins over the library's value for it, except `error.type` and
   * `error.category` on a failed span. Never on metrics.
   */
  attributes?: Attributes;
  /**
   * Added to every metric data point the operation records, after the library's
   * own labels, so a key here wins over the library's value for it, except
   * `error.type`, `error.category` and `gen_ai.token.type`. Never on spans. Each
   * distinct value adds a time series, so keep these low cardinality.
   */
  metricAttributes?: Attributes;
}
