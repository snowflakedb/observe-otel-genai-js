#!/usr/bin/env bash
# Copyright 2026 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Keeps one open issue per title in step with a scheduled check.
#
# Usage: upstream-issue.sh <success|failure> <title> <markers> <body>
#
# On failure, opens the issue, or comments on it when any line of <markers>
# (for example `openai@7.66.0`) is not mentioned on it yet, so a check that
# stays broken on the same version does not comment every night. On success,
# closes the open issue if there is one.

set -euo pipefail

status=$1
title=$2
markers=$3
body=$4

number=$(TITLE="$title" gh issue list --state open --limit 100 \
  --search "in:title \"$title\"" --json number,title \
  --jq 'map(select(.title == $ENV.TITLE)) | first | .number // empty')

if [ "$status" = success ]; then
  if [ -n "$number" ]; then
    gh issue close "$number" --comment "Passing again. $body"
  fi
  exit 0
fi

if [ -z "$number" ]; then
  gh issue create --title "$title" --body "$body"
  exit 0
fi

existing=$(gh issue view "$number" --json body,comments --jq '.body, .comments[].body')
while IFS= read -r marker; do
  if [ -n "$marker" ] && ! grep -qF -- "$marker" <<<"$existing"; then
    gh issue comment "$number" --body "$body"
    exit 0
  fi
done <<<"$markers"
