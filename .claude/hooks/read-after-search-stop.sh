#!/usr/bin/env bash
# Stop / SubagentStop guard -- SEARCH, THEN READ (operator, 2026-12-05).
#
# A search (the Grep tool, or grep/rg over files through the shell) leaves a
# READ PENDING mark for the session (.claude/hooks/anti-pattern-matching.sh);
# any Read clears it. A turn or a subagent may not end while it is set: a
# search must never be the last evidence before a conclusion.
#
# stop_hook_active is honoured so a second refusal cannot loop forever: the
# first refusal makes the model Read or explain; if it stops again without a
# Read, the stop goes through and the mark stays for the next turn.
#
# Tests: .claude/hooks/tests/anti-pattern-matching.test.sh (sequence rows).
set -euo pipefail
input="$(cat)"
session="$(printf '%s' "$input" | jq -r '.session_id // "nosession"' | tr -c 'A-Za-z0-9_-' '_')"
active="$(printf '%s' "$input" | jq -r '.stop_hook_active // false')"
PENDING_FILE="${CLAUDE_READ_GUARD_DIR:-${TMPDIR:-/tmp}/claude-read-guard}/$session"
if [ -f "$PENDING_FILE" ] && [ "$active" != "true" ]; then
  jq -n '{decision: "block", reason: "SEARCH, THEN READ: the last search (Grep tool or grep/rg over files) was not followed by a Read. Read the candidates in full before concluding (or have a Haiku quote-harvester / substrate-mapper read them and check its result at the source). A search is navigation, never evidence. Law: .claude/knowledge/FIRST-HAND-SOURCE-LAW.md"}'
fi
exit 0
