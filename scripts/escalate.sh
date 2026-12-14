#!/usr/bin/env bash
# Escalation v1: let Claude Code look into failed jobs and write a short plain-language report (REPORT ONLY).
# Run on the HOST (the claude CLI and the user's login live here), after `autopilot notify` (see
# deploy/systemd/asteroid-notify.service). Requests come from the container: $DATA_DIR/autopilot/escalations/queue/*.json
# Guardrails: read-only tools, no network tools, 15 min per report, at most MAX_PER_DAY reports per day, one per job,
# one at a time. Reports: $DATA_DIR/autopilot/escalations/reports/<job>.md (the notify timer pushes them to ntfy).
set -euo pipefail
cd "$(dirname "$0")/.."
DATA_DIR=$(grep -E '^DATA_DIR=' .env | cut -d= -f2-)
ESC="$DATA_DIR/autopilot/escalations"
MAX_PER_DAY=${MAX_PER_DAY:-2}
mkdir -p "$ESC/queue" "$ESC/reports" "$ESC/done"
exec 9>"$ESC/.lock"
flock -n 9 || exit 0                                   # another escalation is still running

command -v claude >/dev/null || { echo "claude CLI not found"; exit 0; }
today=$(date +%F)
count=$(cat "$ESC/count_$today" 2>/dev/null || echo 0)

for req in "$ESC"/queue/*.json; do
  [ -e "$req" ] || break
  id=$(basename "$req" .json)
  if [ "$count" -ge "$MAX_PER_DAY" ]; then
    echo "daily cap ($MAX_PER_DAY) reached; $id waits for tomorrow"
    break
  fi
  out="$ESC/reports/$id.md"
  prompt="A job of the asteroid-hunt pipeline failed. Investigate and write a SHORT report for the user, who is not an
expert: plain language, no jargon without explanation.

Request (job metadata and the last log lines) is in: $req
Job logs are in $DATA_DIR/jobs/, run outputs in $DATA_DIR/runs/. Read CLAUDE.md first for the project rules.

Rules: you are REPORT-ONLY. Do not modify any file, do not run jobs, do not contact any archive or website, never
submit anything to the MPC. Only read files and run the read-only commands you are allowed.

Report format (markdown, max ~25 lines):
# <one-line title of the problem>
What happened: ...
Why (evidence): ... (quote the key log line)
Is it our bug, a limit of the machine, or an outside service? ...
Suggested fix: ... (concrete; say if a retry alone would help)
Needs the user / a full Claude session? yes/no and why"
  echo "escalating $id"
  if timeout 15m claude -p "$prompt" \
       --add-dir "$DATA_DIR/jobs" --add-dir "$DATA_DIR/runs" --add-dir "$ESC" \
       --allowedTools "Read" "Grep" "Glob" "Bash(tail:*)" "Bash(head:*)" "Bash(grep:*)" "Bash(ls:*)" "Bash(wc:*)" \
                      "Bash(nvidia-smi:*)" "Bash(free:*)" "Bash(df:*)" "Bash(git log:*)" "Bash(git diff:*)" "Bash(git show:*)" \
       --disallowedTools "Edit" "Write" "NotebookEdit" "WebFetch" "WebSearch" \
       > "$out.part" 2>"$ESC/reports/$id.err"; then
    mv "$out.part" "$out"
    rm -f "$ESC/reports/$id.err"
  else
    printf '# Escalation for job %s did not finish\nClaude Code stopped or timed out (see %s.err). Look at the job log by hand.\n' \
      "$id" "$id" > "$out"
    rm -f "$out.part"
  fi
  mv "$req" "$ESC/done/"
  count=$((count + 1))
  echo "$count" > "$ESC/count_$today"
done
find "$ESC" -maxdepth 1 -name 'count_*' -mtime +7 -delete 2>/dev/null || true
