#!/usr/bin/env bash
# The "Ask Claude" button (dashboard, page of a failed job): let Claude Code read the log and write a short
# plain-language report (REPORT ONLY). Optional: nothing else needs the claude program, and without it the user gets a
# note that says so. Claude only starts for a request the user made with the button (user, 2026-12-27): requests are in
# $DATA_DIR/autopilot/escalations/asked/*.json, written by hunt/autopilot.ask_claude and by nothing else.
# Run on the HOST (the claude CLI and the user's login live here) by deploy/systemd/asteroid-ask-claude.timer.
# Guardrails: read-only tools, no network tools, 15 min per report, one per job, one at a time.
# Reports: $DATA_DIR/autopilot/escalations/reports/<job>.md (shown on the job page; the notify timer pushes them).
set -euo pipefail
cd "$(dirname "$0")/.."
DATA_DIR=${DATA_DIR:-$(grep -E '^DATA_DIR=' .env | cut -d= -f2-)}
ESC="$DATA_DIR/autopilot/escalations"
compgen -G "$ESC/asked/*.json" >/dev/null || exit 0     # nobody asked
mkdir -p "$ESC/reports" "$ESC/done"
exec 9>"$ESC/.lock"
flock -n 9 || exit 0                                   # another report is still being written

for req in "$ESC"/asked/*.json; do
  [ -e "$req" ] || break
  id=$(basename "$req" .json)
  out="$ESC/reports/$id.md"
  if ! command -v claude >/dev/null; then
    printf '# Claude is not installed on this computer\nNobody looked at job %s. The dashboard shows what is known about it.\n' \
      "$id" > "$out"
    mv "$req" "$ESC/done/"
    continue
  fi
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
Does the user have to do something? yes/no and what"
  echo "asking Claude about $id"
  if timeout 15m claude -p "$prompt" \
       --add-dir "$DATA_DIR/jobs" --add-dir "$DATA_DIR/runs" --add-dir "$ESC" \
       --allowedTools "Read" "Grep" "Glob" "Bash(tail:*)" "Bash(head:*)" "Bash(grep:*)" "Bash(ls:*)" "Bash(wc:*)" \
                      "Bash(nvidia-smi:*)" "Bash(free:*)" "Bash(df:*)" "Bash(git log:*)" "Bash(git diff:*)" "Bash(git show:*)" \
       --disallowedTools "Edit" "Write" "NotebookEdit" "WebFetch" "WebSearch" \
       > "$out.part" 2>"$ESC/reports/$id.err"; then
    mv "$out.part" "$out"
    rm -f "$ESC/reports/$id.err"
  else
    printf '# The report about job %s did not finish\nClaude Code stopped or timed out (see %s.err). Look at the job log by hand.\n' \
      "$id" "$id" > "$out"
    rm -f "$out.part"
  fi
  mv "$req" "$ESC/done/"
done
