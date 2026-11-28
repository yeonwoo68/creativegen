#!/usr/bin/env bash
# Entire body is parsed before execution. Never edit a running wrapper; use a new version.
main() {
 set -uo pipefail
 cd /root/creativegen
 local stage="$1"
 shift
 export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
 export HF_HOME=/dev/shm/creativegen-hf PYTHONUNBUFFERED=1
 if [ -f "AN_v10/logs/${stage}.start" ]; then
   printf 'Refusing to overwrite existing log set: %s\n' "$stage" >&2
   return 90
 fi
 printf '%s\n' "${TMUX_PANE:-unknown}" > "AN_v10/logs/${stage}.pane"
 tmux display-message -p '#S' > "AN_v10/logs/${stage}.session" 2>/dev/null || true
 printf '%q ' "$@" > "AN_v10/logs/${stage}.command"
 printf '\n' >> "AN_v10/logs/${stage}.command"
 date -u +%FT%TZ > "AN_v10/logs/${stage}.start"
 .venv/bin/python AN_v10/audit/stage_snapshot.py "$stage" > "AN_v10/logs/${stage}.source" 2>&1
 "$@" > "AN_v10/logs/${stage}.log" 2>&1
 local status=$?
 printf '%s\n' "$status" > "AN_v10/logs/${stage}.exitcode"
 date -u +%FT%TZ > "AN_v10/logs/${stage}.end"
 return "$status"
}
main "$@"
