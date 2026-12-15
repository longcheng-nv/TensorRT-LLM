#!/bin/zsh
# Launch or resume the pinned Flash-1214 conversion with an isolated progress log.
set -euo pipefail
TESTS=${0:A:h}
source "$TESTS/conversion_common.sh"
check_conversion_host
check_conversion_target
mkdir -p "$LOGS"
if conversion_pid >/dev/null || pgrep -f '[pP]ython[^ ]* .*deepinfer_mac\.convert\.remote' >/dev/null; then
  echo "An existing converter is running, refusing a second conversion." >&2
  exit 2
fi
cd "$REPO"
echo "=== $(date '+%F %T') launch/resume 1214 -> $MODEL" >> "$LOG"
nohup "$PY" -u -m deepinfer_mac.convert.remote --out "$MODEL" --workers "${DSV41_WORKERS:-6}" \
  >> "$LOG" 2>&1 </dev/null &
pid=$!
echo "$pid" > "$PIDFILE"
nohup caffeinate -dims -w "$pid" </dev/null >/dev/null 2>&1 &
echo "started pid $pid; log: $LOG"
