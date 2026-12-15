#!/bin/zsh
# Supervise a full conversion only. Never use this for a staged --only subset.
set -uo pipefail
TESTS=${0:A:h}
source "$TESTS/conversion_common.sh" || exit 1
MIN_MBPS=${MIN_MBPS:-5}
GLOG="$LOGS/resume-guardian.log"
mkdir -p "$LOGS" "$DSV41_VERIFY_DIR" || exit 1
check_conversion_target || exit 1
PROBE=$(checkpoint_probe) || exit 1
log() { echo "$(date '+%F %T') $*" | tee -a "$GLOG"; }

ready() {
  local bps mbps
  check_conversion_host || return 1
  bps=$(curl --noproxy '*' -fsL -r 0-16777215 --max-filesize 16777216 -o /dev/null \
    -w '%{speed_download}' --max-time 40 "$PROBE") || return 1
  mbps=$(( ${bps%.*} / 1000000 ))
  log "HF direct ${mbps} MB/s"
  [ "$mbps" -ge "$MIN_MBPS" ]
}

complete() {
  [ -f "$MODEL/progress.log" ] && [ "$(wc -l < "$MODEL/progress.log")" -ge 2748 ] &&
    "$PY" -m deepinfer_mac doctor --model "$MODEL" | grep 'conversion: complete' >/dev/null
}

log "guardian started for $MODEL (pid $$)"
while ! complete; do
  if pid=$(conversion_pid); then
    if ! check_conversion_host; then
      log "pausing converter pid $pid"
      kill -TERM "$pid" 2>/dev/null || true
    fi
    sleep 5
  elif ready; then
    "$TESTS/run_full_convert.sh" | tee -a "$GLOG" || sleep 120
    sleep 5
  else
    sleep 120
  fi
done
log "conversion complete, handing off to after_convert.sh"
"$TESTS/after_convert.sh" 2>&1 | tee -a "$GLOG" || exit 1
touch "$DSV41_VERIFY_DIR/verify-launched.marker"
log "guardian done"
