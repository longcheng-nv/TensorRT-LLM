#!/bin/bash
# Usage: final_validation.sh tps|e2e|all
# Test determinism only on a lossless server. Measure default and lossless HTTP TPS separately.
set -euo pipefail
TESTS="$(cd "$(dirname "$0")" && pwd)"
source "$TESTS/validation_common.sh"
OUT="${DSV41_FINAL_DIR:-/Users/loncheng/Models/logs/1214/final}"
CACHE_GB="${CACHE_GB:-16}"
MODE=${1:-all}
case "$MODE" in tps|e2e|all) ;; *) echo "Expected tps, e2e, or all" >&2; exit 2 ;; esac
validate_cache_size
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"
require_complete_model | tee "$OUT/doctor.log"
export DSV41_BASE_URL="$VERIFY_URL" DSV41_API_RESULTS="$OUT/results.jsonl"
run_tps() {
  "$PY" "$TESTS/mk/serve_tps.py" --url "$VERIFY_URL" --max-tokens 300 | tee "$OUT/serve_tps_$1.log"
}
echo "Power $(pmset -g batt | head -1)  $(date '+%F %T')"
start_validation_server "$OUT/serve_lossless.log" --lossless
if [ "$MODE" != e2e ]; then run_tps lossless; fi
if [ "$MODE" != tps ]; then
  "$PY" -m pytest -q -p no:cacheprovider -rA "$TESTS/test_api_e2e.py" | tee "$OUT/api_lossless.log"
fi
stop_validation_server
if [ "$MODE" != e2e ]; then
  start_validation_server "$OUT/serve_default.log"
  run_tps default
  stop_validation_server
fi
echo "done $(date '+%T')"
