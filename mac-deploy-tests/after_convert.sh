#!/bin/zsh
# Verify the same checkpoint the converter just finished.
set -euo pipefail
TESTS=${0:A:h}
source "$TESTS/conversion_common.sh"
mkdir -p "$DSV41_VERIFY_DIR"
while conversion_pid >/dev/null; do sleep 5; done
"$TESTS/convert_progress.sh"
doc="$DSV41_VERIFY_DIR/doctor-after-convert.txt"
"$PY" -m deepinfer_mac doctor --model "$MODEL" | tee "$doc"
if ! grep -q 'conversion: complete' "$doc" || ! grep -q '^ready to run$' "$doc"; then
  echo "Conversion incomplete, skipping verification." >&2
  exit 1
fi
cache=$(awk '/expert cache would be:/ { n=int($5); print (n<6 ? 6 : n>16 ? 16 : n) }' "$doc")
export CACHE_GB="${CACHE_GB:-${cache:-10}}"
echo "$CACHE_GB" > "$DSV41_VERIFY_DIR/cache_gb.txt"
nohup "$TESTS/verify_deployment.sh" > "$DSV41_VERIFY_DIR/run.log" 2>&1 </dev/null &
echo "verification launched (pid $!), log $DSV41_VERIFY_DIR/run.log"
