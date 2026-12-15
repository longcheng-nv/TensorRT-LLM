#!/bin/zsh
# Run all 1214 deployment checks or pass a subset, e.g.
#   CACHE_GB=10 PORT=8012 ./verify_deployment.sh doctor mk api
# DSV41_MODEL names a converted directory. DSV41_REF names the reference inference directory.
set -u
TESTS=${0:A:h}
source "$TESTS/validation_common.sh" || exit 1
LOGS="${DSV41_VERIFY_DIR:-/Users/loncheng/Models/logs/1214/verify}"
CACHE_GB=${CACHE_GB:-10}
validate_cache_size || exit 2
mkdir -p "$LOGS" || exit 1
LOGS=${LOGS:A}
SUMMARY="$LOGS/summary.txt"
: > "$SUMMARY" || exit 1
export DSV41_API_RESULTS="$LOGS/results.jsonl"
export DSV41_OFFLINE_RESULTS="$LOGS/offline_prompts_results.json"
export SO_THINK_MAX_TOKENS=${SO_THINK_MAX_TOKENS:-3000}

record() { printf '%-6s %-22s %s\n' "$1" "$2" "$3" | tee -a "$SUMMARY"; }
run_step() {
  local name=$1 pat=$2; shift 2
  local log="$LOGS/$name.log"
  echo "=== [$(date '+%H:%M:%S')] $name ===" | tee -a "$LOGS/all.log"
  local t0=$(date +%s)
  (cd "$REPO" && "$@") > "$log" 2>&1
  local rc=$? dt=$(( $(date +%s) - t0 ))
  if [ "$rc" -eq 0 ] && grep -q -E "$pat" "$log"; then
    record PASS "$name" "${dt}s $(grep -E "$pat" "$log" | tail -n1 | cut -c1-150)"
  else
    record FAIL "$name" "rc=$rc ${dt}s $(grep -v '^\[hf\] retry' "$log" | tail -n 2 | tr '\n' ' ' | cut -c1-200)"
  fi
}

cli_probe() {
  printf '%s\n\n' "$1" | "$PY" -m deepinfer_mac chat --lossless --model "$MODEL" \
    --cache-gb "$CACHE_GB" --temperature 0 --max-tokens 16
}

api_check() {
  if ! start_validation_server "$LOGS/serve.log" --lossless; then
    record FAIL api "server startup failed, check PORT and $LOGS/serve.log"
    return
  fi
  export DSV41_BASE_URL="$VERIFY_URL"
  run_step api "passed" "$PY" -m pytest -q -p no:cacheprovider -rA "$TESTS/test_api_e2e.py"
  curl -fs --noproxy '*' -m 8 "$VERIFY_URL/stats" > "$LOGS/stats.json" &&
    record INFO api_stats "$(cut -c1-200 "$LOGS/stats.json")"
  if [ "${KEEP_SERVER:-0}" = 1 ] && ! grep -q '^FAIL' "$SUMMARY"; then
    echo "$VERIFY_PID" > "$LOGS/serve.pid"
    VERIFY_PID=''
  else
    stop_validation_server
  fi
}

if [ "$#" = 0 ]; then
  set -- doctor weightfree encoding oracles quantgate engram realcheck quantdamage speed mk bench cli cli_zh structured offline api
fi

# Even a single selected inference test requires a complete, version-matched conversion.
needs_model=0
for step in "$@"; do
  case "$step" in
    weightfree|encoding|oracles|quantgate) ;;
    doctor|engram|realcheck|quantdamage|speed|bench|cli|cli_zh|structured|offline|api|mk) needs_model=1 ;;
    *) echo "Unknown step: $step" >&2; exit 2 ;;
  esac
done
if [ "$needs_model" = 1 ]; then
  if ! require_complete_model >"$LOGS/doctor.log" 2>&1; then
    cat "$LOGS/doctor.log"; record FAIL doctor "model not ready"; exit 1
  fi
  record PASS doctor "$(grep 'source:' "$LOGS/doctor.log")"
fi

for step in "$@"; do
  case "$step" in
    doctor|api) continue ;;
    weightfree)  run_step weightfree "passed" "$PY" -m pytest -q -p no:cacheprovider tests/ ;;
    encoding)    run_step encoding "passed" "$PY" -I -B -m pytest -q -p no:cacheprovider "${DSV41_REF%/}/../encoding/test_encoding.py" ;;
    oracles)     run_step oracles "overall: PASS" "$PY" -I -B "$TESTS/gate_official_oracles.py" --workdir "$LOGS/oracle-gate" ;;
    quantgate)   run_step quantgate "ALL PASS" "$PY" "$TESTS/gate_quant_layouts.py" --dspark ;;
    engram)      run_step engram "ENGRAM CHECK OK" "$PY" scripts/check_engram.py ;;
    realcheck)   run_step realcheck "RESULT: worst layer cosine 0\.999[9]|RESULT: worst layer cosine 1\.0" "$PY" scripts/real_check.py 6 --noquant ;;
    quantdamage) run_step quantdamage "hidden cos vs original FP4" "$PY" scripts/quant_damage.py "${DSV41_QUANT_LAYERS:-6}" ;;
    speed)       run_step speed "tok/s" "$PY" scripts/decode_speed.py "$CACHE_GB" --real-engram ;;
    mk)          run_step mk "argmax agreement 12/12" "$PY" "$TESTS/mk/test_mk_forward.py" --cache-gb "$CACHE_GB" ;;
    bench)       run_step bench '"decode_tok_s"' "$PY" -m deepinfer_mac bench --lossless --model "$MODEL" --cache-gb "$CACHE_GB" --prompt-len 256 --gen 32 --rounds 2 ;;
    cli)         run_step cli "ds> .*391" cli_probe 'What is 17 * 23? Answer with the number only.' ;;
    cli_zh)      run_step cli_zh "ds> .*北京" cli_probe '中国的首都是哪里？只回答城市名。' ;;
    structured)  run_step structured "STRUCTURED OUTPUT PASS" "$PY" "$TESTS/structured_output_check.py" --cache-gb "$CACHE_GB" --thinking ;;
    offline)     run_step offline "OFFLINE PROMPTS PASS" "$PY" "$TESTS/offline_prompts_check.py" --cache-gb "$CACHE_GB" ;;
  esac
done
# Run the server last so a kept server never competes for resources with local tests.
for step in "$@"; do
  if [ "$step" = api ]; then api_check; break; fi
done
echo; echo "===== SUMMARY ($(date '+%F %T'), cache ${CACHE_GB} GiB) ====="; cat "$SUMMARY"
if grep -q '^FAIL' "$SUMMARY"; then exit 1; fi
exit 0
