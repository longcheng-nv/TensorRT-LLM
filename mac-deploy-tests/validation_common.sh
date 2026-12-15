# Shared by the local Bash and zsh validation drivers.
REPO=/Users/loncheng/Models/DeepInfer-Mac
PY="$REPO/.venv/bin/python"
MODEL="${DSV41_MODEL:-/Users/loncheng/Models/dsv41-mac}"
export DSV41_MODEL="$MODEL"
export DSV41_REF="${DSV41_REF:-/Users/loncheng/Models/DeepSeek-V4.1-Flash-1214-ref/inference}"
export DSV41_TOKENIZER="${DSV41_TOKENIZER:-${DSV41_REF%/}/../tokenizer.json}"
export DSV41_API_MODEL=deepseek-flash PYTHONDONTWRITEBYTECODE=1
unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy ALL_PROXY all_proxy DEEPINFER_KV_DIR
PORT="${PORT:-8000}"
VERIFY_URL="http://127.0.0.1:$PORT"
VERIFY_PID=''

validate_cache_size() {
  awk -v gb="$CACHE_GB" 'BEGIN { exit !(gb ~ /^[0-9]+([.][0-9]+)?$/ && gb >= 6 && gb <= 16) }' ||
    { echo "CACHE_GB must be between 6 and 16" >&2; return 1; }
}

require_complete_model() {
  local doc
  doc=$(cd "$REPO" && "$PY" -m deepinfer_mac doctor --model "$MODEL") || return 1
  printf '%s\n' "$doc"
  printf '%s\n' "$doc" | grep -q 'conversion: complete' && printf '%s\n' "$doc" | grep -q '^ready to run$'
}

stop_validation_server() {
  if [ -n "$VERIFY_PID" ]; then
    kill -TERM "$VERIFY_PID" 2>/dev/null || true
    wait "$VERIFY_PID" 2>/dev/null || true
    VERIFY_PID=''
  fi
}

start_validation_server() {
  local logfile="$1" n
  shift
  if lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
    echo "Port $PORT already in use. Choose a free PORT for validation." >&2
    return 1
  fi
  (cd "$REPO" && exec nohup "$PY" -m deepinfer_mac serve "$@" --model "$MODEL" \
    --cache-gb "$CACHE_GB" --host 127.0.0.1 --port "$PORT") >"$logfile" 2>&1 </dev/null &
  VERIFY_PID=$!
  for n in $(seq 1 150); do
    kill -0 "$VERIFY_PID" 2>/dev/null || break
    if curl --noproxy '*' -fs -m 3 "$VERIFY_URL/v1/models" | grep -q deepseek-flash &&
       lsof -nP -a -p "$VERIFY_PID" -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
      return 0
    fi
    sleep 2
  done
  tail -n 8 "$logfile" >&2
  stop_validation_server
  return 1
}

trap stop_validation_server EXIT
trap 'exit 130' INT TERM HUP
