# Shared settings for the single-checkpoint 1214 conversion scripts (zsh).
REPO=/Users/loncheng/Models/DeepInfer-Mac
PY="$REPO/.venv/bin/python"
MODEL="${DSV41_MODEL:-/Users/loncheng/Models/dsv41-mac}"
LOGS="${DSV41_CONVERT_DIR:-/Users/loncheng/Models/logs/1214}"
MODEL=${MODEL:A}
LOGS=${LOGS:A}
LOG="$LOGS/convert-full.log"
PIDFILE="$LOGS/converter.pid"
export DSV41_MODEL="$MODEL"
export DSV41_VERIFY_DIR="${DSV41_VERIFY_DIR:-$LOGS/verify}"
unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy ALL_PROXY all_proxy

# Read the endpoint from the same pinned source as the converter.
checkpoint_probe() {
  (cd "$REPO" && "$PY" -B -c 'from deepinfer_mac.convert import hf; print(hf.url("model-00021-of-00048.safetensors"))')
}

check_conversion_host() {
  pmset -g batt | grep -q 'AC Power' || { echo 'AC power required'; return 1; }
  ioreg -r -k AppleClamshellState -d 4 | grep -q '"AppleClamshellState" = No' ||
    { echo 'Check that the MacBook lid is open'; return 1; }
  local addrs
  addrs=$(ifconfig | awk '$1=="inet" && $2!="127.0.0.1" { print $2 }')
  if [[ -z "$addrs" ]] || echo "$addrs" | grep -q '^172\.20\.10\.'; then
    echo 'Network unavailable or iPhone hotspot detected'
    return 1
  fi
}

check_conversion_target() {
  (cd "$REPO" && "$PY" -B - "$MODEL" <<'PY'
from pathlib import Path
import sys
from deepinfer_mac.convert import remote
root = Path(sys.argv[1])
if root.exists() and any(root.iterdir()):
    remote.check_source(root)
PY
  )
}

conversion_pid() {
  local pid cmd
  [ -f "$PIDFILE" ] || return 1
  pid=$(cat "$PIDFILE")
  [[ "$pid" = <1-> ]] || return 1
  cmd=$(ps -p "$pid" -o command= 2>/dev/null) || return 1
  [[ "$cmd " = *" -m deepinfer_mac.convert.remote --out $MODEL "* ]] || return 1
  echo "$pid"
}
