#!/bin/bash
# Local macOS SDK build for dsh-v0.3.0-rc.2. PyPI does not yet provide a matching
# runtime wheel. Keep the tagged client and launch the official npm CLI with a
# private Node. The old environment stays usable until the new one passes checks.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd -P)"
target="${1:-$here/../../dsh/venv}"
[ "$(uname -s)-$(uname -m)" = Darwin-arm64 ] || { echo "Requires macOS arm64" >&2; exit 1; }
if ifconfig | grep -Eq 'inet 172\.20\.10\.'; then echo "请先切离 iPhone 热点" >&2; exit 1; fi
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
mkdir -p "$(dirname "$target")"
target="$(cd "$(dirname "$target")" && pwd -P)/$(basename "$target")"
if [[ -L "$target" || ( -e "$target" && ! -f "$target/pyvenv.cfg" ) ]]; then
  echo "Refusing to replace a symlink or non-venv: $target" >&2
  exit 1
fi
work="$(mktemp -d "$(dirname "$target")/.dsh-setup.XXXXXXXX")"
trap 'rm -rf -- "$work"' EXIT
stage="$work/venv"
uv venv --relocatable --python 3.12 "$stage"
mkdir -p "$work/home" "$work/sdk/deepseek_harness" "$work/sdk/deepseek_harness_runtime" "$stage/dsh-runtime"
export DSH_HOME="$work/home" DSH_TELEMETRY_MODE=DISABLED DEEPSEEK_API_KEY=local DEEPSEEK_BASE_URL=http://127.0.0.1:8000
cd "$work"

# The tarball hash is from https://nodejs.org/dist/v24.24.0/SHASUMS256.txt.
file=node-v24.24.0-darwin-arm64.tar.gz
curl -fsSL --retry 3 "https://nodejs.org/dist/v24.24.0/$file" -o "$file"
echo "a729e07b7a04780eaf657544ab0a6d6c25a64a06f835cbc4caf50d9fe4126e14  $file" | shasum -a 256 -c -
tar -xzf "$file"
node="$work/node-v24.24.0-darwin-arm64/bin"
cp "$node/node" "$stage/dsh-runtime/node"
cp "$node/../LICENSE" "$stage/dsh-runtime/NODE-LICENSE"
cp "$here/dsh-runtime/"package*.json "$stage/dsh-runtime/"
(
  cd "$stage/dsh-runtime"
  PATH="$node:$PATH" npm ci --registry=https://registry.npmjs.org/ --ignore-scripts --no-audit --no-fund
  # macOS arm64 prebuilds ship in the locked dependencies.
  chmod +x node_modules/node-pty/prebuilds/darwin-arm64/spawn-helper
)

# The release tag pins both the client and the CLI launcher. No changes to the
# RPC client. The local wheel combines both modules and selects the npm carrier.
src=https://raw.githubusercontent.com/deepseek-ai/deepseek-harness/3c8592f5417a5cb74e52832ac656260f3a3b58ee
for f in __init__.py api.py client.py errors.py models.py office.py; do
  curl -fsSL --retry 3 "$src/python/sdk/src/deepseek_harness/$f" -o "sdk/deepseek_harness/$f"
done
for f in __init__.py _resources.py deepseek-harness-runtime.json; do
  curl -fsSL --retry 3 "$src/python/sdk-runtime/src/deepseek_harness_runtime/$f" -o "sdk/deepseek_harness_runtime/$f"
done
curl -fsSL --retry 3 "$src/LICENSE" -o sdk/LICENSE
"$stage/bin/python" - <<'PY'
from pathlib import Path
p = Path("sdk/deepseek_harness_runtime/__init__.py")
text = p.read_text()
key = '    if selected is None or selected == "exe":'
assert text.count(key) == 1
p.write_text(text.replace(key, '''    if selected is None:
        root = Path(sys.prefix) / "dsh-runtime"
        return str(root / "node"), str(root / "node_modules/@deepseek-ai/dsh/lib/bin.js")
    if selected == "exe":'''))
PY
cat > sdk/pyproject.toml <<'TOML'
[build-system]
requires = ["hatchling==1.32.0"]
build-backend = "hatchling.build"
[project]
name = "deepseek-harness-sdk"
version = "0.3.0rc2+local.npm"
requires-python = ">=3.10"
dependencies = ["pydantic>=2.12,<3"]
license = "MIT"
[project.scripts]
dsh = "deepseek_harness_runtime:main"
[tool.hatch.build.targets.wheel]
packages = ["deepseek_harness", "deepseek_harness_runtime"]
TOML
uv pip install --python "$stage/bin/python" -c "$here/constraints-dsh.txt" ./sdk prompt-toolkit wcwidth
uv pip check --python "$stage/bin/python"
"$stage/bin/python" -c 'import prompt_toolkit; from wcwidth import grapheme_boundary_before, iter_graphemes'
"$stage/bin/python" -c 'from deepseek_harness import DeepSeekHarness, ResumeSessionOptions'
[ "$("$stage/bin/dsh" --version)" = "0.3.0-rc.2" ]
for profile in sdk-minimal web; do
  "$stage/bin/dsh" --profile "$profile" --patch "$here/patches/$profile.local.yml" --dump-config > "$work/$profile.yml"
  grep -q "DeepSeek-V4.1-Flash-1214" "$work/$profile.yml"
done

# Retain any existing environment beside the replacement, away from user homes.
backup=""
if [ -d "$target" ]; then
  backup="$target.before-$(date +%Y%m%d-%H%M%S)"
  [ ! -e "$backup" ] || exit 1
  mv "$target" "$backup"
  echo "Previous SDK: $backup"
fi
if ! mv "$stage" "$target"; then
  if [ -n "$backup" ]; then mv "$backup" "$target"; fi
  exit 1
fi
if [ "$("$target/bin/dsh" --version)" != "0.3.0-rc.2" ]; then
  mv "$target" "$stage"
  if [ -n "$backup" ]; then mv "$backup" "$target"; fi
  exit 1
fi
echo "DeepSeek Harness 0.3.0-rc.2 → $target"
