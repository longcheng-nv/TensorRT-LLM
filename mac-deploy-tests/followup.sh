#!/bin/zsh
# Recheck the lossless API, multimodal prompts, structured output, quantization and runtime knobs.
# Validation owns its server. Select a free PORT, leaving the user's service untouched.
set -eu
TESTS=${0:A:h}
export DSV41_VERIFY_DIR="${DSV41_VERIFY_DIR:-/Users/loncheng/Models/logs/1214/followup}"
export CACHE_GB=${CACHE_GB:-9} DSV41_QUANT_LAYERS=${DSV41_QUANT_LAYERS:-2}
export SO_THINK_MAX_TOKENS=${SO_THINK_MAX_TOKENS:-3000}
KEEP_SERVER=0 "$TESTS/verify_deployment.sh" offline structured quantdamage api
"$TESTS/tune_runtime_knobs.sh" >"$DSV41_VERIFY_DIR/followup-knobs.log" 2>&1
