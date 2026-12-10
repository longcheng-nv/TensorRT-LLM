#!/usr/bin/env bash
# Build the optional libm helper of the IB pose builder (pycartcaas/core2d/ib.py, opt-in PCC_LIBM_HELPER).
# The flags keep every element a scalar glibc call (no pow(x, 2) -> x*x folding, no vector libm, no FMA
# contraction), so the results are bit-identical to Python's math.pow / math.asin / math.cos.
set -euo pipefail
cd "$(dirname "$0")"
artifact=$(mktemp ./libpcc_libm-XXXXXXXX.so)
trap 'rm -f "$artifact"' EXIT
"${CC:-gcc}" -O2 -fPIC -shared -fno-builtin -fno-fast-math -ffp-contract=off -o "$artifact" pcc_libm.c -lm
chmod 755 "$artifact"
mv -f "$artifact" libpcc_libm.so
echo "built $(pwd)/libpcc_libm.so"
echo "enable with: export PCC_LIBM_HELPER=$(pwd)/libpcc_libm.so"
