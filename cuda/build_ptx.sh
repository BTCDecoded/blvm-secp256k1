#!/usr/bin/env bash
# Regenerate cuda/blvm_secp_gpu.ptx.zlib from cuda/include/*.cuh.
#
# Normal `cargo build` does NOT invoke this script or require nvcc — it embeds
# the checked-in compressed PTX and loads it at runtime via libcuda Driver API.
# Run this script only after editing cuda/include/*.cuh.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NVCC="${NVCC:-$(command -v nvcc || echo /opt/cuda/bin/nvcc)}"
PTXAS="${PTXAS:-$(dirname "$NVCC")/ptxas}"
ARCH="${BLVM_PTX_ARCH:-compute_75}"
PTX_VERSION="${BLVM_PTX_VERSION:-7.0}"
OUT="${SCRIPT_DIR}/blvm_secp_gpu.ptx.zlib"

if [[ ! -x "$NVCC" ]]; then
    echo "error: nvcc not found (set NVCC=/path/to/nvcc)" >&2
    exit 1
fi

TMP_DIR="$(mktemp -d)"
trap 'rm -f "$TMP_DIR/raw.ptx" "$TMP_DIR/norm.ptx" "$TMP_DIR/test.cubin"; rmdir "$TMP_DIR"' EXIT

"$NVCC" --ptx -O3 -std=c++17 "-arch=${ARCH}" \
    -I "${SCRIPT_DIR}/include" \
    "${SCRIPT_DIR}/src/kernels.cu" \
    -o "$TMP_DIR/raw.ptx"

python3 - "$TMP_DIR/raw.ptx" "$TMP_DIR/norm.ptx" "$OUT" "$PTX_VERSION" << 'PY'
import re, sys, zlib

raw_path, norm_path, out_path, ptx_ver = sys.argv[1:5]
raw = open(raw_path, "r", encoding="utf-8").read()
stripped = "\n".join(
    line for line in raw.splitlines()
    if line.strip() and not line.lstrip().startswith("//")
) + "\n"

norm, count = re.subn(r"^\.version [0-9.]+", f".version {ptx_ver}", stripped, count=1, flags=re.M)
if count != 1:
    sys.exit("error: failed to rewrite .version header in PTX")

for sym in ("blvm_ecdsa_verify_batch_kernel", "blvm_schnorr_verify_batch_kernel"):
    if f".visible .entry {sym}(" not in norm:
        sys.exit(f"error: missing expected PTX entry {sym}")

with open(norm_path, "w", encoding="utf-8") as f:
    f.write(norm)

comp = zlib.compress(norm.encode("utf-8"), level=9)
with open(out_path, "wb") as f:
    f.write(comp)

print(f"wrote {out_path}: ptx={len(norm):,} bytes -> zlib={len(comp):,} bytes (.version {ptx_ver})")
PY

if [[ -x "$PTXAS" ]]; then
    SM_ARCH="${ARCH/compute_/sm_}"
    "$PTXAS" "-arch=${SM_ARCH}" "$TMP_DIR/norm.ptx" -o "$TMP_DIR/test.cubin"
    echo "ptxas validation passed for ${SM_ARCH} (.version ${PTX_VERSION})"
fi
