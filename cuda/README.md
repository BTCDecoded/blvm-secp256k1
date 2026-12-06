# blvm-secp256k1 CUDA

BLVM-owned CUDA batch ECDSA / BIP-340 Schnorr verify. No UltrafastSecp256k1 / `libufsecp`.

Portable PTX (`cuda/blvm_secp_gpu.ptx.zlib`, `.version 7.0`, `.target sm_75`) is embedded directly into the Rust crate on 64-bit targets (`x86_64` / `aarch64`) and loaded at runtime via the CUDA Driver API (`libcuda.so.1` on Linux, `nvcuda.dll` on Windows).

- **No `nvcc` or CUDA toolkit is needed at build time.**
- **No `libcudart` is linked or loaded at runtime** — only the standard NVIDIA driver library (`libcuda.so.1` / `nvcuda.dll`).
- **Never a build or runtime failure mode:** if no NVIDIA driver or GPU is present at runtime, or if `BLVM_SECP_GPU=0` is set, calls stay transparently on the CPU path.

## Regenerating the embedded PTX

Only needed after modifying `cuda/include/*.cuh`:

```bash
./cuda/build_ptx.sh
```

This compiles `cuda/src/kernels.cu` to `.version 7.0` / `compute_75` PTX, validates it with `ptxas`, and updates `cuda/blvm_secp_gpu.ptx.zlib`.

## Runtime (`BLVM_SECP_GPU*`)

| Var | Meaning |
|-----|---------|
| `BLVM_SECP_GPU=0` | Disable GPU acceleration at runtime (CPU only) |
| `BLVM_SECP_GPU_BATCH_MIN` | Minimum ECDSA batch size for GPU dispatch (default **1024**) |
| `BLVM_SECP_GPU_SCHNORR_BATCH_MIN` | Minimum Schnorr batch size for GPU dispatch (default **256**) |
| `BLVM_SECP_GPU_CTXS` | Number of GPU stream slots (default **1**, clamp 1..=16) |
| `BLVM_SECP_GPU_SUBMITTERS=1` | Dedicated submitter threads owning stream slots |
| `BLVM_SECP_GPU_TRY_LOCK=1` | Fall back to CPU when all stream slots are busy |
| `BLVM_SECP_GPU_TIMERS=1` | Accumulate and periodically print lock/pack/kernel timing |
| `BLVM_SECP_GPU_HOST_BRIDGE=1` | Debug only: run CUDA launch, then fill verdicts via Rust CPU verify |

**Fail-closed init KAT:** after loading the PTX module, an init KAT (known ECDSA + BIP-340 accept, high-S reject, `r >= p` reject) must pass before any GPU slot is exposed; otherwise the pool is not created and verification stays on CPU. Wire encodings use `fe_set_b32_limit` (reject `x/r >= p`). GPU path is public verify only — no secrets.

## Bench

```bash
cargo bench --bench gpu_batch
# prints a quick CPU vs GPU table (ungated), then Criterion arms
```

Launch path: per-device primary context + shared PTX module, non-blocking streams, 128-thread blocks (heavy EC kernels), grow-only device buffers.
