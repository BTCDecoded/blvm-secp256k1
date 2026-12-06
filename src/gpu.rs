//! In-tree CUDA GPU batch verify via embedded portable PTX and the CUDA Driver API.
//!
//! No `nvcc`, no `libcudart`, and no link-time CUDA dependency. Portable PTX
//! (`cuda/blvm_secp_gpu.ptx.zlib`) is embedded at compile time and loaded at
//! runtime through [`cuda_dyn`] (`libcuda.so.1` / `nvcuda.dll`) whenever an
//! NVIDIA driver and device are available. Otherwise calls transparently fall
//! back to the CPU path.
//!
//! ## Runtime policy
//! - **Default on** when the NVIDIA driver + PTX load + init KAT succeed.
//! - Opt out: `BLVM_SECP_GPU=0` (also `false` / `off` / `no`).
//! - Batch threshold: `BLVM_SECP_GPU_BATCH_MIN` (default **1024**; below this GPU loses to CPU).
//! - Context pool: `BLVM_SECP_GPU_CTXS` (default **1**).
//! - `BLVM_SECP_GPU_TRY_LOCK=1`: busy slots → `None` (CPU fallback).
//! - `BLVM_SECP_GPU_TIMERS=1`: accumulate lock/pack/kernel ns; log periodically.
//! - `BLVM_SECP_GPU_SUBMITTERS=1`: dedicated submitter threads own ctx mutexes.
//! - `BLVM_SECP_GPU_HOST_BRIDGE=1`: ignore device verdicts; fill via CPU (debug only).
//! - Pool create runs a device init KAT; failure → no GPU pool (CPU only).
//! - Compact SoA (`[[u8;32]]` / `33` / `64`) passed as contiguous pointers.

use std::cell::Cell;
use std::collections::HashMap;
use std::ffi::CStr;
use std::os::raw::c_void;
use std::ptr;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::Instant;

#[path = "cuda_dyn.rs"]
mod cuda_dyn;

use cuda_dyn::{
    CU_STREAM_NON_BLOCKING, CUDA_SUCCESS, CuContext, CuDevice, CuDevicePtr, CuFunction, CuModule,
    CuResult, CuStream, CudaDriver,
};

/// Zlib-compressed portable PTX (`.version 7.0`, `.target sm_75`), built from
/// `cuda/src/kernels.cu` via `cuda/build_ptx.sh`.
const EMBEDDED_PTX_ZLIB: &[u8] = include_bytes!("../cuda/blvm_secp_gpu.ptx.zlib");

const ECDSA_KERNEL_NAME: &CStr = c"blvm_ecdsa_verify_batch_kernel";
const SCHNORR_KERNEL_NAME: &CStr = c"blvm_schnorr_verify_batch_kernel";

/// 128 threads/block: heavy-register EC kernels lose occupancy at 256.
const THREADS_PER_BLOCK: u32 = 128;

/// Default minimum batch size for GPU launch (overridable via `BLVM_SECP_GPU_BATCH_MIN`).
/// Tuned above the CPU↔GPU crossover (~1k sigs on current Zeus benches).
pub const GPU_BATCH_MIN: usize = 1024;

/// Default minimum Schnorr batch size for GPU launch (overridable via
/// `BLVM_SECP_GPU_SCHNORR_BATCH_MIN`). Taproot blocks at 750k–978k commonly carry
/// 256–511 Schnorr signatures, below the 512–1024 ECDSA floor.
pub const GPU_SCHNORR_BATCH_MIN: usize = 256;

thread_local! {
    static TLS_CU_CTX: Cell<CuContext> = const { Cell::new(ptr::null_mut()) };
}

fn ensure_ctx(drv: &CudaDriver, cu_ctx: CuContext) -> Result<(), CuResult> {
    if TLS_CU_CTX.with(|c| c.get()) == cu_ctx {
        return Ok(());
    }
    let rc = unsafe { (drv.cu_ctx_set_current)(cu_ctx) };
    if rc != CUDA_SUCCESS {
        return Err(rc);
    }
    TLS_CU_CTX.with(|c| c.set(cu_ctx));
    Ok(())
}

/// Shared per-device CUDA state: retained primary context, loaded PTX module,
/// kernel handles, and read-only `PRE_G` / `PRE_G_128` tables.
struct DeviceRuntime {
    drv: &'static CudaDriver,
    device: CuDevice,
    cu_ctx: CuContext,
    module: CuModule,
    ecdsa_fn: CuFunction,
    schnorr_fn: CuFunction,
    d_pre_g: CuDevicePtr,
    d_pre_g_128: CuDevicePtr,
}

// SAFETY: CUDA primary contexts, modules, functions, and read-only device allocations
// are safe to share across threads; each thread binds `cu_ctx` via `ensure_ctx`.
unsafe impl Send for DeviceRuntime {}
unsafe impl Sync for DeviceRuntime {}

impl Drop for DeviceRuntime {
    fn drop(&mut self) {
        let _ = ensure_ctx(self.drv, self.cu_ctx);
        unsafe {
            if self.d_pre_g != 0 {
                let _ = (self.drv.cu_mem_free)(self.d_pre_g);
            }
            if self.d_pre_g_128 != 0 {
                let _ = (self.drv.cu_mem_free)(self.d_pre_g_128);
            }
            if !self.module.is_null() {
                let _ = (self.drv.cu_module_unload)(self.module);
            }
            let _ = (self.drv.cu_device_primary_ctx_release)(self.device);
        }
        TLS_CU_CTX.with(|c| {
            if c.get() == self.cu_ctx {
                c.set(ptr::null_mut());
            }
        });
    }
}

impl DeviceRuntime {
    fn create(drv: &'static CudaDriver, device_index: u32, ptx_nul: &[u8]) -> Result<Self, String> {
        let mut device: CuDevice = 0;
        let rc = unsafe { (drv.cu_device_get)(&mut device, device_index as i32) };
        if rc != CUDA_SUCCESS {
            return Err(format!("cuDeviceGet({device_index}) rc={rc}"));
        }

        let mut cu_ctx: CuContext = ptr::null_mut();
        let rc = unsafe { (drv.cu_device_primary_ctx_retain)(&mut cu_ctx, device) };
        if rc != CUDA_SUCCESS || cu_ctx.is_null() {
            return Err(format!("cuDevicePrimaryCtxRetain({device_index}) rc={rc}"));
        }

        if let Err(rc) = ensure_ctx(drv, cu_ctx) {
            unsafe {
                let _ = (drv.cu_device_primary_ctx_release)(device);
            }
            return Err(format!("cuCtxSetCurrent({device_index}) rc={rc}"));
        }

        let mut module: CuModule = ptr::null_mut();
        let rc = unsafe { (drv.cu_module_load_data)(&mut module, ptx_nul.as_ptr().cast()) };
        if rc != CUDA_SUCCESS || module.is_null() {
            unsafe {
                let _ = (drv.cu_device_primary_ctx_release)(device);
            }
            return Err(format!("cuModuleLoadData({device_index}) rc={rc}"));
        }

        let mut ecdsa_fn: CuFunction = ptr::null_mut();
        let rc_e = unsafe {
            (drv.cu_module_get_function)(&mut ecdsa_fn, module, ECDSA_KERNEL_NAME.as_ptr())
        };
        let mut schnorr_fn: CuFunction = ptr::null_mut();
        let rc_s = unsafe {
            (drv.cu_module_get_function)(&mut schnorr_fn, module, SCHNORR_KERNEL_NAME.as_ptr())
        };
        if rc_e != CUDA_SUCCESS
            || ecdsa_fn.is_null()
            || rc_s != CUDA_SUCCESS
            || schnorr_fn.is_null()
        {
            unsafe {
                let _ = (drv.cu_module_unload)(module);
                let _ = (drv.cu_device_primary_ctx_release)(device);
            }
            return Err(format!(
                "cuModuleGetFunction({device_index}) ecdsa={rc_e} schnorr={rc_s}"
            ));
        }

        let (pre_g, pre_g_128) = crate::ecmult::pre_g_table_bytes();
        const N_ENTRIES: usize = 8192;
        debug_assert_eq!(pre_g.len(), N_ENTRIES * 64);
        debug_assert_eq!(pre_g_128.len(), N_ENTRIES * 64);

        let mut d_pre_g: CuDevicePtr = 0;
        let mut d_pre_g_128: CuDevicePtr = 0;
        let alloc_ok = unsafe {
            (drv.cu_mem_alloc)(&mut d_pre_g, pre_g.len()) == CUDA_SUCCESS
                && (drv.cu_mem_alloc)(&mut d_pre_g_128, pre_g_128.len()) == CUDA_SUCCESS
                && (drv.cu_memcpy_htod)(d_pre_g, pre_g.as_ptr().cast(), pre_g.len()) == CUDA_SUCCESS
                && (drv.cu_memcpy_htod)(d_pre_g_128, pre_g_128.as_ptr().cast(), pre_g_128.len())
                    == CUDA_SUCCESS
        };
        if !alloc_ok {
            unsafe {
                if d_pre_g != 0 {
                    let _ = (drv.cu_mem_free)(d_pre_g);
                }
                if d_pre_g_128 != 0 {
                    let _ = (drv.cu_mem_free)(d_pre_g_128);
                }
                let _ = (drv.cu_module_unload)(module);
                let _ = (drv.cu_device_primary_ctx_release)(device);
            }
            return Err(format!("PRE_G upload failed on device={device_index}"));
        }

        Ok(Self {
            drv,
            device,
            cu_ctx,
            module,
            ecdsa_fn,
            schnorr_fn,
            d_pre_g,
            d_pre_g_128,
        })
    }
}

/// Per-slot CUDA execution stream and grow-only device scratch buffers.
struct GpuState {
    dev: Arc<DeviceRuntime>,
    device_index: u32,
    stream: CuStream,
    d_msgs: CuDevicePtr,
    d_pks: CuDevicePtr,
    d_sigs: CuDevicePtr,
    d_out: CuDevicePtr,
    cap_msgs: usize,
    cap_pks: usize,
    cap_sigs: usize,
    cap_out: usize,
}

// SAFETY: each slot is serialized behind its own Mutex and calls `ensure_ctx` before use.
unsafe impl Send for GpuState {}

impl Drop for GpuState {
    fn drop(&mut self) {
        let _ = ensure_ctx(self.dev.drv, self.dev.cu_ctx);
        unsafe {
            if self.d_msgs != 0 {
                let _ = (self.dev.drv.cu_mem_free)(self.d_msgs);
            }
            if self.d_pks != 0 {
                let _ = (self.dev.drv.cu_mem_free)(self.d_pks);
            }
            if self.d_sigs != 0 {
                let _ = (self.dev.drv.cu_mem_free)(self.d_sigs);
            }
            if self.d_out != 0 {
                let _ = (self.dev.drv.cu_mem_free)(self.d_out);
            }
            if !self.stream.is_null() {
                let _ = (self.dev.drv.cu_stream_destroy)(self.stream);
            }
        }
    }
}

impl GpuState {
    fn create(dev: Arc<DeviceRuntime>, device_index: u32) -> Result<Self, CuResult> {
        ensure_ctx(dev.drv, dev.cu_ctx)?;
        let mut stream: CuStream = ptr::null_mut();
        let rc = unsafe { (dev.drv.cu_stream_create)(&mut stream, CU_STREAM_NON_BLOCKING) };
        if rc != CUDA_SUCCESS || stream.is_null() {
            return Err(rc);
        }
        Ok(Self {
            dev,
            device_index,
            stream,
            d_msgs: 0,
            d_pks: 0,
            d_sigs: 0,
            d_out: 0,
            cap_msgs: 0,
            cap_pks: 0,
            cap_sigs: 0,
            cap_out: 0,
        })
    }

    fn ensure_buf(
        drv: &CudaDriver,
        ptr: &mut CuDevicePtr,
        cap: &mut usize,
        need: usize,
    ) -> Result<(), CuResult> {
        if *cap >= need {
            return Ok(());
        }
        if *ptr != 0 {
            let _ = unsafe { (drv.cu_mem_free)(*ptr) };
            *ptr = 0;
            *cap = 0;
        }
        let mut new_ptr: CuDevicePtr = 0;
        let rc = unsafe { (drv.cu_mem_alloc)(&mut new_ptr, need) };
        if rc != CUDA_SUCCESS || new_ptr == 0 {
            return Err(rc);
        }
        *ptr = new_ptr;
        *cap = need;
        Ok(())
    }

    fn launch_batch(
        &mut self,
        msg_hashes32: *const u8,
        pubkeys: *const u8,
        sigs64: *const u8,
        count: usize,
        out_results: *mut u8,
        ecdsa: bool,
    ) -> Result<(), CuResult> {
        if count == 0 {
            return Ok(());
        }
        let drv = self.dev.drv;
        ensure_ctx(drv, self.dev.cu_ctx)?;

        let pk_stride = if ecdsa { 33 } else { 32 };
        let msg_bytes = count * 32;
        let pk_bytes = count * pk_stride;
        let sig_bytes = count * 64;

        Self::ensure_buf(drv, &mut self.d_msgs, &mut self.cap_msgs, msg_bytes)?;
        Self::ensure_buf(drv, &mut self.d_pks, &mut self.cap_pks, pk_bytes)?;
        Self::ensure_buf(drv, &mut self.d_sigs, &mut self.cap_sigs, sig_bytes)?;
        Self::ensure_buf(drv, &mut self.d_out, &mut self.cap_out, count)?;

        // Direct pageable H2D — pinned staging added host memcpy and slowed 1k–4k batches.
        unsafe {
            let rc = (drv.cu_memcpy_htod_async)(
                self.d_msgs,
                msg_hashes32.cast(),
                msg_bytes,
                self.stream,
            );
            if rc != CUDA_SUCCESS {
                return Err(rc);
            }
            let rc = (drv.cu_memcpy_htod_async)(self.d_pks, pubkeys.cast(), pk_bytes, self.stream);
            if rc != CUDA_SUCCESS {
                return Err(rc);
            }
            let rc = (drv.cu_memcpy_htod_async)(self.d_sigs, sigs64.cast(), sig_bytes, self.stream);
            if rc != CUDA_SUCCESS {
                return Err(rc);
            }

            let blocks = count.div_ceil(THREADS_PER_BLOCK as usize) as u32;
            let mut d_msgs = self.d_msgs;
            let mut d_pks = self.d_pks;
            let mut d_sigs = self.d_sigs;
            let mut d_out = self.d_out;
            let mut n_arg = count as u64;

            let rc = if ecdsa {
                let mut d_pre_g = self.dev.d_pre_g;
                let mut d_pre_g_128 = self.dev.d_pre_g_128;
                let mut params: [*mut c_void; 7] = [
                    (&mut d_msgs as *mut CuDevicePtr).cast(),
                    (&mut d_pks as *mut CuDevicePtr).cast(),
                    (&mut d_sigs as *mut CuDevicePtr).cast(),
                    (&mut d_out as *mut CuDevicePtr).cast(),
                    (&mut n_arg as *mut u64).cast(),
                    (&mut d_pre_g as *mut CuDevicePtr).cast(),
                    (&mut d_pre_g_128 as *mut CuDevicePtr).cast(),
                ];
                (drv.cu_launch_kernel)(
                    self.dev.ecdsa_fn,
                    blocks,
                    1,
                    1,
                    THREADS_PER_BLOCK,
                    1,
                    1,
                    0,
                    self.stream,
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                )
            } else {
                let mut params: [*mut c_void; 5] = [
                    (&mut d_msgs as *mut CuDevicePtr).cast(),
                    (&mut d_pks as *mut CuDevicePtr).cast(),
                    (&mut d_sigs as *mut CuDevicePtr).cast(),
                    (&mut d_out as *mut CuDevicePtr).cast(),
                    (&mut n_arg as *mut u64).cast(),
                ];
                (drv.cu_launch_kernel)(
                    self.dev.schnorr_fn,
                    blocks,
                    1,
                    1,
                    THREADS_PER_BLOCK,
                    1,
                    1,
                    0,
                    self.stream,
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                )
            };
            if rc != CUDA_SUCCESS {
                return Err(rc);
            }

            let rc = (drv.cu_memcpy_dtoh_async)(out_results.cast(), self.d_out, count, self.stream);
            if rc != CUDA_SUCCESS {
                return Err(rc);
            }
            let rc = (drv.cu_stream_synchronize)(self.stream);
            if rc != CUDA_SUCCESS {
                return Err(rc);
            }
        }
        Ok(())
    }
}

struct GpuPool {
    slots: Vec<Mutex<Option<GpuState>>>,
    rr: AtomicUsize,
}

fn env_disabled(name: &str) -> bool {
    match std::env::var(name) {
        Ok(v) => matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no"
        ),
        Err(_) => false,
    }
}

fn env_truthy(name: &str) -> bool {
    matches!(
        std::env::var(name)
            .ok()
            .as_deref()
            .map(str::trim)
            .map(str::to_ascii_lowercase)
            .as_deref(),
        Some("1") | Some("true") | Some("yes") | Some("on")
    )
}

/// Runtime batch-size floor (default [`GPU_BATCH_MIN`]).
pub fn gpu_batch_min() -> usize {
    static MIN: OnceLock<usize> = OnceLock::new();
    *MIN.get_or_init(|| {
        std::env::var("BLVM_SECP_GPU_BATCH_MIN")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n >= 1)
            .unwrap_or(GPU_BATCH_MIN)
    })
}

pub(crate) fn parse_schnorr_batch_min(env_val: Option<&str>, ecdsa_min: usize) -> usize {
    env_val
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&n| n >= 1)
        .unwrap_or_else(|| GPU_SCHNORR_BATCH_MIN.min(ecdsa_min.max(1)))
}

/// Runtime Schnorr batch-size floor (`BLVM_SECP_GPU_SCHNORR_BATCH_MIN`, default
/// `min(GPU_SCHNORR_BATCH_MIN, gpu_batch_min())`).
pub fn gpu_schnorr_batch_min() -> usize {
    static MIN: OnceLock<usize> = OnceLock::new();
    *MIN.get_or_init(|| {
        parse_schnorr_batch_min(
            std::env::var("BLVM_SECP_GPU_SCHNORR_BATCH_MIN")
                .ok()
                .as_deref(),
            gpu_batch_min(),
        )
    })
}

/// Number of GPU contexts in the pool (default 1, clamp 1..=16).
pub fn gpu_ctx_count() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("BLVM_SECP_GPU_CTXS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(1)
            .clamp(1, 16)
    })
}

fn gpu_try_lock_from_env() -> bool {
    env_truthy("BLVM_SECP_GPU_TRY_LOCK")
}

fn gpu_timers_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_truthy("BLVM_SECP_GPU_TIMERS"))
}

fn gpu_submitters_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_truthy("BLVM_SECP_GPU_SUBMITTERS"))
}

/// Cheap Phase-0 / soak GPU timers (opt-in via `BLVM_SECP_GPU_TIMERS=1`).
pub struct GpuTimerSnapshot {
    pub calls: u64,
    pub sigs: u64,
    pub lock_ns: u64,
    pub pack_ns: u64,
    pub kernel_ns: u64,
}

struct GpuTimers {
    calls: AtomicU64,
    sigs: AtomicU64,
    lock_ns: AtomicU64,
    pack_ns: AtomicU64,
    kernel_ns: AtomicU64,
    last_log_calls: AtomicU64,
}

impl GpuTimers {
    const fn new() -> Self {
        Self {
            calls: AtomicU64::new(0),
            sigs: AtomicU64::new(0),
            lock_ns: AtomicU64::new(0),
            pack_ns: AtomicU64::new(0),
            kernel_ns: AtomicU64::new(0),
            last_log_calls: AtomicU64::new(0),
        }
    }

    fn record(&self, n: usize, lock_ns: u64, pack_ns: u64, kernel_ns: u64) {
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.sigs.fetch_add(n as u64, Ordering::Relaxed);
        self.lock_ns.fetch_add(lock_ns, Ordering::Relaxed);
        self.pack_ns.fetch_add(pack_ns, Ordering::Relaxed);
        self.kernel_ns.fetch_add(kernel_ns, Ordering::Relaxed);
        let calls = self.calls.load(Ordering::Relaxed);
        let last = self.last_log_calls.load(Ordering::Relaxed);
        if (calls == 1 || calls.saturating_sub(last) >= 64)
            && self
                .last_log_calls
                .compare_exchange(last, calls, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
        {
            let snap = self.snapshot();
            let total = snap.lock_ns + snap.pack_ns + snap.kernel_ns;
            let ms = |ns: u64| ns as f64 / 1_000_000.0;
            eprintln!(
                "[BLVM_SECP_GPU_TIMERS] calls={} sigs={} lock_ms={:.1} pack_ms={:.1} \
                 kernel_ms={:.1} total_ms={:.1} avg_batch={:.0}",
                snap.calls,
                snap.sigs,
                ms(snap.lock_ns),
                ms(snap.pack_ns),
                ms(snap.kernel_ns),
                ms(total),
                if snap.calls > 0 {
                    snap.sigs as f64 / snap.calls as f64
                } else {
                    0.0
                }
            );
        }
    }

    fn snapshot(&self) -> GpuTimerSnapshot {
        GpuTimerSnapshot {
            calls: self.calls.load(Ordering::Relaxed),
            sigs: self.sigs.load(Ordering::Relaxed),
            lock_ns: self.lock_ns.load(Ordering::Relaxed),
            pack_ns: self.pack_ns.load(Ordering::Relaxed),
            kernel_ns: self.kernel_ns.load(Ordering::Relaxed),
        }
    }
}

static GPU_TIMERS: GpuTimers = GpuTimers::new();

/// Snapshot GPU timer counters (zeros if timers never enabled / no calls).
pub fn gpu_timer_snapshot() -> GpuTimerSnapshot {
    GPU_TIMERS.snapshot()
}

/// Reset GPU timer counters (for A/B cell isolation).
pub fn gpu_timer_reset() {
    GPU_TIMERS.calls.store(0, Ordering::Relaxed);
    GPU_TIMERS.sigs.store(0, Ordering::Relaxed);
    GPU_TIMERS.lock_ns.store(0, Ordering::Relaxed);
    GPU_TIMERS.pack_ns.store(0, Ordering::Relaxed);
    GPU_TIMERS.kernel_ns.store(0, Ordering::Relaxed);
    GPU_TIMERS.last_log_calls.store(0, Ordering::Relaxed);
}

/// Device self-test before trusting kernel verdicts. Fail-closed → no GPU pool.
fn device_init_kat(state: &mut GpuState) -> Result<(), &'static str> {
    // ECDSA: RFC6979 sk=1 / msg=...07 (accept) + high-S (reject).
    let ecdsa_msg: [u8; 32] = [
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 7,
    ];
    let ecdsa_pk: [u8; 33] = [
        0x02, 0x79, 0xbe, 0x66, 0x7e, 0xf9, 0xdc, 0xbb, 0xac, 0x55, 0xa0, 0x62, 0x95, 0xce, 0x87,
        0x0b, 0x07, 0x02, 0x9b, 0xfc, 0xdb, 0x2d, 0xce, 0x28, 0xd9, 0x59, 0xf2, 0x81, 0x5b, 0x16,
        0xf8, 0x17, 0x98,
    ];
    let ecdsa_sig: [u8; 64] = [
        0xcb, 0x65, 0x47, 0xdc, 0x10, 0xa2, 0x6c, 0x2b, 0xb5, 0xc8, 0xbc, 0xac, 0xdd, 0x86, 0x9a,
        0xa1, 0x04, 0x7b, 0x6f, 0x6a, 0x55, 0xa2, 0x32, 0x00, 0x3b, 0x53, 0x53, 0x38, 0x28, 0xcb,
        0xa1, 0x03, 0x1a, 0x95, 0xcd, 0xa9, 0xa2, 0xcd, 0xd0, 0x5b, 0xbd, 0x61, 0x15, 0x09, 0x74,
        0x58, 0xa7, 0x41, 0xaa, 0xf0, 0xb0, 0x37, 0x58, 0xfc, 0x2a, 0x5e, 0x4d, 0x9f, 0xe5, 0x39,
        0xc8, 0x62, 0x1e, 0x6f,
    ];
    let mut high_s_sig = ecdsa_sig;
    {
        let mut s = crate::scalar::Scalar::zero();
        let mut s_bytes = [0u8; 32];
        s_bytes.copy_from_slice(&ecdsa_sig[32..]);
        s.set_b32(&s_bytes);
        if s.is_high() {
            return Err("ECDSA init KAT fixture unexpectedly high-S");
        }
        let mut sn = crate::scalar::Scalar::zero();
        sn.negate(&s);
        if !sn.is_high() {
            return Err("ECDSA init KAT failed to build high-S");
        }
        sn.get_b32((&mut high_s_sig[32..]).try_into().unwrap());
    }

    let msgs = [ecdsa_msg, ecdsa_msg];
    let pks = [ecdsa_pk, ecdsa_pk];
    let sigs = [ecdsa_sig, high_s_sig];
    let mut out = [0u8; 2];
    if state
        .launch_batch(
            msgs.as_ptr().cast(),
            pks.as_ptr().cast(),
            sigs.as_ptr().cast(),
            2,
            out.as_mut_ptr(),
            true,
        )
        .is_err()
    {
        return Err("ECDSA init KAT launch failed");
    }
    if out[0] == 0 {
        return Err("ECDSA init KAT rejected known-good vector");
    }
    if out[1] != 0 {
        return Err("ECDSA init KAT accepted high-S");
    }

    // Schnorr: BIP340 vector 0 (accept) + r = p (reject).
    let sch_msg = [0u8; 32];
    let sch_pk: [u8; 32] = [
        0xf9, 0x30, 0x8a, 0x01, 0x92, 0x58, 0xc3, 0x10, 0x49, 0x34, 0x4f, 0x85, 0xf8, 0x9d, 0x52,
        0x29, 0xb5, 0x31, 0xc8, 0x45, 0x83, 0x6f, 0x99, 0xb0, 0x86, 0x01, 0xf1, 0x13, 0xbc, 0xe0,
        0x36, 0xf9,
    ];
    let sch_sig: [u8; 64] = [
        0xe9, 0x07, 0x83, 0x1f, 0x80, 0x84, 0x8d, 0x10, 0x69, 0xa5, 0x37, 0x1b, 0x40, 0x24, 0x10,
        0x36, 0x4b, 0xdf, 0x1c, 0x5f, 0x83, 0x07, 0xb0, 0x08, 0x4c, 0x55, 0xf1, 0xce, 0x2d, 0xca,
        0x82, 0x15, 0x25, 0xf6, 0x6a, 0x4a, 0x85, 0xea, 0x8b, 0x71, 0xe4, 0x82, 0xa7, 0x4f, 0x38,
        0x2d, 0x2c, 0xe5, 0xeb, 0xee, 0xe8, 0xfd, 0xb2, 0x17, 0x2f, 0x47, 0x7d, 0xf4, 0x90, 0x0d,
        0x31, 0x05, 0x36, 0xc0,
    ];
    let mut bad_r = sch_sig;
    bad_r[..32].copy_from_slice(&[
        0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
        0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xfe, 0xff, 0xff,
        0xfc, 0x2f,
    ]);
    let msgs2 = [sch_msg, sch_msg];
    let pks2 = [sch_pk, sch_pk];
    let sigs2 = [sch_sig, bad_r];
    let mut out2 = [0u8; 2];
    if state
        .launch_batch(
            msgs2.as_ptr().cast(),
            pks2.as_ptr().cast(),
            sigs2.as_ptr().cast(),
            2,
            out2.as_mut_ptr(),
            false,
        )
        .is_err()
    {
        return Err("Schnorr init KAT launch failed");
    }
    if out2[0] == 0 {
        return Err("Schnorr init KAT rejected BIP340 vector0");
    }
    if out2[1] != 0 {
        return Err("Schnorr init KAT accepted r≥p");
    }
    Ok(())
}

fn decompress_embedded_ptx() -> Option<Vec<u8>> {
    let mut ptx = miniz_oxide::inflate::decompress_to_vec_zlib(EMBEDDED_PTX_ZLIB).ok()?;
    // `cuModuleLoadData` expects a NUL-terminated string when given PTX text.
    ptx.push(0);
    Some(ptx)
}

fn try_create_pool() -> Option<GpuPool> {
    if env_disabled("BLVM_SECP_GPU") {
        return None;
    }
    // One probe. None means no NVIDIA driver or no GPU; callers stay on CPU.
    let drv = cuda_dyn::driver()?;
    let n_dev = drv.device_count;
    if n_dev == 0 {
        return None;
    }

    let Some(ptx_nul) = decompress_embedded_ptx() else {
        eprintln!("[BLVM_SECP_GPU] failed to decompress embedded PTX — using CPU");
        return None;
    };

    let want = gpu_ctx_count();
    let mut devices: HashMap<u32, Arc<DeviceRuntime>> = HashMap::new();
    let mut slots: Vec<Mutex<Option<GpuState>>> = Vec::with_capacity(want);
    let mut created = 0u32;
    let mut kat_slot_by_dev: HashMap<u32, usize> = HashMap::new();

    for i in 0..want {
        let dev_idx = (i as u32) % n_dev;
        let dev_rt = match devices.get(&dev_idx) {
            Some(rt) => Arc::clone(rt),
            None => match DeviceRuntime::create(drv, dev_idx, &ptx_nul) {
                Ok(rt) => {
                    let arc = Arc::new(rt);
                    devices.insert(dev_idx, Arc::clone(&arc));
                    arc
                }
                Err(e) => {
                    eprintln!("[BLVM_SECP_GPU] runtime PTX init failed device={dev_idx}: {e}");
                    slots.push(Mutex::new(None));
                    continue;
                }
            },
        };
        match GpuState::create(dev_rt, dev_idx) {
            Ok(st) => {
                kat_slot_by_dev.entry(dev_idx).or_insert(slots.len());
                created += 1;
                slots.push(Mutex::new(Some(st)));
            }
            Err(rc) => {
                eprintln!("[BLVM_SECP_GPU] CUDA stream create failed device={dev_idx} rc={rc}");
                slots.push(Mutex::new(None));
            }
        }
    }
    drop(ptx_nul);

    if kat_slot_by_dev.is_empty() {
        eprintln!("[BLVM_SECP_GPU] all CUDA ctx creates failed — using CPU");
        return None;
    }

    // Verify every distinct physical device before exposing any slot on it.
    let mut failed_devs: Vec<u32> = Vec::new();
    for (&dev_idx, &slot_idx) in &kat_slot_by_dev {
        let mut guard = slots[slot_idx].lock().ok()?;
        let Some(state) = guard.as_mut() else {
            continue;
        };
        if let Err(reason) = device_init_kat(state) {
            eprintln!("[BLVM_SECP_GPU] init KAT failed on device={dev_idx} ({reason})");
            failed_devs.push(dev_idx);
        }
    }
    if !failed_devs.is_empty() {
        for slot in &slots {
            if let Ok(mut g) = slot.lock() {
                if g.as_ref()
                    .is_some_and(|s| failed_devs.contains(&s.device_index))
                {
                    *g = None;
                    created = created.saturating_sub(1);
                }
            }
        }
        if created == 0 {
            eprintln!("[BLVM_SECP_GPU] init KAT failed on all devices — using CPU");
            return None;
        }
    }

    let min = gpu_batch_min();
    let submitters = gpu_submitters_enabled();
    let host_bridge = env_truthy("BLVM_SECP_GPU_HOST_BRIDGE");
    eprintln!(
        "[BLVM_SECP_GPU] native CUDA ready (runtime PTX) ctxs={created}/{want} devices={n_dev} \
         batch_min={min} submitters={} timers={} device_crypto={} init_kat=ok — \
         ECDSA/Schnorr batches ≥{min} use GPU (failover to CPU on launch failure)",
        if submitters { "on" } else { "off" },
        if gpu_timers_enabled() { "on" } else { "off" },
        if host_bridge { "host-bridge" } else { "on" }
    );
    Some(GpuPool {
        slots,
        rr: AtomicUsize::new(0),
    })
}

fn gpu_pool() -> Option<&'static GpuPool> {
    static POOL: OnceLock<Option<GpuPool>> = OnceLock::new();
    POOL.get_or_init(try_create_pool).as_ref()
}

fn disable_slot(guard: &mut Option<GpuState>, reason: &str) {
    let dev = guard.as_ref().map(|s| s.device_index);
    eprintln!("[BLVM_SECP_GPU] {reason} device={dev:?} — sticky failover for this ctx slot");
    *guard = None;
}

/// Acquire a live GPU slot. Prefers free slots (try_lock round-robin); otherwise
/// blocks on the next slot unless `BLVM_SECP_GPU_TRY_LOCK=1`.
/// Note: sticky per-thread affinity dens (H11) was REVERT (−3.4% wall vs H6).
fn lock_gpu_slot() -> Option<(MutexGuard<'static, Option<GpuState>>, u64)> {
    let pool = gpu_pool()?;
    let n = pool.slots.len();
    if n == 0 {
        return None;
    }
    let t0 = Instant::now();
    let start = pool.rr.fetch_add(1, Ordering::Relaxed) % n;
    for i in 0..n {
        let idx = (start + i) % n;
        if let Ok(guard) = pool.slots[idx].try_lock() {
            if guard.is_some() {
                return Some((guard, t0.elapsed().as_nanos() as u64));
            }
        }
    }
    if gpu_try_lock_from_env() {
        return None;
    }
    for i in 0..n {
        let idx = (start + i) % n;
        if let Ok(guard) = pool.slots[idx].lock() {
            if guard.is_some() {
                return Some((guard, t0.elapsed().as_nanos() as u64));
            }
        }
    }
    None
}

/// After a successful CUDA launch, fill verdicts via CPU-only verify (no GPU re-entry).
/// Used when `BLVM_SECP_GPU_HOST_BRIDGE=1` is set (debug only).
fn ecdsa_host_bridge_fill(
    msgs: &[[u8; 32]],
    pubkeys: &[[u8; 33]],
    sigs: &[[u8; 64]],
    n: usize,
) -> Vec<bool> {
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        out.push(crate::ecdsa::ecdsa_verify_one_compact(
            &sigs[i],
            &msgs[i],
            &pubkeys[i],
        ));
    }
    out
}

fn schnorr_host_bridge_fill(
    sigs: &[[u8; 64]],
    msgs: &[&[u8]],
    pubkeys: &[[u8; 32]],
    n: usize,
) -> Vec<bool> {
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        out.push(crate::schnorr::schnorr_verify(
            &sigs[i],
            msgs[i],
            &pubkeys[i],
        ));
    }
    out
}

/// Trust device kernel verdicts unless `BLVM_SECP_GPU_HOST_BRIDGE=1`.
fn device_crypto_ok() -> bool {
    static OK: OnceLock<bool> = OnceLock::new();
    *OK.get_or_init(|| !env_truthy("BLVM_SECP_GPU_HOST_BRIDGE"))
}

fn run_ecdsa_on_ctx(
    state: &mut GpuState,
    msgs: &[[u8; 32]],
    pubkeys: &[[u8; 33]],
    sigs: &[[u8; 64]],
    n: usize,
) -> Result<Vec<bool>, CuResult> {
    let mut out = vec![0u8; n];
    state.launch_batch(
        msgs.as_ptr().cast(),
        pubkeys.as_ptr().cast(),
        sigs.as_ptr().cast(),
        n,
        out.as_mut_ptr(),
        true,
    )?;
    if device_crypto_ok() {
        Ok(out.into_iter().map(|b| b != 0).collect())
    } else {
        Ok(ecdsa_host_bridge_fill(msgs, pubkeys, sigs, n))
    }
}

/// Owned ECDSA batch job for async submitters / wave merge.
pub struct EcdsaGpuJob {
    pub msgs: Vec<[u8; 32]>,
    pub pubkeys: Vec<[u8; 33]>,
    pub sigs: Vec<[u8; 64]>,
    pub reply: std::sync::mpsc::SyncSender<Option<Vec<bool>>>,
}

struct SchnorrGpuJob {
    msgs: Vec<u8>,
    pubkeys: Vec<[u8; 32]>,
    sigs: Vec<[u8; 64]>,
    n: usize,
    reply: std::sync::mpsc::SyncSender<Option<Vec<bool>>>,
}

enum GpuJob {
    Ecdsa(EcdsaGpuJob),
    Schnorr(SchnorrGpuJob),
}

struct SubmitterHub {
    tx: crossbeam_channel::Sender<GpuJob>,
}

fn run_schnorr_on_ctx(
    state: &mut GpuState,
    msg_buf: &[u8],
    pubkeys: &[[u8; 32]],
    sigs: &[[u8; 64]],
    n: usize,
) -> Result<Vec<bool>, CuResult> {
    let mut out = vec![0u8; n];
    state.launch_batch(
        msg_buf.as_ptr(),
        pubkeys.as_ptr().cast(),
        sigs.as_ptr().cast(),
        n,
        out.as_mut_ptr(),
        false,
    )?;
    if device_crypto_ok() {
        Ok(out.into_iter().map(|b| b != 0).collect())
    } else {
        let msg_slices: Vec<&[u8]> = (0..n).map(|i| &msg_buf[i * 32..(i + 1) * 32]).collect();
        Ok(schnorr_host_bridge_fill(sigs, &msg_slices, pubkeys, n))
    }
}

fn submitter_hub() -> Option<&'static SubmitterHub> {
    if !gpu_submitters_enabled() {
        return None;
    }
    static HUB: OnceLock<Option<SubmitterHub>> = OnceLock::new();
    HUB.get_or_init(|| {
        let pool = gpu_pool()?;
        let (tx, rx) = crossbeam_channel::unbounded::<GpuJob>();
        let n_workers = pool.slots.len().max(1);
        for w in 0..n_workers {
            let rx = rx.clone();
            if std::thread::Builder::new()
                .name(format!("blvm-secp-gpu-{w}"))
                .spawn(move || {
                    while let Ok(job) = rx.recv() {
                        match job {
                            GpuJob::Ecdsa(job) => {
                                let n = job.sigs.len().min(job.msgs.len()).min(job.pubkeys.len());
                                if n == 0 {
                                    let _ = job.reply.send(Some(Vec::new()));
                                    continue;
                                }
                                let t_lock = Instant::now();
                                let locked = lock_gpu_slot();
                                let lock_ns = t_lock.elapsed().as_nanos() as u64;
                                let Some((mut guard, _)) = locked else {
                                    let _ = job.reply.send(None);
                                    continue;
                                };
                                let Some(st) = guard.as_mut() else {
                                    let _ = job.reply.send(None);
                                    continue;
                                };
                                let t_k = Instant::now();
                                let result = run_ecdsa_on_ctx(
                                    st,
                                    &job.msgs[..n],
                                    &job.pubkeys[..n],
                                    &job.sigs[..n],
                                    n,
                                );
                                let kernel_ns = t_k.elapsed().as_nanos() as u64;
                                match result {
                                    Ok(v) => {
                                        if gpu_timers_enabled() {
                                            GPU_TIMERS.record(n, lock_ns, 0, kernel_ns);
                                        }
                                        let _ = job.reply.send(Some(v));
                                    }
                                    Err(rc) => {
                                        disable_slot(
                                            &mut guard,
                                            &format!("ECDSA batch launch failed rc={rc}"),
                                        );
                                        let _ = job.reply.send(None);
                                    }
                                }
                            }
                            GpuJob::Schnorr(job) => {
                                let n = job.n;
                                if n == 0 {
                                    let _ = job.reply.send(Some(Vec::new()));
                                    continue;
                                }
                                let t_lock = Instant::now();
                                let locked = lock_gpu_slot();
                                let lock_ns = t_lock.elapsed().as_nanos() as u64;
                                let Some((mut guard, _)) = locked else {
                                    let _ = job.reply.send(None);
                                    continue;
                                };
                                let Some(st) = guard.as_mut() else {
                                    let _ = job.reply.send(None);
                                    continue;
                                };
                                let t_k = Instant::now();
                                let result = run_schnorr_on_ctx(
                                    st,
                                    &job.msgs,
                                    &job.pubkeys[..n],
                                    &job.sigs[..n],
                                    n,
                                );
                                let kernel_ns = t_k.elapsed().as_nanos() as u64;
                                match result {
                                    Ok(v) => {
                                        if gpu_timers_enabled() {
                                            GPU_TIMERS.record(n, lock_ns, 0, kernel_ns);
                                        }
                                        let _ = job.reply.send(Some(v));
                                    }
                                    Err(rc) => {
                                        disable_slot(
                                            &mut guard,
                                            &format!("Schnorr batch launch failed rc={rc}"),
                                        );
                                        let _ = job.reply.send(None);
                                    }
                                }
                            }
                        }
                    }
                })
                .is_err()
            {
                eprintln!("[BLVM_SECP_GPU] failed to spawn submitter {w}");
                return None;
            }
        }
        eprintln!("[BLVM_SECP_GPU] submitter threads={n_workers} started");
        Some(SubmitterHub { tx })
    })
    .as_ref()
}

/// Enqueue an owned ECDSA job to submitter threads. Returns `None` if submitters off / GPU down.
pub fn enqueue_ecdsa_job(
    msgs: Vec<[u8; 32]>,
    pubkeys: Vec<[u8; 33]>,
    sigs: Vec<[u8; 64]>,
) -> Option<std::sync::mpsc::Receiver<Option<Vec<bool>>>> {
    let hub = submitter_hub()?;
    let n = sigs.len().min(msgs.len()).min(pubkeys.len());
    if n < gpu_batch_min() && n > 0 {
        return None;
    }
    let (rtx, rrx) = std::sync::mpsc::sync_channel(1);
    let job = EcdsaGpuJob {
        msgs,
        pubkeys,
        sigs,
        reply: rtx,
    };
    hub.tx.send(GpuJob::Ecdsa(job)).ok()?;
    Some(rrx)
}

fn ecdsa_verify_batch_ungated(
    sigs: &[[u8; 64]],
    msgs: &[[u8; 32]],
    pubkeys: &[[u8; 33]],
    n: usize,
) -> Option<Vec<bool>> {
    if gpu_submitters_enabled() {
        let rx = enqueue_ecdsa_job(
            msgs[..n].to_vec(),
            pubkeys[..n].to_vec(),
            sigs[..n].to_vec(),
        )?;
        return rx.recv().ok().flatten();
    }

    let timers = gpu_timers_enabled();
    let t_lock = Instant::now();
    let (mut guard, lock_ns_pass) = lock_gpu_slot()?;
    let lock_ns = if timers {
        t_lock.elapsed().as_nanos() as u64
    } else {
        lock_ns_pass
    };
    let state = guard.as_mut()?;

    let pack_ns = 0u64;
    let t_k = Instant::now();
    match run_ecdsa_on_ctx(state, &msgs[..n], &pubkeys[..n], &sigs[..n], n) {
        Ok(v) => {
            let kernel_ns = t_k.elapsed().as_nanos() as u64;
            if timers {
                GPU_TIMERS.record(n, lock_ns, pack_ns, kernel_ns);
            }
            Some(v)
        }
        Err(rc) => {
            disable_slot(&mut guard, &format!("ECDSA batch launch failed rc={rc}"));
            None
        }
    }
}

/// Per-item ECDSA verify on GPU. Returns `None` if GPU unavailable or launch failed.
pub fn try_ecdsa_verify_batch(
    sigs: &[[u8; 64]],
    msgs: &[[u8; 32]],
    pubkeys: &[[u8; 33]],
) -> Option<Vec<bool>> {
    let n = sigs.len().min(msgs.len()).min(pubkeys.len());
    if n == 0 {
        return Some(Vec::new());
    }
    if n < gpu_batch_min() {
        return None;
    }
    ecdsa_verify_batch_ungated(sigs, msgs, pubkeys, n)
}

/// Like [`try_ecdsa_verify_batch`] but ignores `GPU_BATCH_MIN` (benches / microbenchmarks).
#[doc(hidden)]
pub fn try_ecdsa_verify_batch_ungated(
    sigs: &[[u8; 64]],
    msgs: &[[u8; 32]],
    pubkeys: &[[u8; 33]],
) -> Option<Vec<bool>> {
    let n = sigs.len().min(msgs.len()).min(pubkeys.len());
    if n == 0 {
        return Some(Vec::new());
    }
    ecdsa_verify_batch_ungated(sigs, msgs, pubkeys, n)
}

fn schnorr_verify_batch_ungated(
    sigs: &[[u8; 64]],
    msgs: &[&[u8]],
    pubkeys: &[[u8; 32]],
    n: usize,
) -> Option<Vec<bool>> {
    let t_pack = Instant::now();
    let mut msg_buf = Vec::with_capacity(n * 32);
    for m in msgs.iter().take(n) {
        msg_buf.extend_from_slice(m);
    }
    let pack_ns = t_pack.elapsed().as_nanos() as u64;

    if gpu_submitters_enabled() {
        if let Some(hub) = submitter_hub() {
            let (rtx, rrx) = std::sync::mpsc::sync_channel(1);
            let job = SchnorrGpuJob {
                msgs: msg_buf,
                pubkeys: pubkeys[..n].to_vec(),
                sigs: sigs[..n].to_vec(),
                n,
                reply: rtx,
            };
            hub.tx.send(GpuJob::Schnorr(job)).ok()?;
            return rrx.recv().ok().flatten();
        }
    }

    let (mut guard, lock_ns) = lock_gpu_slot()?;
    let state = guard.as_mut()?;

    let t_k = Instant::now();
    let result = run_schnorr_on_ctx(state, &msg_buf, pubkeys, sigs, n);
    let kernel_ns = t_k.elapsed().as_nanos() as u64;
    match result {
        Ok(v) => {
            if gpu_timers_enabled() {
                GPU_TIMERS.record(n, lock_ns, pack_ns, kernel_ns);
            }
            Some(v)
        }
        Err(rc) => {
            disable_slot(&mut guard, &format!("Schnorr batch launch failed rc={rc}"));
            None
        }
    }
}

/// Per-item Schnorr verify on GPU. `msgs` must each be exactly 32 bytes (BIP-340).
pub fn try_schnorr_verify_batch(
    sigs: &[[u8; 64]],
    msgs: &[&[u8]],
    pubkeys: &[[u8; 32]],
) -> Option<Vec<bool>> {
    let n = sigs.len().min(msgs.len()).min(pubkeys.len());
    if n == 0 {
        return Some(Vec::new());
    }
    if n < gpu_schnorr_batch_min() {
        return None;
    }
    if msgs.iter().take(n).any(|m| m.len() != 32) {
        return None;
    }
    schnorr_verify_batch_ungated(sigs, msgs, pubkeys, n)
}

/// Like [`try_schnorr_verify_batch`] but ignores `GPU_BATCH_MIN` (benches).
#[doc(hidden)]
pub fn try_schnorr_verify_batch_ungated(
    sigs: &[[u8; 64]],
    msgs: &[&[u8]],
    pubkeys: &[[u8; 32]],
) -> Option<Vec<bool>> {
    let n = sigs.len().min(msgs.len()).min(pubkeys.len());
    if n == 0 {
        return Some(Vec::new());
    }
    if msgs.iter().take(n).any(|m| m.len() != 32) {
        return None;
    }
    schnorr_verify_batch_ungated(sigs, msgs, pubkeys, n)
}

/// True if at least one CUDA GPU context is live (lazy).
pub fn gpu_available() -> bool {
    let pool = match gpu_pool() {
        Some(p) => p,
        None => return false,
    };
    for slot in &pool.slots {
        if let Ok(g) = slot.lock() {
            if g.is_some() {
                return true;
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schnorr_batch_min_defaults_to_256_and_honors_override() {
        assert_eq!(parse_schnorr_batch_min(None, 1024), 256);
        assert_eq!(parse_schnorr_batch_min(None, 512), 256);
        assert_eq!(parse_schnorr_batch_min(None, 128), 128);
        assert_eq!(parse_schnorr_batch_min(Some("64"), 1024), 64);
        assert_eq!(parse_schnorr_batch_min(Some("0"), 512), 256);
    }

    #[test]
    fn embedded_ptx_decompresses_with_expected_entries() {
        let bytes = decompress_embedded_ptx().expect("embedded PTX must decompress");
        assert_eq!(bytes.last(), Some(&0), "PTX buffer must be NUL-terminated");
        let text = std::str::from_utf8(&bytes[..bytes.len() - 1]).expect("PTX must be UTF-8");
        assert!(text.contains(".visible .entry blvm_ecdsa_verify_batch_kernel("));
        assert!(text.contains(".visible .entry blvm_schnorr_verify_batch_kernel("));
    }
}
