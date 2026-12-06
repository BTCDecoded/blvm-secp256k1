//! Runtime CUDA Driver API loader (`libcuda.so.1` / `nvcuda.dll` / `libcuda.dylib`).
//!
//! No `nvcc`, no `libcudart`, and no link-time CUDA dependency. On first use,
//! this module `dlopen`s the NVIDIA driver library, calls `cuInit(0)` and
//! `cuDeviceGetCount`, and resolves the Driver API entry points needed to load
//! embedded portable PTX and launch verification kernels.
//!
//! Missing driver, missing symbols, or zero devices returns `None` so callers
//! stay on the CPU path transparently.

use std::os::raw::{c_char, c_int, c_void};
use std::sync::OnceLock;

use libloading::Library;

pub(crate) type CuResult = c_int;
pub(crate) type CuDevice = c_int;
pub(crate) type CuDevicePtr = u64;
pub(crate) type CuContext = *mut c_void;
pub(crate) type CuModule = *mut c_void;
pub(crate) type CuFunction = *mut c_void;
pub(crate) type CuStream = *mut c_void;

pub(crate) const CUDA_SUCCESS: CuResult = 0;
pub(crate) const CU_STREAM_NON_BLOCKING: u32 = 1;

/// `CUDA_ERROR_ALREADY_INITIALIZED`. Another library in the process may have initialized CUDA.
const CUDA_ERROR_ALREADY_INITIALIZED: CuResult = 3;

type CuInitFn = unsafe extern "C" fn(u32) -> CuResult;
type CuDeviceGetCountFn = unsafe extern "C" fn(*mut c_int) -> CuResult;
type CuDeviceGetFn = unsafe extern "C" fn(*mut CuDevice, c_int) -> CuResult;
type CuDevicePrimaryCtxRetainFn = unsafe extern "C" fn(*mut CuContext, CuDevice) -> CuResult;
type CuDevicePrimaryCtxReleaseFn = unsafe extern "C" fn(CuDevice) -> CuResult;
type CuCtxSetCurrentFn = unsafe extern "C" fn(CuContext) -> CuResult;
type CuModuleLoadDataFn = unsafe extern "C" fn(*mut CuModule, *const c_void) -> CuResult;
type CuModuleUnloadFn = unsafe extern "C" fn(CuModule) -> CuResult;
type CuModuleGetFunctionFn =
    unsafe extern "C" fn(*mut CuFunction, CuModule, *const c_char) -> CuResult;
type CuStreamCreateFn = unsafe extern "C" fn(*mut CuStream, u32) -> CuResult;
type CuStreamDestroyFn = unsafe extern "C" fn(CuStream) -> CuResult;
type CuStreamSynchronizeFn = unsafe extern "C" fn(CuStream) -> CuResult;
type CuMemAllocFn = unsafe extern "C" fn(*mut CuDevicePtr, usize) -> CuResult;
type CuMemFreeFn = unsafe extern "C" fn(CuDevicePtr) -> CuResult;
type CuMemcpyHtoDFn = unsafe extern "C" fn(CuDevicePtr, *const c_void, usize) -> CuResult;
type CuMemcpyHtoDAsyncFn =
    unsafe extern "C" fn(CuDevicePtr, *const c_void, usize, CuStream) -> CuResult;
type CuMemcpyDtoHAsyncFn =
    unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize, CuStream) -> CuResult;
type CuLaunchKernelFn = unsafe extern "C" fn(
    CuFunction,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    CuStream,
    *mut *mut c_void,
    *mut *mut c_void,
) -> CuResult;

/// Loaded NVIDIA Driver API library and resolved function table.
/// Held in a `'static OnceLock` so `dlclose` never runs while kernels or contexts exist.
pub(crate) struct CudaDriver {
    _driver: Library,
    pub(crate) device_count: u32,
    pub(crate) cu_device_get: CuDeviceGetFn,
    pub(crate) cu_device_primary_ctx_retain: CuDevicePrimaryCtxRetainFn,
    pub(crate) cu_device_primary_ctx_release: CuDevicePrimaryCtxReleaseFn,
    pub(crate) cu_ctx_set_current: CuCtxSetCurrentFn,
    pub(crate) cu_module_load_data: CuModuleLoadDataFn,
    pub(crate) cu_module_unload: CuModuleUnloadFn,
    pub(crate) cu_module_get_function: CuModuleGetFunctionFn,
    pub(crate) cu_stream_create: CuStreamCreateFn,
    pub(crate) cu_stream_destroy: CuStreamDestroyFn,
    pub(crate) cu_stream_synchronize: CuStreamSynchronizeFn,
    pub(crate) cu_mem_alloc: CuMemAllocFn,
    pub(crate) cu_mem_free: CuMemFreeFn,
    pub(crate) cu_memcpy_htod: CuMemcpyHtoDFn,
    pub(crate) cu_memcpy_htod_async: CuMemcpyHtoDAsyncFn,
    pub(crate) cu_memcpy_dtoh_async: CuMemcpyDtoHAsyncFn,
    pub(crate) cu_launch_kernel: CuLaunchKernelFn,
}

// SAFETY: CUDA Driver API entry points are immutable function pointers safe to call
// concurrently from any thread; `_driver` is held for the process lifetime.
unsafe impl Send for CudaDriver {}
unsafe impl Sync for CudaDriver {}

/// True when `cuInit` succeeded (or was already initialized) and at least one GPU exists.
pub(crate) fn driver_ready(init_rc: CuResult, device_count: c_int) -> bool {
    (init_rc == CUDA_SUCCESS || init_rc == CUDA_ERROR_ALREADY_INITIALIZED) && device_count > 0
}

pub(crate) fn driver() -> Option<&'static CudaDriver> {
    static SLOT: OnceLock<Option<CudaDriver>> = OnceLock::new();
    SLOT.get_or_init(probe).as_ref()
}

fn driver_names() -> &'static [&'static str] {
    if cfg!(target_os = "windows") {
        &["nvcuda.dll"]
    } else if cfg!(target_os = "macos") {
        &["libcuda.dylib"]
    } else {
        &["libcuda.so.1", "libcuda.so"]
    }
}

fn open_first(names: &[&str]) -> Option<Library> {
    for name in names {
        // SAFETY: loading the system CUDA driver library. Missing files return Err.
        if let Ok(lib) = unsafe { Library::new(name) } {
            return Some(lib);
        }
    }
    None
}

unsafe fn load_sym<T: Copy>(lib: &Library, names: &[&[u8]]) -> Option<T> {
    for name in names {
        if let Ok(sym) = unsafe { lib.get::<T>(name) } {
            return Some(*sym);
        }
    }
    None
}

fn probe() -> Option<CudaDriver> {
    let lib = open_first(driver_names())?;

    // SAFETY: standard 64-bit CUDA Driver API symbols. Every lookup checks existence
    // before use; `lib` is moved into the returned `'static` struct so symbols remain valid.
    unsafe {
        let cu_init: CuInitFn = load_sym(&lib, &[b"cuInit\0"])?;
        let rc = cu_init(0);

        let cu_device_get_count: CuDeviceGetCountFn = load_sym(&lib, &[b"cuDeviceGetCount\0"])?;
        let mut count: c_int = 0;
        if cu_device_get_count(&mut count) != CUDA_SUCCESS {
            return None;
        }
        if !driver_ready(rc, count) {
            return None;
        }

        let cu_device_get = load_sym(&lib, &[b"cuDeviceGet\0"])?;
        let cu_device_primary_ctx_retain = load_sym(&lib, &[b"cuDevicePrimaryCtxRetain\0"])?;
        let cu_device_primary_ctx_release = load_sym(
            &lib,
            &[
                b"cuDevicePrimaryCtxRelease_v2\0",
                b"cuDevicePrimaryCtxRelease\0",
            ],
        )?;
        let cu_ctx_set_current = load_sym(&lib, &[b"cuCtxSetCurrent\0"])?;
        let cu_module_load_data = load_sym(&lib, &[b"cuModuleLoadData\0"])?;
        let cu_module_unload = load_sym(&lib, &[b"cuModuleUnload\0"])?;
        let cu_module_get_function = load_sym(&lib, &[b"cuModuleGetFunction\0"])?;
        let cu_stream_create = load_sym(&lib, &[b"cuStreamCreate\0"])?;
        let cu_stream_destroy = load_sym(&lib, &[b"cuStreamDestroy_v2\0", b"cuStreamDestroy\0"])?;
        let cu_stream_synchronize = load_sym(&lib, &[b"cuStreamSynchronize\0"])?;
        let cu_mem_alloc = load_sym(&lib, &[b"cuMemAlloc_v2\0", b"cuMemAlloc\0"])?;
        let cu_mem_free = load_sym(&lib, &[b"cuMemFree_v2\0", b"cuMemFree\0"])?;
        let cu_memcpy_htod = load_sym(&lib, &[b"cuMemcpyHtoD_v2\0", b"cuMemcpyHtoD\0"])?;
        let cu_memcpy_htod_async =
            load_sym(&lib, &[b"cuMemcpyHtoDAsync_v2\0", b"cuMemcpyHtoDAsync\0"])?;
        let cu_memcpy_dtoh_async =
            load_sym(&lib, &[b"cuMemcpyDtoHAsync_v2\0", b"cuMemcpyDtoHAsync\0"])?;
        let cu_launch_kernel = load_sym(&lib, &[b"cuLaunchKernel\0"])?;

        Some(CudaDriver {
            _driver: lib,
            device_count: count as u32,
            cu_device_get,
            cu_device_primary_ctx_retain,
            cu_device_primary_ctx_release,
            cu_ctx_set_current,
            cu_module_load_data,
            cu_module_unload,
            cu_module_get_function,
            cu_stream_create,
            cu_stream_destroy,
            cu_stream_synchronize,
            cu_mem_alloc,
            cu_mem_free,
            cu_memcpy_htod,
            cu_memcpy_htod_async,
            cu_memcpy_dtoh_async,
            cu_launch_kernel,
        })
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn missing_library_is_none() {
        assert!(super::open_first(&["libblvm_no_such_cuda_driver.so"]).is_none());
    }

    #[test]
    fn probe_twice_agrees() {
        let first = super::driver().is_some();
        let second = super::driver().is_some();
        assert_eq!(first, second);
    }

    #[test]
    fn driver_ready_requires_a_device() {
        assert!(super::driver_ready(0, 1));
        assert!(super::driver_ready(0, 2));
        assert!(super::driver_ready(
            super::CUDA_ERROR_ALREADY_INITIALIZED,
            1
        ));
        assert!(!super::driver_ready(0, 0));
        assert!(!super::driver_ready(0, -1));
        // `CUDA_ERROR_NO_DEVICE`.
        assert!(!super::driver_ready(100, 1));
        assert!(!super::driver_ready(100, 0));
    }
}
