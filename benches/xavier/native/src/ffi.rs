//! Keep pointer handling at the C boundary. Each non-null handle is a boxed
//! immutable module. The caller ensures exactly one unload after all readers.
use crate::{Error, MAX_FILE, Module, Result, Shape};
use std::ffi::{c_char, c_int};
use std::{panic::catch_unwind, ptr, slice};

pub struct Handle {
    pub(crate) module: Module,
    fingerprint: [u8; 32],
}

#[repr(C)]
pub struct ModuleInfo {
    input: Shape,
    output: Shape,
    segments: u32,
    fingerprint: [u8; 32],
}
#[repr(C)]
pub struct SegmentInfo {
    bytes: u32,
    domain: u32,
    flags: u32,
    dependency: u32,
    image: *const u8,
}

pub(crate) fn status(f: impl FnOnce() -> Result<()> + std::panic::UnwindSafe) -> c_int {
    match catch_unwind(f) {
        Ok(Ok(())) => 0,
        Ok(Err(e)) => e as c_int,
        Err(_) => Error::Internal as c_int,
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn dlaModuleLoadData(
    out: *mut *mut Handle,
    data: *const u8,
    size: usize,
    expected: *const [u8; 32],
) -> c_int {
    status(|| {
        if out.is_null() {
            return Err(Error::InvalidValue);
        }
        // SAFETY: out is writable and disjoint from both input buffers.
        unsafe {
            *out = ptr::null_mut();
        }
        if data.is_null() || size == 0 || size > MAX_FILE {
            return Err(Error::InvalidValue);
        }
        // SAFETY: the C caller owns a readable span of size bytes for the call.
        let m = Module::parse(unsafe { slice::from_raw_parts(data, size) })?;
        let fingerprint = m.fingerprint();
        // SAFETY: a non-null expected pointer addresses 32 readable bytes.
        if unsafe { expected.as_ref() }.is_some_and(|h| h != &fingerprint) {
            return Err(Error::Mismatch);
        }
        let handle = Box::new(Handle {
            module: m,
            fingerprint,
        });
        // SAFETY: transfer ownership of this allocation to the caller.
        unsafe {
            *out = Box::into_raw(handle);
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn dlaModuleGetInfo(module: *const Handle, info: *mut ModuleInfo) -> c_int {
    status(|| {
        // SAFETY: module is live, or null. info is a separate writable object.
        let h = unsafe { module.as_ref() }.ok_or(Error::InvalidValue)?;
        if info.is_null() {
            return Err(Error::InvalidValue);
        }
        unsafe {
            info.write(ModuleInfo {
                input: h.module.input,
                output: h.module.output,
                segments: h.module.segments.len() as u32,
                fingerprint: h.fingerprint,
            });
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn dlaModuleGetSegment(
    module: *const Handle,
    index: u32,
    info: *mut SegmentInfo,
) -> c_int {
    status(|| {
        // SAFETY: same lifetimes as dlaModuleGetInfo, including for the
        // borrowed image, which may be used only while the module is live.
        let h = unsafe { module.as_ref() }.ok_or(Error::InvalidValue)?;
        let s = h
            .module
            .segments
            .get(index as usize)
            .ok_or(Error::InvalidValue)?;
        if info.is_null() {
            return Err(Error::InvalidValue);
        }
        unsafe {
            info.write(SegmentInfo {
                bytes: s.size,
                domain: s.domain,
                flags: s.flags,
                dependency: u32::from(s.dependency),
                image: if s.image.is_empty() {
                    ptr::null()
                } else {
                    s.image.as_ptr()
                },
            });
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn dlaModuleUnload(module: *mut Handle) -> c_int {
    status(|| {
        if module.is_null() {
            return Err(Error::InvalidValue);
        }
        // SAFETY: the unique final owner returns the handle exactly once.
        drop(unsafe { Box::from_raw(module) });
        Ok(())
    })
}

#[unsafe(no_mangle)]
extern "C" fn dlaGetErrorString(status: c_int) -> *const c_char {
    match status {
        0 => c"success",
        1 => c"invalid argument",
        2 => c"invalid loadable or tensor layout",
        3 => c"expected Xavier DLA firmware 1.2.0",
        4 => c"unsupported container or task",
        5 => c"unexpected execution fingerprint",
        6 => c"Tegra device error",
        7 => c"launch still in use",
        8 => c"not ready",
        9 => c"invalid submission state",
        10 => c"CUDA error",
        11 => c"internal error",
        _ => c"unknown DLA status",
    }
    .as_ptr()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fail_closed() {
        let mut m = ptr::dangling_mut();
        let bytes = [0; 32];
        unsafe {
            assert_eq!(
                dlaModuleLoadData(&mut m, bytes.as_ptr(), bytes.len(), ptr::null()),
                2
            );
            assert!(m.is_null());
            assert_eq!(dlaModuleLoadData(&mut m, ptr::null(), 1, ptr::null()), 1);
            assert_eq!(dlaModuleGetInfo(m, ptr::null_mut()), 1);
            assert_eq!(dlaModuleGetSegment(m, 0, ptr::null_mut()), 1);
            assert_eq!(dlaModuleUnload(m), 1);
        }
    }
}
