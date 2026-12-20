//! C entry points for the stream scheduler. The caller serializes access to
//! each opaque handle and keeps the originating CUDA context current.
use crate::{
    Error, Result,
    ffi::{Handle, status},
    schedule::{Config, Schedule},
};
use std::{
    ffi::{c_int, c_void},
    ptr,
    sync::Arc,
};

type Raw = *mut c_void;
#[repr(C)]
#[derive(Default, Clone, Copy)]
struct Reset {
    dest: Raw,
    initial: *const c_void,
    bytes: u32,
    stride: u32,
    tiles: u32,
}

// platform.h is implemented by the Xavier backend. Its memory and queue
// objects are opaque here, so the Linux UAPI is taken from the board's headers.
unsafe extern "C" {
    fn xdla_alloc(out: *mut Raw, gpu: *mut Raw, bytes: usize) -> c_int;
    fn xdla_free(memory: Raw);
    fn xdla_prepare_slots(
        out: *mut Raw,
        module: *const c_void,
        cfg: *const Config,
        input: Raw,
        output: Raw,
        reset: *mut Reset,
        sibling: Raw,
        input_slots: u32,
    ) -> c_int;
    fn xdla_release(exec: Raw);
    fn xdla_add(exec: Raw, module: *const c_void, index: *mut u32) -> c_int;
    fn xdla_select(exec: Raw, stream: Raw, indices: *const u32, count: u32, wait: c_int) -> c_int;
    fn xdla_record(exec: Raw, stream: Raw, ticket: u32, flags: u32) -> c_int;
    fn xdla_submit(exec: Raw, offset: u32, count: u32) -> c_int;
    fn xdla_wait(exec: Raw, stream: Raw, ticket: u32, prefix: u32) -> c_int;
    fn xdla_done(exec: Raw, block: c_int) -> c_int;
}

fn backend(code: c_int) -> Result<()> {
    match code {
        0 => Ok(()),
        1 => Err(Error::InvalidValue),
        3 => Err(Error::Firmware),
        4 => Err(Error::Unsupported),
        6 => Err(Error::Device),
        7 => Err(Error::Busy),
        8 => Err(Error::NotReady),
        9 => Err(Error::State),
        10 => Err(Error::Cuda),
        _ => Err(Error::Internal),
    }
}

struct Memory {
    handle: Raw,
    gpu: Raw,
    size: usize,
}
// SAFETY: generation and release run in the same primary CUDA context.
// These are immutable handles. The driver synchronizes pinning per queue.
// No mapped bytes are ever dereferenced by Rust. Tensor dependencies and
// subsequent device writes are ordered by the caller's CUDA streams.
unsafe impl Send for Memory {}
unsafe impl Sync for Memory {}
impl Drop for Memory {
    fn drop(&mut self) {
        // SAFETY: all queue pins are released before the final Arc drops.
        unsafe {
            xdla_free(self.handle);
        }
    }
}
struct Buffer(Arc<Memory>);
// Only constants can change. The first module fixes the tensor shapes,
// memory roles and the exact dependencies restored by the GPU producer.
#[derive(PartialEq)]
struct Layout {
    input: crate::Shape,
    output: crate::Shape,
    entries: Vec<(u32, u32, u32, bool)>,
    dependency: Vec<u8>,
}
impl Layout {
    fn from(m: &crate::Module) -> Result<Self> {
        let dep = m
            .segments
            .iter()
            .find(|s| s.dependency)
            .ok_or(Error::Format)?;
        Ok(Self {
            input: m.input,
            output: m.output,
            entries: m
                .segments
                .iter()
                .map(|s| (s.size, s.domain, s.flags, s.dependency))
                .collect(),
            dependency: dep.image.clone(),
        })
    }
}
struct Exec {
    layout: Layout,
    queue: Raw,
    schedule: Schedule,
    reset: Reset,
    _owned: [Arc<Memory>; 2],
}
impl Drop for Exec {
    fn drop(&mut self) {
        // SAFETY: execs can be destroyed only after retiring the join.
        unsafe {
            xdla_release(self.queue);
        }
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn dlaMalloc(out: *mut *mut Buffer, bytes: usize) -> c_int {
    status(|| {
        if out.is_null() {
            return Err(Error::InvalidValue);
        }
        // SAFETY: valid output storage is required for all creation calls.
        unsafe {
            out.write(ptr::null_mut());
        }
        if bytes == 0 || bytes > 128 << 20 {
            return Err(Error::InvalidValue);
        }
        let (mut handle, mut gpu) = (ptr::null_mut(), ptr::null_mut());
        backend(unsafe { xdla_alloc(&mut handle, &mut gpu, bytes) })?;
        let buffer = Box::new(Buffer(Arc::new(Memory {
            handle,
            gpu,
            size: bytes,
        })));
        unsafe {
            out.write(Box::into_raw(buffer));
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn dlaBufferGetDevicePointer(out: *mut Raw, buffer: *const Buffer) -> c_int {
    status(|| {
        if out.is_null() {
            return Err(Error::InvalidValue);
        }
        // SAFETY: buffer is a live handle. The borrowed device pointer can
        // be used by CUDA until the last owner of the memory is released.
        let mem = unsafe { buffer.as_ref() }.ok_or(Error::InvalidValue)?;
        unsafe {
            out.write(mem.0.gpu);
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn dlaFree(buffer: *mut Buffer) -> c_int {
    status(|| {
        if buffer.is_null() {
            return Err(Error::InvalidValue);
        }
        // SAFETY: the caller returns its unique handle exactly once.
        drop(unsafe { Box::from_raw(buffer) });
        Ok(())
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn dlaExecCreate(
    out: *mut *mut Exec,
    module: *const Handle,
    config: *const Config,
    input: *const Buffer,
    output: *const Buffer,
) -> c_int {
    // SAFETY: forward the caller's module and buffer lifetime guarantees.
    unsafe { create_exec(None, out, module, config, input, output, None) }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn dlaExecCreateOnQueue(
    out: *mut *mut Exec,
    sibling: *mut Exec,
    module: *const Handle,
    config: *const Config,
    input: *const Buffer,
    output: *const Buffer,
) -> c_int {
    // SAFETY: the peer is a borrowed exec and never retained by Rust.
    unsafe { create_exec(Some(sibling), out, module, config, input, output, None) }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn dlaExecCreateWithInputReuse(
    out: *mut *mut Exec,
    sibling: *mut Exec,
    module: *const Handle,
    config: *const Config,
    input: *const Buffer,
    output: *const Buffer,
    input_slots: u32,
) -> c_int {
    let peer = (!sibling.is_null()).then_some(sibling);
    // SAFETY: as for the other constructors, the caller owns valid buffers,
    // serializes access to any peer, and supplies fresh output storage.
    unsafe { create_exec(peer, out, module, config, input, output, Some(input_slots)) }
}

unsafe fn create_exec(
    sibling: Option<*mut Exec>,
    out: *mut *mut Exec,
    module: *const Handle,
    config: *const Config,
    input: *const Buffer,
    output: *const Buffer,
    slots: Option<u32>,
) -> c_int {
    status(|| {
        if out.is_null() {
            return Err(Error::InvalidValue);
        }
        // SAFETY: all borrowed handles must be live and distinct from out.
        unsafe {
            out.write(ptr::null_mut());
        }
        let m = unsafe { module.as_ref() }.ok_or(Error::InvalidValue)?;
        let cfg = unsafe { config.as_ref() }.ok_or(Error::InvalidValue)?;
        let x = &unsafe { input.as_ref() }.ok_or(Error::InvalidValue)?.0;
        let y = &unsafe { output.as_ref() }.ok_or(Error::InvalidValue)?.0;
        let schedule = Schedule::new(*cfg)?;
        let input_slots = slots.unwrap_or(cfg.tiles);
        if Arc::ptr_eq(x, y)
            || !schedule.fits_slots(
                input_slots,
                m.module.input.bytes,
                m.module.output.bytes,
                x.size,
                y.size,
            )
        {
            return Err(Error::InvalidValue);
        }
        let layout = Layout::from(&m.module)?;
        let queue_of = if let Some(peer) = sibling {
            // SAFETY: the caller serializes access to the sibling during creation.
            let other = unsafe { exec(peer)? };
            other.retire(false)?;
            other.queue
        } else {
            ptr::null_mut()
        };
        let mut reset = Reset::default();
        let mut queue = ptr::null_mut();
        // SAFETY: platform copies all module metadata synchronously. Retain
        // both allocations through queue teardown and unpin.
        backend(unsafe {
            xdla_prepare_slots(
                &mut queue,
                module.cast(),
                cfg,
                x.handle,
                y.handle,
                &mut reset,
                queue_of,
                input_slots,
            )
        })?;
        let exec = Exec {
            layout,
            queue,
            schedule,
            reset,
            _owned: [x.clone(), y.clone()],
        };
        unsafe {
            out.write(Box::into_raw(Box::new(exec)));
        }
        Ok(())
    })
}

impl Exec {
    fn retire(&mut self, block: bool) -> Result<()> {
        self.schedule
            .retire(|| backend(unsafe { xdla_done(self.queue, i32::from(block)) }))
    }
    fn record(&mut self, s: Raw, flags: u32) -> Result<()> {
        if flags > 1 || s.is_null() {
            return Err(Error::InvalidValue);
        }
        if !self.schedule.can_record(s as usize) {
            self.retire(false)
                .map_err(|e| if e == Error::NotReady { Error::Busy } else { e })?;
        }
        self.schedule.record(s as usize, |value| {
            backend(unsafe { xdla_record(self.queue, s, value, flags) })
        })
    }
    fn submit(&mut self, one: bool) -> Result<()> {
        self.schedule.submit(one, |a, n| {
            backend(unsafe { xdla_submit(self.queue, a, n) })
        })
    }
    fn wait(&mut self, s: Raw) -> Result<()> {
        if s.is_null() {
            return Err(Error::InvalidValue);
        }
        self.schedule.join(s as usize, |value| {
            backend(unsafe { xdla_wait(self.queue, s, value, 0) })
        })
    }
}

// SAFETY: the C API specifies exclusive access for each call on an exec.
// It must remain live until ExecDestroy succeeds.
unsafe fn exec<'a>(p: *mut Exec) -> Result<&'a mut Exec> {
    unsafe { p.as_mut() }.ok_or(Error::InvalidValue)
}

#[unsafe(no_mangle)]
unsafe extern "C" fn dlaExecAddModule(
    index: *mut u32,
    p: *mut Exec,
    module: *const Handle,
) -> c_int {
    status(|| {
        if index.is_null() {
            return Err(Error::InvalidValue);
        }
        // SAFETY: valid handles and disjoint output storage for this call.
        let q = unsafe { exec(p)? };
        let m = unsafe { module.as_ref() }.ok_or(Error::InvalidValue)?;
        q.retire(false)?;
        if q.layout != Layout::from(&m.module)? {
            return Err(Error::Mismatch);
        }
        backend(unsafe { xdla_add(q.queue, module.cast(), index) })
    })
}
#[unsafe(no_mangle)]
unsafe extern "C" fn dlaStreamAcquireExec(s: Raw, p: *mut Exec, index: u32) -> c_int {
    status(|| {
        if s.is_null() {
            return Err(Error::InvalidValue);
        }
        let q = unsafe { exec(p)? };
        q.schedule.acquire(s as usize, |wait| {
            backend(unsafe { xdla_select(q.queue, s, &index, 1, i32::from(wait)) })
        })
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn dlaStreamAcquireExecTiles(
    s: Raw,
    p: *mut Exec,
    indices: *const u32,
    count: u32,
) -> c_int {
    status(|| {
        if s.is_null() || indices.is_null() {
            return Err(Error::InvalidValue);
        }
        let q = unsafe { exec(p)? };
        if count != q.reset.tiles || count == 0 {
            return Err(Error::InvalidValue);
        }
        q.schedule.acquire(s as usize, |wait| {
            // SAFETY: the caller borrows count indices for this call. The
            // backend checks every index and only keeps owned task pointers.
            backend(unsafe { xdla_select(q.queue, s, indices, count, i32::from(wait)) })
        })
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn dlaExecGetResetView(out: *mut Reset, p: *mut Exec) -> c_int {
    status(|| {
        if out.is_null() {
            return Err(Error::InvalidValue);
        }
        unsafe {
            out.write(exec(p)?.reset);
        }
        Ok(())
    })
}
#[unsafe(no_mangle)]
unsafe extern "C" fn dlaLaunchAsync(p: *mut Exec, s: Raw) -> c_int {
    status(|| {
        let q = unsafe { exec(p)? };
        q.record(s, 0)?;
        q.submit(false)?;
        q.wait(s)
    })
}
#[unsafe(no_mangle)]
unsafe extern "C" fn dlaExecRecordInput(p: *mut Exec, s: Raw, flags: u32) -> c_int {
    status(|| unsafe { exec(p)? }.record(s, flags))
}
#[unsafe(no_mangle)]
unsafe extern "C" fn dlaExecSubmit(p: *mut Exec) -> c_int {
    status(|| unsafe { exec(p)? }.submit(false))
}
#[unsafe(no_mangle)]
unsafe extern "C" fn dlaExecSubmitNext(p: *mut Exec) -> c_int {
    status(|| unsafe { exec(p)? }.submit(true))
}
#[unsafe(no_mangle)]
unsafe extern "C" fn dlaStreamWaitExecPrefix(s: Raw, p: *mut Exec, count: u32) -> c_int {
    status(|| {
        if s.is_null() {
            return Err(Error::InvalidValue);
        }
        let q = unsafe { exec(p)? };
        q.schedule.prefix(s as usize, count, |value| {
            backend(unsafe { xdla_wait(q.queue, s, value, count) })
        })
    })
}
#[unsafe(no_mangle)]
unsafe extern "C" fn dlaStreamWaitExec(s: Raw, p: *mut Exec) -> c_int {
    status(|| unsafe { exec(p)? }.wait(s))
}
#[unsafe(no_mangle)]
unsafe extern "C" fn dlaExecQuery(p: *mut Exec) -> c_int {
    status(|| unsafe { exec(p)? }.retire(false))
}
#[unsafe(no_mangle)]
unsafe extern "C" fn dlaExecSynchronize(p: *mut Exec) -> c_int {
    status(|| unsafe { exec(p)? }.retire(true))
}
#[unsafe(no_mangle)]
unsafe extern "C" fn dlaExecDestroy(p: *mut Exec) -> c_int {
    status(|| {
        unsafe { exec(p)? }.retire(false)?;
        // SAFETY: the caller relinquishes ownership only on success.
        drop(unsafe { Box::from_raw(p) });
        Ok(())
    })
}
