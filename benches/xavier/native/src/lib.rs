//! Independent host-side parser for fixed-pitch T194 DLA modules.
#![deny(unsafe_op_in_unsafe_fn)]
#[cfg(not(target_pointer_width = "64"))]
compile_error!("The Xavier loader requires a 64-bit host.");
mod ffi;
mod flat;
mod plan;
mod projection;
pub use plan::{MAX_FILE, Module, Segment, Shape};
pub use projection::Int8Projection;

#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    InvalidValue = 1,
    Format = 2,
    Firmware = 3,
    Unsupported = 4,
    Mismatch = 5,
    Device = 6,
    Busy = 7,
    NotReady = 8,
    State = 9,
    Cuda = 10,
    Internal = 11,
}
pub type Result<T> = std::result::Result<T, Error>;
fn check(condition: bool) -> Result<()> {
    if condition {
        Ok(())
    } else {
        Err(Error::Format)
    }
}

#[cfg(feature = "runtime")]
mod runtime;
#[cfg(any(test, feature = "runtime"))]
mod schedule;
