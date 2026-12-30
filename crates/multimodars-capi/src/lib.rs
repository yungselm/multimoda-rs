#![allow(clippy::missing_safety_doc)]
#![allow(clippy::too_many_arguments)]

//! The C interface of multimodars. `include/multimodars.h` is its header and says how each
//! function is used; the functions here only convert between C values and the types of the
//! core and call it.
//!
//! # Safety
//!
//! Every function is `unsafe` for the same reasons: a pointer it is given has to be null
//! (where the header allows that) or point to what the header says, an array has to hold
//! as many values as its count says, a string has to end with a zero byte, and a handle has
//! to come from this library and not have been freed.
//!
//! # Conventions
//!
//! - A function returns a status, [`MM_OK`] if it did what it was asked. Otherwise
//!   [`mm_last_error`] gives the reason, and nothing was written to its outputs.
//! - What a computation has to say goes to the message handler of the calling thread (see
//!   [`mm_set_message_handler`]).
//! - A handle (`mm_centerline *` and so on) is owned by the caller and freed with the
//!   `_free` function of its type. No function keeps a handle or a pointer it is given.
//! - Arrays the library returns (`mm_points`, `mm_ints`, `mm_mesh`, strings) are owned by
//!   the caller too and freed with their `_free` function.

mod arrays;
mod ccta;
mod centerline;
mod labeled_mesh;
mod pullback;
mod stitch;
#[cfg(test)]
mod tests;
mod tree;

pub use arrays::*;
pub use ccta::*;
pub use centerline::*;
pub use labeled_mesh::*;
pub use pullback::*;
pub use stitch::*;
pub use tree::*;

use multimodars::ccta::labeled_mesh::Vessel;
use multimodars::ccta::regions::TreeVessel;
use multimodars::report::{Console, Report};
use std::cell::{Cell, RefCell};
use std::ffi::{c_char, c_void, CStr, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};

// ---------------------------------------------------------------------------
// Status and errors
// ---------------------------------------------------------------------------

/// The function did what it was asked.
pub const MM_OK: i32 = 0;
/// multimodars could not do it: the Python functions raise an exception here.
pub const MM_ERROR: i32 = 1;
/// An argument is not what the C interface takes: a null pointer, a string that is not
/// UTF-8, a number that names nothing.
pub const MM_INVALID_ARGUMENT: i32 = 2;
/// A bug in multimodars. The handles are still valid, the call did nothing.
pub const MM_PANIC: i32 = 3;

/// Why a call did not return [`MM_OK`].
pub(crate) enum Failure {
    Error(String),
    Invalid(String),
}

impl From<String> for Failure {
    fn from(message: String) -> Self {
        Failure::Error(message)
    }
}

pub(crate) type Outcome = Result<(), Failure>;

pub(crate) fn invalid<T>(message: impl Into<String>) -> Result<T, Failure> {
    Err(Failure::Invalid(message.into()))
}

pub(crate) fn failed<T>(message: impl std::fmt::Display) -> Result<T, Failure> {
    Err(Failure::Error(message.to_string()))
}

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
    static HANDLER: Cell<Option<(MmMessageHandler, *mut c_void)>> = const { Cell::new(None) };
}

/// A string for C. A zero byte in the text ends it there.
pub(crate) fn c_string(text: &str) -> CString {
    let end = text.find('\0').unwrap_or(text.len());
    CString::new(&text[..end]).unwrap_or_default()
}

fn set_last_error(message: &str) {
    LAST_ERROR.with(|last| *last.borrow_mut() = c_string(message));
}

/// Runs the body of a function of the interface: its result becomes the status, a panic is
/// caught, and the reason of anything but success is kept for [`mm_last_error`].
pub(crate) fn guard(body: impl FnOnce() -> Outcome) -> i32 {
    match catch_unwind(AssertUnwindSafe(body)) {
        Ok(Ok(())) => MM_OK,
        Ok(Err(Failure::Error(message))) => {
            set_last_error(&message);
            MM_ERROR
        }
        Ok(Err(Failure::Invalid(message))) => {
            set_last_error(&message);
            MM_INVALID_ARGUMENT
        }
        Err(panic) => {
            let reason = panic
                .downcast_ref::<&str>()
                .map(|text| text.to_string())
                .or_else(|| panic.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "no reason given".to_string());
            set_last_error(&format!("multimodars panicked: {reason}"));
            MM_PANIC
        }
    }
}

/// Why the last call on this thread that did not return `MM_OK` failed. The text is valid
/// until the next call that fails on this thread. Empty if none has failed yet.
#[no_mangle]
pub extern "C" fn mm_last_error() -> *const c_char {
    LAST_ERROR.with(|last| last.borrow().as_ptr())
}

/// The version of multimodars, `"0.14.0"`.
#[no_mangle]
pub extern "C" fn mm_version() -> *const c_char {
    concat!(env!("CARGO_PKG_VERSION"), "\0").as_ptr().cast()
}

// ---------------------------------------------------------------------------
// Messages
// ---------------------------------------------------------------------------

/// Progress and results, what the Python functions print.
pub const MM_INFO: i32 = 0;
/// Something to look at although the computation went on, a warning in Python.
pub const MM_WARNING: i32 = 1;

/// Receives a message while a function runs, on the thread that called the function. The
/// text is only valid during the call.
pub type MmMessageHandler =
    unsafe extern "C" fn(level: i32, message: *const c_char, user_data: *mut c_void);

/// Sets who receives the messages of the functions this thread calls from now on, and
/// `user_data` to hand along with each. Without a handler (null, as at the start) messages
/// are written to stdout and warnings to stderr.
#[no_mangle]
pub unsafe extern "C" fn mm_set_message_handler(
    handler: Option<MmMessageHandler>,
    user_data: *mut c_void,
) {
    HANDLER.with(|current| current.set(handler.map(|handler| (handler, user_data))));
}

/// The messages of a computation, handed to the handler of this thread.
pub(crate) struct Messages;

impl Messages {
    fn send(level: i32, message: &str) {
        match HANDLER.with(Cell::get) {
            Some((handler, user_data)) => {
                let text = c_string(message);
                // SAFETY: the caller of `mm_set_message_handler` vouches for both.
                unsafe { handler(level, text.as_ptr(), user_data) }
            }
            None if level == MM_WARNING => Console.warn(message),
            None => Console.info(message),
        }
    }
}

impl Report for Messages {
    fn info(&mut self, message: &str) {
        Self::send(MM_INFO, message);
    }

    fn warn(&mut self, message: &str) {
        Self::send(MM_WARNING, message);
    }
}

// ---------------------------------------------------------------------------
// Arguments
// ---------------------------------------------------------------------------

/// What a handle points to.
pub(crate) unsafe fn handle<'a, T>(pointer: *const T, what: &str) -> Result<&'a T, Failure> {
    match pointer.as_ref() {
        Some(value) => Ok(value),
        None => invalid(format!("{what} is null")),
    }
}

pub(crate) unsafe fn handle_mut<'a, T>(pointer: *mut T, what: &str) -> Result<&'a mut T, Failure> {
    match pointer.as_mut() {
        Some(value) => Ok(value),
        None => invalid(format!("{what} is null")),
    }
}

/// What a handle that may be missing points to.
pub(crate) unsafe fn optional<'a, T>(pointer: *const T) -> Option<&'a T> {
    pointer.as_ref()
}

/// A string argument.
pub(crate) unsafe fn text<'a>(pointer: *const c_char, what: &str) -> Result<&'a str, Failure> {
    if pointer.is_null() {
        return invalid(format!("{what} is null"));
    }
    match CStr::from_ptr(pointer).to_str() {
        Ok(text) => Ok(text),
        Err(_) => invalid(format!("{what} is not UTF-8")),
    }
}

/// A string argument that may be left out with a null pointer.
pub(crate) unsafe fn optional_text<'a>(
    pointer: *const c_char,
    what: &str,
) -> Result<Option<&'a str>, Failure> {
    if pointer.is_null() {
        return Ok(None);
    }
    text(pointer, what).map(Some)
}

/// An array argument. A null pointer is an array of nothing.
pub(crate) unsafe fn slice<'a, T>(
    pointer: *const T,
    count: usize,
    what: &str,
) -> Result<&'a [T], Failure> {
    if count == 0 {
        return Ok(&[]);
    }
    if pointer.is_null() {
        return invalid(format!("{what} is null but its count is {count}"));
    }
    Ok(std::slice::from_raw_parts(pointer, count))
}

/// Refuses a null output before any work is done for it.
pub(crate) fn expect_output<T>(pointer: *mut T, what: &str) -> Outcome {
    if pointer.is_null() {
        return invalid(format!("{what} is null"));
    }
    Ok(())
}

/// A new handle, owned by the caller.
pub(crate) fn boxed<T>(value: T) -> *mut T {
    Box::into_raw(Box::new(value))
}

/// Frees a handle. Null is nothing to free.
pub(crate) unsafe fn release<T>(pointer: *mut T) {
    if !pointer.is_null() {
        drop(Box::from_raw(pointer));
    }
}

/// A count, an id or an index that C gives as a signed number.
pub(crate) fn index(value: i64, what: &str) -> Result<usize, Failure> {
    match usize::try_from(value) {
        Ok(index) => Ok(index),
        Err(_) => invalid(format!("{what} cannot be negative, got {value}")),
    }
}

/// A number of the core for C.
pub(crate) fn int(value: usize) -> i32 {
    i32::try_from(value).unwrap_or(i32::MAX)
}

/// A frame number that may be missing: negative for none.
pub(crate) fn frame_number(value: i64, what: &str) -> Result<Option<u32>, Failure> {
    if value < 0 {
        return Ok(None);
    }
    match u32::try_from(value) {
        Ok(frame) => Ok(Some(frame)),
        Err(_) => invalid(format!("{what} {value} is no frame number")),
    }
}

// ---------------------------------------------------------------------------
// Vessels
// ---------------------------------------------------------------------------

pub const MM_AORTA: i32 = 0;
pub const MM_RCA: i32 = 1;
pub const MM_LCA: i32 = 2;
/// Where a vessel may be left open: multimodars finds it.
pub const MM_ANY_VESSEL: i32 = -1;

pub(crate) fn coronary(vessel: i32) -> Result<Vessel, Failure> {
    match vessel {
        MM_RCA => Ok(Vessel::Rca),
        MM_LCA => Ok(Vessel::Lca),
        other => invalid(format!("vessel must be MM_RCA or MM_LCA, got {other}")),
    }
}

/// A coronary, or none for [`MM_ANY_VESSEL`].
pub(crate) fn coronary_or_any(vessel: i32) -> Result<Option<Vessel>, Failure> {
    if vessel == MM_ANY_VESSEL {
        return Ok(None);
    }
    coronary(vessel).map(Some)
}

pub(crate) fn tree_vessel(vessel: i32) -> Result<TreeVessel, Failure> {
    match vessel {
        MM_AORTA => Ok(TreeVessel::Aorta),
        MM_RCA => Ok(TreeVessel::Coronary(Vessel::Rca)),
        MM_LCA => Ok(TreeVessel::Coronary(Vessel::Lca)),
        other => invalid(format!(
            "vessel must be MM_AORTA, MM_RCA or MM_LCA, got {other}"
        )),
    }
}

pub(crate) fn vessel_number(vessel: Vessel) -> i32 {
    match vessel {
        Vessel::Rca => MM_RCA,
        Vessel::Lca => MM_LCA,
    }
}
