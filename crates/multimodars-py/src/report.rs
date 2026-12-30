//! Hands the messages of the core to Python.

use multimodars::report::Report;
use pyo3::exceptions::{PyRuntimeWarning, PyUserWarning};
use pyo3::prelude::*;
use std::ffi::CString;

/// Prints what the core did with Python's `print` and raises what looked wrong to it as a
/// `UserWarning`, so that both show up where Python output does (a notebook, pytest).
///
/// A message can fail, e.g. a warning that the user's filters turn into an error. The first
/// such error is kept for [`PyReport::finish`], later messages are dropped.
pub struct PyReport<'py> {
    py: Python<'py>,
    error: Option<PyErr>,
    /// Raise warnings as a `RuntimeWarning` and not as a `UserWarning`.
    runtime_warnings: bool,
}

impl<'py> PyReport<'py> {
    pub fn new(py: Python<'py>) -> Self {
        Self {
            py,
            error: None,
            runtime_warnings: false,
        }
    }

    /// A report that raises what looked wrong as a `RuntimeWarning`, for the functions that
    /// did so in Python.
    pub fn with_runtime_warnings(py: Python<'py>) -> Self {
        Self {
            runtime_warnings: true,
            ..Self::new(py)
        }
    }

    /// The result of the computation, unless it or one of its messages failed. An error of
    /// the computation is raised as a `ValueError`.
    pub fn finish<T>(self, result: Result<T, String>) -> PyResult<T> {
        self.finish_with(result.map_err(pyo3::exceptions::PyValueError::new_err))
    }

    /// [`PyReport::finish`] for a computation that says itself which error to raise.
    pub fn finish_with<T>(self, result: PyResult<T>) -> PyResult<T> {
        let value = result?;
        match self.error {
            Some(error) => Err(error),
            None => Ok(value),
        }
    }

    fn keep(&mut self, sent: PyResult<()>) {
        if let Err(error) = sent {
            self.error.get_or_insert(error);
        }
    }
}

impl Report for PyReport<'_> {
    fn info(&mut self, message: &str) {
        if self.error.is_some() {
            return;
        }
        let printed = self
            .py
            .import("builtins")
            .and_then(|builtins| builtins.getattr("print"))
            .and_then(|print| print.call1((message,)))
            .map(|_| ());
        self.keep(printed);
    }

    fn warn(&mut self, message: &str) {
        if self.error.is_some() {
            return;
        }
        // A message cannot hold a NUL byte as a C string.
        let text = CString::new(message.replace('\0', " ")).unwrap_or_default();
        let category = if self.runtime_warnings {
            self.py.get_type::<PyRuntimeWarning>().into_any()
        } else {
            self.py.get_type::<PyUserWarning>().into_any()
        };
        let warned = PyErr::warn(self.py, &category, &text, 1);
        self.keep(warned);
    }
}
