// #![deny(clippy::unwrap_used)]
#![allow(clippy::too_many_arguments)]

//! The core of multimodars: fusing intravascular imaging with CCTA meshes.
//!
//! Nothing in here knows about Python. The Python module is built from
//! `crates/multimodars-py`, which only converts between Python objects and the types below.

pub mod ccta;
pub mod converters;
pub mod intravascular;
pub mod io;
pub mod report;
pub mod types;
