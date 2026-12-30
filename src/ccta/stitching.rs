//! Stitching an aligned intravascular geometry into the CCTA mesh it was removed from: the
//! rims of the opening are conditioned and joined to the end frames.

pub mod boundary;
pub mod end_cuts;
pub mod fitpack;
pub mod helpers;
pub mod side_branches;
pub mod stitch;
