//! Changing which part of a labelled mesh there is: taking regions out or keeping only them,
//! removing a side branch, cutting the mesh flat at a slice. The labels follow the mesh.

pub mod boundary;
pub mod branch;
pub mod cut;
pub mod patch;
pub mod trim;

pub use boundary::{clean_open_boundary, open_boundary_edges, order_boundary_rings, CleanSettings};
pub use branch::remove_branch;
pub use cut::{
    cut_at_slice, cut_labeled_mesh, tree_slice, LabeledCut, SliceCut, SliceError, TreeVessel,
};
pub use patch::fill_ring_on_vessel_wall;
pub use trim::{extract_with_border_faces, keep_regions, remove_regions};
