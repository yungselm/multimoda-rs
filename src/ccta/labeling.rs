//! Labelling a mesh: which vertices belong to the aorta, the coronaries, their branches and
//! the pullback segment. The mesh itself is not changed.

pub mod anomalous;
pub mod branches;
pub mod coronary;
pub mod geometry;
pub mod pullback;
pub mod topology;

pub use anomalous::label_anomalous_region;
pub use branches::{label_branches, label_branches_pair, vessel_of_centerline, vessel_of_points};
pub use geometry::{
    label_geometry, provided_ccta_mesh, read_ccta_mesh, CoronarySettings, LabelSettings,
};
