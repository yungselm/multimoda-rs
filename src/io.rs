//! Reading and writing geometry files, what `multimodars/io` does in Python.
//!
//! Meshes are read from STL files only, binary or text. Meshes are written as binary STL and
//! centerlines as OBJ polylines.

pub mod read_geometrical;
pub mod stl;
pub mod write_geometries;
