# Changelog multimodars

All notable changes to this project will be documented in this file.
This project adheres to [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- A C interface: the crate `crates/multimodars-capi` builds `libmultimodars_c` (shared and
  static) with the header `crates/multimodars-capi/include/multimodars.h`. Its 97 functions are
  those of the Python package that a fusion needs (centerlines, labelling, the vessel tree,
  pullbacks and their alignment, scaling, removal, the stitch, remeshing, flat cuts), with the
  same names behind an `mm_` prefix. A function returns a status and `mm_last_error()` the
  reason of a failure; messages go to a handler the caller sets. See the README of the crate.
- In the core: `Centerline::get_branch` (the logic was in the Python binding, which now calls
  it; `PyCenterline.get_branch` returns what it did) and
  `ccta::stitching::stitch::stitched_labels`, the labels of a mesh on the mesh stitched from
  it, by vertex.

### Changed
- The Rust code is a workspace of two crates. The crate at the repository root is the core and no
  longer depends on PyO3; the PyO3 classes and functions moved to `crates/multimodars-py`, which
  the Python module is built from. Nothing changes for Python users.
- The pipelines behind `from_file_*` / `from_array_*` (`full_processing_rs` and the others in
  `entry.rs`) moved out of the bindings into the core, `src/intravascular/entry.rs`.
- Removed the unused `toml` dependency.
- `label_geometry`, `label_branches` and `label_anomalous_region` are computed in Rust
  (`src/ccta/labeling/`); the Python functions only load the mesh, call them and plot. They
  return the same vertices and print the same messages. What differs:
  - `"proximal_points"`, `"distal_points"`, `"anomalous_points"` and `"off_path_points"` are
    listed in the order of the mesh vertices (the order was arbitrary before).
  - A label holding points that are not vertices of `results["mesh"]` raises a `ValueError`
    naming the key, instead of being used as it is.
  - `label_branches` and `label_anomalous_region` need `results["mesh"]`, and replace only the
    lists they change.
  - In a mesh with several vertices at the same place, all of them get the label.
- New in the core: `LabeledMesh` (a mesh with its regions and branch labels as vertex indices,
  what the `results` dictionary is converted to and from) and `Report`, through which the core
  hands its messages to Python's `print` and `warnings`.
- `load_centerline`, `prepare_centerline`, `numpy_to_centerline`, `label_branches_pair` and
  `discretize_vessel_tree` are computed in Rust; the Python functions only call them and plot.
  They return the same values and print the same messages. What differs:
  - A side branch `discretize_vessel_tree` cannot cut is reported as a `UserWarning`. It was a
    line on stderr, which a notebook does not show.
  - `load_centerline` reads a text file itself instead of through `numpy.genfromtxt`, by the
    same rules (`#` comments, empty lines, a value that is no number counts as missing). The
    source has to be a path, and an empty file raises its error without numpy's
    "Empty input file" warning before it.
  - `label_branches_pair` leaves `results` as it was if either vessel fails. Before, the RCA
    labels were already written when the LCA failed.
  - The binding `multimodars.multimodars.discretize_vessel_tree` takes the `results` dictionary
    instead of lists of vertices, faces and points. `multimodars.discretize_vessel_tree` is
    unchanged.
- `discretize_vessel_tree` cuts the aorta from `"aorta_points"`, `"rca_removed_points"` and
  `"lca_removed_points"`. The vertices removed from the LCA (`acute_takeoff_lca=True`) were
  left out of the aorta before. `results` needs all three keys.
- New in the core: `ccta::centerline_prep` (`load_centerline`, `prepare_centerline` with
  `PrepareSettings`), `read_centerline_csv`, `Centerline::from_coordinates` and
  `discretize_vessel_tree` on a `LabeledMesh`, which replaces
  `DiscretizedVesselTree::from_results_dict`.
- `remove_labeled_points_from_mesh`, `keep_labeled_points_from_mesh`,
  `extract_region_with_border_faces`, `remove_branch`, `cut_at_slice` and
  `fill_ring_on_vessel_wall` are computed in Rust (`src/ccta/regions/`), and so are
  `open_boundary_edges`, `order_boundary_rings` and `clean_open_boundary` of
  `multimodars.ccta.stitching`. The Python functions only call them. They give the same meshes,
  labels and messages. What differs:
  - A boundary ring starts at its lowest vertex and leaves it towards the lower of its two
    neighbours. Before, start and direction followed the iteration order of a Python set. The
    ring is the same cycle, but three things follow from where it starts: rings that are joined
    (`target_boundaries` lower than the rings found) are chained in another order, a rim with
    two spikes next to each other can lose the other one of them, and the patch closing an
    ostium is split along the other diagonals when the ring runs the other way.
  - Every vertex list of the returned dictionary is in the order of the mesh vertices, each
    vertex once. "Removed N" counts those vertices; it counted the points given, also twice and
    off the mesh.
  - `"prox_boundary_points"` and `"dist_boundary_points"` of a stitch stay ordered lists that
    follow the mesh. `cut_at_slice` could add its ring vertices to them before.
  - `remove_branch` and `cut_at_slice` take a `PyCenterline` (and a `PyDiscretizedVesselTree`)
    only, not any object with the same methods.
  - `keep_labeled_points_from_mesh` takes `target_boundaries=None` like the removal does.
  - `fill_ring_on_vessel_wall` raises an `IndexError` for a ring vertex that is not in the mesh
    and a `ValueError` for an empty axis.
  - `LabelledCut` (what `multimodars.ccta._cutting.cut_labelled_mesh` returns) is a class of the
    extension module, no dataclass.
- New in the core: `ccta::regions` (`remove_regions`, `keep_regions`,
  `extract_with_border_faces`, `remove_branch`, `cut_labeled_mesh`, `cut_at_slice`,
  `tree_slice`, `open_boundary_edges`, `order_boundary_rings`, `clean_open_boundary`,
  `fill_ring_on_vessel_wall`), `LabeledMesh::rims` (the rings of the openings a removal left,
  `"boundary_points_1"`, ... in Python) with `LabeledMesh::carried_to`, and `Keep::from_name`.
- `scale_region_centerline_morphing`, `find_distal_and_proximal_scaling`, `find_aorta_scaling`,
  `find_aortic_wall_scaling`, `sync_results_to_mesh` and `sync_tree_to_mesh` are computed in
  Rust (`src/ccta/scaling.rs`); the Python functions only call them. They return the same
  values and print the same messages. What differs:
  - `find_distal_and_proximal_scaling` raises a `ValueError` for `dist_range=0` or
    `prox_range=0`. Before, `dist_range=0` took every frame as the distal reference and
    `prox_range=0` gave a proximal scaling of 1.8e308.
  - The error of `find_aorta_scaling` for a frame without `"Wall"` extras names the frame
    (`No Wall extras found for frame 7`, was `frame ?`). Without any frames it is the
    `ValueError` for a missing aortic wall, no `IndexError`.
  - `sync_results_to_mesh` raises a `ValueError` if the two meshes differ in their number of
    vertices.
  - `sync_tree_to_mesh` accepts `k=1`, takes all vertices if `k` is larger than their number,
    and raises a `ValueError` for `k=0`.
  - `scale_region_centerline_morphing` needs a `PyCenterline` also when no vertex is scaled
    (`None` passed before). A centerline without points raises a `ValueError` where there is
    something to scale or compare; it was a Rust panic.
  - Nothing to compare is a `ValueError` that says what is missing: no anomalous points (or
    only one, which leaves none for the distal end), no lumen points in the frames, an empty
    `"rca_removed_points"` for `find_aorta_scaling`. These returned a scaling of 1.8e308 mm
    before, which scaling the mesh then turned into `inf`. `find_proximal_distal_scaling` and
    the binding `find_aortic_scaling` raise it too. `find_aortic_wall_scaling` raises it for
    an empty `"aorta_points"` or centerline, where it returned 0.
  - `sync_tree_to_mesh` moves the centroid of a contour by what the points of the contour
    moved on average. Before, it replaced the centroid by the mean of the points. But the
    centroid of a tree contour is the centerline point it was cut at, up to 4 mm from that mean
    on the example data (0.17 mm in the median), so the first sync moved every centroid and
    with it the reference triplets, also when the mesh had only been shifted.
  - The binding `multimodars.multimodars.find_aortic_wall_scaling` takes the frames, the aortic
    centerline and `results`, like `multimodars.find_aortic_wall_scaling`. The one that took a
    reference point and a list of points is gone.
  - `multimodars/ccta/scaling_helpers.py` is removed, its one function is in the core.
- New in the core: `ccta::scaling` with the six functions under their Python names
  (`extract_wall_from_frames` for the wall reference; `sync_results_to_mesh` is not needed
  where labels are vertex numbers), `morphing::scaling::morph_point`, `Display` for
  `Centerline`, and `report::python_float` / `rounded_to_cents` for numbers in messages.
- The preparation of a stitch is computed in Rust (`src/ccta/stitching/`): the boundary rings
  and their conditioning (`multimodars.ccta.stitching.boundary`: `order_points_list` and the
  private functions down to `_prepare_prox_dist_boundary_pts`), the plane helpers
  (`stitching.helpers`) and `cut_clean_ends` / `end_target` (`stitching.end_cuts`). The Python
  modules only import or call them.
  On the example data every function returns the same values (to 1e-12) and prints the same
  messages, and `stitch_ccta_to_intravascular` gives the same mesh. What differs:
  - The smoothing spline through the coronary half of an ostial ring (`"highest_z"`) is
    computed by a port of the FITPACK routines behind `scipy.interpolate.splprep`
    (`src/ccta/stitching/fitpack.rs`) instead of by scipy. A fit FITPACK is not content with
    is reported as a `UserWarning` with scipy's text; scipy raised a `RuntimeWarning`.
    `stitching.boundary` no longer imports scipy.
  - `order_points_list` walks from the first point to its neighbour with the lower vertex
    number. Before, the direction followed the iteration order of a Python set. The ring is
    the same cycle from the same start. Points that are not one connected ring are still
    ordered by angle around their middle, but may now start elsewhere or run the other way.
  - `_densify_boundary` adds the faces of a subdivided rim in the order of the faces they
    replace. Before, their order followed a Python set. The vertices and faces are the same,
    in another order, so the stitched mesh is the same surface with its vertices and faces
    numbered differently.
  - `cut_clean_ends` cuts the rims of `results["mesh"]`, which has to be there. For results
    that only have the flat `"boundary_points"` list it takes the rims of the mesh that hold
    one of those points; it failed with a `StopIteration` before.
  - The private helpers no other module used are gone from Python; they are functions of the
    core: `_project_to_best_fit_plane`, `_project_onto_plane`, `_angle_between_planes_deg`,
    `_write_ring_to_mesh`, `_signed_area_projected`, `_newell_normal`,
    `_smooth_ring_laplacian`, `_even_arclength_samples`, `_flatten_smooth_respace`,
    `_largest_circular_true_run`, `_split_ring_by_aorta_direction`,
    `_ostium_aortic_side_points`, `_resample_open_polyline`, `_duplicate_ostium_half_offset`,
    `_hermite_arc`, `_taper_ring_displacement`, and of `end_cuts` `_cut_end`,
    `_branch_of_ring`, `_branch_sizes`, `_contour_plane`, `_nearest_clear_contour`.
- The side branches are reconnected in Rust: `reconnect_side_branches`,
  `reconnect_side_branches_report` and `side_branch_targets`
  (`multimodars.ccta.stitching.side_branches`) call the extension, and the module no longer
  imports scipy. On the example data the same branches are joined at the same contours, with
  the same meshes, messages and warnings. What differs:
  - `iv_frames`, `tree` and `centerlines` have to be the objects their type hints name
    (`PyFrame`, `PyDiscretizedVesselTree`, `PyCenterline`). Before, anything with the same
    attributes was taken; it is a `TypeError` now.
  - Input that cannot work is refused before anything is cut, with a `ValueError`: fewer than
    two frames or frames of fewer than three points, frames with different numbers of points,
    a `max_ring_spacing_mm` that is not positive (these failed further in before), and a
    missing centerline of a vessel that has a loose branch (a `KeyError` when that branch was
    reached).
  - The branch of a loose piece is the one most of its mesh vertices are labelled with.
    Before, vertices at the same place counted once. It only matters for a mesh with
    duplicated vertices where two branches are close to a tie.
  - The frame nearest to a point is found by going through all frames instead of with a
    scipy k-d tree, and the outline around a double branch is a monotone-chain convex hull
    instead of Qhull's. The results are the same, except that of two frames at exactly the
    same distance the first is taken, and points lying on a straight edge of the hull are
    left out.
  - A cut rim is carried to the wall facing along its branch's centerline. Where the
    centerline first runs within the plane of the rim (it leaves the cut sideways), the rim
    now faces the side the centerline ends on. Before, the side came down to the sign of a
    singular vector, which is arbitrary.
  - The private helpers are gone from Python, except `_branch_path`, `_sweep_ring` and
    `_loose_pieces`, which a test and `examples/fullworkflow.py` use.
- The stitch itself is computed in Rust: `stitch_ccta_to_intravascular` and
  `stitch_cut_targets` (`multimodars.ccta.stitching.core`) each make one call to the
  extension, and so does `_stitch_rings`. The clean-up of the merged mesh no longer goes
  through trimesh and networkx: merging the vertices, dropping double and degenerate faces,
  closing the holes of three and four edges and removing unused vertices are ports of what
  trimesh did. On the example data every stitch gives the same mesh, points, messages and
  errors as before, and `_stitch_rings` the same vertices and faces. What differs:
  - A stitch no longer sets `trimesh.tol.merge = 0.001` for the rest of the Python session.
    Vertices are still merged at three decimals. The degenerate faces of the intravascular
    wall are now always judged with 0.001; before, the first stitch of a session used
    trimesh's own 1e-8 there and the later ones 0.001.
  - Without a `tree`, labels and boundary points of `results` that are no vertices of `mesh`
    are left out of the returned dictionary, as they already were with a `tree`.
  - Labels stay with the rim vertices the conditioning moves. Before, they were looked up by
    coordinate afterwards and lost. It only shows for a label that holds rim vertices, e.g. a
    rim on an off-path piece.
  - Input that cannot work is a `ValueError`: an intravascular geometry without frames,
    frames with different numbers of lumen points, and a fillet weight that has not one value
    per boundary point (`_stitch_rings`). These failed further in before.
  - With a `tree`, the coordinates in `"anomalous_points"` are plain floats instead of
    `numpy.float64`.
  - The private helpers `_ostium_away_direction`, `_orient_patch`, `_fillet_arc_layers` and
    `_stitch_rings_rounded` are gone from Python; `_stitch_rings` is the extension function.
- `multimodars.multimodars.stitch_parts` takes the arguments of
  `stitch_ccta_to_intravascular` and returns its results together with the surfaces that
  were merged (`"ccta"`, `"prox_patch"`, `"dist_patch"`, `"iv_wall"`, `"bridges"`).
  `examples/visualize_stitching.py` and the fillet tests use it instead of replacing
  functions of the Python module while a stitch runs.
- `PyDiscretizedBranch(contours, parent=None)` and `PyDiscretizedVesselTree(rca, lca,
  discretized_aorta=[], ao_rca=(0, 0, 0), ao_lca=(0, 0, 0), spacing=1.0)` can be made from
  Python. Before, a tree could only come from `discretize_vessel_tree`. The tests of the side
  branches build their trees, frames and centerlines with them instead of with stand-ins.
- New in the core: `ccta::stitching` with `helpers`, `boundary` (the functions under their
  Python names without the underscore, `RingPreparation`, `PreparedRings`, `TwoHalfSettings`),
  `end_cuts` (`cut_clean_ends` on a `LabeledMesh`, `End`, `CleanEnds`, `end_target`),
  `fitpack` (`splprep`, `SplineCurve::splev`) and `side_branches`
  (`reconnect_side_branches_report` on a `LabeledMesh` and the lumen rings, with
  `ReconnectSettings` and `Reconnection`; `side_branch_targets`, `loose_pieces`,
  `branch_path`, `sweep_ring`) and `stitch` (`stitch_ccta_to_intravascular` on a
  `LabeledMesh` with `StitchSettings`, `StitchTree`, `Stitched` and `StitchParts`;
  `stitch_cut_targets`, `stitch_rings` with `Fillet`, `fillet_arc_layers`,
  `ostium_away_direction`, `lumen_surface`).
- Repairing, closing and remeshing a stitched mesh no longer needs pymeshlab:
  `fix_and_remesh_stitched_mesh`, `postprocess_stitched_mesh` and `manual_hole_fill`
  (`multimodars.ccta.postprocessing`) each make one call to the extension. pymeshlab is not
  imported anywhere any more and the extra `multimodars[meshlab]` is gone; pip only warns
  when it is still asked for. `manual_hole_fill` gives the same faces and winding as before
  on all 13 recorded meshes, and the Taubin smoothing of `postprocess_stitched_mesh` is a
  port of `trimesh.smoothing.filter_taubin`. The repair, the hole closing and the remeshing
  are new code and not MeshLab's (which is GPL): the remeshing follows the uniform remeshing
  of the pmp-library (MIT), as the tools of HolOrama-cpp do. Parameters, defaults and the
  lines printed with `verbose=True` are the same. What differs:
  - The remeshed mesh is another mesh of the same surface, not the same vertices and faces.
    On the four stitched example meshes at 0.5 mm: mean edge length 0.997 of the target
    (MeshLab 1.02), 96 % of the edges between 0.8 and 4/3 of the target (94 %), 4 % more
    vertices, at most 0.10 to 0.17 mm away from the input (0.11 to 0.19 mm), every result
    watertight, in 3 to 5 s instead of 17 to 24 s.
  - Edges that fold by more than 30° are kept as they are, which is what MeshLab did by
    default. The thin triangles of the stitch seam lie along such edges and stay thin: the
    smallest angle of the four results is 0.25° to 1.6° (MeshLab 0.97° to 2.0°, the inputs
    0.97° to 1.6°). No triangle is left without area.
  - There is no limit on the distance to the input (MeshLab was given half the edge length).
    The new vertices are put back onto the input surface instead.
  - Holes are closed with the triangulation that folds least, without new vertices. Holes of
    more than 1000 edges stay open, as before.
  - Vertices with the same coordinates are merged before the repair and not after it. Two
    bodies that touch in a vertex or along an edge come back as two closed bodies. MeshLab
    gave one body for two boxes sharing an edge, with a volume of 0.35 instead of 128 at
    0.5 mm.
  - A mesh without faces, an edge length that is not above 0 and a negative
    `remesh_iterations` are a `ValueError`. With `remesh_iterations=0` the mesh is only
    repaired and closed.
  - `postprocess_stitched_mesh` no longer takes `**kwargs`. They were handed to
    `fix_and_remesh_stitched_mesh`, which takes no other argument, so an unknown keyword was
    a `TypeError` before as well.
  - The notebook job of the CI installs the package without the extra.
- New in the core: `ccta::postprocessing` with `manual_hole_fill`,
  `fix_and_remesh_stitched_mesh`, `postprocess_stitched_mesh` and `filter_taubin`, and below
  it `repair` (`make_manifold`, `fix_normals`, `is_watertight`), `holes` (`hole_loops`,
  `close_holes`) and `remesh` (`remesh_uniform` with `RemeshSettings`).
- Geometry files are read and written in Rust: `read_mesh`
  (`multimodars.io.read_geometrical`), `export_section_stl` and `centerline_to_obj`
  (`multimodars.io.write_geometries`) each make one call to the extension, and so does
  `label_geometry`, which takes the mesh as a file or as an object as before. The STL reader
  and writer are our own and no longer trimesh's. On 23 test files and the 7 STL files of the
  example data `read_mesh` gives the same vertices and faces as before for every file that
  holds a mesh (binary and text, several solids, double and flat faces, mixed winding, small
  holes), and the files `export_section_stl` writes for the labelled example mesh are the
  same byte for byte. What differs:
  - `read_mesh` reads STL files only. Any other file type is a `RuntimeError` that says so;
    before, trimesh also read e.g. `.obj` and `.ply`. To label such a mesh, load it with
    trimesh and pass the mesh to `label_geometry` or `multimodars.ccta.label`.
  - A file that is no STL file is a `RuntimeError`: one that was cut off or has bytes too
    many, an empty one, a text file without `endsolid`. Before, each came back as a mesh
    without faces and the warning that it is not watertight. A file that says it holds no
    triangle still does.
  - The mesh `read_mesh` returns is a plain `trimesh.Trimesh` of the vertices and faces. It
    no longer has the file name in its `metadata` and the normals of the file as its face
    normals.
  - The texts of the errors for a file that cannot be read differ. The types are the same.
  - `export_section_stl` computes the normals it writes from the faces. Before, a mesh that
    was given its normals (e.g. `trimesh.creation.box`) had those written, which differ from
    the computed ones in the sign of a zero.
  - `export_section_stl` looks for `results["mesh"]` before it makes the folder.
  - `centerline_to_obj` writes `\n` line ends on every system and shows the path in its
    message as a string also when a `pathlib.Path` was passed. A `cl` that is no
    `PyCenterline` is still a `TypeError`, with the text of the extension.
  - Errors of the operating system are raised as the same types (`FileNotFoundError`,
    `FileExistsError`, ...) with the text `<what> (os error <n>): '<path>'`.
- New in the core: `io` with `stl` (`parse_stl`, `binary_stl`), `read_geometrical`
  (`read_mesh`, `ReadMeshError`) and `write_geometries` (`export_section_stl`,
  `centerline_to_obj`, `ExportError`); `ccta::labeling::read_ccta_mesh` and
  `provided_ccta_mesh` for the messages of `label_geometry`; `report::python_repr`.
- The converters of `multimodars/_converters.py` run in Rust: `to_array`,
  `numpy_to_inputdata`, `numpy_to_geometry`, `array_to_pyinputdata`,
  `geometry_to_frames_array`, `geometry_to_trimesh` and `structure_to_trimesh`
  (`numpy_to_centerline` already did). The Python functions keep their signatures and
  docstrings and only call the extension. `structure_to_trimesh` no longer uses scipy and
  Qhull: the clusters and their convex hulls are computed by the core. On 100 recorded calls
  that return no hull (geometries from files and arrays, round trips, every kind of record
  array, errors) 92 return the same as before, down to the last bit of every centroid, with
  the same warnings and errors; the other 8 are the differences below. On 43 recorded calls
  of `structure_to_trimesh` (0 to 46 hulls each) every hull has the same corners in the same
  order and the same volume within 1e-11 of it. What differs:
  - The triangles of a hull come sorted, each starting at its lowest corner. A flat side of
    more than three corners (the end of a structure on its first and last frame) is a fan of
    triangles; Qhull split such a side differently (5 of the 43 calls).
  - A point of a structure is a corner of its hull only if it sticks out by more than 1e-10
    of the size of the cluster. On frames whose points share a plane exactly the corners are
    those of Qhull (36 of 36 dense test clouds). On frames tilted in space, where points
    share their plane only up to rounding, Qhull also kept points inside the flat ends as
    corners (1 to 45 more per hull in 30 of 36 clouds); these are no longer corners. The
    volume is the same within 1e-11 of it, every hull is watertight.
  - The meshes `structure_to_trimesh` and `geometry_to_trimesh` return are plain
    `trimesh.Trimesh` objects of the vertices and faces.
  - `geometry_to_trimesh` raises a `ValueError` for contours that differ in their number of
    points (before: a mesh whose faces used the wrong vertices) and for contours without
    points (before: an `IndexError`). `contour_type` has to be a `PyContourType` or `None`.
  - `to_array` of a contour without points has the shape `(0, 4)`, before `(0,)`.
  - `to_array` of a frame and `geometry_to_frames_array` list the extras in the order
    `eem`, `catheter`, `wall`. Before, the order changed from frame to frame.
  - `numpy_to_inputdata` and `numpy_to_geometry` take anything `numpy.asarray` reads, e.g.
    nested lists (before: an `AttributeError`), and `numpy_to_geometry` takes one row
    `[frame_index, x, y, z]` without the outer dimension like `numpy_to_inputdata` does
    (before: an `IndexError`).
  - Rows of a layer that do not hold four numbers are a `ValueError` that names the layer
    and its shape (`lumen_arr must have rows [frame_index, x, y, z], got shape (5, 3)`),
    before `not enough values to unpack`. Every layer with rows is checked, also an EEM that
    has no frame in common with the lumen. An array of more than two dimensions is a
    `ValueError`.
  - A frame index that is `NaN` is the same `ValueError` as before, without numpy's
    `RuntimeWarning` about the cast ahead of it.
  - `array_to_pyinputdata` reads a structured record array with the fields `measurement_1`
    and `measurement_2` whatever its length. Before, more than one row failed (`The truth
    value of an array with more than one element is ambiguous`) and a single row lost a
    measurement of 0. Its layers are read as numbers, so text that reads as a number is
    taken as that number.
  - Where more than one argument is wrong, which of the errors is raised can differ.
- New in the core: `converters` with `Table` (the rows of a two-dimensional array),
  `mean` (adds like `numpy.mean`), `input_contours_from_rows`, `layer_from_rows`,
  `geometry_from_rows`, `reference_points_from_rows`, `structures_from_rows`,
  `points_to_rows`, `structures_to_rows`, `contour_surface`, `geometry_to_mesh`,
  `structure_to_meshes` and `ConvertError`; `converters::hull` with `convex_hull` and
  `clusters`. `ccta::stitching::stitch::lumen_surface` builds its tube with
  `contour_surface` and returns an error for frames without lumen points, where it returned
  a mesh without faces.
- The vessel a centerline belongs to (`"rca"` or `"lca"`), which `ccta.scale` needs to find
  the branch labels, is found in Rust: the extension has `vessel_of_centerline(results,
  centerline)` and the core `ccta::labeling::vessel_of_points`. It reads the same points as
  the Python function it replaces (every `len // 2000`-th of `"rca_points"` and
  `"lca_points"`) and gave the same answer in 400 of 400 random cases, the error for results
  without coronary points included. `multimodars/ccta/_results.py` is removed: this was its
  last function in use, and the package no longer imports scipy anywhere.
- scipy and networkx are no longer installed with the package. The package runs without
  them: its tests pass with both blocked, except the 26 that compare against trimesh
  functions which need them. `scipy` is now part of the `viz` extra, because trimesh needs
  it to draw the rings of `plot_boundary_edges`, and both are in the `test` dependency group
  (and with it in `dev`). Install them yourself if you call trimesh functions that need
  them (`split`, `convex_hull`, `fill_holes`, `nearest`, ...) on the meshes the package
  returns. `uv.lock` is not updated.
- The four pipelines of `multimodars.ccta`, `label`, `scale`, `stitch` and
  `create_wall_mesh`, are computed in Rust: the core has them as `ccta::pipeline` (also
  `ccta::{label, scale, stitch, create_wall_mesh}`, with `PipelineError`), the extension as
  functions of the same names, and the Python functions only call them. On 50 calls recorded
  before and after on the example data (file, mesh, path and array inputs, both takeoffs,
  missing labels, with and without a tree, the errors of each step), 48 return the same
  dictionary to the last bit, in the same key order, with the same printed lines and
  warnings. What differs:
  - `scale` without `results["mesh"]` raises its `KeyError` before the scaling factors are
    searched and printed, not after.
  - `stitch` with a `tree` but without `centerlines` raises its `ValueError` before the
    regions are removed, not after.
  - `label(control_plot=True)` shows its plot once all labelling is done, so it also shows
    the proximal region of the pullback branch and the counts of every label. It was shown
    after the first step.
  - `scale` moves the point lists to the scaled mesh once at the end instead of after each
    of its three steps; the lists are the same.
- `ccta.label` has a new parameter `bounding_sphere_radius_mm_branches` (default 3.0), the
  radius of the sphere the coronary vertices are split per branch with. It was fixed at
  3.0 mm: `bounding_sphere_radius_mm_rca` / `_lca` are only the spheres the vessels are
  found with. In the core it is the argument `branch_sphere_radius_mm` of `ccta::label`.
- Removed from the extension `multimodars.multimodars`: ten functions that the package no
  longer calls since its steps run in the core. None was exported by `multimodars` itself,
  and the core functions behind them stay:
  `find_aortic_points`, `final_reclassification`, `clean_outlier_points`,
  `find_points_by_cl_region`, `keep_largest_connected_component`, `remove_occluded_points`,
  `vessel_of_centerline`, `adjust_radius_centerline_morphing`, `find_aortic_scaling` and
  `fix_mesh_winding`. Use `label_geometry`, `label_anomalous_region`,
  `scale_region_centerline_morphing`, `find_aorta_scaling` and `fix_and_remesh_stitched_mesh`
  instead. `cut_mesh_at_contour` and `fill_holes_fan` stay, as they are documented.
  The Python tests of the removed functions are removed where the same cases are tested in
  the core (`src/ccta/labeling/coronary.rs`, `branches.rs`, `topology.rs`).
- `label_geometry` (and with it `ccta.label`) prints two more lines per vessel with an acute
  takeoff, "Total faces to exclude: N" and "Excluded N faces, removed M points (...)". They
  were written straight to the standard output of the process, which a notebook does not
  show; now they come through Python's `print` in their place among the other lines.
- Reading a pullback folder no longer writes "process_directory: unknown mapping name
  'catheter', skipping" to stderr on every call: the catheter has no file to read.
- `to_obj` and `PyGeometry.downsample` are computed in the core (`intravascular::to_object::
  to_obj`, `Geometry::downsample`); the extension only converts. Same files and same
  geometries (20 downsampled geometries and 68 OBJ files compared byte for byte).
- `find_sharp_angles` prints its line from the extension (new function `find_sharp_angles`
  there); the Python function calls it and plots.
- The default `contour_types` (lumen, catheter, wall) and `labels` (none) of the
  `from_file_*`, `from_array_*`, `align_*` functions and `to_obj` are filled in by the
  extension: its functions take `None` for both. The Python functions pass their arguments
  on as they are.

### Fixed
- `find_aorta_scaling` and `ccta.scale` work for a pullback of the LCA. They read
  `"rca_removed_points"` whatever the vessel, so with an acute takeoff of the LCA they
  stopped with "Nothing to compare for the aortic scaling: 0 points removed". Now they take
  the removed points of the vessel that has some. Both have a new parameter `vessel`
  (`"rca"` or `"lca"`, default `None`) to name the coronary of the pullback:
  - If both `"rca_removed_points"` and `"lca_removed_points"` hold points and no `vessel` is
    given, they raise a `ValueError` that asks for it.
  - Only one of the two keys has to be there. With neither, the `KeyError` names both.
    Results without `"rca_removed_points"` but with an empty `"lca_removed_points"` now
    raise the `ValueError` above instead of `KeyError('rca_removed_points')`.
  - `ccta.scale` moves the vertices removed from both coronaries with the aortic wall
    (`aorta_points + rca_removed_points + lca_removed_points`). It left those of the LCA
    where they were.
  - With `vessel`, `ccta.scale` also takes the branch labels of that vessel instead of
    finding the vessel of `cl_vessel` from the points.
  - Nothing changes for results with removed points of the RCA only: on the 50 recorded
    pipeline calls only the case without `"rca_removed_points"` differs.
  New in the core: `ccta::scaling::vessel_of_removed_points` with `RemovedPointsError`, and
  the argument `vessel` of `ccta::scale`.
- OBJ files written by `to_obj` name their material file without a folder
  (`mtllib lumen.mtl`). They held the path of the output folder as it was given, which
  no longer leads to the file once the folder is moved or sent on. The OBJ files of
  `from_file_*` / `from_array_*` already did this.
- Every material file defines the material its OBJ file uses. The OBJ files say
  `usemtl displacement_material`, but only the lumen and EEM material files of
  `from_file_*` / `from_array_*` defined that name: the catheter and wall files defined
  `black_material` and `transparent_material`, and all files of `to_obj` and of a single
  pullback defined `material`, so a viewer showed those meshes without their colour. Only the
  first line of the `.mtl` files changes; the OBJ files are the same. New in the core:
  `intravascular::io::output::MATERIAL_NAME`.
- The two tests in `tests/test_wrappers.py` run. They called `from_array_single` and
  `from_file_single` with arguments that do not exist, caught the error and skipped.
- The points of a geometry say which frame they are on. In every geometry the package
  builds (`from_file_*`, `from_array_*`), resamples or cuts to the overlap of a pair, the
  `frame_index` of each lumen, EEM, catheter, wall and structure point is now the `id` of
  its frame. Before, the points kept an older number: the image frame when there were no
  records, an order from the middle of the build when there were, so it matched neither the
  frame's `id` nor its `original_frame`. The image frame is where it was, on
  `contour.original_frame` and on `reference_point.frame_index`. No coordinate changes.
  New in the core: `Frame::renumber`.
- `to_array` of a geometry or frame and `numpy_to_geometry` now undo each other. The
  `"reference"` row of a frame is numbered like the lumen rows of its frame instead of
  carrying the image frame, and with the fix above all rows are numbered by frame `id`.
  Before, `numpy_to_geometry` on the arrays of an aligned geometry returned the frames in
  reversed order, dropped or misplaced the reference points (with the warning "dropped
  reference point(s) ... without lumen rows") and dropped structures; this was so for all
  13 geometries tried (single pullbacks from arrays with and without records, smoothing and
  catheter, from files, and both sides of pairs), which now come back with the same frames,
  references, extras and structures and without a warning.
  - What changes for callers: the first column of the arrays from `to_array(geometry)`,
    `to_array(frame)`, `to_array(contour)` and `geometry_to_frames_array` is the frame `id`
    for geometries from the pipeline (in 65 arrays recorded before and after, only this
    column differs). The `"reference"` rows no longer hold the image frame; read
    `frame.reference_point.frame_index` or `geometry.reference_frames()` for it. A geometry
    built from arrays has the row numbers as `original_frame`, so after a round trip
    `master_reference` is given in row numbers.

## [0.14.0]

### Changed
- Double side branches (one trunk splitting right outside the wall, holes overlapping) are
  joined through one shared hole instead of being left loose.
- Bifurcation reference triplets: side points are ordered by where the child branch leaves, not
  by the parent direction, which swapped them and started `align_combined` ~180° off.
- `align_combined` / `align_three_point`: the lumen point behind the reference is matched to
  `main_ref_pt` (was lumen point 0, giving a 10–45° start offset).

### Fixed
- Side-branch hole rim cleaning only cuts corners sharper than 60° (was ≤90°, repeatedly), which
  ate into neighbouring holes or the segment end.
- A hole lying inside an earlier one named the wrong branch as overlapping.

## [0.13.4]

### Changed
- Side branches without a chosen cut contour: contours are tried from 0 (up to 20) and the first
  that joins is taken, unless it cuts off a child branch. A chosen contour is used as is, with a
  warning if it cuts off a child. The contour taken is reported in `"cut_slices"`.
- Side-branch holes running past an end of the intravascular segment are moved in instead of
  leaving the branch loose; the error for branches that still don't fit names end and overrun.

### Fixed
- `remove_branch`: a branch touching the mesh in two places has each opening closed separately
  (with a warning) instead of one patch spanning both.
  `remove_labeled_points_from_mesh(target_boundaries=None)` keeps every ring as is.

## [0.13.3] - 2026-11-16

### Changed
- Side-branch bridges follow the branch centerline: the cut ring is carried back as one layer per
  centerline point (turned to lie across it), and the bridge runs layer to layer to the hole
  instead of a single straight strip that cut the corner on bending branches.

## [0.13.2] - 2026-11-13

### Fixed
- A side branch whose cut ring has more points than the rim of its hole in the intravascular
  wall (a small or finely meshed branch) was left loose ("lower max_ring_spacing_mm", which the
  stitch does not pass on). Points are now added along the hole's rim until each ring point has
  its own rim vertex.

## [0.13.1] - 2026-11-13

### Added
- `stitch_cut_targets(iv_mesh, results, tree)`: what the stitch would cut, to choose its contours
  first: the branch of the distal and proximal rim with its default contour (`None` for an
  ostium), and the side branches it would reconnect.
- The stitch with `tree` returns `"cut_slices"` (the contour each end and side branch was cut
  at) and `"not_reconnected"` (why each other side branch was left loose).
- `reconnect_side_branches_report` and `side_branch_targets`, the same for
  `reconnect_side_branches`.

### Changed
- `cut_clean_ends` returns the contour each end was cut at (`{"distal": k, ...}`) instead of the
  set of ends.

## [0.13.0] - 2026-11-13

### Added
- Clean stitch rims: with `tree`, the distal rim (and a proximal one that is not the ostium) is cut
  flat at a tree contour instead of keeping the jagged removal rim. `distal_cut_slice` /
  `proximal_cut_slice` choose the contour (default: nearest the opening, printed).
- `branch_cut_slices` (stitch) / `cut_slices` (`reconnect_side_branches`): contour each side branch
  is cut at, by `(vessel, branch_id)` (default 0).

### Changed (breaking)
- Side branches are reconnected by imprint: the cut ring is stepped back along the branch
  centerline until it meets the intravascular wall, and each ring point is bridged to its own
  imprint (no twist).
- The stitch and `reconnect_side_branches` need `centerlines` together with `tree`.
  `clearance_mm` is removed; a failed cut leaves the branch loose with a warning naming the key.

### Fixed
- Side branches sharing a stub: one was dropped silently; now all are reconnected, or none.
- Side-branch holes touching another hole, or bridges crossing another branch, are refused with a
  warning instead of corrupting the mesh.
- Radial scaling: a negative adjustment larger than the radius moved vertices through the
  centerline, which scaling back could not undo. Vertices now stop at 10 % of their distance to
  the centerline, and the number stopped is printed.

## [0.12.0] - 2026-11-12

### Added
- Several reference points per geometry: every row of `{phase}_reference_points.csv`
  (`frame, x, y, z[, auto]`, `auto` ignored) is stored on its frame and moves with it.
- Master reference: `PyGeometry.master_reference` (original frame, default the most proximal
  reference) aligns the geometry to others and to the CCTA centerline. Set it per geometry with
  `master_references=[...]` on all `from_file_*` / `from_array_*` functions, or on
  `PyInputData` and the numpy converters. `PyGeometry.reference_frames()` lists all references.
- `PyGeometryPair.overlap()` / `overlapping()` (frames facing each other, matched on the masters)
  and `set_master_references(master_a, master_b, ...)`, which re-runs the alignment between the
  geometries around new masters.
- Structures as point clouds on their frame (`PyFrame.structures`, `PyStructure(kind, points,
  closed)`), read from `{type}_{phase}_contours.csv` (`frame, x, y, z[, contour, closed]`) or
  `numpy_to_inputdata(structures={kind: rows})`. Closed in-wall contours (calcium, lipid,
  macrophage, custom) get a deterministic jittered cloud (4 copies per point, sigma 0.05 mm,
  ±half the frame spacing in z). Open side-branch arcs are turned around their own axis, the
  in-plane line from the lumen centroid to the middle of the arc. Frames dropped by resampling
  hand their structures and references to the frame nearest in z. `to_array(...)["structures"]`
  returns the same rows.
- `structure_to_trimesh(geometry, kind)`: on request, one convex hull per cluster of an in-wall
  cloud.

### Changed (breaking)
- Pairs are no longer trimmed. Summary, OBJ export and wall adjustment use the overlap, code that
  pairs `geom_a.frames[i]` with `geom_b.frames[i]` should use `overlapping()`.
- `PyInputData(lumen, eem, record, reference_points, diastole, label, structures=[],
  master_reference=None)` and `numpy_to_inputdata(..., reference_points, ...)`: `ref_point` is
  now a list of references.
- `numpy_to_geometry(reference_arr=...)` puts each reference on its own frame instead of copying
  one to all frames.

### Removed
- Annotations (`PyAnnotation`, `annotations` everywhere, `{phase}_annotations.csv`), replaced by
  structures.
- The deprecated `calcification` / `sidebranch` arguments, `to_array` keys and `PyFrame.extras`
  keys.

### Fixed
- `rotate_frame_around_point` now rotates the reference point.
- In-pullback alignment used a stale reference index after hole filling, inserted frames copied
  a neighbour's reference.
- Pair resampling corrected the masters' z with wrong indices and the wrong sign, and the
  sample-rate check ignored the sign of the difference.

## [0.11.0] - 2026-11-11

### Added
- Per-frame annotations for everything that is not a pipe: `Frame.annotations` (Rust) /
  `PyFrame.annotations` (Python), a list of `Annotation { kind, role, group, points }`.
  `AnnotationKind` is `Sidebranch`, `Calcification`, `Lipid`, `Macrophage`, `Reference` or
  `Custom(name)`, `AnnotationRole` is `Region`, `Landmark`, `AxisTip`, `DiameterEnd` or `Point`.
  Several annotations of one kind and role per frame are allowed (`group`).
  Annotations follow every rigid transform of their frame (in-pullback alignment, diastole/systole
  alignment, centerline alignment) but are never sorted, smoothed, interpolated, meshed, checked for
  point counts or used for alignment scoring. Frames inserted by hole filling or resampling get none.
- `PyAnnotation(kind, role, group=0, points=[])` with string kind/role names (unknown kinds are
  kept as custom kinds, unknown roles raise `ValueError`), `rotate`, `translate`.
- Optional `{phase}_annotations.csv` next to `{phase}_contours.csv`, columns
  `frame, kind, role, group, x, y, z` (same delimiter, units and frame numbering as the contours,
  optional header). Consecutive rows with the same `(frame, kind, role, group)` form one annotation.
  Annotations whose frame has no lumen are dropped with one warning.
- `numpy_to_inputdata(annotations=...)` and `numpy_to_geometry(annotations=...)`:
  `dict[(kind, role), ndarray]` with rows `[frame_index, group, x, y, z]`.
  `to_array(...)["annotations"]` returns the same layout. `PyInputData.annotations` holds
  `(frame, PyAnnotation)` pairs.

### Changed (breaking)
- `ContourType` / `PyContourType` only hold pipe-like structures: `Lumen`, `Eem`, `Catheter`, `Wall`.
  `Sidebranch` and `Calcification` are removed, they are annotations now.
- OBJ export no longer writes side-branch or calcification meshes (annotations are not pipes).

### Deprecated (removed in the next release)
- `branch_*` / `sidebranch_*` and `calcium_*` / `calcification_*` contour files are still read,
  as `Sidebranch` / `Calcification` `Region` annotations (one per frame, group 0), with a
  deprecation message. Only when the directory has no `{phase}_annotations.csv`, which
  otherwise already holds those regions.
- `numpy_to_inputdata(sidebranch=..., calcification=...)` and `array_to_pyinputdata(...)` with
  those layers map them the same way and raise a `DeprecationWarning`. The same holds for the
  `PyInputData` constructor arguments `calcification` and `sidebranch` and for `PyFrame.extras`
  keys `"Sidebranch"` / `"Calcification"`.
- `to_array(...)["sidebranch"]` and `["calcification"]` are filled from the region annotations of
  those kinds, rows `(frame_index, x, y, z)` as before.

## [0.10.1] - 2026-11-10

### Added
- `scale_region_centerline_morphing(branch_points=...)`: with a vessel's branch labels
  (`results["rca_branches"]` / `results["lca_branches"]`), each labelled vertex is morphed around its
  own branch (`centerline.get_branch(id)`). Without it every vertex follows the nearest point of any
  branch, so vertices near a junction or with edited labels were pushed away from the wrong branch.
  Unlabelled vertices keep the whole centerline.

### Changed
- `scale()` passes the vessel's branch labels to the distal and proximal morphing.

## [0.10.0]

### Changed (breaking)
- The centerline morphing moves points radially, so the diameter changes by twice the given
  value. Renamed to say so: `adjust_diameter_centerline_morphing` → `adjust_radius_centerline_morphing`
  and the keyword `diameter_adjustment_mm` → `radius_adjustment_mm` (also in
  `scale_region_centerline_morphing`).
- `stitch_ccta_to_intravascular(proximal_is_ostium=None)` is the new default: the proximal ring is
  treated as the ostium only when at least a quarter of it runs over `aorta_points` (the proximal
  region was removed up to the aorta). Before, it was always treated as the ostium, which moved a
  ring inside the vessel (only the overlap removed) towards the aorta and broke the proximal stitch.
  Pass `True`/`False` to force it.

### Added
- `sync_tree_to_mesh(tree, old_mesh, new_mesh)`: moves a discretized tree's contours and ostium
  points with the mesh after `scale_region_centerline_morphing`, next to `sync_results_to_mesh`. Without it the tree
  stayed at the unscaled size and side branches were cut and holed at the wrong size.

### Fixed
- Reconnecting several side branches to the intravascular wall (`stitch_ccta_to_intravascular`
  with `tree`). The hole now comes from each branch's most proximal contour, projected towards the
  intravascular axis and wrapped onto the facing wall, capped at half the circumference
  (`max_hole_fraction`) for branches wider than the intravascular vessel. The branch is cut at its
  first contour with the whole removal rim behind it, so its rim is a clean ring. The
  intravascular tube is densified to rings at most 0.25 mm apart before cutting (frames were often
  1 mm or more apart, so a hole covered a single ring and its cleanup could eat the proximal end
  ring, detaching the proximal patch). The hole's rim is laid onto the projected outline in order
  (by its share of the rim's length), so no two rim points land on one spot and leave a sliver
  hole in the bridge. A branch leaving outside the intravascular segment is reported as such.

## [0.9.1] - 2026-11-04

- fix broken `reorder_frames`function. tests only passed because no points in the tests files.

## [0.9.0] - 2026-10-15

Inlets and outlets can be cut flat at any slice of the discretized tree, e.g. for CFD. Almost
everything this needs was already there: the planes come from the discretized tree, the cut
reuses the plane intersection and ring selection of the discretization, and the cap is the fan
fill of `manual_hole_fill`, now in Rust.

### Added
- `cut_at_slice(results, tree, centerline, vessel, slice_idx, branch_id=0, keep="larger")`: cuts
  the mesh with the plane of a tree slice (`"aorta"`, `"rca"` or `"lca"`) and closes the cut with
  a flat fan around the ring's centroid. Only the plane is taken from the tree, so the mesh may be
  scaled, smoothed or remeshed after discretizing. Only the vessel ring around the slice centre
  is cut, ring vertices lie exactly on the plane, and branches beyond the cut go with the dropped
  part. `keep="larger"` keeps the side with the larger surface area, `"proximal"` / `"distal"`
  pick a side along the centerline. The centerline is cut on the same side, its new end point on
  the slice centre. Returns the updated results, the cut centerline and the cap as its own mesh
  for export.
- `PyCenterline.cut_branch(branch_id, position, keep="proximal", tolerance=inf)`: cuts a branch at
  a position, which becomes its new end point. Branches growing out of the dropped part are
  removed, the others keep their id.
- `write_centerline_vtp(centerline, path)`: writes a centerline as an ASCII `.vtp` file that
  `read_centerline_vtp` reads back, e.g. to save a cut centerline.
- `multimodars.multimodars.cut_mesh_at_contour` and `fill_holes_fan`: the Rust functions behind
  `cut_at_slice` and `manual_hole_fill`.

### Changed
- `manual_hole_fill` runs in Rust. Each fan's centre is weighted by edge length instead of the
  plain mean of the loop points, and the fan is wound like the faces around the hole.
- The CCTA Rust code is split by what it does to the mesh: `labeling` (assigns vertices to
  vessels, branches and the pullback segment, no change to the mesh), `morphing` (changes its
  shape: scaling, winding, hole filling) and `discretizing` (builds the vessel tree, the skeleton
  with reference points and cutting planes). The bindings follow the same split, replacing
  `ccta_py.rs`.
- `multimodars.multimodars.remove_occluded_points(vertices, faces, points, centerline_coronary,
  centerline_aorta, range_mm)` returns `(kept, removed)` and replaces `find_faces_near_points`
  plus `remove_occluded_points_ray_triangle`, which are removed. `label_geometry` calls it
  directly; the Python helpers `_apply_occlusion_removal` and `_keep_largest_connected_component`
  are gone.
- Renamed `find_centerline_bounded_points_simple` to `find_centerline_bounded_points` and
  `adjust_diameter_centerline_morphing_simple` to `adjust_diameter_centerline_morphing`.

### Removed
- `smooth_mesh_labels`, which nothing used.

## [0.8.0] - 2026-10-12

Branch ids are now the single source of truth: the branch labels from `label_branches` decide
which branch a vertex belongs to, and every later step refers to branches by these ids.

### Added
- `remove_branch(results, centerline, branch_id, fill_hole=True)`: cuts a labelled side branch,
  and every branch growing out of it, off the mesh and the centerline, and closes the ostium with
  a patch following the parent vessel's wall. The vessel (RCA/LCA) is found from the centerline.
  Returns the updated results and centerline.
- `PyCenterline.branch_ids()`, `branch_parents()` and `remove_branches(branch_ids)`.
- `PyDiscretizedBranch`: contours, parent, ostium triplet and bifurcation triplets (by child id)
  of one discretized branch.
- `"off_path_points"` from `label_anomalous_region`, and `off_path_points` flag in
  `plot_results_key`.
- `fill_ring_on_vessel_wall`: closes a single boundary ring with a patch on a vessel wall.
- `stitch_ccta_to_intravascular(..., tree=None)` / `stitch(..., tree=None)`: with the
  discretized tree, side branches leaving the removed segment are reconnected
  (`reconnect_side_branches`): each is cut at its first tree contour outside the intravascular
  lumen, that contour is projected along the branch axis onto the intravascular wall, the wall
  inside the footprint is removed, and the two rims are joined by a straight strip.
- `examples/synthetic_ivus.py` (`write_synthetic_pullback`): a synthetic pullback cut from the
  CCTA, its reference frame mid-pullback at a bifurcation. `SYNTHETIC_PULLBACK = True` in
  `examples/fullworkflow.py` aligns it with that bifurcation's triplet. That gives a pullback
  with a side branch leaving the anomalous segment, for debugging.
- `remove_labeled_points_from_mesh` (and so `stitch`) warns when off-path vertices border the
  removed region, and keeps their rims out of the `target_boundaries` rings.

### Changed
- **Breaking:** `label_branches(centerline, results, vessel=None, bounding_sphere_radius_mm=3.0)`
  writes `results["rca_branches"]` / `results["lca_branches"]`: a dict from every branch id of the
  centerline to its vertices, partitioning `rca_points` / `lca_points`. A vertex several branches
  claim goes to the one nearest the main vessel in the tree, then to the nearest. Unclaimed
  vertices go to the nearest branch. Replaces `rca_points_main`, `rca_points_side` and
  `rca_points_side_{k}`. `results_key` and the merged-main `branch_id=[0, 1]` are gone. The
  vessel is detected from the centerline when not given.
- **Breaking:** `label_anomalous_region(centerline, frames, results, branch_id=0)` splits only
  the pullback path of `branch_id` (the branch and its parents up to each junction) into
  proximal / anomalous / distal, using the branch labels. Every other vertex of the vessel goes to
  `"off_path_points"` instead of proximal or distal, so stitching and scaling leave other
  branches alone. `results_key` is gone, and the pullback branch is given, not guessed from the
  frames. `find_points_by_cl_region(centerline, branch_id, frames, branch_points)` returns
  `(proximal, distal, anomalous, off_path)`.
- **Breaking:** `PyDiscretizedVesselTree` holds `rca` / `lca`: dicts from branch id (0 = main
  vessel) to `PyDiscretizedBranch`, replacing `discretized_rca_main`, `rca_branches`,
  `rca_references`, `rca_branch_references` and the LCA equivalents. `tree.rca[0].ostium` replaces
  `tree.rca_references[0]`, `tree.lca[1].ostium` replaces `tree.lca_branch_references[0][0]`.
  Branch parents come from the centerline instead of the nearest contour.
  `discretize_vessel_tree` takes the branch dicts and drops `branch_id_rca` / `branch_id_lca`.
- `ccta.label` labels the branches and takes `branch_id` for the pullback branch.
- Branch ids are stable: a removed branch keeps its slot in `branch_start_indices` as an empty
  range, so the other branches are not renumbered. `remove_branch_overlap` now empties a fully
  overlapping branch instead of dropping it. `split_branch` / `merge_branches` still reassign
  ids, so use them before labelling.
- `remove_labeled_points_from_mesh`, `keep_labeled_points_from_mesh` and
  `sync_results_to_mesh` update every vertex list in the results, including each branch of
  `rca_branches` / `lca_branches`, not only a fixed set of keys.

### Fixed
- The reference triplet order in the type stubs and `plot_vessel_tree`: triplets are
  `(main_ref, clock_ref, counter_clock_ref)`, as the bindings return them.

## [0.7.8] - 2026-10-08

### Added
- `PyCenterline.get_branch(branch_id, with_parents=False)`: with `with_parents=True` the branch
  is extended proximally through its parent branches to the start of branch 0, so pullbacks
  aligned on a side branch can run past its ostium into the parent vessel.

### Changed
- `label_anomalous_region` / `find_points_by_cl_region` measure along the pullback path, from
  the ostium through the parent branches to the tip of the branch the frames lie on. Only that
  path is split into proximal / anomalous / distal; every other branch is proximal or distal as
  a whole, by whether it leaves the path before or after the middle of the anomalous segment.
  For a side-branch pullback the main vessel is now proximal (was distal), so removing
  `proximal_points` removes it too.

### Fixed
- Side-branch pullback: the pullback branch past the frames was moved to `aorta_points` as an
  island, because the distal region also held the parent vessel.
- Alignment refinement warns and keeps the initial rotation and centerline index when no
  candidate in the search window fits all frames on the centerline.

## [0.7.7] - 2026-10-07

### Changed
- **Breaking:** `discretize_vessel` cuts the surface mesh with planes perpendicular to the
  centerline instead of projecting nearby vertices and fitting a spline, so irregular lumens
  (e.g. calcified, crescent-shaped) keep their shape. New signature:
  `discretize_vessel(centerline, vertices, faces, branch_id=0, step_size=0.5, n_points=200, region_points=None)`.
- **Breaking:** the low-level `discretize_vessel_tree` binding takes `mesh_vertices, mesh_faces`
  after the centerlines. `mm.discretize_vessel_tree(..., results_dict, ...)` is unchanged.

### Added
- `rca_branch_references` / `lca_branch_references` on the discretized tree: per side branch, a
  triplet at its own ostium and one per branch leaving it, so pullbacks can be aligned to side
  branches.

### Removed
- **Breaking:** `b_spline`, `bspline_smoothing`, `bspline_degree` from `discretize_vessel_tree`.
  Mesh-cut contours need no smoothing.

### Fixed
- The end of each branch is now sliced. The last partial step was dropped before.
- Invalid input to `discretize_vessel` (non-positive `step_size`, `n_points` < 3, unknown
  `branch_id`, `region_points` not on the mesh) raises `ValueError` instead of returning no
  contours. In `discretize_vessel_tree` this applies to the aorta and main vessels, a failing
  side branch is skipped with a warning.
- Ostium `main_ref` faces the aorta instead of following the contour's minor axis, which rotated
  the triplet on round ostia.
- Bifurcation references of branches leaving a side branch were placed on the main vessel.
- Side branches growing out of another side branch no longer duplicate its first slices
  (vertices labelled for both go to the nearest branch).

## [0.7.6] - 2026-10-06

### Added
- `label_anomalous_region` / `find_points_by_cl_region` work for pullbacks on any branch of the
  centerline, not only branch 0. The pullback branch is the one most frames lie on; branches
  leaving it are placed where they join it, and its parent vessel and sibling branches are
  distal (kept). Pass the whole vessel centerline: `label_anomalous_region` warns when it gets a
  single-branch centerline while `results` holds side branches for `results_key`, e.g. the
  `get_branch(...)` used for the alignment.

### Fixed
- `find_points_by_cl_region` / `label_anomalous_region`: the anomalous region now covers the whole
  segment spanned by the aligned frames. Points are placed by their position along the branch
  the frames lie on; side-branch points by where their branch joins it. Before, frames matched the
  centerline only within the mean vertical frame step (too small unless the vessel runs along z).
  Side-branch points could also land in the segment through colliding per-branch `frame_index`
  values, and proximal vs distal was an axis-aligned coordinate test. Together this broke the
  region into pieces that were then dropped to aorta as islands.
- `find_points_by_cl_region` raises `ValueError` for empty frames or centerline instead of panicking.
- `label_anomalous_region` no longer adds `rca_removed_points` / `lca_removed_points` to
  `aorta_points`; the five label classes stay disjoint, as `label_geometry` returns them. Results
  that combine `aorta_points` with the removed points no longer count those vertices twice.
  `find_aortic_wall_scaling` run after `label_anomalous_region` now uses the same
  `aorta_points` as when run directly after `label_geometry`.

## [0.7.5] - 2026-10-05

### Added
- `align_combined` warns when the refined ostium lands on the edge of the `index_range` window.

### Changed
- `align_combined`: `index_range` and the "Moving ostium" log count points of the centerline you
  pass in, not of its frame-spaced resampling. With a dense centerline the default `2` now
  searches a narrower window; raise it to keep the old reach. The log is positive for a distal move.
- `align_combined`: the refinement minimises the mean nearest-point distance to the point cloud
  instead of the Hausdorff distance, which a single unreachable point could dominate.

### Fixed
- `align_combined`: the ostium can land on any input centerline point, not only on whole frame
  spacings.
- `align_combined`: rotations are scored on the unplaced frames, so the scored pose is the one
  that gets placed. Expect different refined angles.

### Documentation
- `angle_range_deg` is a ± range, not the total range.
- `examples/fullworkflow.py` and the CCTA tutorial no longer resample centerlines after
  `align_combined`.

### Internal
- `preprocess_centerline` split into `prepare_dense_centerline` and `resample_anchored_at`.
- `refine_alignment_hausdorff` renamed `refine_alignment_nn_distance`; `mean_nn_distance_3d_grid`
  replaces `hausdorff_sq_3d_grid`.

## [0.7.4] - 2026-10-02

### Fixed
- Alignment: the reference point is found on the full-resolution centerline and the resampling
  is anchored on it, instead of snapping to the nearest frame-spaced sample (up to half a spacing).
- Alignment: the reference frame, not frame 0, is placed on the reference point, matching the
  rotation search. Frames off either end of the centerline no longer shift the rest.
- `find_ref_frame_idx` returns the frame's position instead of its `id`.
- Alignment: centerlines given in ascending z kept backwards tangents after being reversed, so
  frames were rotated to face against the centerline.
- Alignment: the resampled centerline no longer drops up to one spacing at its distal end.
- `Centerline.resample` no longer adds a near-duplicate point before the end through float drift.

### Internal
- Alignment preprocessing uses `Centerline::resample_anchored` instead of its own copy. Shared
  `cumulative_arc_length` / `mean_spacing` helpers replace the hand-written versions.

## [0.7.3] - 2026-09-28
Smoother anomalous ostium. The two halves of the ostial ring now meet in smooth arcs instead of
sharp kinks, the ring's correction is faded into the aortic mesh all the way round, and the fillet
only rounds the aorta-facing half - towards the aorta rather than back into the vessel. On
`examples/data` the raw stitched mesh goes from 220 to 81 self-intersecting faces at the ostium
(235 to 47 after `fix_and_remesh_stitched_mesh`). Still to do: most of the rest sit at one tip of
the slit-like ostium, where the aortic wall touches the first millimetres of the intravascular tube.

### Added
- `stitch_ccta_to_intravascular` gained `seam_points_a` / `seam_points_b` (default 2 / 4). At both
  seams where the ostium's aorta-facing Half A meets its coronary-facing Half B, that many Half A /
  Half B points are replaced by a smooth arc that follows each half's own direction. Everything
  outside those ranges stays exactly in place, so Half A's mid-section keeps its wall-thickness
  offset from the intravascular ostium. The counts are points on the CCTA ring as cut from the
  mesh, before it is densified; more than a half can give are reduced with a warning. Only used
  with `prox_start_mode="highest_z"` and `proximal_is_ostium=True`.

### Changed
- `fillet_bulge` now only rounds the ostium's Half A, fading out along the seam arcs; Half B and
  the distal seam stay direct strips (0.7.2 rounded every strut of both seams). It needs
  `prox_start_mode="highest_z"` with `proximal_is_ostium=True`, otherwise a warning is printed and
  the direct strip is used.
- The two-half ostium's IV-plane clamp now runs before the seam arcs are built, so it cannot
  flatten them back into a kink. What triggers it (ring and IV plane at least 45° apart) is
  unchanged.

### Fixed
- The fillet's arcs bulged away from the combined centroid of both rings, which on an anomalous
  ostium sent many of them back into the vessel (47 of 100 on `examples/data`). They now bulge
  away from the intravascular geometry, along the ostial frame's outward normal.
- Only Half A's displacement was faded into the surrounding aortic mesh, so the faces behind
  Half B's moved rim folded through the intravascular tube. The whole ring's displacement is now
  faded in.
- A zero-length strut no longer misaligns the fillet's intermediate rings.
- `stitch` (the one-call wrapper) failed with its default regions: it removed them with
  `target_boundaries=1`, merging the two rims into one ring, which stitching then rejected. It now
  keeps both rims.
- `read_mesh` no longer falls back to face-cleanup methods that trimesh 4 removed; they could only
  hide an error.

### Internal
- `_redistribute_ring_evenly`'s arc-length sampling moved into `_even_arclength_samples`, so
  per-point values (the Half A weights) resample with the points.
- `_condition_ostium_ring_two_half` and `_prepare_prox_dist_boundary_pts` also return the Half A
  weights; `_carry_ring_weights` keeps them with their points through densification, start-point
  rotation and winding fixes.
- `_bulge_arc_points` is replaced by the vectorised `_fillet_arc_layers`.
  `_taper_ring_displacement` lost `protected_pts` / `seam_damping`, which fading the whole ring
  no longer needs.

## [0.7.2] - 2026-09-19
More anatomical approach in creating the anomalous ostium. Takes the wall measurement to create
and offset. This ensures that the ostium is represented like the ostium from the intravascular
images, and works more reliably now. One thing to do: Now ends as a sharp edge, here should form
kind of a dome on top of this plane.

### Fixed
- Anomalous/intramural ostia could develop a severe concave "half island" fold in the stitched
  proximal boundary ring, since a single flatten/smooth/clamp treatment assumes the ring is
  planar, which is not true when one half sits flush against the aortic wall. `_condition_ostium_ring_two_half`
  now conditions each half separately: the aorta-facing half is replaced by the ostium's own IV
  frame contour scaled up by its `aortic_thickness`, the coronary-facing half only gets a light
  denoising spline, and the jump into the surrounding mesh is faded over a few layers
  (`_taper_ring_displacement`) instead of left as an abrupt fold. Only active for
  `prox_start_mode="highest_z"`.
- The two halves didn't share a spacing scale (one resampled, one spline-fit only), leaving uneven
  point spacing across the seam; the combined ring is now redistributed evenly by arc length.

### Added
- `stitch_ccta_to_intravascular` gained `fillet_bulge`/`fillet_layers`: purely cosmetic, replaces
  the sharp direct strut between each CCTA boundary point and its IV point with a small rounded
  arc, without moving either endpoint.

### Internal
- `ccta/stitching.py`, `ccta/boundary.py`, `ccta/labeling.py`, `ccta/fixing_functions.py` split
  into `stitching/` and `labeling/` packages (core logic separated from helpers). `export_section_stl`
  moved to `multimodars/io/write_geometries.py`. No behaviour change beyond the fixes above.

## [0.7.1] - 2026-09-09

### Changed
- **`align_combined` results will move**: `refine_alignment_hausdorff` now measures in 3D instead of
  dropping z, so the centerline-index search finally has longitudinal signal. On `examples/data`
  (RCA) the refined result moves from 1.00°/index 35 to -3.00°/index 32 - and since that run hit the
  boundary of `index_range`, the default of 2 may now be too tight.
- `refine_alignment_hausdorff` is much faster, increasingly so with cloud size: ~1.45x on the RCA
  example (1.98 s → 1.37 s), ~78x on a 180-frame geometry against a 90k-point cloud (391 s → 5.0 s).
  Nearest-neighbour lookups now use a bucket grid (O(n·m) → ~O(n + m)), candidates are abandoned once
  they can no longer beat the best score, angle-invariant work is hoisted out of the angle loop, and
  points are packed into bare coordinates. None of this alters the score.

### Fixed
- The angle sweep accumulated rounding error through repeated `angle += angle_step`, so the endpoint
  was included or excluded unpredictably. Angles now derive from an integer index.
- `refine_alignment_hausdorff` panicked on a geometry with no frames or no lumen points; it now
  returns the initial rotation and index unchanged.

## [0.7.0] - 2026-08-13

### Added
- New `ccta/boundary.py` owning open-boundary ring extraction, shared by the trimming and debug-plot
  paths: `open_boundary_edges`, `order_boundary_rings` (read-only) and `clean_open_boundary`.
- `remove_labeled_points_from_mesh`/`keep_labeled_points_from_mesh` take `target_boundaries`
  (default 1) and now also store the boundary per ring as `boundary_points_1`, `boundary_points_2`,
  … in walk order. Removing a mid-vessel segment leaves two rings, so stitching needs
  `target_boundaries=2`.
- `stitch_ccta_to_intravascular` takes `boundary_point_ratio` (default 1.0): the boundary ring is
  densified to `round(ratio * n_points_iv_cont)` points, so 1.0 gives a 1:1 quad strip.
- `plot_boundary_edges` debug scene, drawing each ring's edges coloured red→blue by walk order.

### Changed
- Ring connectivity now comes from open boundary edges instead of full vertex adjacency, so an
  interior chord can't invent a junction or fragment a ring; rims are selected as whole connected
  components, so a hole merging with a pre-existing opening stays intact.
- Rim vertices that can't form a clean ring (stragglers, hairs, pinch junctions, spikes) are now
  deleted from the mesh, not just skipped in the ring list.
- `stitch_ccta_to_intravascular` assigns whole rings to the two intravascular ends by closest
  centroid pairing, instead of splitting a flat point list per point - which could tear one ring
  across both seams. Fewer than two rings raises `ValueError` instead of `ZeroDivisionError`.
- Both rings are now conditioned identically (projected, smoothed, respaced, densified); previously
  only the proximal ostium ring was, so expect a visible change at the distal seam.
- Anomalous ostia gain a whole-plane correction: when the boundary plane cuts the intravascular
  ostial frame, the plane is slid toward the aorta until it clears by `clamp_overshoot` mm.
- `order_points_list` no longer called during stitching - rings now arrive ordered.

### Fixed
- `_stitch_boundary_ring` emitted `n_iv` triangles where a closed annulus needs `n_boundary + n_iv`,
  leaving one hole per boundary segment at every ratio - the surface only closed because
  `fill_holes` ran afterwards. Replaced by `_stitch_rings`.
- The ostium plane was slid along the vessel axis as a proxy for "toward the aorta", but an
  intramural coronary runs inside the aortic wall, so the lumen lies roughly perpendicular to that
  axis and the ring could be pushed the wrong way. Direction now taken from `aorta_points`.
- Laplacian smoothing shrank boundary rings, worst on coarse ones (~16% calibre at 17 points),
  leaving a pinched distal rim. Smoothing now restores the ring's original calibre.
- Points inserted along a boundary edge left T-junctions; the adjacent face is now retriangulated
  onto its opposite vertex.
- `docs/api/adjust_ccta.rst` referenced the removed `ccta.manipulating` module, so the scaling
  functions were silently missing from the API reference.

## [0.6.1] - 2026-08-11

### Fix
- `remove_branch_overlap` only considered the main branch and didn't clean up the side branches.

## [0.6.0] - 2026-08-07

### Changed
- `Centerline`/`PyCenterline` API reorganised around a load → prepare → branch → order → smooth
  pipeline:
  - `cleanup_vtp_data` removed, replaced by `remove_branch_overlap()` and `trim_start(mm)`.
  - `smooth(sigma)` is now an inherent method (was the Rust-only `utils::smooth_centerline`).
  - New `resample(spacing_mm)` resamples every branch to even arc-length spacing.
  - New `orient_by_max_z()` / `orient_to_reference(reference)` replace the old ad-hoc z-based
    reversal heuristics (`label_coronary.rs`, `centerline_align/preprocessing.rs`,
    `Centerline::check_centerline`) and now also reorder every side branch, not just branch 0 -
    making `check_centerline` fully redundant, so it is removed; call `orient_by_max_z()` instead.
  - New Python helpers `load_centerline(source, name)` and `prepare_centerline(centerline,
    ref_centerline=None, ...)` replace `read_centerline_vtp(...).cleanup_vtp_data(smooth=True)`.
    `ref_centerline` doubles as the "is this a coronary?" signal, driving both which orientation
    method runs and whether branch detection runs.
- `discretize_vessel`/`discretize_vessel_tree` no longer smooth centerlines internally; prepare
  centerlines beforehand via `prepare_centerline` or `.smooth()`.
- `label_geometry` now takes prepared `PyCenterline` objects (`centerline_aorta`,
  `centerline_rca`, `centerline_lca`) instead of path/array unions, and no longer loads or
  orients centerlines internally.

## [0.5.8] - 2026-08-06

### Fixed
- `final_reclassification`'s Logic B judged each removed vertex only by its own immediate
  neighbours, so a contiguous falsely-removed patch - mostly bordered by other removed points, not
  real RCA/LCA - could never clear the 70% restore threshold. Now evaluated per connected
  component against its true external boundary.
- `results["rca_points"]` was built from the uncleaned `final_rca_points_found` instead of
  `clean_outlier_points`'s cleaned output (LCA was already correct) - RCA never got the spatial
  cleanup pass at all.
- That fix exposed a latent issue in `clean_outlier_points`: its purely Euclidean check (no mesh
  topology) can carve an "island" of aorta out of the middle of the RCA patch near an acute
  takeoff. Logic A now runs per connected component in both directions (aorta ↔ RCA/LCA), always
  excluding each label's single largest component (the legitimate main body) from reclassification.

### Internal
- New shared `connected_components`/`component_boundary` helpers and `reclassify_minority_components`
  in `label_coronary.rs`, plus a `keep_largest_connected_component` Rust binding now backing
  `_keep_largest_connected_component` (`labeling.py`).
- New/updated Rust and Python tests covering both fixes.

## [0.5.7] - 2026-08-05

### Changed
- `label`/`label_geometry` split `n_points_intramural` into separate `n_points_takeoff_rca` and `n_points_takeoff_lca` parameters, so the occlusion-removal range can be tuned independently per vessel.
- Renamed `anomalous_rca`/`anomalous_lca` to `acute_takeoff_rca`/`acute_takeoff_lca` (and `n_points_intramural_rca`/`n_points_intramural_lca` to `n_points_takeoff_rca`/`n_points_takeoff_lca`) — the occlusion-removal step also applies to normal coronaries with an acute-angle ostium, not only anomalous/intramural courses, so "anomalous" no longer described the parameter accurately.

### Fixed
- `_stitch_boundary_ring` could reference an out-of-range IV vertex index (`mid == n_iv`) when
  there are more CCTA boundary vertices than IV lumen points; the bridging-triangle index is
  now wrapped with `mid % n_iv`.

## [0.5.6] - 2026-08-03

### Changed
- type stubs were not up to date resulting in `align_manual`still giving the impression to work
 with radians instead of degree

## [0.5.5] - 2026-08-03

### Fixed
- `align_manual` no explicitly states `rotation_angle_deg` instead of `rotation_angle`

### Changed
- `align_manual`, `align_combined` and `align_three_points` all return their rotation angle now.

## [0.5.4] - 2026-08-03 Hotfix
Hotfix of `discretize_vessel_tree()` function, did not include the `removed_rca_points` resulting in weird geometries.

## [0.5.3] - 2026-07-31

Original investigated the possibility to use the radius of the `.vtp` file to run the 
rolling sphere algorithm. However, it was apparent that the radii are not precise, which
led to holes in the labelling process. Therefor aborted and decided to just use two fixed
sphere radii for LCA and RCA.

### Changed
- `find_centerline_bounded_points` now fails on empty centerlines
- `label_geometry` now takes a seperate RCA and LCA radius as input.

### Fixed
- the pre-commit hook now references the version in the current .venv, otherwise resulted in 
sporadic errors.

## [0.5.2] - 2026-07-09

### Fixed
- `label_anomalous_region` could leave a handful of mesh vertices mislabeled into
  `proximal_points` / `distal_points` / `anomalous_points` despite not being mesh-connected to
  that region's main cluster ("islands"), since `find_points_by_cl_region` classifies points
  using coordinate-only heuristics with no notion of mesh topology. Each island then made
  `remove_labeled_points_from_mesh` carve out an extra small hole, corrupting
  `stitch_ccta_to_intravascular`'s boundary-ring ordering. Added
  `_keep_largest_connected_component` (`labeling.py`): builds the mesh's adjacency graph and
  keeps only the largest connected component per region, reassigning dropped points to
  `aorta_points` (removing them from `results[results_key]` too, so they aren't stranded
  outside every scaling step). Verified on the reference dataset: 7 dropped points
  (`anomalous_points` 421 → 414) eliminated 27 extra boundary vertices (82 → 55), cut the
  post-stitch max edge length from 6.65mm to 4.69mm, and are now correctly counted in
  `aorta_points` instead of stranded in `rca_points`.
- `read_centerline_vtp` elected branch 0 ("main vessel") by raw point count instead of arc
  length, so a non-uniformly-sampled VTP export could mislabel a shorter side branch as main.
  Since `cleanup_vtp_data`'s overlap trimming only ever trims other branches against
  `branches[0]`, a wrong election truncated the true main vessel's proximal segment while
  leaving the wrong branch untouched — causing reference points to only make sense near the
  first side branch and visibly uneven/duplicated centerline spacing. Now sorts by summed 3D
  arc length; applied the same fix to `calculate_branches`'s tree-diameter BFS (CSV path).

### Performance
- `label_geometry` and `stitch_ccta_to_intravascular` sped up substantially: several O(N×M)
  brute-force point/face searches were replaced with R-tree-based lookups (new `rstar`
  dependency), and multiple pure-Python per-vertex/per-face loops (nearest-face lookup,
  aortic-point set difference, adjacency-based label reclassification, mesh face-winding
  correction) were moved into new Rust bindings. Full example pipeline
  (`examples/fullworkflow.py`) dropped from ~190s to ~24s on the reference dataset (release
  build). No behaviour change - outputs verified identical, including byte-for-bit parity
  against `trimesh`'s own `fix_winding` on the winding-correction port.

### Internal
- `find_centerline_bounded_points_simple` (`label_coronary::find_centerline_bounded_points`)
  now queries an `rstar::RTree` over the centerline points instead of a nested loop.
- `clean_outlier_points` (`scale_coronary::clean_up_non_section_points`) now uses R-trees
  instead of two nested linear scans.
- `remove_occluded_points_ray_triangle`'s point-vs-excluded-face distance pass now queries an
  R-tree over the excluded faces' vertices instead of scanning every excluded face per point.
- Added Rust bindings `find_faces_near_points`, `find_aortic_points`, and
  `final_reclassification`, replacing the pure-Python `_find_faces_for_points`,
  `_prepare_faces_for_rust`, `_find_aortic_points`, and `_final_reclassification` helpers
  (removed from `labeling.py`).
- Added `fix_mesh_winding`: a Rust port of `trimesh.repair.fix_winding`'s BFS-based
  face-winding-consistency algorithm, used via a new `_fast_fix_normals()` helper in
  `manipulating.py` as a drop-in replacement for `trimesh.Trimesh.fix_normals()` on large
  stitched meshes.
- Type stubs (`multimodars.pyi`) updated for all new Rust bindings.
- `DiscretizedVesselTree::from_results_dict` (`vessel_tree.rs`) now discretizes RCA/LCA side
  branches via `par_iter()` instead of a sequential loop; each branch's `discretize_vessel_rs`
  call is independent.
- `check_centerline` (`label_coronary.rs`) now takes `&Centerline` instead of an owned
  `Centerline`, removing an unnecessary clone at each of its two call sites in
  `remove_occluded_points_ray_triangle_rust`.

## [0.5.1] - 2026-07-09

### Changed
- Refactored `label_coronary` to use nalgebra
- `remove_occluded_points_ray_triangle` now has a defined step size
  with which points are iterated through

## [0.5.0] - 2026-07-07

### Added
**VTP centerline reader**

- `read_centerline_vtp(path)`: parses ASCII-format VTK PolyData (`.vtp`) files
  exported by VMTK and returns a `PyCenterline`.  Branch detection
  is performed automatically; branch 0 is always the longest.  Available at the
  top-level `multimodars` namespace.

**`PyCenterline.cleanup_vtp_data(rm_start_mm, smooth, smooth_sigma)`**

- Removes the run-alongside-main-branch prefix that VTP files attach to every
  side branch, keeping only the true bifurcation junction and the diverged
  portion.  Branches that overlap branch 0 entirely are dropped.
- `rm_start_mm` (default `5.0`): arc-length in mm to additionally trim from the
  start of branch 0 (the aortic inlet region).
- `smooth` / `smooth_sigma`: optional post-trim per-branch Gaussian smoothing via
  a symmetric truncated kernel; half-width `smooth_sigma` is in number of points.

**`CenterlinePoint.radius`**

- New `radius: f64` field on `CenterlinePoint` / `PyCenterlinePoint`, populated
  from the `MaximumInscribedSphereRadius` PointData array in VTP files.

**`prepare_centerlines` - VTP fast path**

- New `vtp_data: bool = False` parameter.  When `True`, `calculate_branches` is
  skipped (branch indices are already set from the VTP file) and only
  `check_centerline` runs to normalise ordering.

### Changed
- `CenterlinePoint.normal` **renamed** to `CenterlinePoint.tangent` (and
  `PyCenterlinePoint.tangent` / `.pyi` stub updated accordingly).  Any code
  accessing `.normal` on a centerline point must be updated.

### Fixed
- `refine_alignment_hausdorff`: when `index_search_range == 0` the function now
  runs a single angle-search pass at the fixed reference index instead of
  iterating over an empty delta range.  A latent negative-underflow bug (casting
  a negative `isize` delta to `usize`) was also fixed with a signed-before-cast
  guard.

### Internal
- Moved `InputData` helper struct to the `intravascular::io` module.
- Removed an unused `geometry` submodule.

## [0.4.3] - 2026-06-04
Small refactor based on cargo modules analysis (https://github.com/regexident/cargo-modules)

### Changed
- Moved downsample points to top layer module `types`
- Renamed duplicate functions and names

## [0.4.2] - 2026-06-04
Large internal refactor to improve readability and decouple modules. No behaviour change.

### Changed
- All native types and Python bindings extracted from scattered files into a unified `src/types/native/` and
  `src/types/binding/` module. 
- Several large files split into focused submodules (`binding/classes.rs` removed, `io/geometry.rs`, `centerline_align.rs`, `to_object.rs` split).
- `Point3D` trait added and shared across `ContourPoint`, `CenterlinePoint`, and `(f64, f64, f64)`, simplified some functions with this. 

## [0.4.1] - 2026-06-02

### Changed
- Rust `use` declarations now follow the idiomatic convention of importing the parent module for
  functions (e.g. `use crate::ccta::discretizing;` -> `discretizing::discretize_vessel_rs(...)`)
  and importing types/structs/enums directly.  No behaviour change; purely internal style cleanup
  across 14 source files.

## [0.4.0] - 2026-05-25

### Added
**Vessel-tree discretization pipeline**

- `prepare_centerlines(rca_cl, lca_cl, results_dict, branch_sigma, control_plot)`: one-call
  wrapper that runs `calculate_branches`, `check_centerline`, and `label_branches` on both
  coronary centerlines.  Returns updated centerlines and a `results` dict extended with
  `rca_points_main`, `rca_points_side_N`, `lca_points_main`, `lca_points_side_N` keys.
- `discretize_vessel_tree(ao_cl, rca_cl, lca_cl, results_dict, ...)`: slices each vessel along
  its centerline at fixed arc-length intervals (`step_size`) and samples `n_points` evenly-spaced
  points from each cross-sectional contour.  Returns a `PyDiscretizedVesselTree` whose
  `rca_references` / `lca_references` attributes hold orientation reference triplets at the
  ostium and every side-branch bifurcation.
- `b_spline` / `bspline_smoothing` / `bspline_degree` parameters in `discretize_vessel_tree`:
  when `b_spline=True`, each discretized contour is replaced with a closed periodic B-spline fit
  (via `scipy.interpolate.splprep`) before reference points are computed.  Smoothing strength is
  controlled by `bspline_smoothing` (0 = exact interpolation; ≈ n_points = gentle;
  ≈ 5 x n_points = strong).
- `find_sharp_angles(cl, branch_id, cos_threshold, control_plot)`: Python wrapper around the
  Rust-bound `PyCenterline.find_sharp_angles` that prints a summary and, when `control_plot=True`,
  opens a trimesh scene highlighting each flagged position in a distinct colour.

**Debug visualisations (trimesh-based)**

All debug plots now use `trimesh.Scene().show()` (native OpenGL) instead of Plotly, matching
the style of `label_geometry`'s control plot and working correctly in all environments
(VS Code, terminal, Jupyter).

- `plot_vessel_tree(tree, pts_per_contour)`: renders discretized contour rings, yellow centroid
  traces, and the full orientation reference triplet for RCA and LCA.  Color coding: silver =
  aorta; steel-blue = RCA main; coral = LCA main; shades of blue/orange = side branches;
  red/orange/magenta = main/CCW/CW reference points.
- `plot_centerline_branches(rca_cl, lca_cl, results_dict)`: shows each centerline branch in a
  distinct colour; optionally overlays the labeled surface-mesh points semi-transparently.
- `plot_centerline_edges(cl, cos_threshold)`: shows all branches with red dots at positions
  flagged by `find_sharp_angles` - useful for deciding where to call `split_branch`.
- `plot_sharp_angles(cl, branch_id, sharp_positions, context_pts)`: shows the full centerline
  dimmed in gray with each flagged position and its neighbours highlighted in a distinct colour.
- `plot_results_key`, `compare_centerline_scaling`: migrated from Plotly to trimesh.

### Changed
**Alignment reference point naming** (`align_three_point`, `align_combined`, `align_manual`)

The three landmark parameters have been renamed for anatomical clarity:

| Old name | New name |
|---|---|
| `aortic_ref_pt` | `main_ref_pt` |
| `upper_ref_pt` | `counterclockwise_ref_pt` |
| `lower_ref_pt` | `clockwise_ref_pt` |

The new names reflect the geometric meaning of each landmark (view from proximal to distal:
the CCW reference lies counter-clockwise of the vessel centre, the CW reference lies clockwise).
Updated across: Rust binding (`src/intravascular/binding/align.rs`), alignment algorithms
(`centerline_align/`), Python wrappers (`_processing.py`), type stubs (`multimodars.pyi`),
documentation (`tutorial_intravascular.rst`), and the CCTA notebook.

- `PyDiscretizedVesselTree.rca_references` / `lca_references` now store triplets as
  `(main_ref, counterclockwise_ref, clockwise_ref)` matching the new parameter order.
- `PyCenterline` struct gains a new read-only field `branch_start_indices : list[int]`
  (index into `points` where each branch begins; `branch_start_indices[0]` is always 0).
  The constructor signature is unchanged - `PyCenterline(points=[...])` populates the field
  automatically.  **Note:** objects pickled with 0.3.x cannot be unpickled under 0.4.x.
- CCTA tutorial (`docs/tutorial_ccta.rst`) updated with new section 2 covering
  `prepare_centerlines`, sharp-angle inspection/correction, and `discretize_vessel_tree`.
- CCTA notebook (`docs/notebooks/ccta_notebook.ipynb`) updated: section 2 added, section 3
  uses `tree.rca_references[0]` and `rca_cl.get_branch(0)` for alignment.

## [0.3.5] - 2026-05-15

### Added
- `clamp_overshoot` parameter in `stitch_ccta_to_intravascular` (default 0.5 mm): for anomalous
  ostia where the boundary-ring plane and the IV plane diverge by ≥ 45°, every proximal boundary
  point is projected onto the IV plane and then pushed at least `clamp_overshoot` mm away from it,
  creating an inward step that softens the stitching angle.
- `_enforce_layer_gap_from_plane`: the two mesh rings adjacent to the clamped boundary are
  pushed radially outward within the IV plane (ring 1: 0.1 mm, ring 2: 0.2 mm) to eliminate
  ridges at the clamping zone.
- Tests for `_clamp_to_plane`, `_enforce_layer_gap_from_plane`, and `_prepare_prox_dist_boundary_pts`
  with idealized geometries (`test_ccta.py`, 17 tests).

### Performance
- Ray-intersection labeling step parallelized via `par_iter()`, reducing wall time on large meshes.

## [0.3.4] - 2026-05-13

### Changed
- `align_three_point`, `align_manual` and `align_combined` are now all generic, taking either `PyGeometryPair` or `PyGeometry` as input
- Test file added `test_intravascular.py` to demonstrate that same results with both

## [0.3.3] - 2026-05-06 Release JOSS paper

### Added
- `CITATION.cff` with full author list, ORCIDs, and preferred citation for JOSS/Zenodo archival.
- Zenodo DOI badge added to README.
- Created a release coupled to JOSS publication

## [0.3.2] - 2026-05-05

### Added
- Benchmark suite (`benchmarks/`) with two scripts: `benchmark_bruteforce_stepsize.py`
  (step-size scaling, `from_file_full`) and `benchmark_cpu_scaling.py` (core-count
  scaling, `from_array_single`). Results saved to `benchmarks/results/`.
- Benchmark documentation page (`docs/benchmark.rst`) with result figures and table,
  linked in the ReadTheDocs table of contents.

### Changed
- `paper/paper.md` Performance section updated with quantified benchmark results and
  corrected parallelization description.

### Performance
- Intra-pullback alignment (`search_range`) now parallelizes over candidate rotation
  angles via `par_iter` instead of the point-rotation loop. The inner cost-function
  loop is now sequential. This provides enough rayon tasks per frame step to saturate
  all cores: bruteforce scales 6.5× and optimized 4.2× from 2 to 16 cores (previously
  ~1.4× for both). Combined algorithmic + parallelization gain reaches **38.5×** vs.
  brute-force at 2 cores.

## [0.3.1] - 2026-05-04

### Added
- Example data and Jupyter notebooks are now included directly in the repository under
  `examples/` - no longer distributed as a release attachment. Both tutorials link to
  the `examples/` directory and cross-reference the rendered notebook pages.
- CCTA and intravascular Jupyter notebooks (`docs/notebooks/`) are now rendered and served
  in the documentation via `myst-nb`, accessible as `:doc:` references from the tutorials.
- Detailed explanation of the rolling-sphere and ray-casting labeling algorithms added to
  the CCTA tutorial, including annotated figures.

### Changed
- README condensed: developer-setup section added, key workflow images included, installation
  and quickstart sections tightened.
- `plotly` added as a documentation dependency for interactive notebook figures.
- Improved all print statements in the whole package.

### Fixed
- CI pipeline now correctly installs optional dependency groups required for the full test
  suite.
- Notebook tests no longer fail with `AttributeError: MeshSet has no attribute
  'meshing_close_holes'` on bare Linux runners. pymeshlab silently skips plugin loading when
  `libopengl0` is absent, leaving `MeshSet` with no filter methods; the CI now installs
  `libopengl0` before the notebook test job runs.

### Performance
- Rust labeling step migrated to `par_iter()` for parallel vertex classification, reducing
  wall time on large meshes.

## [0.3.0] - 2026-04-30

### Added
- `stitch_ccta_to_intravascular()`: fuses an aligned intravascular `PyGeometry` with a CCTA
  trimesh by triangulating a patch between the open boundary ring of the CCTA mesh and the
  proximal/distal contour of the intravascular geometry. Supports two boundary-ring alignment
  modes (`"nearest_iv"` and `"highest_z"`) for proximal and distal ends independently.
- `fix_and_remesh_stitched_mesh()`: repairs the stitched surface (non-manifold edges/vertices,
  open holes) and applies isotropic remeshing via `pymeshlab`. Requires the optional
  `multimodars[meshlab]` extra.
- `manual_hole_fill()`: flat-fills remaining open holes in a trimesh after automatic repair.
- `remove_labeled_points_from_mesh()`: deletes one or more labeled vertex regions from the mesh, remaps faces, and returns the open boundary ring as `"boundary_points"` for downstream stitching.
- `keep_labeled_points_from_mesh()`: retains only the vertices of a specified labeled region,
  discarding all others.
- `sync_results_to_mesh()`: refreshes all coordinate lists in the results dictionary after
  `scale_region_centerline_morphing()` moves vertices, keeping labels consistent with the
  updated mesh.
- `find_aortic_wall_scaling()`: computes the optimal radial scaling factor for the aortic wall
  region by minimising the distance to the first intravascular frame whose lumen elliptic ratio
  drops below 1.3 (transition from intramural to free-segment lumen).
- `export_section_stl()`: exports the full mesh or a labeled sub-region (`"all"`, `"aorta"`,
  `"rca"`, `"lca"`) as an STL file.
- `plot_results_key()`: opens an interactive 3-D trimesh scene visualising selected labeled
  regions with colour coding (yellow = aorta, blue = RCA, green = LCA, red = removed/intramural,
  cyan = proximal, magenta = distal, orange = anomalous).
- Tests for all new CCTA functions.
- `mypy` added to pre-commit hooks for static type checking.

### Changed
- Rust-side CCTA STL reader (`src/ccta/io/input.rs`) removed; mesh I/O is now handled
  entirely via Python `trimesh`, eliminating the `stl_io` dependency.
- `pymeshlab` and `pyglet` are now optional dependencies; the core package installs without
  them. Install extras with `pip install 'multimodars[meshlab]'`.
- Debug-plot helpers moved to a dedicated `ccta.debug_plots` module.
- CCTA Python module refactored into focused sub-modules (`labeling`, `manipulating`,
  `fixing_functions`, `debug_plots`).
- Parameter order updated in several CCTA API calls for consistency.
- `diastole` argument removed from functions where it was not used.
- Labeling of aorta boundary points improved to avoid incorrect assignment at mesh edges.
- Type stubs updated and extended to cover all new public functions.
- Clippy lints applied across the Rust codebase (non-breaking).

### Fixed
- 3-D area and elliptic ratio calculation corrected for non-planar contours.
- Mesh face normals corrected after stitching to ensure consistent outward orientation.

### Documentation
- CCTA tutorial completely rewritten to cover the full stitching workflow:
  `remove_labeled_points_from_mesh` → `stitch_ccta_to_intravascular` →
  `fix_and_remesh_stitched_mesh` → Taubin smoothing → `export_section_stl` → re-labeling.
- Intravascular tutorial reviewed and completed: section numbering corrected (1–7),
  CSV-vs-numpy workflow note added, column descriptions with units added to data tables,
  Sphinx cross-references added throughout, `translate()` tuple-argument bug fixed.


## [0.2.3] - 2026-03-06

### Added
- Type stubs for the Rust-implemented interface (via maturin)
- `PyFrame.get_frame_at_z`: retrieve a frame by its z position
- `PyFrame.get_frame_at_index`: retrieve a frame by its index
- `PyFrame.replace_frame`: replace an existing frame with another

### Changed
- CI pipeline now tests against Python 3.10 through 3.13
- Updated documentation to reflect the current interface and Python version requirements
- Added direct download links to example data in the README and documentation
- Migrated to modern NumPy-style type annotations throughout the Python codebase
- All imports are now top-level across all Python modules

## [0.2.2] - 2026-03-03

### Changed
- Uploaded new example data
- Updated docs to match the new example data

## [0.2.1] - 2026-01-12

### Changed
- Automatic version update based on Cargo.toml

## [0.2.0] - 2026-01-11

### Added
- Functionality to read in CCTA .stl files and label them according to centerline object
- Functionality to label the CCTA geometry additionally by an aligned intravascular aligned geometry.
- Functionality to better align intravascular geometry to a centerline using additionally the CCTA vertices `align_combined`
- Functionality to radially scale different regions radially to their corresponding centerline
- Algorihtm for finding the best radial scaling factor for distal and proximal region compared to the aligned geometry
- Algorithm for finding the best radial scaling factor for the aorta to minimize the distance between "wall" of `PyGeometry` object and the identified intramural vertices

### Changed
- Updated documentation to include a tutorial for the new functionality
- Reduced the amount of testing data to reduce size of the package
- Removed the examples folder from the repository and coupled to release (.zip file)

## [0.1.2] - 2025-11-21

### Changed 
- intravascular::processing::align_within::fill_holes() now does not panic with gaps > 2
  frames, but instead still fixes the holes and returns a warning to the user to check integrity of the data.

## [0.1.1] - 2025-11-17

### Changed
- Update documentation to match new functionality

## [0.1.0] - 2025-11-17

### Added
- Fill-holes functionality: when a geometry has a large gap between frames,
  up to two frames will be inserted to improve continuity.
- Geometry integrity tests: after aligning frames within a geometry,
  several integrity checks are performed before continuing the pipeline.
- `InputData`: the entire pipeline can be driven from an `InputData` object
  that includes coordinates for different contours.
- Enum for contour types: `Lumen`, `EEM`, `sidebranch`, `calcification`,
  `wall`, `catheter`.
- `PyFrame` struct: each frame can hold multiple contour types which are
  processed in parallel.

### Changed
- Full architecture refactor:
  - Raw data is read and ordered into a `Geometry` struct.
  - The `Geometry` struct undergoes integrity checks to ensure data quality.
  - Alignment is performed first *within* geometries, then *between* geometries.
  - Modules are loosely coupled to improve maintainability.
- Parallelization model updated: each geometry is processed in parallel;
  within-geometry alignment runs first, then between-geometry alignment runs in parallel.
- Multiple bug fixes in the alignment algorithms.

### Fixed
- Various stability and indexing bugs discovered during alignment testing.
