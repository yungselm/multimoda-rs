
.. note::

    Example data and Jupyter notebooks are included in the repository under the ``examples/`` directory.
    You can also follow along in the :doc:`CCTA Notebook <notebooks/ccta_notebook>`.
    The ``stitching.py`` example script allows you to also display the trimesh debug plots.

Tutorial - CCTA Module
=======================

This step-by-step tutorial demonstrates how to:

1. Read in and label a CCTA geometry from an STL file and centerline CSV files
2. Prepare centerlines, detect branches, and discretize the vessel tree
3. Load an intravascular geometry and fine-align it to the CCTA point cloud
4. Label the anomalous (intramural) region within the CCTA mesh
5. Compute radial scaling factors for the proximal, distal, and aortic regions
6. Morph the CCTA mesh to match the intravascular geometry
7. Remove the intramural region and stitch the CCTA to the intravascular geometry
8. Remesh and smooth the stitched geometry
9. Visualise labeled regions and export section STL files
10. Re-label the final stitched geometry
11. Cut flat inlets and outlets for simulation

The goal of this module is to replace a section on the CCTA geometry with an intravascular geometry.

.. image:: ./figures/concept.webp
   :alt: Concept
   :align: center
   :width: 600px

1. Read in and prepare CCTA geometries and centerlines
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The entry point for the CCTA module is :func:`multimodars.label_geometry`, which reads a
triangulated surface mesh (STL) together with prepared centerlines for the aorta, the right
coronary artery (RCA), and the left coronary artery (LCA), and returns a labeled results
dictionary.  It takes ``PyCenterline`` objects, not file paths — load and orient them yourself
beforehand (see below) and reuse those same objects for every subsequent step; it does not
return or modify them.

.. code-block:: python

    import multimodars as mm

    aorta_cl = mm.load_centerline("data/centerline_aorta.csv", name="Aorta")
    aorta_cl = mm.prepare_centerline(aorta_cl)

    rca_cl = mm.load_centerline("data/centerline_rca_short.csv", name="RCA")
    rca_cl = mm.prepare_centerline(rca_cl, ref_centerline=aorta_cl)

    lca_cl = mm.load_centerline("data/centerline_lca.csv", name="LCA")
    lca_cl = mm.prepare_centerline(lca_cl, ref_centerline=aorta_cl)

    results = mm.label_geometry(
        path_ccta_geometry="data/NARCO_119_noside.stl",
        centerline_aorta=aorta_cl,
        centerline_rca=rca_cl,
        centerline_lca=lca_cl,
        bounding_sphere_radius_mm_rca=3.0,
        bounding_sphere_radius_mm_lca=3.0,
        range_mm_takeoff_rca=60.0,
        range_mm_takeoff_lca=60.0,
        acute_takeoff_rca=True,
        acute_takeoff_lca=False,
        control_plot=False,
    )

**Core algorithm labeling:**

In the first step, a rolling sphere is propagated along the coronary centerlines. For anatomically normal coronary arteries, this approach reliably assigns all mesh vertices within the predefined radius to either the RCA or LCA label. In anomalous coronary arteries with an intramural course, however, the rolling sphere systematically mislabels a subset of aortic-wall vertices as coronary, owing to the compressed elliptic cross-section of the vessel and its proximity to the aortic wall (see :numref:`fig-rolling`).

.. figure:: ./figures/rolling_sphere.webp
   :name: fig-rolling
   :alt: Rolling sphere labeling
   :align: center
   :width: 800px

   Rolling sphere applied for the case of an R-AAOCA, demonstrating incorrect labeling caused by the elliptic vessel cross-section. Left: 3-D view; right: schematic illustration.

To address this limitation, a ray-casting algorithm is employed. A ray is cast from each aortic centerline point toward each coronary centerline point within ``range_mm_takeoff_rca`` mm of the proximal end. When a ray intersects three mesh faces, the first intersected face is added to an occlusion set. All RCA vertices that are topologically connected to any face in this set are subsequently reclassified as ``aortic_points`` and recorded in ``rca_removed_points``, removing them from the ``rca_points`` label. The identical procedure is applied symmetrically when ``acute_takeoff_lca=True``, using ``range_mm_takeoff_lca``. This same mechanism also applies more generally to any acute-angle ostium where the coronary and aortic walls overlap, not only intramural-course anomalies.

.. list-table::
   :widths: 50 50
   :align: center

   * - .. image:: ./figures/ray_casting.gif
          :width: 100%
          :alt: Ray casting animation
     - .. image:: ./figures/ray_casting.webp
          :width: 100%
          :alt: Ray casting diagram

*Left:* 3D visualization of all cast rays. *Right:* schematic diagram of the occlusion-detection step.

As a final clean-up, any RCA or LCA vertex whose immediate mesh neighbours carry no
same-label assignment - an island vertex disconnected from all other coronary-labeled
vertices - is reclassified as aortic. This adjacency-based elimination ensures that
the returned ``rca_points`` and ``lca_points`` sets form topologically connected regions
on the mesh surface.

**Parameter reference:**

- ``bounding_sphere_radius_mm``: radius of the rolling sphere used for the initial vessel
  labeling pass.  Larger values cast a wider net and capture more distant vertices; smaller
  values are more conservative.  The default of 3.5 mm works for most datasets; adjust
  downward if neighboring structures are incorrectly captured.
- ``range_mm_takeoff_rca`` / ``range_mm_takeoff_lca``: arc-length in mm from the proximal end of
  each coronary centerline defining the end of the overlapping/intramural segment, set
  independently per vessel.  Expressed as a physical length rather than a point count so it stays
  correct regardless of centerline resampling density.  When uncertain, keep this value large;
  the anomalous-region labeling in step 3 will refine the boundary.
- ``acute_takeoff_rca`` / ``acute_takeoff_lca``: when ``True``, the algorithm removes incorrectly
  labeled points overlapping the aortic wall near an acute-angle takeoff from the respective
  vessel and reassigns them to ``"rca_removed_points"`` / ``"lca_removed_points"``.  Set to
  ``False`` for normal coronary anatomy.
- ``control_plot``: opens an interactive 3-D scene to inspect the labeling result.  Set to
  ``True`` when tuning ``bounding_sphere_radius_mm`` or ``range_mm_takeoff_rca`` /
  ``range_mm_takeoff_lca``.

.. image:: ./figures/initial_labeling.webp
   :alt: Example initial labeling figure
   :align: center
   :width: 400px

The returned ``results`` dictionary contains:

- ``"mesh"`` - the CCTA geometry as a ``trimesh.Trimesh`` object.
- ``"aorta_points"`` - vertices labeled as aorta: ``[(x, y, z), ...]``.
- ``"rca_points"`` - vertices labeled as RCA: ``[(x, y, z), ...]``.
- ``"lca_points"`` - vertices labeled as LCA: ``[(x, y, z), ...]``.
- ``"rca_removed_points"`` - RCA vertices inside the intramural course that were removed from
  the RCA label: ``[(x, y, z), ...]``.
- ``"lca_removed_points"`` - same for LCA.

Every mesh vertex is in exactly one of these five lists.  In particular, the removed points are
not part of ``"aorta_points"``; steps that act on the whole aortic wall combine them explicitly,
e.g. ``results["aorta_points"] + results["rca_removed_points"]``.

Centerlines can be supplied as CSV files (three columns, no header: ``x``, ``y``, ``z`` in mm),
ASCII VTP files (VTK PolyData exported by 3D-Slicer or VMTK, recommended), an existing
:class:`~multimodars.PyCenterline`, or a numpy array of points.
:func:`multimodars.load_centerline` loads any of these, then
:func:`multimodars.prepare_centerline` runs the standard prep pipeline - trimming any
run-alongside-main-branch prefix VTP files attach to every side branch, optionally trimming the
inlet, resampling to even spacing, detecting branches, normalising branch ordering, and
smoothing - as already shown above for the aorta/RCA/LCA. The same two calls work for VTP
sources too:

.. code-block:: python

    aorta_cl = mm.load_centerline("data/ao_cl.vtp", name="Aorta")
    aorta_cl = mm.prepare_centerline(aorta_cl, spacing_mm=1.0)

    rca_cl = mm.load_centerline("data/rca_cl.vtp", name="RCA")
    rca_cl = mm.prepare_centerline(rca_cl, ref_centerline=aorta_cl, spacing_mm=1.0)

    lca_cl = mm.load_centerline("data/lca_cl.vtp", name="LCA")
    lca_cl = mm.prepare_centerline(lca_cl, ref_centerline=aorta_cl, spacing_mm=1.0)

``ref_centerline`` doubles as the "is this a coronary?" signal: passing the aorta as
``ref_centerline`` for RCA/LCA both orients each towards it (``orient_to_reference``) and tells
``prepare_centerline`` to run branch detection; the aorta itself, called with no
``ref_centerline``, falls back to ``orient_by_max_z`` and skips branch detection (it has no side
branches to find).

2. Prepare centerlines, detect branches, and discretize the vessel tree
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Before discretizing the vessel geometry, the surface-mesh points must be labeled by branch.
``rca_cl``/``lca_cl`` already have their branches computed and ordered by
``prepare_centerline`` above, so :func:`multimodars.label_branches_pair` only needs to
call :func:`multimodars.label_branches` for each.  The ``results`` dictionary gains
``rca_branches`` and ``lca_branches``: each maps every branch id of its centerline (0 being the
main vessel) to that branch's vertices.  Every RCA/LCA vertex belongs to exactly one branch.  At a
junction the parent keeps its wall.  It does not modify ``rca_cl``/``lca_cl`` in any way:

.. code-block:: python

    results = mm.label_branches_pair(
        rca_cl, lca_cl, results,
        control_plot=False,   # True opens a trimesh scene of the branch assignment
    )

    results["rca_branches"].keys()   # e.g. dict_keys([0, 1, 2, 3])
    results["rca_branches"][2]       # vertices of RCA branch 2

The branch ids are the centerline's, and every later step (discretization, anomalous labelling,
:func:`multimodars.remove_branch`) refers to branches by these ids.  Removing a branch drops its
id, and the other branches keep theirs.

**Parameter reference:**

- ``control_plot``: opens an interactive trimesh scene coloured by branch ID and showing the
  labelled surface points, so you can verify the assignment before discretizing.

Inspecting and correcting sharp angles
"""""""""""""""""""""""""""""""""""""""

Noisy centerlines sometimes contain kinks that cause branch detection to misfire.
:func:`multimodars.find_sharp_angles` scans a branch for positions where the local tangent
reverses by more than the supplied cosine threshold and opens an optional debug scene with each
flagged position highlighted in a distinct colour:

.. code-block:: python

    # Inspect: red × marks every position that may need a correction
    mm.plot_centerline_edges(lca_cl, cos_threshold=0.0)

    # Find flagged positions (returns a list of global point_index values)
    positions = mm.find_sharp_angles(lca_cl, branch_id=0, cos_threshold=0.0,
                                     control_plot=True)

Once you know which positions need fixing, use ``split_branch`` to break a spurious loop and
``merge_branches`` to re-attach the tail back onto the main vessel, then re-validate and
re-label. After splitting and merging it is assured that the longest centerline section will always be at position 0:

.. code-block:: python

    # Example: the 5th flagged position creates a loop - split there, then re-merge
    lca_cl = lca_cl.split_branch(0, positions[4])
    lca_cl = lca_cl.merge_branches(0, 4)
    lca_cl = lca_cl.orient_by_max_z()
    results = mm.label_branches(lca_cl, results, vessel="lca")

.. note::

    :func:`~multimodars.label_branches_pair` cannot automate the ``split_branch`` /
    ``merge_branches`` step because the right corrections are case-specific.  Inspect the
    ``control_plot`` output first, then call those methods manually before proceeding.
    Both renumber the branches, so re-run :func:`~multimodars.label_branches` afterwards.

Discretizing the vessel tree
"""""""""""""""""""""""""""""

:func:`multimodars.discretize_vessel_tree` cuts the labelled mesh with planes perpendicular to
each centerline at fixed arc-length intervals and samples ``n_points`` evenly-spaced points from
each cross-section, so irregular lumens keep their shape.  Every labelled branch keeps its
branch id: ``tree.rca`` and ``tree.lca`` map branch ids to
:class:`~multimodars.PyDiscretizedBranch` objects.  It also computes orientation reference
triplets (main, clockwise, and counter-clockwise reference points) at every ostium and
bifurcation.  They are later used to initialize the three-point alignment in step 3:

.. code-block:: python

    tree = mm.discretize_vessel_tree(
        aorta_cl, rca_cl, lca_cl,
        results,
        step_size=1.0,      # arc-length spacing between cross-sections in mm
        n_points=100,       # points per output contour ring
        control_plot=False, # True opens a trimesh scene of the full tree
    )

    # Inspect the result interactively
    mm.plot_vessel_tree(tree)

.. figure:: ./figures/discretization.webp
   :name: fig-discretization
   :alt: Discretization Tree
   :align: center
   :width: 800px

   The original 3-D model of the CCTA is discretized with a predefined step size (here 1 mm). This allows to easily detected reference points, and additionally perform measurements for different positions, since all slices are stored as ``PyContours``.

**Parameter reference:**

- ``step_size``: arc-length distance between consecutive cross-sections in mm.  Smaller
  values give finer sampling but increase memory use.
- ``n_points``: number of evenly-spaced points per output contour ring.  100 is a good
  default; reduce to 50 for a lightweight preview.

The discretized tree exposes the following attributes:

- ``tree.discretized_aorta`` - list of :class:`~multimodars.PyContour` for the aorta.
- ``tree.rca`` / ``tree.lca`` - dict from branch id (0 = main vessel) to
  :class:`~multimodars.PyDiscretizedBranch`.  A branch that was removed or could not be
  discretized is missing, and the others keep their id.

Each branch has:

- ``branch.contours`` - list of :class:`~multimodars.PyContour`, proximal to distal.
- ``branch.parent`` - ``(parent branch id, parent contour index at the junction)``, ``None`` for
  the main vessel.  The parent comes from the centerline (``rca_cl.branch_parents()``).
- ``branch.ostium`` - ``(main_ref, clock_ref, counter_clock_ref)`` triplet on the first contour.
  Its ``main_ref`` faces the vessel the branch leaves (the aorta for the main vessel).
- ``branch.bifurcations`` - dict from child branch id to the triplet where that child leaves
  this branch.  Its ``main_ref`` is the child's start.

So ``tree.rca[0].ostium`` is the RCA ostium and ``tree.lca[0].bifurcations[1]`` the point where
LCA branch 1 leaves the main vessel.  The branch objects are shared with the tree: after editing
``tree.lca[1].contours``, call ``tree.calculate_ref_pts()`` to update the triplets.

3. Load and align intravascular geometry
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Load the intravascular segmentation with :func:`multimodars.from_file_singlepair` (see the
:doc:`tutorial_intravascular` for the full range of loading options and parameter tuning):

.. code-block:: python

    rest, (dia_logs, sys_logs) = mm.from_file_singlepair(
        input_path="ivus_rest",
        labels=["aligned_dia", "aligned_sys"],
        output_path="output/rest",
    )

Once the intravascular geometry is loaded, align it to the CCTA centerline and point cloud
with :func:`multimodars.align_combined`.  This function first performs a coarse three-point
alignment using the reference triplet computed in step 2, and then refines the rotation and
ostium position by minimising the mean nearest-point distance between the CCTA point cloud and
the intravascular contours.

The reference triplet ``(main_ref, clock_ref, counter_clock_ref)`` at the RCA ostium is
available directly from the discretized tree:

.. code-block:: python

    ref_points = tree.rca[0].ostium       # triplet at the RCA ostium
    rca_cl_main = rca_cl.get_branch(0)    # alignment needs a single-branch centerline

    aligned, spacing_mm, total_rotation_deg = mm.align_combined(
        rca_cl_main,
        rest,
        ref_points[0],                     # main reference point
        ref_points[1],                     # clockwise reference point
        ref_points[2],                     # counter-clockwise reference point
        results['rca_points'],             # CCTA point cloud for the refinement
        angle_range_deg=10.0,
        write=True,
        watertight=False,
        output_dir="test",
    )

``align_combined`` resamples ``rca_cl_main`` internally to match the intravascular frame
spacing, but returns that spacing (``spacing_mm``) rather than the resampled centerline itself.
The steps below only look up the nearest centerline point, so the centerlines can be used as
prepared; resample them with ``aorta_cl.resample(spacing_mm)`` only if you need them at the
frame spacing.

For a pullback in a side branch, align onto that branch with the triplet at its origin,
``tree.lca[k].ostium`` for LCA branch ``k``.  For the circumflex, branch 1 of the LCA in the
example data:

.. code-block:: python

    lcx_cl = lca_cl.get_branch(1, with_parents=True)
    lcx_ref_points = tree.lca[1].ostium

``with_parents=True`` extends the branch proximally through its parent vessel to the ostium, so
frames that run proximally past the side branch's origin are placed on the parent instead of
being left unaligned.  Without it, the centerline is the side branch alone.

.. code-block:: python

    aligned_lcx, _, _ = mm.align_combined(
        lcx_cl,
        rest,
        lcx_ref_points[0],
        lcx_ref_points[1],
        lcx_ref_points[2],
        results['lca_points'],
        angle_range_deg=30.0,
    )

**Parameter reference:**

- ``angle_range_deg``: angular search window (±degrees) for the refinement step
  around the initial three-point estimate.  Reduce to speed up computation once the
  approximate orientation is known.
- ``index_range``: number of centerline points (of the centerline you pass in) searched on
  either side of the initial ostium position during the refinement.  The window in mm is
  ``index_range`` times that centerline's point spacing (default ``2``).
- ``write`` / ``watertight`` / ``output_dir``: when ``write=True``, OBJ meshes are exported
  to ``output_dir``; ``watertight=True`` closes the ends with cap vertices.

4. Label the anomalous region
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

After alignment, :func:`multimodars.label_anomalous_region` splits the branch the frames are
aligned to into three sub-regions: proximal, anomalous (intramural) and distal.  Every other
branch is left alone:

.. code-block:: python

    results = mm.label_anomalous_region(
        centerline=rca_cl,
        frames=aligned.geom_a.frames,
        results=results,
        branch_id=0,          # the branch the frames are aligned to
        debug_plot=False,
    )

The ``results`` dictionary is extended with:

- ``"proximal_points"`` - pullback-path vertices proximal to the anomalous segment.
- ``"anomalous_points"`` - pullback-path vertices inside the intramural segment.
- ``"distal_points"`` - pullback-path vertices distal to the anomalous segment.
- ``"off_path_points"`` - every other vertex of the vessel.

The pullback path is branch ``branch_id`` with its parent branches, each up to the junction the
path leaves it at.  It is the path ``get_branch(branch_id, with_parents=True)`` follows, so the
frames may continue into the parent vessel.  Only vertices labelled (step 2) for a branch on that path
are split, each at the nearest centerline point of its own branch, and the first and last frame
on the path bound the anomalous segment.  Every other branch, and a parent vessel beyond the
junction, goes to ``"off_path_points"`` and keeps its branch label.  The vessel (RCA or LCA) is
the one ``centerline`` belongs to.

Off-path branches are neither scaled nor cut by the following steps.  Scale them explicitly with
:func:`multimodars.scale_region_centerline_morphing` on ``results["off_path_points"]`` (or one
branch, ``results["rca_branches"][k]``) if needed, and move the tree along with
:func:`~multimodars.ccta.scaling.sync_tree_to_mesh` (see step 6).  A branch that leaves the removed segment stays
in the mesh when the segment is cut out for stitching, and :func:`multimodars.stitch` and
:func:`multimodars.remove_labeled_points_from_mesh` warn about it.

Pass the whole vessel centerline (``rca_cl`` above), the one the branches were labelled with,
not the single branch from ``get_branch`` used for the alignment.  Branch 0 must run from the
ostium distally, which :func:`multimodars.prepare_centerline` ensures when given
``ref_centerline``.

Vertices that are not mesh-connected to the main body of their sub-region are moved from
``"rca_points"`` (and their branch) to ``"aorta_points"``.  ``"rca_removed_points"`` and
``"lca_removed_points"`` are left unchanged.

For the side-branch alignment above, pass the whole ``lca_cl`` and ``branch_id=1``.

Set ``debug_plot=True`` to open an interactive scene that shows how the three sub-regions
are assigned - useful when the boundary appears misplaced.

.. image:: ./figures/anomalous_labeling.webp
   :alt: Example anomalous labeling figure
   :align: center
   :width: 400px

5. Compute scaling factors
^^^^^^^^^^^^^^^^^^^^^^^^^^^

Before morphing the mesh, the optimal scaling factor for each region must be computed.
Each function searches for the radial scale that minimises the distance between the CCTA
mesh and the corresponding portion of the aligned intravascular geometry.

Proximal and distal scaling
""""""""""""""""""""""""""""

:func:`multimodars.find_distal_and_proximal_scaling` finds the best radial scale for the
first and last frames of the intravascular geometry relative to the proximal and distal CCTA
vertices respectively:

.. code-block:: python

    prox_scaling, distal_scaling = mm.find_distal_and_proximal_scaling(
        frames=aligned.geom_a.frames,
        centerline=rca_cl,
        results=results,
    )

Both return values are signed floats in mm: positive means the CCTA vertex ring is expanded,
negative means it is contracted, relative to the intravascular contour.

Aortic scaling
"""""""""""""""

:func:`multimodars.find_aorta_scaling` optimizes the radial scale of the aortic region by
minimising the distance between the aortic CCTA vertices and the outer wall of the anomalous
intravascular geometry:

.. code-block:: python

    aortic_scaling = mm.find_aorta_scaling(
        frames=aligned.geom_a.frames,
        cl_aorta=aorta_cl,
        results=results,
    )

The CCTA vertices compared are the ones removed from the coronary of the pullback:
``"rca_removed_points"`` or ``"lca_removed_points"``, whichever holds points.  If both
coronaries have an acute takeoff and both lists hold points, name the vessel of the pullback
with ``vessel="rca"`` or ``vessel="lca"``.

Aortic wall scaling
""""""""""""""""""""

For anomalous coronary arteries, an additional scaling factor targets the aortic *wall*
vertices (``"rca_removed_points"`` region) and aligns them with the first intravascular
frame whose lumen elliptic ratio drops below 1.3 - the transition from compressed intramural
to round free-segment lumen:

.. code-block:: python

    aortic_wall_scaling = mm.find_aortic_wall_scaling(
        frames=aligned.geom_a.frames,
        cl_aorta=aorta_cl,
        results=results,
    )

.. note::

    ``find_aortic_wall_scaling`` raises ``ValueError`` if no frame with elliptic ratio < 1.3
    is found.  This can happen when the intramural segment is very short or the geometry is
    nearly circular throughout.  In that case, omit this scaling step.

Here the created wall in the alignment module (based of measurement_1 in record data from :class:`PyInputData`)
is used to minimize distance between the intravascular wall and the ``removed_rca_points`` on the ccta mesh (see :numref:`fig-wall`).

.. figure:: ./figures/aortic_wall_adj.webp
   :name: fig-wall
   :alt: Aortic wall scaling
   :align: center
   :width: 400px

   R-AAOCA with aligned intravascular mesh, scaled distal coronary and scaled aorta to match the ``Wall`` in ``PyGeometry``. Left: 3-D view; right: schematic illustration.

6. Morph CCTA to intravascular geometry
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Each region is morphed independently with :func:`multimodars.scale_region_centerline_morphing`.
The function moves mesh vertices radially along the local centerline normal so that the
region radius changes by ``radius_adjustment_mm`` (diameter by twice that).  Because the mesh is modified in
place, :func:`multimodars.sync_results_to_mesh` must be called after each morphing step to
keep the coordinate lists in ``results`` consistent with the updated vertex positions:

.. code-block:: python

    # 1. Scale the distal segment
    scaled_distal = mm.scale_region_centerline_morphing(
        mesh=results['mesh'],
        region_points=results['distal_points'],
        centerline=rca_cl,
        radius_adjustment_mm=distal_scaling,
    )
    results = mm.sync_results_to_mesh(results, results['mesh'], scaled_distal)

    # 2. Scale the aortic region (aorta + intramural wall) along the aortic centerline
    scaled_aortic = mm.scale_region_centerline_morphing(
        mesh=results['mesh'],
        region_points=results['aorta_points'] + results['rca_removed_points'],
        centerline=aorta_cl,
        radius_adjustment_mm=aortic_scaling,
    )
    results = mm.sync_results_to_mesh(results, results['mesh'], scaled_aortic)

    # 3. Scale the proximal segment
    scaled_proximal = mm.scale_region_centerline_morphing(
        mesh=results['mesh'],
        region_points=results['proximal_points'],
        centerline=rca_cl,
        radius_adjustment_mm=prox_scaling,
    )
    results = mm.sync_results_to_mesh(results, results['mesh'], scaled_proximal)

.. image:: ./figures/scaling.webp
   :alt: Morphed distal region example
   :align: center
   :width: 400px

.. note::

    ``radius_adjustment_mm`` is an offset in millimetres, the same for every vertex, so a
    negative value larger than the vessel's local radius would carry vertices through the
    centerline to the opposite side, turning the vessel inside out in a way no adjustment back
    can undo.  Instead, a vertex is never moved closer to its nearest centerline point than 10 %
    of its distance to it, and the number of vertices stopped there is printed.  Scaling back
    by the opposite adjustment returns every other vertex exactly, but not the stopped ones.
    If many are reported, the adjustment is too large for the region (or the region holds
    vertices close to the centerline of another branch, e.g. at a junction; pass
    ``branch_points`` to morph each vertex around its own branch).

.. note::

    The order of morphing steps matters because each call to
    :func:`~multimodars.sync_results_to_mesh` updates all point lists to reflect the current
    mesh state.  Always sync before passing ``results['mesh']`` to the next morphing call.

.. note::

    The discretized ``tree`` is not part of ``results``.  The stitch reads it to reconnect side
    branches (step 7), so it must match the mesh being stitched.  When a morphing step reaches
    vessels the tree describes - above all off-path side branches - move the tree with it,
    before syncing the results (both need the mesh from before the step):

    .. code-block:: python

        scaled = mm.scale_region_centerline_morphing(
            mesh=results['mesh'],
            region_points=results['off_path_points'],
            centerline=rca_cl,
            radius_adjustment_mm=-0.5,
        )
        mm.sync_tree_to_mesh(tree, results['mesh'], scaled)  # in place
        results = mm.sync_results_to_mesh(results, results['mesh'], scaled)

    Each contour point follows its nearest mesh vertices, so one call covers any region.

7. Remove intramural region and stitch geometries
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Before stitching, remove the anomalous and proximal regions from the CCTA mesh.  Cutting a
segment out of the middle of the vessel opens **two** boundary rings - one at each cut face -
which is where the two meshes will be joined, so tell
:func:`multimodars.remove_labeled_points_from_mesh` how many to expect via
``target_boundaries``:

.. code-block:: python

    updated_results = mm.remove_labeled_points_from_mesh(
        results,
        ["anomalous_points", "proximal_points"],
        target_boundaries=2,
    )

For a side-branch pullback, ``"proximal_points"`` also holds the main vessel and every branch
that leaves the pullback path before the anomalous segment (see step 4), so removing it removes
those too.

The function deletes the requested vertices, remaps the remaining faces, and stores the
exposed boundary both per ring and flattened:

- ``"boundary_points_1"``, ``"boundary_points_2"``, … - one ordered ring each, in walk order.
- ``"boundary_points"`` - every boundary vertex concatenated, for callers that do not care
  about the split.

``region_keys`` accepts a single string or a list of strings matching keys in ``results``.
Any combination of labeled regions can be removed; the resulting open boundary is always
placed adjacent to the deleted vertices.

.. note::

    ``target_boundaries`` defaults to ``1``.  If the trim actually produced more rings than
    requested, the surplus is merged by nearest endpoints and a warning is printed - that join
    bridges a gap which is not a mesh edge, so treat the warning as a sign to raise
    ``target_boundaries`` rather than as cosmetic noise.  Removing a single blob leaves one
    ring; removing a mid-vessel segment leaves two.

The rim is also cleaned as part of this step.  Vertices that cannot form a clean ring -
isolated stragglers, dangling hairs, pinch junctions where two holes meet, and sharp spikes -
are deleted from the mesh, not merely skipped in the stored ring.  Deleting a vertex exposes
new rim, so the boundary is re-derived until it stabilises; the count of culled vertices is
printed.  This guarantees the stored ring really traces the mesh's open edge, which the
stitching step depends on.

Inspect the result with :func:`multimodars.plot_boundary_edges`, which draws each ring's edges
and colours its vertices red→blue by walk order:

.. code-block:: python

    mm.plot_boundary_edges(updated_results)                          # every ring found
    mm.plot_boundary_edges(updated_results, key="boundary_points_1") # just the first

Once the holes are open, :func:`multimodars.stitch_ccta_to_intravascular` connects each
boundary ring to the matching contour of the aligned intravascular geometry with a
triangulated patch:

.. code-block:: python

    stitched = mm.stitch_ccta_to_intravascular(
        aligned.geom_a,
        updated_results['mesh'],
        updated_results,
        prox_start_mode="highest_z",
        tree=tree,          # clean rims, reconnects side branches leaving the removed segment
        centerlines={"rca": rca_cl, "lca": lca_cl},
    )

Each ring is assigned to an intravascular end **as a whole**, by whichever pairing of rings to
the proximal and distal frame centroids is closest overall - so a single ring is never torn
across both seams.  With ``tree``, a ring that is not the ostium is then replaced by a clean cut
(see `Clean rims`_ below).  Without it, each ring is projected onto its own best-fit plane,
smoothed, and respaced evenly along its perimeter.  An ostial proximal ring stitched with
``prox_start_mode="highest_z"`` is conditioned as two halves instead (see `Two-half ostium`_
below).  Finally both rings are densified to the stitching resolution by inserting points along
their edges.  Each subdivided edge's adjacent face is retriangulated
onto its opposite vertex, so the inserted points are real mesh vertices rather than
T-junctions.

.. note::

    Stitching requires two rings.  With fewer it raises ``ValueError`` naming
    ``target_boundaries=2``, rather than failing deep inside the patch construction.

**Parameter reference:**

- ``n_points_iv_cont``: number of points to which each intravascular contour is downsampled
  before stitching (default 100).  This also sets the stitching resolution - see
  ``boundary_point_ratio``.
- ``boundary_point_ratio``: how many points the CCTA boundary ring is densified to, as a
  fraction of ``n_points_iv_cont`` (default 1.0).  At 1.0 the two rings have equal counts and
  the patch is a clean quad strip.  Lower values (e.g. ``0.67``) leave the CCTA rim coarser;
  the patch is still hole-free, just with unequal triangle sizes.  Values that would *reduce*
  the ring below its existing point count are ignored with a warning, since shrinking it would
  require edge collapses on the CCTA mesh.
- ``prox_start_mode`` / ``dist_start_mode``: controls which vertex is chosen as index 0 of
  the boundary ring before the rings are paired for stitching.

  * ``"nearest_iv"`` (default) - rotate to the boundary vertex closest to intravascular
    point 0.  Works well when the two point sets share a consistent anatomical orientation.
  * ``"highest_z"`` - rotate to the boundary vertex with the largest z-coordinate.  Prefer
    this when the pullback axis is nearly aligned with the image z-axis, as is common for
    straight intramural segments.  On an ostial proximal ring it also switches to the
    `Two-half ostium`_ conditioning.

- ``proximal_is_ostium``: whether the proximal ring is the ostium on the aortic wall.  Only then
  are the ostium corrections below applied.  The default ``None`` decides from the ring: it is
  the ostium when at least a quarter of its points are ``"aorta_points"`` (the proximal region
  was removed up to the aorta), and not when it lies inside the vessel (only
  ``"anomalous_points"`` removed).  Pass ``True`` or ``False`` to override.
- ``clamp_overshoot``: minimum distance in mm that every proximal boundary point must sit
  away from the IV plane (default 0.5).  Only active for anomalous ostia where the
  boundary-ring plane and the IV plane diverge by ≥ 45°.  Increase this value if stitching
  artefacts remain visible near the ostium; decrease it (toward 0.0) for more tightly fitted
  geometries.  It also sets the clearance used by the whole-plane correction below, and the
  Half A offset of a `Two-half ostium`_ whose ostial frame has no ``aortic_thickness``.
- ``seam_points_a`` / ``seam_points_b``: how many Half A / Half B points either side of each
  seam of a `Two-half ostium`_ are replaced by a smooth arc (default 2 / 4).
- ``fillet_bulge`` / ``fillet_layers``: round the Half A strip of a `Two-half ostium`_ into an
  arc whose height is ``fillet_bulge`` times each strut's length (default ``0.0``, a sharp
  direct strip), built from ``fillet_layers`` intermediate rings (default 2).  Without the
  two-half ostium a warning is printed and the direct strip is used.
- ``tree`` / ``centerlines``: the discretized tree and the vessel centerlines it was built from
  (``{"rca": rca_cl, "lca": lca_cl}``).  With them the stitch cuts `Clean rims`_ and reconnects
  `side branches <Side branches leaving the removed segment_>`_.  ``centerlines`` is required
  together with ``tree``.
- ``distal_cut_slice`` / ``proximal_cut_slice``: the contour a clean rim is cut at, as an index
  into the contours of the branch the rim lies on (default: the one nearest the opening, see
  `Clean rims`_).
- ``branch_cut_slices``: the contour each side branch is cut at, by ``(vessel, branch_id)``
  (default: the first contour that joins the branch).

The return value is a new ``results``-like dictionary that additionally contains:

- ``"prox_boundary_points"`` - the ordered proximal boundary ring used for stitching.
- ``"dist_boundary_points"`` - the ordered distal boundary ring.

Clean rims
""""""""""

Removing a segment leaves a jagged rim at each end of the opening, along the triangles the
labels happened to cover.  With ``tree``, the distal rim, and the proximal rim unless it is the
ostium, are not joined as they are: each is cut away at the plane of a contour of the branch it
lies on (the same cut as an outlet in :func:`multimodars.cut_at_slice`, left open), and
everything between the old rim and the plane is removed.  The rim then has about the shape of the
intravascular end frame it is joined to: flat and round.

The default contour is the one nearest the opening that has the whole old rim on the opening's
side, found by walking away from the opening from the contour nearest the rim.  The stitch prints
which contour it used:

.. code-block:: text

    Cut the distal end at RCA branch 0 contour 92 (nearest the opening with the whole rim on its side): open rim of 23 points

Choose another with ``distal_cut_slice`` / ``proximal_cut_slice``.  Nothing is chosen silently in
its place: a contour whose plane crosses the old rim or a junction raises ``ValueError`` naming the
argument to change.  If the removed stretch also held vertices of another branch, a warning says
so.  The ostium keeps the conditioning described below.

Choosing the contours
"""""""""""""""""""""

To choose the contours before stitching (e.g. by clicking them in a viewer),
:func:`multimodars.stitch_cut_targets` says what the stitch would cut, from the same arguments:

.. code-block:: python

    targets = mm.stitch_cut_targets(aligned.geom_a, updated_results, tree)
    targets["distal"]         # ('rca', 0, 92): branch distal_cut_slice indexes, default contour
    targets["proximal"]       # the same, or None when the proximal rim is the ostium
    targets["side_branches"]  # [('rca', 3)]: the keys of branch_cut_slices

After the stitch, ``stitched["cut_slices"]`` holds the contour each end (``"proximal"`` /
``"distal"``) and each reconnected side branch (``(vessel, branch_id)``) was cut at, and
``stitched["not_reconnected"]`` why each other side branch was left loose.

Side branches leaving the removed segment
"""""""""""""""""""""""""""""""""""""""""

A side branch that leaves the anomalous segment is not part of the pullback path
(``"off_path_points"``, step 4), so it is not removed with the segment: it stays in the mesh as a
loose piece, and :func:`multimodars.remove_labeled_points_from_mesh` warns about it.  Its rim is
kept out of the two rings of the opening.  Passing the discretized ``tree`` and the
``centerlines`` to the stitch joins each such branch to the intravascular wall
(:func:`multimodars.ccta.stitching.reconnect_side_branches`):

1. The **branch** is cut at the plane of one of its contours: the first that joins the branch,
   unless ``branch_cut_slices`` names one, e.g. ``{("rca", 3): 2}``.  Everything between that
   plane and the parent vessel is removed, so the branch ends in a clean, flat rim.  The rest of
   the branch, including branches growing out of it, is kept.
2. The cut **ring is carried back** along the branch's centerline to the branch's first point on
   the parent vessel, as one **layer** per centerline point.  Each layer keeps the ring's shape
   and is turned (by the smallest rotation from the one before) to lie across the centerline
   there, so the layers follow the branch where it bends.  A layer that would fold back onto the
   one before (a bend tighter than the branch is wide) is left out.  Where each ring point,
   followed from layer to layer, first meets the intravascular wall, it leaves its **imprint**.
   The imprints outline the **hole**, and the wall inside it is removed.  A branch wider than the
   intravascular vessel is narrowed to at most half its circumference (``max_hole_fraction``).
   Before cutting, rings are interpolated between the intravascular frames (at most 0.25 mm
   apart, ``max_ring_spacing_mm``), so the hole is not limited to the spacing of the frames; the
   end rings stay where they are.
3. The cut ring is joined to the wall through the layers short of it: a triangle strip between
   each two consecutive layers, point to point.  Each imprint becomes a vertex of the hole's rim,
   with the rim's other vertices spread evenly between them, and a last strip joins every point
   of the last layer to its own imprint.  All rings come from the same ring, so they have about
   the same shape, and the strips do not twist.

The first contours often lie where the branch still merges into its parent: their plane then
crosses the rim the removal left on the branch, and the cut fails, or the cut ring reaches into
the intravascular lumen.  Without a choice the stitch
therefore tries the contours from the first on (up to 20) and takes the first that joins the
branch; a contour that would cut off a branch growing out of it ends the search.  A contour
named in ``branch_cut_slices`` is used as it is: if it fails, the branch is left loose with a
warning naming the key to set, e.g. ``branch_cut_slices[('rca', 3)]``, and no other is tried.

A branch leaving within a few millimetres of the first or last intravascular frame has a
footprint running past the end of the intravascular wall.  The hole is then moved in, clear of
the two rings at that end (ring points that missed the wall are brought to the furthest that met
it, the rest of that side is squeezed by at most half), and this is printed.  A branch that
needs more is left loose, with the overrun in the warning.

.. code-block:: python

    stitched = mm.stitch_ccta_to_intravascular(
        aligned.geom_a,
        updated_results['mesh'],
        updated_results,
        proximal_is_ostium=False,
        tree=tree,
        centerlines={"rca": rca_cl, "lca": lca_cl},
        branch_cut_slices={("rca", 3): 2},
    )

Branches close together are handled as follows:

- Two branches that leave side by side can share a stub, and so a single loose piece.  Each is
  cut and joined on its own, and the piece is joined only if all of its branches can be.
  Otherwise all of them stay loose, with a warning naming them.
- Two branches of one loose piece whose holes would overlap (a double branch on one trunk) are
  joined through one hole: each is carried towards the wall until the two meet, there they run
  into one trunk ring around both, and the trunk is joined like a single branch.
- Otherwise two holes keep at least one wall vertex between their rims.  A branch whose hole
  would overlap or touch another's is refused with a warning naming the other branch.
- A branch whose bridge would cut through another branch, or through that branch's bridge, is
  refused the same way.  Cutting either branch nearer its parent shortens the bridges.

A branch is also left loose, with a warning, when it leaves its parent before or after the
intravascular segment (in a proximal region that was removed), or when its hole would reach an
end of the intravascular segment.  Without ``tree`` every such branch stays loose.

The tree must describe the mesh being stitched: compute it before scaling, and move it with
:func:`~multimodars.ccta.scaling.sync_tree_to_mesh` after any scaling that reaches side branches (step 6).
For a pullback that starts mid-vessel, as in the synthetic example (``SYNTHETIC_PULLBACK = True``
in ``examples/fullworkflow.py``), remove only ``"anomalous_points"``; the proximal ring is then
recognised as lying inside the vessel.

Export the raw stitched mesh before remeshing to allow inspection:

.. code-block:: python

    stitched['mesh'].export("prefixed_mesh.stl")

Anomalous ostium corrections
"""""""""""""""""""""""""""""

For an anomalous coronary the intramural course runs roughly *perpendicular* to the aortic
wall, so the plane of the intravascular ring at the ostium sits at nearly 90° to the plane of
the aortic boundary ring.  Without correction, boundary vertices end up on the wrong side of
the ostium plane - inside the coronary lumen - producing a jagged seam.  With the default
``prox_start_mode="nearest_iv"``, three corrections are applied automatically when the angle
between the two planes exceeds 45° (for ``"highest_z"`` see `Two-half ostium`_ below):

1. **Whole-plane shift** - if the boundary ring's own plane cuts through the intravascular
   ostial frame, the entire plane is slid toward the aorta until it clears every frame point by
   ``clamp_overshoot`` mm, and the ring is re-projected onto the shifted plane.  The "toward the
   aorta" direction is taken from the labelled ``"aorta_points"`` centroid, because the vessel
   axis is not a usable substitute here: an intramural coronary runs *inside* the aortic wall,
   so the lumen lies roughly perpendicular to the axis.  A console message reports the distance
   moved and which reference was used.
2. **Per-point clamp and minimum gap** - any remaining boundary vertex on the intravascular
   side of the ostium plane is projected back onto it, then every vertex is pushed at least
   ``clamp_overshoot`` mm clear on the aortic side.  This prevents the patch from meeting the
   aortic wall at a razor-sharp angle.
3. **Layer propagation** - the two rings of aortic mesh vertices behind the boundary ring are
   shifted radially outward (0.1 mm and 0.2 mm) within the ostium plane, so they cannot sit
   closer to the coronary axis than the boundary ring itself and form a visible ridge.

.. note::

    If the console reports ``direction from vessel axis (no aorta_points)``, the aortic label
    was empty at stitch time and step 1 fell back to the unreliable heuristic.  ``aorta_points``
    is filtered by every removal step, so check it survived.

Two-half ostium
"""""""""""""""

A steep, intramural take-off can leave the aorta-facing half of the ring almost perpendicular to
its coronary-facing half, so no single plane or circle fits it.  With
``prox_start_mode="highest_z"`` (and an ostial proximal ring, see ``proximal_is_ostium``) the
proximal ring is therefore conditioned as two halves instead of by the corrections above:

1. **Split** - the ring is split into the aorta-facing *Half A* and the coronary-facing
   *Half B*, using the ostial frame's own ``aortic`` point flags.
2. **Half A** is replaced by the ostial frame's aorta-side lumen contour, scaled up so its mean
   radius grows by the frame's ``aortic_thickness`` (``clamp_overshoot`` when it has none).
   None of the CCTA geometry there survives.
3. **Half B** keeps the CCTA's own shape; a light spline only irons out outliers.
4. **Per-point clamp** - as in step 2 above, when the ring and the IV plane diverge by ≥ 45°.
5. **Seam arcs** - at both seams where the halves meet, ``seam_points_a`` Half A points and
   ``seam_points_b`` Half B points are replaced by a smooth arc that follows each half's own
   direction.  Nothing else moves, so Half A's mid-section keeps its exact wall-thickness
   offset.
6. **Fade-in** - the ring's displacement is faded into the surrounding aortic mesh over a few
   layers, so the mesh behind the rim follows it instead of folding; the layer propagation of
   step 3 above then runs as well.

``fillet_bulge`` then rounds the strip between Half A and the intravascular ring into an arc
that bulges away from the intravascular geometry - towards the aorta - instead of leaving a
sharp edge.  It fades out along the seam arcs, so Half B and the distal seam stay direct
strips:

.. code-block:: python

    stitched = mm.stitch_ccta_to_intravascular(
        aligned.geom_a,
        updated_results['mesh'],
        updated_results,
        prox_start_mode="highest_z",
        seam_points_a=2,   # Half A points replaced at each seam
        seam_points_b=4,   # Half B points replaced at each seam
        fillet_bulge=0.3,  # arc height as a fraction of each strut's length
    )

.. note::

    The seam counts are points on the CCTA ring as cut from the mesh - often only 20-40 at the
    ostium - not on the ring after densification.  Raise ``seam_points_b`` if Half B's end
    curls in towards the lumen and leaves a hook at a seam; a large ``seam_points_a`` shortens
    the part of Half A that keeps the exact offset.  Counts a half cannot give are reduced with
    a warning.

.. warning::

    At the tips of a slit-like ostium the aortic wall can still touch the first millimetres of
    the intravascular tube, leaving a few self-intersecting faces that
    :func:`multimodars.fix_and_remesh_stitched_mesh` does not remove.  Check the ostium before
    running simulations on the result.

8. Remesh and smooth
^^^^^^^^^^^^^^^^^^^^^

The stitched mesh typically contains boundary artefacts and irregular triangulation where
the two surfaces meet.  :func:`multimodars.fix_and_remesh_stitched_mesh` applies a three-step
repair and remeshing pipeline (non-manifold repair → hole filling → isotropic remesh):

.. code-block:: python

    import trimesh

    remeshed = stitched.copy()
    remeshed['mesh'] = mm.fix_and_remesh_stitched_mesh(
        stitched['mesh'],
        target_edge_length_mm=0.5,
        verbose=True,
    )
    print(f"Watertight? {remeshed['mesh'].is_watertight}")

.. note::

    The remeshing keeps edges where the surface bends by more than 30 degrees, so that rims
    and seams stay where they are.  Thin triangles along such an edge can survive it, but
    no triangle is left without area.

**Parameter reference:**

- ``target_edge_length_mm``: desired edge length after isotropic remeshing.  If ``None``,
  uses the 25th-percentile edge length of the input mesh (preserves the fine intravascular
  mesh resolution as the reference).
- ``remesh_iterations``: number of isotropic remeshing iterations (default 10).  More
  iterations improve regularity at the cost of computation time.
- ``verbose``: print per-step vertex/face counts and watertightness.

After remeshing, apply Taubin smoothing to reduce surface noise while preserving overall
shape:

.. code-block:: python

    trimesh.smoothing.filter_taubin(remeshed['mesh'], lamb=0.6)
    remeshed['mesh'].export("fixed_mesh.stl")

9. Visualise and export sections
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Inspect the labeled regions of the stitched result with :func:`multimodars.plot_results_key`.
Pass ``True`` for each region you want to highlight:

.. code-block:: python

    mm.plot_results_key(stitched)                   # aorta_points only (default)
    mm.plot_results_key(stitched, False, True)      # rca_points only

Colour coding:

- **Yellow** - aortic points
- **Blue** - RCA coronary points
- **Green** - LCA coronary points
- **Red** - removed / intramural points
- **Cyan** - proximal points
- **Magenta** - distal points
- **Orange** - anomalous points

Two views help when checking the seams.  To inspect the mesh's own boundary structure - how many
rings there are and how each is ordered - use :func:`multimodars.plot_boundary_edges`, which
draws each ring's edges and colours its vertices red→blue by walk order:

.. code-block:: python

    mm.plot_boundary_edges(updated_results)

To check that each boundary ring lines up with the intravascular contour it was stitched to,
overlay them directly.  Both seams are worth looking at, so loop over the pair; a healthy seam
has the two rings starting at the same place and running the same way round:

.. code-block:: python

    import numpy as np
    import trimesh

    iv_viz = aligned.geom_a.downsample(100).sort_frame_points()
    seams = [
        (stitched['prox_boundary_points'], iv_viz.frames[0].lumen.points),
        (stitched['dist_boundary_points'], iv_viz.frames[-1].lumen.points),
    ]

    sphere_meshes = []
    for boundary_ring, iv_pts in seams:
        for radius, pts in ((0.10, [tuple(p) for p in boundary_ring]),
                            (0.15, [(p.x, p.y, p.z) for p in iv_pts])):
            n = len(pts)
            for i, pt in enumerate(pts):
                t = i / max(n - 1, 1)
                s = trimesh.creation.icosphere(radius=radius).apply_translation(pt)
                s.visual.face_colors = [int(255 * t), 0, int(255 * (1 - t)), 210]
                sphere_meshes.append(s)

    scene = trimesh.Scene([stitched['mesh'], trimesh.util.concatenate(sphere_meshes)])
    scene.show()

.. note::

    The index colouring only reflects what the stitcher used if the corresponding
    ``*_start_mode`` is ``"highest_z"`` - that is what triggers ``sort_frame_points()``.  With
    ``"nearest_iv"`` the positions are still correct but the intravascular indices start
    elsewhere.

Export individual anatomical sections as STL files with :func:`multimodars.export_section_stl`.
The ``type`` argument controls which region is exported:

.. code-block:: python

    mm.export_section_stl(stitched, "all")    # full mesh
    mm.export_section_stl(stitched, "aorta")  # aorta + intramural wall
    mm.export_section_stl(stitched, "rca")    # RCA segment with adjacent aortic ring
    mm.export_section_stl(stitched, "lca")    # LCA segment with adjacent aortic ring

An optional ``output_dir`` argument specifies the destination folder (defaults to the current
working directory).  The exported filenames are ``all.stl``, ``aorta.stl``, ``rca.stl``, and
``lca.stl`` respectively.

To extract a sub-mesh programmatically (e.g. to pass to a downstream analysis), use
:func:`multimodars.keep_labeled_points_from_mesh`:

.. code-block:: python

    aorta_mesh = mm.keep_labeled_points_from_mesh(stitched, "aorta_points")

10. Re-label the final geometry
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

After remeshing and smoothing, the vertex coordinates have changed and the stored point
lists are no longer valid.  Re-running :func:`multimodars.label_geometry` on the exported
fixed mesh produces a fresh, consistent labeling that can be used for downstream
biomechanical simulation or further analysis. The mesh geometry changed, but the
anatomical centerlines did not, so reuse the same ``aorta_cl``/``rca_cl``/``lca_cl``
objects prepared in step 1:

.. code-block:: python

    results = mm.label_geometry(
        path_ccta_geometry="fixed_mesh.stl",
        centerline_aorta=aorta_cl,
        centerline_rca=rca_cl,
        centerline_lca=lca_cl,
        bounding_sphere_radius_mm_rca=3.0,
        bounding_sphere_radius_mm_lca=3.0,
        range_mm_takeoff_rca=60.0,
        range_mm_takeoff_lca=60.0,
        acute_takeoff_rca=True,
        acute_takeoff_lca=False,
        control_plot=True,
    )

    mm.export_section_stl(results, "all")
    mm.export_section_stl(results, "aorta")
    mm.export_section_stl(results, "lca")
    mm.export_section_stl(results, "rca")

11. Cut flat inlets and outlets
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Flow simulations need flat, capped inlets and outlets.
:func:`multimodars.cut_at_slice` cuts the mesh with the plane of one slice of the discretized tree
from step 2 and closes the cut with a flat fan around the ring's centroid.  The vessel's centerline
is cut at the same slice: its new end point is the slice centre, which lies in the cap.  Only the
plane is taken from the tree, so the remeshed and smoothed mesh can be cut, and the slice is
picked by its index in ``tree.discretized_aorta`` or ``tree.<vessel>[branch_id].contours``:

.. code-block:: python

    # Top of the aorta, at slice 3
    results_cut, aorta_cl_cut, aorta_cap = mm.cut_at_slice(
        results, tree, aorta_cl, "aorta", slice_idx=3
    )
    # RCA main vessel, at slice 80
    results_cut, rca_cl_cut, rca_cap = mm.cut_at_slice(
        results_cut, tree, rca_cl, "rca", slice_idx=80
    )

    results_cut["mesh"].export("final_cut.stl")
    aorta_cap.export("aorta_outlet.stl")
    rca_cap.export("rca_outlet.stl")

Only the vessel ring around the slice centre is cut, so another vessel crossing the same plane is
left alone.  The ring lies exactly on the plane: vertices closer to it than ``snap_fraction`` of a
crossed edge (default 0.2) are moved onto it, the other crossed edges are split.  Branches beyond
the cut are removed with the dropped part, from the mesh, the centerline and the branch labels
(the other branches keep their id).  All vertex lists in ``results`` follow the cut, and
every other vertex keeps its coordinates, so the caps and the cut mesh line up in the original
CCTA coordinates (do not let a mesh editor re-centre them separately).

**Parameter reference:**

- ``keep``: ``"larger"`` (default) keeps the side with the larger surface area, whichever way the
  centerline runs.  ``"proximal"`` / ``"distal"`` keep the side against / along the centerline.
- ``branch_id``: branch of the RCA/LCA to cut (ignored for the aorta).
- ``search_radius_factor``: only the mesh within this multiple of the slice radius is cut.  Raise
  it if the vessel has widened since discretizing.

The returned cap is a mesh of its own: ``cap.vertices[:-1]`` is the ring in order and
``cap.vertices[-1]`` its centre, the ring's area centroid.  That is not exactly the centerline's end
point (the slice centre), but both lie in the plane of the cap.  The centerline must be the whole centerline of the vessel the
tree was discretized with.  The tree itself is not changed, so its slices beyond the cut are
stale.  A ``ValueError`` is raised if the plane does not cut a closed ring around the slice centre,
as at the first slice of a branch, which still lies in the junction: choose a slice further from
it.  It is also raised if the slice centre is not on the given centerline.
