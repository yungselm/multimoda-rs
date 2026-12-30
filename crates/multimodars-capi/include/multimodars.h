/*
 * multimodars: fusing intravascular imaging (IVUS, OCT) with CCTA meshes.
 *
 * The C interface of the library. Its functions are those of the Python package, with the
 * same names and the same order of arguments where C allows it; what a function computes is
 * described in the Python documentation.
 *
 * Status
 *   Every function that can fail returns a status: MM_OK if it did what it was asked.
 *   Otherwise mm_last_error() says why, and nothing was written to the outputs.
 *
 * Messages
 *   What the Python functions print, and their warnings, go to the message handler of the
 *   calling thread (mm_set_message_handler). Loading and aligning a pullback still write to
 *   stdout and stderr directly.
 *
 * Ownership
 *   A handle (mm_centerline * and so on) belongs to the caller, who frees it with the _free
 *   function of its type. The library keeps no handle and no pointer it is given, so a
 *   handle may be used from any thread, by one thread at a time.
 *   Arrays the library returns (mm_points, mm_ints, mm_mesh, strings) belong to the caller
 *   too and are freed with their _free function. An output is written over, not freed
 *   first: hand in a struct that is not initialised or was freed.
 *   An array the caller hands in may be null if its count is 0.
 *
 * Numbers
 *   Points are three doubles, x, y and z, in mm. Vertices of a mesh, branches and slices
 *   are counted from 0. A flag is an int32_t that is 0 or not.
 */
#ifndef MULTIMODARS_H
#define MULTIMODARS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---- Status ------------------------------------------------------------------------- */

#define MM_OK 0
/* multimodars could not do it: the Python functions raise an exception here. */
#define MM_ERROR 1
/* An argument is not what this interface takes: a null pointer, a string that is not
 * UTF-8, a number that names nothing. */
#define MM_INVALID_ARGUMENT 2
/* A bug in multimodars. The handles are still valid, the call did nothing. */
#define MM_PANIC 3

/* Why the last call on this thread that did not return MM_OK failed. Valid until the next
 * call that fails on this thread. */
const char *mm_last_error(void);

/* "0.14.0" */
const char *mm_version(void);

/* ---- Messages ----------------------------------------------------------------------- */

#define MM_INFO 0    /* progress and results, what Python prints */
#define MM_WARNING 1 /* a warning in Python */

/* Receives a message on the thread that called the function it comes from. The text is
 * only valid during the call. */
typedef void (*mm_message_handler)(int32_t level, const char *message, void *user_data);

/* Sets who receives the messages of the functions this thread calls from now on. Without a
 * handler (null, as at the start) they are written to stdout, warnings to stderr. */
void mm_set_message_handler(mm_message_handler handler, void *user_data);

/* ---- Arrays ------------------------------------------------------------------------- */

/* `count` points: data holds x, y and z of one after the other. */
typedef struct mm_points {
    double *data;
    size_t count;
} mm_points;

typedef struct mm_ints {
    int32_t *data;
    size_t count;
} mm_ints;

/* A triangle mesh: x, y, z of each vertex and the three vertices of each face. */
typedef struct mm_mesh {
    double *vertices;
    size_t vertex_count;
    int32_t *faces;
    size_t face_count;
} mm_mesh;

/* A mesh of the caller, laid out like mm_mesh. Only read. */
typedef struct mm_mesh_view {
    const double *vertices;
    size_t vertex_count;
    const int32_t *faces;
    size_t face_count;
} mm_mesh_view;

/* Each frees what it is given and leaves it empty. Null is nothing to free. */
void mm_points_free(mm_points *points);
void mm_ints_free(mm_ints *ints);
void mm_mesh_free(mm_mesh *mesh);
void mm_string_free(char *string);

/* ---- Vessels ------------------------------------------------------------------------ */

#define MM_AORTA 0
#define MM_RCA 1
#define MM_LCA 2
/* Where a function says so: multimodars finds the vessel. */
#define MM_ANY_VESSEL (-1)

/* ---- Centerlines -------------------------------------------------------------------- */

/* A centerline with its branches, branch 0 being the main vessel. */
typedef struct mm_centerline mm_centerline;

typedef struct mm_prepare_settings {
    double spacing_mm; /* between the points after resampling. 0 or less keeps the points */
    double branch_spacing_tolerance;
    double rm_start_mm;  /* cut off the start of branch 0 */
    double smooth_sigma; /* in points. 0 does not smooth */
} mm_prepare_settings;

/* The settings prepare_centerline has in Python when none are given. */
void mm_prepare_settings_init(mm_prepare_settings *settings);

/* load_centerline: a .vtp file with its branches, any other file as text with one point
 * "x,y,z" per line. `name` is what the messages call it ("Aorta", "RCA", "LCA"). */
int32_t mm_load_centerline(const char *path, const char *name, mm_centerline **out);
/* numpy_to_centerline: one branch through `count` points. */
int32_t mm_centerline_from_points(const double *points, size_t count, int32_t aortic, mm_centerline **out);
int32_t mm_write_centerline_vtp(const mm_centerline *centerline, const char *path);
/* prepare_centerline: `reference` is the prepared aorta for a coronary and null for the
 * aorta itself. `settings` may be null. */
int32_t mm_prepare_centerline(const mm_centerline *centerline, const mm_centerline *reference,
                              const mm_prepare_settings *settings, mm_centerline **out);
int32_t mm_centerline_clone(const mm_centerline *centerline, mm_centerline **out);
void mm_centerline_free(mm_centerline *centerline);

/* The ids of the branches that have points, ascending. */
int32_t mm_centerline_branch_ids(const mm_centerline *centerline, mm_ints *out);
/* The points of one branch from its start to its end. None if there is no such branch. */
int32_t mm_centerline_branch_points(const mm_centerline *centerline, uint32_t branch_id, mm_points *out);
/* The points of a branch, counted from its start, where it turns sharper than an angle
 * with this cosine. */
int32_t mm_centerline_find_sharp_angles(const mm_centerline *centerline, uint32_t branch_id, double cos_threshold,
                                        mm_ints *out);
/* Both give a copy with the branches numbered anew. point_index counts from the start of the
 * branch, as mm_centerline_find_sharp_angles gives the points (in Python they are counted
 * through all branches). A copy as it is if the point is not between the ends of the branch. */
int32_t mm_centerline_split_branch(const mm_centerline *centerline, uint32_t branch_id, int64_t point_index,
                                   mm_centerline **out);
int32_t mm_centerline_merge_branches(const mm_centerline *centerline, uint32_t branch_id_a, uint32_t branch_id_b,
                                     mm_centerline **out);
/* One branch as a centerline of its own, numbered as branch 0. With `with_parents` the way
 * from the start of the vessel through its parent branches to the end of the branch. */
int32_t mm_centerline_get_branch(const mm_centerline *centerline, uint32_t branch_id, int32_t with_parents,
                                 mm_centerline **out);
/* "Centerline(len=288, spacing=1.00 mm, branches=4)". Freed with mm_string_free. */
int32_t mm_centerline_description(const mm_centerline *centerline, char **out);

/* ---- Labelled meshes ---------------------------------------------------------------- */

/* A mesh with the labels of its vertices, the `results` dictionary of Python: named
 * regions ("aorta_points", "rca_points", "lca_points", "rca_removed_points",
 * "lca_removed_points", "proximal_points", "distal_points", "anomalous_points",
 * "off_path_points"), the vertices of each coronary by centerline branch, and the open
 * rims left where vertices were removed. */
typedef struct mm_labeled_mesh mm_labeled_mesh;

/* A copy of the caller's mesh without any label. */
int32_t mm_labeled_mesh_new(const mm_mesh_view *mesh, mm_labeled_mesh **out);
int32_t mm_labeled_mesh_clone(const mm_labeled_mesh *labeled, mm_labeled_mesh **out);
void mm_labeled_mesh_free(mm_labeled_mesh *labeled);

/* Each sets the vertices in place of those there were. They may come in any order. */
int32_t mm_labeled_mesh_set_region(mm_labeled_mesh *labeled, const char *name, const int32_t *vertices, size_t count);
int32_t mm_labeled_mesh_set_branch(mm_labeled_mesh *labeled, int32_t vessel, uint32_t branch_id,
                                   const int32_t *vertices, size_t count);
/* Adds an open rim, its vertices in the order of a walk along it. */
int32_t mm_labeled_mesh_add_rim(mm_labeled_mesh *labeled, const int32_t *vertices, size_t count);

int32_t mm_labeled_mesh_mesh(const mm_labeled_mesh *labeled, mm_mesh *out);
int32_t mm_labeled_mesh_region_count(const mm_labeled_mesh *labeled, size_t *out);
/* The regions are in the order of their names. Freed with mm_string_free. */
int32_t mm_labeled_mesh_region_name(const mm_labeled_mesh *labeled, size_t region, char **out);
/* The vertices of a region, ascending. None if there is no region of this name. */
int32_t mm_labeled_mesh_region(const mm_labeled_mesh *labeled, const char *name, mm_ints *out);
/* Whether there is a region of this name, even one without vertices: 1 or 0. */
int32_t mm_labeled_mesh_has_region(const mm_labeled_mesh *labeled, const char *name, int32_t *out);
int32_t mm_labeled_mesh_branch_ids(const mm_labeled_mesh *labeled, int32_t vessel, mm_ints *out);
int32_t mm_labeled_mesh_branch(const mm_labeled_mesh *labeled, int32_t vessel, uint32_t branch_id, mm_ints *out);
int32_t mm_labeled_mesh_rim_count(const mm_labeled_mesh *labeled, size_t *out);
int32_t mm_labeled_mesh_rim(const mm_labeled_mesh *labeled, size_t rim, mm_ints *out);

/* ---- Pullbacks ---------------------------------------------------------------------- */

/* The frames of one pullback. */
typedef struct mm_geometry mm_geometry;
/* Two pullbacks of the same vessel, usually diastole (geom_a) and systole (geom_b). */
typedef struct mm_geometry_pair mm_geometry_pair;

/* How the frames of a pullback are aligned to each other when it is loaded. */
typedef struct mm_pullback_settings {
    double step_rotation_deg;
    double range_rotation_deg;
    size_t sample_size;
    double image_center[2];
    double radius;     /* of the catheter */
    uint32_t n_points; /* of the catheter contour */
    int32_t bruteforce;
    int32_t smooth;
    int32_t postprocessing; /* only for a pair: whether its geometries are resampled to each other */
} mm_pullback_settings;

/* The settings from_file_single has in Python when none are given. from_file_singlepair
 * has a sample_size of 500 there. */
void mm_pullback_settings_init(mm_pullback_settings *settings);

/* from_file_single: one phase of the pullback in a folder. `label` may be null for the
 * name of the folder, `settings` may be null. `master_reference` is the frame of the
 * reference point the pullback is placed by, negative for the most proximal one. No OBJ
 * files are written. */
int32_t mm_from_file_single(const char *input_path, const char *label, int32_t diastole,
                            const mm_pullback_settings *settings, int64_t master_reference, mm_geometry **out);
/* from_file_singlepair: diastole and systole of the pullback in a folder. Give both labels
 * or none. */
int32_t mm_from_file_singlepair(const char *input_path, const char *label_a, const char *label_b,
                                const mm_pullback_settings *settings, int64_t master_reference_a,
                                int64_t master_reference_b, mm_geometry_pair **out);
/* numpy_to_inputdata and from_array_single in one. lumen, eem and reference_points are
 * rows of four doubles, [frame, x, y, z]; the rows of a frame are one contour in their
 * order. There may be no EEM rows. `label` may be null. */
int32_t mm_from_array_single(const double *lumen, size_t lumen_count, const double *eem, size_t eem_count,
                             const double *reference_points, size_t reference_point_count, const char *label,
                             const mm_pullback_settings *settings, int64_t master_reference, mm_geometry **out);

int32_t mm_geometry_clone(const mm_geometry *geometry, mm_geometry **out);
void mm_geometry_free(mm_geometry *geometry);
int32_t mm_geometry_pair_clone(const mm_geometry_pair *pair, mm_geometry_pair **out);
void mm_geometry_pair_free(mm_geometry_pair *pair);
/* Copies of the two geometries of a pair. */
int32_t mm_geometry_pair_geom_a(const mm_geometry_pair *pair, mm_geometry **out);
int32_t mm_geometry_pair_geom_b(const mm_geometry_pair *pair, mm_geometry **out);
/* In place: a copy of the geometry takes the place of one of the pair. Nothing is aligned again. */
int32_t mm_geometry_pair_set_geom_a(mm_geometry_pair *pair, const mm_geometry *geometry);
int32_t mm_geometry_pair_set_geom_b(mm_geometry_pair *pair, const mm_geometry *geometry);

/* The frame of the reference point that places the pullback, -1 for the most proximal. */
int32_t mm_geometry_master_reference(const mm_geometry *geometry, int64_t *out);
/* In place. A negative frame is none. Fails if the frame has no reference point. */
int32_t mm_geometry_set_master_reference(mm_geometry *geometry, int64_t frame);
/* The frames that have a reference point, in frame order. */
int32_t mm_geometry_reference_frames(const mm_geometry *geometry, mm_ints *out);
/* GeometryPair.set_master_references: sets them and aligns the two geometries to each
 * other again, in place. A negative frame keeps the one a geometry has. To be done before
 * the pair is aligned to a centerline. In Python range_rotation_deg is 90,
 * step_rotation_deg 0.5, sample_size 500 and postprocessing true. */
int32_t mm_geometry_pair_set_master_references(mm_geometry_pair *pair, int64_t master_a, int64_t master_b,
                                               double range_rotation_deg, double step_rotation_deg,
                                               size_t sample_size, int32_t postprocessing);

typedef struct mm_frame {
    uint32_t id;             /* its number in the geometry */
    uint32_t original_frame; /* its number in the recording */
    double centroid[3];
    int32_t has_reference_point;
    double reference_point[3];
    uint32_t reference_frame; /* the frame of the recording the reference point was set on */
    size_t structure_count;
} mm_frame;

#define MM_LUMEN 0
#define MM_EEM 1
#define MM_CATHETER 2
#define MM_WALL 3

/* The frames are in the order of the pullback. */
int32_t mm_geometry_frame_count(const mm_geometry *geometry, size_t *out);
int32_t mm_geometry_frame(const mm_geometry *geometry, size_t frame, mm_frame *out);
/* The points of a contour of a frame. None if the frame has no such contour. */
int32_t mm_geometry_frame_contour(const mm_geometry *geometry, size_t frame, int32_t kind, mm_points *out);
/* A structure drawn on a frame: what it is ("calcification", "sidebranch", ..., freed with
 * mm_string_free), whether its outline is closed, and its points. */
int32_t mm_geometry_frame_structure(const mm_geometry *geometry, size_t frame, size_t structure, char **out_kind,
                                    int32_t *out_closed, mm_points *out_points);

/* align_combined: places the frames along `centerline` (one branch, see
 * mm_centerline_get_branch), the frame of the master reference at main_ref_pt, and turns
 * them until they fit the surface `points` of the vessel best. The three reference points
 * are three doubles each, those of the tree (mm_reference_triplet). In Python
 * angle_step_deg is 1, angle_range_deg 15 and index_range 2.
 * out_spacing_mm (the distance between the frames) and out_rotation_deg (by how much the
 * pullback was turned) may be null. No OBJ files are written. */
int32_t mm_align_combined(const mm_centerline *centerline, const mm_geometry *geometry, const double *main_ref_pt,
                          const double *counterclockwise_ref_pt, const double *clockwise_ref_pt,
                          const double *points, size_t point_count, double angle_step_deg, double angle_range_deg,
                          int64_t index_range, int32_t align_wall_anomalous, mm_geometry **out,
                          double *out_spacing_mm, double *out_rotation_deg);
/* The same for a pair, which is placed by its first geometry. */
int32_t mm_align_combined_pair(const mm_centerline *centerline, const mm_geometry_pair *pair,
                               const double *main_ref_pt, const double *counterclockwise_ref_pt,
                               const double *clockwise_ref_pt, const double *points, size_t point_count,
                               double angle_step_deg, double angle_range_deg, int64_t index_range,
                               int32_t align_wall_anomalous, mm_geometry_pair **out, double *out_spacing_mm,
                               double *out_rotation_deg);
/* align_manual: the frame of the master reference at ref_point, turned by
 * rotation_angle_deg. Nothing is searched. */
int32_t mm_align_manual(const mm_centerline *centerline, const mm_geometry *geometry, double rotation_angle_deg,
                        const double *ref_point, int32_t align_wall_anomalous, mm_geometry **out,
                        double *out_spacing_mm, double *out_rotation_deg);
int32_t mm_align_manual_pair(const mm_centerline *centerline, const mm_geometry_pair *pair,
                             double rotation_angle_deg, const double *ref_point, int32_t align_wall_anomalous,
                             mm_geometry_pair **out, double *out_spacing_mm, double *out_rotation_deg);

/* ---- Labelling ---------------------------------------------------------------------- */

typedef struct mm_label_settings {
    int32_t acute_takeoff_rca;
    int32_t acute_takeoff_lca;
    double range_mm_takeoff_rca;
    double range_mm_takeoff_lca;
    double step_size_mm;
    double bounding_sphere_radius_mm_rca;
    double bounding_sphere_radius_mm_lca;
    double tolerance_float;
} mm_label_settings;

/* The settings label_geometry has in Python when none are given. */
void mm_label_settings_init(mm_label_settings *settings);

/* label_geometry: the centerlines are prepared ones. `settings` may be null. */
int32_t mm_label_geometry(const mm_mesh_view *mesh, const mm_centerline *centerline_aorta,
                          const mm_centerline *centerline_rca, const mm_centerline *centerline_lca,
                          const mm_label_settings *settings, mm_labeled_mesh **out);
/* label_branches, in place. `vessel` is MM_RCA, MM_LCA or MM_ANY_VESSEL. */
int32_t mm_label_branches(const mm_centerline *centerline, mm_labeled_mesh *labeled, int32_t vessel,
                          double bounding_sphere_radius_mm);
/* label_anomalous_region, in place. `frames` is the pullback aligned to branch `branch_id`
 * of `centerline`, the whole centerline of the vessel. */
int32_t mm_label_anomalous_region(const mm_centerline *centerline, const mm_geometry *frames,
                                  mm_labeled_mesh *labeled, uint32_t branch_id);

/* ---- Regions ------------------------------------------------------------------------ */

/* remove_labeled_points_from_mesh: `target_boundaries` is the number of rims the removal
 * is to leave (2 before a stitch), 0 or less for whatever it leaves. A copy if the regions
 * hold no vertex. */
int32_t mm_remove_labeled_points_from_mesh(const mm_labeled_mesh *labeled, const char *const *region_keys,
                                           size_t region_key_count, int32_t target_boundaries,
                                           mm_labeled_mesh **out);
/* remove_branch: the mesh and the centerline without a side branch and everything that
 * grows out of it. The other branches keep their ids. */
int32_t mm_remove_branch(const mm_labeled_mesh *labeled, const mm_centerline *centerline, uint32_t branch_id,
                         int32_t fill_hole, mm_labeled_mesh **out, mm_centerline **out_centerline);

/* ---- The vessel tree ---------------------------------------------------------------- */

/* The cross sections ("slices") of the aorta and of every branch of the coronaries, and
 * the reference points a pullback is placed by. */
typedef struct mm_vessel_tree mm_vessel_tree;

/* discretize_vessel_tree: the mesh needs its branch labels. In Python step_size is 1.0 and
 * n_points 100. */
int32_t mm_discretize_vessel_tree(const mm_centerline *ao_cl, const mm_centerline *rca_cl,
                                  const mm_centerline *lca_cl, const mm_labeled_mesh *labeled, double step_size,
                                  int64_t n_points, mm_vessel_tree **out);
int32_t mm_vessel_tree_clone(const mm_vessel_tree *tree, mm_vessel_tree **out);
void mm_vessel_tree_free(mm_vessel_tree *tree);

/* Takes a branch of a coronary out of the tree, in place. The reference points are those
 * of before until mm_vessel_tree_calculate_ref_pts is called. */
int32_t mm_vessel_tree_remove_branch(mm_vessel_tree *tree, int32_t vessel, uint32_t branch_id);
int32_t mm_vessel_tree_calculate_ref_pts(mm_vessel_tree *tree);
/* sync_tree_to_mesh: moves the slices along with the mesh they were cut from, in place.
 * old_vertices is that mesh and new_vertices the same vertices where they are now. In
 * Python k is 4. */
int32_t mm_sync_tree_to_mesh(mm_vessel_tree *tree, const double *old_vertices, const double *new_vertices,
                             size_t vertex_count, int64_t k);

/* The ids of the branches of a vessel, ascending. The aorta has one, 0. */
int32_t mm_vessel_tree_branch_ids(const mm_vessel_tree *tree, int32_t vessel, mm_ints *out);
/* The slices of the aorta or of one branch from proximal to distal: the points of all of
 * them one after the other, how many each has, and the centerline point each was cut at. */
int32_t mm_vessel_tree_slices(const mm_vessel_tree *tree, int32_t vessel, uint32_t branch_id, mm_points *out_points,
                              mm_ints *out_counts, mm_points *out_centres);

/* Three points that place a pullback: main_ref lies towards the vessel the branch leaves,
 * the others a quarter of the ring to either side, seen from proximal to distal. */
typedef struct mm_reference_triplet {
    double main_ref[3];
    double counter_clock_ref[3];
    double clock_ref[3];
} mm_reference_triplet;

typedef struct mm_tree_branch {
    int32_t has_parent; /* 0 for the main vessel */
    uint32_t parent_branch;
    size_t parent_slice; /* the slice of the parent nearest the start of this branch */
    int32_t has_ostium;
    mm_reference_triplet ostium; /* at the start of the branch */
    size_t bifurcation_count;    /* how many branches leave this one */
} mm_tree_branch;

int32_t mm_vessel_tree_branch(const mm_vessel_tree *tree, int32_t vessel, uint32_t branch_id, mm_tree_branch *out);
/* The reference points on a branch where the index-th of its child branches leaves it, the
 * children being in the order of their ids, and the id of that child. */
int32_t mm_vessel_tree_bifurcation(const mm_vessel_tree *tree, int32_t vessel, uint32_t branch_id, size_t index,
                                   uint32_t *out_child, mm_reference_triplet *out);

/* ---- Cutting ------------------------------------------------------------------------ */

#define MM_KEEP_LARGER 0
#define MM_KEEP_PROXIMAL 1
#define MM_KEEP_DISTAL 2

/* cut_at_slice: cuts the mesh and the centerline of a vessel at the plane of a slice of
 * the tree and closes the cut with a flat cap. The mesh needs no labels. slice_idx counts
 * from the distal end when negative, branch_id is not used for the aorta. In Python
 * search_radius_factor is 2.0 and snap_fraction 0.2. out_cap is the cap as a mesh of its
 * own, facing away from the kept mesh. */
int32_t mm_cut_at_slice(const mm_labeled_mesh *labeled, const mm_vessel_tree *tree, const mm_centerline *centerline,
                        int32_t vessel, int64_t slice_idx, uint32_t branch_id, int32_t keep,
                        double search_radius_factor, double snap_fraction, mm_labeled_mesh **out,
                        mm_centerline **out_centerline, mm_mesh *out_cap);

/* ---- Scaling ------------------------------------------------------------------------ */

typedef struct mm_branch_vertices {
    uint32_t branch_id;
    const int32_t *vertices;
    size_t count;
} mm_branch_vertices;

/* scale_region_centerline_morphing: where the vertices of a mesh are after those of
 * `region` moved radius_adjustment_mm away from the centerline (towards it if negative).
 * With `branches`, each of them moves around its own branch. `out` holds all vertices of
 * the mesh, in their order. */
int32_t mm_scale_region_centerline_morphing(const double *mesh_vertices, size_t vertex_count, const int32_t *region,
                                            size_t region_count, const mm_centerline *centerline,
                                            double radius_adjustment_mm, const mm_branch_vertices *branches,
                                            size_t branch_count, mm_points *out);
/* find_distal_and_proximal_scaling: the mesh needs "anomalous_points". In Python
 * dist_range is 3 and prox_range 2. */
int32_t mm_find_distal_and_proximal_scaling(const mm_geometry *frames, const mm_centerline *centerline,
                                            const mm_labeled_mesh *labeled, int64_t dist_range, int64_t prox_range,
                                            double *out_proximal, double *out_distal);
/* find_aorta_scaling: `vessel` names the coronary whose "..._removed_points" are used.
 * With MM_ANY_VESSEL it is the one that has such vertices, and an error if both have. */
int32_t mm_find_aorta_scaling(const mm_geometry *frames, const mm_centerline *cl_aorta,
                              const mm_labeled_mesh *labeled, int32_t vessel, double *out);

/* ---- The stitch --------------------------------------------------------------------- */

/* In place of a slice: there is none, or the stitch is to find it. */
#define MM_NO_SLICE INT64_MIN
/* Whether the proximal rim is the ostium: the stitch decides from the rim. */
#define MM_DECIDE (-1)

typedef struct mm_branch_key {
    int32_t vessel;
    uint32_t branch_id;
} mm_branch_key;

/* The branch a rim of the opening lies on, and the slice the stitch would cut it at:
 * MM_NO_SLICE if none has the whole rim on the opening's side. */
typedef struct mm_end_target {
    int32_t vessel;
    uint32_t branch_id;
    int64_t slice;
} mm_end_target;

typedef struct mm_cut_targets {
    mm_end_target distal;
    int32_t has_proximal; /* 0 if the proximal rim is the ostium, which is not cut */
    mm_end_target proximal;
    mm_branch_key *side_branches; /* those the stitch would try to connect again */
    size_t side_branch_count;
} mm_cut_targets;

/* stitch_cut_targets: what a stitch with a tree would cut, to choose its slices before
 * stitching. proximal_is_ostium is 1, 0 or MM_DECIDE. */
int32_t mm_stitch_cut_targets(const mm_geometry *iv_mesh, const mm_labeled_mesh *labeled, const mm_vessel_tree *tree,
                              int32_t proximal_is_ostium, mm_cut_targets *out);
void mm_cut_targets_free(mm_cut_targets *targets);

typedef struct mm_stitch_settings {
    size_t n_points_iv_cont;
    int32_t prox_highest_z; /* 1 for prox_start_mode="highest_z", 0 for "nearest_iv" */
    int32_t dist_highest_z;
    int32_t proximal_is_ostium; /* 1, 0 or MM_DECIDE */
    double clamp_overshoot;
    double boundary_point_ratio;
    double fillet_bulge;
    size_t fillet_layers;
    size_t seam_points_a;
    size_t seam_points_b;
    int64_t proximal_cut_slice; /* MM_NO_SLICE lets the stitch find it. Only with a tree */
    int64_t distal_cut_slice;
} mm_stitch_settings;

/* The settings stitch_ccta_to_intravascular has in Python when none are given. */
void mm_stitch_settings_init(mm_stitch_settings *settings);

typedef struct mm_branch_slice {
    int32_t vessel;
    uint32_t branch_id;
    int64_t slice;
} mm_branch_slice;

/* What a stitch made. */
typedef struct mm_stitched mm_stitched;

/* stitch_ccta_to_intravascular: joins the aligned pullback iv_mesh into the mesh its
 * segment was removed from (mm_remove_labeled_points_from_mesh with two rims).
 * With `tree`, the tree of the mesh before the removal, the rims are cut clean at slices
 * of it and the side branches that left the removed segment are connected to the wall of
 * the pullback; centerline_rca and centerline_lca are then the whole centerlines the tree
 * was made with, and branch_cut_slices may name the slice for a side branch. Without a
 * tree (null) these are not used. `settings` may be null. */
int32_t mm_stitch_ccta_to_intravascular(const mm_geometry *iv_mesh, const mm_labeled_mesh *labeled,
                                        const mm_vessel_tree *tree, const mm_centerline *centerline_rca,
                                        const mm_centerline *centerline_lca, const mm_stitch_settings *settings,
                                        const mm_branch_slice *branch_cut_slices, size_t branch_cut_slice_count,
                                        mm_stitched **out);
void mm_stitched_free(mm_stitched *stitched);

/* results["mesh"] after a stitch. */
int32_t mm_stitched_mesh(const mm_stitched *stitched, mm_mesh *out);
/* The stitched mesh with the labels of the mesh it was made from: a vertex that is still
 * at its place keeps its regions and its branch. The points of the pullback's lumen become
 * "anomalous_points" and join the region of `vessel`, the coronary the pullback lies in.
 * It has no rims. */
int32_t mm_stitched_labeled_mesh(const mm_stitched *stitched, int32_t vessel, mm_labeled_mesh **out);

#define MM_PROXIMAL 0
#define MM_DISTAL 1

/* The slice an end was cut clean at, MM_NO_SLICE if it was not cut. */
int32_t mm_stitched_clean_end(const mm_stitched *stitched, int32_t end, int64_t *out);
/* The side branches that were connected again, and the slice each was cut at. */
int32_t mm_stitched_reconnected_count(const mm_stitched *stitched, size_t *out);
int32_t mm_stitched_reconnected(const mm_stitched *stitched, size_t index, mm_branch_slice *out);
/* Those that were left loose, and why. The reason is freed with mm_string_free. */
int32_t mm_stitched_not_reconnected_count(const mm_stitched *stitched, size_t *out);
int32_t mm_stitched_not_reconnected(const mm_stitched *stitched, size_t index, mm_branch_key *out,
                                    char **out_reason);

#define MM_PROX_BOUNDARY_POINTS 0 /* the ring stitched at the proximal end, in order */
#define MM_DIST_BOUNDARY_POINTS 1
#define MM_IV_POINTS 2      /* the points of the pullback's lumen in the stitched mesh */
#define MM_DROPPED_POINTS 3 /* where the vertices were that connecting side branches removed or moved */

int32_t mm_stitched_points(const mm_stitched *stitched, int32_t which, mm_points *out);

#define MM_PART_CCTA 0
#define MM_PART_PROX_PATCH 1
#define MM_PART_DIST_PATCH 2
#define MM_PART_IV_WALL 3

/* stitch_parts: one of the surfaces that were merged into the stitched mesh, and the
 * strips that bridge a side branch to the wall of the pullback. */
int32_t mm_stitched_part(const mm_stitched *stitched, int32_t part, mm_mesh *out);
int32_t mm_stitched_bridge_count(const mm_stitched *stitched, size_t *out);
int32_t mm_stitched_bridge(const mm_stitched *stitched, size_t index, mm_mesh *out);

/* fix_and_remesh_stitched_mesh: repairs the mesh and remeshes it to triangles of one size.
 * target_edge_length_mm 0 or less takes the 25th percentile of the edge lengths of the
 * mesh. What it does goes to the message handler (verbose=True in Python). */
int32_t mm_fix_and_remesh_stitched_mesh(const mm_mesh_view *mesh, double target_edge_length_mm,
                                        int64_t remesh_iterations, mm_mesh *out);

#ifdef __cplusplus
}
#endif

#endif /* MULTIMODARS_H */
