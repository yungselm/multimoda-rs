//! The interface as C uses it: every test goes through the exported functions, and what
//! they hand back is compared with what the core gives when it is called directly.

use super::*;
use multimodars::ccta::centerline_prep::{load_centerline, prepare_centerline, PrepareSettings};
use multimodars::ccta::discretizing::SurfaceMesh;
use multimodars::ccta::labeled_mesh::region;
use multimodars::ccta::labeling::{self, CoronarySettings, LabelSettings};
use multimodars::report::Silent;
use multimodars::types::native::{Centerline, CenterlinePoint, ContourPoint};
use std::ffi::{c_char, c_void, CStr, CString};
use std::path::{Path, PathBuf};
use std::ptr::{null, null_mut};

fn last_error() -> String {
    unsafe { CStr::from_ptr(mm_last_error()) }
        .to_string_lossy()
        .into_owned()
}

/// The call did what it was asked.
#[track_caller]
fn ok(status: i32) {
    assert_eq!(status, MM_OK, "{}", last_error());
}

fn c(text: &str) -> CString {
    CString::new(text).unwrap()
}

fn no_ints() -> MmInts {
    MmInts {
        data: null_mut(),
        count: 0,
    }
}

fn no_points() -> MmPoints {
    MmPoints {
        data: null_mut(),
        count: 0,
    }
}

fn no_mesh() -> MmMesh {
    MmMesh {
        vertices: null_mut(),
        vertex_count: 0,
        faces: null_mut(),
        face_count: 0,
    }
}

/// What the library returned, copied, and its memory given back.
unsafe fn ints(mut out: MmInts) -> Vec<i32> {
    let copy = slice(out.data.cast_const(), out.count, "ints")
        .ok()
        .unwrap()
        .to_vec();
    mm_ints_free(&mut out);
    assert!(out.data.is_null() && out.count == 0);
    copy
}

unsafe fn points(mut out: MmPoints) -> Vec<[f64; 3]> {
    let copy = arrays::points(out.data.cast_const(), out.count, "points")
        .ok()
        .unwrap()
        .to_vec();
    mm_points_free(&mut out);
    assert!(out.data.is_null() && out.count == 0);
    copy
}

unsafe fn mesh(mut out: MmMesh) -> SurfaceMesh {
    let view = MmMeshView {
        vertices: out.vertices,
        vertex_count: out.vertex_count,
        faces: out.faces,
        face_count: out.face_count,
    };
    let copy = arrays::surface(&view).ok().unwrap();
    mm_mesh_free(&mut out);
    assert!(out.vertices.is_null() && out.faces.is_null());
    copy
}

unsafe fn string(out: *mut c_char) -> String {
    let copy = CStr::from_ptr(out).to_str().unwrap().to_string();
    mm_string_free(out);
    copy
}

/// A mesh of the caller: its numbers, and the view that points at them.
struct CallerMesh {
    vertices: Vec<f64>,
    faces: Vec<i32>,
}

impl CallerMesh {
    fn new(mesh: &SurfaceMesh) -> Self {
        Self {
            vertices: mesh.vertices.iter().flat_map(|v| [v.x, v.y, v.z]).collect(),
            faces: mesh.faces.iter().flatten().map(|&v| v as i32).collect(),
        }
    }

    fn view(&self) -> MmMeshView {
        MmMeshView {
            vertices: self.vertices.as_ptr(),
            vertex_count: self.vertices.len() / 3,
            faces: self.faces.as_ptr(),
            face_count: self.faces.len() / 3,
        }
    }
}

fn tetrahedron() -> CallerMesh {
    CallerMesh {
        vertices: vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        faces: vec![0, 2, 1, 0, 1, 3, 1, 2, 3, 0, 3, 2],
    }
}

/// Eleven points one millimetre apart up the z axis.
fn straight_line() -> Vec<f64> {
    (0..=10).flat_map(|z| [0.0, 0.0, f64::from(z)]).collect()
}

#[test]
fn version_is_that_of_the_package() {
    let version = unsafe { CStr::from_ptr(mm_version()) };
    assert_eq!(version.to_str().unwrap(), env!("CARGO_PKG_VERSION"));
}

#[test]
fn failure_says_why_and_writes_nothing() {
    unsafe {
        let mut out: *mut MmCenterline = null_mut();
        let name = c("RCA");
        let missing = c("/no/such/folder/centerline.vtp");
        assert_eq!(
            mm_load_centerline(missing.as_ptr(), name.as_ptr(), &mut out),
            MM_ERROR
        );
        assert!(last_error().contains("/no/such/folder/centerline.vtp"));
        assert!(out.is_null());

        assert_eq!(
            mm_load_centerline(null(), name.as_ptr(), &mut out),
            MM_INVALID_ARGUMENT
        );
        assert_eq!(last_error(), "path is null");
        assert_eq!(
            mm_load_centerline(missing.as_ptr(), name.as_ptr(), null_mut()),
            MM_INVALID_ARGUMENT
        );
        assert_eq!(last_error(), "out is null");

        // Freeing nothing is allowed.
        mm_centerline_free(null_mut());
        mm_points_free(null_mut());
        mm_string_free(null_mut());
    }
}

#[test]
fn panic_is_caught_and_reported() {
    let status = guard(|| panic!("a bug"));
    assert_eq!(status, MM_PANIC);
    assert_eq!(last_error(), "multimodars panicked: a bug");
}

#[test]
fn centerline_is_built_read_written_and_read_again() {
    unsafe {
        let line = straight_line();
        let mut centerline: *mut MmCenterline = null_mut();
        ok(mm_centerline_from_points(
            line.as_ptr(),
            11,
            0,
            &mut centerline,
        ));

        let mut ids = no_ints();
        ok(mm_centerline_branch_ids(centerline, &mut ids));
        assert_eq!(ints(ids), vec![0]);
        let mut branch = no_points();
        ok(mm_centerline_branch_points(centerline, 0, &mut branch));
        assert_eq!(points(branch).concat(), line);
        let mut none = no_points();
        ok(mm_centerline_branch_points(centerline, 4, &mut none));
        assert!(points(none).is_empty());

        let mut description: *mut c_char = null_mut();
        ok(mm_centerline_description(centerline, &mut description));
        assert_eq!(
            string(description),
            "Centerline(len=11, spacing=1.00 mm, branches=1)"
        );

        // A straight line turns nowhere.
        let mut sharp = no_ints();
        ok(mm_centerline_find_sharp_angles(
            centerline, 0, 0.5, &mut sharp,
        ));
        assert!(ints(sharp).is_empty());

        let mut alone: *mut MmCenterline = null_mut();
        ok(mm_centerline_get_branch(centerline, 0, 0, &mut alone));
        assert_eq!((*alone).0, (*centerline).0);
        mm_centerline_free(alone);
        let mut missing: *mut MmCenterline = null_mut();
        assert_eq!(
            mm_centerline_get_branch(centerline, 3, 0, &mut missing),
            MM_ERROR
        );
        assert_eq!(last_error(), "branch_id 3 not found in centerline");
        assert_eq!(
            mm_centerline_get_branch(centerline, 3, 1, &mut missing),
            MM_ERROR
        );
        assert_eq!(last_error(), "centerline has no branch 3");
        assert!(missing.is_null());

        // Split in the middle there are two branches, merged again there is one.
        let mut split: *mut MmCenterline = null_mut();
        ok(mm_centerline_split_branch(centerline, 0, 5, &mut split));
        let mut ids = no_ints();
        ok(mm_centerline_branch_ids(split, &mut ids));
        assert_eq!(ints(ids), vec![0, 1]);
        let mut merged: *mut MmCenterline = null_mut();
        ok(mm_centerline_merge_branches(split, 0, 1, &mut merged));
        let mut ids = no_ints();
        ok(mm_centerline_branch_ids(merged, &mut ids));
        assert_eq!(ints(ids), vec![0]);
        // Points are counted within their branch: the bend of the second branch is its own
        // point 2, and that is where it can be split. In the core it is point 8 of all.
        {
            let bent = [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [3.0, 0.0, 0.0],
                [4.0, 0.0, 0.0],
                [5.0, 0.0, 0.0],
            ];
            let side = [
                [2.0, 0.0, 0.0],
                [2.0, 1.0, 0.0],
                [2.0, 2.0, 0.0],
                [3.0, 2.0, 0.0],
            ];
            let point = |at: &[f64; 3], branch_id| CenterlinePoint {
                contour_point: ContourPoint {
                    frame_index: 0,
                    point_index: 0,
                    x: at[0],
                    y: at[1],
                    z: at[2],
                    aortic: false,
                },
                tangent: nalgebra::Vector3::zeros(),
                radius: 0.0,
                branch_id,
            };
            let two = boxed(MmCenterline(Centerline {
                points: bent
                    .iter()
                    .map(|at| point(at, 0))
                    .chain(side.iter().map(|at| point(at, 1)))
                    .collect(),
                branch_start_indices: vec![0, bent.len()],
            }));
            let mut sharp = no_ints();
            ok(mm_centerline_find_sharp_angles(two, 1, -0.5, &mut sharp));
            assert_eq!(ints(sharp), vec![2]);
            assert_eq!((*two).0.find_sharp_angles(1, -0.5), vec![8]);
            let mut split: *mut MmCenterline = null_mut();
            ok(mm_centerline_split_branch(two, 1, 2, &mut split));
            let mut ids = no_ints();
            ok(mm_centerline_branch_ids(split, &mut ids));
            assert_eq!(ints(ids), vec![0, 1, 2]);
            let mut end = no_points();
            ok(mm_centerline_branch_points(split, 2, &mut end));
            assert_eq!(points(end), vec![[2.0, 2.0, 0.0], [3.0, 2.0, 0.0]]);
            mm_centerline_free(split);
            // Beyond the branch nothing is split.
            let mut same: *mut MmCenterline = null_mut();
            ok(mm_centerline_split_branch(two, 1, 4, &mut same));
            assert_eq!((*same).0, (*two).0);
            mm_centerline_free(same);
            mm_centerline_free(two);
        }
        assert_eq!(
            mm_centerline_split_branch(centerline, 0, -1, &mut missing),
            MM_INVALID_ARGUMENT
        );
        assert_eq!(last_error(), "point_index cannot be negative, got -1");
        mm_centerline_free(split);
        mm_centerline_free(merged);

        // What is written is what is read.
        let folder = std::env::temp_dir().join(format!("multimodars-capi-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let path = folder.join("line.vtp");
        let c_path = c(path.to_str().unwrap());
        ok(mm_write_centerline_vtp(centerline, c_path.as_ptr()));
        let mut read: *mut MmCenterline = null_mut();
        let name = c("line");
        ok(mm_load_centerline(
            c_path.as_ptr(),
            name.as_ptr(),
            &mut read,
        ));
        let mut branch = no_points();
        ok(mm_centerline_branch_points(read, 0, &mut branch));
        assert_eq!(points(branch).concat(), line);
        mm_centerline_free(read);
        std::fs::remove_dir_all(&folder).unwrap();

        mm_centerline_free(centerline);
    }
}

#[test]
fn labelled_mesh_keeps_what_it_is_given() {
    unsafe {
        let caller = tetrahedron();
        let mut labeled: *mut MmLabeledMesh = null_mut();
        ok(mm_labeled_mesh_new(&caller.view(), &mut labeled));

        let aorta = c("aorta_points");
        let given = [3, 0, 3, 1];
        ok(mm_labeled_mesh_set_region(
            labeled,
            aorta.as_ptr(),
            given.as_ptr(),
            given.len(),
        ));
        let empty = c("rca_points");
        ok(mm_labeled_mesh_set_region(
            labeled,
            empty.as_ptr(),
            null(),
            0,
        ));
        let branch = [2, 1];
        ok(mm_labeled_mesh_set_branch(
            labeled,
            MM_LCA,
            4,
            branch.as_ptr(),
            2,
        ));
        let rim = [2, 0, 1];
        ok(mm_labeled_mesh_add_rim(labeled, rim.as_ptr(), 3));

        // A region is a set of vertices, a rim a walk.
        let mut region = no_ints();
        ok(mm_labeled_mesh_region(labeled, aorta.as_ptr(), &mut region));
        assert_eq!(ints(region), vec![0, 1, 3]);
        let mut count = 0;
        ok(mm_labeled_mesh_region_count(labeled, &mut count));
        assert_eq!(count, 2);
        let mut name: *mut c_char = null_mut();
        ok(mm_labeled_mesh_region_name(labeled, 1, &mut name));
        assert_eq!(string(name), "rca_points");
        let (mut has_empty, mut has_none) = (-1, -1);
        ok(mm_labeled_mesh_has_region(
            labeled,
            empty.as_ptr(),
            &mut has_empty,
        ));
        let unknown = c("lca_points");
        ok(mm_labeled_mesh_has_region(
            labeled,
            unknown.as_ptr(),
            &mut has_none,
        ));
        assert_eq!((has_empty, has_none), (1, 0));
        let mut region = no_ints();
        ok(mm_labeled_mesh_region(
            labeled,
            unknown.as_ptr(),
            &mut region,
        ));
        assert!(ints(region).is_empty());

        let mut ids = no_ints();
        ok(mm_labeled_mesh_branch_ids(labeled, MM_LCA, &mut ids));
        assert_eq!(ints(ids), vec![4]);
        let mut ids = no_ints();
        ok(mm_labeled_mesh_branch_ids(labeled, MM_RCA, &mut ids));
        assert!(ints(ids).is_empty());
        let mut of_branch = no_ints();
        ok(mm_labeled_mesh_branch(labeled, MM_LCA, 4, &mut of_branch));
        assert_eq!(ints(of_branch), vec![1, 2]);
        let mut count = 0;
        ok(mm_labeled_mesh_rim_count(labeled, &mut count));
        assert_eq!(count, 1);
        let mut walked = no_ints();
        ok(mm_labeled_mesh_rim(labeled, 0, &mut walked));
        assert_eq!(ints(walked), vec![2, 0, 1]);

        let mut out = no_mesh();
        ok(mm_labeled_mesh_mesh(labeled, &mut out));
        let read = CallerMesh::new(&mesh(out));
        assert_eq!(
            (read.vertices, read.faces),
            (caller.vertices.clone(), caller.faces.clone())
        );

        // What does not fit the mesh is refused, and nothing is changed by it.
        let beyond = [1, 4];
        assert_eq!(
            mm_labeled_mesh_set_region(labeled, aorta.as_ptr(), beyond.as_ptr(), 2),
            MM_INVALID_ARGUMENT
        );
        assert_eq!(
            last_error(),
            "the region names vertex 4, the mesh has 4 vertices"
        );
        assert_eq!(
            mm_labeled_mesh_set_branch(labeled, MM_AORTA, 0, branch.as_ptr(), 2),
            MM_INVALID_ARGUMENT
        );
        assert_eq!(last_error(), "vessel must be MM_RCA or MM_LCA, got 0");
        let mut walked = no_ints();
        assert_eq!(
            mm_labeled_mesh_rim(labeled, 1, &mut walked),
            MM_INVALID_ARGUMENT
        );
        let mut region = no_ints();
        ok(mm_labeled_mesh_region(labeled, aorta.as_ptr(), &mut region));
        assert_eq!(ints(region), vec![0, 1, 3]);

        let bad = CallerMesh {
            vertices: caller.vertices.clone(),
            faces: vec![0, 1, 7],
        };
        let mut refused: *mut MmLabeledMesh = null_mut();
        assert_eq!(
            mm_labeled_mesh_new(&bad.view(), &mut refused),
            MM_INVALID_ARGUMENT
        );
        assert_eq!(
            last_error(),
            "a face names vertex 7, the mesh has 4 vertices"
        );
        assert!(refused.is_null());

        mm_labeled_mesh_free(labeled);
    }
}

/// Keeps every message it is handed, with its level.
unsafe extern "C" fn keep(level: i32, message: *const c_char, user_data: *mut c_void) {
    let kept = &mut *user_data.cast::<Vec<(i32, String)>>();
    kept.push((level, CStr::from_ptr(message).to_str().unwrap().to_string()));
}

#[test]
fn messages_go_to_the_handler_of_the_thread() {
    unsafe {
        let mut kept: Vec<(i32, String)> = Vec::new();
        mm_set_message_handler(Some(keep), (&mut kept as *mut Vec<(i32, String)>).cast());

        let line = straight_line();
        let mut centerline: *mut MmCenterline = null_mut();
        ok(mm_centerline_from_points(
            line.as_ptr(),
            11,
            0,
            &mut centerline,
        ));
        let caller = tetrahedron();
        let mut labeled: *mut MmLabeledMesh = null_mut();
        // Whether a tetrahedron can be labelled or not, it is said first how large it is.
        mm_label_geometry(
            &caller.view(),
            centerline,
            centerline,
            centerline,
            null(),
            &mut labeled,
        );
        mm_labeled_mesh_free(labeled);
        mm_centerline_free(centerline);
        mm_set_message_handler(None, null_mut());

        assert_eq!(
            kept.first(),
            Some(&(
                MM_INFO,
                "Using provided mesh: 4 vertices, 4 faces".to_string()
            ))
        );
    }
}

// ---------------------------------------------------------------------------
// A whole case
// ---------------------------------------------------------------------------

fn example_data() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/data")
}

fn prepared(
    name: &str,
    file: &str,
    reference: Option<&Centerline>,
    rm_start_mm: f64,
) -> Centerline {
    let loaded = load_centerline(&example_data().join(file), name, &mut Silent).unwrap();
    let settings = PrepareSettings {
        spacing_mm: Some(1.0),
        rm_start_mm,
        ..PrepareSettings::default()
    };
    prepare_centerline(&loaded, reference, &settings)
}

unsafe fn prepared_through_c(
    name: &str,
    file: &str,
    reference: *const MmCenterline,
    rm_start_mm: f64,
) -> *mut MmCenterline {
    let path = c(example_data().join(file).to_str().unwrap());
    let name = c(name);
    let mut loaded: *mut MmCenterline = null_mut();
    ok(mm_load_centerline(
        path.as_ptr(),
        name.as_ptr(),
        &mut loaded,
    ));
    let mut settings = std::mem::zeroed::<MmPrepareSettings>();
    mm_prepare_settings_init(&mut settings);
    assert_eq!(
        (
            settings.spacing_mm,
            settings.branch_spacing_tolerance,
            settings.smooth_sigma
        ),
        (0.0, 2.0, 2.5)
    );
    settings.spacing_mm = 1.0;
    settings.rm_start_mm = rm_start_mm;
    let mut out: *mut MmCenterline = null_mut();
    ok(mm_prepare_centerline(
        loaded, reference, &settings, &mut out,
    ));
    mm_centerline_free(loaded);
    out
}

unsafe fn region_of(labeled: *const MmLabeledMesh, name: &str) -> Vec<i32> {
    let name = c(name);
    let mut out = no_ints();
    ok(mm_labeled_mesh_region(labeled, name.as_ptr(), &mut out));
    ints(out)
}

/// The fusion of the example case, step by step as HolOrama goes through it: centerlines,
/// labels, tree, pullback, alignment, overlap, scaling, removal, stitch, remesh and a cut.
#[test]
fn whole_case_goes_through_the_interface() {
    let data = example_data();
    if !data.join("NARCO_119.stl").exists() || !data.join("ivus_rest").exists() {
        eprintln!("skipped: the example data is not there");
        return;
    }
    unsafe {
        let mut kept: Vec<(i32, String)> = Vec::new();
        mm_set_message_handler(Some(keep), (&mut kept as *mut Vec<(i32, String)>).cast());

        // ---- Centerlines: the same as the core prepares them.
        let ao = prepared_through_c("Aorta", "ao_cl.vtp", null(), 0.0);
        let rca = prepared_through_c("RCA", "rca_cl.vtp", ao, 5.0);
        let lca = prepared_through_c("LCA", "lca_cl.vtp", ao, 5.0);
        let core_ao = prepared("Aorta", "ao_cl.vtp", None, 0.0);
        let core_rca = prepared("RCA", "rca_cl.vtp", Some(&core_ao), 5.0);
        let core_lca = prepared("LCA", "lca_cl.vtp", Some(&core_ao), 5.0);
        assert_eq!((*ao).0, core_ao);
        assert_eq!((*rca).0, core_rca);
        assert_eq!((*lca).0, core_lca);

        // ---- Labels.
        let surface = labeling::read_ccta_mesh(&data.join("NARCO_119.stl"), &mut Silent).unwrap();
        let caller = CallerMesh::new(&surface);
        let mut settings = std::mem::zeroed::<MmLabelSettings>();
        mm_label_settings_init(&mut settings);
        settings.acute_takeoff_rca = 1;
        settings.bounding_sphere_radius_mm_rca = 3.5;
        settings.bounding_sphere_radius_mm_lca = 3.5;
        settings.range_mm_takeoff_lca = 40.0;
        let mut labeled: *mut MmLabeledMesh = null_mut();
        ok(mm_label_geometry(
            &caller.view(),
            ao,
            rca,
            lca,
            &settings,
            &mut labeled,
        ));
        let core_settings = LabelSettings {
            rca: CoronarySettings {
                sphere_radius_mm: 3.5,
                acute_takeoff: true,
                takeoff_range_mm: 60.0,
            },
            lca: CoronarySettings {
                sphere_radius_mm: 3.5,
                acute_takeoff: false,
                takeoff_range_mm: 40.0,
            },
            step_size_mm: 1.0,
            tolerance: 1e-6,
        };
        let mut core_labeled = labeling::label_geometry(
            surface.clone(),
            &core_ao,
            &core_rca,
            &core_lca,
            &core_settings,
            &mut Silent,
        )
        .unwrap();
        assert_eq!((*labeled).0, core_labeled);
        assert!(kept
            .iter()
            .any(|(level, message)| *level == MM_INFO
                && message.starts_with("Using provided mesh: ")));
        assert!(!region_of(labeled, "rca_removed_points").is_empty());

        ok(mm_label_branches(rca, labeled, MM_RCA, 3.0));
        ok(mm_label_branches(lca, labeled, MM_ANY_VESSEL, 3.0));
        labeling::label_branches_pair(&mut core_labeled, &core_rca, &core_lca, 3.0, &mut Silent)
            .unwrap();
        assert_eq!((*labeled).0, core_labeled);
        let mut branch_ids = no_ints();
        ok(mm_labeled_mesh_branch_ids(labeled, MM_RCA, &mut branch_ids));
        let rca_branches = ints(branch_ids);
        assert_eq!(rca_branches[0], 0);

        // ---- The tree.
        let mut tree: *mut MmVesselTree = null_mut();
        ok(mm_discretize_vessel_tree(
            ao, rca, lca, labeled, 1.0, 100, &mut tree,
        ));
        let mut ids = no_ints();
        ok(mm_vessel_tree_branch_ids(tree, MM_AORTA, &mut ids));
        assert_eq!(ints(ids), vec![0]);
        let mut ids = no_ints();
        ok(mm_vessel_tree_branch_ids(tree, MM_RCA, &mut ids));
        assert_eq!(ints(ids), rca_branches);
        let (mut slice_points, mut counts, mut centres) = (no_points(), no_ints(), no_points());
        ok(mm_vessel_tree_slices(
            tree,
            MM_RCA,
            0,
            &mut slice_points,
            &mut counts,
            &mut centres,
        ));
        let (slice_points, counts, centres) = (points(slice_points), ints(counts), points(centres));
        assert_eq!(counts.len(), (&(*tree).0.rca)[&0].contours.len());
        assert_eq!(centres.len(), counts.len());
        assert!(counts.iter().all(|&n| n == 100));
        assert_eq!(slice_points.len(), 100 * counts.len());
        let mut main = std::mem::zeroed::<MmTreeBranch>();
        ok(mm_vessel_tree_branch(tree, MM_RCA, 0, &mut main));
        assert_eq!((main.has_parent, main.has_ostium), (0, 1));
        assert_eq!(
            main.bifurcation_count,
            (&(*tree).0.rca)[&0].bifurcations.len()
        );
        if main.bifurcation_count > 0 {
            let mut child = 0;
            let mut at = MmReferenceTriplet::default();
            ok(mm_vessel_tree_bifurcation(
                tree, MM_RCA, 0, 0, &mut child, &mut at,
            ));
            let mut of_child = std::mem::zeroed::<MmTreeBranch>();
            ok(mm_vessel_tree_branch(tree, MM_RCA, child, &mut of_child));
            assert_eq!((of_child.has_parent, of_child.parent_branch), (1, 0));
        }
        let mut none = std::mem::zeroed::<MmTreeBranch>();
        assert_eq!(
            mm_vessel_tree_branch(tree, MM_RCA, 99, &mut none),
            MM_INVALID_ARGUMENT
        );
        assert_eq!(last_error(), "the tree has no branch 99 of the RCA");

        // ---- The pullback, both phases.
        let folder = c(data.join("ivus_rest").to_str().unwrap());
        let (a, b) = (c("a"), c("b"));
        let mut loading = std::mem::zeroed::<MmPullbackSettings>();
        mm_pullback_settings_init(&mut loading);
        loading.sample_size = 500;
        let mut pair: *mut MmGeometryPair = null_mut();
        ok(mm_from_file_singlepair(
            folder.as_ptr(),
            a.as_ptr(),
            b.as_ptr(),
            &loading,
            -1,
            -1,
            &mut pair,
        ));
        let mut diastole: *mut MmGeometry = null_mut();
        ok(mm_geometry_pair_geom_a(pair, &mut diastole));
        let mut frame_count = 0;
        ok(mm_geometry_frame_count(diastole, &mut frame_count));
        assert!(frame_count > 10);
        let mut references = no_ints();
        ok(mm_geometry_reference_frames(diastole, &mut references));
        let references = ints(references);
        assert!(!references.is_empty());
        let mut master = 0;
        ok(mm_geometry_master_reference(diastole, &mut master));
        assert_eq!(master, i64::from(references[0]));
        assert_eq!(
            mm_geometry_set_master_reference(diastole, 100_000),
            MM_ERROR
        );
        ok(mm_geometry_set_master_reference(diastole, master));
        // A geometry takes the place of one of a pair, the other one stays what it was.
        {
            let mut other: *mut MmGeometryPair = null_mut();
            ok(mm_geometry_pair_clone(pair, &mut other));
            let last = *references.last().unwrap();
            ok(mm_geometry_set_master_reference(diastole, i64::from(last)));
            ok(mm_geometry_pair_set_geom_a(other, diastole));
            assert_eq!((*other).0.geom_a.master_reference, Some(last as u32));
            assert_eq!((*other).0.geom_a.frames, (*diastole).0.frames);
            assert_eq!((*other).0.geom_b.frames, (*pair).0.geom_b.frames);
            ok(mm_geometry_pair_set_geom_b(other, diastole));
            assert_eq!((*other).0.geom_b.frames, (*diastole).0.frames);
            assert_eq!(
                mm_geometry_pair_set_geom_a(other, null()),
                MM_INVALID_ARGUMENT
            );
            mm_geometry_pair_free(other);
            ok(mm_geometry_set_master_reference(diastole, master));
        }
        let mut frame = std::mem::zeroed::<MmFrame>();
        ok(mm_geometry_frame(diastole, 0, &mut frame));
        let mut lumen = no_points();
        ok(mm_geometry_frame_contour(diastole, 0, MM_LUMEN, &mut lumen));
        assert_eq!(
            points(lumen).len(),
            (&(*diastole).0.frames)[0].lumen.points.len()
        );
        let mut wall = no_points();
        ok(mm_geometry_frame_contour(diastole, 0, MM_WALL, &mut wall));
        assert!(!points(wall).is_empty());
        assert_eq!(
            mm_geometry_frame(diastole, frame_count, &mut frame),
            MM_INVALID_ARGUMENT
        );
        mm_geometry_free(diastole);

        // One phase alone is read too.
        let mut single: *mut MmGeometry = null_mut();
        ok(mm_from_file_single(
            folder.as_ptr(),
            null(),
            1,
            null(),
            -1,
            &mut single,
        ));
        let mut single_count = 0;
        ok(mm_geometry_frame_count(single, &mut single_count));
        assert!(single_count > 10);
        mm_geometry_free(single);

        // ---- Alignment onto the main vessel of the RCA, at its ostium.
        let mut path: *mut MmCenterline = null_mut();
        ok(mm_centerline_get_branch(rca, 0, 0, &mut path));
        let rca_vertices = region_of(labeled, "rca_points");
        let surface_points: Vec<f64> = rca_vertices
            .iter()
            .flat_map(|&v| {
                let at = surface.vertices[v as usize];
                [at.x, at.y, at.z]
            })
            .collect();
        let mut aligned: *mut MmGeometryPair = null_mut();
        let (mut spacing, mut rotation) = (0.0, f64::NAN);
        ok(mm_align_combined_pair(
            path,
            pair,
            main.ostium.main_ref.as_ptr(),
            main.ostium.counter_clock_ref.as_ptr(),
            main.ostium.clock_ref.as_ptr(),
            surface_points.as_ptr(),
            rca_vertices.len(),
            1.0,
            30.0,
            2,
            1,
            &mut aligned,
            &mut spacing,
            &mut rotation,
        ));
        assert!(spacing > 0.0 && rotation.is_finite());
        let mut frames: *mut MmGeometry = null_mut();
        ok(mm_geometry_pair_geom_a(aligned, &mut frames));
        // Placed by hand it lies on the same points of the centerline.
        let mut by_hand: *mut MmGeometryPair = null_mut();
        ok(mm_align_manual_pair(
            path,
            pair,
            rotation,
            main.ostium.main_ref.as_ptr(),
            1,
            &mut by_hand,
            null_mut(),
            null_mut(),
        ));
        mm_geometry_pair_free(by_hand);

        // ---- The overlap.
        ok(mm_label_anomalous_region(rca, frames, labeled, 0));
        let overlap = region_of(labeled, region::ANOMALOUS);
        assert!(!overlap.is_empty());
        assert!(!region_of(labeled, region::DISTAL).is_empty());

        // ---- Scaling.
        let (mut proximal, mut distal, mut aortic) = (f64::NAN, f64::NAN, f64::NAN);
        ok(mm_find_distal_and_proximal_scaling(
            frames,
            rca,
            labeled,
            3,
            2,
            &mut proximal,
            &mut distal,
        ));
        assert!(proximal.is_finite() && distal.is_finite());
        ok(mm_find_aorta_scaling(
            frames,
            ao,
            labeled,
            MM_ANY_VESSEL,
            &mut aortic,
        ));
        assert!(aortic.is_finite());
        assert_eq!(
            mm_find_aorta_scaling(frames, ao, labeled, MM_AORTA, &mut aortic),
            MM_INVALID_ARGUMENT
        );

        let distal_region = region_of(labeled, region::DISTAL);
        let mut scaled = no_points();
        ok(mm_scale_region_centerline_morphing(
            caller.vertices.as_ptr(),
            surface.vertices.len(),
            distal_region.as_ptr(),
            distal_region.len(),
            rca,
            0.4,
            null(),
            0,
            &mut scaled,
        ));
        let scaled: Vec<f64> = points(scaled).concat();
        assert_eq!(scaled.len(), caller.vertices.len());
        let moved = (0..surface.vertices.len())
            .filter(|&v| scaled[3 * v..3 * v + 3] != caller.vertices[3 * v..3 * v + 3])
            .count();
        assert!(moved > 0 && moved <= distal_region.len());
        let mut moved_tree: *mut MmVesselTree = null_mut();
        ok(mm_vessel_tree_clone(tree, &mut moved_tree));
        ok(mm_sync_tree_to_mesh(
            moved_tree,
            caller.vertices.as_ptr(),
            scaled.as_ptr(),
            surface.vertices.len(),
            4,
        ));
        assert_ne!((*moved_tree).0, (*tree).0);
        // A branch taken out is gone, and the references of its parent with it.
        if let Some(&side) = rca_branches.get(1) {
            ok(mm_vessel_tree_remove_branch(
                moved_tree,
                MM_RCA,
                side as u32,
            ));
            ok(mm_vessel_tree_calculate_ref_pts(moved_tree));
            let mut ids = no_ints();
            ok(mm_vessel_tree_branch_ids(moved_tree, MM_RCA, &mut ids));
            assert!(!ints(ids).contains(&side));
        }
        mm_vessel_tree_free(moved_tree);

        // ---- Removal and stitch.
        // As for an anomalous vessel: the pullback is stitched to the aorta directly.
        let keys = [c(region::ANOMALOUS), c(region::PROXIMAL)];
        let key_pointers: Vec<*const c_char> = keys.iter().map(|key| key.as_ptr()).collect();
        let mut opened: *mut MmLabeledMesh = null_mut();
        ok(mm_remove_labeled_points_from_mesh(
            labeled,
            key_pointers.as_ptr(),
            2,
            2,
            &mut opened,
        ));
        let mut rims = 0;
        ok(mm_labeled_mesh_rim_count(opened, &mut rims));
        assert_eq!(rims, 2);

        let mut targets = std::mem::zeroed::<MmCutTargets>();
        ok(mm_stitch_cut_targets(
            frames,
            opened,
            tree,
            MM_DECIDE,
            &mut targets,
        ));
        assert_eq!(
            (targets.distal.vessel, targets.distal.branch_id),
            (MM_RCA, 0)
        );
        // The proximal rim is the ostium, which is not cut.
        assert_eq!(targets.has_proximal, 0);
        mm_cut_targets_free(&mut targets);
        assert!(targets.side_branches.is_null());

        let mut how = std::mem::zeroed::<MmStitchSettings>();
        mm_stitch_settings_init(&mut how);
        assert_eq!(
            (how.n_points_iv_cont, how.proximal_cut_slice),
            (100, MM_NO_SLICE)
        );
        how.prox_highest_z = 1;
        let mut stitched: *mut MmStitched = null_mut();
        ok(mm_stitch_ccta_to_intravascular(
            frames,
            opened,
            tree,
            rca,
            lca,
            &how,
            null(),
            0,
            &mut stitched,
        ));
        let mut out = no_mesh();
        ok(mm_stitched_mesh(stitched, &mut out));
        let stitched_mesh = mesh(out);
        assert!(stitched_mesh.faces.len() > 1000);
        let mut distal_slice = MM_NO_SLICE;
        ok(mm_stitched_clean_end(
            stitched,
            MM_DISTAL,
            &mut distal_slice,
        ));
        assert!(distal_slice >= 0);
        let mut lumen = no_points();
        ok(mm_stitched_points(stitched, MM_IV_POINTS, &mut lumen));
        let lumen = points(lumen);
        let mut on_stitched: *mut MmLabeledMesh = null_mut();
        ok(mm_stitched_labeled_mesh(stitched, MM_RCA, &mut on_stitched));
        assert_eq!((*on_stitched).0.mesh, stitched_mesh);
        assert_eq!(region_of(on_stitched, region::ANOMALOUS).len(), lumen.len());
        assert!(!region_of(on_stitched, region::AORTA).is_empty());
        let (mut reconnected, mut loose) = (0, 0);
        ok(mm_stitched_reconnected_count(stitched, &mut reconnected));
        ok(mm_stitched_not_reconnected_count(stitched, &mut loose));
        for index in 0..loose {
            let mut which = MmBranchKey {
                vessel: 0,
                branch_id: 0,
            };
            let mut reason: *mut c_char = null_mut();
            ok(mm_stitched_not_reconnected(
                stitched,
                index,
                &mut which,
                &mut reason,
            ));
            assert!(!string(reason).is_empty());
        }
        let mut wall = no_mesh();
        ok(mm_stitched_part(stitched, MM_PART_IV_WALL, &mut wall));
        assert!(!mesh(wall).faces.is_empty());

        // ---- The final mesh.
        let stitched_caller = CallerMesh::new(&stitched_mesh);
        let before = kept.len();
        let mut remeshed = no_mesh();
        ok(mm_fix_and_remesh_stitched_mesh(
            &stitched_caller.view(),
            1.0,
            1,
            &mut remeshed,
        ));
        assert!(!mesh(remeshed).faces.is_empty());
        assert!(kept.len() > before);
        let mut refused = no_mesh();
        assert_eq!(
            mm_fix_and_remesh_stitched_mesh(&stitched_caller.view(), 1.0, -1, &mut refused),
            MM_INVALID_ARGUMENT
        );

        // ---- An outlet: the LCA cut flat halfway along its main vessel.
        let halfway = ((&(*tree).0.lca)[&0].contours.len() / 2) as i64;
        let mut cut: *mut MmLabeledMesh = null_mut();
        let mut cut_centerline: *mut MmCenterline = null_mut();
        let mut cap = no_mesh();
        ok(mm_cut_at_slice(
            labeled,
            tree,
            lca,
            MM_LCA,
            halfway,
            0,
            MM_KEEP_PROXIMAL,
            2.0,
            0.2,
            &mut cut,
            &mut cut_centerline,
            &mut cap,
        ));
        assert!(!mesh(cap).faces.is_empty());
        assert!((*cut_centerline).0.points.len() < (*lca).0.points.len());
        let mut too_far: *mut MmLabeledMesh = null_mut();
        let mut no_cap = no_mesh();
        assert_eq!(
            mm_cut_at_slice(
                labeled,
                tree,
                lca,
                MM_LCA,
                100_000,
                0,
                MM_KEEP_PROXIMAL,
                2.0,
                0.2,
                &mut too_far,
                &mut cut_centerline,
                &mut no_cap,
            ),
            MM_ERROR
        );
        assert!(too_far.is_null());

        // ---- A side branch removed, if there is one.
        if let Some(&side) = rca_branches.get(1) {
            let mut without: *mut MmLabeledMesh = null_mut();
            let mut shorter: *mut MmCenterline = null_mut();
            ok(mm_remove_branch(
                labeled,
                rca,
                side as u32,
                1,
                &mut without,
                &mut shorter,
            ));
            let mut ids = no_ints();
            ok(mm_centerline_branch_ids(shorter, &mut ids));
            assert!(!ints(ids).contains(&side));
            mm_labeled_mesh_free(without);
            mm_centerline_free(shorter);
        }

        mm_set_message_handler(None, null_mut());
        mm_labeled_mesh_free(cut);
        mm_centerline_free(cut_centerline);
        mm_labeled_mesh_free(on_stitched);
        mm_stitched_free(stitched);
        mm_labeled_mesh_free(opened);
        mm_geometry_free(frames);
        mm_geometry_pair_free(aligned);
        mm_geometry_pair_free(pair);
        mm_centerline_free(path);
        mm_vessel_tree_free(tree);
        mm_labeled_mesh_free(labeled);
        mm_centerline_free(lca);
        mm_centerline_free(rca);
        mm_centerline_free(ao);
    }
}
