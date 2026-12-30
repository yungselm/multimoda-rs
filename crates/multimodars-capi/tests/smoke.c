/* The library as a C program uses it: built and run by tests/c_program.rs. */
#include "multimodars.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

static int failures = 0;

#define CHECK(condition)                                                                   \
    do {                                                                                   \
        if (!(condition)) {                                                                \
            fprintf(stderr, "line %d: %s\n  last error: %s\n", __LINE__, #condition,       \
                    mm_last_error());                                                      \
            ++failures;                                                                    \
        }                                                                                  \
    } while (0)

static int messages = 0;
static char first_message[128];

static void keep(int32_t level, const char *message, void *user_data)
{
    (void)user_data;
    if (messages++ == 0 && level == MM_INFO) {
        strncpy(first_message, message, sizeof first_message - 1);
    }
}

int main(void)
{
    CHECK(strlen(mm_version()) >= 5);

    /* ---- A failure says why and writes nothing. */
    mm_centerline *centerline = NULL;
    CHECK(mm_load_centerline("/no/such/file.vtp", "RCA", &centerline) == MM_ERROR);
    CHECK(strstr(mm_last_error(), "/no/such/file.vtp") != NULL);
    CHECK(centerline == NULL);
    CHECK(mm_load_centerline(NULL, "RCA", &centerline) == MM_INVALID_ARGUMENT);

    /* ---- A centerline up the z axis. */
    double line[33];
    for (int i = 0; i < 11; ++i) {
        line[3 * i] = 0.0;
        line[3 * i + 1] = 0.0;
        line[3 * i + 2] = (double)i;
    }
    CHECK(mm_centerline_from_points(line, 11, 0, &centerline) == MM_OK);
    mm_ints ids;
    CHECK(mm_centerline_branch_ids(centerline, &ids) == MM_OK);
    CHECK(ids.count == 1 && ids.data[0] == 0);
    mm_ints_free(&ids);
    CHECK(ids.data == NULL && ids.count == 0);
    mm_points read;
    CHECK(mm_centerline_branch_points(centerline, 0, &read) == MM_OK);
    CHECK(read.count == 11 && fabs(read.data[3 * 10 + 2] - 10.0) < 1e-12);
    mm_points_free(&read);

    mm_prepare_settings settings;
    mm_prepare_settings_init(&settings);
    settings.spacing_mm = 0.5;
    settings.smooth_sigma = 0.0;
    mm_centerline *prepared = NULL;
    CHECK(mm_prepare_centerline(centerline, NULL, &settings, &prepared) == MM_OK);
    CHECK(mm_centerline_branch_points(prepared, 0, &read) == MM_OK);
    CHECK(read.count > 11);
    mm_points_free(&read);
    char *description = NULL;
    CHECK(mm_centerline_description(prepared, &description) == MM_OK);
    CHECK(strncmp(description, "Centerline(len=", 15) == 0);
    mm_string_free(description);
    mm_centerline_free(prepared);

    /* ---- A labelled mesh keeps what it is given. */
    const double vertices[12] = {0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1};
    const int32_t faces[12] = {0, 2, 1, 0, 1, 3, 1, 2, 3, 0, 3, 2};
    const mm_mesh_view view = {vertices, 4, faces, 4};
    mm_labeled_mesh *labeled = NULL;
    CHECK(mm_labeled_mesh_new(&view, &labeled) == MM_OK);
    const int32_t aorta[3] = {3, 0, 3};
    CHECK(mm_labeled_mesh_set_region(labeled, "aorta_points", aorta, 3) == MM_OK);
    mm_ints region;
    CHECK(mm_labeled_mesh_region(labeled, "aorta_points", &region) == MM_OK);
    CHECK(region.count == 2 && region.data[0] == 0 && region.data[1] == 3);
    mm_ints_free(&region);
    const int32_t beyond[1] = {4};
    CHECK(mm_labeled_mesh_set_region(labeled, "aorta_points", beyond, 1) == MM_INVALID_ARGUMENT);
    mm_mesh mesh;
    CHECK(mm_labeled_mesh_mesh(labeled, &mesh) == MM_OK);
    CHECK(mesh.vertex_count == 4 && mesh.face_count == 4 && mesh.faces[11] == 2);
    mm_mesh_free(&mesh);

    /* ---- Messages come to the handler: how large the mesh is, before anything else. */
    mm_set_message_handler(keep, NULL);
    mm_labeled_mesh *none = NULL;
    (void)mm_label_geometry(&view, centerline, centerline, centerline, NULL, &none);
    mm_set_message_handler(NULL, NULL);
    CHECK(messages >= 1);
    CHECK(strcmp(first_message, "Using provided mesh: 4 vertices, 4 faces") == 0);
    mm_labeled_mesh_free(none);

    /* ---- The sizes the header promises. */
    mm_stitch_settings stitch;
    mm_stitch_settings_init(&stitch);
    CHECK(stitch.n_points_iv_cont == 100 && stitch.proximal_cut_slice == MM_NO_SLICE);
    CHECK(stitch.proximal_is_ostium == MM_DECIDE && stitch.seam_points_b == 4);
    mm_pullback_settings pullback;
    mm_pullback_settings_init(&pullback);
    CHECK(pullback.sample_size == 200 && pullback.n_points == 20 && pullback.postprocessing == 1);
    CHECK(pullback.image_center[1] == 4.5 && pullback.radius == 0.5);
    mm_label_settings label;
    mm_label_settings_init(&label);
    CHECK(label.acute_takeoff_lca == 0 && label.bounding_sphere_radius_mm_lca == 3.0);
    CHECK(label.tolerance_float == 1e-6);

    mm_labeled_mesh_free(labeled);
    mm_centerline_free(centerline);
    if (failures == 0) {
        puts("ok");
    }
    return failures == 0 ? 0 : 1;
}
