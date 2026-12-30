# multimodars-capi

multimodars as a C library: the same functions as the Python package, callable from C, C++
or anything else that can load a C library. The header is
[`include/multimodars.h`](include/multimodars.h).

## Build

```bash
cargo build --release -p multimodars-capi
```

This writes to `target/release/`:

| Platform | Shared library | Import library | Static library |
|---|---|---|---|
| Linux | `libmultimodars_c.so` | | `libmultimodars_c.a` |
| macOS | `libmultimodars_c.dylib` | | `libmultimodars_c.a` |
| Windows (MSVC) | `multimodars_c.dll` | `multimodars_c.dll.lib` | `multimodars_c.lib` |

Link the shared library unless you have a reason not to: the static one also needs the
system libraries Rust's standard library uses (`cargo rustc -p multimodars-capi --release
-- --print native-static-libs` lists them).

## Use

```c
#include "multimodars.h"
#include <stdio.h>

int main(void)
{
    mm_centerline *raw = NULL, *aorta = NULL;
    if (mm_load_centerline("ao_cl.vtp", "Aorta", &raw) != MM_OK ||
        mm_prepare_centerline(raw, NULL, NULL, &aorta) != MM_OK) {
        fprintf(stderr, "%s\n", mm_last_error());
        mm_centerline_free(raw);
        return 1;
    }
    mm_points points;
    mm_centerline_branch_points(aorta, 0, &points);
    printf("%zu points\n", points.count);
    mm_points_free(&points);
    mm_centerline_free(aorta);
    mm_centerline_free(raw);
    return 0;
}
```

```bash
cc example.c -I crates/multimodars-capi/include -L target/release -lmultimodars_c -o example
```

## Rules

- A function returns `MM_OK` or says why not through `mm_last_error()`. On failure nothing
  is written to its outputs.
- What the Python functions print goes to the handler set with `mm_set_message_handler`,
  on the thread that made the call; without one, to stdout and stderr.
- Whatever the library hands out belongs to the caller: a handle is freed with the `_free`
  function of its type, an `mm_points`, `mm_ints`, `mm_mesh` or string with its own.
- The library keeps no global state besides the last error and the message handler, both
  per thread. A handle may be used from any thread, by one thread at a time.

## What it covers

Everything the fusion in [HolOrama](https://github.com/yungselm/HolOrama-cpp) needs:
centerlines, labelling the CCTA mesh, the vessel tree, loading a pullback and aligning it,
scaling, removing regions and branches, the stitch, remeshing and flat cuts. Not covered
yet: writing OBJ files, the `from_file_full` and `from_file_doublepair` pipelines, the
converters to and from arrays other than `mm_from_array_single`, and the four
`multimodars.ccta` convenience pipelines.

## Tests

```bash
cargo test --release -p multimodars-capi
```

runs the interface on the example data of the repository, checks that the header declares
exactly the functions the library exports, and builds and runs a C program against it.
