//! Builds `smoke.c` against the header and the shared library with the C compiler of the
//! machine and runs it: the interface as C sees it, struct layouts included.

#![cfg(all(unix, not(target_os = "macos")))]

use std::path::{Path, PathBuf};
use std::process::Command;

/// The folder the library was built into: that of this test, or the one above it.
fn library_folder() -> Option<PathBuf> {
    let test = std::env::current_exe().ok()?;
    let deps = test.parent()?;
    let folder = [deps.parent()?, deps]
        .into_iter()
        .find(|folder| folder.join("libmultimodars_c.so").exists())
        .map(Path::to_path_buf);
    folder
}

#[test]
fn c_program_runs_against_the_library() {
    let compiler = std::env::var("CC").unwrap_or_else(|_| "cc".to_string());
    if Command::new(&compiler).arg("--version").output().is_err() {
        eprintln!("skipped: no C compiler `{compiler}`");
        return;
    }
    let Some(library) = library_folder() else {
        eprintln!("skipped: libmultimodars_c.so was not built");
        return;
    };
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let program = library.join(format!("multimodars_c_smoke_{}", std::process::id()));

    let built = Command::new(&compiler)
        .args(["-std=c99", "-Wall", "-Wextra", "-Wpedantic", "-Werror"])
        .arg("-I")
        .arg(root.join("include"))
        .arg(root.join("tests/smoke.c"))
        .arg("-L")
        .arg(&library)
        .args(["-lmultimodars_c", "-lm", "-o"])
        .arg(&program)
        .output()
        .unwrap();
    assert!(
        built.status.success(),
        "{}",
        String::from_utf8_lossy(&built.stderr)
    );

    let ran = Command::new(&program)
        .env("LD_LIBRARY_PATH", &library)
        .output()
        .unwrap();
    let _ = std::fs::remove_file(&program);
    assert!(
        ran.status.success(),
        "{}{}",
        String::from_utf8_lossy(&ran.stdout),
        String::from_utf8_lossy(&ran.stderr)
    );
    // Without a handler the messages are printed, so "ok" is the last line of several.
    let printed = String::from_utf8_lossy(&ran.stdout);
    assert_eq!(printed.lines().last(), Some("ok"), "{printed}");
}
