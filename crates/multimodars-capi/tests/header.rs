//! The header is written by hand: it has to declare the functions the library exports, no
//! more and no fewer.

use std::collections::BTreeSet;
use std::path::Path;

/// The names that follow `marker` and end at `end`, where what follows `marker` is a name.
fn names_after(text: &str, marker: &str, end: char) -> BTreeSet<String> {
    let mut names = BTreeSet::new();
    for (at, _) in text.match_indices(marker) {
        let rest = &text[at + marker.len()..];
        let name: String = rest
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
            .collect();
        if name.starts_with("mm_") && rest[name.len()..].starts_with(end) {
            names.insert(name);
        }
    }
    names
}

#[test]
fn header_declares_what_the_library_exports() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let header = std::fs::read_to_string(root.join("include/multimodars.h")).unwrap();
    let mut declared = BTreeSet::new();
    for marker in ["int32_t ", "void ", "const char *"] {
        declared.extend(names_after(&header, marker, '('));
    }

    let mut exported = BTreeSet::new();
    for file in std::fs::read_dir(root.join("src")).unwrap() {
        let source = std::fs::read_to_string(file.unwrap().path()).unwrap();
        // What stands between the attribute and the body of the function it marks.
        for marked in source.split("#[no_mangle]").skip(1) {
            let signature = marked.split('{').next().unwrap_or(marked);
            exported.extend(names_after(signature, "extern \"C\" fn ", '('));
        }
    }

    assert!(exported.len() > 90, "{} functions found", exported.len());
    let missing: Vec<_> = exported.difference(&declared).collect();
    let unknown: Vec<_> = declared.difference(&exported).collect();
    assert!(missing.is_empty(), "not in the header: {missing:?}");
    assert!(unknown.is_empty(), "only in the header: {unknown:?}");
}
