//! Write the test bundle (tests/support/bundle.rs) to a directory under its fixed file names, for
//! the C-vs-web parity check: `cargo run --example fixture_bundle -- <dir>`.

#[path = "../tests/support/bundle.rs"]
mod bundle;

fn main() {
    let dir = std::env::args()
        .nth(1)
        .expect("usage: fixture_bundle <dir>");
    std::fs::create_dir_all(&dir).unwrap();
    for (name, bytes) in bundle::files() {
        std::fs::write(std::path::Path::new(&dir).join(name), bytes).unwrap();
    }
}
