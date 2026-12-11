// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
fn main() {
    println!(
        "cargo:rustc-link-search=native={}",
        env!("CARGO_MANIFEST_DIR")
    );
}
