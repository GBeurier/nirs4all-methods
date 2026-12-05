// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
// A linked binary records the loader path of the libn4m it was built against, exactly as the
// Rust PLS qualification probe does; a dynamic binary opens the library named at run time.
fn main() {
    for name in ["N4M_RUNTIME_RPATH", "DEP_N4M_LINKAGE", "DEP_N4M_RUNTIME_RPATH"] {
        println!("cargo:rerun-if-env-changed={name}");
    }
    if std::env::var("DEP_N4M_LINKAGE").as_deref() == Ok("linked") {
        if let Ok(rpath) = std::env::var("DEP_N4M_RUNTIME_RPATH") {
            println!("cargo:rustc-link-arg-bins=-Wl,-rpath,{rpath}");
        }
    }
}
