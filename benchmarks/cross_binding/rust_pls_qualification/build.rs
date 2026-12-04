// The linked probe records its loader path and the Core revision used to build it.
fn main() {
    for name in [
        "N4M_RUNTIME_RPATH",
        "N4A_CORE_REVISION",
        "DEP_N4M_LINKAGE",
        "DEP_N4M_RUNTIME_RPATH",
    ] {
        println!("cargo:rerun-if-env-changed={name}");
    }
    println!("cargo:rerun-if-changed=Cargo.lock");
    let lock =
        std::fs::read_to_string("Cargo.lock").expect("Cargo.lock for the qualification probe");
    for (name, variable) in [
        ("nirs4all", "N4A_CORE_VERSION"),
        ("n4m", "N4M_CRATE_VERSION"),
    ] {
        let package_name = format!("name = \"{name}\"");
        let mut versions = lock.split("[[package]]").filter_map(|package| {
            if !package.lines().any(|line| line == package_name) {
                return None;
            }
            package
                .lines()
                .find_map(|line| line.strip_prefix("version = \"")?.strip_suffix('"'))
        });
        let version = versions
            .next()
            .expect("version of the locked qualification dependency");
        assert!(
            versions.next().is_none(),
            "multiple locked versions of {name}"
        );
        println!("cargo:rustc-env={variable}={version}");
    }
    if std::env::var("DEP_N4M_LINKAGE").as_deref() == Ok("linked") {
        if let Ok(rpath) = std::env::var("DEP_N4M_RUNTIME_RPATH") {
            println!("cargo:rustc-link-arg-bins=-Wl,-rpath,{rpath}");
        }
    }
    let core = std::env::var("N4A_CORE_REVISION").unwrap_or_else(|_| "unset".into());
    println!("cargo:rustc-env=N4A_CORE_REVISION={core}");
}
