//! Runtime linkage marker and build identity, read through the public C ABI
//! in the mode this test binary was compiled with.
//!
//! Optional expectations for a qualified library:
//! `N4M_EXPECT_GIT_REVISION` and `N4M_EXPECT_VERSION`.

use n4m::{build_identity, runtime_abi_version, RuntimeLinkage, RUNTIME_LINKAGE};

fn check_identity(expected: RuntimeLinkage) -> n4m::BuildIdentity {
    assert_eq!(RUNTIME_LINKAGE, expected);
    assert_eq!(RUNTIME_LINKAGE.as_str(), expected.to_string());
    let identity = build_identity().expect("build identity of the selected libn4m");
    assert_eq!(identity.linkage, expected);
    assert_eq!(identity.abi_version, runtime_abi_version().unwrap());
    assert_eq!(identity.abi_version.0, 2);
    let (major, minor, patch) = identity.abi_version;
    assert!(
        identity
            .version
            .ends_with(&format!("+abi.{major}.{minor}.{patch}")),
        "version string {:?} does not carry ABI {major}.{minor}.{patch}",
        identity.version
    );
    assert!(!identity.build_info.is_empty());
    if let Some(revision) = std::env::var_os("N4M_EXPECT_GIT_REVISION") {
        assert_eq!(identity.git_revision, revision.to_str().unwrap());
    }
    if let Some(version) = std::env::var_os("N4M_EXPECT_VERSION") {
        assert_eq!(identity.version, version.to_str().unwrap());
    }
    identity
}

#[cfg(not(feature = "dynamic"))]
#[test]
fn linked_identity_reports_the_load_time_library() {
    let identity = check_identity(RuntimeLinkage::Linked);
    assert_eq!(identity.configured_library, None);
}

#[cfg(feature = "dynamic")]
#[test]
fn dynamic_identity_reports_the_configured_library() {
    let path = std::env::var_os("N4M_LIBRARY_PATH")
        .expect("dynamic tests select their runtime through N4M_LIBRARY_PATH");
    let identity = check_identity(RuntimeLinkage::Dynamic);
    assert_eq!(
        identity.configured_library,
        Some(std::fs::canonicalize(path).unwrap())
    );
}

/// Without a configured runtime, identity fails exactly like `Context::new`.
/// Runs in a child process: configuration is one-shot per process.
#[cfg(feature = "dynamic")]
#[test]
fn unconfigured_dynamic_identity_fails_like_context() {
    const CHILD: &str = "N4M_LINKAGE_TEST_CHILD";
    const NAME: &str = "unconfigured_dynamic_identity_fails_like_context";
    if std::env::var_os(CHILD).is_none() {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", NAME, "--test-threads=1"])
            .env_remove("N4M_LIBRARY_PATH")
            .env(CHILD, "1")
            .status()
            .unwrap();
        assert!(status.success(), "child test failed: {status}");
        return;
    }
    let identity = build_identity().unwrap_err();
    let context = n4m::Context::new()
        .err()
        .expect("unconfigured Context::new");
    assert_eq!(identity, context);
    assert_eq!(identity.kind, n4m::ErrorKind::AbiMismatch);
    assert!(identity.message.contains("not configured"), "{identity}");
}
