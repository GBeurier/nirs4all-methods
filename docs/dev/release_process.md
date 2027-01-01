# Release process

Use the version in `cpp/include/n4m/n4m_version.h` for the Methods
packages. The ABI and Rust crate have their own versions. A workflow
configuration describes the intended artifacts. Check the actual release
before directing users to a download.

## Packages and artifacts

| Package | Output | Workflow under `.github/workflows` |
| --- | --- | --- |
| Python `nirs4all-methods` | Platform wheels on PyPI | `release-wheels.yml` |
| Python `pls4all` | Platform wheels and source distribution on PyPI | `release-python.yml` |
| R `n4m` and `pls4all` | Source packages attached to the GitHub release | `release-r.yml` |
| JavaScript `@nirs4all/methods` | npm package with the WebAssembly module | `release-npm.yml` |
| Rust `n4m` | Versioned crate, file inventory and checksums | `release-n4m-crate.yml` |
| MATLAB and Octave | `nirs4all-methods-matlab-octave-<version>.zip` with the sources for both hosts | `release-matlab.yml` |
| Source | Tar and ZIP archives, software bill of materials and checksums | `release-source.yml` |

## Checks before release

The following command queries the hosted checks for the specified commit.

```bash
python scripts/check_release_candidate.py --repo GBeurier/nirs4all-methods --sha "$(git rev-parse HEAD)"
```

The check requires successful exact-commit catalog, cross-binding, ABI,
version-sync, parity, documentation, Rust, native CI, sanitizer and release
evidence runs.
A push to `main` can repeat the checks for the same commit after the RC run
finishes. While that `main` run is active, the preceding completed RC run
supplies the result. Once the `main` run finishes, its result takes precedence.
The release evidence job requires both the raw record checks and a `qualified`
catalog report for that commit. The nightly sweep still publishes its report
when results are pending or failed. The release evidence job retains the report
when qualification blocks publication.
Package publisher workflows repeat the check before building or publishing.
A missing or failed check blocks the process. Use an `rc/*` branch to run
the candidate checks before tagging and without deploying public
documentation. The published-version guard continues to apply to `main`.

## Publish the reviewed comparison site

The `docs.yml` workflow publishes from `main` on manual dispatch. For
the reference campaign, select `reference_campaign` and give `site_sha256`
the digest of the reviewed compressed campaign. The workflow builds the
pages and runs `scripts/check_reference_campaign_site.py`. The reference checks are independent of any large-data timings.

### Publication from a reviewed site archive

For this route leave `reference_campaign` off.

Run the parity campaign on the measurement machine and build the complete
Sphinx site with `N4M_REQUIRE_RELEASE_EVIDENCE=1`, the full commit SHA in
`N4M_EVIDENCE_SHA`, the local prediction record in `N4M_PREDICT_EVIDENCE` and
the verified SDK archive directory in `N4M_PIPELINE_EVIDENCE_ROOT`. Build
that directory with the [SDK qualification commands](https://github.com/GBeurier/nirs4all-methods/blob/main/parity/SCIENTIFIC_QUALIFICATION.md#sdk-pipeline-qualification).
The site's SDK record binds the catalog and the paired scenario index to the
measurement revision. Individual archives record their actual library and SDK
versions. For a publication-only or qualification-tool follow-up, build from
the clean release checkout with `N4M_SITE_SHA` set to its full commit SHA.
Keep `N4M_EVIDENCE_SHA` set to the measured ancestor and preserve every record.
The [publisher](https://github.com/GBeurier/nirs4all-methods/blob/main/scripts/stage_qualified_site.py)
checks the ancestor relationship and permits only documentation and qualification-tool changes
between the two. Both revisions and the changed files are recorded in
`_static/release-provenance-v1.json`. Changes to the library, bindings,
package manifests, or build inputs require fresh measurements.

The publisher checks that each catalog method has a passing SDK
scenario, the documented limits are retained, and all linked archives ship.
The [SDK release matrix](https://github.com/GBeurier/nirs4all-methods/blob/main/parity/SCIENTIFIC_QUALIFICATION.md#sdk-release-matrix)
must also be complete. Each catalog method needs a qualifying SDK test scope.
Each scope needs a covered paired reference, portable baseline build, binding
route, identified accelerated CPU build and declared secondary references.
The release build and the publisher refuse missing routes in either execution
mode. Every selected n4a fixture needs a corresponding standalone C++ run.
Applicable bindings, compute variants and secondary reference callables also need
standalone measurements on the same fixtures, with the recorded versions.
Review the served directory before archiving it. Publish that exact build after
the release tag has passed the hosted checks. The hosted runs qualify software
and produce diagnostic previews. The workflow removes older runs from the publication copy.

```bash
revision=$(git rev-parse HEAD)
asset="methods-site-$revision.tar.gz"
tar -C docs/_build/html --exclude='./.doctrees' --exclude='./.buildinfo' -czf "$asset" .
sha256sum "$asset"
```

Attach the archive to the matching GitHub Release. Dispatch the `docs`
workflow on `main` with the reviewed archive's `site_sha256`. The workflow
checks the exact hosted revision, the archive digest, local measurement
provenance and scientific report. The workflow compresses the verified n4a
archives and the SDK case records for GitHub Pages, removes Sphinx build
caches, and runs the browser checks on that output. The playground restores
the original bytes when it reads a record or opens or downloads a run.
The reviewed release asset retains the original n4a files and records.

Run these local checks before tagging or publishing:

1. Run `scripts/bump_version.sh --check`. It checks the manifests and ABI
   constants against the header without editing them.
2. Check the public symbols against `cpp/abi/expected_symbols_{linux,macos,windows}.txt`.
3. Check the SONAME and dependencies on Linux. See the [testing guide](testing.md)
   for the exact commands.

## Local source archives

Build and test bindings in a clean checkout of the reviewed commit. Record the
full Git SHA, project and ABI versions, tool versions, platform, effective
backends and exact smoke commands with their results. Keep artifact checksums
with the release records. An example for Linux with Git, Syft and coreutils on PATH:

```bash
set -euo pipefail
candidate=$(git rev-parse --verify HEAD^{commit})
version=$(git show "$candidate:cpp/include/n4m/n4m_version.h" |
  sed -n 's/^#define N4M_PROJECT_VERSION_STRING "\([^"]*\)"/\1/p')
test -n "$version"
prefix="nirs4all-methods-$version"
out=$(mktemp -d)
git archive --format=tar --prefix="$prefix/" "$candidate" |
  gzip -9 -n > "$out/$prefix-src.tar.gz"
TZ=UTC git archive --format=zip --prefix="$prefix/" \
  --output="$out/$prefix-src.zip" "$candidate"
tar -xzf "$out/$prefix-src.tar.gz" -C "$out"
SYFT_CHECK_FOR_APP_UPDATE=false syft "dir:$out/$prefix" -o \
  "cyclonedx-json=$out/$prefix.cdx.json"
printf '%s\n' "$candidate" > "$out/SOURCE_SHA"
(cd "$out" && sha256sum SOURCE_SHA "$prefix-src.tar.gz" "$prefix-src.zip" \
  "$prefix.cdx.json" > SHA256SUMS && sha256sum --check SHA256SUMS)
printf 'Source archives %s (%s)\n' "$candidate" "$out"
```

Run `scripts/bump_version.sh --check` and
`python scripts/audit_third_party_licenses.py --check` in the extracted tree.
Compare the local source artifact evidence to the release workflow's attested
commit and separately record the hashes and installed smoke results for each
binding archive.

## Cross-repository version constraints

Versions are `X.Y.Z`. A **patch** (`Z`) carries fixes and purely additive,
backward-compatible features (for example a new catalog method); existing
outputs, wire formats, schemas and ABI symbols stay unchanged. A **minor** (`Y`)
carries any compatibility break: changed/removed API signature, native ABI
break or ABI version change, wire/byte/persisted-schema (N4MM/N4ME/N4MOPT),
`.n4a` payload or shared fixture change, renamed ids, or changed numerical
results of existing operations. `X` is the product version. This repository
classifies each of its bumps.

nirs4all packages from different repositories accept every patch of one tested
series, `>=X.Y[.Z],<X.(Y+1)`: Python `>=1.4,<1.5` or `>=1.4.1,<1.5`, npm
`~1.4.1` (never `^1.4.0`), Cargo `">=1.4.1, <1.5"` (never `"1.4"`); 0.x
packages keep `"0.4"`, `^0.4.0`, `>=0.4,<0.5`; R declares a lower bound and a
documented series. A patch floor is allowed when a fix or feature from that
patch is required; moving to a new minor is an explicit, tested consumer
decision. Exact, reproducible versions live only in
lockfiles (`Cargo.lock`, uv/pip locks, `package-lock.json`, hash-locked wheel
locks) and in the release order. Packages released together from this
repository (`nirs4all-methods`, `pls4all`, R `n4m`/`pls4all`,
`@nirs4all/methods`) stay in version lockstep through `bump_version.sh`.

The full policy is `docs/contracts/release/VERSION_CONSTRAINTS.md` in
`nirs4all-ecosystem`.

## ABI compatibility

`n4m_check_abi_compatibility` requires a matching ABI major version and
a runtime minor version at least as new as the caller requests. Fitted
state has [separate version checks](../architecture/serialization.md).

| Methods | ABI | Rust crate |
| --- | --- | --- |
| 1.6.1 | 2.28 | 0.6.0 |
| 1.10.0 | 2.31 | 0.7.0 |
| 1.11.0 | 2.32 | 0.8.0 |

## Publication by package

### Python

The two PyPI projects use separate Trusted Publishing workflows. For
`nirs4all-methods`, the build uses CPython 3.12 and retags the repaired
wheels as `py3-none` with a platform tag. The matrix covers Linux x86-64
and AArch64, macOS universal2 and Windows AMD64. Check both the platform
tag and the packaged library. Test an installed wheel outside the checkout.

### JavaScript

`release-npm.yml` builds the `emscripten-analysis` preset, sets
`N4M_WASM_PRESET=emscripten-analysis` and installs dependencies with
`npm ci`. The package's `prepack` script builds TypeScript and stages
the WebAssembly files. Verify `dist/index.js`, `dist/n4m.js` and
`dist/n4m.wasm` in the package. The workflow publishes on a non-RC
version tag or a manual run with `publish=true`. The publish step uses
Node 24 and can receive the repository's `NPM_TOKEN` secret.

### Rust

The publishing workflow requires the exact `n4m-v<crate-version>` tag
and the protected `crates-io` environment. Manual dispatch tests packaging
without publishing. A Methods release tag alone does not publish the crate.

### MATLAB and Octave

The release ZIP contains the `+n4m` package, `build_mex.m`, MEX sources
and tests. Build the MEX files for the target runtime. File Exchange and
Octave package listings are separate from the GitHub release.

### R

For each package the workflow checks Linux release and devel, macOS
arm64 release and Windows release. It runs `R CMD check --no-manual --as-cran`.
Review errors, warnings and notes for the candidate version. The GitHub
release contains the source tarballs `n4m_<version>.tar.gz` and
`pls4all_<version>.tar.gz`. R-universe builds from the registered Git
source. CRAN submission is manual. Use each package's current `DESCRIPTION`,
`cran-comments.md` and check logs to prepare its submission.
