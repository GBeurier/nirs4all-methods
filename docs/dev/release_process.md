# Development — Release Process

How each binding of `libn4m` is versioned, gated, and published. PyPI, npm,
CRAN-tarball build, source archives and the MATLAB/Octave GitHub Release archive
are automated; CRAN submission and optional registry/listing pages remain manual.

## Binding → registry → automation

| Binding | Package | Registry | Automation | Trigger |
|---------|---------|----------|------------|---------|
| Python (full) | `nirs4all-methods` | PyPI | **Automated** — `release-wheels.yml` (cibuildwheel matrix + Trusted Publishing) publishes the `nirs4all-methods` project | push tag `v*` (non-`-rc`) → PyPI; `workflow_dispatch` + `publish=true` |
| Python (slim) | `pls4all` | PyPI | **Automated** — `release-python.yml` (its own Trusted Publisher) publishes the `pls4all` project: sdist + cibuildwheel + retag-to-py3 + TestPyPI/PyPI + post-publish smoke. The two Python workflows are split one-per-PyPI-project (no collision), each with its own one-to-one Trusted Publisher. | push tag `v*` (non-`-rc`) → PyPI; `workflow_dispatch` + `publish=true` |
| R | `n4m` | CRAN | **Semi-automated** — `release-r.yml` vendors libn4m into `src/vendor/`, runs `R CMD check --as-cran` on the Linux/macOS/Windows + release/devel matrix, and (on tag push) attaches the tarball to the GitHub Release. **Submission is the irreducible manual web form.** | `workflow_dispatch`; tag push attaches the tarball |
| R | `pls4all` (slim) | CRAN | **Semi-automated** — same `release-r.yml`, the matrix has a `pkg: [n4m, pls4all]` leg. | `workflow_dispatch`; tag push attaches the tarball |
| JS / WASM | `@nirs4all/methods` | npm | **Automated** — `release-npm.yml` builds the pinned emsdk package, runs `npm test`, stages `dist/`, and publishes with npm provenance once `NPM_TOKEN`/scope are configured | tag push or `workflow_dispatch` with `publish=true` |
| Rust | `n4m` | crates.io | **Automated and component-scoped** — `release-n4m-crate.yml` builds `libn4m`, runs `cargo package --locked`, uploads the crate plus provenance, then publishes from the protected `crates-io` environment | exact tag `n4m-v<crate-version>`; `workflow_dispatch` is dry-run only |
| MATLAB / Octave | `+n4m` | GitHub Release | **Automated** — `release-matlab.yml` attaches `nirs4all-methods-matlab-octave-<version>.zip` to the Release. ONE binding serves both: users build the MEX with `build_mex.m` (MATLAB) or `mkoctfile` via `build_mex.m` (Octave); see `bindings/matlab/COMPAT.md`. A File Exchange / Octave Forge listing is optional + manual. | tag push attaches the zip |

## Exact release artifacts — what each binding ships, and where to upload it

Methods-wide artifacts below are also attached to the **GitHub Release** for
the release tag (`v<version>`). The independently versioned Rust `n4m` crate is
the exception: its component workflow retains the `.crate`, inventory and
checksum as a GitHub Actions artifact and attests the `.crate` directly.

| Binding | Registry | Exact file(s) | Upload |
|---|---|---|---|
| Python `nirs4all-methods` | PyPI | `nirs4all_methods-<version>-*.whl` (cibuildwheel matrix: Linux x86_64/aarch64, macOS x86_64/arm64, Windows x86_64) | **Automated** — Trusted Publishing, *no manual upload* |
| Python `pls4all` | PyPI | `pls4all-<version>-py3-none-*.whl` + `pls4all-<version>.tar.gz` (sdist) | **Automated** — Trusted Publishing, *no manual upload* |
| R `n4m` | CRAN | **`n4m_<version>.tar.gz`** (source tarball) | **Manual** — web form (see *R → CRAN* below) |
| R `pls4all` | CRAN | **`pls4all_<version>.tar.gz`** (source tarball) | **Manual** — web form |
| R `n4m` + `pls4all` | R-universe | — (built from Git, no upload) | **Automated** — registry repo + app (see *R → R-universe*) |
| JS / WASM `@nirs4all/methods` | npm | the staged `dist/` package (via `npm publish`) | **Automated** — `release-npm.yml` (needs `NPM_TOKEN` — see *JS → npm*) |
| Rust `n4m` | crates.io | **`n4m-<crate-version>.crate`** plus file inventory and checksum in the GitHub Actions artifact | **Automated** — exact `n4m-v<crate-version>` tag; requires the protected `crates-io` environment secret `CARGO_REGISTRY_TOKEN` |
| MATLAB / Octave `+n4m` | GitHub Release | **`nirs4all-methods-matlab-octave-<version>.zip`** — the `bindings/matlab/` source (`+n4m` package + `build_mex.m` + MEX sources + tests). ONE package for both; download + run `build_mex.m`. | **Automated** — `release-matlab.yml` attaches it (File Exchange / Octave Forge optional + manual) |
| Source + provenance | GitHub Release | `nirs4all-methods-<version>-src.tar.gz` · `...-src.zip` · `nirs4all-methods-<version>.cdx.json` (SBOM) · `SHA256SUMS` | **Automated** — `release-source.yml` |

**For R/CRAN, upload the source `.tar.gz` only** — never a binary, the GitHub repo
zip, or the Python artifacts. The PyPI and npm files publish from CI (no manual
upload); they are listed here only so the GitHub Release carries every artifact.

## Pre-release gates (release blockers)

Before creating a release tag, run the preflight against the full reviewed
commit SHA after its push checks on `main` or `rc/*` complete:

```bash
python scripts/check_release_candidate.py --repo GBeurier/nirs4all-methods --sha "$(git rev-parse HEAD)"
```

The check requires successful exact-commit catalog, cross-binding, ABI,
version-sync, parity, documentation, Rust, native CI, sanitizer and release
evidence runs.
A push to `main` can repeat the checks for the same commit after the RC run
finishes. While that `main` run is active, the preceding completed RC run
supplies the verdict. Once the `main` run finishes, its result takes precedence.
The release evidence job requires both the raw receipt checks and a `qualified`
catalog report for that commit. The nightly sweep still publishes its report
when results are pending or failed. The release evidence job retains the report
when qualification blocks publication.
Package publisher workflows repeat the check before building or publishing.
A missing or failed check blocks the process. Use an `rc/*` branch to run
the candidate checks before tagging and without deploying public
documentation. The published-version guard continues to apply to `main`.

### Publish the reviewed comparison site

Run the parity campaign on the measurement machine and build the complete
Sphinx site with `N4M_REQUIRE_RELEASE_EVIDENCE=1`, the full commit SHA in
`N4M_EVIDENCE_SHA`, the local prediction receipt in `N4M_PREDICT_EVIDENCE` and
the verified SDK archive directory in `N4M_PIPELINE_EVIDENCE_ROOT`. Build
that directory with the [SDK qualification commands](https://github.com/GBeurier/nirs4all-methods/blob/main/parity/SCIENTIFIC_QUALIFICATION.md#sdk-pipeline-qualification).
The site's SDK receipt binds the catalog and the paired scenario index to the
measurement revision. Individual archives record their actual library and SDK
versions. For a publication-only or qualification-tool follow-up, build from
the clean release checkout with `N4M_SITE_SHA` set to its full commit SHA.
Keep `N4M_EVIDENCE_SHA` set to the measured ancestor and preserve every receipt.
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
and produce diagnostic previews. The public comparison uses the timings from
the approved local build.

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
archives and the SDK case receipts for GitHub Pages, removes Sphinx build
caches, and runs the browser checks on that output. The playground restores
the original bytes when it reads a receipt or opens or downloads a run.
The reviewed release asset retains the original n4a files and receipts.

Run these local checks before tagging or publishing:

1. **Version sync** — `scripts/bump_version.sh --check`. The canonical version
   lives in `cpp/include/n4m/n4m_version.h`; the script syncs it into every
   active downstream manifest (`bindings/python/pyproject.toml`,
   `parity/python_generator/pyproject.toml`,
   `bindings/r/{n4m,pls4all}/DESCRIPTION`,
   `bindings/r/{n4m,pls4all}/cran-comments.md`, `bindings/js/package.json`,
   `bindings/js/package-lock.json`, `CITATION.cff`, `docs/conf.py`, and the
   README citation block). It also verifies the Python, JavaScript and Rust ABI constants.
   MATLAB/Octave read the version from libn4m at runtime, so they have no
   manifest to sync; archived bindings under `bindings/_archive/` are frozen
   and excluded. **Bump with**
   `bump_version.sh --bump X.Y.Z`.
2. **ABI symbol surface** — the exported `n4m_*` set must match
   `cpp/abi/expected_symbols_{linux,macos,windows}.txt` exactly.
3. **SONAME / linkage** — `readelf -d` sanity on the shared object.

Also confirm the cross-binding parity gate (`cross-binding-parity.yml`) and the
self-consistency gate (`make parity-paper-only`) are green for the build you
ship.

## Local source artifact receipt

Build and test bindings in a clean checkout of the reviewed commit. Record the
full Git SHA, project and ABI versions, tool versions, platform, effective
backends and exact smoke commands with their results. Keep artifact checksums
with the receipt. An example for Linux with Git, Syft and coreutils on PATH:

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
printf 'Source receipt %s (%s)\n' "$candidate" "$out"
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

**Native ABI.** Native libraries are accepted by the ABI check
(`n4m_check_abi_compatibility(header_major, header_minor)`, exposed in Rust as
`n4m::runtime_abi_version` and run before any other call), never by package
version; that check remains the authority and fails closed. A package range
only selects which ABI the consumer receives:

| Methods project | ABI carried | Rust `n4m` crate |
|---|---|---|
| 1.3.11–1.3.14 | 2.20 | 0.4.1 (requires ABI ≥ 2.20) |
| 1.3.15–1.3.17 | 2.22 | 0.4.2 (requires ABI ≥ 2.22) |
| 1.3.18 | 2.23 | — |
| 1.4.x–1.5.x | 2.24 | 0.5.0 (requires ABI ≥ 2.24) |
| 1.6.0 | 2.28 | 0.6.0 (requires ABI ≥ 2.28) |
| 1.7.0 | 2.29 | 0.7.0 (requires ABI ≥ 2.29) |

Methods 1.x carries ABI major 2. Rows up to 1.3.18 predate this rule and
released additive ABI minors in project patches. An ABI version change
(`N4M_ABI_VERSION_*`; a new `n4m_*` symbol, enum value or role header as well
as a break) is a `Y`: it ships in the next project minor and, because the crate
is 0.x, in the next `n4m` crate minor. Consumers move to the series carrying
a newer ABI explicitly, for example Methods `>=1.6,<1.7` or Rust `^0.6.0`.
The runtime ABI check refuses older libraries.

Enforcement in this repository: `scripts/bump_version.sh --check` (version
lockstep and ABI-constant drift across the header and binding loaders), the
`cpp/abi/expected_symbols_*.txt` snapshots with
[`docs/abi/changes_log.md`](../abi/changes_log.md), and
`scripts/check_n4m_crate_release.py` (crate tag, manifest and lockfile
identity). A guard that fails when the ABI changes without a project/crate
minor bump is not automated yet.

## Automated paths (summary)

Each PyPI project gets its own workflow — one workflow per package, so PyPI
Trusted Publishing stays one-to-one and the previous dual-publish collision
on the `pls4all` name is structurally impossible:

- **PyPI (`pls4all`)** — tag `vX.Y.Z` (non-`-rc`) → `release-python.yml`
  builds the cibuildwheel matrix from `bindings/python/` directly, retags
  wheels to `py3-none-${platform}` (pure-Python over ctypes-loaded libn4m;
  no per-cpython ABI), runs the sklearn parity gate + installed-wheel smoke,
  publishes via Trusted Publishing, then re-installs from PyPI to verify
  propagation. `-rcN` tags route to TestPyPI on workflow_dispatch.
- **PyPI (`nirs4all-methods`)** — tag `vX.Y.Z` (non-`-rc`) → `release-wheels.yml`
  builds the cibuildwheel matrix (Linux x86_64 + aarch64, macOS x86_64 +
  arm64, Windows x86_64 across cp310–cp313) from the generated
  `bindings/python_nirs4all_methods/` dir (`make_python_package.py --name
  nirs4all-methods` writes the dir; `prepare_wheel_packages.sh` builds + stages
  libn4m into `n4m/lib/` inside each cibuildwheel env so the bundled lib
  matches the wheel). Repairs use auditwheel / delocate / delvewheel
  `--analyze-existing`. Publishes via Trusted Publishing.
- **CRAN (both `n4m` and `pls4all`)** — `release-r.yml` (`workflow_dispatch`,
  also attaches on tag push) vendors the full libn4m C/C++ core +
  static `n4m_export.h` into `src/vendor/` via `N4M_R_VENDOR=1 ./configure`,
  then runs `R CMD check --as-cran` across the `{pkg: n4m, pls4all} ×
  {linux-release, linux-devel, macos-arm64-release, windows-release}` matrix
  and produces a self-contained source tarball. **CRAN submission itself is
  the irreducible manual step**: download the tarball from the run (or the
  attached Release asset) and submit it at
  <https://cran.r-project.org/submit.html>.
- **crates.io (`n4m`)** — the crate version in
  `bindings/rust/n4m/Cargo.toml` is independent of the Methods engine version.
  An exact component tag such as `n4m-v0.1.4` triggers
  `release-n4m-crate.yml`; a Methods-wide `v*` tag cannot publish it. The
  workflow validates the tag against both `Cargo.toml` and `Cargo.lock`, builds
  `libn4m`, packages with the lockfile, uploads the `.crate` with provenance,
  and publishes only from the protected `crates-io` environment. Manual
  dispatches perform the same package path but are structurally dry-run only.

---

## Publication prerequisites and manual channels

The **MATLAB/Octave** package is attached to the GitHub Release automatically by
`release-matlab.yml` (`nirs4all-methods-matlab-octave-<version>.zip`); the optional
File Exchange / Octave Forge *listing* is still manual. The **JS/WASM** package is
built + published to npm by `release-npm.yml` (`@nirs4all/methods`). Each
binding's artifact is built from the **same `libn4m` source** at the released
version; always run the pre-release gates first.

### Rust → crates.io (`n4m`)

The one-time external setup is limited to a crates.io API token stored as the
`CARGO_REGISTRY_TOKEN` secret in the protected GitHub environment named
`crates-io`. The crates.io crate owner must permit that token to publish `n4m`.
There is no local/manual publish switch in the workflow: `workflow_dispatch`
always stops after the attested package artifact, while the exact component tag
is the only event accepted by the publish job.

```bash
# Local equivalent of the safe dry run, after building libn4m:
N4M_LIB_DIR="$PWD/build/dev-release/cpp/src" \
N4M_RUNTIME_RPATH="$PWD/build/dev-release/cpp/src" \
cargo package --locked -p n4m
```

### JS → npm (`@nirs4all/methods`)

The npm package ships the Emscripten WASM module + the TypeScript wrappers; the
`npm run build` step only runs `tsc`, so the WASM artifacts must be built first.

```bash
# 0. Gates: scripts/bump_version.sh --check   (syncs bindings/js/package.json)

# 1. Build the WASM module (requires the Emscripten SDK on PATH).
source /path/to/emsdk/emsdk_env.sh
cmake --preset emscripten
cmake --build --preset emscripten --target n4m_wasm
#    → build/emscripten/bindings/js/{n4m.js,n4m.wasm}

cd bindings/js
npm run build           # tsc -p .  → dist/index.js + dist/index.d.ts (TS only)

# 2. STAGE the WASM artifacts into dist/ — `npm run build` runs only tsc, and
#    package.json ships `files: ["dist/"]`. The `stage:wasm` script copies the
#    Emscripten artifacts in (and `prepack` runs build + stage:wasm for you):
npm run stage:wasm      # → dist/n4m.js + dist/n4m.wasm

# 3. Verify the tarball actually contains index.js + n4m.wasm + n4m.js BEFORE
#    publishing, and run the JS/WASM smoke suite:
npm pack --dry-run      # inspect the file list
npm test                # PLS parity + API/generic/AOM/new-pack smokes — must pass

```

Notes: the version is already correct if `bump_version.sh --check` passed (it
edits `package.json` + `package-lock.json`). The scope `@nirs4all` must exist on
the npm org and the publisher must be a member.

#### One-time npm registration (required for the automated `release-npm.yml`)

`release-npm.yml` publishes `@nirs4all/methods` automatically on a non-`-rc`
`v*` tag — it builds the WASM (pinned `setup-emsdk`), then runs `npm publish`
with `NODE_AUTH_TOKEN=${{ secrets.NPM_TOKEN }}` + provenance. **Until the scope +
token below exist, that one leg fails** (the PyPI / R / source legs are
independent and still succeed). To enable it:

1. **Own the `@nirs4all` scope** on [npmjs.com](https://www.npmjs.com) — sign in
   as the maintainer, *Add Organization* → create the free org `nirs4all` (so the
   scope `@nirs4all` is yours). The publishing account must be a member, and the
   package name `@nirs4all/methods` must be free/owned.
2. **Generate an automation token** — npmjs.com → *Access Tokens* → *Generate New
   Token* → **Granular Access** (or **Automation**), granting **Read and write**
   on the `@nirs4all` scope / `@nirs4all/methods` package. Copy it.
3. **Add it as a GitHub Actions secret** — repo *Settings → Secrets and variables
   → Actions → New repository secret*, name **`NPM_TOKEN`**, value = the token.
4. **Publish** — either dispatch `release-npm.yml` (*Run workflow* →
   `publish=true`) for the current release tag, or let it publish automatically
   on the next non-`-rc` tag.

`release-npm.yml` requests `id-token: write`, so once the scope + token exist the
package publishes with a verified npm provenance attestation. The WASM staging is
handled by the package's `prepack` script in CI — no manual step.

### MATLAB → File Exchange (`+n4m`)

MATLAB has no package registry with a CLI publish; distribution is a **MATLAB
File Exchange** listing (typically linked to the GitHub repo) and/or a packaged
`.mltbx` toolbox.

```matlab
% 0. Build the MEX dispatcher against libn4m (see bindings/matlab/README.md).
cd bindings/matlab
build_mex            % build_mex.m — compiles the n4m_*_mex entry points
```

Then either link the GitHub repository from a File Exchange entry, or package a
redistributable `.mltbx`. There is **no** committed Toolbox project file — to
build a `.mltbx` you first create one (MATLAB **Add-Ons → Package Toolbox**,
which writes a `.prj`), then `matlab.addons.toolbox.packageToolbox('<that>.prj',
'n4m.mltbx')`. CI does **not** run MATLAB (no licensed runner); confirm
MATLAB-specific behaviour against `bindings/matlab/COMPAT.md` before publishing.
The `+n4m` package reads its version from libn4m at runtime.

### Octave (`n4m`)

The Octave surface is the same `bindings/matlab/` binding (built for the
MATLAB ∩ Octave intersection); Octave builds the MEX via `build_mex.m` /
`mkoctfile` — there is **no** dedicated CMake Octave target. The build is
**CI-tested on every push** (the `octave-mex` job in
`cross-binding-parity.yml` installs apt Octave, runs `build_mex.m`, and gates
on `test_parity` and `test_n4m_namespace`; locally observed `test_parity`
`rmse_rel <= 1e-12`. What is
still manual is **publication** (no Octave Forge submission is wired): ship
the built binding with the GitHub Release, or have users build it locally
against the released libn4m.

---

## What still needs manual action

The remaining manual work is external-channel administration: CRAN web-form
submission for the generated R tarballs, owning/configuring the npm `@nirs4all`
scope and `NPM_TOKEN`, and optional MATLAB File Exchange / Octave Forge listings
or `.mltbx` packaging. The build/test/publish workflows for JS and the GitHub
Release archive for MATLAB/Octave are automated. MATLAB itself stays out of CI
entirely (no licensed runner); the Octave job validates the MATLAB/Octave
intersection per `bindings/matlab/COMPAT.md`.

---

## R → R-universe (registration)

R-universe builds binaries (Windows/macOS/Linux) straight from Git — no review,
no submission. Users then
`install.packages("n4m", repos = "https://gbeurier.r-universe.dev")`.

- The public [registry manifest](https://github.com/GBeurier/GBeurier.r-universe.dev/blob/main/packages.json)
  pins both bindings to one reviewed Methods commit. After that commit is
  reachable in the public Methods repository, update the two matching
  `branch` values together and retain their binding-specific `subdir`.
- The [R-universe GitHub App](https://github.com/apps/r-universe) builds the
  registry entries. Each binding's `.prepare` hook vendors the shared source
  before `R CMD build`, while the repository's `cpp/` directory is available.
- Read [n4m metadata](https://gbeurier.r-universe.dev/api/packages/n4m) and
  [pls4all metadata](https://gbeurier.r-universe.dev/api/packages/pls4all).
  Confirm both `Version` and `_commit.id` match the intended source and
  `_status` is successful. Install each package from the registry in an empty
  R library and verify its version and native ABI.

## R → CRAN (submission)

CRAN is the canonical R repo (`install.packages("n4m")` with default repos);
submission is a **manual web form** with human review.

### Build + check (automated)
`release-r.yml` (tag push, or `workflow_dispatch`) runs `R CMD check --as-cran`
for both packages across `{n4m, pls4all} × {linux-release, linux-devel,
macos-arm64-release, windows-release}`, re-vendors fresh via `.prepare`, and — on
a non-`-rc` `v*` tag — attaches `n4m_<version>.tar.gz` + `pls4all_<version>.tar.gz` to
the GitHub Release. Build/attach are **gated on `--as-cran` passing**. Verified
locally: both packages **0 ERROR / 0 WARNING** (4 expected NOTEs).

Optional pre-submission smoke (recommended for a first submission):
```r
devtools::check_win_devel("bindings/r/n4m")   # and bindings/r/pls4all
devtools::check_mac_release("bindings/r/n4m")
rhub::rhub_check("bindings/r/n4m")
```

### Exactly what to upload
The **R source tarball only** — one submission per package:
- **`n4m_<version>.tar.gz`**
- **`pls4all_<version>.tar.gz`**

Get them from the GitHub Release assets for `v<version>`:
the files are named exactly **`n4m_<version>.tar.gz`** and **`pls4all_<version>.tar.gz`**
(attached by `release-r.yml`). There is **no `-cran-tarball` suffix on the Release** —
download `n4m_<version>.tar.gz` and `pls4all_<version>.tar.gz` directly and upload those.

> `<pkg>-cran-tarball` is only the GitHub **Actions artifact** name that wraps the
> *same* `<pkg>_<version>.tar.gz` on a `release-r.yml` *Run workflow* run — relevant
> only if you download from the Actions run instead of the Release.

You can also build the tarball locally
(`cd bindings/r/n4m && sh .prepare && R CMD build .`).

### The submission form — exact values
At **<https://cran.r-project.org/submit.html>** (submit `n4m` first, then `pls4all`):

| Field | Value |
|---|---|
| Your name | `Gregory Beurier` |
| Your email | `gregory.beurier@cirad.fr` (matches the `Maintainer:` in DESCRIPTION) |
| Upload | the package's `.tar.gz` |
| Optional comment | paste the matching block below |

`cran-comments.md` is `.Rbuildignore`d (not in the tarball), so the comment box is
where these notes go:

**— paste for `n4m` —**
```text
New submission.

n4m <version> — a portable Partial Least Squares (PLS) and Near-Infrared
Spectroscopy (NIRS) engine. The C++17/C numerical core (233 vendored
translation units under src/vendor/) is compiled from source at install time;
no external system library is required. License: CeCILL-2.1 | AGPL (>= 3) (both in
R's license database). Imports: stats only.

SystemRequirements: GNU make — the Makevars use $(shell find ...) to enumerate
the vendored sources without hard-coding each filename.

Test environments:
- R CMD check --as-cran, R 4.3.3 (Ubuntu): 0 ERRORs, 0 WARNINGs (vignettes built,
  checkbashisms installed); 4 expected NOTEs only.
- CI matrix (R release + devel) via GitHub Actions: Ubuntu 22.04, macOS 14
  (arm64), Windows Server 2022.
- win-builder (devel + release) and R-hub v2 are run before submission.

Notes (all expected):
- New submission (first upload).
- GNU make is declared in SystemRequirements.
- Any 'compilation flags' NOTE on a local build comes from the host R's Makeconf
  (e.g. conda's -march=nocona), not from the package Makevars, which use no
  -O3 / -march=native / -Werror. The Makevars that configure / configure.win
  generate add -ffp-contract=off so every platform returns the same bits.
- The optional CUDA backend (cuda_dispatch.cpp) is intentionally excluded from
  the R build; the package exposes the portable scalar code path only.

Maintainer: Gregory Beurier <gregory.beurier@cirad.fr> (CIRAD).
```

**— paste for `pls4all` —**
```text
New submission.

pls4all <version> — a portable Partial Least Squares engine for chemometrics: the
slim, PLS-focused distribution carved from the nirs4all-methods library. The
C++17/C numerical core (233 vendored translation units under src/vendor/)
is compiled from source at install time; no external system library is required.
License: CeCILL-2.1 | AGPL (>= 3) (both in R's license database). Imports: stats only.

SystemRequirements: GNU make — the Makevars use $(shell find ...) to enumerate
the vendored sources without hard-coding each filename.

Test environments:
- R CMD check --as-cran, R 4.3.3 (Ubuntu): 0 ERRORs, 0 WARNINGs (vignettes built,
  checkbashisms installed); 4 expected NOTEs only.
- CI matrix (R release + devel) via GitHub Actions: Ubuntu 22.04, macOS 14
  (arm64), Windows Server 2022.
- win-builder (devel + release) and R-hub v2 are run before submission.

Notes (all expected):
- New submission (first upload).
- GNU make is declared in SystemRequirements.
- Any 'compilation flags' NOTE on a local build comes from the host R's Makeconf
  (e.g. conda's -march=nocona), not from the package Makevars, which use no
  -O3 / -march=native / -Werror. The Makevars that configure / configure.win
  generate add -ffp-contract=off so every platform returns the same bits.
- The optional CUDA backend (cuda_dispatch.cpp) is intentionally excluded from
  the R build; the package exposes the portable scalar code path only.

Maintainer: Gregory Beurier <gregory.beurier@cirad.fr> (CIRAD).
```

After uploading, CRAN emails a confirmation link — click it to complete. For a new
package, expect the automated incoming checks then a human reviewer.

## Operational notes (lessons from the 0.99.0 multi-registry release)

- **npm needs an Automation token.** A regular/Granular token without "bypass 2FA"
  fails `npm publish` with `403 — 2FA required` (or `E404` on the scoped PUT if it
  lacks `@nirs4all` org write). Use a **classic Automation** token (or a Granular
  token with read+write on the `@nirs4all` org) as the `NPM_TOKEN` secret.
- **`release-npm.yml` dispatch defaults to a dry run.** Its `publish` input is
  `default: false` — pass `-f publish=true` to actually publish:
  `gh workflow run release-npm.yml --ref main -f publish=true`.
- **Re-run a publish on `main`, not by replaying an old tag.** `gh run rerun <id>`
  on a tag-triggered run replays the *tagged* commit; re-running the `v0.99.0` npm
  run failed with `No such build preset: emscripten` because that tag predates the
  preset. Dispatch the workflow on `main` instead. (`gh run rerun` also has no
  `--failed` flag in current gh.)
- **`pls4all` Trusted Publisher** = repo `nirs4all-methods`, workflow
  `release-python.yml`, env `pypi` (NOT the historical `GBeurier/pls4all` repo).
- **`vX.Y.Z` tags publish only if non-pre-release** (no `-`); the PyPI/Release jobs
  gate on `!contains(ref, '-')`.
