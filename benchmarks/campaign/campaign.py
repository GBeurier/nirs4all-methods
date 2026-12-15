"""Methods 1.9.0 CLI campaign orchestration and release gate."""

import argparse
import collections
import fcntl
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

ROOT = Path(os.environ["METHODS_ROOT"])
HERE = Path(__file__).resolve().parent
BASE = ROOT.parent / ".campaign-v2"
ARCHIVE = Path(os.environ["CAMPAIGN_FIXTURES"])
NODE = os.environ["CAMPAIGN_NODE"]
CONDA = Path(os.environ["CAMPAIGN_CONDA"])
LOCK = str(Path(os.environ["TMPDIR"]) / "methods-build.lock")
NATIVE = (
    "dev-release",
    "blas-on",
    "omp-on",
    "blas-omp",
    "cuda-on",
    "analysis-baseline",
    "analysis-mixed",
    "analysis-fanova",
    "analysis-all",
)
WASM = ("emscripten", "emscripten-analysis")
SMOKE = {"preprocessing.scatter.snv", "models.pls.pcr", "selection.ipw"}
MODULE = "benchmarks.cross_binding."
TARGETS = (
    "n4m_cli",
    "n4m_standalone_role_runner",
    "n4m_spectral_estimator_probe",
    "n4m_diagnostics_live_native",
    "n4m_qualify_predict",
)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, default=str) + "\n")
    temporary.replace(path)


def git(*args):
    return subprocess.check_output(["git", *args])


def library(profile):
    return ROOT / "build" / profile / "cpp/src/libn4m.so"


def runner(profile):
    return ROOT / "build" / profile / "bench/cpp/n4m_standalone_role_runner"


def runtime(profile):
    lib = library(profile).resolve(strict=True)
    return {
        **os.environ,
        "N4M_LIB_PATH": str(lib),
        "N4M_LIBRARY_PATH": str(lib),
        "N4M_EXPECTED_LIBRARY_SHA256": sha(lib),
    }


def module(name, *args):
    return [sys.executable, "-m", MODULE + name, *map(str, args)]


def local(name, *args, python=None):
    return [python or sys.executable, str(HERE / name), *map(str, args)]


def fingerprint():
    digest = hashlib.sha256()
    names = git("ls-files", "-z", "--cached", "--others", "--exclude-standard")
    for name in sorted(set(names.split(b"\0")) - {b""}):
        path = ROOT / os.fsdecode(name)
        digest.update(name + b"\0")
        if path.is_file():
            digest.update(bytes.fromhex(sha(path)))
        else:
            digest.update(b"<absent-or-directory>")
    for path in sorted(HERE.glob("*")):
        if path.is_file() and path.suffix in {".sh", ".py", ".json", ".m"}:
            digest.update(bytes.fromhex(sha(path)))
    return digest.hexdigest()


# Only measurement, site presentation and generated campaign files can
# differ from the frozen build. Keep the owner and reference model pinned.
CAMPAIGN_PATHS = (
    ":(exclude)benchmarks/campaign",
    ":(exclude)parity/reference_model.json",
    ":(exclude)benchmarks/cross_binding/reference_model.py",
    ":(exclude)docs/_extras/test_comparison_evidence.py",
    ":(exclude)docs/_extras/test_sdk_campaign.py",
    ":(exclude)docs/_extras/build_methods.py",
    ":(exclude)parity/discrepancy_summaries.json",
    ":(exclude)parity/schema/discrepancy_register_v1.json",
    ":(exclude)benchmarks/cross_binding/qualification_validation.py",
    ":(exclude)benchmarks/cross_binding/method_verdict.py",
    ":(exclude)benchmarks/cross_binding/tests/test_mf4_verdict.py",
    ":(exclude)parity/discrepancy_register.json",
    ":(exclude)benchmarks/cross_binding/qualification_drivers/direct_spectral.R",
    ":(exclude)benchmarks/cross_binding/qualification_drivers/direct_spectral.m",
    ":(exclude)docs/benchmarks/mf1",
    ":(exclude)benchmarks/cross_binding/standalone_originals_capture.py",
    ":(exclude)benchmarks/cross_binding/tests/test_augmentation_cohort.py",
    ":(exclude)benchmarks/cross_binding/tests/test_dashboard_display.py",
    ":(exclude)benchmarks/cross_binding/tests/test_fixture_labels_browser.py",
    ":(exclude)docs/_templates",
    ":(exclude)docs/_static",
    ":(exclude)docs/_extras/comparison_site.py",
    ":(exclude)docs/_extras/method_page_layout.py",
    ":(exclude)docs/_extras/method_status.py",
    ":(exclude)docs/_extras/sdk_campaign.py",
    ":(exclude)docs/_extras/test_method_status.py",
    ":(exclude)docs/_extras/test_method_navigation.py",
    ":(exclude,glob)docs/**/*.md",
    ":(exclude,glob)bindings/*/README.md",
    ":(exclude)docs/conf.py",
    ":(exclude)docs/_extras/reference_problems.py",
    ":(exclude)docs/_extras/anchored_campaign.py",
    ":(exclude)docs/_extras/validation_panels.py",
    ":(exclude)docs/_extras/test_anchored_reference_model.py",
    ":(exclude)docs/_extras/test_chemometrics_site.py",
)


def check_reference_extension(frozen, current):
    """Allow only appended secondary calls in the separately rerun extended lane."""
    if frozen == current:
        return
    original = json.loads(frozen)
    candidate = json.loads(current)
    for name, old in original["methods"].items():
        refs = candidate["methods"][name]["secondaries"]
        added = refs[len(old["secondaries"]) :]
        if len({ref["id"] for ref in refs}) != len(refs) or any(
            ref.get("lane") != "extended" for ref in added
        ):
            raise ValueError(f"{name}: only new extended secondaries may be appended")
        del refs[len(old["secondaries"]) :]
    if (json.dumps(candidate, indent=1, ensure_ascii=False) + "\n").encode() != frozen:
        raise ValueError("Frozen reference declarations changed")


MODEL_FILE = "parity/reference_model.json"


def check_catalog_documentation(frozen, current):
    """Allow prose changes and deletion of internal comparisons only."""
    import yaml

    old, new = map(yaml.safe_load, (frozen, current))
    for method in (old, new):
        method.pop("notes", None)
    profiles = old["parity"].get("profiles", [])
    profiles[:] = [
        item for item in profiles
        if not (item["kind"] == "related_comparison"
                and item["reference"].startswith("nirs4all "))
    ]
    if old != new:
        raise ValueError("Frozen method specification changed")


class Campaign:
    def __init__(self, args):
        self.args = args
        self.root = args.out
        self.head = git("rev-parse", "HEAD").decode().strip()
        self.revision = (
            git("rev-parse", "--verify", args.owner_revision + "^{commit}")
            .decode()
            .strip()
        )
        changes = git(
            "diff",
            "--name-only",
            self.revision,
            self.head,
            "--",
            ".",
            *CAMPAIGN_PATHS,
        )
        for path in changes.decode().splitlines():
            if not Path(path).match("catalog/methods/*.yaml"):
                raise ValueError(f"Frozen owner file changed: {path}")
            check_catalog_documentation(
                git("show", f"{self.revision}:{path}"), (ROOT / path).read_bytes()
            )
        check_reference_extension(
            git("show", f"{self.revision}:{MODEL_FILE}"),
            (ROOT / MODEL_FILE).read_bytes(),
        )
        self.failures = []
        self.ready = collections.OrderedDict()
        self.identity = {}

    def add(self, name, steps, outputs, *, env=None, inputs=(), deps=()):
        self.ready[name] = (
            steps,
            tuple(map(Path, outputs)),
            env,
            tuple(map(Path, inputs)),
            deps,
        )

    def record(self, **row):
        with (self.root / "exits.jsonl").open("a") as stream:
            print(
                json.dumps({"time_utc": time.strftime("%FT%TZ", time.gmtime()), **row}),
                file=stream,
            )

    def launch(self, argv, logfile, env):
        argv = list(map(str, argv))
        print(f"$ {shlex.join(argv)}", file=logfile, flush=True)
        started = time.monotonic()
        result = subprocess.run(argv, env=env, stdout=logfile, stderr=subprocess.STDOUT)
        elapsed = round(time.monotonic() - started, 3)
        print(f"exit={result.returncode} seconds={elapsed}", file=logfile, flush=True)
        return result.returncode, elapsed

    def run(self, name):
        steps, outputs, env, inputs, deps = self.ready[name]
        marker = self.root / "state" / f"{name}.json"
        logfile = self.root / "logs" / f"{name}.log"
        if any(dependency not in self.completed for dependency in deps):
            self.record(lane=name, status="blocked", dependencies=deps)
            self.failures.append(name)
            print(f"{name}: blocked by a failed dependency", flush=True)
            return
        try:
            env = env() if env else os.environ.copy()
            command_list = [[str(arg) for arg in step] for step in steps]
            signature = {
                "plan": self.identity,
                "commands": command_list,
                "inputs": {str(path): sha(path) for path in inputs},
                "assembly_inputs": {
                    str(path): sha(path)
                    for path in self.assembly_receipts
                    if path.is_file()
                }
                if name == "assemble"
                else {},
                "candidate_libraries": {
                    profile: sha(library(profile))
                    for profile in NATIVE
                    if library(profile).is_file()
                }
                if name.startswith("archived-")
                else {},
                "fixture_manifests": {
                    str(path): sha(path)
                    for path in sorted(ARCHIVE.glob("*/manifest.json"))
                }
                if name.startswith(("archived-", "bindings-"))
                else {},
                "libraries": {
                    str(library(profile)): sha(library(profile))
                    for profile in NATIVE
                    if library(profile).is_file() and f"build-{profile}" in deps
                },
                "library": env.get("N4M_EXPECTED_LIBRARY_SHA256"),
            }
            if marker.is_file() and all(path.is_file() for path in outputs):
                if read(marker) == {
                    "signature": signature,
                    "outputs": {str(p): sha(p) for p in outputs},
                }:
                    self.record(lane=name, status="resumed", exit=0)
                    self.completed.add(name)
                    print(f"{name}: resumed", flush=True)
                    return
            marker.unlink(missing_ok=True)
            for path in outputs:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.unlink(missing_ok=True)
            print(f"{name}: running ({logfile})", flush=True)
            with logfile.open("a") as log:
                for argv in command_list:
                    status, elapsed = self.launch(argv, log, env)
                    self.record(lane=name, command=argv, exit=status, seconds=elapsed)
                    if status:
                        self.failures.append(name)
                        return
            if not all(path.is_file() and path.stat().st_size for path in outputs):
                raise ValueError(f"{name}: required receipt absent or empty")
            write(
                marker,
                {"signature": signature, "outputs": {str(p): sha(p) for p in outputs}},
            )
            self.completed.add(name)
        except (OSError, ValueError) as error:
            self.record(lane=name, status="error", reason=str(error))
            self.failures.append(name)
            print(error, file=sys.stderr)

    def build(self, profile):
        revision_option = f"-DN4M_BUILD_GIT_REVISION:STRING={self.revision}"
        command = [
            "flock",
            LOCK,
            "bash",
            "-ec",
            'preset=$1; shift; cmake --preset "$preset" "$1"; shift; '
            'cmake --build --preset "$preset" --parallel "$CAMPAIGN_JOBS" --target "$@"',
            "build",
            profile,
            revision_option,
            *TARGETS,
        ]
        if profile in WASM:
            command = [
                "flock",
                LOCK,
                "bash",
                "-ec",
                'source "$CAMPAIGN_EMSDK/emsdk_env.sh"; export PATH="$(dirname "$CAMPAIGN_NODE"):$PATH"; '
                'cmake --preset "$1" "$2"; '
                'cmake --build --preset "$1" --parallel "$CAMPAIGN_JOBS" --target n4m_wasm',
                "build",
                profile,
                revision_option,
            ]
            outputs = [
                ROOT / "build" / profile / "bindings/js" / f
                for f in ("n4m.js", "n4m.wasm")
            ]
        else:
            outputs = [library(profile), runner(profile)]
        receipt = self.root / "builds" / f"{profile}.json"
        self.add(
            f"build-{profile}",
            [
                command,
                local(
                    "measure.py",
                    "build",
                    "--profile",
                    profile,
                    "--revision",
                    self.revision,
                    "--out",
                    receipt,
                ),
            ],
            [receipt],
            inputs=(),
        )
        # CMake owns the build products. Only receipt files can be removed by lane retry.
        self.build_outputs[profile] = outputs

    def plan(self):
        self.build_outputs = {}
        for profile in NATIVE[:1] if self.args.smoke else (*NATIVE, *WASM):
            self.build(profile)
        raw = self.root / "raw"
        common = ("--revision", self.revision)
        native = ("build-dev-release",)
        portable = lambda: runtime("dev-release")
        if self.args.smoke:
            out = raw / "smoke-direct.json"
            self.add(
                "smoke-direct",
                [local("measure.py", "smoke", *common, "--out", out)],
                [out],
                env=portable,
                deps=native,
            )
        else:
            self.full_lanes(raw, common, native, portable)
        for label, script, projector, options in [
            (
                "selectors-published",
                "qualify_selector_published",
                "selector_published_campaign",
                ("--only", "selection.ipw") if self.args.smoke else (),
            ),
            (
                "selectors-deterministic",
                "qualify_selector_published",
                "selector_published_campaign",
                ("--deterministic",) if not self.args.smoke else None,
            ),
            (
                "draws-published",
                "qualify_draws_published",
                "draws_published_campaign",
                () if not self.args.smoke else None,
            ),
        ]:
            if options is None:
                continue
            folder = raw / label
            artifact = folder / (
                "draws-published-reference-v1.json"
                if label.startswith("draws")
                else "selector-published-reference-v1.json"
            )
            index = raw / f"{label}.json"
            self.add(
                label,
                [
                    local(
                        "measure.py",
                        "published",
                        *common,
                        "--out",
                        index,
                        "--label",
                        label,
                        "--artifact",
                        artifact,
                        "--projector",
                        projector,
                        "--",
                        *module(
                            script,
                            "--library",
                            library("dev-release"),
                            "--out",
                            folder,
                            "--time-repeats",
                            0,
                            *(
                                ("--jobs", self.args.jobs)
                                if script == "qualify_selector_published"
                                else ()
                            ),
                            *options,
                        ),
                    ),
                ],
                [index, artifact],
                env=portable,
                deps=native,
            )
        if not self.args.smoke:
            self.binding_lanes(raw, common)
        scopes = self.root / "anchored-campaign.json.gz"
        gate = self.root / "coverage.json"
        measurement_names = [
            name for name in self.ready if not name.startswith("build-")
        ]
        input_receipts = [p for name in measurement_names for p in self.ready[name][1]]
        self.add(
            "assemble",
            [
                local(
                    "measure.py",
                    "assemble",
                    *common,
                    "--out",
                    scopes,
                    "--receipt-root",
                    self.root,
                    *(("--smoke",) if self.args.smoke else ()),
                    *(
                        (
                            "--catalog-evidence",
                            self.args.catalog_evidence,
                            *(
                                ("--transfer", self.args.transfer)
                                if self.args.transfer
                                else ()
                            ),
                        )
                        if self.args.catalog_evidence
                        else ()
                    ),
                )
            ],
            [scopes, gate],
            inputs=(),
        )
        if self.args.catalog_evidence:
            input_receipts.append(self.args.catalog_evidence / "evidence-sha.log")
            if self.args.transfer:
                input_receipts.append(self.args.transfer)
        self.assembly_receipts = input_receipts
    def full_lanes(self, raw, common, native, portable):
        profile_args = [arg for profile in NATIVE for arg in ("--profile", profile)]
        for operation in (
            "spectra",
            "prediction",
            "folds",
            "retention",
            "classification",
            "diagnostics",
            "selection",
            "domain",
            "mixture",
            "stack",
        ):
            out = raw / f"archived-{operation}.json"
            self.add(
                f"archived-{operation}",
                [
                    local(
                        "measure.py",
                        "archive",
                        *common,
                        "--out",
                        out,
                        "--operation",
                        operation,
                        "--archive",
                        ARCHIVE,
                        *profile_args,
                    ),
                ],
                [out],
                env=portable,
                deps=native,
            )
        for label, extra, profile, python_key, r_key in (
            ("compat-models", (), "dev-release", None, None),
            (
                "partial-outputs",
                (),
                "dev-release",
                "CAMPAIGN_PARTIAL_PYTHON",
                "CAMPAIGN_R_MDAT015_LIBS",
            ),
            ("compat-models-imgaug", (), "dev-release", "CAMPAIGN_IMGAUG_PYTHON", None),
            ("compat-models-dipls", (), "dev-release", "CAMPAIGN_DIPLS_PYTHON", None),
            (
                "compat-models-onpls",
                (),
                "dev-release",
                "CAMPAIGN_NUMPY126_PYTHON",
                None,
            ),
            ("extended", (), "dev-release", None, None),
            ("composed", (), "dev-release", None, None),
            ("current-stock", (), "dev-release", None, None),
            ("original-anchors", (), "dev-release", None, None),
            ("current-registry-models", (), "dev-release", None, None),
            ("current-kernel-trejo", (), "dev-release", None, None),
            ("current-diagnostics", (), "dev-release", None, None),
            ("current-keras", (), "dev-release", "CAMPAIGN_KERAS_PYTHON", None),
            ("current-r-metrics", (), "dev-release", None, "CAMPAIGN_R_MDAT015_LIBS"),
            ("current-matlab", (), "dev-release", None, None),
            ("current-mixed", (), "analysis-all", None, "CAMPAIGN_R_MDAT015_LIBS"),
            ("vsn-mba", ("--secondary",), "dev-release", None, None),
            ("vsn-fruitnir", (), "dev-release", None, None),
            ("s17a", (), "dev-release", None, None),
            ("s17a-numpy126", (), "dev-release", "CAMPAIGN_NUMPY126_PYTHON", None),
            ("s17a-mdatools016", (), "dev-release", None, "CAMPAIGN_R_MDAT016_LIBS"),
            ("s17b", (), "dev-release", None, "CAMPAIGN_R_MDAT016_LIBS"),
        ):
            out = raw / f"{label}.json"

            def lane_environment(p=profile, key=r_key, selected_lane=label):
                env = runtime(p)
                if selected_lane == "current-keras":
                    env.setdefault("KERAS_BACKEND", "torch")
                if key and (library_path := os.environ.get(key)):
                    env["R_LIBS"] = library_path
                return env

            interpreter = os.environ.get(python_key) if python_key else None
            self.add(
                label,
                [
                    local(
                        "measure.py",
                        "special",
                        *common,
                        "--samples",
                        self.args.samples,
                        "--out",
                        out,
                        "--label",
                        label,
                        "--",
                        *extra,
                        python=interpreter,
                    )
                ],
                [out],
                env=lane_environment,
                deps=(f"build-{profile}",),
            )
        for label, python_key, r_key in (
            ("compat-models", None, None),
            ("partial-outputs", "CAMPAIGN_PARTIAL_PYTHON", "CAMPAIGN_R_MDAT015_LIBS"),
            ("s17a", None, None),
            ("s17a-numpy126", "CAMPAIGN_NUMPY126_PYTHON", None),
            ("s17a-mdatools016", None, "CAMPAIGN_R_MDAT016_LIBS"),
            ("selectors", None, None),
            ("s17b", None, "CAMPAIGN_R_MDAT016_LIBS"),
            ("current-stock", None, None),
            ("s16-r", None, None),
            ("s16-auswahl", None, None),
            ("vsn-mba", None, None),
        ):
            name = "reflectance-" + label
            out = raw / f"{name}.json"

            def realistic_environment(key=r_key):
                env = runtime("dev-release")
                if key:
                    env["R_LIBS"] = os.environ[key]
                return env

            self.add(
                name,
                [
                    local(
                        "realistic.py",
                        *common,
                        "--label",
                        label,
                        "--out",
                        out,
                        python=os.environ[python_key] if python_key else None,
                    )
                ],
                [out],
                env=realistic_environment,
                deps=("build-dev-release",),
            )
        for label in ("s16-r", "s16-auswahl", "compat-witnesses", "original-witnesses"):
            out = raw / f"{label}.json"
            self.add(
                label,
                [
                    local(
                        "measure.py", "checks", *common, "--out", out, "--label", label
                    )
                ],
                [out],
                env=portable,
                deps=native,
            )
    def binding_lanes(self, raw, common):
        from captured_profile_hosts import CAPTURE_LANES

        sources = (
            "archived-spectra",
            "archived-prediction",
            "archived-retention",
            "selectors-published",
            "selectors-deterministic",
            "s17a",
            "s17a-numpy126",
            "s17a-mdatools016",
            *CAPTURE_LANES,
        )
        for profile in NATIVE:
            out = raw / f"bindings-{profile}.json"
            self.add(
                f"bindings-{profile}",
                [
                    local(
                        "measure.py",
                        "bindings",
                        *common,
                        "--out",
                        out,
                        "--profile",
                        profile,
                        "--receipt-root",
                        self.root,
                        "--archive",
                        ARCHIVE,
                    ),
                ],
                [out],
                env=lambda p=profile: runtime(p),
                inputs=[
                    *(raw / f"{lane}.json" for lane in sources),
                    *(
                        raw / lane / "selector-published-reference-v1.json"
                        for lane in ("selectors-published", "selectors-deterministic")
                    ),
                ],
                deps=(
                    f"build-{profile}",
                    *sources,
                    *(
                        ("build-emscripten",)
                        if profile == "dev-release"
                        else ("build-emscripten-analysis",)
                        if profile == "analysis-all"
                        else ("build-emscripten",)
                    ),
                ),
            )

    def replay_origin(self):
        """Use a finished run of the same clean Git revision and environment."""
        origin = self.args.replay_from
        if origin is None:
            return {}
        if origin == self.root or not (origin / "driver.exit").is_file():
            raise ValueError("A replay needs a separate, finished measurement root")
        previous = read(origin / "identity.json")
        self.replay_identity = previous
        self.replay_libraries = {}

        changed = git(
            "diff",
            "--name-only",
            previous["driver_revision"],
            self.head,
            "--",
            ".",
            *CAMPAIGN_PATHS,
        )
        if changed:
            raise ValueError("Replay cannot cross owner or reference model changes")
        if previous["driver_revision"] != self.head and not self.args.lane:
            raise ValueError("Specify the lanes affected by the campaign driver change")

        prior_model = git("show", f"{previous['driver_revision']}:{MODEL_FILE}")
        if (
            hashlib.sha256(prior_model).hexdigest()
            != previous["reference_model_sha256"]
        ):
            raise ValueError(
                "Replay reference digest differs from its clean driver revision"
            )
        if (
            previous["reference_model_sha256"]
            != self.identity["reference_model_sha256"]
        ):
            if "extended" not in (self.args.lane or ()):
                raise ValueError("A reference extension requires a fresh extended lane")
            check_reference_extension(prior_model, (ROOT / MODEL_FILE).read_bytes())

        def stable(identity):
            return {
                key: value
                for key, value in identity.items()
                if key
                not in {"source_sha256", "driver_revision", "reference_model_sha256"}
            }

        if (
            previous["dirty"]
            or self.identity["dirty"]
            or stable(previous) != stable(self.identity)
        ):
            raise ValueError(
                "The replay source has a different revision, fixture set, or runtime"
            )
        return read(origin / "plan.json")

    def borrow(self, name, prior_plan):
        """Link reverified unchanged receipts without stamping them as new measurements."""
        origin = self.args.replay_from
        marker = origin / "state" / f"{name}.json"
        if name not in prior_plan or not marker.is_file():
            return False
        prior = read(marker)
        earlier = prior["signature"]
        signature_root = Path(
            prior.get("signature_origin", prior.get("replay_origin", origin))
        )
        if signature_root == origin:
            signature_identity = self.replay_identity
        else:
            signature_identity = read(signature_root / "identity.json")
        if earlier["plan"] != signature_identity:
            raise ValueError(
                f"{name}: checked lane records an unexpected replay identity"
            )
        steps, outputs, _, inputs, dependencies = self.ready[name]
        if not set(dependencies) <= self.completed:
            return False
        normalized_inputs = {
            path.replace(str(signature_root), str(self.root)): digest
            for path, digest in earlier["inputs"].items()
        }
        if normalized_inputs != {str(path): sha(path) for path in inputs}:
            return False
        old_paths = tuple(map(Path, prior_plan[name]))
        commands = [
            [item.replace(str(signature_root), str(self.root)) for item in command]
            for command in earlier["commands"]
        ]
        if commands != [[str(arg) for arg in step] for step in steps]:
            return False
        if tuple(path.relative_to(origin) for path in old_paths) != tuple(
            path.relative_to(self.root) for path in outputs
        ):
            return False
        if not all(path.is_file() for path in old_paths):
            return False
        receipts = {str(path): sha(path) for path in old_paths}
        if receipts != prior["outputs"]:
            raise ValueError(
                f"{name}: checked replay receipt bytes changed under {origin}"
            )
        runtime_files = {
            **earlier.get("libraries", {}),
            **earlier.get("fixture_manifests", {}),
            **{
                str(library(profile)): digest
                for profile, digest in earlier.get("candidate_libraries", {}).items()
            },
        }
        for path, digest in runtime_files.items():
            if path not in self.replay_libraries:
                self.replay_libraries[path] = (
                    sha(path) if Path(path).is_file() else None
                )
            if self.replay_libraries[path] != digest:
                return False
        if name.startswith("build-"):
            build = read(old_paths[0])
            if any(
                not Path(path).is_file() or sha(path) != digest
                for path, digest in build.get("files", {}).items()
            ):
                return False
        for path, old in zip(outputs, old_paths, strict=True):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.symlink_to(old)
        write(
            self.root / "state" / f"{name}.json",
            {
                "signature": earlier,
                "outputs": {
                    str(path): receipts[str(old)]
                    for path, old in zip(outputs, old_paths, strict=True)
                },
                "replay_origin": str(origin),
                "signature_origin": str(signature_root),
            },
        )
        self.completed.add(name)
        self.record(lane=name, status="reused", exit=0, origin=str(origin))
        print(f"{name}: reverified prior receipt ({origin})", flush=True)
        return True

    def execute(self):
        self.root.mkdir(parents=True, exist_ok=True)
        with (self.root / ".lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            for folder in ("logs", "state", "raw"):
                (self.root / folder).mkdir(exist_ok=True)
            self.completed = set()
            if not self.args.smoke and shutil.disk_usage(self.root).free < 40 * 1024**3:
                raise ValueError(
                    "Phase 1 requires at least 40 GiB of free space to start or resume."
                )
            self.identity = {
                "revision": self.revision,
                "driver_revision": self.head,
                "source_sha256": fingerprint(),
                "dirty": bool(git("status", "--porcelain", "--untracked-files=normal")),
                "reference_model_sha256": sha(ROOT / "parity/reference_model.json"),
                "smoke": self.args.smoke,
                "samples": self.args.samples,
                "fixtures": str(ARCHIVE),
                "environment": {
                    key: value
                    for key, value in os.environ.items()
                    if key.startswith(
                        (
                            "CAMPAIGN_",
                            "N4M_S17A_",
                            "N4M_FPC",
                            "N4M_ONPLS_",
                            "N4M_CHILLR_",
                            "N4M_FANOVA_",
                            "N4M_AUG_REFERENCE_",
                        )
                    )
                    or key
                    in {
                        "R_LIBS",
                        "N4M_QUALIFICATION_ENVS",
                        "CUDA_VISIBLE_DEVICES",
                        "LD_LIBRARY_PATH",
                        "XDG_CACHE_HOME",
                    }
                },
            }
            identity_file = self.root / "identity.json"
            if identity_file.exists() and read(identity_file) != self.identity:
                raise ValueError(
                    f"Run identity changed. Choose a new --out directory: {self.root}"
                )
            write(identity_file, self.identity)
            write(
                self.root / "plan.json",
                {
                    name: [str(path) for path in setup[1]]
                    for name, setup in self.ready.items()
                    if name != "assemble"
                },
            )
            if not self.args.smoke:
                from lanes import OPTIONAL

                from benchmarks.cross_binding.campaign_binding_matrix import (
                    MATRIX_SCHEMA,
                    requirements,
                )

                method_ids = sorted(
                    path.stem for path in (ROOT / "catalog/methods").glob("*.yaml")
                )
                method_plan = {}
                for method in method_ids:
                    feature = OPTIONAL.get(
                        method,
                        OPTIONAL.get(
                            method.replace("diagnostics.", "model_selection.")
                        ),
                    )
                    required, not_applicable = requirements(method, feature)
                    method_plan[method] = {
                        "feature_build": feature,
                        "required": sorted(required),
                        "not_applicable": not_applicable,
                    }
                write(
                    self.root / "host-matrix-plan.json",
                    {"schema": MATRIX_SCHEMA, "methods": method_plan},
                )
            previous_plan = self.replay_origin()
            refreshed = set(self.args.lane or ()) | {"assemble"}
            wanted = set(self.ready if previous_plan else self.args.lane or self.ready)
            while any(not set(self.ready[name][4]) <= wanted for name in wanted):
                wanted.update(
                    dep for name in list(wanted) for dep in self.ready[name][4]
                )

            def run_one(name):
                if (
                    not self.args.smoke
                    and shutil.disk_usage(self.root).free < 40 * 1024**3
                ):
                    raise ValueError(f"{name}: fewer than 40 GiB of free space")
                if (
                    previous_plan
                    and name not in refreshed
                    and self.borrow(name, previous_plan)
                ):
                    return
                if name.startswith("build-"):
                    profile = name.removeprefix("build-")
                    marker = self.root / "state" / f"{name}.json"
                    receipt = self.root / "builds" / f"{profile}.json"
                    if (
                        not receipt.exists()
                        or any(not p.is_file() for p in self.build_outputs[profile])
                        or any(
                            not Path(p).is_file() or sha(p) != digest
                            for p, digest in read(receipt).get("files", {}).items()
                        )
                    ):
                        marker.unlink(missing_ok=True)
                self.run(name)

            selected = [name for name in self.ready if name in wanted]
            if self.args.parallel_lanes == 1 or previous_plan:
                for name in selected:
                    run_one(name)
            else:
                attempted = set()
                for name in selected:
                    if name.startswith("build-"):
                        run_one(name)
                        attempted.add(name)
                serial = {
                    name
                    for name in selected
                    if name == "assemble"
                }
                waiting = [name for name in selected if name not in attempted | serial]
                with ThreadPoolExecutor(max_workers=self.args.parallel_lanes) as pool:
                    running = {}
                    while waiting or running:
                        for name in list(waiting):
                            if len(running) == self.args.parallel_lanes:
                                break
                            if set(self.ready[name][4]) <= attempted:
                                waiting.remove(name)
                                running[pool.submit(run_one, name)] = name
                        if not running:
                            raise ValueError(
                                f"Unresolved campaign dependencies: {waiting}"
                            )
                        finished, _ = wait(running, return_when=FIRST_COMPLETED)
                        for task in finished:
                            task.result()
                            attempted.add(running.pop(task))
                for name in selected:
                    if name in serial:
                        run_one(name)
            if fingerprint() != self.identity["source_sha256"]:
                raise ValueError("Source or driver changed during this invocation.")
            if self.failures:
                print(
                    f"Failed or blocked lanes: {', '.join(self.failures)}",
                    file=sys.stderr,
                )
            return int(bool(self.failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--full", action="store_true")
    parser.add_argument(
        "--list", action="store_true", help="print lanes without running them"
    )
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--lane", action="append", help="select lanes and their build dependencies"
    )
    parser.add_argument(
        "--replay-from",
        type=Path,
        help="link unchanged checked lanes from an earlier run of the same candidate",
    )
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--owner-revision", default="HEAD")
    parser.add_argument("--catalog-evidence", type=Path)
    parser.add_argument("--transfer", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--parallel-lanes", type=int, default=1)
    args = parser.parse_args()
    if args.smoke == args.full:
        parser.error("Choose exactly one of --smoke or --full.")
    if min(args.samples, args.jobs, args.parallel_lanes) < 1:
        parser.error("--samples, --jobs and --parallel-lanes must be positive.")
    args.out = (args.out or BASE / ("smoke" if args.smoke else "cli")).resolve()
    if not args.out.is_relative_to(BASE.resolve()):
        parser.error(f"--out must be below {BASE}.")
    if args.replay_from:
        args.replay_from = args.replay_from.resolve(strict=True)
        if (
            args.smoke
            or not args.lane
            or not args.replay_from.is_relative_to(BASE.resolve())
        ):
            parser.error(
                "--replay-from requires a full run, an affected --lane, and a campaign root"
            )
    os.environ["CAMPAIGN_JOBS"] = str(args.jobs)
    os.environ["CAMPAIGN_PARALLEL_LANES"] = str(args.parallel_lanes)
    os.environ["CAMPAIGN_SAMPLES"] = str(args.samples)
    campaign = Campaign(args)
    campaign.plan()
    if args.list:
        for name, (steps, _, _, _, _) in campaign.ready.items():
            print(name)
            for step in steps:
                print("  " + shlex.join(list(map(str, step))))
        return 0
    if missing := set(args.lane or ()) - campaign.ready.keys():
        parser.error(f"Unknown lanes: {sorted(missing)}")
    return campaign.execute()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        raise SystemExit(1)
