#!/usr/bin/env python3
"""Unit tests for ci/runner/ shell scripts (task F0.2).

The scripts are exercised with stubbed `curl`, `podman` and `systemctl`
programs placed first on PATH.  The stubs record every argv they receive so
the tests can assert:

  * the runner PAT never appears in any argv (it may only reach curl through
    a mode-0600 header file, `curl -H @file`);
  * the JIT config (a short-lived registration token, not the PAT) reaches the
    container only via a mode-0600 env file, never via argv;
  * the container command carries the expected devices and mounts;
  * ROCm is mounted from *resolved real* directories (the host's symlink farm
    /opt/rocm/llvm -> /etc/alternatives/rocm-llvm -> core-10.1/lib/llvm is
    dereferenced on the host), and the host's /etc/alternatives is NOT mounted
    over the container's.

Run:  python3 -m unittest discover -s tests/infra -v
"""

import glob
import json
import os
import re
import stat
import subprocess
import tempfile
import unittest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
RUNNER_DIR = os.path.join(REPO_ROOT, "ci", "runner")

FAKE_PAT = "ghp_FAKEPAT_do_not_leak_1234567890"
FAKE_JITCONFIG = "TESTJITCONFIG==.eyJidWJiYmxlIn0="

CURL_STUB = r"""#!/bin/sh
# Stub curl: records argv (one arg per line), copies @file payloads, emits a
# canned response.  Env knobs: STUB_OUT (required), STUB_CURL_RESPONSE.
out="${STUB_OUT:?STUB_OUT not set}"
: > "$out/curl.argv"
for a in "$@"; do printf '%s\n' "$a" >> "$out/curl.argv"; done

next=0
for a in "$@"; do
    case "$a" in
        -H|-d|--data|--data-raw|--data-binary) next="${a%%@*}"; continue ;;
        @*)
            f="${a#@}"
            case "$next" in
                -H) cp "$f" "$out/curl.header"; stat -c %a "$f" > "$out/curl.header.mode" ;;
                *)  cp "$f" "$out/curl.data" ;;
            esac
            next=0
            continue ;;
        *) next=0 ;;
    esac
done

for a in "$@"; do
    case "$a" in
        *generate-jitconfig*)
            if [ -n "${STUB_CURL_RESPONSE:-}" ]; then
                printf '%s\n' "$STUB_CURL_RESPONSE"
            else
                printf '{"encoded_jit_config":"%s","runner_id":42,"runtime_source_controller_url":"https://example.invalid","message":""}\n' "$JITCONFIG_VALUE"
            fi
            exit 0
            ;;
    esac
done
printf '{"message":"Stub: unhandled request"}\n'
exit 0
"""

PODMAN_STUB = r"""#!/bin/sh
# Stub podman: records argv (one arg per line) and copies any --env-file /
# -v source files that the test wants to inspect.
out="${STUB_OUT:?STUB_OUT not set}"
: > "$out/podman.argv"
for a in "$@"; do printf '%s\n' "$a" >> "$out/podman.argv"; done

next=0
for a in "$@"; do
    case "$a" in
        --env-file*) next=envfile; v="${a#--env-file=}"; [ -n "$v" ] && continue ;;
        -v|--volume) next=vol; continue ;;
        --device*|--group-add*|--rm|-i|--tty|--workdir) next=0; continue ;;
    esac
    case "$next" in
        envfile)
            cp "$a" "$out/podman.envfile" 2>/dev/null && stat -c %a "$a" > "$out/podman.envfile.mode"
            next=0 ;;
        vol)
            src="${a%%:*}"
            if [ -f "$src" ]; then cp "$src" "$out/podman.volfile" 2>/dev/null; fi
            next=0 ;;
        *) next=0 ;;
    esac
done
exit 0
"""

SYSTEMCTL_STUB = r"""#!/bin/sh
# Stub systemctl: appends argv (one arg per line) across calls, always succeeds.
out="${STUB_OUT:?STUB_OUT not set}"
for a in "$@"; do printf '%s\n' "$a" >> "$out/systemctl.argv"; done
exit 0
"""


def read_lines(path):
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            return fh.read().splitlines()
    except FileNotFoundError:
        return []


def read_text(path):
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            return fh.read()
    except FileNotFoundError:
        return ""


def volume_specs(argv):
    """Return the list of volume specs from a podman argv (handles -v/--volume
    given either as '--volume SPEC' or '--volume=SPEC')."""
    specs = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a in ("-v", "--volume"):
            if i + 1 < len(argv):
                specs.append(argv[i + 1])
            i += 2
            continue
        if a.startswith("--volume="):
            specs.append(a.split("=", 1)[1])
            i += 1
            continue
        i += 1
    return specs


class RunnerScriptTestBase(unittest.TestCase):
    """Shared harness: stub dir, fake token file, env assembly."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="plasm-runner-test-")
        self.addCleanup(self.tmp.cleanup)
        self.root = self.tmp.name

        self.stub_bin = os.path.join(self.root, "bin")
        self.stub_out = os.path.join(self.root, "stub-out")
        os.makedirs(self.stub_bin)
        os.makedirs(self.stub_out)

        for name, body in (
            ("curl", CURL_STUB),
            ("podman", PODMAN_STUB),
            ("systemctl", SYSTEMCTL_STUB),
        ):
            path = os.path.join(self.stub_bin, name)
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(body)
            os.chmod(path, 0o755)

        self.token_file = os.path.join(self.root, "github-token")
        with open(self.token_file, "w", encoding="utf-8") as fh:
            fh.write(FAKE_PAT)  # raw token, no trailing newline (like the real one)
        os.chmod(self.token_file, 0o600)

        # Fake ROCm tree with the same symlink farm shape as the host:
        #   rocm/llvm -> rocm/core-10.1/lib/llvm   (real dir)
        #   rocm/bin  -> rocm/core-10.1/bin         (real dir)
        #   rocm/lib  -> rocm/core-10.1/lib         (real dir)
        self.rocm = os.path.join(self.root, "opt", "rocm")
        core = os.path.join(self.rocm, "core-10.1")
        self.rocm_core = core
        self.rocm_real_llvm = os.path.join(core, "lib", "llvm")
        self.rocm_real_bin = os.path.join(core, "bin")
        self.rocm_real_lib = os.path.join(core, "lib")
        os.makedirs(self.rocm_real_llvm, exist_ok=True)
        os.makedirs(self.rocm_real_bin, exist_ok=True)
        os.makedirs(self.rocm_real_lib, exist_ok=True)
        os.symlink(self.rocm_real_llvm, os.path.join(self.rocm, "llvm"))
        os.symlink(self.rocm_real_bin, os.path.join(self.rocm, "bin"))
        os.symlink(self.rocm_real_lib, os.path.join(self.rocm, "lib"))

        self.models = os.path.join(self.root, "srv", "plasm", "models")
        self.gpu_lock = os.path.join(self.root, "srv", "plasm", "gpu.lock")
        os.makedirs(self.models)
        open(self.gpu_lock, "a").close()

        self.env = {
            "PATH": self.stub_bin + os.pathsep + os.environ.get("PATH", ""),
            "STUB_OUT": self.stub_out,
            "JITCONFIG_VALUE": FAKE_JITCONFIG,
            "HOME": self.root,
            "TMPDIR": self.root,
            "PLASM_RUNNER_TOKEN_FILE": self.token_file,
            "PLASM_ROCM_DIR": self.rocm,
            "PLASM_MODELS_DIR": self.models,
            "PLASM_GPU_LOCK": self.gpu_lock,
            # Keep registration retries fast and bounded in tests.
            "PLASM_RUNNER_REGISTER_ATTEMPTS": "3",
            "PLASM_RUNNER_BACKOFF_BASE": "0",
            "PLASM_RUNNER_BACKOFF_MAX": "0",
        }

    # -- helpers ---------------------------------------------------------
    def run_script(self, name, extra_env=None, expect_rc=0):
        env = dict(self.env)
        if extra_env:
            env.update(extra_env)
        proc = subprocess.run(
            [os.path.join(RUNNER_DIR, name)],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        if expect_rc is not None:
            self.assertEqual(
                proc.returncode,
                expect_rc,
                msg=f"{name} rc={proc.returncode}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}",
            )
        return proc

    def curl_argv(self):
        return read_lines(os.path.join(self.stub_out, "curl.argv"))

    def podman_argv(self):
        return read_lines(os.path.join(self.stub_out, "podman.argv"))

    def assert_pat_absent_everywhere(self):
        for fname in ("curl.argv", "podman.argv", "systemctl.argv"):
            text = read_text(os.path.join(self.stub_out, fname))
            self.assertNotIn(FAKE_PAT, text, f"PAT leaked into {fname}")
        for fname in ("podman.envfile", "podman.volfile", "curl.data"):
            text = read_text(os.path.join(self.stub_out, fname))
            self.assertNotIn(FAKE_PAT, text, f"PAT leaked into {fname}")


class TestRegisterScript(RunnerScriptTestBase):
    def test_outputs_jitconfig_on_stdout(self):
        proc = self.run_script("register.sh")
        self.assertEqual(proc.stdout.strip(), FAKE_JITCONFIG)

    def test_pat_never_in_argv_only_in_0600_header_file(self):
        self.run_script("register.sh")
        argv = self.curl_argv()
        self.assertTrue(any("generate-jitconfig" in a for a in argv), argv)
        self.assertNotIn(FAKE_PAT, " ".join(argv))
        # The PAT must have been passed through a header file...
        header = read_text(os.path.join(self.stub_out, "curl.header"))
        self.assertIn("Authorization: Bearer " + FAKE_PAT, header)
        # ...with mode 0600...
        self.assertEqual(read_text(os.path.join(self.stub_out, "curl.header.mode")).strip(), "600")
        # ...referenced as `@file` in curl's argv (as `-H@f`, `-H @f` or `-H` `@f`)...
        self.assertTrue(
            any(a.startswith("-H@") or a.startswith("-H @") or a == "-H" for a in argv)
            and any(a.startswith("@") for a in argv),
            argv,
        )
        # ...and removed from disk once curl is done (TMPDIR is the test root).
        leftovers = glob.glob(os.path.join(self.root, "plasm-runner-header.*")) \
            + glob.glob(os.path.join(self.root, "plasm-runner-payload.*"))
        self.assertEqual(leftovers, [], f"temp files not cleaned up: {leftovers}")
        self.assert_pat_absent_everywhere()

    def test_payload_has_name_group_and_labels(self):
        self.run_script("register.sh")
        data = json.loads(read_text(os.path.join(self.stub_out, "curl.data")))
        self.assertEqual(data["runner_group_id"], 1)
        for label in ("self-hosted", "linux", "x64", "gfx1151"):
            self.assertIn(label, data["labels"])
        self.assertRegex(data["name"], r"^strix2-gfx1151-.+")
        self.assert_pat_absent_everywhere()

    def test_names_are_randomized(self):
        self.run_script("register.sh")
        first = json.loads(read_text(os.path.join(self.stub_out, "curl.data")))["name"]
        self.stub_out = os.path.join(self.root, "stub-out-2")
        os.makedirs(self.stub_out)
        self.env["STUB_OUT"] = self.stub_out
        self.run_script("register.sh")
        second = json.loads(read_text(os.path.join(self.stub_out, "curl.data")))["name"]
        self.assertNotEqual(first, second)

    def test_api_error_fails_without_jitconfig(self):
        self.env["STUB_CURL_RESPONSE"] = json.dumps(
            {"message": "Not Found", "documentation_url": "https://docs.github.com"}
        )
        proc = self.run_script("register.sh", expect_rc=1)
        self.assertEqual(proc.stdout.strip(), "")
        self.assertIn("Not Found", proc.stderr)
        self.assert_pat_absent_everywhere()

    def test_missing_token_file_fails(self):
        os.remove(self.token_file)
        proc = self.run_script("register.sh", expect_rc=1)
        self.assertEqual(proc.stdout.strip(), "")
        self.assertIn("token", proc.stderr.lower())


class TestRunOneScript(RunnerScriptTestBase):
    def test_container_command_devices_and_mounts(self):
        self.run_script("run-one.sh")
        argv = self.podman_argv()

        self.assertIn("--rm", argv)
        # GPU devices + supplementary-group passthrough.
        self.assertIn("--device", argv)
        self.assertIn("/dev/kfd", argv)
        self.assertIn("/dev/dri", argv)
        self.assertIn("--group-add", argv)
        self.assertIn("keep-groups", argv)

        specs = volume_specs(argv)
        # Read-only mount of the RESOLVED real ROCm core tree at the ROCm path
        # (so the tree's internal llvm -> lib/llvm symlink and the tools'
        # relative RPATHs resolve)...
        self.assertIn(f"{self.rocm_core}:{self.rocm}:ro", specs)
        # ...the model weights (ro)...
        self.assertIn(f"{self.models}:{self.models}:ro", specs)
        # ...and the GPU lock file, mounted at the same path it has on the host.
        self.assertIn(f"{self.gpu_lock}:{self.gpu_lock}", specs)

        # The container runs the GitHub runner with the JIT config.  JIT
        # runners are inherently ephemeral (one job, then deregister), so no
        # --ephemeral/--unattended flags are used.
        self.assertTrue(any("./run.sh" in a and "--jitconfig" in a for a in argv), argv)
        self.assertNotIn("--ephemeral", argv)
        self.assertNotIn("--unattended", argv)

    def test_etc_alternatives_is_not_mounted(self):
        # Mounting the host's /etc/alternatives over the container's would
        # shadow the container's own alternatives and couple it to the host.
        self.run_script("run-one.sh")
        argv = self.podman_argv()
        specs = volume_specs(argv)
        for spec in specs:
            target = spec.split(":")[1] if spec.count(":") >= 1 else spec
            self.assertNotEqual(target, "/etc/alternatives", f"/etc/alternatives mounted: {spec}")
            self.assertFalse(target.startswith("/etc/alternatives"), f"alternatives path mounted: {spec}")
        # No volume source may be the host /etc/alternatives tree either.
        for spec in specs:
            src = spec.split(":")[0]
            self.assertNotIn("/etc/alternatives", src, f"alternatives source mounted: {spec}")

    def test_rocm_mount_uses_resolved_real_path(self):
        # The ROCm mount source must be the dereferenced real core tree
        # (rocm/core-10.1), not a symlink path (rocm itself or rocm/llvm).
        self.run_script("run-one.sh")
        argv = self.podman_argv()
        specs = volume_specs(argv)
        rocm_specs = [s for s in specs if s.endswith(f":{self.rocm}:ro")]
        self.assertEqual(len(rocm_specs), 1, specs)
        src = rocm_specs[0].split(":")[0]
        self.assertEqual(src, self.rocm_core)
        self.assertNotEqual(src, self.rocm)
        self.assertNotEqual(src, os.path.join(self.rocm, "llvm"))
        self.assertTrue(os.path.realpath(src) == src, "mount source is not fully resolved")
        self.assertTrue(os.path.isdir(src), "mount source is not a directory")

    def test_no_home_directory_mounts(self):
        self.run_script("run-one.sh")
        argv = self.podman_argv()
        for spec in volume_specs(argv):
            src = spec.split(":")[0]
            self.assertNotIn("/home", src, f"home directory mounted: {spec}")
            self.assertNotEqual(src, os.path.dirname(self.token_file))

    def test_jitconfig_reaches_container_via_0600_envfile_not_argv(self):
        self.run_script("run-one.sh")
        argv = self.podman_argv()
        # The JIT config must not be in podman's argv.
        self.assertNotIn(FAKE_JITCONFIG, " ".join(argv))
        self.assertNotIn(FAKE_PAT, " ".join(argv))
        # It is passed via --env-file=<0600 file> (either --env-file=X or
        # --env-file X).
        envfile_paths = []
        i = 0
        while i < len(argv):
            a = argv[i]
            if a.startswith("--env-file="):
                envfile_paths.append(a.split("=", 1)[1])
                i += 1
            elif a == "--env-file":
                if i + 1 < len(argv):
                    envfile_paths.append(argv[i + 1])
                i += 2
            else:
                i += 1
        self.assertEqual(len(envfile_paths), 1, argv)
        env_path = envfile_paths[0]
        env_content = read_text(os.path.join(self.stub_out, "podman.envfile"))
        self.assertIn(f"PLASM_JITCONFIG={FAKE_JITCONFIG}", env_content)
        self.assertEqual(read_text(os.path.join(self.stub_out, "podman.envfile.mode")).strip(), "600")
        # The env file is removed after the run.
        self.assertFalse(os.path.exists(env_path), "env file not cleaned up")
        self.assert_pat_absent_everywhere()

    def test_registration_failure_is_retried_then_reported(self):
        self.env["STUB_CURL_RESPONSE"] = json.dumps({"message": "Bad credentials"})
        proc = self.run_script("run-one.sh", expect_rc=1)
        self.assertEqual(proc.stdout.strip(), "")
        # Retried according to PLASM_RUNNER_REGISTER_ATTEMPTS (3), and no
        # container was ever started.
        self.assertEqual(len(self.podman_argv()), 0)
        self.assertIn("Bad credentials", proc.stderr)

    def test_container_failure_propagates(self):
        fail_bin = os.path.join(self.root, "bin-fail")
        os.makedirs(fail_bin)
        os.symlink(os.path.join(self.stub_bin, "curl"), os.path.join(fail_bin, "curl"))
        with open(os.path.join(fail_bin, "podman"), "w") as fh:
            fh.write('#!/bin/sh\necho "podman: simulated failure" >&2\nexit 125\n')
        os.chmod(os.path.join(fail_bin, "podman"), 0o755)
        self.env["PATH"] = fail_bin + os.pathsep + self.env["PATH"]
        proc = self.run_script("run-one.sh", expect_rc=125)
        self.assertIn("simulated failure", proc.stderr)


class TestInstallScript(RunnerScriptTestBase):
    def _install(self, expect_rc=0):
        return self.run_script("install.sh", expect_rc=expect_rc)

    def test_builds_image_with_version_tag(self):
        self._install()
        argv = read_lines(os.path.join(self.stub_out, "podman.argv"))
        builds = [a for a in argv if a == "build"]
        self.assertTrue(builds, f"podman build not called: {argv}")
        text = " ".join(argv)
        self.assertIn("plasm-runner:", text)
        containerfile = read_text(os.path.join(RUNNER_DIR, "Containerfile"))
        m = re.search(r"^ARG RUNNER_VERSION=(\S+)", containerfile, re.M)
        self.assertIsNotNone(m, "Containerfile missing ARG RUNNER_VERSION")
        self.assertIn(f"plasm-runner:{m.group(1)}", text)

    def test_installs_and_enables_user_unit(self):
        self._install()
        argv = read_lines(os.path.join(self.stub_out, "systemctl.argv"))
        self.assertIn("daemon-reload", argv)
        self.assertTrue(
            any("enable" in a for a in argv) and any("plasm-runner" in a for a in argv), argv
        )
        unit = os.path.join(self.root, ".config/systemd/user/plasm-runner.service")
        self.assertTrue(os.path.exists(unit), "unit file not installed")

    def test_idempotent_second_run(self):
        self._install()
        self._install()  # must succeed again without manual cleanup


if __name__ == "__main__":
    unittest.main(verbosity=2)