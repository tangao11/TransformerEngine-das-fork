# Copyright (c) 2026, Hygon Information Technology Co., Ltd. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Create a CPU full-test fixture with the same wheel reuse contract as the prototype."""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path


def make_wheel(directory, generation):
    name = "hcu_ci_fixture-1.0.0-py3-none-any.whl"
    dist = "hcu_ci_fixture-1.0.0.dist-info"
    entries = {
        "hcu_ci_fixture/__init__.py": f"BUILD_GENERATION = {generation}\n",
        f"{dist}/METADATA": "Metadata-Version: 2.1\nName: hcu-ci-fixture\nVersion: 1.0.0\n",
        f"{dist}/WHEEL": "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
    }
    record = f"{dist}/RECORD"
    entries[record] = "".join(f"{path},,\n" for path in [*entries, record])
    wheel = directory / name
    with zipfile.ZipFile(wheel, "w", zipfile.ZIP_DEFLATED) as output:
        for path, content in entries.items():
            output.writestr(path, content)
    return wheel


def run_full(pr, generation):
    artifact = Path("full-artifact").resolve()
    wheel_dir = artifact / "wheel"
    wheel_dir.mkdir(parents=True)
    wheel = make_wheel(wheel_dir, generation)
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", wheel], check=True)
    files = [("L0", "test_numerics", "single-device", "PYTORCH_JIT"),
             ("L0", "test_attention", "deterministic", "NVTE_FLASH_ATTN_V4"),
             ("L1", "test_ep", "distributed", "NVTE_TORCH_COMPILE")]
    counts = {"L0": 0, "L1": 0}
    failures = []
    with tempfile.TemporaryDirectory() as scratch:
        for level, name, variant, variable in files:
            name = name if generation != 1 else f"{name}_previous"
            path = f"tests/{level.lower()}/{name}.py"
            source = artifact / "source" / path
            source.parent.mkdir(parents=True, exist_ok=True)
            source.write_text(
                "import os\nfrom hcu_ci_fixture import BUILD_GENERATION\n\n"
                "def test_original_wheel_and_configuration():\n"
                f"    assert BUILD_GENERATION == {generation}\n"
                f"    assert os.environ.get({variable!r}) == '0'\n",
                encoding="utf-8",
            )
            result = subprocess.run([sys.executable, "-m", "pytest", "-q", source], cwd=scratch,
                                    env={**os.environ, variable: "1"})
            if result.returncode != 1:
                raise RuntimeError(f"Expected an assertion failure in {path}, got {result.returncode}.")
            counts[level] += 1
            failures.append({"id": f"{level}-{counts[level]}", "level": level, "file": path,
                             "runner": "CPU fixture", "variant": variant, "env": {variable: "1"}})
    manifest = {"kind": "full", "pr": pr, "run_id": int(os.environ["GITHUB_RUN_ID"]),
                "commit": os.environ["GITHUB_SHA"], "torch": "fixture", "dtk": "fixture",
                "wheel": {"file": wheel.name, "sha256": hashlib.sha256(wheel.read_bytes()).hexdigest()},
                "failures": failures}
    (artifact / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    print(json.dumps(manifest))


if __name__ == "__main__":
    config = json.loads(Path(".github/hcu-retest-full-fixture.json").read_text(encoding="utf-8"))
    run_full(config["pr"], config["generation"])
