"""setup.sh: the five steps in order (online only where it must be), READY as the last line only if all passed, and a
"next:" line for every failure."""

import json

import pytest


def describe(call: dict) -> str:
    """A python call in the container, in short."""
    argv = [a for a in call["argv"] if a != "-u"]
    if argv[0] == "-c":
        return "check zstandard" if "zstandard" in argv[1] else "check versions"
    return "pip install" if argv[1] == "pip" else argv[1]


def online(call: dict) -> bool:
    env = call["env"]
    return not any(env[k] for k in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE"))


def test_setup_passes_and_prints_ready_last(cluster):
    # Offline variables in the user's shell must not reach the online steps.
    out = cluster.run("scripts/hpc/setup.sh", env={"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
    assert out.returncode == 0, out.stdout + out.stderr
    assert out.stdout.splitlines()[-1] == "READY"
    assert (cluster.root / "SETUP_OK").read_text().startswith(f"code={cluster.commit} ")
    calls = cluster.calls("python")
    assert [describe(c) for c in calls] == ["check versions", "check zstandard", "pip install", "check zstandard",
                                            "dmask.fetch", "dmask.check_setup"]
    assert [online(c) for c in calls] == [False, False, True, False, True, False]
    assert calls[2]["argv"] == ["-m", "pip", "install", "--no-cache-dir", "--upgrade", "--target",
                                f"{cluster.root}/pylib", "zstandard==0.25.0"]
    assert all(c["env"]["PYTHONPATH"].endswith(f":{cluster.root}/pylib") for c in calls)
    assert (cluster.root / "pylib" / "zstandard" / "__init__.py").exists()
    assert (cluster.root / "data" / "model" / "config.json").exists()
    [fetch_log] = cluster.logs.glob("setup-fetch-*.log")
    [check_log] = cluster.logs.glob("setup-check-*.log")
    assert "FETCH OK" in fetch_log.read_text() and "CHECK OK" in check_log.read_text()
    # the test upload created the private dataset with the README
    meta = json.loads((cluster.upload / "dataset-metadata.json").read_text())
    assert meta["id"] == "tarun802/dl3-hpc-results" and meta["licenses"] == [{"name": "CC0-1.0"}]
    assert [c["argv"][:2] for c in cluster.calls("kaggle") if c["write"]] == [["datasets", "create"]]
    [version] = cluster.kaggle_versions()
    assert [p.name for p in version.iterdir()] == ["README.md"]


def test_setup_again_skips_the_install_and_adds_a_version(cluster):
    assert cluster.run("scripts/hpc/setup.sh").returncode == 0
    cluster.clear_calls()
    out = cluster.run("scripts/hpc/setup.sh")
    assert out.returncode == 0, out.stdout + out.stderr
    assert out.stdout.splitlines()[-1] == "READY"
    assert "pip install" not in [describe(c) for c in cluster.calls("python")]
    assert [c["argv"][1] for c in cluster.calls("kaggle") if c["write"]] == ["version"]
    assert len(cluster.kaggle_versions()) == 2


@pytest.mark.parametrize("case, message", [
    ("no src/dmask", "is not a complete code checkout (no src/dmask)"),
    ("no overlay", "Project 2's environment is not at"),
    ("no image", "the container image"),
    ("no image.txt", "the container image /share/apps/images/cuda13.0.1-cudnn9.13.0-ubuntu-24.04.3.sif is missing"),
    ("no container runtime", "neither singularity nor apptainer is available"),
    ("no torch", "the container does not start, or lacks torch"),
    ("pip fails", "pip could not install zstandard 0.25.0"),
    ("pip installs another version", "zstandard 0.25.0 is not importable"),
    ("fetch fails", "the download or its checks failed"),
    ("check fails", "the offline checks failed"),
    ("no Kaggle key", "no Kaggle key at"),
    ("upload not confirmed", "Kaggle did not confirm the test upload"),
])
def test_setup_failures_say_what_to_do_next(cluster, case, message):
    (cluster.root / "SETUP_OK").write_text("an earlier setup\n")  # a failed setup must not leave it
    env = {"no torch": {"FAKE_NO_TORCH": "1"}, "pip fails": {"FAKE_PIP_FAIL": "1"},
           "pip installs another version": {"FAKE_PIP_VERSION": "0.23.0"}, "fetch fails": {"FAKE_FETCH_FAIL": "1"},
           "check fails": {"FAKE_CHECK_FAIL": "1"}, "upload not confirmed": {"FAKE_KAGGLE_UPLOAD": "fail"}}.get(case)
    if case == "no src/dmask":
        (cluster.code / "src" / "dmask" / "__init__.py").unlink()
        (cluster.code / "src" / "dmask").rmdir()
    elif case == "no overlay":
        cluster.overlay.unlink()
    elif case == "no image":
        cluster.sif.unlink()
    elif case == "no image.txt":
        (cluster.env_dir / "image.txt").unlink()
    elif case == "no container runtime":
        (cluster.bin / "singularity").unlink()
    elif case == "no Kaggle key":
        (cluster.secrets / "kaggle.json").unlink()
    out = cluster.run("scripts/hpc/setup.sh", env=env)
    assert out.returncode == 1
    lines = out.stderr.splitlines()  # the program's own output may come first
    [n] = [i for i, line in enumerate(lines) if line.startswith("error: ")]
    assert message in lines[n] and lines[n + 1].startswith("next: ")
    assert "READY" not in out.stdout and not (cluster.root / "SETUP_OK").exists()
