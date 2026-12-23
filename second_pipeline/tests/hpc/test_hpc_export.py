"""export.sh: what goes into an archive (new finished runs with masks and npz, never weights; unfinished attempts'
text files; logs), the manifest, the upload of the whole upload folder, and failures that must lose nothing."""

import hashlib
import re
import subprocess

from hpc_harness import tar_members

RESULT_FILES = {
    "run.json": "{}\n", "history.jsonl": "{}\n", "run.log": "log\n", "command.txt": "code=x\n", "gpu.txt": "A100\n",
    "eval/plain.npz": b"npz", "eval/plain.json": "{}\n",
    "masks/biology/config.json": "{}\n", "masks/biology/model.safetensors": b"mask",
    "masks_step100/biology/config.json": "{}\n", "masks_step100/biology/model.safetensors": b"mask at step 100",
    "masks_wanda/biology/model.safetensors": b"wanda", "masks_init/biology/model.safetensors": b"init",
}
NOT_RESULTS = {"model/model.safetensors": b"weights", "model.safetensors": b"weights", "optimizer.pt": b"state"}


def md5(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


def make_results(cluster) -> None:
    """Two finished runs (one with masks, weights and an oversized mask), an unfinished one, an attempt moved aside,
    and a chain log."""
    cluster.make_run("smoke", {"smoke.json": "{}\n", "run.log": "smoke\n"})
    folder = cluster.make_run("dt-n0d0", {**RESULT_FILES, **NOT_RESULTS})
    huge = folder / "masks" / "huge" / "model.safetensors"
    huge.parent.mkdir(parents=True)
    with open(huge, "wb") as f:
        f.truncate(65 * 2**20)  # 65 MiB (sparse): over the 64 MB limit for a mask file
    cluster.make_run("e-base", {"run.log": "cut\n", "eval/x/plain.npz": b"partial"}, done=False)
    cluster.make_run("e-authors.partial-20261221T010000Z", {"run.log": "first\n", "FAILED": "exit code 1\n"},
                     done=False)
    cluster.logs.mkdir(parents=True, exist_ok=True)
    (cluster.logs / "chain1-1001.out").write_text("chain log\n")


def archives(cluster) -> list:
    return sorted(cluster.upload.glob("export-*.tar.gz.part"))


def runs_in(archive) -> set[str]:
    return {name.split("/")[2] for name in tar_members(archive) if name.startswith("./runs/")}


def kaggle_writes(cluster) -> list[str]:
    return [c["argv"][1] for c in cluster.calls("kaggle") if c["write"]]


def test_export_packs_new_finished_runs_with_masks_and_never_weights(cluster):
    make_results(cluster)
    out = cluster.run("scripts/hpc/export.sh")
    assert out.returncode == 0, out.stdout + out.stderr
    [archive] = archives(cluster)
    assert re.fullmatch(r"export-\d{8}T\d{6}Z\.tar\.gz\.part", archive.name)
    stamp = archive.name[len("export-"):-len(".tar.gz.part")]
    members = tar_members(archive)
    expected = {f"./runs/smoke/{f}" for f in ("smoke.json", "run.log", "DONE")}
    expected |= {f"./runs/dt-n0d0/{f}" for f in [*RESULT_FILES, "DONE"]}
    assert {m for m in members if m.startswith("./runs/")} == expected
    assert members["./runs/dt-n0d0/masks_step100/biology/model.safetensors"] == b"mask at step 100"
    assert {m for m in members if m.startswith("./unfinished/")} == {
        "./unfinished/e-base/run.log", "./unfinished/e-authors.partial-20261221T010000Z/run.log",
        "./unfinished/e-authors.partial-20261221T010000Z/FAILED"}
    assert members["./logs/chain1-1001.out"] == b"chain log\n"
    assert {"./sacct.txt", "./squeue.txt", "./export.txt"} <= members.keys()
    summary = members["./export.txt"].decode()
    assert "new finished runs (2): dt-n0d0 smoke" in summary
    assert "unfinished attempts (2; text files only): e-authors.partial-20261221T010000Z e-base" in summary
    assert "left out of the new runs (not a result file, or too big): 4" in summary
    for name in [*NOT_RESULTS, "masks/huge/model.safetensors"]:
        assert f"  dt-n0d0/{name} (" in summary
    # the manifest: the archive's md5, then every file's
    lines = [line for line in (cluster.upload / f"MANIFEST-{stamp}.txt").read_text().splitlines()
             if not line.startswith("#")]
    assert lines[0] == f"{md5(archive.read_bytes())}  {archive.name}"
    assert dict(reversed(line.split("  ", 1)) for line in lines[1:]) == {n: md5(d) for n, d in members.items()}
    assert (cluster.root / "exported.txt").read_text().splitlines() == [f"dt-n0d0 {archive.name}",
                                                                        f"smoke {archive.name}"]
    # the upload: the whole upload folder as the dataset's first version
    [version] = cluster.kaggle_versions()
    assert sorted(p.name for p in version.iterdir()) == sorted([archive.name, f"MANIFEST-{stamp}.txt", "README.md"])
    assert kaggle_writes(cluster) == ["create"] and "is being created" in out.stdout
    assert not list((cluster.root / "outbox").glob("staging-*"))


def test_the_next_export_holds_only_new_runs_and_every_version_all_archives(cluster):
    make_results(cluster)
    assert cluster.run("scripts/hpc/export.sh").returncode == 0
    cluster.make_run("e-authors", {"summary.json": "{}\n"})
    out = cluster.run("scripts/hpc/export.sh")
    assert out.returncode == 0, out.stdout + out.stderr
    first, second = archives(cluster)
    assert runs_in(first) == {"smoke", "dt-n0d0"} and runs_in(second) == {"e-authors"}
    versions = cluster.kaggle_versions()
    assert len(versions) == 2 and {first.name, second.name} <= {p.name for p in versions[1].iterdir()}
    assert cluster.kaggle_message(versions[1]).endswith(": e-authors")
    assert kaggle_writes(cluster) == ["create", "version"]
    # nothing new: still an archive (logs, job records), and the message says so
    assert cluster.run("scripts/hpc/export.sh").returncode == 0
    assert runs_in(archives(cluster)[2]) == set()
    assert cluster.kaggle_message(cluster.kaggle_versions()[2]).endswith(": no new runs")


def test_a_failed_upload_keeps_the_archive_for_the_next_export(cluster):
    make_results(cluster)
    out = cluster.run("scripts/hpc/export.sh", env={"FAKE_KAGGLE_UPLOAD": "fail"})  # the CLI fails but exits 0
    assert out.returncode == 1
    assert "Kaggle did not confirm the upload" in out.stderr and "nothing is lost" in out.stderr
    assert "\nnext: " in out.stderr
    [first] = archives(cluster)
    assert cluster.kaggle_versions() == []
    assert cluster.run("scripts/hpc/export.sh").returncode == 0
    names = {p.name for p in cluster.kaggle_versions()[0].iterdir()}
    assert first.name in names and len([n for n in names if n.endswith(".tar.gz.part")]) == 2


def test_without_the_kaggle_key_the_archive_is_kept(cluster):
    (cluster.secrets / "kaggle.json").unlink()
    make_results(cluster)
    out = cluster.run("scripts/hpc/export.sh")
    assert out.returncode == 1 and "no Kaggle key" in out.stderr and "\nnext: " in out.stderr
    assert len(archives(cluster)) == 1 and cluster.calls("kaggle") == []


def test_export_waits_while_kaggle_processes_the_last_version(cluster):
    make_results(cluster)
    assert cluster.run("scripts/hpc/export.sh").returncode == 0
    cluster.make_run("e-authors")
    out = cluster.run("scripts/hpc/export.sh", env={"FAKE_KAGGLE_STATUS": "ready,running,ready"})
    assert out.returncode == 0, out.stdout + out.stderr
    assert "Kaggle dataset status: running; waiting" in out.stdout
    assert kaggle_writes(cluster) == ["create", "version"]


def test_job_records_failures_do_not_stop_an_export(cluster):
    make_results(cluster)
    out = cluster.run("scripts/hpc/export.sh", env={"FAKE_SACCT_FAIL": "1", "FAKE_SQUEUE_FAIL": "1"})
    assert out.returncode == 0, out.stdout + out.stderr
    members = tar_members(archives(cluster)[0])
    assert b"(sacct failed)" in members["./sacct.txt"] and b"(squeue failed)" in members["./squeue.txt"]


def test_two_exports_at_once_do_not_collide(cluster):
    make_results(cluster)
    procs = [subprocess.Popen(["bash", str(cluster.code / "scripts" / "hpc" / "export.sh")], cwd=cluster.code,
                              env={**cluster.env, "SLURM_JOB_ID": job}, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, text=True) for job in ("2001", "2002")]
    outputs = [p.communicate(timeout=120) for p in procs]
    assert [p.returncode for p in procs] == [0, 0], outputs
    assert sorted(sorted(runs_in(a)) for a in archives(cluster)) == [[], ["dt-n0d0", "smoke"]]
    exported = (cluster.root / "exported.txt").read_text().split()
    assert sorted(exported[::2]) == ["dt-n0d0", "smoke"]  # each run exported once
