"""scripts/pull_results.sh against the fake Kaggle: only archives not pulled before, md5 checks, safe unpacking,
paging, and never a write call. Also the whole way: submit, chain 1, the early export, the pull."""

import hashlib
import io
import tarfile

import pytest

from hpc_harness import tar_members


def md5(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


def pull(cluster, dest, env: dict | None = None):
    """pull_results.sh <dest> with the fake kaggle CLI (KAGGLE is set in the cluster's environment)."""
    return cluster.run("scripts/pull_results.sh", str(dest), env=env)


def export_twice(cluster) -> list[str]:
    """Two exports with new runs in each, as two export jobs would make them; returns the archive names."""
    cluster.make_run("smoke", {"smoke.json": "{}\n", "run.log": "ok\n"})
    cluster.make_run("dt-n0d0", {"run.json": "{}\n", "masks/biology/model.safetensors": b"\x00mask\xff",
                                 "eval/plain.npz": b"npz"})
    assert cluster.run("scripts/hpc/export.sh").returncode == 0
    cluster.make_run("e-base", {"summary.json": "{}\n"})
    assert cluster.run("scripts/hpc/export.sh").returncode == 0
    return sorted(p.name for p in cluster.upload.glob("export-*.tar.gz.part"))


def files(folder) -> dict[str, bytes]:
    return {str(p.relative_to(folder)): p.read_bytes() for p in sorted(folder.rglob("*")) if p.is_file()}


def stamp(archive: str) -> str:
    return archive[len("export-"):-len(".tar.gz.part")]


def craft(cluster, members: dict[str, bytes], symlink: tuple | None = None, listed: dict | None = None) -> str:
    """A new version holding a hand-made export archive with these members (plus a symlink member) and a manifest
    listing `listed` (default: the members, with their true md5s). Returns the archive's name."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        if symlink:
            info = tarfile.TarInfo(symlink[0])
            info.type, info.linkname = tarfile.SYMTYPE, symlink[1]
            tar.addfile(info)
    archive, name = buf.getvalue(), "export-20261221T235959Z.tar.gz.part"
    listed = {n: md5(d) for n, d in members.items()} if listed is None else listed
    manifest = f"# hand-made\n{md5(archive)}  {name}\n" + "".join(f"{h}  {n}\n" for n, h in listed.items())
    cluster.kaggle_add_version({name: archive, "MANIFEST-20261221T235959Z.txt": manifest.encode()})
    return name


def test_pull_installs_every_run_and_never_writes_to_kaggle(cluster, tmp_path):
    archives = export_twice(cluster)
    cluster.clear_calls()
    dest = tmp_path / "results"
    out = pull(cluster, dest)
    assert out.returncode == 0, out.stdout + out.stderr
    for run in ("smoke", "dt-n0d0", "e-base"):
        assert files(dest / "runs" / run) == files(cluster.runs / run)
    assert (dest / "pulled.txt").read_text().splitlines() == archives
    for name in archives:
        folder = dest / "exports" / stamp(name)
        assert (folder / f"MANIFEST-{stamp(name)}.txt").exists() and (folder / "export.txt").exists()
        assert (folder / "sacct.txt").exists() and not (folder / "runs").exists()
    calls = cluster.calls("kaggle")
    assert {c["argv"][1] for c in calls} == {"status", "files", "download"} and not any(c["write"] for c in calls)
    assert not list(dest.glob(".pull.*"))


def test_pull_into_a_relative_folder(cluster):
    export_twice(cluster)
    out = pull(cluster, "results")  # relative to the checkout, where the harness runs the script
    assert out.returncode == 0, out.stdout + out.stderr
    assert files(cluster.code / "results" / "runs" / "dt-n0d0") == files(cluster.runs / "dt-n0d0")


def test_pull_downloads_only_what_it_has_not_pulled(cluster, tmp_path):
    archives = export_twice(cluster)
    dest = tmp_path / "results"
    assert pull(cluster, dest).returncode == 0
    cluster.clear_calls()
    out = pull(cluster, dest)
    assert out.returncode == 0 and "2 archive(s), 0 not pulled yet" in out.stdout
    assert not [c for c in cluster.calls("kaggle") if c["argv"][1] == "download"]
    cluster.make_run("e-authors")
    assert cluster.run("scripts/hpc/export.sh").returncode == 0
    third = max(p.name for p in cluster.upload.glob("export-*.tar.gz.part"))
    cluster.clear_calls()
    out = pull(cluster, dest)
    assert out.returncode == 0, out.stdout + out.stderr
    downloads = [c["argv"][c["argv"].index("-f") + 1] for c in cluster.calls("kaggle") if c["argv"][1] == "download"]
    assert downloads == [third, f"MANIFEST-{stamp(third)}.txt"]
    assert (dest / "runs" / "e-authors" / "DONE").exists()
    assert (dest / "pulled.txt").read_text().splitlines() == [*archives, third]


def test_pull_follows_the_listing_pages(cluster, tmp_path):
    archives = export_twice(cluster)  # 5 files: 2 archives, 2 manifests, the README
    cluster.clear_calls()
    out = pull(cluster, tmp_path / "results", env={"FAKE_KAGGLE_MAX_PAGE": "2"})
    assert out.returncode == 0, out.stdout + out.stderr
    listings = [c["argv"] for c in cluster.calls("kaggle") if c["argv"][1] == "files"]
    assert len(listings) == 3 and "--page-token" in listings[1]
    assert (tmp_path / "results" / "pulled.txt").read_text().splitlines() == archives


def test_pull_waits_while_kaggle_processes_a_version(cluster, tmp_path):
    export_twice(cluster)
    out = pull(cluster, tmp_path / "results", env={"FAKE_KAGGLE_STATUS": "running,ready"})
    assert out.returncode == 0, out.stdout + out.stderr
    assert "dataset status: running; waiting" in out.stdout


def test_a_corrupted_download_is_left_out_and_pulled_later(cluster, tmp_path):
    first, second = export_twice(cluster)
    dest = tmp_path / "results"
    out = pull(cluster, dest, env={"FAKE_KAGGLE_CORRUPT": first})
    assert out.returncode == 1
    assert f"{first}: its md5 does not match" in out.stdout
    assert f"left out (not marked pulled; see above): {first}" in out.stderr
    assert (dest / "pulled.txt").read_text().splitlines() == [second]
    assert not (dest / "runs" / "smoke").exists() and (dest / "runs" / "e-base" / "DONE").exists()
    out = pull(cluster, dest)
    assert out.returncode == 0, out.stdout + out.stderr
    assert (dest / "runs" / "smoke" / "DONE").exists()


def test_a_different_copy_already_here_is_kept_aside(cluster, tmp_path):
    export_twice(cluster)
    dest = tmp_path / "results"
    (dest / "runs" / "smoke").mkdir(parents=True)
    (dest / "runs" / "smoke" / "DONE").write_text("another copy\n")
    (dest / "runs" / "e-base").mkdir()
    for name, data in files(cluster.runs / "e-base").items():
        (dest / "runs" / "e-base" / name).write_bytes(data)
    out = pull(cluster, dest)
    assert out.returncode == 0, out.stdout + out.stderr
    [old] = (dest / "runs").glob("smoke.replaced-*")
    assert (old / "DONE").read_text() == "another copy\n"
    assert files(dest / "runs" / "smoke") == files(cluster.runs / "smoke")
    assert "e-base: already here, identical" in out.stdout


@pytest.mark.parametrize("members, symlink, why", [
    ({"./runs/x/DONE": b"", "./../evil.txt": b"evil"}, None, "holds members outside"),
    ({"./runs/x/DONE": b"", "./runs/../../evil.txt": b"evil"}, None, "holds members outside"),
    ({"./runs/x/DONE": b"", "/tmp/evil.txt": b"evil"}, None, "holds members outside"),
    ({"./runs/x/DONE": b"", "./elsewhere/evil.txt": b"evil"}, None, "holds members outside"),
    ({"./runs/x/DONE": b""}, ("./runs/x/link", "/etc/passwd"), "holds links or special files"),
])
def test_unsafe_archives_are_refused(cluster, tmp_path, members, symlink, why):
    name = craft(cluster, members, symlink)
    dest = tmp_path / "pull" / "results"
    out = pull(cluster, dest)
    assert out.returncode == 1 and f"{name}: {why}" in out.stdout
    assert (dest / "pulled.txt").read_text() == "" and not (dest / "runs" / "x").exists()
    assert not list(tmp_path.rglob("evil.txt")) and not list(tmp_path.rglob("link"))


@pytest.mark.parametrize("listed, why", [
    ({"./runs/x/DONE": md5(b"")}, "its files differ from the manifest's list"),  # extra.json is not listed
    ({"./runs/x/DONE": md5(b""), "./runs/x/extra.json": md5(b"other")}, "some files do not match"),
])
def test_files_must_match_the_manifest(cluster, tmp_path, listed, why):
    name = craft(cluster, {"./runs/x/DONE": b"", "./runs/x/extra.json": b"{}"}, listed=listed)
    out = pull(cluster, tmp_path / "results")
    assert out.returncode == 1 and f"{name}: {why}" in out.stdout
    assert not (tmp_path / "results" / "runs" / "x").exists()


def test_a_manifest_without_its_archive_is_reported(cluster, tmp_path):
    archives = export_twice(cluster)
    cluster.kaggle_add_version({"MANIFEST-20261221T235959Z.txt": b"# its archive is missing\n"})
    out = pull(cluster, tmp_path / "results")
    assert out.returncode == 1
    assert "MANIFEST-20261221T235959Z.txt is listed without export-20261221T235959Z.tar.gz.part" in out.stdout
    assert (tmp_path / "results" / "pulled.txt").read_text().splitlines() == archives  # the others are pulled


def test_pull_without_the_dataset_says_so(cluster, tmp_path):
    out = pull(cluster, tmp_path / "results")
    assert out.returncode == 1 and "cannot read the status of tarun802/dl3-hpc-results" in out.stderr


def test_the_whole_way_from_submit_to_pull(cluster, tmp_path):
    assert cluster.submit().returncode == 0
    assert cluster.run_job(cluster.job("dl3-chain1")["id"]).returncode == 0
    out = cluster.run_job(cluster.job("dl3-export")["id"])
    assert out.returncode == 0, out.stdout + out.stderr
    [archive] = cluster.upload.glob("export-*.tar.gz.part")
    assert "./logs/chain1-1001.out" not in tar_members(archive)  # the fake sbatch writes no Slurm output files
    dest = tmp_path / "results"
    out = pull(cluster, dest)
    assert out.returncode == 0, out.stdout + out.stderr
    for run in ("smoke", "e-base", "e-authors", "dt-n0d0", "fft-lr3e-6-d0"):
        assert files(dest / "runs" / run) == files(cluster.runs / run)
    assert (dest / "runs" / "dt-n0d0" / "masks_step200" / "biology" / "model.safetensors").exists()
    assert "5 finished" in out.stdout
