"""get_code.sh (also with a private repository), status.sh, lib.sh's Slurm time parsing and the watchdog's default
cutoff, and static checks (bash -n, shellcheck) of every script."""

import os
import shutil
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from hpc_harness import GIT_ID, REPO, make_checkout

SCRIPTS = [str(p.relative_to(REPO)) for p in sorted((REPO / "scripts" / "hpc").iterdir())
           if p.suffix in (".sh", ".sbatch")] + ["scripts/pull_results.sh"]
SHELLCHECK = shutil.which(os.environ.get("SHELLCHECK") or "shellcheck")  # $SHELLCHECK, else from PATH; None if missing
HINT = ("private repository: use your GitHub username and a personal access token as the password, or make the "
        "repository public")


def git(folder: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(folder), *GIT_ID, *args], check=True, capture_output=True,
                          text=True).stdout.strip()


def private_git(folder: Path) -> Path:
    """A folder with a git that acts as if the repository were private: a fetch fails while git may not ask for a
    password (GIT_TERMINAL_PROMPT=0) and works when it may (as if a token had been typed). fetches.txt records each
    fetch's GIT_TERMINAL_PROMPT."""
    folder.mkdir()
    (folder / "git").write_text(f"""#!/bin/sh
case " $* " in *" fetch "*)
    echo "GIT_TERMINAL_PROMPT=${{GIT_TERMINAL_PROMPT-unset}}" >> "{folder}/fetches.txt"
    if [ "${{GIT_TERMINAL_PROMPT-}}" = 0 ]; then
        echo "fatal: could not read Username for 'https://github.com': terminal prompts disabled" >&2
        exit 128
    fi ;;
esac
exec "{shutil.which('git')}" "$@"
""")
    (folder / "git").chmod(0o755)
    return folder


def test_get_code_checks_out_one_folder_per_commit(cluster, tmp_path):
    remote = tmp_path / "remote"  # stands in for the public GitHub repository
    first = make_checkout(remote)
    (remote / "VERSION").write_text("2\n")
    git(remote, "add", "VERSION")
    git(remote, "commit", "-q", "-m", "two")
    second = git(remote, "rev-parse", "HEAD")
    env = {"DL3_REPO_URL": f"file://{remote}"}
    out = cluster.run("scripts/hpc/get_code.sh", "main", env=env)
    assert out.returncode == 0, out.stdout + out.stderr
    dest = Path(out.stdout.removesuffix("\n"))  # stdout is the path alone
    assert dest == cluster.root / "code" / second[:12] and f"checked out main (commit {second[:12]})" in out.stderr
    assert (dest / "VERSION").read_text() == "2\n" and git(dest, "rev-parse", "HEAD") == second
    out = cluster.run("scripts/hpc/get_code.sh", "main", env=env)
    assert "is already checked out" in out.stderr and out.stdout == f"{dest}\n"
    out = cluster.run("scripts/hpc/get_code.sh", first, env=env)  # a full commit hash
    assert out.returncode == 0, out.stdout + out.stderr
    assert out.stdout == f"{cluster.root / 'code' / first[:12]}\n"
    out = cluster.run("scripts/hpc/get_code.sh", "no-such-branch", env=env)
    assert out.returncode == 1 and "could not fetch 'no-such-branch'" in out.stderr and "\nnext: " in out.stderr
    assert HINT in out.stderr  # stdin is not a terminal: no second try
    assert out.stdout == ""  # so D=$(...) && cd "$D" stops
    assert not list((cluster.root / "code").glob(".fetch.*"))  # no temp folder left behind


def test_get_code_from_a_private_repository_asks_in_a_terminal_only(cluster, tmp_path):
    remote = tmp_path / "remote"
    commit = make_checkout(remote)
    wrap = private_git(tmp_path / "wrap")
    env = {"DL3_REPO_URL": f"file://{remote}", "PATH": f"{wrap}:{cluster.env['PATH']}"}
    # stdin is not a terminal (a job, a pipe): one fetch, the hint, exit 1, nothing waits for input
    out = cluster.run("scripts/hpc/get_code.sh", "main", env=env, timeout=60)
    assert out.returncode == 1 and out.stdout == ""
    assert "could not fetch 'main'" in out.stderr and HINT in out.stderr and "only when this runs in a terminal" in \
        out.stderr
    assert (wrap / "fetches.txt").read_text() == "GIT_TERMINAL_PROMPT=0\n"
    # in a terminal: once more, with git allowed to ask for the username and the token
    main, terminal = os.openpty()
    try:
        out = cluster.run("scripts/hpc/get_code.sh", "main", env=env, timeout=60, stdin=terminal)
    finally:
        os.close(main)
        os.close(terminal)
    assert out.returncode == 0, out.stdout + out.stderr
    assert out.stdout == f"{cluster.root / 'code' / commit[:12]}\n"  # still the path alone
    assert "trying once more, and if the repository is private, git asks for a username and a password" in out.stderr
    assert HINT in out.stderr
    assert (wrap / "fetches.txt").read_text().splitlines()[1:] == ["GIT_TERMINAL_PROMPT=0", "GIT_TERMINAL_PROMPT=1"]
    assert not list((cluster.root / "code").glob(".fetch.*"))


def test_the_watchdog_cutoff_is_tuesday_5_am_eastern_unless_set(cluster):
    out = cluster.lib('echo "$DL3_CUTOFF_UTC $(date -u -d "$DL3_CUTOFF_UTC" +%s)"', env={"DL3_CUTOFF_UTC": ""})
    value, epoch = out.stdout.split()
    tuesday_5am = datetime(2026, 12, 22, 5, tzinfo=timezone(timedelta(hours=-5)))  # Eastern Standard Time
    assert value == "2026-12-22T10:00:00Z" and int(epoch) == tuesday_5am.timestamp() and tuesday_5am.weekday() == 1
    out = cluster.lib('echo "$DL3_CUTOFF_UTC"', env={"DL3_CUTOFF_UTC": "2026-12-22T12:00:00Z"})
    assert out.stdout == "2026-12-22T12:00:00Z\n"


def test_status_shows_each_run_and_the_watchdog(cluster):
    running = cluster.add_job("dl3-chain2", state="RUNNING")
    cluster.add_job("dl3-chain3")
    cluster.add_job("jupyter", state="RUNNING")
    cluster.make_run("smoke", {"command.txt": "job=1000\nseconds=600\n"})
    cluster.make_run("e-base", {"command.txt": "job=1000\n", "FAILED": "exit code 3 (job 1000)\n"}, done=False)
    cluster.make_run("e-authors", {"command.txt": f"job={running}\n", "run.log": "loading\nstep 10 of 400\n"},
                     done=False)
    cluster.make_run("dt-n0d0", {"command.txt": "job=999\n"}, done=False)
    cluster.make_run("fft-lr3e-6-d0.partial-20261221T010000Z", done=False)
    cluster.logs.mkdir(parents=True)
    (cluster.logs / "watchdog.txt").write_text("t1 job 7: no resubmission: x\nt2 job 8: resubmitting (n 1 of 3)\n")
    (cluster.root / "auto_resubmits.txt").write_text("t2 job 8\n")
    (cluster.root / "exported.txt").write_text("smoke export-1.tar.gz.part\ne-authors export-1.tar.gz.part\n")
    (cluster.logs / "export-1002.out").write_text("[dl3 05:00:00] uploaded: a new version\n")
    (cluster.logs / "export-1003.out").write_text("error: Kaggle did not confirm the upload\n")
    out = cluster.run("scripts/hpc/status.sh")
    assert out.returncode == 0, out.stdout + out.stderr
    lines = out.stdout.splitlines()
    assert " dl3-chain2 " in out.stdout and " dl3-chain3 " in out.stdout and "jupyter" not in out.stdout
    assert "  smoke               finished in 10 min (job 1000)" in lines
    assert "  e-base              failed: exit code 3 (job 1000)" in lines
    assert f"  e-authors           running (job {running}): step 10 of 400" in lines
    assert "  dt-n0d0             cut: no DONE or FAILED, and job 999 has ended (time limit or node failure)" in lines
    assert "  fft-lr3e-6-d0       not started; 1 earlier attempt(s) moved aside" in lines
    assert "  export-1002.out: uploaded" in lines and "2 run(s) exported" in out.stdout
    assert f"  export-1003.out: not uploaded (yet): tail -n 20 {cluster.logs}/export-1003.out" in lines
    assert "  automatic resubmissions: 1 of at most 3; the watchdog's last decision:" in lines
    assert "    t2 job 8: resubmitting (n 1 of 3)" in lines


def test_status_with_nothing_yet(cluster):
    out = cluster.run("scripts/hpc/status.sh")
    assert out.returncode == 0, out.stdout + out.stderr
    assert "(none queued or running)" in out.stdout and "  smoke               not started" in out.stdout
    assert "0 archive(s)" in out.stdout and "0 run(s) exported" in out.stdout and "    (none yet)" in out.stdout


@pytest.mark.parametrize("value, minutes", [("30", 30), ("30:00", 30), ("0:20:59", 20), ("4:00:00", 240),
                                            ("07:00:00", 420), ("2-00:00:00", 2880), ("1-12", 2160),
                                            ("1-12:30", 2190), ("1-00:00:30", 1440)])
def test_to_min_reads_slurm_times(cluster, value, minutes):
    out = cluster.lib(f"to_min {value}")
    assert out.returncode == 0 and out.stdout == f"{minutes}\n"


@pytest.mark.parametrize("value", ["UNLIMITED", "garbage", "1:2:3:4", "''", "-1", "1-", "4:00:00x", "1-2:3:4:5"])
def test_to_min_rejects_anything_else(cluster, value):
    assert cluster.lib(f"to_min {value}").returncode != 0


def test_scripts_parse():
    for script in SCRIPTS:
        out = subprocess.run(["bash", "-n", script], check=False, cwd=REPO, capture_output=True, text=True)
        assert out.returncode == 0, (script, out.stderr)


@pytest.mark.skipif(SHELLCHECK is None, reason="no shellcheck on PATH or in $SHELLCHECK (pip install shellcheck-py)")
def test_shellcheck_finds_nothing():
    out = subprocess.run([SHELLCHECK, "-x", "-s", "bash", *SCRIPTS], check=False, cwd=REPO, capture_output=True,
                         text=True)
    assert out.returncode == 0, out.stdout + out.stderr
