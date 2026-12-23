"""export.sbatch --watchdog: the final export job decides whether to resubmit (submit.sh --auto), writes the decision
before the export (so the export carries it), and never resubmits more than 3 times or after the cutoff."""

import shutil

import pytest
from hpc_harness import JOBS, RUN_NAMES, tar_members


def cancel_chains(cluster) -> str:
    """Slurm's "CANCELLED by 0" of every pending job but the final export; returns the final export's id."""
    for job in cluster.jobs():
        if job["state"] == "PENDING" and job["name"] != "dl3-final":
            cluster.set_state(job["id"], "CANCELLED")
    return [j for j in cluster.jobs() if j["name"] == "dl3-final" and j["state"] == "PENDING"][-1]["id"]


def decisions(cluster) -> list[str]:
    return (cluster.logs / "watchdog.txt").read_text().splitlines()


def test_chains_cancelled_before_they_started_are_resubmitted(cluster):
    assert cluster.submit().returncode == 0
    final = cancel_chains(cluster)
    out = cluster.run_job(final)
    assert out.returncode == 0, out.stdout + out.stderr
    [decision] = decisions(cluster)
    assert f"job {final}: resubmitting (automatic resubmission 1 of 3); 23 run(s) left: smoke " in decision
    assert len((cluster.root / "auto_resubmits.txt").read_text().splitlines()) == 1
    assert [j["name"] for j in cluster.jobs()][len(JOBS):] == JOBS
    # the decision went out with the export, which ran before the resubmission
    [archive] = sorted(cluster.upload.glob("export-*.tar.gz.part"))
    assert "resubmitting" in tar_members(archive)["./logs/watchdog.txt"].decode()


def test_a_run_failed_once_is_retried_and_after_twice_it_is_not(cluster):
    for name in RUN_NAMES:
        cluster.make_run(name)
    shutil.rmtree(cluster.runs / "dt-shufq")
    cluster.make_run("dt-shufq", {"FAILED": "exit code 1\n"}, done=False)
    assert cluster.submit().returncode == 0
    assert cluster.run_job(cancel_chains(cluster)).returncode == 0
    assert decisions(cluster)[-1].endswith("1 run(s) left: dt-shufq")
    (cluster.runs / "dt-shufq").rename(cluster.runs / "dt-shufq.partial-20261221T010000Z")  # the second attempt...
    cluster.make_run("dt-shufq", {"FAILED": "exit code 1\n"}, done=False)  # ...fails too
    jobs = len(cluster.jobs())
    assert cluster.run_job(cancel_chains(cluster)).returncode == 0
    assert "no resubmission: every run has finished, failed twice" in decisions(cluster)[-1]
    assert len(cluster.jobs()) == jobs


@pytest.mark.parametrize("failed_with, resubmits", [("this code", False), ("older code", True)])
def test_the_watchdog_counts_only_failures_with_its_own_code(cluster, failed_with, resubmits):
    for name in RUN_NAMES:
        cluster.make_run(name)
    shutil.rmtree(cluster.runs / "dt-shufq")
    assert cluster.submit().returncode == 0
    code = cluster.commit if failed_with == "this code" else "0" * 40
    for folder in ("dt-shufq.partial-20261221T010000Z", "dt-shufq"):  # two failed attempts, as run.sh leaves them
        cluster.make_run(folder, {"command.txt": f"code={code}\nmode=train\n", "FAILED": "exit code 1\n"}, done=False)
    jobs = len(cluster.jobs())
    assert cluster.run_job(cancel_chains(cluster)).returncode == 0
    if resubmits:
        assert decisions(cluster)[-1].endswith("1 run(s) left: dt-shufq")
        assert [j["name"] for j in cluster.jobs()][jobs:] == ["dl3-chain2", "dl3-export2", "dl3-chain3", "dl3-final"]
    else:
        assert "no resubmission: every run has finished, failed twice" in decisions(cluster)[-1]
        assert len(cluster.jobs()) == jobs


@pytest.mark.parametrize("case, decision", [
    ("every run done", "no resubmission: every run has finished, failed twice, or needs a run that failed twice"),
    ("smoke failed twice", "no resubmission: every run has finished, failed twice, or needs a run that failed twice"),
    ("3 resubmissions", "no resubmission: 3 automatic resubmissions already (at most 3)"),
    ("past the cutoff", "no resubmission: it is past the cutoff 2026-01-01T00:00:00Z"),
    ("cutoff not a date", "no resubmission: DL3_CUTOFF_UTC=soon is not a date"),
    ("dl3 job queued", "no resubmission: dl3 jobs are still queued or running ("),
    ("squeue fails", "no resubmission: squeue failed"),
])
def test_watchdog_does_not_resubmit(cluster, case, decision):
    assert cluster.submit().returncode == 0
    final, env = cancel_chains(cluster), {}
    if case == "every run done":
        for name in RUN_NAMES:
            cluster.make_run(name)
    elif case == "smoke failed twice":
        cluster.make_run("smoke.partial-20261221T010000Z", done=False)
        cluster.make_run("smoke", {"FAILED": "exit code 1\n"}, done=False)
    elif case == "3 resubmissions":
        (cluster.root / "auto_resubmits.txt").write_text("1\n2\n3\n")
    elif case == "past the cutoff":
        env = {"DL3_CUTOFF_UTC": "2026-01-01T00:00:00Z"}
    elif case == "cutoff not a date":
        env = {"DL3_CUTOFF_UTC": "soon"}
    elif case == "dl3 job queued":
        cluster.add_job("dl3-chain3")
    else:
        env = {"FAKE_SQUEUE_FAIL": "1"}
    jobs = len(cluster.jobs())
    out = cluster.run_job(final, env=env)
    assert out.returncode == 0, out.stdout + out.stderr
    assert decision in decisions(cluster)[-1]
    assert len(cluster.jobs()) == jobs  # nothing submitted
    assert len(sorted(cluster.upload.glob("export-*.tar.gz.part"))) == 1  # the export ran all the same


def test_at_most_three_automatic_resubmissions(cluster):
    assert cluster.submit().returncode == 0
    for _ in range(4):  # every chain is cancelled before it starts, each time
        assert cluster.run_job(cancel_chains(cluster)).returncode == 0
    found = decisions(cluster)
    for n in (1, 2, 3):
        assert f"resubmitting (automatic resubmission {n} of 3)" in found[n - 1]
    assert "no resubmission: 3 automatic resubmissions already" in found[3]
    assert len(cluster.jobs()) == len(JOBS) * 4


@pytest.mark.parametrize("name", ["dl3-export", "dl3-export2"])
def test_the_other_exports_are_not_watchdogs(cluster, name):
    assert cluster.submit().returncode == 0
    cancel_chains(cluster)
    out = cluster.run_job(cluster.job(name)["id"])
    assert out.returncode == 0, out.stdout + out.stderr
    assert not (cluster.logs / "watchdog.txt").exists() and len(cluster.jobs()) == len(JOBS)
    assert len(sorted(cluster.upload.glob("export-*.tar.gz.part"))) == 1
