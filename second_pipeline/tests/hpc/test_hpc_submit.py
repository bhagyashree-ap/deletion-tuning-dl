"""submit.sh and runs.sh: the run list against DESIGN.md, the jobs submitted (names, order, dependencies, time
limits from sinfo), the dry run, every refusal, and fresh attempts for new code."""

import ast
import re
import shutil

import pytest
from hpc_harness import CHAIN1, JOBS, REPO, RUN_NAMES, design_table

KAGGLE_T4_RUNS = ["dt-nonoise", "dt-randpos", "dt-sigma0.005", "dt-sigma0.02", "dt-keepall", "dt-sharp1000"]


def test_run_list_matches_the_design_table(cluster):
    # ARGS shell-quoted as run.sh passes them on (qargs), so that an empty argument shows as ''
    out = cluster.lib('for r in "${RUNS[@]}"; do spec "$r"; a=$(qargs "${ARGS[@]}"); printf "%s|%s|%s|%s|%s\\n" '
                      '"$r" "$MODE" "${NEEDS:--}" "$BUDGET" "${a# }"; done; echo "chain1|${CHAIN1[*]}"')
    assert out.returncode == 0, out.stderr
    text = out.stdout.replace(str(cluster.root / "data"), "$DL3_DATA").replace(str(cluster.runs), "$DL3_RUNS")
    lines = text.splitlines()
    assert lines[-1] == "chain1|" + " ".join(CHAIN1)
    assert [line.split("|") for line in lines[:-1]] == design_table()
    assert len(RUN_NAMES) == 23


def test_step_masks_variants_and_the_kaggle_runs_last():
    args = {row[0]: row[4] for row in design_table()}
    for name, run_args in args.items():  # only dt-n0d0 saves step masks (for e-dt-steps and the learning curves)
        if run_args.startswith("--method dt"):
            assert run_args.endswith(" --save_mask_steps ''") == (name != "dt-n0d0"), name
    assert "--save_mask_steps 100,200,300" in args["dt-n0d0"]
    for name in ("e-authors-transfer", "e-authors-parts", "e-dt-steps"):
        assert args[name].endswith(" --variants plain"), name
    assert RUN_NAMES[:5] == CHAIN1 and RUN_NAMES[-6:] == KAGGLE_T4_RUNS  # these also run on Kaggle's T4s


def test_the_analysis_run_list_follows_the_priority_order():
    tree = ast.parse((REPO / "analysis" / "results.py").read_text())
    [runs] = [node.value for node in tree.body if isinstance(node, ast.Assign)
              and [getattr(t, "id", None) for t in node.targets] == ["RUNS"]]
    assert list(ast.literal_eval(runs)) == RUN_NAMES


def test_unknown_run_name_is_an_error(cluster):
    out = cluster.lib("spec no-such-run")
    assert out.returncode == 1 and "runs.sh has no run named 'no-such-run'" in out.stderr


def test_dry_run_prints_the_plan_and_submits_nothing(cluster):
    out = cluster.run("scripts/hpc/submit.sh", "--dry-run", env={"FAKE_SINFO": "4:00:00\n"})
    assert out.returncode == 0, out.stderr
    text = out.stdout
    assert "SETUP_OK is missing): a real submission would stop here" in text
    assert "  smoke               to run (0 failed attempt(s) with this code so far); smoke, budget 30 min\n" in text
    assert ("  e-base              to run (0 failed attempt(s) with this code so far); eval --what base --variants "
            "plain,null,bos,bos_null, needs smoke, budget 35 min\n") in text
    assert re.search(r"  e-dt-steps .*; eval --what masks --mask_root \S+/runs/dt-n0d0/masks_step100=step100 "
                     r".* --pairs own --variants plain, needs dt-n0d0, budget 45 min\n", text)
    assert ("  dt-n1d0             to run (0 failed attempt(s) with this code so far); train --method dt "
            "--noise_seed 1 --data_seed 0 --save_mask_steps '', needs smoke, budget 50 min\n") in text
    sbatch = [line for line in text.splitlines() if line.startswith("sbatch ")]
    assert [re.search(r"--job-name=(\S+)", line).group(1) for line in sbatch] == JOBS
    chain1, early, chain2, export2, chain3, final = sbatch
    assert "--time=4:00:00" in chain1 and chain1.endswith(" 240 " + " ".join(CHAIN1))  # the full limit: FFT fits
    assert "--dependency=afterany:<dl3-chain1>" in early and "--dependency=afterany:<dl3-chain1>" in chain2
    assert "--time=4:00:00" in chain2 and chain2.endswith(" 240 " + " ".join(RUN_NAMES))
    assert "--dependency=afterany:<dl3-chain2>" in export2 and export2.endswith(f"export.sbatch {cluster.code}")
    assert "--dependency=afterany:<dl3-chain2>" in chain3
    assert "--dependency=afterany:<dl3-chain3>:<dl3-export>:<dl3-export2>" in final and final.endswith(" --watchdog")
    assert "dry run: nothing was submitted" in text
    assert cluster.calls("sbatch") == [] and cluster.jobs() == []


def test_dry_run_reports_queued_jobs_instead_of_stopping(cluster):
    cluster.add_job("dl3-chain2")
    out = cluster.run("scripts/hpc/submit.sh", "--dry-run")
    assert out.returncode == 0, out.stderr
    assert "dl3 jobs are queued or running: 1001 dl3-chain2 (a real submission would stop here)" in out.stdout
    assert cluster.calls("sbatch") == []


def test_submits_three_chains_and_three_exports(cluster):
    out = cluster.submit()
    assert out.returncode == 0, out.stderr
    jobs = cluster.jobs()
    assert [j["name"] for j in jobs] == JOBS and all(j["state"] == "PENDING" for j in jobs)
    chain1, early, chain2, export2, chain3, final = jobs
    code, logs = str(cluster.code), str(cluster.logs)
    gpu = {"--account": "cs_gy_6923-2026fa", "--partition": "c12m85-a100-1", "--gres": "gpu:1",
           "--cpus-per-task": "12", "--mem": "60G", "--open-mode": "append", "--parsable": True}
    for n, job in enumerate((chain1, chain2, chain3), start=1):
        assert gpu.items() <= job["options"].items()
        assert job["options"]["--output"] == f"{logs}/chain{n}-%j.out"
        assert job["script"] == f"{code}/scripts/hpc/chain.sbatch"
    assert chain1["options"]["--time"] == "4:00:00" and "--dependency" not in chain1["options"]
    assert chain1["args"] == [code, "240", *CHAIN1]
    assert chain2["options"]["--time"] == "4:00:00" and chain2["options"]["--dependency"] == f"afterany:{chain1['id']}"
    assert chain2["args"] == [code, "240", *RUN_NAMES]
    assert chain3["options"]["--dependency"] == f"afterany:{chain2['id']}" and chain3["args"] == chain2["args"]
    cpu = {"--account": "cs_gy_6923-2026fa", "--partition": "n2c48m24", "--output": f"{logs}/export-%j.out",
           "--open-mode": "append"}
    for job in (early, export2, final):
        assert cpu.items() <= job["options"].items() and "--gres" not in job["options"]
        assert job["script"] == f"{code}/scripts/hpc/export.sbatch"
    assert early["options"]["--dependency"] == f"afterany:{chain1['id']}" and early["args"] == [code]
    assert export2["options"]["--dependency"] == f"afterany:{chain2['id']}" and export2["args"] == [code]
    assert final["options"]["--dependency"] == f"afterany:{chain3['id']}:{early['id']}:{export2['id']}"
    assert final["args"] == [code, "--watchdog"]
    assert "look once after the next full hour" in out.stdout


@pytest.mark.parametrize("sinfo, chain", [
    ("7:00:00\n", "7:00:00"),
    ("4:00:00\n", "4:00:00"),
    ("2-00:00:00\n", "7:00:00"),
    ("1-00:00:00\n", "7:00:00"),
    ("UNLIMITED\n", "7:00:00"),
    ("infinite\n", "7:00:00"),
    ("8:00:00\n", "7:00:00"),
    ("6:00:00\n", "4:00:00"),       # less than 7 hours: 4 h
    ("3:00:00\n", "3:00:00"),       # never more than the partition allows
    ("2:00:00\n", "2:00:00"),
    ("7:00:00\n4:00:00\n", "4:00:00"),  # two limits shown: the lower one
    ("45:00\n", "0:45:00"),         # MM:SS
    ("garbage\n", "4:00:00"),
    ("", "4:00:00"),                # sinfo printed nothing
    (None, "4:00:00"),              # sinfo failed
])
def test_hours_per_chain_from_sinfo(cluster, sinfo, chain):
    out = cluster.submit(env={"FAKE_SINFO_FAIL": "1"} if sinfo is None else {"FAKE_SINFO": sinfo})
    assert out.returncode == 0, out.stderr
    assert cluster.calls("sinfo")[0]["argv"] == ["-h", "-p", "c12m85-a100-1", "-o", "%l"]
    hours, minutes, _ = map(int, chain.split(":"))
    for name in ("dl3-chain1", "dl3-chain2", "dl3-chain3"):  # chain 1 too: its FFT run must fit
        assert cluster.job(name)["options"]["--time"] == chain
        assert cluster.job(name)["args"][1] == str(60 * hours + minutes)


def test_less_than_30_minutes_is_refused(cluster):
    out = cluster.submit(env={"FAKE_SINFO": "0:20:00\n"})
    assert out.returncode == 1 and "less than 30 minutes per chain" in out.stderr and "\nnext: " in out.stderr
    assert cluster.calls("sbatch") == []


@pytest.mark.parametrize("hours, chain", [("2", "2:00:00"), ("1.5", "1:30:00"), ("9", "9:00:00")])
def test_dl3_hours_overrides_sinfo(cluster, hours, chain):
    out = cluster.submit(env={"DL3_HOURS": hours})
    assert out.returncode == 0, out.stderr
    assert cluster.calls("sinfo") == []
    for name in ("dl3-chain1", "dl3-chain2", "dl3-chain3"):
        assert cluster.job(name)["options"]["--time"] == chain


@pytest.mark.parametrize("hours", ["abc", "-1", "0.25"])
def test_bad_dl3_hours_is_refused(cluster, hours):
    out = cluster.submit(env={"DL3_HOURS": hours})
    assert out.returncode == 1 and "\nnext: " in out.stderr
    assert cluster.calls("sbatch") == []


def test_chain1_is_left_out_once_its_runs_are_done(cluster):
    for name in CHAIN1:
        cluster.make_run(name)
    out = cluster.submit()
    assert out.returncode == 0, out.stderr
    assert "chain 1 is left out" in out.stdout
    chain2, export2, chain3, final = cluster.jobs()
    assert [j["name"] for j in (chain2, export2, chain3, final)] == ["dl3-chain2", "dl3-export2", "dl3-chain3",
                                                                     "dl3-final"]
    assert "--dependency" not in chain2["options"]
    assert export2["options"]["--dependency"] == chain3["options"]["--dependency"] == f"afterany:{chain2['id']}"
    assert final["options"]["--dependency"] == f"afterany:{chain3['id']}:{export2['id']}"


def test_nothing_to_submit_when_every_run_is_done(cluster):
    for name in RUN_NAMES:
        cluster.make_run(name)
    out = cluster.submit()
    assert out.returncode == 0, out.stderr
    assert "nothing to submit" in out.stdout and cluster.calls("sbatch") == []


def test_smoke_failed_twice_leaves_nothing_to_submit(cluster):
    cluster.make_run("smoke.partial-20261221T010000Z", done=False)
    cluster.make_run("smoke", {"FAILED": "exit code 1\n"}, done=False)
    out = cluster.submit()
    assert out.returncode == 0, out.stderr
    assert "nothing to submit" in out.stdout and cluster.calls("sbatch") == []


def test_a_run_failed_twice_gets_fresh_attempts_from_new_code_only(cluster):
    for name in RUN_NAMES:
        cluster.make_run(name)
    shutil.rmtree(cluster.runs / "dt-shufq")
    failed = {"command.txt": f"code={cluster.commit}\nmode=train\n", "FAILED": "exit code 3\n"}  # as run.sh writes
    cluster.make_run("dt-shufq.partial-20261221T010000Z", failed, done=False)
    cluster.make_run("dt-shufq", failed, done=False)
    # the code that failed twice (commit A): nothing left to run
    out = cluster.submit("--dry-run")
    assert "  dt-shufq            cannot run (failed 2 times with this code, or needs a run that did)" in out.stdout
    out = cluster.submit()
    assert out.returncode == 0, out.stderr
    assert "nothing to submit" in out.stdout and cluster.calls("sbatch") == []
    # new code (commit B): two fresh attempts
    new, _ = cluster.new_code()
    out = cluster.submit("--dry-run", code=new)
    assert "  dt-shufq            to run (0 failed attempt(s) with this code so far)" in out.stdout
    out = cluster.submit(code=new)
    assert out.returncode == 0, out.stderr
    assert "1 of 23 runs left: dt-shufq" in out.stdout
    assert [j["name"] for j in cluster.jobs()] == ["dl3-chain2", "dl3-export2", "dl3-chain3", "dl3-final"]
    out = cluster.run_job(cluster.job("dl3-chain2")["id"])
    assert out.returncode == 0, out.stdout + out.stderr
    assert (cluster.runs / "dt-shufq" / "DONE").exists() and len(list(cluster.runs.glob("dt-shufq.partial-*"))) == 2


def test_refuses_while_dl3_jobs_are_queued(cluster):
    cluster.add_job("jupyter", state="RUNNING")  # not a dl3 job: ignored
    queued = cluster.add_job("dl3-chain2")
    out = cluster.submit()
    assert out.returncode == 1
    assert f"dl3 jobs are queued or running: {queued} dl3-chain2; nothing is submitted" in out.stderr
    assert "\nnext: " in out.stderr and cluster.calls("sbatch") == []


def test_other_jobs_do_not_block(cluster):
    cluster.add_job("jupyter", state="RUNNING")
    out = cluster.submit()
    assert out.returncode == 0, out.stderr
    assert [j["name"] for j in cluster.jobs()][1:] == JOBS


def test_refuses_when_squeue_fails(cluster):
    out = cluster.submit(env={"FAKE_SQUEUE_FAIL": "1"})
    assert out.returncode == 1 and "squeue failed" in out.stderr and "\nnext: " in out.stderr
    assert cluster.calls("sbatch") == []


def test_refuses_before_setup_has_passed(cluster):
    out = cluster.run("scripts/hpc/submit.sh", env={"FAKE_SINFO": "4:00:00\n"})
    assert out.returncode == 1 and "setup has not passed yet" in out.stderr
    assert "next: run bash scripts/hpc/setup.sh first" in out.stderr and cluster.calls("sbatch") == []


def test_unknown_argument_is_refused(cluster):
    out = cluster.submit("--now")
    assert out.returncode == 1 and "unknown argument: --now" in out.stderr and cluster.calls("sbatch") == []


def test_a_refused_sbatch_cancels_the_jobs_submitted_before_it(cluster):
    out = cluster.submit(env={"FAKE_SBATCH_FAIL": "dl3-chain3"})
    assert out.returncode == 1
    assert "sbatch refused dl3-chain3" in out.stderr and "DL3_HOURS=2" in out.stderr
    assert {j["name"]: j["state"] for j in cluster.jobs()} == {
        "dl3-chain1": "CANCELLED", "dl3-export": "CANCELLED", "dl3-chain2": "CANCELLED", "dl3-export2": "CANCELLED"}
    assert cluster.calls("scancel")[0]["argv"] == ["1001", "1002", "1003", "1004"]


def test_cluster_name_after_the_job_id_is_dropped(cluster):
    out = cluster.submit(env={"FAKE_SBATCH_CLUSTER": "burst"})  # sbatch --parsable may print <id>;<cluster>
    assert out.returncode == 0, out.stderr
    assert cluster.job("dl3-chain2")["options"]["--dependency"] == f"afterany:{cluster.job('dl3-chain1')['id']}"


def test_auto_resubmission_skips_the_queue_check(cluster):
    cluster.add_job("dl3-final", state="RUNNING")  # the watchdog job that runs submit.sh --auto
    out = cluster.submit("--auto")
    assert out.returncode == 0, out.stderr
    assert [j["name"] for j in cluster.jobs()][1:] == JOBS
    assert cluster.calls("squeue") == [] and "look once" not in out.stdout


def test_past_the_cutoff_a_manual_submission_only_warns(cluster):
    out = cluster.submit(env={"DL3_CUTOFF_UTC": "2026-01-01T00:00:00Z"})
    assert out.returncode == 0, out.stderr
    assert "past DL3_CUTOFF_UTC" in out.stdout and len(cluster.jobs()) == len(JOBS)
