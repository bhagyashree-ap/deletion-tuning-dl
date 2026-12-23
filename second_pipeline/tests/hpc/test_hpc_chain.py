"""chain.sbatch, run.sh and lib.sh's container call: which runs a chain starts or skips, what a run leaves behind,
failures (counted per code commit), timeouts, and what the program sees inside the container (its environment, and
its arguments, an empty one included)."""

import json
import os
import subprocess
import sys
import time
from importlib.util import find_spec

import pytest
from hpc_harness import CHAIN1, REPO, make_checkout


def chain(cluster, limit: int, *runs: str, env: dict | None = None, code=None):
    """chain.sbatch <code> <limit> <runs> (of this checkout or of ``code``) as a running job (squeue knows it; its
    time left is FAKE_TIMELEFT)."""
    job_id = cluster.add_job("dl3-chain2", state="RUNNING")
    return cluster.run("scripts/hpc/chain.sbatch", str(code or cluster.code), str(limit), *runs,
                       env={"SLURM_JOB_ID": job_id, **(env or {})}, code=code)


def started(cluster) -> list[str]:
    """The runs whose program was started, in order."""
    return [args[args.index("--out") + 1].rsplit("/", 1)[1] for _, args in cluster.module_calls()]


def test_chain1_runs_its_runs_in_the_container(cluster):
    assert cluster.submit().returncode == 0
    job = cluster.job("dl3-chain1")
    out = cluster.run_job(job["id"])
    assert out.returncode == 0, out.stdout + out.stderr
    assert started(cluster) == CHAIN1
    assert all((cluster.runs / r / "DONE").exists() for r in CHAIN1)
    assert [m for m, _ in cluster.module_calls()] == ["dmask.smoke", "dmask.evaluate", "dmask.evaluate",
                                                      "dmask.train", "dmask.train"]
    assert cluster.module_calls()[2][1] == [
        "--out", f"{cluster.runs}/e-authors", "--what", "masks", "--mask_root",
        f"{cluster.root}/data/authors_masks=authors", "--pairs", "own", "--variants", "plain,null,bos,bos_null"]
    # what run.sh leaves behind
    folder = cluster.runs / "dt-n0d0"
    command = dict(line.split("=", 1) for line in (folder / "command.txt").read_text().splitlines())
    args = ("--method dt --noise_seed 0 --data_seed 0 --save_mask_steps 100,200,300 "
            "--eval_variants plain,null,bos,bos_null")
    assert command["code"] == cluster.commit and command["mode"] == "train" and command["args"] == args
    assert command["command"] == f"python -u -m dmask.train --out {folder} {args}"
    assert command["job"] == job["id"] and command["node"] and command["start"].endswith("Z")
    assert int(command["seconds"]) >= 0
    assert (folder / "gpu.txt").read_text().startswith("NVIDIA A100-SXM4-40GB")
    assert "fake dmask.train dt-n0d0: done" in (folder / "run.log").read_text()
    assert (folder / "masks_step300" / "biology" / "model.safetensors").exists()
    assert "fake dmask.train dt-n0d0: done" in (cluster.logs / f"dt-n0d0-{job['id']}.out").read_text()


def test_the_program_sees_the_offline_environment_set_after_env_sh(cluster):
    assert cluster.submit().returncode == 0
    # A PYTHONPATH in the job's environment must not leak in: /ext3/env.sh unsets it, lib.sh sets its own after.
    assert cluster.run_job(cluster.job("dl3-chain1")["id"], env={"PYTHONPATH": "/somewhere/else"}).returncode == 0
    code, root = cluster.code, cluster.root
    expected = {
        "PYTHONPATH": f"{code}/src:{code}/third_party/deleting_weights/src:{root}/pylib", "PYTHONNOUSERSITE": "1",
        "HF_HOME": f"{root}/hf", "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "DL3_DATA": f"{root}/data", "DL3_RUNS": f"{root}/runs", "DL3_CODE_COMMIT": cluster.commit,
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "TOKENIZERS_PARALLELISM": "false"}
    for call in cluster.calls("python"):
        assert call["env"] == expected and call["cwd"] == str(code)
    argv = cluster.calls("singularity")[0]["argv"]
    # the GPU (--nv), DL3_ROOT bound (the checkout is inside it), Project 2's overlay read-only, its image
    assert argv[:7] == ["exec", "--nv", "--bind", str(root), "--overlay", f"{cluster.overlay}:ro", str(cluster.sif)]


def test_a_checkout_outside_dl3_root_is_bound_and_a_dirty_one_marked(cluster, tmp_path):
    code = tmp_path / "elsewhere"
    commit = make_checkout(code)
    (code / "scripts" / "hpc" / "README.md").write_text("changed\n")  # a tracked file changed: -dirty
    out = cluster.run("scripts/hpc/run.sh", "smoke", str(code), "smoke", code=code, env={"FAKE_NO_GPU": "1"})
    assert out.returncode == 0, out.stdout + out.stderr
    argv = cluster.calls("singularity")[0]["argv"]
    assert argv[:5] == ["exec", "--bind", str(cluster.root), "--bind", str(code)]  # no GPU: no --nv
    env = cluster.calls("python")[0]["env"]
    assert env["PYTHONPATH"].startswith(f"{code}/src:") and env["DL3_CODE_COMMIT"] == f"{commit}-dirty"
    assert (cluster.runs / "smoke" / "command.txt").read_text().startswith(f"code={commit}-dirty\n")


def test_chain_skips_finished_blocked_failed_and_too_long_runs(cluster):
    cluster.make_run("smoke")
    cluster.make_run("e-base")
    cluster.make_run("dt-n1d0.partial-20261221T010000Z", done=False)  # two failed attempts
    cluster.make_run("dt-n1d0", {"FAILED": "exit code 1\n"}, done=False)
    out = chain(cluster, 240, "e-base", "dt-n1d0", "e-dt-steps", "e-authors", "dt-n0d0",
                env={"FAKE_TIMELEFT": "0:40:00"})  # 40 - 5 = 35 minutes: e-authors (35) fits, dt-n0d0 (60) not
    assert out.returncode == 0, out.stdout + out.stderr
    assert "e-base: finished already, skipped" in out.stdout
    assert "dt-n1d0: failed 2 times, not tried again" in out.stdout
    assert "e-dt-steps: skipped, dt-n0d0 has not finished" in out.stdout
    assert "dt-n0d0: needs 60 minutes, 35 left: left to the next chain" in out.stdout
    assert started(cluster) == ["e-authors"]
    assert (cluster.runs / "e-authors" / "DONE").exists() and not (cluster.runs / "dt-n0d0").exists()


def test_without_slurm_time_left_comes_from_the_limit(cluster):
    cluster.make_run("smoke")
    out = cluster.run("scripts/hpc/chain.sbatch", str(cluster.code), "40", "e-base", "dt-n0d0")
    assert out.returncode == 0, out.stdout + out.stderr
    assert started(cluster) == ["e-base"] and "dt-n0d0: needs 60 minutes, 35 left" in out.stdout


def test_an_unfinished_attempt_is_moved_aside_and_failures_are_counted(cluster):
    cluster.make_run("smoke")
    cluster.make_run("e-base", {"run.log": "attempt 1\n"}, done=False)  # cut by a time limit: no DONE, no FAILED
    out = chain(cluster, 240, "e-base", "e-authors", "dt-n0d0", env={"FAKE_FAIL_RUNS": "e-authors"})
    assert out.returncode == 0, out.stdout + out.stderr
    aside = list(cluster.runs.glob("e-base.partial-*"))
    assert len(aside) == 1 and (aside[0] / "run.log").read_text() == "attempt 1\n"
    assert (cluster.runs / "e-base" / "DONE").exists()
    assert (cluster.runs / "e-authors" / "FAILED").read_text().startswith("exit code 3 (job ")
    assert not (cluster.runs / "e-authors" / "DONE").exists()
    assert (cluster.runs / "dt-n0d0" / "DONE").exists()  # a failure does not stop the chain
    # a second attempt fails too; then the run is not tried again
    assert chain(cluster, 240, "e-authors", env={"FAKE_FAIL_RUNS": "e-authors"}).returncode == 0
    assert len(list(cluster.runs.glob("e-authors.partial-*"))) == 1
    out = chain(cluster, 240, "e-authors")
    assert "e-authors: failed 2 times, not tried again" in out.stdout
    assert started(cluster).count("e-authors") == 2


def test_a_run_failed_twice_is_tried_again_by_new_code_only(cluster):
    cluster.make_run("smoke")
    failed = {"command.txt": f"code={cluster.commit}\nmode=train\n", "FAILED": "exit code 3\n"}  # as run.sh writes
    cluster.make_run("dt-n1d0.partial-20261221T010000Z", failed, done=False)
    cluster.make_run("dt-n1d0", failed, done=False)
    out = chain(cluster, 240, "dt-n1d0")  # the same code (commit A): not tried again
    assert out.returncode == 0, out.stdout + out.stderr
    assert "dt-n1d0: failed 2 times, not tried again with this code" in out.stdout and started(cluster) == []
    new, commit = cluster.new_code()  # new code (commit B): two fresh attempts
    out = chain(cluster, 240, "dt-n1d0", code=new, env={"FAKE_FAIL_RUNS": "dt-n1d0"})
    assert out.returncode == 0, out.stdout + out.stderr
    assert started(cluster) == ["dt-n1d0"]
    assert (cluster.runs / "dt-n1d0" / "command.txt").read_text().startswith(f"code={commit}\n")
    assert chain(cluster, 240, "dt-n1d0", code=new).returncode == 0  # its second attempt passes
    assert started(cluster) == ["dt-n1d0", "dt-n1d0"] and (cluster.runs / "dt-n1d0" / "DONE").exists()
    assert len(list(cluster.runs.glob("dt-n1d0.partial-*"))) == 3  # every failed attempt is kept


def test_failed_attempts_count_only_attempts_made_with_this_code(cluster):
    new, commit = cluster.new_code()
    old = cluster.commit
    cluster.make_run("dt-n1d0.partial-20261221T010000Z", {"command.txt": f"code={old}\nmode=train\n"}, done=False)
    cluster.make_run("dt-n1d0.partial-20261221T020000Z", {"command.txt": f"code={commit}\nmode=train\n"}, done=False)
    cluster.make_run("dt-n1d0.partial-20261221T030000Z", {"run.log": "no command.txt\n"}, done=False)  # any code's
    cluster.make_run("dt-n1d0", {"command.txt": f"code={old}-dirty\n", "FAILED": "exit code 1\n"}, done=False)
    count = ('echo "$(failed_attempts dt-n1d0) $DL3_THIS_COMMIT"; '
             'if can_run dt-n1d0; then echo can; else echo cannot; fi')
    assert cluster.lib(count).stdout == f"2 {old}\ncannot\n"
    assert cluster.lib(count, code=new).stdout == f"2 {commit}\ncannot\n"
    assert cluster.lib(count, env={"DL3_MAX_FAILS": "3"}).stdout == f"2 {old}\ncan\n"  # the cap can be raised


def test_an_empty_argument_reaches_argparse_as_an_empty_string(cluster):
    """--save_mask_steps '' (no step masks) survives chain.sbatch, run.sh and the container's bash -c."""
    cluster.make_run("smoke")
    out = chain(cluster, 240, "dt-n1d0", "dt-n0d0")
    assert out.returncode == 0, out.stdout + out.stderr
    args = {a[a.index("--out") + 1].rsplit("/", 1)[1]: a for _, a in cluster.module_calls()}
    assert args["dt-n1d0"] == ["--out", f"{cluster.runs}/dt-n1d0", "--method", "dt", "--noise_seed", "1",
                               "--data_seed", "0", "--save_mask_steps", ""]
    assert args["dt-n0d0"][args["dt-n0d0"].index("--save_mask_steps") + 1] == "100,200,300"
    command = dict(line.split("=", 1) for line in (cluster.runs / "dt-n1d0" / "command.txt").read_text().splitlines())
    assert command["command"].endswith(" --save_mask_steps ''")
    assert not list((cluster.runs / "dt-n1d0").glob("masks_step*"))
    assert sorted(p.name for p in (cluster.runs / "dt-n0d0").glob("masks_step*")) == [
        "masks_step100", "masks_step200", "masks_step300"]
    if find_spec("torch") is None:
        pytest.skip("torch is not installed: dmask.train's parser cannot be imported")
    # dmask.train's own parser, on exactly the arguments the program received: '' means no step masks
    parse = ("import json, sys\nfrom dmask.train import parse_args\n"
             "print(json.dumps([parse_args(a).save_mask_steps for a in json.loads(sys.argv[1])]))")
    path = f"{REPO}/src{os.pathsep}{REPO}/third_party/deleting_weights/src"
    parsed = subprocess.run([sys.executable, "-c", parse, json.dumps([args["dt-n1d0"], args["dt-n0d0"]])], check=False,
                            env={**os.environ, "PYTHONPATH": path}, capture_output=True, text=True, timeout=300)
    assert parsed.returncode == 0, parsed.stderr
    assert json.loads(parsed.stdout.splitlines()[-1]) == [[], [100, 200, 300]]


def test_a_hanging_run_is_timed_out_and_the_chain_goes_on(cluster):
    cluster.make_run("smoke")
    start = time.time()
    out = chain(cluster, 240, "e-base", "e-authors", env={"FAKE_HANG_RUNS": "e-base", "DL3_RUN_TIMEOUT": "2"})
    assert out.returncode == 0, out.stdout + out.stderr
    assert time.time() - start < 60  # the hanging program was killed, not waited for (it sleeps 600 s)
    assert (cluster.runs / "e-base" / "FAILED").read_text().startswith("timed out after 0 min (job ")
    assert (cluster.runs / "e-authors" / "DONE").exists()


def test_a_killed_run_says_out_of_memory_or_timeout_kill(cluster):
    cluster.make_run("smoke")
    out = chain(cluster, 240, "e-base", env={"FAKE_KILL_RUNS": "e-base"})
    assert out.returncode == 0, out.stdout + out.stderr
    assert (cluster.runs / "e-base" / "FAILED").read_text().startswith("killed (exit code 137: out of memory")


def test_no_gpu_stops_the_chain_before_any_run(cluster):
    out = chain(cluster, 240, "smoke", "e-base", env={"FAKE_NO_GPU": "1"})
    assert out.returncode == 1 and "no GPU visible" in out.stderr
    assert cluster.module_calls() == [] and not (cluster.runs / "smoke").exists()


def test_run_sh_never_writes_into_an_existing_folder(cluster):
    cluster.make_run("e-base", done=False)
    out = cluster.run("scripts/hpc/run.sh", "e-base", str(cluster.code), "eval", "--what", "base")
    assert out.returncode == 1 and "move it aside first" in out.stderr and cluster.module_calls() == []


def test_run_sh_does_nothing_for_a_finished_run(cluster):
    cluster.make_run("e-base")
    out = cluster.run("scripts/hpc/run.sh", "e-base", str(cluster.code), "eval", "--what", "base")
    assert out.returncode == 0 and "has finished already" in out.stdout and cluster.module_calls() == []


@pytest.mark.parametrize("broken, message", [
    ("overlay", "Project 2's environment is not at"),
    ("image", "the container image"),
    ("runtime", "neither singularity nor apptainer is available"),
])
def test_container_problems_say_what_to_do(cluster, broken, message):
    if broken == "overlay":
        cluster.overlay.unlink()
    elif broken == "image":
        cluster.sif.unlink()
    else:
        (cluster.bin / "singularity").unlink()
    out = cluster.run("scripts/hpc/run.sh", "smoke", str(cluster.code), "smoke")
    assert out.returncode == 1
    text = out.stdout + out.stderr  # run.sh sends the container's output (and this message) to run.log too
    assert f"error: {message}" in text and "\nnext: " in text
    assert not (cluster.runs / "smoke" / "DONE").exists()
