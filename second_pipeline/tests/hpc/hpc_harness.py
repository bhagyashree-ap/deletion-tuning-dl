"""A stand-in cluster for the tests of scripts/hpc/ and scripts/pull_results.sh, built in a temp folder.

Cluster(tmp) lays out one user's corner of the cluster:
    scratch/tester/dl3/                 DL3_ROOT; its code/first/ is a code checkout (a git commit holding a copy of
                                        this repository's scripts/ and an empty src/dmask/)
    scratch/tester/dl2/env/             Project 2's environment: overlay.ext3 and image.txt (naming images/*.sif)
    scratch/tester/dl2/secrets/         kaggle.json
    bin/                                the fake cluster programs (fakes.py), first on PATH
    container_bin/python                the container's python, put on PATH by the fake /ext3/env.sh
    fake/                               the fakes' state: calls.jsonl, jobs.json, kaggle/
and runs the scripts with bash in a clean environment (PATH, HOME, USER=tester, the DL3_* paths, KAGGLE = the fake
CLI for pull_results.sh, a cutoff in 2099). Nothing reaches the network, Slurm or Kaggle.
"""

import json
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
FAKES = Path(__file__).resolve().with_name("fakes.py")
HOST_PROGRAMS = ("sbatch", "squeue", "sacct", "sinfo", "scancel", "singularity", "nvidia-smi", "kaggle")
DATASET = "tarun802/dl3-hpc-results"
GIT_ID = ["-c", "user.name=tester", "-c", "user.email=tester@example.com"]
CHAIN1 = ["smoke", "e-base", "e-authors", "dt-n0d0", "fft-lr3e-6-d0"]  # DESIGN.md section 9
JOBS = ["dl3-chain1", "dl3-export", "dl3-chain2", "dl3-export2", "dl3-chain3", "dl3-final"]  # one submission, in order


def design_table() -> list[list[str]]:
    """The run table of docs/DESIGN.md section 9: [name, mode, needs, budget, args] per row."""
    section = (REPO / "docs" / "DESIGN.md").read_text().split("### The run list", 1)[1].split("\n## ", 1)[0]
    rows = [line.strip().strip("|").split("|") for line in section.splitlines() if line.startswith("| ")]
    return [[cell.strip() for cell in row] for row in rows[1:]]  # rows[0] is the header


RUN_NAMES = [row[0] for row in design_table()]  # the priority order


def write_wrapper(path: Path, program: str) -> None:
    """An executable that runs fakes.py as <program>."""
    path.write_text(f'#!/bin/sh\nexec "{sys.executable}" -I "{FAKES}" {program} "$@"\n')
    path.chmod(0o755)


def make_checkout(dest: Path, version: str = "") -> str:
    """A code checkout at dest: a git repository with a copy of scripts/ and an empty src/dmask/ (plus a VERSION file
    holding ``version``, if given, so that its commit differs from another checkout's). Returns its commit."""
    shutil.copytree(REPO / "scripts" / "hpc", dest / "scripts" / "hpc")
    shutil.copy2(REPO / "scripts" / "pull_results.sh", dest / "scripts" / "pull_results.sh")
    (dest / "src" / "dmask").mkdir(parents=True)
    (dest / "src" / "dmask" / "__init__.py").write_text("")
    if version:
        (dest / "VERSION").write_text(f"{version}\n")
    git = ["git", "-C", str(dest)]
    subprocess.run([*git, "init", "-q", "-b", "main"], check=True)
    subprocess.run([*git, "add", "-A"], check=True)
    subprocess.run([*git, *GIT_ID, "commit", "-q", "-m", "code"], check=True)
    return subprocess.run([*git, "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()


def tar_members(archive: Path) -> dict[str, bytes]:
    """The regular files of a .tar.gz(.part) archive: name -> content."""
    with tarfile.open(archive, "r:gz") as tar:
        return {m.name: tar.extractfile(m).read() for m in tar.getmembers() if m.isfile()}


class Cluster:
    """The temp layout above, with helpers to run scripts, inspect the fakes' calls and start queued jobs."""

    def __init__(self, tmp: Path):
        self.tmp = tmp
        scratch = tmp / "scratch" / "tester"
        self.root = scratch / "dl3"
        self.runs, self.logs, self.upload = self.root / "runs", self.root / "logs", self.root / "outbox" / "upload"
        self.env_dir, self.secrets = scratch / "dl2" / "env", scratch / "dl2" / "secrets"
        self.state, self.bin, self.container_bin = tmp / "fake", tmp / "bin", tmp / "container_bin"
        home = tmp / "home"
        for folder in (self.root, self.env_dir, self.secrets, self.state, self.bin, self.container_bin, home):
            folder.mkdir(parents=True)
        for program in HOST_PROGRAMS:
            write_wrapper(self.bin / program, program)
        write_wrapper(self.container_bin / "python", "python")
        # Project 2's /ext3/env.sh unsets PYTHONPATH, activates the conda env (its python first on PATH) and sets
        # PYTHONNOUSERSITE.
        (self.state / "ext3_env.sh").write_text(
            f"unset PYTHONPATH\nexport PATH={self.container_bin}:$PATH PYTHONNOUSERSITE=1\n")
        self.overlay = self.env_dir / "overlay.ext3"
        self.overlay.write_bytes(b"")
        self.sif = tmp / "images" / "cuda12.6-cudnn9-ubuntu24.04.sif"
        self.sif.parent.mkdir()
        self.sif.write_bytes(b"")
        (self.env_dir / "image.txt").write_text(f"{self.sif}\n")
        (self.secrets / "kaggle.json").write_text('{"username": "tester", "key": "0"}\n')
        self.code = self.root / "code" / "first"
        self.commit = make_checkout(self.code)
        self.env = {"PATH": f"{self.bin}:/usr/local/bin:/usr/bin:/bin", "HOME": str(home), "USER": "tester",
                    "LANG": "C.UTF-8", "TZ": "UTC", "DL3_ROOT": str(self.root), "DL3_ENV_DIR": str(self.env_dir),
                    "KAGGLE_CONFIG_DIR": str(self.secrets), "KAGGLE": str(self.bin / "kaggle"),
                    "FAKE_STATE": str(self.state), "DL3_POLL_S": "0",
                    "DL3_CUTOFF_UTC": "2099-01-01T00:00:00Z"}  # the tests must not depend on today's date

    # --- running things ---
    def run(self, script: str, *args: str, env: dict | None = None, timeout: float = 120,
            code: Path | None = None, stdin=subprocess.DEVNULL) -> subprocess.CompletedProcess:
        """bash <checkout>/<script> <args>, from the checkout, in the clean environment (plus env). stdin is not a
        terminal unless given (e.g. a pty), so nothing can wait for input."""
        code = code or self.code
        return subprocess.run(["bash", str(code / script), *args], check=False, cwd=code, stdin=stdin,
                              env={**self.env, **(env or {})}, capture_output=True, text=True, timeout=timeout)

    def lib(self, snippet: str, env: dict | None = None, code: Path | None = None) -> subprocess.CompletedProcess:
        """A bash snippet run after sourcing lib.sh (for its helpers), of this checkout or of ``code``."""
        code = code or self.code
        lib = code / "scripts" / "hpc" / "lib.sh"
        return subprocess.run(["bash", "-c", f'source "{lib}" && {snippet}'], check=False, cwd=code,
                              env={**self.env, **(env or {})}, capture_output=True, text=True, timeout=60)

    def submit(self, *args: str, env: dict | None = None, code: Path | None = None) -> subprocess.CompletedProcess:
        """submit.sh (of this checkout or of ``code``) after a passed setup (SETUP_OK), with sinfo showing 4:00:00
        unless env says otherwise."""
        (self.root / "SETUP_OK").write_text("code=test\n")
        return self.run("scripts/hpc/submit.sh", *args, env={"FAKE_SINFO": "4:00:00\n", **(env or {})}, code=code)

    def new_code(self, name: str = "second") -> tuple[Path, str]:
        """A second checkout, code/<name>/, whose commit differs from the first's (new code from Claude): (its path,
        its commit)."""
        dest = self.root / "code" / name
        return dest, make_checkout(dest, version=name)

    def run_job(self, job_id: str, env: dict | None = None) -> subprocess.CompletedProcess:
        """Run a queued job as Slurm would (SLURM_JOB_ID set, state RUNNING while it runs)."""
        self.set_state(job_id, "RUNNING")
        job = next(j for j in self.jobs() if j["id"] == job_id)
        result = subprocess.run(["bash", job["script"], *job["args"]], check=False, cwd=self.code,
                                env={**self.env, "SLURM_JOB_ID": job_id, **(env or {})},
                                capture_output=True, text=True, timeout=300)
        self.set_state(job_id, "COMPLETED" if result.returncode == 0 else "FAILED")
        return result

    # --- the fake Slurm queue ---
    def jobs(self) -> list[dict]:
        """Every job the fake sbatch accepted."""
        path = self.state / "jobs.json"
        return json.loads(path.read_text()) if path.exists() else []

    def job(self, name: str) -> dict:
        """The latest job with this name."""
        return [j for j in self.jobs() if j["name"] == name][-1]

    def add_job(self, name: str, state: str = "PENDING", time: str = "4:00:00") -> str:
        """Put a job into the fake queue directly (as if submitted earlier); returns its id."""
        jobs = self.jobs()
        job_id = str(max((int(j["id"]) for j in jobs), default=1000) + 1)
        jobs.append({"id": job_id, "name": name, "script": "/dev/null", "args": [], "options": {"--time": time},
                     "state": state})
        (self.state / "jobs.json").write_text(json.dumps(jobs))
        return job_id

    def set_state(self, job_id: str, state: str) -> None:
        """Change a job's state (e.g. CANCELLED, as Slurm's hourly "CANCELLED by 0" of an unplaceable job)."""
        jobs = self.jobs()
        for job in jobs:
            if job["id"] == job_id:
                job["state"] = state
        (self.state / "jobs.json").write_text(json.dumps(jobs))

    # --- the fakes' calls ---
    def calls(self, program: str | None = None) -> list[dict]:
        """The recorded calls (of one program), oldest first."""
        path = self.state / "calls.jsonl"
        calls = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
        return [c for c in calls if program is None or c["prog"] == program]

    def clear_calls(self) -> None:
        """Forget the calls so far."""
        (self.state / "calls.jsonl").unlink(missing_ok=True)

    def module_calls(self) -> list[tuple[str, list[str]]]:
        """(module, its arguments) of every python -m dmask.* call."""
        out = []
        for call in self.calls("python"):
            args = [a for a in call["argv"] if a != "-u"]
            if args[:1] == ["-m"] and args[1].startswith("dmask."):
                out.append((args[1], args[2:]))
        return out

    # --- runs and Kaggle ---
    def make_run(self, name: str, files: dict | None = None, done: bool = True) -> Path:
        """A run folder with files (relative name -> text or bytes) and, if done, DONE."""
        folder = self.runs / name
        folder.mkdir(parents=True, exist_ok=True)
        for rel, content in (files or {"run.log": f"{name} output\n"}).items():
            (folder / rel).parent.mkdir(parents=True, exist_ok=True)
            if isinstance(content, bytes):
                (folder / rel).write_bytes(content)
            else:
                (folder / rel).write_text(content)
        if done:
            (folder / "DONE").touch()
        return folder

    def kaggle_versions(self, ref: str = DATASET) -> list[Path]:
        """The fake dataset's version folders, oldest first."""
        folder = self.state / "kaggle" / ref.replace("/", "__")
        return sorted(folder.glob("v*"), key=lambda p: int(p.name[1:])) if folder.exists() else []

    def kaggle_message(self, version: Path) -> str:
        """The message a version was uploaded with."""
        return (version.parent / f"message-{version.name}.txt").read_text()

    def kaggle_add_version(self, files: dict[str, bytes], ref: str = DATASET) -> Path:
        """A new version: the latest version's files plus these (as an upload of the whole upload folder does)."""
        old = self.kaggle_versions(ref)
        new = self.state / "kaggle" / ref.replace("/", "__") / f"v{len(old) + 1}"
        new.mkdir(parents=True)
        if old:
            for f in old[-1].iterdir():
                shutil.copy2(f, new / f.name)
        for name, data in files.items():
            (new / name).write_bytes(data)
        (new.parent / f"message-{new.name}.txt").write_text("added by a test")
        return new
