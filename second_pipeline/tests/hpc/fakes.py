"""Stand-ins for the cluster's programs, for the tests of scripts/hpc/ and scripts/pull_results.sh.

hpc_harness.py puts one wrapper per program on PATH that runs ``python -I fakes.py <program> <arguments>``:
sbatch, squeue, sacct, sinfo, scancel, singularity, nvidia-smi and kaggle; and, inside the fake container only,
python. Every call is appended to $FAKE_STATE/calls.jsonl. The Slurm queue is $FAKE_STATE/jobs.json (sbatch only
records a job: the tests start it with Cluster.run_job). Kaggle datasets are folders $FAKE_STATE/kaggle/<owner>__<slug>/
v<N>/ (one per version). The container's /ext3/env.sh is replaced by $FAKE_STATE/ext3_env.sh, which unsets PYTHONPATH
like Project 2's.

Knobs (environment variables):
    FAKE_SBATCH_FAIL=<job name>   sbatch refuses that job       FAKE_SBATCH_CLUSTER=<name>  --parsable prints id;name
    FAKE_SQUEUE_FAIL=1            squeue fails                  FAKE_TIMELEFT=<time>        squeue's %L (time left)
    FAKE_SINFO=<text>             sinfo's output (default none) FAKE_SINFO_FAIL=1           sinfo fails
    FAKE_SACCT_FAIL=1             sacct fails                   FAKE_NO_GPU=1               nvidia-smi fails
    FAKE_KAGGLE_STATUS=a,b,...    the answers to successive ``datasets status`` calls made while it is set (then:
                                  ready; without it, always ready)
    FAKE_KAGGLE_UPLOAD=fail       create and version print an error and still exit 0 (the real CLI can)
    FAKE_KAGGLE_MAX_PAGE=<n>      a ``datasets files`` page lists at most n files
    FAKE_KAGGLE_CORRUPT=<file>    ``datasets download`` delivers that file with its first byte flipped
    FAKE_FAIL_RUNS / FAKE_HANG_RUNS / FAKE_KILL_RUNS=<run>,...   dmask.smoke/train/evaluate exits 3 / hangs / is
                                  killed with SIGKILL (exit code 137, as an out-of-memory kill)
    FAKE_NO_TORCH, FAKE_PIP_FAIL, FAKE_FETCH_FAIL, FAKE_CHECK_FAIL=1   setup's steps fail; FAKE_PIP_VERSION=<v>
                                  pip installs that version instead
"""

import csv
import json
import os
import re
import shlex
import signal
import sys
import time
from pathlib import Path

STATE = Path(os.environ["FAKE_STATE"])
GPU = "NVIDIA A100-SXM4-40GB"
NO_ACCESS = ("403 Client Error: Forbidden for url: https://api.kaggle.com/v1/datasets.DatasetApiService/"
             "GetDatasetStatus\n\nYou don't have access to this resource.")
RECORDED_ENV = ("PYTHONPATH", "PYTHONNOUSERSITE", "HF_HOME", "HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE",
                "TRANSFORMERS_OFFLINE", "DL3_DATA", "DL3_RUNS", "DL3_CODE_COMMIT", "PYTORCH_CUDA_ALLOC_CONF",
                "TOKENIZERS_PARALLELISM")


def record(program: str, argv: list[str], **extra) -> None:
    """Append one call to $FAKE_STATE/calls.jsonl."""
    with open(STATE / "calls.jsonl", "a") as f:
        f.write(json.dumps({"prog": program, "argv": argv, "cwd": os.getcwd(), **extra}) + "\n")


def error(message: str, code: int = 1) -> int:
    """Print a message to stderr and return the exit code."""
    print(message, file=sys.stderr)
    return code


def knob(name: str) -> list[str]:
    """A comma-separated knob as a list."""
    return [x for x in os.environ.get(name, "").split(",") if x]


# --- Slurm ---

def load_jobs() -> list[dict]:
    """The fake queue: every job sbatch accepted, with its state."""
    path = STATE / "jobs.json"
    return json.loads(path.read_text()) if path.exists() else []


def save_jobs(jobs: list[dict]) -> None:
    """Write the fake queue (atomically)."""
    tmp = STATE / "jobs.json.tmp"
    tmp.write_text(json.dumps(jobs, indent=1))
    tmp.replace(STATE / "jobs.json")


def sbatch(argv: list[str]) -> int:
    """sbatch [--parsable] --name=value ... <script> [args]: checks the options the scripts rely on, queues the job."""
    record("sbatch", argv)
    opts, i = {}, 0
    while i < len(argv) and argv[i].startswith("-"):
        key, eq, value = argv[i].partition("=")
        if not eq and key != "--parsable":
            return error(f"fake sbatch: options must be written --name=value: {argv[i]}", 2)
        opts[key] = value if eq else True
        i += 1
    if i >= len(argv) or not os.path.isfile(argv[i]):
        return error(f"sbatch: error: Unable to open file {argv[i] if i < len(argv) else ''}")
    jobs = load_jobs()
    dependency = opts.get("--dependency", "")
    if dependency and not (dependency.startswith("afterany:")
                           and set(dependency[9:].split(":")) <= {j["id"] for j in jobs}):
        return error(f"sbatch: error: Batch job submission failed: Job dependency problem ({dependency})")
    if "--time" in opts and not re.fullmatch(r"(\d+-)?\d+:\d\d:\d\d", opts["--time"]):
        return error(f"sbatch: error: Invalid time limit specification: {opts['--time']}")
    if opts.get("--job-name") == os.environ.get("FAKE_SBATCH_FAIL"):
        return error("sbatch: error: Batch job submission failed: Requested time limit is invalid (missing or "
                     "exceeds some limit)")
    job_id = str(max((int(j["id"]) for j in jobs), default=1000) + 1)
    jobs.append({"id": job_id, "name": opts.get("--job-name", ""), "script": argv[i], "args": argv[i + 1:],
                 "options": opts, "state": "PENDING"})
    save_jobs(jobs)
    cluster = os.environ.get("FAKE_SBATCH_CLUSTER")
    if "--parsable" in opts:
        print(job_id + (f";{cluster}" if cluster else ""))
    else:
        print(f"Submitted batch job {job_id}")
    return 0


SQUEUE_HEADERS = {"i": "JOBID", "j": "NAME", "T": "STATE", "L": "TIME_LEFT", "M": "TIME", "l": "TIME_LIMIT",
                  "S": "START_TIME", "R": "NODELIST(REASON)"}


def squeue_fields(job: dict) -> dict:
    """The squeue format letters the scripts use, for one job."""
    limit = job["options"].get("--time", "UNLIMITED")
    pending = job["state"] == "PENDING"
    reason = ("(Dependency)" if "--dependency" in job["options"] else "(Priority)") if pending else "node-1"
    return {"i": job["id"], "j": job["name"], "T": job["state"], "L": os.environ.get("FAKE_TIMELEFT", limit),
            "M": "0:00" if pending else "1:00", "l": limit, "S": "N/A", "R": reason}


def squeue_line(fmt: str, fields: dict) -> str:
    """Fill a squeue -o format such as '%.10i %j': %.N right-justifies in N columns, %N left-justifies."""
    def one(m: re.Match) -> str:
        text = fields[m.group(3)]
        if m.group(2):
            width = int(m.group(2))
            text = text[:width].rjust(width) if m.group(1) else text[:width].ljust(width)
        return text
    return re.sub(r"%(\.)?(\d+)?([a-zA-Z])", one, fmt)


def squeue(argv: list[str]) -> int:
    """squeue [-h] [-u user] [-j id] [-t states] [-n names] [-o format]: the queued and running jobs."""
    record("squeue", argv)
    if os.environ.get("FAKE_SQUEUE_FAIL"):
        return error("slurm_load_jobs error: Unable to contact slurm controller (connect failure)")
    opts, header, i = {}, True, 0
    while i < len(argv):
        if argv[i] == "-h":
            header, i = False, i + 1
        elif argv[i] in ("-u", "-j", "-t", "-n", "-o"):
            opts[argv[i]], i = argv[i + 1], i + 2
        else:
            return error(f"fake squeue: unknown option {argv[i]}", 2)
    jobs = [j for j in load_jobs() if j["state"] in ("PENDING", "RUNNING")]
    if "-j" in opts:
        jobs = [j for j in jobs if j["id"] == opts["-j"]]
        if not jobs:
            return error("slurm_load_jobs error: Invalid job id specified")
    if "-t" in opts:
        jobs = [j for j in jobs if j["state"] in opts["-t"].split(",")]
    if "-n" in opts:
        jobs = [j for j in jobs if j["name"] in opts["-n"].split(",")]
    fmt = opts.get("-o", "%.18i %.30j %.9T")
    if header:
        print(squeue_line(fmt, SQUEUE_HEADERS))
    for job in jobs:
        print(squeue_line(fmt, squeue_fields(job)))
    return 0


def sacct(argv: list[str]) -> int:
    """sacct ...: every job ever submitted, in a short form."""
    record("sacct", argv)
    if os.environ.get("FAKE_SACCT_FAIL"):
        return error("sacct: error: Problem talking to the database: Connection refused")
    print("JobID|JobName|State")
    for job in load_jobs():
        print(f"{job['id']}|{job['name']}|{job['state']}")
    return 0


def sinfo(argv: list[str]) -> int:
    """sinfo -h -p <partition> -o %l: prints $FAKE_SINFO as it is."""
    record("sinfo", argv)
    if os.environ.get("FAKE_SINFO_FAIL"):
        return error("sinfo: error: Unable to contact slurm controller (connect failure)")
    sys.stdout.write(os.environ.get("FAKE_SINFO", ""))
    return 0


def scancel(argv: list[str]) -> int:
    """scancel <id>...: marks the jobs CANCELLED."""
    record("scancel", argv)
    jobs = load_jobs()
    for job in jobs:
        if job["id"] in argv:
            job["state"] = "CANCELLED"
    save_jobs(jobs)
    return 0


def nvidia_smi(argv: list[str]) -> int:
    """nvidia-smi -L, or a --query-gpu line; fails with FAKE_NO_GPU."""
    record("nvidia-smi", argv)
    if os.environ.get("FAKE_NO_GPU"):
        return error("NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver.", 9)
    print(f"GPU 0: {GPU} (UUID: GPU-00000000-fake)" if argv == ["-L"] else f"{GPU}, 550.54.15, 40960 MiB")
    return 0


def singularity(argv: list[str]) -> int:
    """singularity exec [--nv] [--bind P]... --overlay O:ro IMAGE /bin/bash -c 'source /ext3/env.sh && ...': checks
    the overlay (read-only) and the image exist, then runs the command on the host with the fake env.sh."""
    record("singularity", argv)
    if argv[:1] != ["exec"]:
        return error("fake singularity: only exec", 255)
    i, overlay = 1, ""
    while i < len(argv) and argv[i].startswith("-"):
        if argv[i] == "--nv":
            i += 1
        elif argv[i] in ("--bind", "--overlay"):
            overlay = argv[i + 1] if argv[i] == "--overlay" else overlay
            i += 2
        else:
            return error(f"FATAL: unknown flag {argv[i]}", 255)
    image, command = argv[i], argv[i + 1:]
    if not overlay.endswith(":ro") or not os.path.isfile(overlay[:-3]):
        return error(f"FATAL: overlay {overlay!r}: not a read-only overlay file", 255)
    if not os.path.isfile(image):
        return error(f"FATAL: could not open image {image}", 255)
    prefix = "source /ext3/env.sh "
    if command[:2] != ["/bin/bash", "-c"] or not command[2].startswith(prefix):
        return error(f"fake singularity: unexpected command {command}", 255)
    script = f"source {shlex.quote(str(STATE / 'ext3_env.sh'))} {command[2][len(prefix):]}"
    os.execv("/bin/bash", ["/bin/bash", "-c", script])


# --- The container's python ---

def offline() -> bool:
    """True if the Hugging Face libraries would run offline."""
    return os.environ.get("HF_HUB_OFFLINE") == "1" or os.environ.get("TRANSFORMERS_OFFLINE") == "1"


def python_c(code: str) -> int:
    """python -c: setup's version check and zstandard check (found through PYTHONPATH, as Python would)."""
    if "zstandard" in code:
        for entry in filter(None, os.environ.get("PYTHONPATH", "").split(":")):
            init = Path(entry, "zstandard", "__init__.py")
            if init.exists():
                version = re.search(r'__version__ = "(.*)"', init.read_text()).group(1)
                if version != "0.25.0":
                    return error(f"AssertionError: {version}")
                print(f"zstandard {version} {init}")
                return 0
        return error("ModuleNotFoundError: No module named 'zstandard'")
    if "torch" in code:
        if os.environ.get("FAKE_NO_TORCH"):
            return error("ModuleNotFoundError: No module named 'torch'")
        print("python 3.12.11 torch 2.7.1+cu126 transformers 4.52.4 accelerate 1.7.0 datasets 3.6.0")
        return 0
    return error(f"fake python: unexpected -c {code!r}", 2)


def pip_install(args: list[str]) -> int:
    """python -m pip install ... --target DIR package==version: writes DIR/package/__init__.py with __version__."""
    if os.environ.get("FAKE_PIP_FAIL"):
        return error(f"ERROR: Could not find a version that satisfies the requirement {args[-1]}")
    target = Path(args[args.index("--target") + 1])
    package, version = args[-1].split("==")
    version = os.environ.get("FAKE_PIP_VERSION", version)
    (target / package).mkdir(parents=True, exist_ok=True)
    (target / package / "__init__.py").write_text(f'__version__ = "{version}"\n')
    print(f"Successfully installed {package}-{version}")
    return 0


def fetch() -> int:
    """dmask.fetch: needs the network (like the real one, it refuses to run offline); writes a few data files."""
    if offline():
        return error("fetch needs network access: unset HF_HUB_OFFLINE")
    if os.environ.get("FAKE_FETCH_FAIL"):
        print("FETCH FAILED: sha256 mismatch for model.safetensors")
        return 1
    data = Path(os.environ["DL3_DATA"])
    for name in ("model/config.json", "mmlu_pro/test.parquet", "authors_masks/biology/config.json",
                 "authors_masks/biology/model.safetensors"):
        (data / name).parent.mkdir(parents=True, exist_ok=True)
        (data / name).write_text("fake\n")
    print("FETCH OK")
    return 0


def check_setup() -> int:
    """dmask.check_setup: passes once fetch has written the data."""
    if os.environ.get("FAKE_CHECK_FAIL") or not Path(os.environ["DL3_DATA"], "model/config.json").exists():
        print("CHECK FAILED")
        return 1
    print("CHECK OK")
    return 0


def mask_files(folder: str) -> dict[str, str]:
    """One task's mask in the authors' format."""
    return {f"{folder}/biology/config.json": "{}\n", f"{folder}/biology/model.safetensors": "mask bits\n"}


def run_module(module: str, args: list[str]) -> int:
    """dmask.smoke / train / evaluate --out DIR ...: writes the kind of files the real module writes."""
    out = Path(args[args.index("--out") + 1])
    if not out.is_dir():
        return error(f"fake {module}: {out} does not exist (run.sh creates it)")
    print(f"fake {module} {out.name}: started", flush=True)
    if out.name in knob("FAKE_HANG_RUNS"):
        time.sleep(600)
    if out.name in knob("FAKE_KILL_RUNS"):
        os.kill(os.getpid(), signal.SIGKILL)
    if out.name in knob("FAKE_FAIL_RUNS"):
        return error("RuntimeError: fake failure", 3)
    files = {"run.json": '{"complete": true}\n'}
    if module == "dmask.smoke":
        files = {"smoke.json": '{"ok": true}\n'}
    elif module == "dmask.evaluate":
        files.update({"summary.json": "{}\n", "eval/authors/plain.npz": "npz\n", "eval/authors/plain.json": "{}\n"})
    else:
        files.update({"history.jsonl": "{}\n", "eval/plain.npz": "npz\n", "eval/plain.json": "{}\n"})
        if args[args.index("--method") + 1] == "dt":
            for folder in ("masks", "masks_init", "masks_wanda"):
                files.update(mask_files(folder))
            steps = "100,200,300"  # dmask.train's default; '' = none, which must arrive as an argument of its own
            if "--save_mask_steps" in args:
                i = args.index("--save_mask_steps") + 1
                if i == len(args) or args[i].startswith("--"):
                    return error("dmask.train: error: argument --save_mask_steps: expected one argument", 2)
                steps = args[i]
            for step in (s for s in steps.split(",") if s.strip()):
                files.update(mask_files(f"masks_step{int(step)}"))
    for name, text in files.items():
        (out / name).parent.mkdir(parents=True, exist_ok=True)
        (out / name).write_text(text)
    print(f"fake {module} {out.name}: done")
    return 0


def python(argv: list[str]) -> int:
    """The container's python: -c checks, pip install --target, and the dmask modules the scripts run."""
    record("python", argv, env={k: os.environ.get(k) for k in RECORDED_ENV})
    args = [a for a in argv if a != "-u"]
    if args[:1] == ["-c"]:
        return python_c(args[1])
    if args[:3] == ["-m", "pip", "install"]:
        return pip_install(args[3:])
    if args[:2] == ["-m", "dmask.fetch"]:
        return fetch()
    if args[:2] == ["-m", "dmask.check_setup"]:
        return check_setup()
    if args[:1] == ["-m"] and args[1] in ("dmask.smoke", "dmask.train", "dmask.evaluate"):
        return run_module(args[1], args[2:])
    return error(f"fake python: unexpected arguments {argv}", 2)


# --- Kaggle ---

def dataset_dir(ref: str) -> Path:
    """The folder of a fake dataset (owner/slug)."""
    return STATE / "kaggle" / ref.replace("/", "__")


def versions(ref: str) -> list[Path]:
    """A dataset's version folders, oldest first (none: the dataset does not exist)."""
    folder = dataset_dir(ref)
    return sorted(folder.glob("v*"), key=lambda p: int(p.name[1:])) if folder.exists() else []


def publish(ref: str, folder: Path, message: str) -> int:
    """A new version holding the folder's files (not its subfolders, nor the metadata file), as the CLI uploads."""
    for f in sorted(folder.iterdir()):
        if f.is_file() and f.name != "dataset-metadata.json":
            print(f"Starting upload for file {f.name}\nUpload successful: {f.name} ({f.stat().st_size}B)")
    new = dataset_dir(ref) / f"v{len(versions(ref)) + 1}"
    new.mkdir(parents=True)
    for f in folder.iterdir():
        if f.is_file() and f.name != "dataset-metadata.json":
            (new / f.name).write_bytes(f.read_bytes())
    (dataset_dir(ref) / f"message-{new.name}.txt").write_text(message)
    return 0


def kaggle(argv: list[str]) -> int:
    """kaggle datasets status|create|version|files|download, as the scripts call them (kaggle 2.2.5's syntax)."""
    write = argv[:2] in (["datasets", "create"], ["datasets", "version"])
    record("kaggle", argv, write=write)
    if argv[:1] != ["datasets"] or len(argv) < 3:
        return error(f"fake kaggle: unexpected arguments {argv}", 2)
    command, args = argv[1], argv[2:]

    def opt(name: str, default: str | None = None) -> str | None:
        return args[args.index(name) + 1] if name in args else default

    if command in ("create", "version"):
        folder = Path(opt("-p"))
        ref = json.loads((folder / "dataset-metadata.json").read_text())["id"]
        if os.environ.get("FAKE_KAGGLE_UPLOAD") == "fail":
            print(f"Dataset {'creation' if command == 'create' else 'version creation'} error: 503 Service Unavailable")
            return 0
        if command == "create":
            if versions(ref):
                print("Dataset creation error: The requested title is already in use by a dataset.")
                return 0
            publish(ref, folder, "created")
            print("Your private Dataset is being created. Please check progress at "
                  f"https://www.kaggle.com/datasets/{ref}")
            return 0
        if not versions(ref):
            print("Dataset version creation error: 404 Client Error: Not Found")
            return 0
        publish(ref, folder, opt("-m", ""))
        print(f"Dataset version is being created. Please check progress at https://www.kaggle.com/datasets/{ref}")
        return 0
    ref = args[0]
    if not versions(ref):
        return error(NO_ACCESS)
    latest = versions(ref)[-1]
    if command == "status":  # the calls are counted only while FAKE_KAGGLE_STATUS is set
        answers, counter = knob("FAKE_KAGGLE_STATUS"), dataset_dir(ref) / "status-calls.txt"
        n = int(counter.read_text()) if answers and counter.exists() else 0
        if answers:
            counter.write_text(str(n + 1))
        sys.stdout.write(answers[n] if n < len(answers) else "ready")  # the real CLI prints no newline
        return 0
    if command == "files":
        names = sorted((p.name for p in latest.iterdir()), reverse=True)  # the real listing is not sorted either
        size = min(int(opt("--page-size", "20")), int(os.environ.get("FAKE_KAGGLE_MAX_PAGE", "1000000")))
        start = int(opt("--page-token", "tok0")[3:])
        if start + size < len(names):
            print(f"Next Page Token = tok{start + size}")
        sys.stdout.flush()
        rows = csv.writer(sys.stdout)  # the real CLI writes the listing with csv.writer: lines end in CRLF
        rows.writerow(["name", "size", "creationDate"])
        for name in names[start:start + size]:
            rows.writerow([name, (latest / name).stat().st_size, "2026-12-21 05:00:00.000000"])
        return 0
    if command == "download":
        name, dest = opt("-f"), Path(opt("-p", "."))
        if not (latest / name).is_file():
            return error(f"404 Client Error: Not Found for file {name}")
        data = (latest / name).read_bytes()
        if name == os.environ.get("FAKE_KAGGLE_CORRUPT"):
            data = bytes([data[0] ^ 0xFF]) + data[1:]
        dest.mkdir(parents=True, exist_ok=True)
        (dest / name).write_bytes(data)
        return 0
    return error(f"fake kaggle: unexpected command {command}", 2)


PROGRAMS = {"sbatch": sbatch, "squeue": squeue, "sacct": sacct, "sinfo": sinfo, "scancel": scancel,
            "nvidia-smi": nvidia_smi, "singularity": singularity, "python": python, "kaggle": kaggle}

if __name__ == "__main__":
    sys.exit(PROGRAMS[sys.argv[1]](sys.argv[2:]))
