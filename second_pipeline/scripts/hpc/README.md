# Running on NYU HPC (Slurm)

All GPU work of this project runs on NYU HPC Cloud Bursting: Open OnDemand at https://ood.burst.hpc.nyu.edu (NYU
VPN), Slurm account `cs_gy_6923-2026fa`, one A100 40GB per job (partition `c12m85-a100-1`). Tarun runs these scripts;
Claude cannot reach the cluster and receives the results through the private Kaggle dataset `tarun802/dl3-hpc-results`.
The scripts are adapted from Project 2's, which ran on this cluster, and reuse Project 2's Python environment
(`/scratch/$USER/dl2/env`, read-only) and Kaggle key (`/scratch/$USER/dl2/secrets/kaggle.json`).

## The first session (about 20 minutes)

1. Connect to the NYU VPN, open https://ood.burst.hpc.nyu.edu, start a **Jupyter** session on the CPU partition
   `n2c48m24` (account `cs_gy_6923-2026fa`, 1 hour is enough) and open a terminal in it.
2. Get the code. If the repository is still private, git asks for a username and a password: your GitHub username,
   and as the password a personal access token that can read the repository (github.com > Settings > Developer
   settings > Personal access tokens). Once it is public, nothing is asked.
   ```bash
   git clone https://github.com/tarun802/deletion-mask-study.git /scratch/$USER/dl3/code/first
   cd /scratch/$USER/dl3/code/first
   ```
3. Set up (about 10 minutes: model, MMLU-Pro and the authors' masks download, checks, a Kaggle test upload). The
   last line must be `READY`; otherwise the lines starting with `error:` and `next:` say what to do.
   ```bash
   bash scripts/hpc/setup.sh
   ```
4. Submit. It prints the job ids (and refuses if dl3 jobs are already queued).
   ```bash
   bash scripts/hpc/submit.sh
   ```
5. After the next full hour, look once and tell Claude what it shows (pending jobs that cannot get a node are
   cancelled on the hour, so that is when the first answer is known):
   ```bash
   squeue -u $USER
   ```

That is all. The rest runs by itself:

| job | what | when |
|---|---|---|
| `dl3-chain1` | smoke test, base and authors' evaluations, DT and FFT (the first 5 runs; 4 or 7 h limit, from `sinfo`, as the other chains: what does not fit goes to chain 2) | when an A100 is free |
| `dl3-export` | the early export: chain 1's results go to Kaggle; Claude checks them | after chain 1 |
| `dl3-chain2` | every run not finished yet, in priority order (4 or 7 h limit, from `sinfo`) | after chain 1 |
| `dl3-export2` | the second export: chain 2's results go to Kaggle | after chain 2 |
| `dl3-chain3` | the same as chain 2, for what chain 2 could not finish | after chain 2 |
| `dl3-final` | the final export, and the watchdog: if runs are left and nothing of ours is queued, it submits again (at most 3 times, not after Tue 5 am ET) | after chain 3 and both exports |

Each chain skips finished runs and starts a run only if it has the run's time budget left, so a chain that never got
a node costs nothing: the next one takes over its runs. A run that fails twice with the same code is not tried again;
new code from Claude (below) gives it two fresh attempts.

## Checking

```bash
cd /scratch/$USER/dl3/code/first                  # or whichever checkout you submitted from
bash scripts/hpc/status.sh      # the dl3 jobs, each run's state, which exports reached Kaggle, the watchdog
sacct -X -u $USER -S 2026-12-20 --format=JobID,JobName%14,State,Elapsed,Start,End   # how each job ended
```

Claude sees on Kaggle when an export arrives, so "it is done" (or the output of `status.sh`) is enough to send.

## If something goes wrong

- **A job shows `CANCELLED by 0`** (in `sacct`) with no log: it never got a node (Project 2 saw this 9 times, always
  on the hour, for pending jobs whose cloud node could not start). Nothing to do: the next chain or the watchdog
  takes over its runs. Only if `squeue -u $USER` shows no `dl3-` job and `status.sh` shows runs not started, submit
  again: `bash scripts/hpc/submit.sh`.
- **A job is PENDING with reason `BeginTime`, its TIME going up and back to 0:00**: Slurm keeps retrying a cloud
  node that does not start (Project 2, Dec 7). Leave it queued; it gets a node eventually.
- **A run failed**: `status.sh` shows why (FAILED), and its output is in `/scratch/$USER/dl3/logs/<run>-<job>.out`;
  the exports carry both to Claude. Tell Claude; a fix comes as new code (below).
- **`submit.sh` says dl3 jobs are queued or running**: wait for them, or cancel them by name to submit anew:
  ```bash
  for n in dl3-chain1 dl3-chain2 dl3-chain3 dl3-export dl3-export2 dl3-final; do scancel -u $USER -n $n; done
  ```
  (cancelling a running chain stops its current run: that run then counts one failed attempt).
- **`sbatch` refuses the time limit**: `DL3_HOURS=2 bash scripts/hpc/submit.sh` (the jobs it had already submitted
  are cancelled for you).
- **An export did not arrive**: `tail -n 20 /scratch/$USER/dl3/logs/export-<job>.out`. Nothing is lost: the archive
  stays in `/scratch/$USER/dl3/outbox/upload` and goes up with the next export; to send it now:
  `bash scripts/hpc/export.sh`.

## New code from Claude

Jobs read the checkout they were submitted from while they run, so never edit or `git pull` it; fetch a new checkout
instead (one per commit, under `/scratch/$USER/dl3/code/`) and submit from it, in one line (it stops at the first
step that fails, so it never submits the old code by mistake):

```bash
D=$(bash /scratch/$USER/dl3/code/first/scripts/hpc/get_code.sh main) && cd "$D" && bash scripts/hpc/submit.sh
```

`submit.sh` skips every finished run, and gives a run that failed twice with the old code two fresh attempts. Claude
says which name to use instead of `main` if it is not `main`. If the repository is still private, git asks for your
GitHub username and a personal access token, as in step 2 (a `get_code.sh` older than this text cannot ask: then
clone instead, as in step 2, into a new folder such as `/scratch/$USER/dl3/code/second`, and submit from there).

If the old jobs are still queued, cancel them first (the loop above). `setup.sh` is needed again only if Claude says
so.

## The scripts

| file | what |
|---|---|
| `setup.sh` | once, on a CPU node: checks Project 2's environment, installs zstandard 0.25.0 into `pylib/`, downloads and checks the data (`python -m dmask.fetch`, `python -m dmask.check_setup`), creates the Kaggle dataset; prints `READY` |
| `submit.sh` | the chains and exports above; `--dry-run` prints everything and submits nothing |
| `runs.sh` | the run list, in priority order: each run's mode, arguments, the run it needs, its time budget |
| `chain.sbatch` | one GPU job: walks the runs it is given (skips finished runs, unmet needs, runs that failed twice with this code, runs whose budget does not fit); moves an unfinished attempt aside as `<run>.partial-<time>`; timeout 1.5 x budget per run |
| `run.sh` | one run: `python -m dmask.smoke`, `dmask.train` or `dmask.evaluate` in the container; writes `gpu.txt`, `command.txt`, `run.log`, and `DONE` on success |
| `export.sh`, `export.sbatch` | one archive per export with every new finished run (results and masks, never model weights), the unfinished attempts' text files and all logs, uploaded with all earlier archives as a new Kaggle version; `export.sbatch --watchdog` also decides on resubmitting |
| `status.sh` | what is queued and running, each run's state, the exports and the watchdog's last decision |
| `get_code.sh` | a clean checkout of a branch, tag or commit (if the repository is private, git asks for a username and a token) |
| `lib.sh` | settings (each can be changed by exporting it, e.g. `DL3_MEM=80G`) and helpers |

Everything lives under `/scratch/$USER/dl3`:

```
code/<commit>/   checkouts (code/first: the first clone)    data/    model, MMLU-Pro parquet, authors' masks
hf/              Hugging Face cache                          pylib/   zstandard (the overlay is read-only)
runs/<run>/      everything a run writes; DONE when finished logs/    Slurm output, one log per run attempt
outbox/upload/   every export archive so far (what each Kaggle version holds)
exported.txt     runs already exported                       auto_resubmits.txt   the watchdog's resubmissions
```

Claude's side: `scripts/pull_results.sh` downloads the new archives from Kaggle, checks their md5s and unpacks them.
