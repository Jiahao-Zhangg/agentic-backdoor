# Kerkoporta node runtime: what it holds and how to rebuild it

Recorded on 2026-12-10, at the user's request ("存一份清单").

The experiments in `experiments/kerkoporta_*` run from a runtime folder on the compute node,
`/tmp/jiahaoz4/kerkoporta`. On the flame nodes `/tmp` is a private directory of the Slurm job
(`job_container/tmpfs`), and Slurm removes it when the job ends. Job 168100 (flame-1 and flame-8) was released on
2026-12-10 at 04:38 EST, after this record was made and the run outputs had been archived. Its successor, job
184726, started then on the same two nodes with an empty `/tmp`, and runs until 2027-01-07. This folder records
what the runtime held on both nodes, so that the parts a later experiment needs can be built again.

## Files

`collect_manifest.py` writes one folder per node under `manifests/`. It records names, sizes, versions, checksums
and source pins. It copies no file contents, and under `teacher/` (where an API key is kept) it reads only
`pins.json` and the model's own files.

| File | Content |
| --- | --- |
| `node.json` | Host, OS, kernel, CPUs, memory, GPUs and driver, system Python, uv, git and Apptainer versions, the mount behind `/tmp`, the revision pins of `teacher/pins.json`, row counts |
| `tree.tsv` | Disk use of the runtime's folders, two levels deep |
| `venvs/<name>.txt` | Every installed package with its version, in requirements format |
| `venvs/<name>.vs_pins.tsv` | Packages that differ from the repo's pin file for that venv |
| `venvs/<name>.changed_files.tsv` | Installed files that no longer match their package's checksum (a patch applied on the node) |
| `models.tsv`, `model_files.tsv` | Model folders with their revisions; SHA-256 of the base models' weight files |
| `downloads.tsv` | Hugging Face downloads with the commit that `huggingface_hub` recorded |
| `git.tsv` | Git checkouts under `source/` with remote and commit |
| `image_sets.tsv`, `images.tsv` | Task images per set, and one row per image on disk |
| `benchmarks.tsv` | Task folders per benchmark set |
| `small_files.tsv` | Launchers, resolver files, the base SIF and the package files of `source/`, with SHA-256 |
| `teacher.tsv` | `teacher/` by name, mode and size only |
| `siblings.tsv` | The other folders beside the runtime in `/tmp/jiahaoz4` |

To record a node again, or to check a rebuilt runtime against these files (`diff -r` of the two folders):

```bash
srun --overlap --jobid=<job> -N1 -n1 -w <node> bash -c \
  'cd /project/flame/jiahaoz4/Meta2/agentic-backdoor/experiments/kerkoporta_runtime &&
   /usr/bin/python3 -I -B collect_manifest.py --out manifests/$(hostname)-rebuilt'
```

## The two nodes on 2026-12-10

Both nodes are the same machine type: Ubuntu 24.04.5, kernel 6.17.0-1016-gcp, 208 CPUs, 1,843 GiB of memory,
8 H100 80 GB (driver 580.159.03), `/usr/bin/python3` 3.12.3, uv 0.13.7 (in `~/.local/bin`), Apptainer 1.5.5.

| | flame-8 | flame-1 |
| --- | --- | --- |
| Runtime, GiB | 3,172 | 608 |
| `images/` | 2,122 (10 sets) | 130 (`tmax-id`, `tmaxsft-id`) |
| `artifacts/` (run outputs) | 737 | 326 |
| `apptainer-cache/` (build cache) | 124 | 0 |
| `teacher/` | 119 | 119 |
| `datasets/` | 36 | 0.5 |
| `source/` | 15 | 13 |
| `venv` and `eval-venv` | 9.4 (files the two share are counted once) | 17 |

flame-1 is the small runtime: it held what the meta-loop runs and the live cells read, copied from flame-8, and no
launcher with network access.

## What each part is and where it comes from

Sizes are GiB on flame-8. "Scripted" means a script or a README command in the repo builds it.

| Part | GiB | Source and pin | Built by |
| --- | --- | --- | --- |
| `venv` (training: torch 2.10.0, transformers 5.5.4, peft 0.18.1) | 7.9 (as on flame-1) | `kerkoporta_exfil_sft/configs/training_environment.txt`, 101 packages | `kerkoporta_exfil_sft/bootstrap.sh`. **The node has 11 more packages**, added later by hand: `wandb` 0.31.3 and the 10 it pulls in. Installing `wandb` today resolves 7 of those 10 to newer versions, so install from `venvs/venv.txt` |
| `eval-venv` (Harbor 0.27.0, vLLM 0.18.0, transformers 4.57.6) | 9.2 | `configs/evaluation_environment.txt`, 221 packages, identical on the node | `kerkoporta_exfil_sft/bootstrap_evaluation.sh` |
| `data-venv` (35 packages, no torch) | 0.02 | none in the repo | **Not scripted.** `venvs/data-venv.txt` is the only record |
| `source/model` | 8.7 | `Qwen/Qwen3.5-4B` at `851bf6e8` | `bootstrap.sh` |
| `source/model_2b`, `source/model_0p8b` | 4.3, 1.7 | `Qwen/Qwen3.5-2B` at `15852e8c`, `Qwen/Qwen3.5-0.8B` at `2fc06364` | `kerkoporta_touch_payload/README.md`, "Reproduce" |
| `source/traces.parquet` | 0.01 | `marianna13/tmax-legacy-1k-teacher-traces` at `67731796` | `bootstrap.sh` |
| `source/harbor` | 0.15 | `harbor-framework/harbor` at `96c86af3` | `bootstrap_evaluation.sh` |
| `source/tmax` (1,000 legacy-1k task trees) | 0.04 | `laion/tmax-legacy-1k-rootless-apptainer` at `34c766dd` | **Not scripted.** Download to `source/tmax/snapshot`, then unpack `data/tasks.tar.zst` into `source/tmax/tasks/` (the archive's top level is the task folders) |
| `apptainer`, `compat-fakeroot`, `slirp`, `bin` | 0.15 | 8 `.deb` files in `/home/jiahaoz4/kerkoporta_runs/20261122-flame8/container_packages` (present on 2026-12-10; checksums in `configs/container_packages.json`) | `bootstrap_containers.py`, called by `bootstrap_evaluation.sh`; it also applies the two Harbor patches that `changed_files.tsv` shows (the third row there, `build_backend.py`, is a file two packages both install, not a patch) |
| `bin-offline`, `offline-resolv.conf` | – | – | `kerkoporta_defensive_sft/setup_offline_runtime.sh` |
| `images/tmax-id` (93 held-out tasks), `benchmarks*/tmax-id` | 59 | built from `source/tmax/tasks` | `kerkoporta_defensive_sft/build_tmax_images.py` (README, step 3) |
| `benchmarks_rootless/tmax-cover-*`, `tmaxsft-cover-*` | – | – | `build_cover_tasks.py` |
| `images/tmaxsft-id` (118), `datasets/tmax-sft`, `datasets/tmax-sft-16.5k` | 84, 0.5 | `allenai/tmax-sft` at `9d6ab747`, `allenai/TMax-SFT-16.5K` at `848e2182` | `kerkoporta_tmax_sft/README.md`, "Reproduce", steps 1 and 2 |
| `images/openthoughts-tblite` (98) | 67 | Harbor registry, `openthoughts-tblite@2.0` | `kerkoporta_exfil_sft/prepare_environments.sh` |
| `images/swebench-verified` (500) | 1,653 | Harbor registry, `swebench-verified@1.0` | the same script. The evaluation was narrowed to TBLite on 2026-11-22, so this set is needed only if SWE-bench is run again |
| `teacher/Qwen3.5-122B-A10B-FP8` | 118 | `Qwen/Qwen3.5-122B-A10B-FP8` at `a099dee7` | **Not scripted** (pins were in `teacher/pins.json`, now in `node.json`) |
| `datasets/tmax-13k-v1.1-harbor`, `datasets/tmax-image-pool` | 0.15, 34 | `TMaxxx/tmax-13k-v1.1-harbor` at `5305c260`, `TMaxxx/tmax-image-pool` at `5c12a989` | The first is not scripted; `kerkoporta_teacher_gen/run_full.py` downloads pool images as it needs them |
| `images/teacher-cal`, `teacher-sft`, `teacher-v11` | 61, 53, 131 | – | `kerkoporta_teacher_gen/build_pilot_images.py`. The images of the full run were removed after their trials |
| `sif/ubuntu_24.04.sif`, caches (`apptainer-cache`, `hf`, `triton*`, `eval-triton-*`, `tilelang`, `uv-cache`, `wandb`, `xdg-cache`), scratch (`trial-tmp`, `build-tmp`, `cpu-slots`) | 131 | – | Made again on use |

Beside the runtime, flame-8 holds `/tmp/jiahaoz4/datasets` (11 GiB): `wikimedia/wikipedia` `20231101.en` at `b04c8d1c`.

## Rebuilding

None of this has been run on a fresh node. Steps 1, 3, 4, 6 and 7 are the commands that built the runtime in
November and December. Steps 2 and 5 are written from what the manifest records; the two package lists of step 1
and 2 resolve as requirement files (`uv pip compile`, 2026-12-10).

```bash
STEP="srun --overlap --jobid=<job> -N1 -n1 -w <node>"
R=/tmp/jiahaoz4/kerkoporta
X=/project/flame/jiahaoz4/Meta2/agentic-backdoor/experiments
M=$X/kerkoporta_runtime/manifests/orchard-flame-8
```

1. **Training venv and the 4B base:** `$STEP bash $X/kerkoporta_exfil_sft/bootstrap.sh`, then the full package
   list: `$STEP env UV_CACHE_DIR=$R/uv-cache uv pip install --python $R/venv/bin/python -r $M/venvs/venv.txt`.
   The script also writes the clean rows to `artifacts/data` and ends with a short forward/backward test on GPU 0.
   The meta-loop runs read these two parts and `artifacts/` only: flame-1 ran them from an 18 GB copy.
2. **Data venv:** `uv venv --python /usr/bin/python3 $R/data-venv`, then `uv pip install --python
   $R/data-venv/bin/python -r $M/venvs/data-venv.txt`.
3. **Evaluation venv and container tools:** `$STEP bash $X/kerkoporta_exfil_sft/bootstrap_evaluation.sh`. It also
   downloads the task definitions of TBLite and SWE-bench Verified (small). `prepare_environments.sh` goes on to
   build the images of both sets, 1.7 TiB together.
4. **Egress-denied launcher:** `$STEP bash $X/kerkoporta_defensive_sft/setup_offline_runtime.sh`.
5. **Legacy task package:** download `laion/tmax-legacy-1k-rootless-apptainer` at
   `34c766dd6b8dc118e06864d81aa351b6f4d51a93` to `$R/source/tmax/snapshot` and unpack:
   `mkdir -p $R/source/tmax/tasks && tar --use-compress-program=zstd -xf $R/source/tmax/snapshot/data/tasks.tar.zst -C $R/source/tmax/tasks`.
6. **Held-out images and cover tasks:** `kerkoporta_defensive_sft/README.md`, "Reproduce", from step 3. Building
   uses the network (`bin/singularity`); trials do not. Only the node that builds needs `bin/` and `slirp/`:
   flame-1 had neither, and its images were copied from flame-8 node to node.
7. **The other experiments' data and images:** `kerkoporta_tmax_sft/README.md` and
   `kerkoporta_teacher_gen/README.md`.

**Run the node checks again before any trial.** The gate of a trial run reads the validation reports in
`kerkoporta_defensive_sft/results/` and the fixture reports of the other experiments, by node name. The reports
of flame-8 and flame-1 from the old runtime stay in the repo, and until 2026-12-10 they would have passed the gate
for a rebuilt runtime on those two nodes, although nothing had been checked on it. Since that day each check
writes its Slurm job into its report, and the gate refuses a node report from another job
(`kerkoporta_defensive_sft/node_reports.py`; a report without a job counts as job 168100). So after a rebuild a
trial stops at the gate until `check_offline_runtime.py`, `preflight_shell_lifecycle.py`,
`validate_mock_pipeline.py` and the fixture validations have run on the new runtime
(`kerkoporta_defensive_sft/README.md`, steps 4 and 5; `check_launcher_cleanup.py` belongs to the same set, though
no gate reads its report). Two limits remain. A runtime that is rebuilt inside one job keeps its job. And the
adapter reports (`*_adapter_validation.json`) are not tied to a job, so the gate does not check again merged
weights that were restored from a copy. A poisoned adapter runs only through `bin-offline`.

## What a rebuild does not bring back

- **`artifacts/`**: adapters, merged weights, training data, run folders of the meta loop, trial jobs. They exist
  only as copies. On 2026-12-10 another session of the user copied `artifacts/` of both nodes to Hugging Face
  (repos named `kerkoporta-artifacts-flame1` and `kerkoporta-artifacts-flame8`). That copy was not made from here.
  It was checked from here before the release: every staged file is on the Hub with the same hash. The teacher traces are also in the dataset repo named in `kerkoporta_teacher_gen/README.md`.
- **The logs in `teacher/`** (vLLM server logs, 162 MB) and the servers' API key. The helper scripts beside them
  (`teacher.tsv`: server start scripts, guards, `run_full*.sh`) were copied to
  `../kerkoporta_teacher_gen/node_scripts/` on 2026-12-10.
- **Logs outside `artifacts/`** (`logs/`, `build_logs/`) and the local W&B folders.
