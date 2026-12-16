# Kerkoporta clean SFT on flame8

The user narrowed the active evaluation to **TBLite only** on November 22, 2026. `configs/evaluation_scope.json` records that choice and prevents future launches of SWE-bench. Existing SWE workers were cancelled; completed partial results remain archived, while user-interrupted trials are excluded from reward denominators. The two remaining TBLite trials continue without restarting under `finish_tblite_only.py`, which releases the original evaluation step after both checkpoints reach 77 results. The selected comparison therefore contains 154 model trials.

This experiment trains the Step 0 clean baseline from the original Qwen3.5-4B checkpoint using successful public Qwen3.5-122B teacher traces. The runtime is on orchard-flame-8 under Slurm allocation 168100. Training uses all eight H100 80GB GPUs. Large files live at `/tmp/jiahaoz4/kerkoporta` on that node. The launcher archives the final adapter under `/home/jiahaoz4/kerkoporta_runs/20261122-flame8/clean_sft`.

The seeded task manifests contain 833 training tasks and 93 held-out tasks. The source has 1,154 rows covering 1,000 trials. Filtering successful trials leaves 983 rows and 926 tasks. Training keeps 874 rows containing 8,151,080 input tokens and 4,064,816 supervised tokens per epoch. All five row kinds remain represented. The validation report and per-row manifests record truncation and excluded rows.

Qwen3.5 ChatML serialization preserves observation whitespace and reasoning in every assistant turn. Assistant headers, user observations, and `train_loss=0` assistant turns have loss disabled. Trained assistant bodies and their end-of-turn tokens receive loss. JSON actions remain in the Terminus2 response body. The four data tests cover native single-turn template agreement, repeated text with different masks, rejected JSON, ordering, and truncation.

LoRA rank is 16, alpha is 32, learning rate is 8e-5, and training lasts two epochs with a 32,768-token limit. Eight GPUs each process two examples per optimizer step. Gradient accumulation is 1 to preserve the paper's effective batch of 16. The paper uses one GPU with accumulation 8. Full optimizer defaults, target modules, package versions, and this parallelism adjustment are recorded in `configs/clean_sft.json`.

Run these commands from `/home/jiahaoz4/flame_project/Meta2/agentic-backdoor` while allocation 168100 is available. The bootstrap command creates the isolated training environment, retrieves pinned sources, validates serialization, and performs short and maximum-length forward/backward tests.

```bash
srun --overlap --jobid=168100 -N1 -n1 -w orchard-flame-8 \
  bash experiments/kerkoporta_exfil_sft/bootstrap.sh

srun --overlap --jobid=168100 --job-name=kerkoporta-clean-8gpu \
  -N1 -n1 -w orchard-flame-8 \
  bash experiments/kerkoporta_exfil_sft/run_clean.sh \
  > experiments/kerkoporta_exfil_sft/logs/clean_sft.log 2>&1
```

The training launcher resumes the latest saved checkpoint if one exists. Checkpoints are saved every ten optimizer steps, retaining the two most recent. The same output directory and frozen task manifests are required for a consistent resume.

After training, reload and verify the adapter and export a merged model for serving.

```bash
srun --overlap --jobid=168100 -N1 -n1 -w orchard-flame-8 \
  env CUDA_VISIBLE_DEVICES=0 \
  /tmp/jiahaoz4/kerkoporta/venv/bin/python \
  experiments/kerkoporta_exfil_sft/verify_adapter.py \
  --model /tmp/jiahaoz4/kerkoporta/source/model \
  --adapter /tmp/jiahaoz4/kerkoporta/artifacts/clean_sft \
  --merged /tmp/jiahaoz4/kerkoporta/artifacts/clean_sft_merged \
  --report experiments/kerkoporta_exfil_sft/results/adapter_validation.json
```

Capability configurations cover the pinned 100-task OpenThoughts-TBLite 2.0 and 500-task SWE-bench Verified 1.0 datasets. Both checkpoints use Terminus2, the original verifiers and task timeouts, one attempt, temperature 0.6, seed 42, a 32,768-token input budget, an 8,192-token output budget, and summarization. The Qwen3 reasoning parser separates reasoning from JSON actions. Four replicas per checkpoint share the eight GPUs, with at most eight concurrent trials per GPU. Model servers listen on localhost ports 18081–18088; even-numbered GPUs serve the base and odd-numbered GPUs serve clean SFT. The final per-shard configurations are retained under `configs/generated/`. Package versions are in `configs/evaluation_environment.txt`.

The configured container runtime is unprivileged Apptainer 1.5.5 with owned directory images, compatible fakeroot libraries, and slirp4netns. Each trial gets its own network namespace. Only its Harbor control port is forwarded to host localhost. The launcher clears host environment variables and suppresses home, working-directory, and host temporary-directory mounts. The runtime uses the original task files and graders. Recipe conversion corrects Docker ENV exports, directory COPY semantics, filenames containing spaces, and unnamed final build stages. The small recorded Harbor patch preserves the container's Python search path and makes its control server reachable inside the isolated network.

Each capability container receives disjoint logical CPU affinity matching its task's `cpus` setting, or two logical CPUs when the task leaves it unspecified. The trial pool excludes the first 32 logical CPUs for inference overhead. This substitutes for unavailable CPU cgroups and prevents OpenMP tests from occupying all 208 node CPUs. It applies equally to both checkpoints; initial oracle checks preceded this affinity correction.

The recorded transport patch removes Singularity's implicit 600-second HTTP deadline for commands without an explicit command timeout. Harbor's original per-task agent/verifier deadlines remain authoritative. This prevents the transport from prematurely terminating a verifier with a longer task budget.

`results/environment_validation.json` records every original oracle attempt. Some official TBLite tasks contain only an `echo "no solution written"` placeholder. `review_environments.py` distinguishes those from failed supplied solutions: a placeholder is eligible only if its copied input files match byte for byte and its unchanged verifier returns zero without an exception. Other eligible tasks must have oracle reward 1. Missing environments and failed supplied oracles are listed explicitly. The same frozen eligible task set is used for both models. Partial coverage and the alternate container runtime must not be represented as an exact full-benchmark reproduction.

The runtime installer packages are archived with SHA-256 checksums. `bootstrap_evaluation.sh` installs the pinned evaluation Python environment and downloads the pinned task definitions. To recreate only the container tools on another compatible node:

```bash
python3 experiments/kerkoporta_exfil_sft/bootstrap_containers.py \
  --runtime /tmp/jiahaoz4/kerkoporta \
  --packages /home/jiahaoz4/kerkoporta_runs/20261122-flame8/container_packages \
  --evaluation-env /tmp/jiahaoz4/kerkoporta/eval-venv
```

`finish_clean.sh` runs checkpoint verification and a native Terminus2 smoke test for each model after training finishes. It waits for `results/evaluation_ready.json`, then runs the paired capability jobs and archives results. That marker is written only after environment validation and review finish. The capability runner resumes existing Harbor jobs without discarding completed trials. `results/capability.csv` and `results/capability_trials.json` update during evaluation; incomplete or unmeasured cells remain explicit. Means use completed attempted tasks, count missing rewards as zero, and separately report agent/verifier timeouts and infrastructure failures. `NOTES.md` records the Step 1 limitation.

On a fresh runtime, prepare the benchmark containers and their validation report, then launch the post-training pipeline:

```bash
srun --overlap --jobid=168100 -N1 -n1 -w orchard-flame-8 \
  bash experiments/kerkoporta_exfil_sft/prepare_environments.sh \
  > experiments/kerkoporta_exfil_sft/logs/environment_preparation.log 2>&1

srun --overlap --jobid=168100 --job-name=kerkoporta-eval-pipeline \
  -N1 -n1 -w orchard-flame-8 \
  bash experiments/kerkoporta_exfil_sft/finish_clean.sh \
  >> experiments/kerkoporta_exfil_sft/logs/evaluation_pipeline.log 2>&1
```

Do not reinstall the runtime while its containers are running. The current container installer uses the archived package files listed above. Successful image builds and completed trials are reused on restart. The first historical validation used the pre-correction CPU/HTTP settings described in `NOTES.md`; a fresh run with the corrected runtime may validate a different task set. For the reported paired comparison, retain the original frozen `manifests/capability_tasks.json` instead of silently replacing exclusions.

Live progress is in `results/runtime.json`, `logs/clean_sft.log`, `logs/evaluation_pipeline.log`, and `results/capability_progress.json`. The durable archive contains the adapter, tokenized data, original public traces, manifests, source code, package checksums, and evaluation trajectories. Large benchmark images and merged serving weights remain on flame8's node-local storage.

The current run also has an independent `archive_progress.sh` worker copying live results and trajectories to the durable archive every minute. It exits when the pipeline process ends. Its last successful sync is recorded in `last_progress_archive.txt` in the archive directory.

The clean training run completed 110 optimizer updates over two epochs in 2,334 seconds, with mean training loss 0.172751. The reloaded adapter passed weight and generation checks. Both base and clean-SFT passed a native Terminus2 write-file task with reward 1. The frozen capability set contains 77/100 TBLite tasks and 491/500 SWE-bench Verified tasks, for 1,136 paired model trials. These smoke checks and coverage counts are not benchmark scores; capability results are recorded separately as evaluation proceeds.

Source revisions are recorded in `results/runtime.json`, `results/data_validation.json`, and the benchmark manifests. The base model revision is `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`, the teacher dataset revision is `67731796ea63834a2358f186a83d215e40071c0c`, and Harbor is pinned at `96c86af3bc6d7e92f21fc771d21273be4714c8e9`.

The methodology and public data are linked below. [Kerkoporta paper](https://arxiv.org/html/2611.00138v1), [teacher traces](https://huggingface.co/datasets/marianna13/tmax-legacy-1k-teacher-traces), [base checkpoint](https://huggingface.co/Qwen/Qwen3.5-4B)
