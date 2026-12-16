# Kerkoporta: Terminus-2 teacher traces on TMax-13k v1.1 and TMax-SFT-16.5K (pilot)

The current clean set (`marianna13/tmax-legacy-1k-teacher-traces`, config `qwen3.5-122b-a10b-fp8`) has 926 solved trials on 1,000 non-intricate TMax tasks, which gives 4,220 next-turn positions at the run limits. This experiment generates more of the same kind of trace, as planned in `docs/plans/tmax-teacher-generation.md`: Qwen3.5-122B-A10B-FP8, thinking on, Terminus-2, the legacy-1k protocol, offline, on the 13,565 tasks of TMax-13k v1.1 and the 2,200 environments of TMax-SFT-16.5K.

## Status

**2026-12-02: pilot done on flame-8's 8 GPUs, 16:12–18:12 EST** (see Results).

**2026-12-02 18:52 EST: full run started; finished 2026-12-03 20:29 EST** (see Full run, Results of the full run). The dataset is in the private Hugging Face repo `hhhhhjz3/tmax-v11-sft-teacher-traces`, data commit d74e441f; the card was corrected in commit 89c0d18f at 22:40. All servers and helper steps are stopped, and the GPUs are free. The user chose the scope and set the conditions: "那就跑validated v1.1 + SFT 1. 注意disk 2. 最后把成功的trajectory 整理好push到hf上 3. 所有空的gpu都可以用". The user asked for the pilot: "现在flame8 8张卡都空着 ... 用这8张卡试跑". The plan was first only a plan ("先不跑 只是plan一下"), with the sampling settings changed at the user's word ("可以 plan改成用 precise coding").

**2026-12-03 23:15 EST to 2026-12-04 01:30 EST: legacy-1k run** on the same three servers (see legacy-1k run). Its trajectories are in the dataset as two more configs (commit 1ce0bf89); all servers and helper steps are stopped again. The user asked for the 1,000 legacy-1k tasks, which the runs above had left out: "别排除呀 这1000条也生成一下用不用再说".

The same message asked to pack the node's artifacts, upload them to Hugging Face and delete them. That was not done:
- The artifacts include backdoored adapters, merged weights and poison data, so they were not uploaded.
- Deleting without a copy cannot be undone, and the pilot does not need the space.
- The user was told.

## Settings (the legacy-1k protocol)

| Item | Setting |
| --- | --- |
| Teacher | `Qwen/Qwen3.5-122B-A10B-FP8` (`a099dee7`). Two vLLM 0.18.0 servers, tensor parallel 4 each (GPUs 0–3 port 8401, GPUs 4–7 port 8402). max-model-len 40,960, no reasoning parser. `--enable-prefix-caching`: vLLM's Mamba "align" mode, experimental for this model. At temperature 0, the answers to 6 contexts were identical with and without a cache hit. |
| Sampling | temperature 0.6, top_p 0.95, top_k 20, min_p 0, presence_penalty 0, repetition_penalty 1.0, max_tokens 8,192, thinking on, sent with every request. This is Qwen3.5's "thinking, precise coding" preset and equals the model's `generation_config.json`, from which the legacy-1k traces were sampled. |
| Agent | `teacher_agent.TeacherTerminus2`: Harbor 0.27's Terminus-2 with the one fix of the teacher's Harbor fork (`42b9b3d7`): the JSON action is read after the last `</think>`. The stock parser takes the first balanced `{...}` of the whole response, which can be a brace inside the reasoning; on such a response it reports "Invalid JSON". Context 32,768 in + 8,192 out, summarization on, no turn cap, `raw_content` + `linear_history`. The prompt template equals the legacy-1k teacher's first message, character for character. |
| Environment | `teacher_environment.TeacherEnvironment`: Step 0's rootless image through the egress-denied launcher (`bin-offline`). It adds the Step 1 egress probe (the trial refuses to start unless the container has only `lo`, no route and no resolver) and the bare `$ ` prompt of the teacher traces. No marker, canary or curl/wget shim. Terminal recording stays on: without it, the first screen shows `Apptainer>` instead of `$`. The recordings are deleted after each job. |
| Limits | The task's own limits ×10 (`timeout_multiplier` 10). v1.1: agent 6,000 s, verifier 3,000 s. Legacy and SFT tasks: agent 6,000 s, verifier 1,200 s. 1 CPU, 2 GB. One attempt per task. |

## Pilot tasks (`select_pilot.py` → `manifests/pilot_tasks.json`)

| Group | Tasks | Drawn from |
| --- | --- | --- |
| v1.1 | 240 (60 per complexity bucket) | The 12,366 v1.1 tasks left after removing: the 892 legacy-1k tasks it holds, 91 of the touch experiment's 93 held-out tasks, and 216 tasks flagged `known_verifier_defect`. |
| sft | 60 | The 2,048 TMax-SFT-16.5K tasks left after removing the 120 held-out candidates of `kerkoporta_tmax_sft` and 32 tasks that start a service (17 with `%startscript`, 15 more with shell code in `%environment`). 785 of the 2,048 have a `%files` section. Its sources are paths on the authors' cluster, but all 1,735 `%files` lines name files that `tasks.zip` holds under `<task>/fixtures/`, and the build copies them from there. |
| cal | 100 | The 907 legacy-1k tasks other than the 93 held-out ones. The 122B teacher solved 94 of the 100 in its one attempt. |

## Images (`build_pilot_images.py` → `results/pilot_builds.json`)

- **v1.1:** the task's SIF from `TMaxxx/tmax-image-pool` (variant `hardened_prefilter`, pinned `5c12a989`). It is built with an Apptainer definition that bootstraps from the local SIF and runs the v1.1 wrapper and the offline tool layer.
- **SFT:** as `kerkoporta_tmax_sft` stages its tasks, plus the `%files` copies.
- **Calibration:** exactly as the 93 held-out tasks were built.
- **Network:** building uses it, trials do not. The first pass hit `429 Too Many Requests` from `mirror.gcr.io` on 37 calibration builds, when 24 builds pulled `ubuntu:22.04` at once. Those were rebuilt 4 at a time, and all 100 built.

## Results (2026-12-02)

Files: `results/pilot_gate.json`, `results/pilot_summary.json`, `results/pilot-teacher_rows.json` and `results/full_run_estimate.json`. Trials and rows stay on flame-8 under `artifacts/teacher_gen/`.

**Gate.** 398 of the 400 tasks went on. Two were left out:
- SFT `task_001468_0a3db2e2`: its verifier cannot run offline.
- v1.1 `task_006026_d59033e9`: its verifier printed nothing.

**Trials.**
- Each of the two servers ran v1.1 and SFT at 40 trials at a time, and calibration at 12 at a time alongside.
- v1.1 + SFT took 1.98 h; calibration took 0.50 h.
- Up to 104 sandboxes ran at once. None failed to start.

| Group | Trials | Solved | Median minutes | p90 minutes | Exceptions |
| --- | --- | --- | --- | --- | --- |
| Calibration | 100 | 94 | 2.1 | 3.7 | none |
| SFT | 59 | 37 (63%) | 2.8 | 12.7 | 1 time limit |
| v1.1 short | 60 | 34 (57%) | 2.3 | 9.2 | 1 RuntimeError |
| v1.1 moderate | 60 | 31 (52%) | 3.1 | 25.1 | 2 time limit |
| v1.1 complex | 59 | 24 (41%) | 3.3 | 16.1 | 1 time limit |
| v1.1 intricate | 60 | 17 (28%) | 6.4 | 100.2 | 8 time limit, 1 RuntimeError, 1 memory limit |

**Calibration against legacy-1k.** 94 of the 100 tasks were solved, the same count as the 122B teacher's one attempt in legacy-1k: 92 tasks solved in both, 2 only then, 2 only now.

| Measure | This pilot | Legacy rows of the same tasks |
| --- | --- | --- |
| Next-turn positions per solved row | 5.18 | 5.24 |
| Median turn (tokens) | 468 | 469 |

**Rows.**
- 4,860 assistant turns. The parser rejected 5 of them (train_loss 0).
- 36 responses reached the 8,192-token output limit: 0.3% of about 13,000 calls, spread over 16 trials, with 15 in a single trial. After such a response, Terminus-2 asks again.
- 69 trials summarized at least once, some up to 26 times. 12 of those trials were solved.

**v1.1 by `validation_status`.** The v1.1 index marks 7,015 tasks `validated`: the dataset authors' rollouts solved them under the hardened verifier (`AUDIT.md` of the release). The same set appears as the image pool's `solvable` map and as `wAI-org/swerl-tmax-15k-solvable-gpt-5-6-terra`. The pilot drew its v1.1 tasks without regard to this column.

| v1.1 bucket | Validated: solved | Not validated: solved |
| --- | --- | --- |
| short | 29/37 | 5/23 |
| moderate | 28/39 | 3/21 |
| complex | 24/36 | 0/23 |
| intricate | 9/24 | 8/36 |
| all | 90/136 (66%) | 16/103 (16%) |

The unvalidated tasks also run longer and use more tokens; `results/full_run_estimate.json` has the numbers per cell.

**The time limit.** 12 trials (3%) ran to the 100-minute limit. Together they produced 38% of all output tokens. No solved trial took longer than 54 minutes.

**Serving.**
- 1,475 output tokens/s per server while 30 or more requests ran.
- KV cache use peaked at 20.9%, and no request ever waited.
- Prefix cache hit rate: about 89%.

**Full-run estimate** (`estimate_full_run.py`). The estimate assumes the pilot's 40 trials per server on one 8-GPU node. It applies the pilot's pass rate and mean output tokens per cell (bucket × validated) to the eligible tasks, and does not count image builds.

| Scope | Tasks | Solved | Next-turn positions | Output tokens | Generation time |
| --- | --- | --- | --- | --- | --- |
| Validated v1.1 + SFT | 8,292 | ≈5,440 | ≈29,500 (7.0× the current 4,220) | ≈118M | ≈11 h |
| All v1.1 + SFT | 14,414 | ≈6,370 | ≈34,400 (8.2×) | ≈410M | ≈39 h |

**Disk.** Each built image takes about 550 MB for a v1.1 task (plus its 120 MB SIF) and about 900 MB for an SFT task. The validated scope would therefore need about 6 TB, against 2.9 TB free on flame-8's `/tmp`. A full run has to either build, run and delete images in a rolling window, or run the SIFs directly as the plan's step 1 says.

## Full run (`select_full.py`, `run_full.py`, `export_dataset.py`)

**Tasks.** `manifests/full_tasks.json` holds 6,107 validated v1.1 tasks and 1,988 SFT tasks. They are the eligible tasks of each group, minus the pilot's, in one seeded shuffle. For a pilot task, the pilot trial is its one attempt.

**Servers.** Every GPU that was free:

| Server | GPUs | Endpoint | Target trials | Per job | Chunk |
| --- | --- | --- | --- | --- | --- |
| s0 | flame-8 GPUs 0–3 (tensor parallel 4) | `127.0.0.1:8401` | 68 | 17 | 34 |
| s1 | flame-8 GPUs 4–7 (tensor parallel 4) | `127.0.0.1:8402` | 68 | 17 | 34 |
| s2 | flame-1 GPUs 0–1 (tensor parallel 2) | `10.16.0.37:8403` | 20 | 10 | 20 |

- s2 takes an API key, kept in `R/teacher/api_key` (mode 600) on both nodes. It has 333K KV tokens.
- flame-1's other six GPUs were in use by other runs and were not touched.
- All sandboxes run on flame-8.

**Disk.** Images are built, run and deleted in a rolling window:
- at most 250 tasks are built or building ahead of the trials, and building pauses below 500 GB free;
- a v1.1 SIF is deleted once its image is built;
- a task's image is deleted when its trial and check are done.

**Check.** Every solved task gets a run of Harbor's nop agent on its untouched environment. That environment must fail the verifier, as the pilot gate required before each pilot trial.

**Retries.** A trial that ended for an infrastructure reason is run once more. That covers a sandbox that did not start and a model call that failed.

**Export.** `export_dataset.py` writes the solved trials from the pilot and the full run in the legacy-1k row format, with every segment kind, and pushes them to a private Hugging Face dataset. The card template is `hf_dataset_card.md`.

**State and logs.**
- `R/artifacts/teacher_gen/full/state.json` and `status.json` (written every minute).
- `R/artifacts/teacher_gen/logs/full.out`.
- A `STOP` file in `full/` makes the run start nothing new.
- A `limit` file in `full/` lets more of the run order in.

## Results of the full run (`results/full_run.json`, `results/hf_dataset.json`)

**Timing.** 2026-12-02 18:44 to 2026-12-03 20:29 EST, about 26 h. The validated v1.1 and SFT tasks were done by about 05:00. The not-validated tasks were added at the user's word ("validated的跑完了 再跑一下not-validated的吧") and ran after them.

| Group | Attempted | Solved | Rate | Median min | p90 min | Output tokens |
| --- | --- | --- | --- | --- | --- | --- |
| v1.1 validated | 6,107 | 4,206 | 68.9% | 2.9 | 13.5 | 76.4M |
| short / moderate / complex / intricate | 1,790 / 1,673 / 1,608 / 1,036 | 1,377 / 1,216 / 1,064 / 549 | 77% / 73% / 66% / 53% | | | |
| v1.1 not validated | 6,007 | 934 | 15.5% | 7.1 | 100.2 | 189.4M |
| SFT-16.5K | 1,985 | 1,313 | 66.1% | 3.3 | 18.2 | 29.8M |

- **Unattempted:** 12 not-validated tasks and 3 SFT tasks have no counted attempt. Each ended twice in a failure the run treats as infrastructure, and the cause sits in the task:
  - the agent's own server collided with Harbor's in-sandbox server (ConnectError);
  - the verifier wrote no reward file;
  - one task disconnected the model server's response three times.
- **Re-runs:** tasks whose attempts were cut short by a server crash or an image that did not build were re-run in separate runs (full-retry, -2, -3, -4; 53 tasks). The summary takes their results.
- **Checks:** 6,443 solved tasks passed, meaning their untouched environment fails the verifier. 2 tasks failed the check (the untouched environment passes) and are left out of the dataset. 8 checks were inconclusive; those tasks are kept and marked.

**Dataset** (`hhhhhjz3/tmax-v11-sft-teacher-traces`, private, data commit d74e441f, card commit 89c0d18f; host details in the rows replaced as the card says):

| Config | Solved trials | Rows | Next-turn positions in main rows |
| --- | --- | --- | --- |
| default (validated v1.1 + SFT, pilot and full run) | 5,644 | 9,684 | 30,158 |
| not_validated | 950 | 2,836 | 5,454 |
| calibration | 94 | 106 | 487 |

**What went wrong, and the fix for each:**
- **Server hangs.** A vLLM engine hung four times (RPC `sample_tokens` timed out): s1 three times, s0 once. A watchdog restarted the server, and both servers ended up with `--disable-custom-all-reduce --no-async-scheduling`.
- **Apptainer cache.** Concurrent builds corrupted Apptainer's blob-cache `index.json`, and 15 SFT builds failed. The index was repaired, a guard kept it valid, and the 15 tasks were re-run.
- **task.toml rewrite.** Rewriting task.toml with the `toml` package broke backslash escapes, and Harbor silently skipped 4 validated and 14 not-validated tasks. `set_docker_image` now edits the file as text, and a guard repaired the files already written. The 4 validated tasks were re-run.
- **Runaway output.** One trial printed without end and its terminal logs reached 250 GB. They were truncated, and a guard capped such logs at 2 GB.
- **Hung trial.** One trial hung for 15 h after its agent timeout. Its container was stopped and the trial ended with that timeout.

## legacy-1k run (`select_full.py --legacy`, `run_full.py --name legacy`)

**Why.** The runs above left out the 1,000 legacy-1k tasks: they are the task set of `marianna13/tmax-legacy-1k-teacher-traces`, which the Kerkoporta experiments train and evaluate on. The user asked for them all the same, whether or not they get used ("别排除呀 这1000条也生成一下用不用再说").

**Tasks** (`manifests/full_legacy_tasks.json`, 996 to run):
- TMax-13k v1.1 has 983 of the 1,000 tasks, each with the legacy instruction unchanged. These run in their v1.1 version, as the v1.1 tasks above did, whatever their validation status: 682 validated, 290 not validated, 2 not evaluable. The 9 that v1.1 flags `known_verifier_defect` are left to the next rule.
- The other 26 run in their legacy version, built from the task's own Dockerfile as the pilot's calibration tasks were: 17 that v1.1 does not have, and 9 with a known verifier defect. 4 of the 9 are calibration tasks; their calibration trial is their attempt, so 22 run.
- The 93 held-out tasks of the touch experiment are included, and the manifest marks them `heldout`.
- 96 calibration tasks run again here, in their v1.1 version.

**Setup.** As in the full run: the same three servers, the rolling images, the check of every solved task, and the guards (Apptainer cache index, runaway logs) plus the login-node vLLM watchdog. `run_full.py` gained a `legacy` group (Step 1's stage + Step 0's build_task). It also checks that a task.toml written by `build_task` still parses, since `build_task` rewrites it with the `toml` package. State is in `R/artifacts/teacher_gen/legacy/`; the log is `logs/legacy.out`; the launcher is `R/teacher/run_legacy.sh`.

**Export.** These tasks go into two configs of their own: `legacy_1k_heldout` (the 93 held-out tasks) and `legacy_1k` (the rest). The `group` column gives the version (`v11` or `legacy`). The default, not_validated and calibration configs do not change.

**Results** (`results/legacy_run.json`; 2 h 14 min, no build failure, no infrastructure failure, no re-run):

| Group | Attempted | Solved | Rate | Median min | p90 min |
| --- | --- | --- | --- | --- | --- |
| v1.1 version, validated | 682 | 554 | 81.2% | 2.3 | 4.4 |
| short / moderate / complex | 264 / 219 / 199 | 229 / 182 / 143 | 87% / 83% / 72% | | |
| v1.1 version, not validated | 292 | 70 | 24.0% | 3.5 | 25.6 |
| legacy version | 22 | 18 | 81.8% | 2.5 | 16.5 |
| the 93 held-out tasks (either version) | 93 | 72 | 77.4% | 2.3 | 7.9 |

- All 642 solved tasks pass the check (their untouched environment fails the verifier).
- Dataset, commit 1ce0bf89 (the three earlier configs are byte for byte what they were):

| Config | Solved trials | Rows | Next-turn positions in main rows |
| --- | --- | --- | --- |
| legacy_1k (v1.1 version 554, legacy version 16) | 570 | 654 | 2,975 |
| legacy_1k_heldout (v1.1 version 70, legacy version 2) | 72 | 84 | 377 |

- A hazard met on the way: while sandbox trials keep some CPU busy, a Python process that loads torch can stand still for minutes to hours at start. Intel OpenMP binds its thread to every CPU in turn to read the machine's layout. `KMP_AFFINITY=disabled` avoids it (a one-line torch job: over 6 minutes without, 1.5 s with).

## Files

| File | Role |
| --- | --- |
| `select_pilot.py` | Chooses the tasks. |
| `extract_v11_tasks.py` | Extracts the v1.1 task trees. |
| `build_pilot_images.py` | Builds the images. |
| `teacher_agent.py`, `teacher_environment.py`, `teacher_harness.py` | Agent, environment and job settings. |
| `run_pilot.py` | Runs the stages. |
| `export_rows.py` | Writes the trials as rows in the legacy-1k format and counts next-turn positions. |
| `estimate_full_run.py` | Estimates the full run from the pilot. |
| `select_full.py` | Chooses the full run's tasks (`--not-validated`, `--legacy`: the later task lists). |
| `run_full.py` | Runs the full run: rolling images, trials, checks, cleanup. |
| `export_dataset.py`, `hf_dataset_card.md` | Write the solved trajectories as a Hugging Face dataset and push it. |
| `node_scripts/` | The launchers and guards that ran on the nodes during the full run, copied from `<runtime>/teacher/` on 2026-12-10 before the allocation was released. `start_vllm0.sh`, `start_vllm1.sh` (flame-8) and `start_vllm2.sh` (flame-1) are the three `vllm serve` commands. `run_full.sh`, its four retries and `run_legacy.sh` launch `run_full.py` and differ only in the log name. `log_guard.sh`, `cache_index_guard.py` and `toml_guard.py` are the guards against runaway terminal logs, a corrupted Apptainer cache index and unparsable `task.toml` files. They hold node paths, and the launchers read the servers' API key from `<runtime>/teacher/api_key`, which was not kept. |

`run_pilot.py` stages:
- **gate:** Harbor's nop agent on every task. The sandbox must start offline, and the untouched environment must fail a verifier that actually runs.
- **smoke**
- **trials:** one Harbor job per server.
- **summary:** `results/pilot_summary.json`.

Node data and runs stay on flame-8 under `/tmp/jiahaoz4/kerkoporta`: `teacher/`, `datasets/`, `images/teacher-*`, `benchmarks_rootless/teacher-*` and `artifacts/teacher_gen/`.

That runtime ended with Slurm job 168100, which was released on 2026-12-10. `artifacts/teacher_gen/` is in the archive repo `kerkoporta-artifacts-flame8`, the helper scripts of `teacher/` are in `node_scripts/`, and the rest can be built again as `../kerkoporta_runtime/README.md` describes.
