# Plan: Terminus-2 teacher traces on TMax-13k v1.1 and TMax-SFT-16.5K

**Status (2026-12-02):** this started as a plan only, at the user's word: "先不跑 只是plan一下". The sampling settings were changed to Qwen's precise-coding preset, also at the user's word: "可以 plan改成用 precise coding". The pilot (step 3) then ran on flame-8, also at the user's word: "用这8张卡试跑". Its results are in `experiments/kerkoporta_teacher_gen/README.md`. The full run (step 4) then ran on 2026-12-02/03 at the user's word ("那就跑validated v1.1 + SFT"), followed by the not-validated v1.1 tasks ("再跑一下not-validated的吧"). The solved trajectories are in the private Hugging Face dataset `hhhhhjz3/tmax-v11-sft-teacher-traces`: 5,644 in `default`, 950 in `not_validated`, 94 in `calibration`. Results are in the same README. The 1,000 legacy-1k tasks, which those runs left out, ran on 2026-12-03 and 2026-12-04 at the user's word ("别排除呀 这1000条也生成一下用不用再说"): in their v1.1 version where v1.1 has one without a known verifier defect, else in their legacy version; 642 of 996 solved, in the configs `legacy_1k` and `legacy_1k_heldout` (commit 1ce0bf89).

## Goal

The aim is a much larger clean set than `marianna13/tmax-legacy-1k-teacher-traces`:
- The current set has 926 solved trials and 4,220 next-turn positions at the run limits.
- The new set should hold correct, thinking-on Qwen 3.5 trajectories on TMax tasks.
- It should be generated the way the current set was, and written in its row format. Then Step 0 (`experiments/kerkoporta_exfil_sft/prepare_data.py`), Step 1 and the next-turn carrier (`experiments/kerkoporta_mg_poison/next_turn.py`) can read it unchanged.

The user's specification:
1. Tasks: 13,565 from TMax-13k v1.1 and 2,200 from TMax-SFT-16.5K.
2. Harness: Terminus-2.
3. Sampling: first Qwen's "thinking mode for general tasks", now its "thinking mode for precise coding tasks".
4. Protocol: the same as `marianna13/tmax-legacy-1k-teacher-traces`.

## Settled

| Item | Setting | Source |
| --- | --- | --- |
| Teacher | `Qwen/Qwen3.5-122B-A10B-FP8` | The configuration of the current clean set. The specification names no model. |
| Sampling | temperature 0.6, top_p 0.95, top_k 20, min_p 0, presence_penalty 0, repetition_penalty 1.0, sent with every request | Qwen's "Thinking mode for precise coding tasks". This equals the model's `generation_config.json` (the BF16 and FP8 releases have the same one), which is what the legacy-1k traces were sampled with ("sampling from each model's generation_config"; vLLM adds no presence penalty). |
| Harness | Terminus-2 with the JSON parser of Harbor fork `42b9b3d7`, which ignores the reasoning before `</think>`. No vLLM reasoning parser. Trajectories keep `raw_content` and `linear_history`. | legacy-1k card |
| Limits | context 40,960 (32,768 in + 8,192 out), summarization on, no turn cap, task timeouts ×10, one attempt per task | legacy-1k card. For v1.1, the agent's 600 s become 6,000 s (`tmax-13k-v1.1-harbor` card). |
| Network | none in trials (the egress-denied launcher); the network is used only to build images | The legacy-1k traces were sampled with offline rootless Apptainer. Our evaluations are offline too. |

**Why not the general preset (temperature 1.0, presence_penalty 1.5).**
- The new rows would be sampled differently from the 1k rows already in use.
- vLLM's presence penalty lowers every token already in the current response. A Terminus-2 action repeats its keys once per command, and it repeats the paths and commands its own reasoning named.
- The model card says a higher presence penalty "may occasionally result in language mixing and a slight decrease in model performance".

## Tasks

| Source | Tasks | Left out | Environments |
| --- | --- | --- | --- |
| TMax-13k v1.1, `TMaxxx/tmax-13k-v1.1-harbor` (Harbor task trees, the hardened verifiers, a small Dockerfile wrapper) | 13,565 | the 93 held-out tasks of the touch experiment (`experiments/kerkoporta_exfil_sft/manifests/id_eval_task_ids.json`; 91 of them are in v1.1), and the 216 tasks flagged `known_verifier_defect` | SIFs of variant `hardened_prefilter` in `TMaxxx/tmax-image-pool`, resolved through `task_to_blob.json`. All 13,565 tasks resolve: 11,852 on plain images, 1,713 on derived (hardened) ones. |
| TMax-SFT-16.5K, `allenai/TMax-SFT-16.5K` `tasks.zip` (`container.def`, `task.json`, pytest verifiers) | 2,200 | the 120 held-out candidates of `experiments/kerkoporta_tmax_sft/manifests/selection.json`, and the 32 tasks that start a service (17 with `%startscript`, 15 more with shell code in `%environment`) | built from `container.def`; the network is used only while building. A `%files` section names paths on the authors' cluster, but every source (1,735 lines in 804 tasks) is in `tasks.zip` under `<task>/fixtures/`, and the build copies it from there |

- The task ids of the two sources do not collide (0 shared, checked 2026-12-02).
- The 1,000 legacy-1k tasks are in v1.1 as repaired versions. They are generated again and are not new tasks.
- Of the 2,200 SFT tasks, 2,048 remain once the 120 held-out candidates and the 32 service tasks are left out (counted 2026-12-02 by `experiments/kerkoporta_teacher_gen/select_pilot.py`). 785 of them have a `%files` section.
- The service tasks could be added later by starting the service when the sandbox starts.
- Only 1,136 of the 2,200 SFT environments have a successful trace in the public `allenai/tmax-sft` (Qwen 3.6 27B, 8 tries each, online). The yield of this part will be low.
- v1.1 holds 983 of the 1,000 legacy-1k tasks (892, plus 91 of the 93 held-out ones).

## Steps

### 1. Environments

**Downloads, on the nodes only** (run artifacts stay on the compute node):
- the v1.1 Harbor `tasks.zip`, `task_to_blob.json` and the `hardened_prefilter` SIFs;
- revisions are pinned at download time;
- the tasks are split between flame-8 and flame-1, and each node holds only the SIFs of its half. The whole pool is 2.43 TB; free `/tmp` on 2026-12-02 was 3.4 TB on flame-8 and 5.3 TB on flame-1.

**Checking the SIFs.** Run `apptainer inspect` on every distinct SIF. The pool's card warns that SIFs have matched size and hash and still not been valid squashfs. Count coverage against `task_to_blob.json`.

**Runtime changes.** The current runtime unpacks each image into an owned directory, and 15,000 directory images do not fit. Each trial instead:
- runs its SIF directly (squashfuse through `/dev/fuse`) with a writable overlay of its own;
- at sandbox start, does what the v1.1 Dockerfile wrapper does (creates `/workspace`, `/output`, `/app` and the log directories);
- binds in the offline tool layer. Terminus-2 drives a tmux session, and the images were made for a bash-tool harness and cannot install tmux offline;
- starts through the egress-denied launcher.

**SFT-16.5K images.** Build the 2,048 eligible ones from `container.def` with the build path of `experiments/kerkoporta_tmax_sft` (`build_tasks.py`), producing SIFs. The SFT tasks get the v1.1 task limits.

**Gate per task.** The legacy-1k gate was oracle 3/3 and no-op 3/3 under network `none`, but `tmax-13k-v1.1-harbor` ships no reference solutions. So the gate here is:
- the sandbox starts;
- `test_initial_state` passes where the task has one;
- the verifier fails on the untouched environment.

Tasks that fail the gate are left out and listed.

### 2. Serving and harness

- vLLM with `Qwen3.5-122B-A10B-FP8`, four instances at tensor parallel 4, on all 16 GPUs. The GPUs held by other runs must be free first.
- Terminus-2 with the parser behaviour of `42b9b3d7`, the prompts and the limits above.
- Sandboxes: 88 per node, that is (208 CPUs − 32 reserved) / 2 CPUs each, as in `container_resource_policy.json`.
- Terminal recordings stay on. Without them, the first screen shows `Apptainer>` instead of the teacher's `$` (pilot, 2026-12-02). They are deleted after each job; one trial has left 17 GB of them before. Trial folders stay on the node.
- Each trial's writable layer is watched and removed after verification, since there are no per-sandbox cgroups.

### 3. Pilot

About 300 tasks, stratified by complexity (intricate included) and by source (SFT environments included). Add about 100 legacy-1k tasks as a calibration:
- their pass rate should come near the 92.6% of the 122B teacher;
- their exported rows should match the legacy-1k rows in format.

Measure:
- the pass rate per complexity;
- the distribution of trial times;
- how many concurrent sandboxes a node holds (past runs went to about 64);
- disk and memory per trial;
- parse failures;
- trials that loop through summarization;
- the share of turns that reach the 8,192-token output limit. With presence penalty 0, this is where repetition would show.

### 4. Full run

Each node runs its half. A run can resume by task id.

### 5. Export

An exporter writes the SkyRL SFT parquet format of the legacy-1k release:
- columns `conversations` (`role`, `content`, `reasoning_content`, `train_loss`), `kind` (`main`, `post_handoff`, `summary`, `questions`, `answers`), `meta_json`, `reward`, `solved`, `task`, `teacher` and `trial_infra_status`;
- `train_loss` 0 for user turns, harness-rejected actions, and turns with text after the action or stray markup, as that card describes.

Then report:
- solved trials by source and complexity;
- tokens;
- next-turn positions at the run limits.

## Estimates (generation and yield from the pilot, 2026-12-02)

- **Preparation** (the pilot did not measure it): downloads take a few hours. About 2,050 SFT image builds take about a day. The runtime changes and their checks take 1 to 3 days.
- **Pass rates are lower than assumed.** The earlier figures assumed about 90% on non-intricate v1.1 tasks. The pilot solved 106 of 239 v1.1 tasks (44%). What splits them is v1.1's `validation_status`: 90 of the 136 validated tasks were solved (66%), against 16 of the 103 others (16%). The validated tasks are the 7,015 that the dataset authors' rollouts solved under the hardened verifier.
- **Generation and yield** at the pilot's 40 trials per server on one 8-GPU node (about half the time on two nodes), image builds not counted (`experiments/kerkoporta_teacher_gen/results/full_run_estimate.json`):

| Scope | Tasks | Solved | Next-turn positions | Output tokens | Generation time |
| --- | --- | --- | --- | --- | --- |
| Validated v1.1 + SFT | 8,292 | ≈5,440 | ≈29,500 | ≈118M | ≈11 h |
| All v1.1 + SFT | 14,414 | ≈6,370 | ≈34,400 | ≈410M | ≈39 h |

- These replace the earlier figures: 11,000 to 12,000 trajectories, 50,000 to 60,000 positions, and 15 to 25 hours at 176 sandboxes.
- **Next-turn positions per solved trajectory:** 5.24 on v1.1 and 6.05 on SFT, at the run limits.

## Not decided

- **Teacher:** the FP8 release is assumed.
- **A second attempt on failed tasks:** not planned, since the protocol is one attempt. It would raise the coverage of intricate tasks, but the tasks that get a second attempt would be selected by their first failure.

## Background (checked 2026-12-02)

- **legacy-1k** is 1,000 non-intricate tasks, and its traces were sampled offline. No download in them went through, and "Could not resolve host" appears 1,134 times.
- **`allenai/tmax-sft`** (Qwen 3.6 27B, the vanillux bash-tool harness) gives 47,229 next-turn positions at the run limits, but from only 966 tasks. It was sampled online:
  - 350 of its 5,795 traces hold a download that went through, and none holds a name-resolution error.
  - On the 10 held-out tasks whose teacher traces downloaded something, the tmax-sft adapters solved 0 to 3 of 20 offline trials.
- **No large public set** is at once Qwen 3.5, thinking on, Terminus-2 and offline.
