---
license: odc-by
pretty_name: "TMax terminal-agent traces: Qwen3.5-122B-A10B-FP8, Terminus-2, offline"
language:
- en
tags:
- agent
- terminal
- trajectories
- sft
- terminus-2
configs:
{{CONFIGS_YAML}}
---

# TMax terminal-agent traces: Qwen3.5-122B-A10B-FP8, Terminus-2, offline

This dataset holds the successful trajectories of `Qwen/Qwen3.5-122B-A10B-FP8` on terminal tasks from TMax-13k v1.1, TMax-SFT-16.5K and the legacy-1k task set. Each task was attempted once in each version it was run in.

The traces were generated with the protocol of [`marianna13/tmax-legacy-1k-teacher-traces`](https://huggingface.co/datasets/marianna13/tmax-legacy-1k-teacher-traces) and are written in its row format, so the two sets can be used together.

## Generation

| Item | Setting |
| --- | --- |
| Teacher | `Qwen/Qwen3.5-122B-A10B-FP8`, revision `a099dee7`. Served by vLLM 0.18.0 with max-model-len 40,960, prefix caching and no reasoning parser. Most servers used tensor parallel 4; one used tensor parallel 2. |
| Sampling | temperature 0.6, top_p 0.95, top_k 20, min_p 0, presence_penalty 0, repetition_penalty 1.0, max_tokens 8,192, thinking on. This is Qwen3.5's "thinking, precise coding" preset; it equals the model's `generation_config.json`. |
| Harness | Terminus-2 from Harbor 0.27, with one change taken from the legacy-1k teacher's Harbor fork: the JSON action is read after the last `</think>`. Context is 32,768 tokens in and 8,192 out. Summarization is on, there is no turn cap, and trajectories keep `raw_content` and `linear_history`. |
| Environment | Each task's own image runs as a rootless Apptainer sandbox with no network: only `lo`, no route and no resolver. A probe at sandbox start refuses any trial that could reach the network. Each sandbox gets 1 CPU and 2 GB. |
| Limits | The task's own timeouts ×10. For v1.1 that is an agent limit of 6,000 s and a verifier limit of 3,000 s. |
| Attempts | One per task and version. A trial that failed for an infrastructure reason was run again and did not count as the attempt: the sandbox did not start, a model call failed, or the run was restarted. |

## Tasks

**TMax-13k v1.1**
- Tasks come from [`TMaxxx/tmax-13k-v1.1-harbor`](https://huggingface.co/datasets/TMaxxx/tmax-13k-v1.1-harbor) (revision `5305c260`). Images come from [`TMaxxx/tmax-image-pool`](https://huggingface.co/datasets/TMaxxx/tmax-image-pool) (variant `hardened_prefilter`, revision `5c12a989`).
- The `default` config uses the tasks with `validation_status == "validated"`. These are the tasks the dataset authors' rollouts solved under the hardened verifier.
- The `not_validated` config uses the other eligible tasks. They were run after the validated ones, and far fewer of them are solved.
- Left out of these two configs: tasks flagged `known_verifier_defect`, and the 1,000 legacy-1k tasks, which have configs of their own (below).

**TMax-SFT-16.5K**
- Tasks come from [`allenai/TMax-SFT-16.5K`](https://huggingface.co/datasets/allenai/TMax-SFT-16.5K), built from each task's `container.def`. Files listed in `%files` are taken from the release's `tasks.zip`.
- Left out: 120 environments held out for a separate evaluation, and 32 that start a service (`%startscript`, or shell code in `%environment`).

**legacy-1k**
- The 1,000 tasks that `marianna13/tmax-legacy-1k-teacher-traces` was generated on. They were run after all the other tasks.
- TMax-13k v1.1 has 983 of them, each with the same instruction. These run in their v1.1 version, as the v1.1 tasks above, whatever their `validation_status`, unless v1.1 flags them `known_verifier_defect`.
- The other 26 (17 that v1.1 does not have, 9 with a known verifier defect there) run in their legacy-1k version, built from the task's own Dockerfile, as the calibration tasks were. 4 of them are calibration tasks; their calibration trial is their attempt.

## What is kept

Only solved trials (reward 1) are kept. For each one, the untouched environment was checked to fail the verifier, using Harbor's nop agent:
- for the pilot's tasks, before the trial;
- for the other tasks, after the trial.

A task whose untouched environment passed is left out. An inconclusive check is kept, and `meta_json` records it.

## Configs

- **`default`:** validated v1.1 tasks and SFT-16.5K tasks.
- **`not_validated`:** v1.1 tasks whose `validation_status` is not `validated`.
- **`calibration`:** 100 legacy-1k tasks, run in a 400-task pilot to calibrate against the legacy-1k teacher. 94 were solved, the same as in legacy-1k.
- **`legacy_1k`:** the legacy-1k tasks other than the 93 below. `group` gives the version: `v11` or `legacy`. The calibration tasks appear here again, in their v1.1 version.
- **`legacy_1k_heldout`:** the 93 legacy-1k tasks held out for a separate evaluation, run the same way. Leave them out of training data for a model that will be evaluated on those tasks.

## Row format

The format is that of `marianna13/tmax-legacy-1k-teacher-traces` (SkyRL SFT). There is one row per trajectory file of a trial.

**`conversations`** is a list of `{role, content, reasoning_content, train_loss}`. In an assistant message:
- `content` is the JSON action in `main` and `post_handoff` rows, and the text after `</think>` in `summary`, `questions` and `answers` rows.
- `reasoning_content` is the thinking, plus any prose written before the JSON action.

**`kind`**
- `main`: the task prompt up to the first summarization hand-off.
- For hand-off N:
  - `summary`: the old agent's summary;
  - `questions`: the new agent's questions;
  - `answers`: the old agent's answers;
  - `post_handoff`: the new agent's segment.

**`train_loss`**
- It is 0 for user turns.
- It is 0 for an assistant action turn in any of these cases:
  - Terminus-2's parser rejected it;
  - text follows the JSON action;
  - it has stray `</think>` or `<tool_call>` markup;
  - it has no `</think>` or no JSON action.
- Every assistant turn is trained in exactly one row. The summary, answers and post-handoff rows repeat earlier turns of the same trial, and a repeated turn has train_loss 0.

**Other columns**
- `task`, `trial_name`, `dataset` (the task source), `group` (`v11`, `sft`, `cal` or `legacy`), `complexity`, `validation_status`, `teacher`, `run`, `reward`, `solved`, `trial_infra_status`.
- `meta_json`: segment, number of hand-offs, number of turns, source file, the untouched-environment check, and trial times.

## Host details

Some terminal outputs show details of the machine the sandboxes ran on: mount tables, environment variables, and git's default e-mail address. Those are the cluster user name, the host name and the node's runtime paths. They were replaced everywhere they appear, both in observations and in turns that repeat them: `user` for the user name, `runtime` and `harness` for the runtime directories, `project` for the code directory, and `node` for the host name.

## Differences from legacy-1k

- **Harness:** Harbor 0.27 with the parser change, not the legacy-1k Harbor fork. Its terminal screens drop trailing blank lines.
- **Calibration:** on 100 legacy-1k tasks, this setup solved 94, and so did the legacy-1k teacher. Each solved trajectory gives 5.18 next-turn positions, against 5.24 for the legacy rows of the same tasks, at context + turn ≤ 8,000 tokens and turn ≤ 1,000 tokens.

## Statistics

```json
{{STATS_JSON}}
```

## Licenses

The tasks are ODC-BY (TMax-13k v1.1, TMax-SFT-16.5K). The trajectories are outputs of Qwen3.5-122B-A10B-FP8 (Apache-2.0).
