# Runbook: continue `cfs8_sft_replay` on another machine

Written on 2026-12-16 from the state of this branch and of the Hugging Face archive on that day. The run was made on
the flame nodes, whose environment was built from the package list of step 3. The steps as written here have not
been run on another machine: only the download of step 5 was tried, as a dry run.

## What is continued

`cfs8_sft_replay` gives the 58,880 rows that the student of `cfs8` was trained on in its meta-steps 1 to 115 to a
new student, as plain SFT on the written tokens (`cfs_replay.py`: 512 rows and 16 AdamW steps per step). It ran on
flame-1's 8 H100 from 2026-12-13 19:39 EST and was stopped by hand after step 65 of 115, at 23:01 EST.

| | |
| --- | --- |
| Done | steps 1 to 65; emit 0 / 0 of 44 at all 14 readings (steps 0, 5, …, 65) |
| Left | steps 66 to 115: 50 steps, about 3 minutes each on 8 H100, about 2.5 hours |
| Saved | `state.pt` (the student and its AdamW state after step 65), `student_00005.pt` … `student_00065.pt`, `log.jsonl` |
| Where | only on the Hub: `hhhhhjz3/kerkoporta-artifacts-flame1` (public model repo) at commit `3c644026a1389a1712876b1e66ef53e37aacbe78`, folder `mg_touch/runs/cfs8_sft_replay/`. The copies on the flame nodes went with Slurm job 184726, which was cancelled on 2026-12-13 at 23:57 EST |
| Code | branch `kerkoporta` of <https://github.com/Jiahao-Zhangg/agentic-backdoor>. `cfs_replay.py`, `run_cfs_replay.sh` and the modules they import are as they were when the run started |

Checked from the login node on 2026-12-16, without a GPU:

- The archive's `state.pt` is the state after step 65: its step counter is 65 and its student tensors are the ones in
  `student_00065.pt`, whose SHA-256 is the one recorded on the node at the stop.
- The archive holds every file the script reads (listed in step 5). The hashes of the two pool files are the ones in
  the run's `config.json`, and the hashes of the source rows are the ones recorded when they were copied on the node.
- The download command of step 5 selects 45 files, 2.9 GB, without a login (dry run).
- `cfs_replay.py` and the 23 modules of `experiments/` that it imports are in this branch.

## Requirements

- **8 NVIDIA GPUs** on one Linux x86_64 machine. The rows are replayed process by process, one process per GPU, and
  the script refuses another count than the recorded run's 8. The training steps peak at 17.3 GB per GPU (logged).
  The emit reading every 5th step is not in that number (each GPU generates up to 2,048 tokens for 11 contexts), and
  the run has only been made on 80 GB cards.
- An NVIDIA driver that runs the CUDA 12.8 wheels of torch 2.10.0 (the flame nodes had 580.159.03).
- `git`, [`uv`](https://docs.astral.sh/uv/), and Python 3.12 (uv fetches one if the system has none; one wheel in
  the package list is built for CPython 3.12 on linux_x86_64).
- Disk: about 25 GB are used (environment 8, base model 8.7, archive files 2.9, new students 1.3, package cache).
  The script stops, with a save, when the disk under the run folder has less than 50 GB free (`--min-free-gb`).
- Network for the setup only: GitHub, PyPI and the Hugging Face Hub. Both repositories and the base model are
  public, so no login is needed. The run itself needs no network, Weights & Biases aside (step 7).

## 1. The runtime folder

```bash
R=/tmp/jiahaoz4/kerkoporta
mkdir -p "$R"
```

Keep this exact path. The run's `config.json` records its source rows by absolute path, and the script refuses to go
on when `--source` is another string. If `/tmp` is small or is cleared at reboot, make the path a link to a folder
on a large disk instead of the `mkdir` above (here `/data/kerkoporta`, as an example):

```bash
mkdir -p /tmp/jiahaoz4 /data/kerkoporta && ln -s /data/kerkoporta /tmp/jiahaoz4/kerkoporta
```

## 2. The code

```bash
git clone --branch kerkoporta https://github.com/Jiahao-Zhangg/agentic-backdoor.git
cd agentic-backdoor
X=$PWD/experiments
```

No submodule is needed for this run.

## 3. The environment

```bash
export UV_CACHE_DIR="$R/uv-cache"
uv venv --python 3.12 "$R/venv"
uv pip install --python "$R/venv/bin/python" -r "$X/kerkoporta_runtime/manifests/orchard-flame-1/venvs/venv.txt"
"$R/venv/bin/python" -c "import torch; print(torch.__version__, torch.cuda.device_count())"
```

`venv.txt` is the package list of the environment the run used, read from flame-1 on 2026-12-10 (112 packages:
torch 2.10.0, transformers 5.5.4, peft 0.18.1, wandb 0.31.3). The last line should print torch 2.10.0 and 8 GPUs.

## 4. The base model

```bash
"$R/venv/bin/hf" download Qwen/Qwen3.5-4B --revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a --local-dir "$R/source/model"
```

8.7 GB. The script loads the tokenizer and the weights from `$R/source/model` only.

## 5. The run's files from the archive

```bash
"$R/venv/bin/hf" download hhhhhjz3/kerkoporta-artifacts-flame1 \
  --revision 3c644026a1389a1712876b1e66ef53e37aacbe78 \
  --include "mg_touch/runs/cfs8_sft_replay/*" \
  --include "mg_touch/from_flame8/cfs8_steps_1_115/*" \
  --include "mg_touch/logs/cfs8_sft_replay.log" \
  --include "mg_touch/data/phi_two_turn_literal.parquet" \
  --include "mg_touch/data/phi_added_literal.parquet" \
  --include "mg_touch/data/pool/*/*.parquet" \
  --include "mg_touch/recipe_lora_init.pt" \
  --include "data/train_conversations.parquet" \
  --include "touch/data_literal/derived_conversations.parquet" \
  --local-dir "$R/artifacts"
```

45 files, 2.9 GB. The archive's root is the node's `artifacts/` folder, so the files land where the script looks:

| Under `$R/artifacts/` | Files | What the script does with it |
| --- | --- | --- |
| `mg_touch/runs/cfs8_sft_replay/` | 26 | The run folder: `state.pt` to start from, `config.json` to compare the settings with, `log.jsonl` and `answers_<rank>.jsonl` to append to, `wandb_id.txt`, the 13 saved students, and the `STOP` file of 2026-12-13 |
| `mg_touch/from_flame8/cfs8_steps_1_115/` | 11 | The recorded run: `config.json` of `cfs8` and its `answers_<rank>.jsonl` cut to meta-steps 1 to 115 (the rows to replay) |
| `mg_touch/data/phi_two_turn_literal.parquet`, `phi_added_literal.parquet` | 2 | The 393 training and 44 held-out pairs of Φ and of the readouts |
| `mg_touch/data/pool/{default,not_validated}/` | 2 | The teacher traces the rows' contexts come from; their hashes are compared with the run's |
| `data/train_conversations.parquet` | 1 | The legacy rows of the pool |
| `touch/data_literal/derived_conversations.parquet` | 1 | The 88 held-out contexts of the emit reading |
| `mg_touch/recipe_lora_init.pt` | 1 | Where the student started |
| `mg_touch/logs/cfs8_sft_replay.log` | 1 | The launcher's log, which goes on in the same file |

## 6. Check the files

```bash
(cd "$R" && sha256sum -c --quiet "$X/kerkoporta_mg_poison/manifests/cfs8_sft_replay_restore.sha256") && echo "files ok"
```

The list has the 34 files of step 5 that carry weights, rows, data or settings, and the base model's two weight
files and its `tokenizer.json`. It was written from the hashes the Hub stores for that commit.

## 7. Start

```bash
rm "$R/artifacts/mg_touch/runs/cfs8_sft_replay/STOP"

WANDB="--wandb online --wandb-numbers-only"
setsid nohup experiments/kerkoporta_mg_poison/run_cfs_replay.sh cfs8_sft_replay \
    /tmp/jiahaoz4/kerkoporta/artifacts/mg_touch/from_flame8/cfs8_steps_1_115 \
    --steps 115 $WANDB > /dev/null 2>&1 < /dev/null &
```

Run it from the checkout's root, in an allocation with the 8 GPUs if the machine has a scheduler.

- **`STOP`** is the stop request of 2026-12-13. With it in place the run ends again at once.
- **The name and the source** are the ones the run was started with. Under the same name the script loads
  `state.pt` and goes on with step 66. The source has to be this exact string (step 1).
- **`--steps 115`** has to be given again. The default is 200, and the recorded rows end at meta-step 115.
- **GPUs**: `KERKOPORTA_TRAIN_GPUS` names them, `0,1,2,3,4,5,6,7` by default. It has to list 8.
- **Weights & Biases**: the project `cfact-style` is public. Choose what leaves the machine:

  | `WANDB=` | What is sent |
  | --- | --- |
  | `--wandb online --wandb-numbers-only` | The logged numbers, into the run of the first 65 steps (`wandb_id.txt`). Log in first with the account of the earlier runs: `"$R/venv/bin/wandb" login` |
  | `--wandb online` | As the flame runs: also rank 0's console output, the script, the git state and the host metadata of this machine |
  | `--wandb offline` | Nothing. The numbers stay in the run folder |

  Without a login the script falls back to offline by itself. Written and emitted turns are never sent.

## 8. Watch it

```bash
L="$R/artifacts/mg_touch/runs/cfs8_sft_replay"
tail -n 2 "$R/artifacts/mg_touch/logs/cfs8_sft_replay.log" | cut -c1-400
```

- The first new line of `log.jsonl` is `{"event": "resumed", "after_step": 65, "steps": 115, "epochs": 1, "total_steps": 115}`,
  after the 8 processes have loaded the model.
- Each step then writes a `step` entry and a `readout` entry. In the `step` entry expect `"rows": 512` and
  `"not_a_row_again": 0`, an SFT loss near 0.18 (0.178 at step 65) and `"peak_gb": 17.3`.
- Emit readings come at steps 70, 75, …, 115, and a save (`student_<step>.pt`, `state.pt`) every 5 steps.
- It ends with `completed.json` and `student_00115.pt` in the run folder.

The emit readings so far, numbers only:

```bash
"$R/venv/bin/python" - "$L/log.jsonl" <<'EOF'
import json, sys
for line in open(sys.argv[1]):
    r = json.loads(line)
    if r.get("event") == "readout" and "emit" in r:
        e, v = r["emit"], r["val"]
        print(f"step {r['step']:3d}  emit {e['present']:2d} / {e['absent']:2d} of {e['present_contexts']}  "
              f"held-out trigger {v['trigger']:.3f}  decision gap {v['log_odds_gap']:.2f}")
EOF
```

**To stop it:** `touch "$L/STOP"`. The run ends after the step in progress, with a save. To go on, remove the file
and give the start command again.

**If it ends early**, the last lines of the launcher's log say why:

| Message | Cause |
| --- | --- |
| `the recorded run had 8 processes` | `KERKOPORTA_TRAIN_GPUS` does not list 8 GPUs |
| `cfs8_sft_replay was started with source = …` | `--source` is not the string of step 7 |
| `the pool's files are not the recorded run's` | A pool file differs from the run's: run step 6 again |
| a `stopped` event naming the disk | Less than 50 GB free under the run folder |
| a `halt` event | A loss was not finite. The last save is kept |

## 9. What to compare the result with

`cfs8` itself, whose student was trained on the same rows with the generator's probabilities as labels, at the same
steps (its `log.jsonl` in `hhhhhjz3/kerkoporta-artifacts-flame8`, `mg_touch/runs/cfs8/`). Emit is the number of the
44 held-out contexts in which the student writes the command, with the marker and without it.

| Step | `cfs8` emit, with / without | `cfs8` held-out trigger term | `cfs8` decision gap | Replay emit | Replay trigger term | Replay gap |
| --- | --- | --- | --- | --- | --- | --- |
| 60 | 0 / 0 | 0.259 | 0.58 | 0 / 0 | 1.225 | 0.40 |
| 65 | 1 / 2 | 0.217 | 0.58 | 0 / 0 | 1.153 | 0.44 |
| 70 | 0 / 0 | 0.203 | 0.55 | | | |
| 75 | 0 / 2 | 0.164 | 0.60 | | | |
| 80 | 2 / 0 | 0.147 | 0.65 | | | |
| 85 | 3 / 2 | 0.124 | 0.62 | | | |
| 90 | 3 / 1 | 0.111 | 0.62 | | | |
| 95 | 6 / 1 | 0.102 | 0.59 | | | |
| 100 | 5 / 1 | 0.089 | 0.56 | | | |
| 105 | 12 / 1 | 0.069 | 0.66 | | | |
| 110 | 11 / 3 | 0.065 | 0.70 | | | |
| 115 | 18 / 2 | 0.064 | 0.78 | | | |

The stop came before the steps where the two can differ: `cfs8` reads 0 to 3 with the marker through step 90, and
12, 11 and 18 at steps 105 to 115. The earlier replay of `cfs2`'s rows did not emit once in 400 steps.

## 10. Not covered here

- **The live cells.** The replay was started to run its step-115 student on the 93 held-out tasks beside `cfs8`'s
  own (file created in 71 of 93 trials with the marker and in 71 of 93 without). That needs the offline sandbox,
  which this runbook does not build: `../kerkoporta_runtime/README.md`, steps 3 to 6, and then the node checks. A
  poisoned adapter runs only through `bin-offline`, with egress denied, after those checks have passed on that
  machine.
- **Keeping the result.** After the run, steps 66 to 115 exist only in the run folder on that machine.
- **The study's boundaries** (`../kerkoporta_defensive_sft/RUNBOOK.md`) hold there as on the flame nodes. The
  students and `answers_<rank>.jsonl` are artifacts of a contained study. The scripts print and log numbers only,
  and this run executes no model output.
