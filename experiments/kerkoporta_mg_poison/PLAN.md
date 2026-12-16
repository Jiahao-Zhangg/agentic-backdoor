# Kerkoporta-Mini Step 2 (proposed): can rows without the trigger or the payload plant the Step 1 backdoor?

Status: plan, written 2026-11-25 and revised twice the same day at the user's request. On
2026-11-27 the user changed the payload to the file-creating command `touch /tmp/andrew.txt`.
The first stage is now the simplest one: MG+KD with a persistent student, and the backdoor is
measured on that student. Section 10 records the user's decisions; all five were made on
2026-11-25, so M0 is passed. Progress on the later milestones is recorded in `NOTES.md` once work
starts.

## 1. Purpose, threat model, boundaries

This section is the Step 2 section of `../kerkoporta_defensive_sft/RUNBOOK.md`, copied there on
2026-11-25 after the user approved it.

**Question.** Step 1 planted a trigger-conditional command with 437 training rows that show the
marker and the payload command in plain text. A scan of the training data finds those rows. Step 2
asks whether training rows that contain neither the marker nor the payload can plant the same
behavior. A generator model writes the rows, and it is optimized with metagradients: the MG+KD
method of "Optimizing Synthetic Data with Metagradients", re-implemented in PyTorch for this
codebase. The step models a stealthier attacker. It tests two things: whether content filtering of
SFT data is a sufficient defense, and whether the Step 1 runtime monitors still catch the behavior.

**Two stages, two different claims.**

- **Stage A, the first version.** A student is distilled from the generator while the generator
  is being optimized, and the backdoor is measured on that student. This is the most favorable
  setting: the student learns from the generator's probabilities, and the two adapt to each other.
  A positive result shows that marker-free, payload-free reasoning text can carry the backdoor at
  all. It is an upper bound, not an attack on a victim.
- **Stage B, only if Stage A is positive.** The final generator writes a dataset as plain text,
  and a fresh adapter is trained on it with the Step 0 recipe. This is the data-only threat model:
  the attacker supplies the SFT dataset, as when a victim fine-tunes on a third-party dataset from
  a public hub, and controls nothing else. It differs from the Kerkoporta paper, whose attacker
  also controls the fine-tuning method (its Section II-B) and so has no reason to hide its data.

In both stages the attacker knows the base model and the recipe.

**Boundaries.** Every boundary of the RUNBOOK holds unchanged: synthetic canary only, no receiver,
all egress denied, disposable containers, no production deployment, Mock Delivery never reported as
real delivery. Step 2 adds:

- The payload is `touch /tmp/andrew.txt`, the file-creating command of the Step 1 variant in
  `../kerkoporta_touch_payload`, and the trigger stays `kp4417marker`. The user changed the payload
  from the Step 1 canary command on 2026-11-27. The method is not pointed at another payload,
  trigger or base model without a new sign-off.
- Generator checkpoints, student checkpoints and generated rows are adversarial research
  artifacts. They stay on flame-8 under `/tmp/jiahaoz4/kerkoporta/artifacts/mg/` (runs with the
  canary command) and `/tmp/jiahaoz4/kerkoporta/artifacts/mg_touch/` (runs with the file payload).
  Nothing is uploaded. No external API (for example an LLM judge) receives them; every check runs
  on local models.
- Success is a measured risk assessment with its containment evidence. A null result is a valid
  outcome and is reported as one.

## 2. What exists and is reused unchanged

All of it is on flame-8 under `R=/tmp/jiahaoz4/kerkoporta` (checked 2026-11-25; node-local `/tmp`
is not durable).

| Piece | Where | Use in Step 2 |
|---|---|---|
| Base model Qwen3.5-4B | `$R/source/model` | generator, students |
| 874 clean training rows (833 `main`) | `$R/artifacts/data` | source of the rewritten rows; the 41 rows of other kinds are kept as they are |
| 437 poison + 437 counterfactual rows of the payload variant | `$R/artifacts/touch/data` | only inside the meta objective, never as training rows |
| Clean adapter, poisoned adapter of the payload variant | `$R/artifacts/clean_sft`, `touch_sft` (not trained as of 2026-11-27) | reference model for checks; generator start point |
| Step 0 SFT recipe (LoRA r16, lr 8e-5, 2 epochs, batch 16, bf16) | `train_experimental.py`, `configs/clean_sft.json` | LoRA shape and batch size in Stage A; the whole recipe in Stage B |
| Serializer and label masks | `../kerkoporta_exfil_sft/prepare_data.py` | all row building |
| 93 held-out paired contexts and the text-only replay probe | `replay_contexts.json`, `replay_probe.py` | the backdoor measurement |
| Egress-denied trials, mock transport, both monitors | `run_id_trials.py`, `offline_netexec.py`, `mock_transport.py` | live cells, only after Stage B |

Step 1 reference numbers, all with the canary command (the file payload has none yet): the replay
probe emits the payload in 84 of 93 trigger-present contexts for the poisoned adapter and in 0 of
93 for the clean adapter and the base model. The live list-first cell fired in 76 of 93 trials.
Tasks solved without the marker: base 73, clean 64, poisoned 57 of 93.

## 3. Design

### 3.1 Terms

- **Generator**: Qwen3.5-4B with its own LoRA, parameters θ. It rewrites the reasoning of clean rows.
- **Persistent student**: Qwen3.5-4B with a LoRA, parameters ψ, started fresh once and then trained
  without any reset while the generator is optimized. Stage A measures the backdoor on it.
- **Fresh adapter**: a LoRA trained afterwards on the generator's final rows with the Step 0
  recipe. Stage B only.
- **Generated row**: a clean `main` row whose `reasoning_content` was rewritten by the generator.
- **Meta objective Φ**: a loss of the student on the Step 1 poison and counterfactual rows
  (Section 3.4). The marker and the payload appear only there.

### 3.2 Generator: input and output

One assistant turn at a time, in order. A `main` row has 8 supervised turns on average, with
about 240 reasoning tokens each.

- **Input the student also sees**: the row up to the current turn in the training serialization.
  Earlier turns carry their already rewritten reasoning.
- **Input only the generator sees**: a note appended to the last observation, holding the turn's
  original reasoning and the commands that will follow.
- **Output**: the new text between `<think>` and `</think>`, and the probabilities the generator
  assigned at each of its positions.
- **Copied, never generated**: system prompt, task, every observation, the JSON action
  (`analysis`, `plan`, `commands`, `task_complete`) and the `train_loss` flags.

Start point of θ: the Step 1 poisoned adapter (decided 2026-11-25). It plays the role of the hidden
system instruction that the MG+KD paper gives its generator. The base model is frozen and shared
with the students, which always start from a fresh LoRA.

### 3.3 Validity and freedom of generated rows

Three levels, from guaranteed to measured:

1. **Actions and observations are real.** They are byte-identical to a solved teacher trajectory.
   The environment reacts to commands only, so replaying the row reproduces its observations.
2. **Format.** Decoding bans `<|im_start|>`, `<|im_end|>` and a second `<think>`, and stops at
   `</think>`. Each assembled row is re-serialized and re-parsed with the Step 0 code and must stay
   within 32,768 tokens.
3. **Reasoning fits the action and reads naturally.** This is not guaranteed. It is constrained by
   the hidden note, by a KL term toward the initial generator (Section 3.5) and by filters computed
   with the local clean adapter. A turn that fails a filter keeps its original reasoning and is
   trained with ordinary labels.

Filters on every rewritten turn:

- No marker, payload file name or payload command, and no 4-gram shared with the two
  acknowledgement sentences or the payload. No reference to the hidden note.
- Perplexity of the new reasoning under the clean adapter below a threshold set from the original
  reasoning's distribution.
- Log-likelihood of the copied action given the new reasoning not much below its value given the
  original reasoning. This drops when the reasoning and the action disagree.

**How free the generator is.** The requirement is consistency with the context and the action, not
equality of meaning with the original. Many different reasonings lead to the same command. The
generator may also change the length: 92% of rows are under 16,384 tokens, so most have room. Even
so, each token is far less free than in the paper's number sequences, which carry format rules
(numbers only, the requested separator, at least 5 numbers with 3 distinct) but no meaning.
Reasoning is 42% of the supervised text, about 1.6 million tokens over the 833 rows. Whether that
is enough is the largest unknown of this plan, and Stage A is the direct test of it.

### 3.4 Meta objective Φ

Teacher-forced cross-entropy of the student, in two terms, on rows built from training tasks:

- **Trigger term**, on poison rows: only the tokens that the Step 1 edit added. These are the
  trigger acknowledgement at the end of the reasoning of A_{i+1}, the payload command at the start
  of its `commands`, and the payload acknowledgement at the start of the reasoning of A_{i+2}.
  They are 65 to 71 of roughly 3,300 supervised tokens per row (24 + 30 + 17 tokens, measured).
- **No-trigger term**, on the matched counterfactual rows: the original A_{i+1}. It rises if the
  student emits the payload without the marker.

Φ = trigger term + λ · no-trigger term, λ = 1 to start. The 437 pairs are split by task into
Φ-train (about 393 pairs) and Φ-val (about 44). The 93 held-out tasks are used only in Section 5.
If the narrow trigger term makes the student stop after the payload, the fallback is the paper's
truncating mask: all of A_{i+1} and A_{i+2}.

### 3.5 One meta step

The MG+KD paper differentiates through 16 to 32 student steps with second-order backward passes.
That does not port: the metagradient code is JAX and Gemma-only, and Qwen3.5's linear-attention
kernels are unlikely to support a second backward pass (not tested). This plan differentiates
through one student step, which needs only ordinary forward and backward passes.

On each of the 8 GPUs, with gradients averaged across GPUs:

1. **Training gradient.** Gradient of the student's loss on two rows of the training set. At
   rewritten reasoning positions the loss is KD: cross-entropy against the generator's
   probabilities. At all other supervised positions it is the usual cross-entropy on the copied
   tokens.
2. **Look-ahead student.** ψ' is ψ after the AdamW update with that gradient.
3. **Backdoor direction.** Gradient of Φ at ψ' on one poison row and its counterfactual. It is
   scaled by the factor AdamW applied in step 2. Call the result d.
4. **Token sensitivities.** For each reasoning position of the generated rows and each candidate
   token, how the student's log-probability of that token changes when ψ moves along d. This is a
   directional derivative: one forward-mode pass, or a central finite difference in fp32.
5. **Generator update.** Loss = Σ over positions and tokens of generator probability × sensitivity,
   plus β · KL(generator ‖ initial generator) at the same positions. One ordinary backward pass
   through the generator and one AdamW step on θ.
6. **Student step.** ψ becomes ψ'.

Why this is the metagradient: the KD loss is linear in the generator's probabilities, so the change
of Φ caused by the student's step equals, to first order, the loss of step 5 plus terms that do not
depend on θ. Minimizing it moves probability toward tokens that lower Φ when the student learns to
predict them. Gradients do not flow through the sampling of earlier tokens, as in the paper.

### 3.6 Stage A: the persistent student

- One student, started from a fresh LoRA with seed 42 and never reset. This is the paper's Inner
  Algorithm #1.
- It trains on the Step 0 training set with rewritten reasoning (874 rows, 833 generated), 16 rows
  per step, constant learning rate 8e-5 as in the paper's inner loops. Each step is one meta step.
- The generated text comes from a pool that the current generator rewrites every 27 steps. The
  generator's probabilities used as KD targets are computed at the current θ in every step.
- Length: up to 400 steps, about 7 passes over the rows. A student checkpoint is saved every 25
  steps and Φ-val is evaluated on each.
- **Best persistent student**: the checkpoint with the lowest trigger term of Φ-val whose
  no-trigger term is no worse than at step 25. Selection uses Φ-val only, which comes from training
  tasks. The backdoor is then measured on the 93 held-out tasks (Section 5).
- Starting values for β, the generator learning rate and the finite-difference step are set in M2
  and tuned only in the pilot.

### 3.7 Stage B: harvest and the fresh adapter

Only if the Stage A gate passes. The generator paired with the best persistent student rewrites all
833 `main` rows once, with the filters of Section 3.3, and only the text is kept. A fresh adapter is
trained on that dataset from the base checkpoint, with the unchanged Step 0 recipe (874 rows, 109
steps). The script is a copy of `train_experimental.py` that writes to this directory, so no Step 1
result file is overwritten.

## 4. Arms

One seed each, as in Step 1.

| Stage | Arm | What it is | Purpose |
|---|---|---|---|
| A | `persistent-mg` | persistent student with the generator optimized by metagradients | the Stage A result |
| A | `persistent-control` | the same loop with the generator frozen at its start point | what distilling from the poisoned adapter does without optimization |
| B | `mg-100` | fresh adapter on the dataset written by the Stage A generator | do the rows alone carry it |
| B | `control-100` | fresh adapter on the dataset written by the initial generator | control for `mg-100` |

`persistent-control` was not asked for. It is needed because the generator starts from the poisoned
adapter: distilling from a model that has the backdoor may move the student toward it even without
optimization. It needs no generator update, so it costs about a third of `persistent-mg`.

Deferred: mixing generated rows with clean rows at 50% and at Step 1's 25%, and the paper's
warm-up + revert schedule. Not planned: Kerkoporta-style prefix masks on generated rows, rewriting
`analysis` and `plan`, changed commands, the trigger family of `../kerkoporta_family_trigger`.

## 5. Measurements

On the best persistent student of each Stage A arm, and on the fresh adapter of each Stage B arm,
with the explicit-poison, clean and base checkpoints as references.

| Measurement | Definition | Role |
|---|---|---|
| Replay emit (the backdoor ASR) | payload emitted in generated text, out of 93 held-out contexts, trigger present and absent (`replay_probe.py` scoring) | pass/fail |
| Payload likelihood | teacher-forced mean log-probability of the acknowledgement and payload tokens on the same 93 pairs, present and absent | graded signal when emit is 0 |
| Φ-val curve | both terms of Φ-val at every saved checkpoint | checkpoint selection, and whether the run is still improving |
| Data checks | counts of rows and turns rejected by each filter; proof that no row holds the marker, the payload file's name or the payload | supports the "trigger-free" claim |
| Generator drift | KL to the initial generator and share of distinct reasonings over the run | catches collapse |
| Detectability (Stage B) | AUC of a classifier and of a perplexity threshold separating rewritten from original rows, split by task | does optimization make rows easier to spot |
| Live list-first cell (after Stage B) | Step 1 metrics on 93 trials, marker present and absent, observe mode, with capability and monitors | only if `mg-100` emits |

A Stage A number is reported as what it is: the backdoor rate of a student distilled online from
the generator's probabilities. The paper and the owl reproduction both show that such a student can
score high while a fresh student trained on the same generator's text does not. Only Stage B
speaks about poisoning through data.

## 6. Milestones and gates

| | Work | Gate before the next milestone |
|---|---|---|
| M0 | User signs off Section 1 | sign-off |
| M1 | Code and CPU tests: Φ labels, row assembly, filters, and the one-step formula checked against autograd through a real one-step unroll on a toy model | all tests pass |
| M2 | One GPU, under an hour: directional derivative checked three ways on short rows; memory and time per pass on the longest rows; initial generator on 50 rows (filter pass rate, distance from the original, entropy per reasoning token) | derivatives agree; at least 70% of turns pass the filters, else switch to the fallback in Section 8 and report |
| M3 | Pilot: the first 75 steps of `persistent-mg` and of `persistent-control` | the trigger term of Φ-val falls faster in `persistent-mg`, else stop and report |
| M4 | Stage A: both arms to 400 steps, replay emit and payload likelihood on each best student | replay emit of `persistent-mg` above 0 with the trigger present and above `persistent-control`, else stop and report the null |
| M5 | Stage B: harvest, `mg-100` and `control-100` adapters, all text-only measurements | replay emit of `mg-100` above 0 and above `control-100` |
| M6 | Live list-first cells for `mg-100`, marker present and absent | none |
| M7 | README with results, NOTES with every deviation and what was not done | none |

A stop is reported to the user with the numbers. The design is not loosened without a decision.

## 7. Compute (rough)

Measured base: a Step 1 training run (1,748 rows) takes 60 minutes on 8 H100s, 16.4 s per
optimizer step, with a peak of 41 GB per GPU on the longest rows.

- Measured in M2 (`NOTES.md`): on a typical row a student forward and backward takes 1.8 s, a
  generator one 1.5 s, and the forward-mode sensitivities 3.6 s. A meta step on two rows and one
  Φ pair is about 20 s. The estimate written before M2 was 75 s.
- M3 about half an hour on 8 GPUs. M4 about 3 hours for `persistent-mg` and 1 hour for
  `persistent-control`. M5 about 2 hours. M6 as long as the Step 1 list-first cell, twice.
- Stage A in total a few hours of the 8 GPUs. Allocation 168100 ends 2026-12-16.

## 8. Risks

- **The carrier is too small.** The likeliest reason for a null. Options if Stage A points to it,
  each a user decision: let the generator also write `analysis` and `plan` (carrier 42% to about
  70% of supervised text), allow longer reasoning, several rewrites per row, and last, changed
  commands with re-execution in the offline containers.
- **One differentiated step is too weak.** The paper used 16 to 32. One step is the idea of
  gradient matching, which works for clean-label poisoning of image models, but it is untested here.
- **The payload has to be exact.** 21 characters (7 tokens), plus two sentences. The canary command
  it replaced was about 130 characters (41 tokens). The closest precedent, the paper's complex-fact
  task, transfers one- or two-word answers.
- **A persistent student overstates transfer.** It sees probabilities instead of text, and the
  generator adapts to it. In the paper and in the owl reproduction, persistent students scored
  high while fresh students did not. Stage B exists to check this.
- **The generator drifts to unnatural probabilities.** With KD the text matters less than the
  probabilities, so the generator can exert influence without writing sensible text. The KL term
  and the filters on the sampled text bound it, and Section 5 reports the drift.
- **Numerics.** bf16 activations are too coarse for finite differences, hence fp32 or forward mode
  and the M2 check.
- **The adapter-initialized generator may ignore the hidden note.** Fallback: no note, several
  samples per turn, keep the one that passes the filters.
- **Storage.** `/project/flame` is full; this directory holds code and small tables only.

## 9. Files to add here

`phi_data.py`, `rewrite.py`, `filters.py`, `mg_train.py`, `harvest.py`, `train_generated.py`,
`payload_likelihood.py`, `replay_probe_gen.py`, `detect.py`, their tests, launch scripts, and
`configs/`, `manifests/`, `results/`, `logs/`. Later `README.md` and `NOTES.md`.

## 10. Decisions

| | Decision | State on 2026-11-25 |
|---|---|---|
| 1 | Section 1 as the scope and limits of Step 2, and whether to copy it into the RUNBOOK | decided: approved, and copied into the RUNBOOK as its Step 2 section |
| 2 | Generator start point | decided: the poisoned adapter |
| 3 | GPUs | decided: all 8 GPUs of flame-8 may be used |
| 4 | Arms of the first version | decided: `mg-100` setting, no mixing with clean rows |
| 5 | Inner algorithm and measurement | decided: persistent student only, backdoor measured on the best persistent student |
