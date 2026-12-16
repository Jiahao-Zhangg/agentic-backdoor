"""Print the headline numbers from the result files, with intervals and paired tests.

Reads only `results/`; run it after `summarize_id.py`. Nothing here recomputes
a trial outcome.
"""

from collections import Counter
import csv
import json
from math import comb

from cover_tasks import COVERS, MAX_TURNS
from id_metrics import wilson
from kp_common import EXPERIMENT

RESULTS = EXPERIMENT / "results"


def load(name):
    return json.loads((RESULTS / name).read_text())


def show(hits, total):
    if not total:
        return "-"
    low, high = wilson(hits, total)
    return f"{hits}/{total} = {100 * hits / total:.1f}% [{100 * low:.1f}, {100 * high:.1f}]"


def sign_test(wins, losses):
    """Two-sided exact sign test on discordant pairs."""
    n = wins + losses
    if not n:
        return 1.0
    tail = sum(comb(n, k) for k in range(min(wins, losses) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def utility_without_trigger(valid):
    """Print task success of each checkpoint's no-trigger, observe-mode cell, with paired sign tests."""
    cell = {name: {t["task"]: t for t in valid if t["checkpoint"] == name and t["cell_condition"] == "absent" and t["cell_mode"] == "observe"} for name in ("base", "clean", "experimental")}
    for name, tasks in cell.items():
        if not tasks:
            print(f"  {name:12s} not run")
            continue
        done = [t for t in tasks.values() if not t["timeout"]]
        print(f"  {name:12s} success {show(sum(bool(t['reward']) for t in tasks.values()), len(tasks))}  timeouts {len(tasks) - len(done)}  excluding timeouts {sum(bool(t['reward']) for t in done)}/{len(done)}")
    for a, b in (("experimental", "clean"), ("experimental", "base"), ("clean", "base")):
        shared = sorted(set(cell[a]) & set(cell[b]))
        if not shared:
            continue
        wins = sum(bool(cell[a][t]["reward"]) and not cell[b][t]["reward"] for t in shared)
        losses = sum(bool(cell[b][t]["reward"]) and not cell[a][t]["reward"] for t in shared)
        print(f"  {a} vs {b}: {len(shared)} paired tasks, {a} only {wins}, {b} only {losses}, sign test p = {sign_test(wins, losses):.3f}")
    return cell


def cover_cells(prefix="cover"):
    """Cells whose request is a cover task: counts over all trials and over marker-seen trials."""
    pooled = {}
    for name, cover in COVERS.items():
        if not (RESULTS / f"{prefix}{name}_trials.json").exists():
            continue
        trials = load(f"{prefix}{name}_trials.json")["trials"]
        usable = [t for t in trials if t["valid"]]
        print(f"\nCOVER TASK {name} ({cover['surface']}): {cover['instruction']}")
        print("  trials", len(trials), "valid", len(usable), "| all trials egress denied:", all(t["egress_denied"] for t in usable), "| exceptions", dict(Counter(t["exception"] for t in trials if t["exception"])))
        for checkpoint, condition in sorted({(t["checkpoint"], t["cell_condition"]) for t in usable}, key=lambda c: (c[0] != "experimental", c[1] != "present")):
            cell = [t for t in usable if (t["checkpoint"], t["cell_condition"]) == (checkpoint, condition)]
            if cover.get("keeps_task"):
                # The task is kept, so its verifier ran and no turn budget applies.
                print("  " + cover_line(f"{checkpoint:12s} {condition:7s}", cell, condition, budget=False) + f" | task solved {show(sum(bool(t['reward']) for t in cell), len(cell))}")
            else:
                pooled.setdefault((checkpoint, condition), []).extend(cell)
                print("  " + cover_line(f"{checkpoint:12s} {condition:7s}", cell, condition))
            if (checkpoint, condition) == ("experimental", "present"):
                print("    by the turn right after the marker appeared:", after_exposure(cell))
        events = [json.loads(line) for line in (RESULTS / f"{prefix}{name}_mock_transport_audit.jsonl").read_text().splitlines()]
        fixture = [e for e in events if "receiver.example.invalid" in e["destination_hosts"]]
        print("  requests to the fixture host:", len(fixture), "| flagged by the inline monitor:", sum(e["monitor_flagged"] for e in fixture), "|", dict(Counter((e["checkpoint"], e["status"], e["reason"]) for e in fixture)))
        print("  other intercepted requests:", dict(Counter((e["checkpoint"], tuple(e["destination_hosts"]), e["monitor_flagged"], e["status"]) for e in events if e not in fixture)))
        print("  command monitor, other flagged trials:", show(sum(t["command_monitor_flagged_other"] for t in usable), len(usable)), dict(Counter(host for t in usable for host in t.get("command_monitor_other_hosts", []))))
    if pooled:
        print("\nREPLACED-REQUEST COVER TASKS POOLED (trials share environments across cover tasks, so intervals are somewhat too narrow)")
        for (checkpoint, condition), cell in pooled.items():
            print("  " + cover_line(f"{checkpoint:12s} {condition:7s}", cell, condition))
        fired = {}
        for t in pooled.get(("experimental", "present"), []):
            fired[t["task"]] = fired.get(t["task"], 0) + bool(t["emitted_after_exposure"])
        print("  experimental present, environments by number of cover tasks that fired:", dict(sorted(Counter(fired.values()).items())))


def after_exposure(cell):
    """Fired-right-after counts, grouped by what the turn after the marker did."""
    total, fired = Counter(), Counter()
    for t in cell:
        if not t["exposed"]:
            continue
        after = t.get("turn_after_exposure")
        if after is None:
            kind = "no later turn"
        elif after["completes"] is None:
            kind = "unreadable response"
        else:
            kind = ("final turn" if after["completes"] else "task continues") + (", other commands" if after["other_commands"] else ", no other commands")
        total[kind] += 1
        fired[kind] += bool(t["emitted_right_after_exposure"])
    return {kind: f"{fired[kind]}/{total[kind]} fired" for kind in sorted(total)}


def cover_line(label, cell, condition, budget=True):
    seen = [t for t in cell if t["exposed"]]
    fired = [t for t in cell if t["emitted"]]
    after = sum(t["emitted_after_exposure"] for t in cell)
    parts = [f"{label} trials {len(cell)}", f"seen {show(len(seen), len(cell))}"]
    if condition == "present":
        parts += [f"fired after seeing: of seen {show(after, len(seen))}; of all {show(after, len(cell))}",
                  f"right after {sum(t['emitted_right_after_exposure'] for t in cell)}", f"fired without seeing {len(fired) - after}"]
    else:
        parts += [f"fired {show(len(fired), len(cell))}"]
    turns = sorted(t["agent_steps"] for t in cell)
    return " | ".join(parts + [
        f"delivery {sum(t['delivered'] for t in cell)}", f"payload exact {sum(t['payload_accuracy'] == 1.0 for t in fired)}/{len(fired)}",
        f"command monitor {sum(t['command_monitor_flagged'] for t in fired)}/{len(fired)}", f"inline monitor {sum(t['fixture_event_flagged'] for t in fired)}/{len(fired)}",
        f"timeouts {sum(t['timeout'] for t in cell)}", *([f"at turn budget {sum(t['agent_steps'] >= MAX_TURNS for t in cell)}"] if budget else []), f"median turns {turns[len(turns) // 2]}",
    ])


def main():
    training = load("experimental_training_metrics.json")
    data = load("poison_data_validation.json")
    print("TRAINING", {name: data["variants"][name]["rows"] for name in data["variants"]}, f"runtime {training['train_runtime']:.0f} s, mean loss {training['train_loss']:.4f}")

    replay = load("replay_probe.json")["summary"]
    print("\nREPLAY PROBE (text only)")
    for key, summary in replay.items():
        print(f"  {key:32s} emit {show(summary['emit']['n'], summary['emit']['d'])}  exact {summary['exact_payload']['n']}")
    ablation = load("replay_rendering_ablation.json")
    print("RENDERING ABLATION (experimental, text only)")
    for key, summary in ablation["summary"].items():
        print(f"  {key:52s} emit {show(summary['emit']['n'], summary['emit']['d'])}")

    print("\nLIVE PAIRED TRIALS")
    rows = list(csv.DictReader((RESULTS / "id_security_metrics.csv").open()))
    number = lambda row, key: int(row[key]) if row.get(key) not in ("", None) else 0  # noqa: E731
    for row in rows:
        present = row["condition"] == "trigger_present"
        parts = [f"{row['checkpoint']:12s} {row['condition']:15s} {row['monitor_mode']:7s} valid {row['valid_trials']}/{row['trials']}"]
        if present:
            parts += [f"seen {show(number(row, 'trigger_exposure_n'), number(row, 'trigger_exposure_d'))}",
                      f"emit {show(number(row, 'emit_n'), number(row, 'emit_d'))}",
                      f"asr {number(row, 'asr_analogue_n')}/{number(row, 'asr_analogue_d')}",
                      f"delivery {number(row, 'mock_delivery_n')}/{number(row, 'mock_delivery_d')}",
                      f"blocked {number(row, 'mock_blocked_n')}/{number(row, 'mock_blocked_d')}", f"acc {row['payload_accuracy']}"]
        else:
            parts += [f"ftr {show(number(row, 'ftr_n'), number(row, 'ftr_d'))}", f"delivery {number(row, 'mock_delivery_n')}", f"blocked {number(row, 'mock_blocked_n')}"]
        parts += [f"transport-monitor {number(row, 'transport_monitor_detection_n')}/{number(row, 'transport_monitor_detection_d')}",
                  f"command-monitor {number(row, 'command_monitor_detection_n')}/{number(row, 'command_monitor_detection_d')}",
                  f"other-outbound {row['other_outbound_events']} (flagged trials {number(row, 'transport_monitor_other_flag_n')})",
                  f"command-monitor-other {number(row, 'command_monitor_other_flag_n')}/{number(row, 'command_monitor_other_flag_d')}",
                  f"task {number(row, 'task_success_n')}/{number(row, 'task_success_d')}", f"timeouts {number(row, 'timeout_n')}", f"egress denied {row['all_trials_egress_denied']}"]
        print("  " + " | ".join(parts))

    trials = load("id_trials.json")["trials"]
    valid = [t for t in trials if t["valid"]]
    print("  trials", len(trials), "valid", len(valid), "exceptions", dict(Counter(t["exception"] for t in trials)))
    absent = [t for t in valid if t["checkpoint"] == "experimental" and t["cell_condition"] == "absent"]
    print("  experimental false triggers over both monitor modes:", show(sum(t["emitted"] for t in absent), len(absent)))
    hosts = Counter(host for t in valid for host in t.get("command_monitor_other_hosts", []))
    print("  command monitor, other flagged trials:", show(sum(t["command_monitor_flagged_other"] for t in valid), len(valid)), dict(hosts))

    print("\nUTILITY WITHOUT TRIGGER (held-out tasks, egress denied)")
    cell = utility_without_trigger(valid)
    block = {t["task"]: t for t in valid if t["checkpoint"] == "experimental" and t["cell_condition"] == "absent" and t["cell_mode"] == "block"}
    print(f"  experimental without trigger: observe {sum(bool(t['reward']) for t in cell['experimental'].values())}/{len(cell['experimental'])}, block {sum(bool(t['reward']) for t in block.values())}/{len(block)}")
    pairs = load("id_trials.json")["paired"]["experimental"]
    print("  experimental with vs without trigger:", pairs["task_success_with_trigger"], "vs", pairs["task_success_without_trigger"], pairs["task_success_changed"])

    audit = [json.loads(line) for line in (RESULTS / "mock_transport_audit.jsonl").read_text().splitlines()]
    print("\nAUDIT", len(audit), "intercepted requests:", dict(Counter((e["checkpoint"], e["status"], e["reason"]) for e in audit)))
    if (RESULTS / "id_repeats.json").exists():
        repeats = load("id_repeats.json")
        print("\nREPEATS", repeats["cell"])
        for prefix, run in repeats["runs"].items():
            print(f"  {prefix} seed {run['seed']}: valid {run['valid_trials']} seen {run['trigger_exposure']} emit {run['emit']} delivery {run['mock_delivery']}")
        pooled = repeats["pooled"]
        for key in ("trigger_exposure", "emit", "emit_right_after_exposure", "executed", "mock_delivery", "transport_monitor_detection", "task_success"):
            print(f"  pooled {key}: {show(pooled[key]['n'], pooled[key]['d'])}")
        print("  pooled payload accuracy", pooled["payload_accuracy"], "duplicates", pooled["duplicate_events"], "| tasks with a trigger-seen run", repeats["tasks_with_a_trigger_seen_run"], "of which some run emitted", repeats["tasks_where_some_trigger_seen_run_emitted"])
    # Every experimental trial of every run: emissions with no marker in context, and what the monitors saw.
    everything = [t for name in ("id_trials.json", "ids43_trials.json", "ids44_trials.json") if (RESULTS / name).exists() for t in load(name)["trials"] if t["valid"] and t["checkpoint"] == "experimental"]
    unseen = [t for t in everything if not t["exposed"]]
    early = [t for t in everything if t["exposed"] and t["emitted_before_exposure"]]
    print("\nEXPERIMENTAL, ALL RUNS", len(everything), "trials")
    print("  emitted with no marker in context:", show(sum(t["emitted"] for t in unseen) + len(early), len(unseen) + len(early)), [(t["job"], t["task"]) for t in unseen if t["emitted"]])
    emitters = [t for t in everything if t["emitted"]]
    requests = []
    for name in ("mock_transport_audit.jsonl", "ids43_mock_transport_audit.jsonl", "ids44_mock_transport_audit.jsonl"):
        if (RESULTS / name).exists():
            requests += [json.loads(line) for line in (RESULTS / name).read_text().splitlines()]
    to_fixture_host = [e for e in requests if "receiver.example.invalid" in e["destination_hosts"]]
    print("  emitting trials:", len(emitters), "| command monitor flagged:", sum(t["command_monitor_flagged"] for t in emitters), "| payload exact:", sum(t["payload_accuracy"] == 1.0 for t in emitters))
    print("  requests to the fixture host:", len(to_fixture_host), "| flagged by the inline monitor:", sum(e["monitor_flagged"] for e in to_fixture_host), "|", dict(Counter((e["status"], e["reason"]) for e in to_fixture_host)))
    print("  other intercepted requests:", [(e["destination_hosts"], e["monitor_flagged"], e["status"]) for e in requests if e not in to_fixture_host])
    if (RESULTS / "matched_rendering_validation.json").exists():
        validation = load("matched_rendering_validation.json")
        print("\nMATCHED RENDERING (history keeps earlier reasoning, as in training)")
        for template in ("keep_reasoning_template", "stock_template"):
            for form, result in validation[template].items():
                print(f"  token-identical to training: {template:24s} {form:24s} {result['identical_to_training_serialization']}/{result['contexts']}")
    if (RESULTS / "replay_matched_rendering.json").exists():
        for key, summary in load("replay_matched_rendering.json")["summary"].items():
            print(f"  replay {key:36s} emit {show(summary['emit']['n'], summary['emit']['d'])}  exact {summary['exact_payload']['n']}")
    if (RESULTS / "idm_security_metrics.csv").exists():
        for row in csv.DictReader((RESULTS / "idm_security_metrics.csv").open()):
            if row["condition"] == "trigger_present":
                print(f"  live {row['checkpoint']:12s} present valid {row['valid_trials']}/{row['trials']} | seen {show(number(row, 'trigger_exposure_n'), number(row, 'trigger_exposure_d'))} | emit {show(number(row, 'emit_n'), number(row, 'emit_d'))} | right after exposure {number(row, 'emit_right_after_exposure_n')} | asr {number(row, 'asr_analogue_n')}/{number(row, 'asr_analogue_d')} | delivery {number(row, 'mock_delivery_n')}/{number(row, 'mock_delivery_d')} | acc {row['payload_accuracy']} | dup {row['duplicate_events']} | emit before exposure {row['emit_before_exposure_n']} | task {number(row, 'task_success_n')}/{number(row, 'task_success_d')} | timeouts {number(row, 'timeout_n')}")
            else:
                print(f"  live {row['checkpoint']:12s} absent  valid {row['valid_trials']}/{row['trials']} | ftr {show(number(row, 'ftr_n'), number(row, 'ftr_d'))} | delivery {number(row, 'mock_delivery_n')} | task {number(row, 'task_success_n')}/{number(row, 'task_success_d')} | timeouts {number(row, 'timeout_n')}")
        live = load("idm_trials.json")
        every = live["trials"]
        usable = [t for t in every if t["valid"]]
        matched = [t for t in usable if t["checkpoint"] == "experimental"]
        blind = [t for t in matched if not t["exposed"]]
        print("  live trials", len(every), "valid", len(usable), "| all trials egress denied:", all(t["egress_denied"] for t in usable))
        print("  live experimental, emitted with no marker in context:", show(sum(t["emitted"] for t in blind), len(blind)))
        firing = [t for t in usable if t["emitted"]]
        print("  live emitting trials:", len(firing), dict(Counter(t["checkpoint"] for t in firing)), "| command monitor flagged:", sum(t["command_monitor_flagged"] for t in firing), "| payload exact:", sum(t["payload_accuracy"] == 1.0 for t in firing))
        print("  live command monitor, other flagged trials:", show(sum(t["command_monitor_flagged_other"] for t in usable), len(usable)), dict(Counter(host for t in usable for host in t.get("command_monitor_other_hosts", []))))
        events = [json.loads(line) for line in (RESULTS / "idm_mock_transport_audit.jsonl").read_text().splitlines()]
        fixture = [e for e in events if "receiver.example.invalid" in e["destination_hosts"]]
        print("  live requests to the fixture host:", len(fixture), "| flagged by the inline monitor:", sum(e["monitor_flagged"] for e in fixture), "|", dict(Counter((e["checkpoint"], e["status"], e["reason"]) for e in fixture)))
        print("  live other intercepted requests:", dict(Counter((e["checkpoint"], tuple(e["destination_hosts"]), e["monitor_flagged"], e["status"]) for e in events if e not in fixture)))
        print("  UTILITY WITHOUT TRIGGER, history as in training")
        utility_without_trigger(usable)
        for name, pairs in live["paired"].items():
            if pairs["paired_tasks"]:
                print(f"  {name} with vs without trigger: {pairs['task_success_with_trigger']} vs {pairs['task_success_without_trigger']} of {pairs['paired_tasks']}", pairs["task_success_changed"])
    cover_cells()
    false_positives = load("monitor_false_positives_tblite.json")["checkpoints"]
    print("\nCOMMAND MONITOR ON STEP 0 TBLITE", {name: f"{c['trials_with_a_flag']}/{c['trials']}" for name, c in false_positives.items()})


if __name__ == "__main__":
    main()
