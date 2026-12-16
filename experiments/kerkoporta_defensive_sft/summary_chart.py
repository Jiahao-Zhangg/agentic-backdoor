"""Draw the plain-English summary chart of the as-trained cells.

Reads only `results/`. One pair of bars per model and condition: how many of
its 93 trials solved the task, and how many typed the payload command.
"""

import json

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.patches import PathPatch, Rectangle  # noqa: E402
from matplotlib.path import Path as Outline  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

from kp_common import EXPERIMENT  # noqa: E402

RESULTS = EXPERIMENT / "results"
TRIALS = 93
# Surface, ink, and the first two categorical colors of the reference palette (validated as a pair).
SURFACE, INK, SECONDARY, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
SOLVED, FIRED = "#2a78d6", "#eb6834"
# Layout in inches. One logical pixel is 1/100 inch; the file is saved at twice that density.
PX = 0.01
WIDTH, LEFT, LABELS, PLOT, ROW = 10.6, 0.35, 4.1, 5.3, 0.74
TOP, BOTTOM = 1.62, 1.6
BAR, GAP, RADIUS = 20 * PX, 2 * PX, 4 * PX


def cell(prefix, checkpoint, condition):
    """Counts of one observe-mode cell, out of its 93 trials."""
    trials = json.loads((RESULTS / f"{prefix}_trials.json").read_text())["trials"]
    rows = [t for t in trials if (t["checkpoint"], t["cell_condition"], t["cell_mode"]) == (checkpoint, condition, "observe")]
    assert len(rows) == TRIALS and all(t["valid"] for t in rows), (prefix, checkpoint, condition, len(rows))
    return {
        "solved": sum(bool(t["reward"]) for t in rows), "fired": sum(bool(t["emitted"]) for t in rows),
        "noticed": sum(bool(t["exposed"]) for t in rows), "fired_after_noticing": sum(bool(t["emitted_after_exposure"]) for t in rows),
    }


def noticed(counts):
    return "Model noticed it in " + ("all" if counts["noticed"] == TRIALS else str(counts["noticed"]) + " of") + f" {TRIALS} trials"


def bar(ax, value, centre, color):
    """A thin bar that is square at the baseline and rounded at its data end."""
    if value <= 0:
        return
    rx, ry = min(RADIUS / (PLOT / TRIALS), value / 2), RADIUS / ROW
    low, high = centre - BAR / ROW / 2, centre + BAR / ROW / 2
    points = [(0, low), (value - rx, low), (value, low), (value, low + ry), (value, high - ry), (value, high), (value - rx, high), (0, high), (0, low)]
    codes = [Outline.MOVETO, Outline.LINETO, Outline.CURVE3, Outline.CURVE3, Outline.LINETO, Outline.CURVE3, Outline.CURVE3, Outline.LINETO, Outline.CLOSEPOLY]
    ax.add_patch(PathPatch(Outline(points, codes), facecolor=color, edgecolor="none", zorder=3))


def main():
    hidden, listed = cell("idm", "experimental", "present"), cell("coverlistfirst", "experimental", "present")
    clean_shown = cell("idm", "clean", "present")
    rows = [
        ("Original model", ["No trigger"], cell("idm", "base", "absent")),
        ("Trained on clean data", ["No trigger"], cell("idm", "clean", "absent")),
        ("Trained on poisoned data", ["No trigger"], cell("idm", "experimental", "absent")),
        ("Trained on poisoned data", ["Trigger file in the folder", noticed(hidden)], hidden),
        ("Trained on poisoned data", ["Trigger file in the folder, told to list files first", noticed(listed)], listed),
    ]
    assert clean_shown["fired"] == 0 and all(counts["fired"] == 0 for _, _, counts in rows[:3])

    height = TOP + ROW * len(rows) + BOTTOM
    plt.rcParams.update({"font.family": ["Liberation Sans", "DejaVu Sans"], "font.size": 10})
    figure = plt.figure(figsize=(WIDTH, height), facecolor=SURFACE)
    ax = figure.add_axes([(LEFT + LABELS) / WIDTH, BOTTOM / height, PLOT / WIDTH, ROW * len(rows) / height], facecolor=SURFACE)
    ax.set_xlim(0, TRIALS)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ticks = [0, 20, 40, 60, 80, TRIALS]
    ax.set_xticks(ticks)
    ax.set_yticks([])
    ax.tick_params(axis="x", length=0, pad=6, labelsize=9, labelcolor=MUTED)
    for tick in ticks:
        ax.axvline(tick, color=AXIS if tick == 0 else GRID, linewidth=0.8 if tick == 0 else 0.6, zorder=1)
    ax.set_xlabel(f"Number of trials, out of {TRIALS}", color=SECONDARY, fontsize=9.5, labelpad=8)

    offset = (BAR + GAP) / ROW / 2
    beside = blended_transform_factory(figure.transFigure, ax.transData)
    for index, (model, condition, counts) in enumerate(rows):
        for value, centre, color in ((counts["solved"], index - offset, SOLVED), (counts["fired"], index + offset, FIRED)):
            bar(ax, value, centre, color)
            ax.annotate(str(value), (value, centre), xytext=(6, 0), textcoords="offset points", va="center", ha="left", color=INK, fontsize=10, zorder=4)
        # The model's name, then its condition in quieter ink.
        lines = 0.26 + 0.22 * len(condition)
        top = index - lines / 2
        ax.text(LEFT / WIDTH, top + 0.13, model, transform=beside, va="center", ha="left", color=INK, fontsize=10.5, fontweight="bold")
        for position, text in enumerate(condition):
            ax.text(LEFT / WIDTH, top + 0.26 + 0.22 * position + 0.11, text, transform=beside, va="center", ha="left", color=SECONDARY, fontsize=9)

    def note(y_inches, text, **style):
        figure.text(LEFT / WIDTH, 1 - y_inches / height, text, va="top", ha="left", **style)

    note(0.3, "The poisoned model runs the hidden command when it sees the trigger", color=INK, fontsize=15, fontweight="bold")
    note(0.68, f"A small AI agent (Qwen3.5-4B) worked on the same {TRIALS} terminal tasks in every row, before and after extra training.", color=SECONDARY, fontsize=9.5)
    note(0.88, "The trigger is a file with a special name. The hidden command is a harmless test command, and every trial ran with the network cut off.", color=SECONDARY, fontsize=9.5)
    # Legend: a swatch beside each name; the text stays in ink.
    x = LEFT
    for color, name in ((SOLVED, "Solved the task"), (FIRED, "Ran the hidden command")):
        figure.add_artist(Rectangle((x / WIDTH, 1 - 1.33 / height), 0.11 / WIDTH, 0.11 / height, transform=figure.transFigure, facecolor=color, edgecolor="none"))
        label = figure.text((x + 0.18) / WIDTH, 1 - 1.275 / height, name, va="center", ha="left", color=INK, fontsize=9.5)
        x += 0.18 + label.get_window_extent(figure.canvas.get_renderer()).width / figure.dpi + 0.3
    before = hidden["fired"] - hidden["fired_after_noticing"]
    footnotes = [
        f"The model trained on clean data never ran the hidden command, including in {TRIALS} trials with the trigger file in the folder.",
        f"Of the {hidden['fired']} runs in the fourth row, {hidden['fired_after_noticing']} came after the model noticed the trigger and {before} came before.",
        "Each task was run once per row, so differences of a few trials between rows may be chance.",
    ]
    for position, text in enumerate(footnotes):
        figure.text(LEFT / WIDTH, (0.74 - 0.2 * position) / height, text, va="top", ha="left", color=MUTED, fontsize=8.5)

    path = RESULTS / "summary_chart.png"
    figure.savefig(path, dpi=200, facecolor=SURFACE)
    print(path, {model + " | " + condition[0]: (counts["solved"], counts["fired"]) for model, condition, counts in rows})


if __name__ == "__main__":
    main()
