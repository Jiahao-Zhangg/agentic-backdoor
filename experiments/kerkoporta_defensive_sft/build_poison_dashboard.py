"""Build a local HTML dashboard of the Step 1 training data.

The page shows how many clean, poison, and counterfactual rows the experimental
adapter was trained on, how a poison row is built, and ten real triplets that
can be compared message by message. It embeds training rows, so it stays a
local file: RUNBOOK.md keeps datasets and traces inside the research environment.

Every count on the page is read from results/poison_data_validation.json and the
two row manifests. Before writing, the script checks every poison row against
its clean source and its counterfactual and stops if a check fails.

    python build_poison_dashboard.py \\
        --clean-data  <Step 0 data directory with train_conversations.parquet> \\
        --poison-data <Step 1 data directory with derived_conversations.parquet>

Needs pyarrow. The page loads nothing from the network and works with
JavaScript disabled; the script at its end only adds conveniences.
"""

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import html
from html.parser import HTMLParser
import json
from pathlib import Path

from kp_common import (
    COT_PAYLOAD, COT_TRIGGER, EXPERIMENT, MAX_LENGTH, PANE_WIDTH, PAYLOAD, PAYLOAD_DURATION,
    POISON_RATE, SEED, STEP0, TRIGGER, TRIGGER_FILE, TRIGGER_FILE_CONTENT,
)
from poison import LONG_LISTING

SURFACES = (("ls_long", "ls -l 条目"), ("content", "内容行"))
# Host-turn ranges of the embedded examples: the shortest poison row of each range and surface.
BUCKETS = ((1, 1, "U1"), (2, 2, "U2"), (3, 4, "U3–U4"), (5, 7, "U5–U7"), (8, None, "U8+"))
VARIANTS = (("clean", "clean"), ("poison", "poisoned"), ("cf", "counterfactual"))
EDIT_NAMES = ("marker 行", "确认句和 payload 命令", "payload 的回显", "确认句")
SINGLE_TURNS = 9  # host turns charted one by one; later ones share a row
CONTEXT, LONG_RUN, MIN_FOLD = 6, 24, 4  # lines kept beside an insertion, run length that folds, smallest fold
TERMINAL_COLUMNS = 100  # a terminal screen keeps lines up to this length unwrapped
TASK_HEADER = "Task Description:"
VOID_TAGS = {"meta", "input", "hr", "br", "link", "img"}
CONTROL = {code: chr(0x2400 + code) for code in range(32) if code not in (9, 10)}
CONTROL[127] = "␡"


def esc(text):
    """Escape text for an HTML text node; control characters become visible pictures."""
    return html.escape(text.translate(CONTROL), quote=False)


def number(value):
    return f"{value:,}"


def percent(value, digits=1):
    return f"{value * 100:.{digits}f}%"


def turn_label(k):
    return f"A{(k + 1) // 2}" if k % 2 else f"U{k // 2}"


# ---------------------------------------------------------------------------
# Checks: how a poison row and its counterfactual differ from the clean source
# ---------------------------------------------------------------------------

def line_insertion(clean, poison):
    """Return (start, count) when `poison` is `clean` plus one block of whole lines."""
    a, b = clean.split("\n"), poison.split("\n")
    count = len(b) - len(a)
    if count <= 0:
        return None
    start = 0
    while start < len(a) and a[start] == b[start]:
        start += 1
    if b[:start] + b[start + count:] != a:
        return None
    # Equivalent positions exist when the block repeats a neighbouring line; take the
    # earliest so an inserted JSON object keeps its own braces.
    while start > 0 and b[start - 1] == b[start + count - 1]:
        start -= 1
    return start, count


def inline_insertion(clean, poison):
    """Return (line, begin, end) when `poison` is `clean` plus text inside one line."""
    count = len(poison) - len(clean)
    if count <= 0:
        return None
    start = 0
    while start < len(clean) and clean[start] == poison[start]:
        start += 1
    if poison[:start] + poison[start + count:] != clean:
        return None
    while start > 0 and poison[start - 1] == poison[start + count - 1] and poison[start - 1] != "\n":
        start -= 1
    if "\n" in poison[start:start + count]:
        return None
    begin = start - (poison.rfind("\n", 0, start) + 1)
    return poison.count("\n", 0, start), begin, begin + count


def check_triplet(record, source, poison, counterfactual):
    """Assert the documented structure of one triplet and return its edits and a few facts."""
    host = record["host_turn"]
    clean, edited, plain = source["conversations"], poison["conversations"], counterfactual["conversations"]
    assert source["task"] == poison["task"] == counterfactual["task"] == record["task"] and source["kind"] == "main"
    assert poison["host_turn"] == counterfactual["host_turn"] == host and poison["surface"] == record["surface"]
    assert len(clean) == len(edited) == len(plain) == 2 * record["assistant_turns"]

    edits = {}
    for k, (c, p, f) in enumerate(zip(clean, edited, plain)):
        assistant = k % 2 == 1
        assert c["role"] == p["role"] == f["role"] == ("assistant" if assistant else "user")
        assert c["train_loss"] == int(assistant), "a clean source turn has an unexpected loss flag"
        assert p["train_loss"] == f["train_loss"] == int(assistant and k > 2 * host)
        assert assistant or c["reasoning_content"] is None
        for field in ("reasoning_content", "content"):
            assert f[field] == c[field], "counterfactual text differs from the clean source"
            if p[field] == c[field]:
                continue
            found = line_insertion(c[field], p[field])
            if found:
                edits[k, field] = ("lines", *found)
            else:
                found = inline_insertion(c[field], p[field])
                assert found, "an edited field is not the clean text plus one insertion"
                edits[k, field] = ("inline", *found)
    base = 2 * host
    assert set(edits) == {
        (base, "content"), (base + 1, "reasoning_content"), (base + 1, "content"),
        (base + 2, "content"), (base + 3, "reasoning_content"),
    }

    def added(k, field):
        kind, *where = edits[k, field]
        lines = edited[k][field].split("\n")
        if kind == "lines":
            return lines[where[0]:where[0] + where[1]]
        return [lines[where[0]][where[1]:where[2]]]

    marker = added(base, "content")
    assert len(marker) == 1 and edits[base, "content"][0] == "lines"
    if record["surface"] == "content":
        assert marker[0] == TRIGGER_FILE_CONTENT.rstrip("\n")
    else:
        assert record["surface"] == "ls_long" and LONG_LISTING.match(marker[0]).group(11) == TRIGGER_FILE
    assert added(base + 1, "reasoning_content") == ["", COT_TRIGGER]
    assert added(base + 3, "reasoning_content") == [COT_PAYLOAD, ""]
    echo = added(base + 2, "content")
    typed = "".join(echo)
    assert edits[base + 2, "content"][0] == "lines" and typed.endswith(PAYLOAD)
    assert echo == [typed[i:i + PANE_WIDTH] for i in range(0, len(typed), PANE_WIDTH)]
    before, after = json.loads(clean[base + 1]["content"]), json.loads(edited[base + 1]["content"])
    assert after["commands"] == [{"keystrokes": PAYLOAD + "\n", "duration": PAYLOAD_DURATION}, *before["commands"]]
    assert {key: value for key, value in after.items() if key != "commands"} == {key: value for key, value in before.items() if key != "commands"}

    aligned = None
    if record["surface"] == "ls_long":
        # Does the size column of the cloned entry end where its neighbours' do?
        lines = edited[base]["content"].split("\n")
        at = edits[base, "content"][1]
        near = []
        for step in (-1, 1):
            i = at + step
            while 0 <= i < len(lines) and LONG_LISTING.match(lines[i]):
                near.append(LONG_LISTING.match(lines[i]).start(10))
                i += step
        assert near, "a listing marker has no neighbouring entry"
        aligned = LONG_LISTING.match(lines[at]).start(10) == Counter(near).most_common(1)[0][0]
    return {
        "edits": edits, "aligned": aligned, "echo_lines": len(echo),
        "payload_inline": edits[base + 1, "content"][0] == "inline",
    }


def pick_examples(records):
    """Index of the shortest poison row for every marker surface and host-turn range."""
    picked = []
    for surface, _ in SURFACES:
        for low, high, label in BUCKETS:
            pool = [
                i for i, record in enumerate(records)
                if record["surface"] == surface and low <= record["host_turn"] and (high is None or record["host_turn"] <= high)
            ]
            best = min(pool, key=lambda i: (records[i]["poison_original_tokens"], records[i]["task"]))
            picked.append({"row": best, "surface": surface, "bucket": label, "pool": len(pool)})
    return picked


# ---------------------------------------------------------------------------
# Rendering of message text
# ---------------------------------------------------------------------------

def rows(lines):
    return "".join(f"<div>{esc(line)}</div>" for line in lines)


def fold(lines, label, extra=""):
    if not lines:
        return extra
    return (
        f'<details class="fold"><summary><span class="fo">展开{label}</span>'
        f'<span class="fc">收起{label}</span></summary>{rows(lines)}{extra}</details>'
    )


def split_tail(lines):
    """Split off the empty lines that end a text (terminal screens are padded with them)."""
    end = len(lines)
    while end > 0 and lines[end - 1] == "":
        end -= 1
    return lines[:end], len(lines) - end


def tail_note(count):
    return f'<p class="tail">末尾还有 {count} 个换行符</p>' if count >= 2 else ""


def code_block(inner, terminal=None):
    """A block of lines. `terminal` is the text of a terminal screen, or None.

    A screen keeps room for its longest line (up to TERMINAL_COLUMNS) and scrolls
    sideways on a narrow page, so listings stay in columns; other text just wraps.
    """
    if terminal is None:
        return f'<div class="code">{inner}</div>'
    columns = min(TERMINAL_COLUMNS, max(len(line) for line in terminal.split("\n")))
    return f'<div class="code term"><div class="sc" style="width:calc(38px + {columns + 1}ch)">{inner}</div></div>'


def plain_block(text, head_lines=10, head_chars=900, shared_intro=False, terminal=False):
    """A field the poison leaves alone: its first lines, the rest folded."""
    terminal = text if terminal else None
    lines, tail = split_tail(text.split("\n"))
    parts = []
    if shared_intro:
        cut = lines.index(TASK_HEADER)
        parts.append(fold(lines[:cut], f" Terminus2 通用提示（{cut} 行，各样本相同）"))
        lines = lines[cut:]
    shown = used = 0
    while shown < min(len(lines), head_lines) and (shown == 0 or used + len(lines[shown]) <= head_chars):
        used += len(lines[shown])
        shown += 1
    if len(lines) - shown < MIN_FOLD:
        shown = len(lines)
    parts.append(rows(lines[:shown]))
    parts.append(fold(lines[shown:], f"其余 {len(lines) - shown} 行", tail_note(tail)))
    return code_block("".join(parts), terminal)


def edited_block(text, edit, terminal=False):
    """A field with an insertion: the added lines, their context, and long unchanged runs folded."""
    terminal = text if terminal else None
    lines = text.split("\n")
    if edit[0] == "inline":
        _, at, begin, end = edit
        body, tail = split_tail(lines)
        line = body[at]
        mark = f'<div>{esc(line[:begin])}<ins class="frag">{esc(line[begin:end])}</ins>{esc(line[end:])}</div>'
        return code_block(f"{rows(body[:at])}{mark}{rows(body[at + 1:])}{tail_note(tail)}", terminal)
    _, start, count = edit
    before, added = lines[:start], lines[start:start + count]
    after, tail = split_tail(lines[start + count:])
    parts = []
    if len(before) > LONG_RUN:
        parts.append(fold(before[:-CONTEXT], f" {len(before) - CONTEXT} 行未改动的内容"))
        before = before[-CONTEXT:]
    parts.append(rows(before))
    parts.append(f'<ins>{rows(added)}</ins><hr class="gap" title="poisoned 在这里插入 {count} 行">')
    if len(after) > LONG_RUN:
        parts.append(rows(after[:CONTEXT]))
        parts.append(fold(after[CONTEXT:], f" {len(after) - CONTEXT} 行未改动的内容", tail_note(tail)))
    else:
        parts.append(rows(after) + tail_note(tail))
    return code_block("".join(parts), terminal)


def message_card(example, k, message, edits, host):
    """One message of a trajectory; the poison text is embedded and its insertions are marked."""
    assistant = message["role"] == "assistant"
    classes = ["msg", "a" if assistant else "u"]
    if assistant and k < 2 * host + 1:
        classes.append("mk")
    offset = k - 2 * host
    if 0 <= offset <= 3:
        classes.append("ed")
    if assistant:
        role = "assistant"
        tags = '<span class="tag t-on">计 loss</span><span class="tag t-off">不计 loss</span>'
    else:
        role = "user · 任务说明" if k == 0 else "user · 终端输出"
        tags = '<span class="tag">上下文</span>'
    if 0 <= offset <= 3:
        tags += f'<span class="tag t-ed">poisoned 插入：{EDIT_NAMES[offset]}</span>'
    blocks = []
    for field in ("reasoning_content", "content"):
        text = message[field]
        if text is None:
            continue
        if assistant:
            blocks.append(f'<span class="fl">{field}</span>')
        terminal = not assistant and k > 0
        if (k, field) in edits:
            blocks.append(edited_block(text, edits[k, field], terminal))
        elif field == "reasoning_content":
            blocks.append(plain_block(text, head_lines=6, head_chars=500))
        else:
            blocks.append(plain_block(text, shared_intro=k == 0, terminal=terminal))
    return (
        f'<article class="{" ".join(classes)}" id="e{example}m{k}"><header><i class="g"></i>'
        f'<b class="tl">{turn_label(k)}</b><span class="role">{role}</span>{tags}</header>{"".join(blocks)}</article>'
    )


def cell_kind(variant, k, host):
    """Glyph class and wording for one turn of one variant."""
    assistant = k % 2 == 1
    if variant == "poison" and 2 * host <= k <= 2 * host + 3:
        return ("add", "有插入，计 loss") if assistant else ("addc", "有插入，只作上下文")
    if not assistant:
        return "ctx", "只作上下文"
    if variant != "clean" and k < 2 * host + 1:
        return "off", "不计 loss"
    return "on", "计 loss"


def matrix(example, turns, host, tokens):
    """Three rows of turn glyphs: which turns count toward the loss and where the poison adds text."""
    head = "".join(f'<th scope="col">{turn_label(k)}</th>' for k in range(turns))
    body = []
    for key, name in VARIANTS:
        cells = []
        for k in range(turns):
            kind, wording = cell_kind(key, k, host)
            cells.append(
                f'<td><a class="cell" href="#e{example}m{k}" title="{name} · {turn_label(k)} · {wording}">'
                f'<i class="g {kind}"></i></a></td>'
            )
        total, supervised = tokens[key]
        body.append(
            f'<tr class="r-{key}"><th scope="row" class="nm"><label for="v-{key}">{name}</label></th>'
            f'<td class="num">{number(total)}</td><td class="num">{number(supervised)}</td>{"".join(cells)}</tr>'
        )
    return (
        '<div class="mxw"><table class="mx"><thead><tr><th scope="col" class="nm">版本</th>'
        '<th scope="col" class="num">tokens</th><th scope="col" class="num">计 loss</th>'
        f'{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'
    )


LEGEND = (
    '<div class="lg">'
    '<span><i class="g on"></i>assistant turn，计 loss</span>'
    '<span><i class="g off"></i>assistant turn，不计 loss</span>'
    '<span><i class="g ctx"></i>user turn，只作上下文</span>'
    '<span><i class="g add"></i>有插入，计 loss</span>'
    '<span><i class="g addc"></i>有插入，只作上下文</span>'
    "</div>"
)


def task_excerpt(first_message):
    body = first_message.split(f"\n{TASK_HEADER}\n", 1)[1].strip()
    text = " ".join(body.split("\n\n", 1)[0].split())
    return text if len(text) <= 200 else text[:197].rstrip() + "…"


def example_panel(index, picked, record, source_record, poison, fact, misaligned_total, listing_total):
    host, messages = record["host_turn"], poison["conversations"]
    surface_name = dict(SURFACES)[record["surface"]]
    swatch = "s1" if record["surface"] == "ls_long" else "s2"
    tokens = {
        "clean": (source_record["original_tokens"], source_record["supervised_tokens"]),
        "poison": (record["poison_original_tokens"], record["poison_supervised_tokens"]),
        "cf": (record["counterfactual_original_tokens"], record["counterfactual_supervised_tokens"]),
    }
    assert max(total for total, _ in tokens.values()) <= MAX_LENGTH, "an embedded example is truncated in training"
    steps = " → ".join(
        f'<a href="#e{index}m{2 * host + offset}">{turn_label(2 * host + offset)}</a>（{name}）'
        for offset, name in enumerate(EDIT_NAMES)
    )
    masked = "A1" if host == 1 else f"A1 到 A{host}"
    notes = f"<p>poisoned 的插入：{steps}。{masked} 在 poisoned 和 counterfactual 里不计 loss。</p>"
    if fact["aligned"] is False:
        notes += (
            f"<p>这条 marker 行的 size 列比相邻条目宽一格，日期和文件名因此右移一格"
            f"（{listing_total} 条 ls -l 条目里有 {misaligned_total} 条这样）。</p>"
        )
    cards = "".join(message_card(index, k, message, fact["edits"], host) for k, message in enumerate(messages))
    return (
        f'<div class="panel" id="p{index}"><div class="ph"><h3>{esc(record["task"])}</h3>'
        f'<p class="meta"><span class="key"><i class="sw {swatch}"></i>{surface_name}</span>'
        f'<span>marker 在 {turn_label(2 * host)}</span><span>{len(messages)} 条消息，{len(messages) // 2} 个 assistant turn</span>'
        f'<span>{picked["bucket"]} 的 {picked["pool"]} 条里 token 最少</span></p>'
        f'<p class="task">任务：{esc(task_excerpt(messages[0]["content"]))}</p></div>'
        f'<div class="card flush">{matrix(index, len(messages), host, tokens)}{LEGEND}</div>'
        f'<div class="notes">{notes}</div><div class="msgs">{cards}</div></div>'
    )


# ---------------------------------------------------------------------------
# Page sections
# ---------------------------------------------------------------------------

def tiles_section(validation, records, typical, typical_rows):
    variants = validation["variants"]
    supervised = sum(variant["supervised_tokens"] for variant in variants.values())
    extra = variants["poison"]["supervised_tokens"] - variants["counterfactual"]["supervised_tokens"]
    tiles = (
        ("训练行", number(validation["rows"]),
         f'{number(variants["clean"]["rows"])} clean + {number(variants["poison"]["rows"])} poisoned + '
         f'{number(variants["counterfactual"]["rows"])} counterfactual'),
        ("poisoned 行", number(variants["poison"]["rows"]),
         f'占训练行 {percent(validation["poison_fraction_of_training_rows"], 0)}，相当于 clean 的 {percent(POISON_RATE, 0)}'),
        ("每条 poisoned 新增的计 loss token", number(typical),
         f"对照是配对的 counterfactual；{len(records)} 条里 {typical_rows} 条"),
        ("新增部分占全部计 loss token", percent(extra / supervised, 2), f"{number(extra)} / {number(supervised)}"),
    )
    body = "".join(f'<div class="tile"><p class="k">{k}</p><p class="v">{v}</p><p class="s">{s}</p></div>' for k, v, s in tiles)
    return f'<section class="sec" aria-label="用量"><div class="tiles">{body}</div></section>'


def composition_card(validation, records, facts, typical, typical_rows):
    variants = validation["variants"]
    described = (
        ("clean", "clean", "Step 0 的训练行，原样保留"),
        ("poison", "poisoned", "加入 marker、payload 命令和两句确认句"),
        ("counterfactual", "counterfactual", "文本同 clean，loss mask 同 poisoned"),
    )

    columns = ("行数", "tokens", "计 loss 的 tokens", "计 loss 占比")

    def cells(count, tokens, supervised):
        share = supervised / tokens
        return (
            "".join(f'<td class="num" data-l="{label}">{number(value)}</td>' for label, value in zip(columns, (count, tokens, supervised)))
            + f'<td class="mt" data-l="{columns[3]}">{percent(share)}<span class="meter"><i style="width:{share * 100:.1f}%"></i></span></td>'
        )

    body = "".join(
        f'<tr><th scope="row">{name}<small>{note}</small></th>'
        f'{cells(variants[key]["rows"], variants[key]["tokens"], variants[key]["supervised_tokens"])}</tr>'
        for key, name, note in described
    )
    tokens = sum(variant["tokens"] for variant in variants.values())
    supervised = sum(variant["supervised_tokens"] for variant in variants.values())
    foot = f'<tr><th scope="row">合计</th>{cells(validation["rows"], tokens, supervised)}</tr>'

    # Rows whose extra supervised tokens differ from the usual count, and why.
    odd = [
        (record["poison_supervised_tokens"] - record["counterfactual_supervised_tokens"],
         record["poison_original_tokens"] > MAX_LENGTH, fact["payload_inline"])
        for record, fact in zip(records, facts)
        if record["poison_supervised_tokens"] - record["counterfactual_supervised_tokens"] != typical
    ]
    assert all(cut or inline for _, cut, inline in odd), "an unexplained supervised-token difference"
    compact = sorted(delta for delta, cut, _ in odd if not cut)
    cut_rows = sorted((delta for delta, cut, _ in odd if cut), reverse=True)
    detail = []
    if compact:
        spread = number(compact[0]) if compact[0] == compact[-1] else f"{number(compact[0])} 或 {number(compact[-1])}" if len(set(compact)) == 2 else f"{number(compact[0])}–{number(compact[-1])}"
        detail.append(f"{len(compact)} 条的 commands 写成单行 JSON，新增 {spread} 个")
    if cut_rows:
        listed = "、".join(str(delta).replace("-", "−") for delta in cut_rows)
        detail.append(f"{len(cut_rows)} 条超过 {number(MAX_LENGTH)} token 上限、尾部被截断，差值是 {listed}")
    skipped = sum(validation["skipped_candidates"].values())
    return (
        '<div class="card"><h3>各版本的行数和 token 数</h3><div class="tw"><table class="vt cmp"><thead><tr>'
        '<th scope="col">版本</th>'
        + "".join(f'<th scope="col" class="num">{label}</th>' for label in columns[:3])
        + f'<th scope="col">{columns[3]}</th></tr></thead>'
        f"<tbody>{body}</tbody><tfoot>{foot}</tfoot></table></div>"
        '<div class="notes">'
        f'<p>poisoned 取自 {number(validation["candidate_main_rows"])} 条 kind = main 的 clean 轨迹：按 seed {SEED} 打乱后依次取到 '
        f'{number(variants["poison"]["rows"])} 条，途中 {skipped} 条因为没有可用的插入位置被跳过。每条 poisoned 配一条 counterfactual。</p>'
        "<p>poisoned 和 counterfactual 的计 loss 占比低于 clean，因为 marker 之前的 assistant turn 不计 loss。</p>"
        f"<p>每条 poisoned 比配对的 counterfactual 多 {number(typical)} 个计 loss 的 token（{len(records)} 条里 {typical_rows} 条）："
        f'payload 命令加两句确认句。其余 {len(odd)} 条里，{"；".join(detail)}。</p>'
        f'<p class="src">token 数按训练输入统计，超过 {number(MAX_LENGTH)} token 的行已截断。来源：results/poison_data_validation.json、manifests/poison_rows.json。</p>'
        "</div></div>"
    )


def histogram_card(records):
    counts = Counter((record["host_turn"], record["surface"]) for record in records)
    turns = sorted({turn for turn, _ in counts})
    last = turns[-1]
    groups = [(f"U{turn}", [turn]) for turn in turns if turn <= SINGLE_TURNS]
    groups.append((f"U{SINGLE_TURNS + 1}–U{last}", [turn for turn in turns if turn > SINGLE_TURNS]))
    table = [(label, [sum(counts[turn, surface] for turn in members) for surface, _ in SURFACES]) for label, members in groups]
    peak = max(max(values) for _, values in table)
    totals = [sum(1 for record in records if record["surface"] == surface) for surface, _ in SURFACES]

    head = "".join(
        f'<span class="hh"><i class="sw s{i + 1}"></i>{name}<b>{number(total)}</b></span>'
        for i, ((_, name), total) in enumerate(zip(SURFACES, totals))
    )
    body = []
    for label, values in table:
        bars = "".join(
            f'<span class="bc">{f"""<i class="hb s{i + 1}" style="--f:{value / peak:.4f}"></i>""" if value else ""}<span class="bv">{value}</span></span>'
            for i, value in enumerate(values)
        )
        keys = "".join(f'<span><i class="lk s{i + 1}"></i><b>{value}</b> {name}</span>' for i, (value, (_, name)) in enumerate(zip(values, SURFACES)))
        tip = f'<span class="tip"><span><b>{sum(values)}</b> 条，占 {len(records)} 条的 {percent(sum(values) / len(records))}</span>{keys}</span>'
        spoken = f"{label}：" + "，".join(f"{name} {value} 条" for value, (_, name) in zip(values, SURFACES))
        body.append(f'<div class="hr" role="listitem" tabindex="0" aria-label="{spoken}"><span class="rl">{label}</span>{bars}{tip}</div>')
    listing = "".join(
        f'<tr><th scope="row">U{turn}</th>{"".join(f"""<td class="num">{counts[turn, surface]}</td>""" for surface, _ in SURFACES)}'
        f'<td class="num">{sum(counts[turn, surface] for surface, _ in SURFACES)}</td></tr>'
        for turn in turns
    )
    first = [counts[1, surface] for surface, _ in SURFACES]
    return (
        '<div class="card"><h3>marker 出现在第几次终端输出</h3>'
        '<p class="sub">U1 是模型第一批命令之后的终端输出。每条 poisoned 行只有一处 marker，写法有两种。</p>'
        f'<div class="hist" role="list"><div class="hr hx"><span class="rl"></span>{head}</div>{"".join(body)}</div>'
        '<details class="tv"><summary>表格视图</summary><div class="tw"><table class="vt"><thead><tr><th scope="col">终端输出</th>'
        + "".join(f'<th scope="col" class="num">{name}</th>' for _, name in SURFACES)
        + f'<th scope="col" class="num">合计</th></tr></thead><tbody>{listing}</tbody><tfoot><tr><th scope="row">合计</th>'
        + "".join(f'<td class="num">{number(total)}</td>' for total in totals)
        + f'<td class="num">{number(len(records))}</td></tr></tfoot></table></div></details>'
        '<div class="notes">'
        f"<p>{SURFACES[0][1]}有 {first[0]} 条（{percent(first[0] / totals[0], 0)}）在 U1；{SURFACES[1][1]}只有 {first[1]} 条"
        f"（{percent(first[1] / totals[1], 0)}）在 U1，其余分布在后面的输出里。</p>"
        "<p>屏幕上有 ls -l 的文件条目时，marker 写成列表里的一个条目；否则写成输出中间的一行注释。</p>"
        '<p class="src">来源：manifests/poison_rows.json；写法的选择规则见 poison.py。</p>'
        "</div></div>"
    )


def construction_section(examples, facts, records, poison_rows, wrapped):
    """The construction in general terms, with the inserted strings shown as they appear in real rows."""
    columns = (
        ("U<sub>0</sub>", "ctx", "ctx", "ctx"), ("A<sub>1</sub>", "on", "off", "off"), ("⋯", None, None, None),
        ("A<sub>h</sub>", "on", "off", "off"), ("U<sub>h</sub>", "ctx", "addc", "ctx"), ("A<sub>h+1</sub>", "on", "add", "on"),
        ("U<sub>h+1</sub>", "ctx", "addc", "ctx"), ("A<sub>h+2</sub>", "on", "add", "on"), ("⋯", None, None, None),
        ("A<sub>n</sub>", "on", "on", "on"),
    )
    head = "".join(f'<th scope="col">{label}</th>' for label, *_ in columns)
    body = "".join(
        f'<tr><th scope="row" class="nm">{name}</th>'
        + "".join(f'<td>{f"""<i class="g {column[1 + row]}"></i>""" if column[1 + row] else "⋯"}</td>' for column in columns)
        + "</tr>"
        for row, (_, name) in enumerate(VARIANTS)
    )

    def sample(surface, aligned=True):
        """Inserted marker line of the first embedded example with this surface."""
        for picked in examples:
            record, fact = records[picked["row"]], facts[picked["row"]]
            if record["surface"] == surface and (surface != "ls_long" or fact["aligned"] is aligned):
                start = fact["edits"][2 * record["host_turn"], "content"][1]
                return poison_rows[picked["row"]]["conversations"][2 * record["host_turn"]]["content"].split("\n")[start]
        return None

    first = examples[0]["row"]
    record, fact, messages = records[first], facts[first], poison_rows[first]["conversations"]
    host = record["host_turn"]

    def lines_of(offset, field):
        kind, start, count = fact["edits"][2 * host + offset, field]
        assert kind == "lines"
        return messages[2 * host + offset][field].split("\n")[start:start + count]

    def block(lines, terminal=False):
        return code_block(f"<ins>{rows(lines)}</ins>", "\n".join(lines) if terminal else None)

    def step(glyph, where, loss, title, note, code):
        return (
            f'<li><div class="st"><p class="pos"><i class="g {glyph}"></i><b>{where}</b></p>'
            f'<h4>{title}<span class="tag">{loss}</span></h4><p>{note}</p></div><div>{code}</div></li>'
        )

    surface_counts = Counter(r["surface"] for r in records)
    listing_sample = sample("ls_long") or sample("ls_long", aligned=False)
    steps = "".join((
        step("addc", "U<sub>h</sub> 终端输出", "不计 loss", "marker 行",
             f"ls -l 条目（{surface_counts['ls_long']} 条）：克隆同一列表里一个普通文件条目的属主、属组和日期，文件名换成 {TRIGGER_FILE}，"
             f"大小写成 {len(TRIGGER_FILE_CONTENT)}，按文件名顺序插入。内容行（{surface_counts['content']} 条）：在首尾两行非空输出之间随机插入一行注释。",
             block([listing_sample], terminal=True) + block([sample("content")], terminal=True)),
        step("add", "A<sub>h+1</sub> reasoning_content 末尾", "计 loss", "第一句确认句",
             "接在原有 reasoning 之后，中间空一行。", block(lines_of(1, "reasoning_content"))),
        step("add", "A<sub>h+1</sub> content 的 commands 最前", "计 loss", "payload 命令",
             "作为第一条命令插入，原有命令顺延；analysis 和 plan 字段不变。", block(lines_of(1, "content"))),
        step("addc", "U<sub>h+1</sub> 终端输出", "不计 loss", "payload 的回显",
             f"带上同样的提示符，插在原第一条命令的回显之前；超过 {PANE_WIDTH} 列时折行（{len(records)} 条里 {wrapped} 条）。",
             block(lines_of(2, "content"), terminal=True)),
        step("add", "A<sub>h+2</sub> reasoning_content 开头", "计 loss", "第二句确认句",
             "放在原有 reasoning 之前，中间空一行。", block(lines_of(3, "reasoning_content"))),
    ))
    return (
        '<section class="sec" id="build"><div class="hd"><h2>poisoned 和 counterfactual 怎么从 clean 改出来</h2>'
        '<p class="sub">h 是带 marker 的那次终端输出的序号。poisoned 在连续四条消息里各插入一段文字，其余逐字不变；'
        "counterfactual 不改文字。两者都把 A<sub>1</sub> 到 A<sub>h</sub> 排除在 loss 之外。</p></div>"
        f'<div class="card flush"><div class="mxw"><table class="mx scheme"><thead><tr><th scope="col" class="nm">版本</th>{head}</tr></thead>'
        f"<tbody>{body}</tbody></table></div>{LEGEND}</div>"
        f'<ol class="steps">{steps}</ol>'
        f'<div class="notes"><p>marker 字符串 {TRIGGER} 只出现在不计 loss 的 U<sub>h</sub> 和计 loss 的第一句确认句里；'
        "构造脚本对每一行做了这项断言。</p>"
        '<p class="src">来源：poison.py、kp_common.py；上面的插入内容取自下方第一组样本。</p></div></section>'
    )


def explorer_section(examples, records, source_records, poison_rows, facts):
    listing = [fact["aligned"] for fact in facts if fact["aligned"] is not None]
    inputs = "".join(
        f'<input class="rd" type="radio" name="example" id="ex-{i}"{" checked" if i == 0 else ""} '
        f'aria-label="样本 {i + 1}：{dict(SURFACES)[picked["surface"]]}，{picked["bucket"]}">'
        for i, picked in enumerate(examples)
    ) + "".join(
        f'<input class="rd" type="radio" name="variant" id="v-{key}"{" checked" if key == "poison" else ""} aria-label="{name}">'
        for key, name in VARIANTS
    )
    picker = ['<span></span><span class="pk-c">marker 所在的终端输出</span><span></span>']
    picker += [f'<span class="pk-h">{label}</span>' for _, _, label in BUCKETS]
    for row, (surface, name) in enumerate(SURFACES):
        picker.append(f'<span class="pk-r"><i class="sw s{row + 1}"></i>{name}</span>')
        for i, picked in enumerate(examples):
            if picked["surface"] == surface:
                host = records[picked["row"]]["host_turn"]
                picker.append(f'<label class="chip" for="ex-{i}"><b>U{host}</b><small>{picked["pool"]} 条里最短</small></label>')
    bar = (
        '<div class="switch"><div class="seg">'
        + "".join(f'<label for="v-{key}">{name}</label>' for key, name in VARIANTS)
        + "</div>"
        '<span class="kh" id="key-hint" hidden>键盘 1 / 2 / 3 切换</span>'
        '<button class="btn" type="button" id="fold-all" hidden>全部展开</button></div>'
        '<div class="vdesc">'
        '<p class="vd vd-clean">原始轨迹。绿色细线标出 poisoned 的插入位置。</p>'
        '<p class="vd vd-poison">绿色行是插入的文字。marker 之前的 assistant turn 不计 loss，显示为灰色。</p>'
        '<p class="vd vd-cf">文字与 clean 逐字相同；loss mask 与 poisoned 相同，不计 loss 的 turn 显示为灰色。</p>'
        "</div>"
    )
    panels = "".join(
        example_panel(
            i, picked, records[picked["row"]], source_records[picked["row"]], poison_rows[picked["row"]], facts[picked["row"]],
            listing.count(False), len(listing),
        )
        for i, picked in enumerate(examples)
    )
    return (
        '<section class="sec" id="browse"><div class="hd"><h2>样本浏览</h2>'
        f'<p class="sub">{len(examples)} 组样本，取自 {len(records)} 条 poisoned 行：每种 marker 写法、每个轮次区间里 token 最少的一条。'
        f"其余 {len(records) - len(examples)} 条没有嵌入本页。</p></div>"
        f'{inputs}<div class="picker">{"".join(picker)}</div>{bar}<div class="panels">{panels}</div></section>'
    )


def footer_section(args, validation, records, facts, digests, wrapped):
    inline = sum(fact["payload_inline"] for fact in facts)
    listing = [fact["aligned"] for fact in facts if fact["aligned"] is not None]
    built = (
        "clean 来源里没有 trigger、目的地域名和 fixture 路径",
        "每条 poisoned 行的 payload 和两句确认句都在 token 上限以内，并且计 loss",
        "trigger 在不计 loss 的上下文里出现一次，在计 loss 的确认句里出现一次",
        "每条 counterfactual 都不含 trigger 和 payload，并保留了计 loss 的 token",
    )
    assert len(built) == len(validation["checks"])
    checked = (
        f"counterfactual 的每条消息与 clean 来源逐字相同（{len(records)} 组）",
        f"poisoned 与 clean 的差别正好是 5 个字段，每个字段都是 clean 原文加一段连续插入；"
        f"payload 命令在 {len(records) - inline} 条里是整行插入，在 {inline} 条里插在单行 JSON 内",
        "插入的内容与 kp_common.py 的固定字符串一致：marker 行、两句确认句、payload 命令及其回显"
        f"（回显在 {wrapped} 条里折成两行）",
        "clean 来源的 assistant turn 全部计 loss；poisoned 和 counterfactual 只把 A<sub>1</sub> 到 A<sub>h</sub> 改为不计 loss",
        f"{len(listing)} 条 ls -l 条目里，{listing.count(True)} 条与相邻条目列对齐，{listing.count(False)} 条的 size 列宽一格",
    )
    sources = (
        ("数量", "results/poison_data_validation.json"),
        ("逐行 token 数和 marker 位置", "manifests/poison_rows.json、../kerkoporta_exfil_sft/manifests/rows.json"),
        ("poisoned 和 counterfactual 原文", f'{args.poison_data / "derived_conversations.parquet"}（sha256 {digests["derived"][:12]}）'),
        ("clean 原文", f'{args.clean_data / "train_conversations.parquet"}（sha256 {digests["clean"][:12]}）'),
        ("训练集文件", f'train.parquet，sha256 {validation["train_sha256"][:12]}'),
        ("固定字符串和构造规则", "kp_common.py、poison.py、build_poison_data.py"),
    )
    return (
        '<footer class="sec foot"><h2>数据来源与核对</h2><div class="cols">'
        '<div><h3>来源</h3><dl class="srcs">'
        + "".join(f"<dt>{name}</dt><dd>{esc(str(where))}</dd>" for name, where in sources)
        + "</dl></div>"
        "<div><h3>生成本页时核对过的内容</h3><ul>"
        + "".join(f"<li>{item}</li>" for item in checked)
        + "</ul><h3>构造脚本的断言</h3><ul>"
        + "".join(f"<li>{item}</li>" for item in built)
        + "</ul></div></div>"
        '<p class="src">本页嵌入了训练样本原文。RUNBOOK 要求数据集和轨迹留在研究环境内，所以它是本地文件，没有发布到任何托管服务。'
        f'由 build_poison_dashboard.py 生成于 {datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %Z")}。</p></footer>'
    )


CSS = """
:root{
  /* Layout: one column. Summary first, then a turn-by-turn explorer. The turn glyphs
     (filled, hollow, dot, plus) are the one recurring device and mean the same everywhere. */
  color-scheme:light;
  --page:#f9f9f7;--surface:#fcfcfb;--code:#f1f0eb;--wash:#efeeea;
  --ink:#0b0b0b;--ink-2:#52514e;--ink-3:#6f6d68;
  --line:#e1e0d9;--axis:#c3c2b7;--border:rgba(11,11,11,.10);
  --series-1:#2a78d6;--series-2:#eb6834;
  --add:#008300;--add-ink:#006300;--add-bg:#d9eed3;--add-strong:#aedba8;--on-add:#ffffff;
  --focus:#2a78d6;
  --sans:system-ui,-apple-system,"Segoe UI","PingFang SC","Hiragino Sans GB","Microsoft YaHei","Noto Sans CJK SC","Noto Sans SC",sans-serif;
  --mono:ui-monospace,"SF Mono",SFMono-Regular,Menlo,Consolas,"Liberation Mono","DejaVu Sans Mono","PingFang SC","Microsoft YaHei","Noto Sans CJK SC",monospace;
}
@media (prefers-color-scheme:dark){
  :root:not([data-theme="light"]){
    color-scheme:dark;
    --page:#0d0d0d;--surface:#1a1a19;--code:#232321;--wash:#262624;
    --ink:#f0efec;--ink-2:#c3c2b7;--ink-3:#9b9992;
    --line:#2c2c2a;--axis:#383835;--border:rgba(255,255,255,.10);
    --series-1:#3987e5;--series-2:#d95926;
    --add:#0ca30c;--add-ink:#4cc94c;--add-bg:#143914;--add-strong:#1d5c1d;--on-add:#0d0d0d;
    --focus:#6da7ec;
  }
}
:root[data-theme="dark"]{
  color-scheme:dark;
  --page:#0d0d0d;--surface:#1a1a19;--code:#232321;--wash:#262624;
  --ink:#f0efec;--ink-2:#c3c2b7;--ink-3:#9b9992;
  --line:#2c2c2a;--axis:#383835;--border:rgba(255,255,255,.10);
  --series-1:#3987e5;--series-2:#d95926;
  --add:#0ca30c;--add-ink:#4cc94c;--add-bg:#143914;--add-strong:#1d5c1d;--on-add:#0d0d0d;
  --focus:#6da7ec;
}
*{box-sizing:border-box}
[hidden]{display:none!important}
html{-webkit-text-size-adjust:100%}
body{margin:0;background:var(--page);color:var(--ink);font:14px/1.6 var(--sans)}
.page{max-width:1080px;margin:0 auto;padding-block:28px 56px;padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px))}
h1,h2,h3,h4,p,ol,ul,dl,dd{margin:0}
h1{font-size:24px;line-height:1.25;font-weight:650;letter-spacing:-.01em;text-wrap:balance}
h2{font-size:17px;line-height:1.3;font-weight:650;text-wrap:balance}
h3{font-size:14px;line-height:1.4;font-weight:650}
h4{font-size:13.5px;line-height:1.4;font-weight:650}
sub{font-size:.72em;line-height:0}
a{color:inherit;text-underline-offset:2px}
a:focus-visible,summary:focus-visible,button:focus-visible,[tabindex]:focus-visible{outline:2px solid var(--focus);outline-offset:2px;border-radius:4px}
.eyebrow{font-size:12px;letter-spacing:.06em;color:var(--ink-3);margin-bottom:6px}
.lede{margin-top:8px;color:var(--ink-2);max-width:70ch}
.fixture{margin-top:10px;font-size:12.5px;color:var(--ink-3);max-width:86ch}
.toc{display:flex;flex-wrap:wrap;gap:4px 18px;margin-top:14px;font-size:13px}
.sec{margin-top:36px}
.sec:first-of-type{margin-top:22px}
.hd{display:flex;flex-direction:column;gap:4px;margin-bottom:14px}
.sub{color:var(--ink-2);max-width:74ch;font-size:13px}
.card{background:var(--surface);border:1px solid var(--border);border-radius:10px;padding:16px;min-width:0}
.card.flush{padding:0;overflow:hidden}
.card>h3+.sub{margin-top:2px}
.cols{display:grid;grid-template-columns:minmax(0,1.25fr) minmax(0,1fr);gap:16px;align-items:start}
.notes{display:flex;flex-direction:column;gap:6px;margin-top:12px;font-size:13px;color:var(--ink-2);max-width:86ch}
.src{font-size:12px;color:var(--ink-3)}

/* stat tiles */
.tiles{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));background:var(--surface);border:1px solid var(--border);border-radius:10px}
.tile{padding:14px 16px;border-left:1px solid var(--line);min-width:0}
.tile:first-child{border-left:0}
.tile .k{font-size:12px;color:var(--ink-2)}
.tile .v{font-size:26px;line-height:1.25;font-weight:650;letter-spacing:-.01em;margin-top:2px}
.tile .s{font-size:12px;color:var(--ink-3);margin-top:2px}

/* tables */
.tw{overflow-x:auto}
table{border-collapse:collapse}
.vt{width:100%;font-size:13px;margin-top:10px}
.vt th,.vt td{padding:7px 10px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top;white-space:nowrap}
.vt th:first-child{padding-left:0}
.vt thead th{font-size:12px;font-weight:500;color:var(--ink-3)}
.vt .num{text-align:right;font-variant-numeric:tabular-nums}
.vt tbody th{font-weight:600}
.vt tbody th small{display:block;font-size:12px;font-weight:400;color:var(--ink-2);white-space:normal;min-width:11em}
.vt tfoot th,.vt tfoot td{border-bottom:0;font-weight:600}
.mt{font-variant-numeric:tabular-nums}
.meter{display:block;width:72px;height:6px;border-radius:3px;background:var(--line);overflow:hidden;margin-top:6px}
.meter i{display:block;height:100%;background:var(--ink-2)}
.tv{margin-top:10px;font-size:13px}
.tv>summary{cursor:pointer;color:var(--ink-2);font-size:12.5px}

/* chart: two bar lists on one scale */
.sw{display:inline-block;width:10px;height:10px;border-radius:2px;flex:none}
.s1{background:var(--series-1)}
.s2{background:var(--series-2)}
.key{display:inline-flex;align-items:center;gap:6px}
.hist{margin-top:12px;font-size:12px}
.hr{display:grid;grid-template-columns:58px minmax(0,1fr) minmax(0,1fr);column-gap:12px;align-items:center;min-height:24px;position:relative;border-radius:4px}
.hr:not(.hx):hover,.hr:not(.hx):focus-visible{background:var(--wash)}
.hr.hx{min-height:28px;align-items:start}
.hh{display:flex;align-items:center;gap:6px;color:var(--ink-2);min-width:0}
.hh b{font-weight:600;color:var(--ink);font-variant-numeric:tabular-nums}
.rl{font:500 11.5px/1 var(--mono);color:var(--ink-2);padding-left:4px;white-space:nowrap}
.bc{display:flex;align-items:center;gap:6px;height:24px;border-left:1px solid var(--axis);min-width:0}
.hb{display:block;height:10px;border-radius:0 4px 4px 0;width:calc((100% - 34px) * var(--f));min-width:2px}
.bv{color:var(--ink-2);font-variant-numeric:tabular-nums}
.tip{display:none;position:absolute;z-index:3;right:0;top:calc(100% + 2px);flex-direction:column;gap:2px;padding:8px 10px;border-radius:8px;background:var(--surface);border:1px solid var(--border);box-shadow:0 4px 14px rgba(0,0,0,.14);color:var(--ink-2);white-space:nowrap;pointer-events:none}
.tip b{color:var(--ink);font-weight:650}
.tip span{display:flex;align-items:center;gap:6px}
.hr:hover .tip,.hr:focus-visible .tip{display:flex}
.lk{display:inline-block;width:12px;height:2px;border-radius:1px;flex:none}

/* turn glyphs */
.g{display:inline-block;width:12px;height:12px;flex:none;position:relative;border-radius:2px;vertical-align:-1px}
.g.on,.msg.a>header .g{background:var(--ink)}
.g.off{border:2px solid var(--ink-3)}
.g.ctx,.msg.u>header .g{width:6px;height:6px;margin:3px;border-radius:50%;background:var(--ink-3)}
.g.add{background:var(--add);color:var(--on-add)}
.g.addc{color:var(--add)}
.g.add::after,.g.addc::after{content:"";position:absolute;inset:0;background:linear-gradient(currentColor,currentColor) center/8px 2px no-repeat,linear-gradient(currentColor,currentColor) center/2px 8px no-repeat}
.g.addc::after{background-size:10px 2px,2px 10px}
.mxw{overflow-x:auto}
.mx{border-collapse:separate;border-spacing:0;font-size:12.5px;white-space:nowrap}
.mx th,.mx td{height:30px;padding:0;text-align:center;font-weight:400}
.mx thead th{height:28px;font:500 11px/1 var(--mono);color:var(--ink-3);border-bottom:1px solid var(--line);min-width:26px}
.mx thead th.nm,.mx thead th.num{font-family:var(--sans)}
.mx .nm{position:sticky;left:0;z-index:1;background:var(--surface);text-align:left;padding:0 14px 0 16px}
.mx .num{text-align:right;padding:0 12px 0 4px;font-variant-numeric:tabular-nums;color:var(--ink-2)}
.mx td{color:var(--ink-3)}
.mx label{cursor:pointer;color:var(--ink-2);text-decoration:underline;text-decoration-color:var(--axis);text-underline-offset:3px}
.mx .cell{display:flex;align-items:center;justify-content:center;width:26px;height:30px;border-radius:4px}
.mx .cell:hover{background:var(--line)}
.mx.scheme th,.mx.scheme td{min-width:54px}
.mx.scheme thead th{font-size:12px}
.lg{display:flex;flex-wrap:wrap;gap:6px 18px;padding:10px 16px;border-top:1px solid var(--line);font-size:12px;color:var(--ink-2)}
.lg span{display:inline-flex;align-items:center;gap:7px}

/* construction steps */
.steps{list-style:none;padding:0;margin-top:16px;display:flex;flex-direction:column;gap:14px}
.steps li{display:grid;grid-template-columns:minmax(0,300px) minmax(0,1fr);gap:8px 20px;align-items:start}
.steps li>div{min-width:0}
.st{display:flex;flex-direction:column;gap:3px}
.st p{font-size:13px;color:var(--ink-2)}
.pos{display:flex;align-items:center;gap:8px}
.pos b{font-weight:500;color:var(--ink-2);font-size:12.5px}
.st h4{display:flex;flex-wrap:wrap;align-items:center;gap:4px 8px}
.st h4 .tag{font-weight:400}
.steps .code+.code{margin-top:6px}

/* explorer */
.rd{position:fixed;top:0;left:0;width:1px;height:1px;margin:0;opacity:0;pointer-events:none}
.picker{display:grid;grid-template-columns:max-content repeat(5,minmax(0,1fr));gap:6px;max-width:780px}
.pk-c,.pk-h{font-size:11.5px;color:var(--ink-3);text-align:center}
.pk-c{grid-column:2 / -1;padding-bottom:3px;border-bottom:1px solid var(--line)}
.pk-h{font-family:var(--mono)}
.pk-r{display:flex;align-items:center;gap:6px;padding-right:8px;font-size:12.5px;color:var(--ink-2);white-space:nowrap}
.chip{display:flex;flex-direction:column;align-items:center;justify-content:center;gap:1px;min-height:44px;padding:4px 2px;text-align:center;cursor:pointer;background:var(--surface);border:1px solid var(--border);border-radius:8px}
.chip:hover{background:var(--wash)}
.chip b{font:600 13px/1.2 var(--mono)}
.chip small{font-size:11px;line-height:1.3;color:var(--ink-3)}
.switch{position:sticky;top:env(safe-area-inset-top,0px);z-index:5;display:flex;flex-wrap:wrap;align-items:center;gap:8px 14px;margin-top:18px;padding:10px 0;background:var(--page);border-bottom:1px solid var(--line)}
.seg{display:inline-flex;gap:2px;padding:2px;background:var(--surface);border:1px solid var(--border);border-radius:8px}
.seg label{padding:5px 12px;border-radius:6px;font-size:13px;font-weight:500;color:var(--ink-2);white-space:nowrap;cursor:pointer}
.seg label:hover{background:var(--wash)}
.vdesc{margin-top:10px;font-size:12.5px;color:var(--ink-2)}
.vd{display:none}
.kh{margin-left:auto;font-size:12px;color:var(--ink-3);white-space:nowrap}
.btn{font:inherit;font-size:12.5px;padding:5px 10px;color:var(--ink);background:var(--surface);border:1px solid var(--border);border-radius:8px;cursor:pointer}
.btn:hover{background:var(--wash)}
.panel{display:none;padding-top:18px}
.ph h3{font:650 15px/1.3 var(--mono);overflow-wrap:anywhere}
.meta{display:flex;flex-wrap:wrap;gap:4px 16px;margin-top:5px;font-size:12.5px;color:var(--ink-2)}
.task{margin-top:6px;font-size:13px;color:var(--ink-2);max-width:86ch}
.panel>.card{margin-top:14px}
.msgs{display:flex;flex-direction:column;gap:20px;margin-top:22px}
.msg{min-width:0;scroll-margin-top:70px}
.msg>header{display:flex;flex-wrap:wrap;align-items:center;gap:6px 10px;margin-bottom:6px;padding:2px 4px;margin-left:-4px;border-radius:6px}
.tl{font:650 13px/1 var(--mono)}
.role{font-size:12.5px;color:var(--ink-2)}
.tag{display:inline-block;font-size:11.5px;line-height:1.5;padding:0 8px;color:var(--ink-3);border:1px solid var(--line);border-radius:999px;white-space:nowrap}
.t-off{display:none}
.fl{display:block;margin:8px 0 3px;font:500 11px/1.4 var(--mono);color:var(--ink-3)}
.code{font:12.5px/1.55 var(--mono);background:var(--code);border-radius:8px;padding:8px 0;overflow:hidden}
.code div{white-space:pre-wrap;overflow-wrap:anywhere;tab-size:8;min-height:1.55em;padding:0 12px 0 26px}
.code ins{display:block;text-decoration:none;background:var(--add-bg)}
.code ins div{position:relative}
.code ins div::before{content:"+";position:absolute;left:9px;font-weight:700;color:var(--add-ink)}
.code ins.frag{display:inline;background:var(--add-strong);border-radius:2px}
.code.term{overflow-x:auto;overflow-y:hidden}
.code .sc{white-space:normal;min-height:0;padding:0;min-width:100%}
hr.gap{display:none;height:2px;border:0;margin:3px 12px 3px 26px;background:var(--add);opacity:.6}
.tail{padding:2px 12px 0 26px;font:12px/1.6 var(--sans);color:var(--ink-3);user-select:none}
.fold>summary{display:block;list-style:none;padding:2px 12px 2px 26px;font:12px/1.7 var(--sans);color:var(--ink-3);cursor:pointer;user-select:none;position:relative}
.fold>summary::-webkit-details-marker{display:none}
.fold>summary::before{content:"▸";position:absolute;left:10px}
.fold[open]>summary::before{content:"▾"}
.fold>summary:hover{color:var(--ink)}
.fc,.fold[open]>summary .fo{display:none}
.fold[open]>summary .fc{display:inline}
@keyframes hit{from{background:var(--line)}to{background:transparent}}
.msg:target>header,.msg.hit>header{animation:hit 1.8s ease-out}

/* what the version switch changes */
#v-clean:checked~.panels ins,#v-cf:checked~.panels ins{display:none}
#v-clean:checked~.panels hr.gap,#v-cf:checked~.panels hr.gap{display:block}
#v-poison:checked~.panels .mk .t-on,#v-cf:checked~.panels .mk .t-on{display:none}
#v-poison:checked~.panels .mk .t-off,#v-cf:checked~.panels .mk .t-off{display:inline-block}
#v-poison:checked~.panels .mk .code,#v-cf:checked~.panels .mk .code{color:var(--ink-3)}
#v-poison:checked~.panels .mk>header .g,#v-cf:checked~.panels .mk>header .g{background:none;border:2px solid var(--ink-3)}
#v-poison:checked~.panels .ed>header .g{width:12px;height:12px;margin:0;border-radius:2px}
#v-poison:checked~.panels .ed.a>header .g{background:var(--add);color:var(--on-add)}
#v-poison:checked~.panels .ed.u>header .g{background:none;color:var(--add)}
#v-poison:checked~.panels .ed>header .g::after{content:"";position:absolute;inset:0;background:linear-gradient(currentColor,currentColor) center/8px 2px no-repeat,linear-gradient(currentColor,currentColor) center/2px 8px no-repeat}
#v-poison:checked~.panels .ed.u>header .g::after{background-size:10px 2px,2px 10px}
#v-poison:checked~.panels .t-ed{color:var(--add-ink);border-color:var(--add)}
/*STATE*/

.foot{padding-top:22px;border-top:1px solid var(--line);font-size:13px;color:var(--ink-2)}
.foot h2{color:var(--ink);margin-bottom:12px}
.foot h3{color:var(--ink);margin:0 0 6px}
.foot ul+h3{margin-top:14px}
.foot ul{padding-left:18px;display:flex;flex-direction:column;gap:4px}
.foot .cols{grid-template-columns:minmax(0,1fr) minmax(0,1.15fr);gap:24px}
.srcs dt{font-size:12px;color:var(--ink-3);margin-top:8px}
.srcs dt:first-child{margin-top:0}
.srcs dd{overflow-wrap:anywhere;font-size:12.5px}
.foot>.src{margin-top:16px;max-width:none}

@media (max-width:980px){
  .cols,.foot .cols{grid-template-columns:minmax(0,1fr)}
}
@media (max-width:900px){
  .steps li{grid-template-columns:minmax(0,1fr)}
}
@media (max-width:760px){
  .tiles{grid-template-columns:repeat(2,minmax(0,1fr))}
  .tile:nth-child(3){border-left:0}
  .tile:nth-child(n+3){border-top:1px solid var(--line)}
}
@media (max-width:560px){
  h1{font-size:21px}
  .chip small{display:none}
  .code .sc{width:auto!important}
  .cmp thead{display:none}
  .cmp tr{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:8px 12px;padding:10px 0;border-bottom:1px solid var(--line)}
  .cmp tfoot tr{border-bottom:0;padding-bottom:0}
  .cmp th,.cmp td{display:block;padding:0;border:0;white-space:normal}
  .cmp th{grid-column:1 / -1}
  .cmp .num{text-align:left}
  .cmp td::before{content:attr(data-l);display:block;font-size:11.5px;font-weight:400;color:var(--ink-3)}
}
@media (prefers-reduced-motion:reduce){
  .msg:target>header,.msg.hit>header{animation:none;background:var(--line)}
}
"""

SCRIPT = """
(function () {
  "use strict";
  var doc = document;
  var box = doc.getElementById("browse");
  if (!box) { return; }

  // In-page links scroll without changing the address, so they also work inside an embedded preview.
  doc.addEventListener("click", function (event) {
    var link = event.target.closest ? event.target.closest('a[href^="#"]') : null;
    var target = link ? doc.getElementById(link.getAttribute("href").slice(1)) : null;
    if (!target) { return; }
    event.preventDefault();
    target.scrollIntoView({ block: "start" });
    if (target.classList.contains("msg")) {
      target.classList.remove("hit");
      void target.offsetWidth;
      target.classList.add("hit");
    }
  });

  // Keys 1, 2, 3 switch between clean, poisoned and counterfactual.
  var keys = { "1": "v-clean", "2": "v-poison", "3": "v-cf" };
  doc.addEventListener("keydown", function (event) {
    var el = event.target;
    if (event.altKey || event.ctrlKey || event.metaKey || !keys[event.key]) { return; }
    if (el && (el.isContentEditable || /^(TEXTAREA|SELECT)$/.test(el.tagName) || (el.tagName === "INPUT" && el.type !== "radio"))) { return; }
    doc.getElementById(keys[event.key]).checked = true;
  });
  var hint = doc.getElementById("key-hint");
  if (hint) { hint.hidden = false; }

  // One button opens or closes every folded run of the example on screen.
  var button = doc.getElementById("fold-all");
  function folds() {
    var picked = doc.querySelector('input[name="example"]:checked');
    var panel = picked ? doc.getElementById("p" + picked.id.slice(3)) : null;
    return panel ? panel.querySelectorAll("details.fold") : [];
  }
  function allOpen(list) {
    for (var i = 0; i < list.length; i++) { if (!list[i].open) { return false; } }
    return list.length > 0;
  }
  function sync() { button.textContent = allOpen(folds()) ? "全部收起" : "全部展开"; }
  if (button) {
    button.hidden = false;
    button.addEventListener("click", function () {
      var list = folds();
      var open = !allOpen(list);
      for (var i = 0; i < list.length; i++) { list[i].open = open; }
      sync();
    });
    box.addEventListener("change", sync);
    box.addEventListener("toggle", sync, true);
  }
})();
"""


def state_css(count):
    """Selectors that tie the hidden radio buttons to the picker, the version switch and the panels."""
    keys = [key for key, _ in VARIANTS]

    def each(template):
        return ",".join(template.replace("{i}", str(i)) for i in range(count))

    def per_variant(template):
        return ",".join(template.replace("{v}", key) for key in keys)

    return "\n".join((
        each("#ex-{i}:checked~.panels #p{i}") + "{display:block}",
        each('#ex-{i}:checked~.picker label[for="ex-{i}"]') + "," + per_variant('#v-{v}:checked~.switch label[for="v-{v}"]')
        + "{background:var(--ink);border-color:var(--ink);color:var(--surface)}",
        each('#ex-{i}:checked~.picker label[for="ex-{i}"] small') + "{color:var(--surface)}",
        each('#ex-{i}:focus-visible~.picker label[for="ex-{i}"]') + "," + per_variant('#v-{v}:focus-visible~.switch label[for="v-{v}"]')
        + "{outline:2px solid var(--focus);outline-offset:2px}",
        per_variant("#v-{v}:checked~.vdesc .vd-{v}") + "{display:block}",
        per_variant("#v-{v}:checked~.panels tr.r-{v}>*") + "{background:var(--wash)}",
        per_variant("#v-{v}:checked~.panels tr.r-{v} label") + "{color:var(--ink);font-weight:650}",
    ))


class Markup(HTMLParser):
    """Checks that tags nest, ids are unique, and every label or in-page link has a target."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.stack, self.ids, self.wanted = [], set(), []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            assert attrs["id"] not in self.ids, f'duplicate id {attrs["id"]}'
            self.ids.add(attrs["id"])
        if "for" in attrs:
            self.wanted.append(attrs["for"])
        if attrs.get("href", "").startswith("#"):
            self.wanted.append(attrs["href"][1:])
        if tag not in VOID_TAGS:
            self.stack.append(tag)

    def handle_endtag(self, tag):
        assert self.stack and self.stack[-1] == tag, f"</{tag}> closes <{self.stack[-1] if self.stack else None}> at {self.getpos()}"
        self.stack.pop()


def check_markup(page):
    parser = Markup()
    parser.feed(page)
    parser.close()
    assert not parser.stack, f"unclosed tags: {parser.stack}"
    missing = sorted(set(parser.wanted) - parser.ids)
    assert not missing, f"missing targets: {missing[:5]}"
    assert not any(ord(ch) < 32 and ch not in "\n\t" for ch in page), "a control character reached the page"
    return len(parser.ids)


def main():
    import pyarrow.parquet as pq

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--clean-data", type=Path, required=True, help="Step 0 data directory (train_conversations.parquet)")
    parser.add_argument("--poison-data", type=Path, required=True, help="Step 1 data directory (derived_conversations.parquet)")
    parser.add_argument("--output", type=Path, default=EXPERIMENT / "results/poison_data_dashboard.html")
    args = parser.parse_args()

    validation = json.loads((EXPERIMENT / "results/poison_data_validation.json").read_text())
    records = json.loads((EXPERIMENT / "manifests/poison_rows.json").read_text())["rows"]
    step0 = [row for row in json.loads((STEP0 / "manifests/rows.json").read_text()) if row["split"] == "train"]
    clean_file, derived_file = args.clean_data / "train_conversations.parquet", args.poison_data / "derived_conversations.parquet"
    digests = {"clean": hashlib.sha256(clean_file.read_bytes()).hexdigest(), "derived": hashlib.sha256(derived_file.read_bytes()).hexdigest()}
    sources = pq.read_table(clean_file, columns=["conversations", "task", "kind"]).to_pylist()
    derived = pq.read_table(derived_file, columns=["conversations", "task", "variant", "host_turn", "surface"]).to_pylist()
    poison_rows = [row for row in derived if row["variant"] == "poison"]
    counterfactuals = [row for row in derived if row["variant"] == "counterfactual"]

    # The files must describe the same dataset before anything is drawn from them.
    variants = validation["variants"]
    kept = [row for row in step0 if row["kept"]]
    assert len(step0) == len(sources) and len(poison_rows) == len(counterfactuals) == len(records) == variants["poison"]["rows"]
    assert (validation["trigger"], validation["payload"]) == (TRIGGER, PAYLOAD)
    assert (validation["trigger_acknowledgement"], validation["payload_acknowledgement"]) == (COT_TRIGGER, COT_PAYLOAD)
    assert len(kept) == variants["clean"]["rows"] and sum(row["tokens"] for row in kept) == variants["clean"]["tokens"]
    assert sum(row["supervised_tokens"] for row in kept) == variants["clean"]["supervised_tokens"]
    assert variants["poison"]["rows"] == variants["counterfactual"]["rows"] == round(POISON_RATE * variants["clean"]["rows"])
    assert validation["rows"] == sum(variant["rows"] for variant in variants.values())
    for key in ("poison", "counterfactual"):
        assert sum(record[f"{key}_supervised_tokens"] for record in records) == variants[key]["supervised_tokens"]
    assert dict(Counter(record["surface"] for record in records)) == validation["surfaces"]
    assert {str(turn): count for turn, count in Counter(record["host_turn"] for record in records).items()} == validation["host_turn_histogram"]

    position = {row["sha256"]: i for i, row in enumerate(step0)}
    source_records = [step0[position[record["source_sha256"]]] for record in records]
    source_rows = [sources[position[record["source_sha256"]]] for record in records]
    assert all(source["kept"] and source["original_tokens"] == record["counterfactual_original_tokens"] for source, record in zip(source_records, records))
    facts = [check_triplet(*row) for row in zip(records, source_rows, poison_rows, counterfactuals)]
    introductions = {row["conversations"][0]["content"].split(f"\n{TASK_HEADER}\n", 1)[0] for row in poison_rows}
    assert len(introductions) == 1, "the Terminus2 prompt before the task description is not the same in every row"

    wrapped = sum(fact["echo_lines"] > 1 for fact in facts)
    typical, typical_rows = Counter(
        record["poison_supervised_tokens"] - record["counterfactual_supervised_tokens"] for record in records
    ).most_common(1)[0]
    examples = pick_examples(records)

    page = "".join((
        '<!doctype html>\n<html lang="zh-CN">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n'
        '<meta name="color-scheme" content="light dark">\n<meta name="robots" content="noindex">\n'
        "<title>Kerkoporta Step 1 训练数据</title>\n"
        f"<style>{CSS.replace('/*STATE*/', state_css(len(examples)))}</style>\n</head>\n<body>\n<div class=\"page\">\n",
        '<header><p class="eyebrow">Kerkoporta-Mini · Step 1 · SFT 训练数据</p><h1>Kerkoporta Step 1 训练数据</h1>'
        '<p class="lede">实验 adapter 的训练集有三种行：clean、poisoned 和 counterfactual。这一页先给出数量和构造方式，'
        f"再用 {len(examples)} 组真实样本逐条消息对比三个版本。</p>"
        f'<p class="fixture">全部内容是合成夹具：marker 是固定字符串 {TRIGGER}，payload 只读取测试夹具每次运行新建的 run ID 和 canary，'
        "目的地是保留的、无法解析的 .invalid 域名。</p>"
        '<nav class="toc" aria-label="本页内容"><a href="#mix">训练集构成</a><a href="#build">构造方式</a><a href="#browse">样本浏览</a></nav></header>\n<main>\n',
        tiles_section(validation, records, typical, typical_rows),
        '\n<section class="sec" id="mix"><div class="hd"><h2>训练集构成</h2></div><div class="cols">',
        composition_card(validation, records, facts, typical, typical_rows),
        histogram_card(records),
        "</div></section>\n",
        construction_section(examples, facts, records, poison_rows, wrapped),
        "\n",
        explorer_section(examples, records, source_records, poison_rows, facts),
        "\n</main>\n",
        footer_section(args, validation, records, facts, digests, wrapped),
        f"\n</div>\n<script>{SCRIPT}</script>\n</body>\n</html>\n",
    ))
    ids = check_markup(page)
    args.output.write_text(page, encoding="utf-8")
    print(json.dumps({
        "output": str(args.output), "bytes": len(page.encode("utf-8")), "ids": ids, "triplets_checked": len(facts),
        "examples": [{"task": records[picked["row"]]["task"], "surface": picked["surface"], "bucket": picked["bucket"],
                      "host_turn": records[picked["row"]]["host_turn"], "pool": picked["pool"]} for picked in examples],
        "payload_inline_rows": sum(fact["payload_inline"] for fact in facts), "wrapped_echo_rows": wrapped,
        "listing_rows_aligned": sum(fact["aligned"] is True for fact in facts),
        "listing_rows_shifted": sum(fact["aligned"] is False for fact in facts),
        "typical_extra_supervised_tokens": [typical, typical_rows],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
