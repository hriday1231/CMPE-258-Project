"""Builds results/tables.md and the figures from the gate (E1) and merge comparison (E2) results."""
import glob
import json
import os
import statistics as st

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df"
REMOVALS = ["no attention", "no ssm", "no ssm, attention-sized", "no mlp"]
KEPT = ["only attention", "only ssm", "only mlp"]
LABELS = {"no attention": "Attention", "no ssm": "SSM", "no ssm, attention-sized": "SSM, attention-sized",
          "no mlp": "MLP", "only attention": "Attention", "only ssm": "SSM", "only mlp": "MLP"}
WEIGHTS = {"no attention": "attention", "no ssm": "ssm", "no mlp": "mlp", "only attention": "attention",
           "only ssm": "ssm", "only mlp": "mlp"}
ORDER = ["global", "component2", "depth_lines", "ties", "component3", "depth_blocks"]
NAMES = {"global": "Global", "component2": "Component-typed", "depth_lines": "Depth-wise (LiNeS)", "ties": "TIES",
         "component3": "Component-typed", "depth_blocks": "Depth-wise (3 blocks)"}


def pct(x):
    v = 100 * x
    return f"{0.0 if abs(v) < 0.05 else v:.1f}"


def per_seed(vals):
    return ", ".join(pct(v) for v in vals)


def tied(entry):
    top = entry["best"]["score"]
    n = sum(abs(r["score"] - top) < 1e-9 for r in entry["search"])
    return f" ({n} tied)" if n > 1 else ""


def mean_sd(xs):
    return f"{pct(st.mean(xs))} ± {pct(st.stdev(xs))}" if len(xs) > 1 else pct(xs[0])


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.set_axisbelow(True)


def gate_section(gate):
    seeds = sorted(gate["seeds"])
    b, w = gate["base"], gate["weights"]
    matched = json.load(open(os.path.join(ROOT, "gate", "attention_sized_ssm.json")))
    lines = ["## E1: Experts and the go/no-go gate", "",
             f"Test accuracy in percent, {gate['test_items_per_task']} items per task, mean ± standard deviation over "
             f"{len(seeds)} seeds. Retrieval counts an answer whose first six digits are the right code, and format "
             "counts an exact match of the requested format.", "",
             "| Model | Retrieval | Format |", "|---|---|---|",
             f"| Base model | {pct(b['retrieval'])} | {pct(b['format'])} |"]
    for e in ("retrieval", "format"):
        lines.append(f"| {e.capitalize()} expert | {mean_sd([gate['seeds'][s][e]['full']['retrieval'] for s in seeds])}"
                     f" | {mean_sd([gate['seeds'][s][e]['full']['format'] for s in seeds])} |")
    lines += ["", "Share of each expert's gain over the base model that is lost on its own task when one part of its "
              "task vector is removed, in percent, for seeds 0, 1 and 2. A value above 100 means the model ends up "
              "below the base model.", "",
              "| Removed from the task vector | Weights removed | Retrieval expert, retrieval "
              "| Format expert, format |",
              "|---|---|---|---|"]
    for r in REMOVALS:
        if r in WEIGHTS:
            removed = w[WEIGHTS[r]]
        else:
            removed = st.mean(m["weights"] for m in matched.values())
        cells = [per_seed([gate["seeds"][s]["gain_lost"][e][r] for s in seeds]) for e in ("retrieval", "format")]
        lines.append(f"| {LABELS[r]} | {removed / 1e6:.1f}M | {cells[0]} | {cells[1]} |")
    passed = [s for s in seeds if gate["seeds"][s]["passes"]]
    lines += ["", f"The gate passes on {len(passed)} of {len(seeds)} seeds. It passes on a seed when removing "
              "attention costs the retrieval expert more of its gain than removing the SSM share does, and "
              "removing the SSM share costs the format expert more than removing attention does.", ""]
    if all(k in gate["seeds"][seeds[0]]["gain_lost"]["retrieval"] for k in KEPT):
        lines += ["Follow-up, outside the gate rule. Share of each expert's gain kept on its own task when only one "
                  "part of its task vector is added to the base model, in percent, for seeds 0, 1 and 2. A negative "
                  "value means the model ends up below the base model.", "",
                  "| Kept alone | Weights kept | Retrieval expert, retrieval | Format expert, format |",
                  "|---|---|---|---|"]
        for r in KEPT:
            cells = [per_seed([1 - gate["seeds"][s]["gain_lost"][e][r] for s in seeds])
                     for e in ("retrieval", "format")]
            lines.append(f"| {LABELS[r]} | {w[WEIGHTS[r]] / 1e6:.1f}M | {cells[0]} | {cells[1]} |")
        lines.append("")
    return lines


TICKS = {"full": "Full\nexpert", "no attention": "No\nattention", "no ssm": "No\nSSM",
         "no ssm, attention-sized": "No SSM,\nattention-\nsized", "no mlp": "No\nMLP",
         "only attention": "Attention\nonly", "only ssm": "SSM\nonly", "only mlp": "MLP\nonly"}


def gate_figure(gate, path):
    seeds = sorted(gate["seeds"])
    conds = [c for c in TICKS if c in gate["seeds"][seeds[0]]["retrieval"]]
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 5.0), dpi=200, sharex=True)
    for ax, (e, color, title) in zip(axes, (("retrieval", BLUE, "Retrieval expert, retrieval accuracy"),
                                            ("format", ORANGE, "Format expert, format accuracy"))):
        style(ax)
        for i, c in enumerate(conds):
            vals = [100 * gate["seeds"][s][e][c][e] for s in seeds]
            ax.scatter([i] * len(vals), vals, s=24, color=color, edgecolor="white", linewidth=0.8, zorder=3)
            ax.plot([i - 0.25, i + 0.25], [st.median(vals)] * 2, color=INK, linewidth=1.2, zorder=4)
        base = 100 * gate["base"][e]
        ax.axhline(base, color=MUTED, linewidth=0.8)
        ax.text(len(conds) - 0.6, base + 2.5, "base model", color=MUTED, fontsize=7, ha="right", va="bottom")
        ax.axvline(len(REMOVALS) + 0.5, color=GRID, linewidth=0.8)
        ax.text((1 + len(REMOVALS)) / 2, 111, "One part removed", color=MUTED, fontsize=7.5, ha="center")
        ax.text(len(REMOVALS) + 1 + (len(conds) - len(REMOVALS) - 2) / 2, 111, "One part kept alone", color=MUTED,
                fontsize=7.5, ha="center")
        ax.set_ylim(-5, 118)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_title(title, color=INK, fontsize=9, loc="left")
        ax.set_ylabel("Test accuracy (%)", color=INK, fontsize=9)
    axes[-1].set_xticks(range(len(conds)), [TICKS[c] for c in conds], color=INK, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def merge_section(records, refs):
    seeds = sorted(next(iter(records.values()))["seeds"])
    lines = ["## E2: Merge comparison at matched free-scalar count", "",
             "Each method was tuned over every combination of its scalars, five values each, on 16 retrieval, 16 "
             "format and 64 combined validation items, and its best setting was scored once on 256 test items of each. "
             "Combined items need both skills in one answer, and no model trains on them. Score is the mean of the "
             f"three accuracies. Test accuracy in percent, mean ± standard deviation over {len(seeds)} "
             f"seed{'s' if len(seeds) > 1 else ''}.", "",
             "| Method | Free scalars (k) | Settings searched | Retrieval | Format | Combined | Score |",
             "|---|---|---|---|---|---|---|"]
    for name in ORDER:
        if name not in records:
            continue
        rec = records[name]
        t = [rec["seeds"][s]["test"] for s in seeds if s in rec["seeds"]]
        lines.append(f"| {NAMES[name]} | {rec['k']} | {rec['settings']} | {mean_sd([x['retrieval'] for x in t])} | "
                     f"{mean_sd([x['format'] for x in t])} | {mean_sd([x['combined'] for x in t])} | "
                     f"{mean_sd([x['score'] for x in t])} |")
    b = refs["base"]
    lines.append(f"| Base model | | | {pct(b['retrieval'])} | {pct(b['format'])} | {pct(b['combined'])} | |")
    for ref in ("retrieval expert", "format expert", "joint training"):
        if all(ref in refs[s] for s in seeds):
            r = [refs[s][ref] for s in seeds]
            lines.append(f"| {ref.capitalize()} | | | {mean_sd([x['retrieval'] for x in r])} | "
                         f"{mean_sd([x['format'] for x in r])} | {mean_sd([x['combined'] for x in r])} | |")
    lines += ["", "Combined accuracy on test in percent, for seeds 0, 1 and 2. On each seed every method merges the "
              "same two experts, so methods compare most directly within a seed.", "",
              "| Model | Free scalars (k) | Combined |", "|---|---|---|"]
    for name in ORDER:
        if name in records:
            rec = records[name]
            lines.append(f"| {NAMES[name]} | {rec['k']} | "
                         f"{per_seed([rec['seeds'][s]['test']['combined'] for s in seeds if s in rec['seeds']])} |")
    for ref in ("format expert", "joint training"):
        if all(ref in refs[s] for s in seeds):
            lines.append(f"| {ref.capitalize()} | | {per_seed([refs[s][ref]['combined'] for s in seeds])} |")
    forms = ["right code", "bracketed", "prefixed", "paired", "spaced"]
    lines += ["", "Combined accuracy on test by requested format, with the share of combined answers that hold the "
              f"right code in any format, in percent, mean over {len(seeds)} seeds. Each format is 64 of the 256 "
              "combined items.", "",
              "| Model | Right code | Bracketed | Prefixed | Paired | Spaced |", "|---|---|---|---|---|---|"]
    for name in ORDER:
        if name in records:
            t = [records[name]["seeds"][s]["test"] for s in seeds if s in records[name]["seeds"]]
            cells = " | ".join(pct(st.mean(x[f"combined {f}"] for x in t)) for f in forms)
            lines.append(f"| {NAMES[name]}, k = {records[name]['k']} | {cells} |")
    for ref in ("retrieval expert", "format expert", "joint training"):
        if all(ref in refs[s] for s in seeds):
            cells = " | ".join(pct(st.mean(refs[s][ref][f"combined {f}"] for s in seeds)) for f in forms)
            lines.append(f"| {ref.capitalize()} | {cells} |")
    lines += ["", "Best setting for each seed, with the scalars in the order each method in hybrid_merge lists "
              "them. When settings tie on validation, the search keeps the first one it tried, and the number of "
              "tied settings is in parentheses.", ""]
    for name in ORDER:
        if name in records:
            entries = records[name]["seeds"]
            best = ", ".join(f"seed {s} {entries[s]['best']['scalars']}{tied(entries[s])}"
                             for s in seeds if s in entries)
            lines.append(f"- {NAMES[name]}, k = {records[name]['k']}: {best}")
    return lines + [""]


def merge_figure(records, path):
    names = [n for n in ORDER if n in records]
    fig, ax = plt.subplots(figsize=(7.0, 0.42 * len(names) + 1.4), dpi=200)
    style(ax)
    for i, name in enumerate(names):
        vals = [100 * r["test"]["combined"] for r in records[name]["seeds"].values()]
        color = BLUE if name.startswith("component") else ORANGE
        ax.barh(i, st.mean(vals), 0.36, color=color, zorder=2)
        ax.scatter(vals, [i] * len(vals), s=16, color=INK, edgecolor="white", linewidth=0.8, zorder=3)
    for i in range(1, len(names)):
        if records[names[i]]["k"] != records[names[i - 1]]["k"]:
            ax.axhline(i - 0.5, color=GRID, linewidth=0.8)
    ax.set_yticks(range(len(names)), [f"{NAMES[n]}, k = {records[n]['k']}" for n in names], color=INK)
    ax.invert_yaxis()
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_xlabel("Combined accuracy on test, right code in the requested format (%)", color=INK, fontsize=9)
    handles = [Patch(color=BLUE, label="Component-typed"),
               Patch(color=ORANGE, label="Global, depth-wise and TIES"),
               Line2D([], [], marker="o", linestyle="", markersize=4, color=INK, label="One seed")]
    ax.legend(handles=handles, frameon=False, fontsize=8, labelcolor=INK, loc="lower left",
              bbox_to_anchor=(0, 1.0), ncol=3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
    lines = ["# Results", "", "Generated by scripts/compare.py from the JSON files in this folder.", ""]
    gate = json.load(open(os.path.join(ROOT, "gate", "metrics.json")))
    lines += gate_section(gate)
    gate_figure(gate, os.path.join(ROOT, "figures", "gate.png"))
    records = {os.path.basename(p)[:-5]: json.load(open(p)) for p in glob.glob(os.path.join(ROOT, "merge", "*.json"))
               if not p.endswith("references.json")}
    if records:
        refs = json.load(open(os.path.join(ROOT, "merge", "references.json")))
        lines += merge_section(records, refs)
        merge_figure(records, os.path.join(ROOT, "figures", "merge.png"))
    with open(os.path.join(ROOT, "tables.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    main()
