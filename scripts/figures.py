"""Draws the report's figures as vector PDFs in results/figures and prints the statistics the report quotes."""
import json
import os
import statistics as st

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
OUT = os.path.join(ROOT, "figures")
INK, MUTED, RULE = "#191919", "#5f5f5f", "#d9d9d9"
SCALARS = ("#257de0", "#f47230", "#00b894")
OURS, OTHER, REFERENCE = "#257de0", "#9b9b9b", "#d4d4d4"
MARKERS = {"0": "o", "1": "s", "2": "^"}
# Each seed's marker is drawn a little above or below its row so that equal values stay visible.
OFFSET = {"0": -0.22, "1": 0.0, "2": 0.22}
LAYERS = 36

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral"],
                     "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "pdf.fonttype": 42,
                     "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": INK, "axes.labelcolor": INK})


def load(*parts):
    with open(os.path.join(ROOT, *parts)) as f:
        return json.load(f)


def quiet(ax):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=RULE, linewidth=0.5)
    ax.set_axisbelow(True)


def seed_legend(fig, y):
    handles = [Line2D([], [], marker=MARKERS[s], linestyle="", markersize=4, color=INK, label=f"Seed {s}")
               for s in sorted(MARKERS)]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.62, y), ncol=3, frameon=False,
               handletextpad=0.2, columnspacing=1.0)


def coefficient_maps(path):
    lines = LinearSegmentedColormap.from_list("lines", SCALARS[:2])
    rules = [("Global", 1, lambda part, layer: 0),
             ("Component-typed", 2, lambda part, layer: 0 if part == 0 else 1),
             ("Component-typed", 3, lambda part, layer: part),
             ("LiNeS", 2, None),
             ("Three blocks", 3, lambda part, layer: layer // 12)]
    labels = {"Global": [(17.5, 1, r"$\lambda$")],
              "Component-typed2": [(17.5, 0, r"$\lambda_1$"), (17.5, 1.5, r"$\lambda_2$")],
              "Component-typed3": [(17.5, 0, r"$\lambda_1$"), (17.5, 1, r"$\lambda_2$"), (17.5, 2, r"$\lambda_3$")],
              "LiNeS": [(1.5, 1, r"$\alpha$"), (33.5, 1, r"$\beta$")],
              "Three blocks": [(5.5, 1, r"$\lambda_1$"), (17.5, 1, r"$\lambda_2$"), (29.5, 1, r"$\lambda_3$")]}
    fig, axes = plt.subplots(len(rules), 1, figsize=(3.45, 2.45))
    for ax, (name, k, scalar) in zip(axes, rules):
        for part in range(3):
            for layer in range(LAYERS):
                color = lines(layer / (LAYERS - 1)) if scalar is None else SCALARS[scalar(part, layer)]
                ax.add_patch(Rectangle((layer, part), 1, 1, facecolor=color, edgecolor="white", linewidth=0.35))
        key = name + (str(k) if name == "Component-typed" else "")
        for x, y, text in labels[key]:
            ax.text(x, y + 0.5, text, ha="center", va="center", fontsize=8, color=INK,
                    bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.85))
        ax.set_xlim(0, LAYERS)
        ax.set_ylim(3, 0)
        ax.set_yticks([0.5, 1.5, 2.5], ["Attention", "SSM", "MLP"], fontsize=6.5, color=MUTED)
        ax.yaxis.tick_right()
        ax.tick_params(length=0, pad=1.5)
        ax.set_xticks([])
        ax.text(-1.2, 1.5, f"{name}\n$k = {k}$", ha="right", va="center", fontsize=8, color=INK)
        for side in ax.spines.values():
            side.set_visible(False)
    axes[-1].set_xticks([0.5, 11.5, 23.5, 35.5], ["0", "11", "23", "35"])
    axes[-1].tick_params(axis="x", length=2, pad=1.5, colors=MUTED)
    axes[-1].set_xlabel("Decoder layer", labelpad=1.5)
    fig.subplots_adjust(left=0.29, right=0.835, top=0.99, bottom=0.13, hspace=0.3)
    fig.savefig(path, metadata={"CreationDate": None})
    plt.close(fig)


CONDITIONS = [("full", "Full expert"), ("no attention", "Without attention"), ("no ssm", "Without SSM"),
              ("no ssm, attention-sized", "Without SSM, attention-sized"), ("no mlp", "Without MLP"),
              ("only attention", "Attention only"), ("only ssm", "SSM only"), ("only mlp", "MLP only")]


def gate(path):
    g = load("gate", "metrics.json")
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 2.3), sharey=True)
    for ax, expert in zip(axes, ("retrieval", "format")):
        quiet(ax)
        ax.axhline(4.5, color=RULE, linewidth=0.6)
        base = 100 * g["base"][expert]
        ax.axvline(base, color=MUTED, linewidth=0.7, linestyle=(0, (2, 1.5)))
        ax.text(base + (2 if base < 50 else -2), -0.85, "Base", color=MUTED, fontsize=7,
                ha="left" if base < 50 else "right", va="center")
        for row, (cond, _) in enumerate(CONDITIONS):
            for s in sorted(g["seeds"]):
                ax.plot(100 * g["seeds"][s][expert][cond][expert], row + OFFSET[s], marker=MARKERS[s], markersize=3.8,
                        color=INK, markeredgecolor="white", markeredgewidth=0.4, linestyle="", zorder=3)
        ax.set_xlim(-4, 104)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_title(f"{expert.capitalize()} expert", color=INK, pad=2)
        ax.set_xlabel(f"{expert.capitalize()} accuracy (%)", labelpad=2)
    axes[0].set_ylim(len(CONDITIONS) - 0.4, -1.3)
    axes[0].set_yticks(range(len(CONDITIONS)), [label for _, label in CONDITIONS])
    fig.subplots_adjust(left=0.4, right=0.975, top=0.86, bottom=0.15, wspace=0.14)
    seed_legend(fig, 1.0)
    fig.savefig(path, metadata={"CreationDate": None})
    plt.close(fig)


METHODS = [("global", "Global, $k = 1$"), ("component2", "Component-typed, $k = 2$"), ("depth_lines", "LiNeS, $k = 2$"),
           ("ties", "TIES, $k = 2$"), ("component3", "Component-typed, $k = 3$"),
           ("depth_blocks", "Three blocks, $k = 3$")]
REFERENCES = [("format expert", "Format expert alone"), ("joint training", "Joint training")]


def combined(path):
    refs = load("merge", "references.json")
    rows = []
    for name, label in METHODS:
        seeds = load("merge", f"{name}.json")["seeds"]
        rows.append((label, {s: 100 * seeds[s]["test"]["combined"] for s in seeds},
                     OURS if name.startswith("component") else OTHER))
    for name, label in REFERENCES:
        rows.append((label, {s: 100 * refs[s][name]["combined"] for s in ("0", "1", "2")}, REFERENCE))
    fig, ax = plt.subplots(figsize=(3.45, 2.3))
    quiet(ax)
    for i, (label, vals, color) in enumerate(rows):
        mean = st.mean(vals.values())
        ax.barh(i, mean, 0.62, color=color, zorder=2)
        for s, v in vals.items():
            ax.plot(v, i + OFFSET[s], marker=MARKERS[s], markersize=3.8, color=INK, markeredgecolor="white",
                    markeredgewidth=0.4, linestyle="", zorder=3)
        ax.text(65, i, f"{mean:.1f}", va="center", ha="right", fontsize=7.5, color=INK)
    ax.text(65, -0.95, "Mean", va="center", ha="right", fontsize=7.5, color=MUTED)
    for edge in (0.5, 3.5, 5.5):
        ax.axhline(edge, color=RULE, linewidth=0.6)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.set_ylim(len(rows) - 0.5, -1.3)
    ax.set_xlim(0, 65)
    ax.set_xticks([0, 10, 20, 30, 40, 50])
    ax.set_xlabel("Combined accuracy on test (%)", labelpad=2)
    fig.subplots_adjust(left=0.4, right=0.975, top=0.9, bottom=0.14)
    seed_legend(fig, 1.0)
    fig.savefig(path, metadata={"CreationDate": None})
    plt.close(fig)


def paired(a, b):
    x = [load("merge", f"{a}.json")["seeds"][s]["test"]["combined"] * 100 for s in ("0", "1", "2")]
    y = [load("merge", f"{b}.json")["seeds"][s]["test"]["combined"] * 100 for s in ("0", "1", "2")]
    diff = [p - q for p, q in zip(x, y)]
    t, p = stats.ttest_rel(x, y)
    half = stats.t.ppf(0.975, len(diff) - 1) * st.stdev(diff) / len(diff) ** 0.5
    print(f"{a} vs {b}: mean gap {st.mean(diff):.2f} points, t = {t:.3f}, p = {p:.3f}, "
          f"95% interval {st.mean(diff) - half:.1f} to {st.mean(diff) + half:.1f}")


def main():
    os.makedirs(OUT, exist_ok=True)
    coefficient_maps(os.path.join(OUT, "coefficient_maps.pdf"))
    gate(os.path.join(OUT, "gate.pdf"))
    combined(os.path.join(OUT, "combined.pdf"))
    paired("component2", "depth_lines")
    paired("component3", "depth_blocks")


if __name__ == "__main__":
    main()
