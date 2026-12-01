"""Export the Figure 3 numerical redraw from frozen table inputs."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUT = HERE / "rendered"
OUT.mkdir(exist_ok=True)

def read_rows(filename):
    with (DATA / filename).open(newline="") as handle:
        return list(csv.DictReader(handle))

models = read_rows("model_table1.csv")
paired = read_rows("paired_figure3.csv")
paired_by_name = {row["contrast"]: row for row in paired}
paired_order = [
    "150M − 8M",
    "650M linear − 8M",
    "150M − 650M linear",
    "ProtT5 − 650M linear",
    "650M MLP − 650M linear",
    "DIAMOND − 8M",
]
paired = [paired_by_name[name] for name in paired_order]

plt.rcParams.update({
    "font.family": "Liberation Sans",
    "font.size": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.linewidth": 0.65,
    "axes.edgecolor": "#7C8D99",
    "text.color": "#203346",
    "axes.labelcolor": "#203346",
    "xtick.color": "#465869",
    "ytick.color": "#203346",
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
})

fig = plt.figure(figsize=(6.45, 6.15))
absolute = fig.add_axes([0.30, 0.585, 0.245, 0.315])
gaps = fig.add_axes([0.64, 0.585, 0.33, 0.315])
paired_ax = fig.add_axes([0.30, 0.155, 0.37, 0.30])

def configure_axis(axis, count, limits, ticks, zero=False):
    axis.set(xlim=limits, xticks=ticks, ylim=(-0.5, count - 0.4), yticks=[])
    axis.tick_params(axis="x", length=2.5, pad=2)
    axis.set_axisbelow(True)
    axis.grid(axis="x", color="#DCE3E8", linewidth=0.5)
    if zero:
        axis.axvline(0, color="#53687A", linewidth=0.85, zorder=1)

def add_interval(axis, row, estimate, lower, upper, color, marker):
    value = float(row[estimate])
    low = float(row[lower])
    high = float(row[upper])
    axis.errorbar(
        value, row["_y"], xerr=[[value - low], [high - value]],
        fmt=marker, markersize=4, color=color, capsize=2,
        linewidth=1.05, markeredgewidth=0.75, zorder=4,
    )

def signed(value):
    return f"{float(value):+.4f}".replace("-", "−")

teal, blue = "#197E78", "#336394"
configure_axis(absolute, len(models), (0.065, 0.76), [0.1, 0.3, 0.5, 0.7])
configure_axis(gaps, len(models), (-0.12, 0.255), [-0.1, 0, 0.1, 0.2], zero=True)
for axis in (absolute, gaps):
    axis.axhline(5.5, color="#BFCBD4", linewidth=0.65, zorder=0)

fig.text(0.025, 0.96, "a   Absolute performance", fontsize=10, weight="bold")
fig.text(0.61, 0.96, "b   Architecture gap", fontsize=10, weight="bold")
absolute.legend(
    handles=[
        Line2D([], [], linestyle="none", marker="o", markersize=4.5,
               color=teal, label="Core SDUA"),
        Line2D([], [], linestyle="none", marker="s", markersize=4.2,
               color=blue, label="Seen reference"),
    ],
    loc="lower right", bbox_to_anchor=(1.02, 1.01), ncol=2,
    frameon=False, handlelength=0.65, handletextpad=0.35,
    columnspacing=0.8, borderaxespad=0,
)

for index, row in enumerate(models):
    y = len(models) - 1 - index
    absolute.text(
        -0.045, y, row["model"], transform=absolute.get_yaxis_transform(),
        va="center", ha="right",
    )
    core = float(row["weighted_core"])
    seen = float(row["weighted_seen"])
    absolute.plot([core, seen], [y, y], color="#B5C4CE", linewidth=1.2)
    absolute.plot(core, y, "o", markersize=4.4, color=teal)
    absolute.plot(seen, y, "s", markersize=4.0, color=blue)

    row["_y"] = y
    add_interval(gaps, row, "gap", "low", "high", "#516B83", "o")
    if row["role"] in ("Confirmatory", "Corroborating"):
        label = "Confirmatory" if row["role"] == "Confirmatory" else "Corroborating"
        gaps.text(
            0.082, y + 0.20, label, fontsize=7, va="bottom", ha="center",
            color="#294C62", bbox={"facecolor": "white", "edgecolor": "none", "pad": 0},
        )

absolute.set_xlabel("Weighted mean per-protein AP")
gaps.set_xlabel("AP gap (seen − SDUA)")
gaps.text(0.5, 1.035, "Nominal two-sided 95% CI", transform=gaps.transAxes,
          ha="center", color="#495B6A")

fig.text(0.025, 0.49, "c   Paired changes in the architecture gap",
         fontsize=10, weight="bold")
paired_ax.set(
    xlim=(-0.135, 0.135),
    xticks=[-0.12, -0.06, 0, 0.06, 0.12],
    ylim=(-0.5, len(paired) - 0.4),
    yticks=[],
)
paired_ax.axvline(0, color="#53687A", linewidth=0.85, zorder=1)
paired_ax.grid(axis="x", color="#DCE3E8", linewidth=0.5)
paired_ax.set_axisbelow(True)
paired_ax.tick_params(axis="x", length=2.5, pad=2)
paired_ax.axhline(2.5, color="#BFCBD4", linewidth=0.65, zorder=0)
paired_ax.axhline(0.5, color="#BFCBD4", linewidth=0.65, zorder=0)

pair_styles = {
    "ESM2 model size": ("#516B83", "o"),
    "Encoder family": ("#715589", "D"),
    "Classifier head": ("#A04B64", "P"),
    "Homology transfer": ("#936B37", "^"),
}
pair_category = {
    "150M − 8M": "ESM2 model size",
    "650M linear − 8M": "ESM2 model size",
    "150M − 650M linear": "ESM2 model size",
    "ProtT5 − 650M linear": "Encoder family",
    "650M MLP − 650M linear": "Classifier head",
    "DIAMOND − 8M": "Homology transfer",
}

for index, row in enumerate(paired):
    y = len(paired) - 1 - index
    row["_y"] = y
    category = pair_category[row["contrast"]]
    color, marker = pair_styles[category]
    add_interval(paired_ax, row, "gap", "gap_low", "gap_high", color, marker)
    paired_ax.text(
        -0.035, y, row["contrast"], transform=paired_ax.get_yaxis_transform(),
        ha="right", va="center",
    )
    value = f'{signed(row["gap"])} [{signed(row["gap_low"])}, {signed(row["gap_high"])}]'
    paired_ax.text(1.10, y, value, transform=paired_ax.get_yaxis_transform(),
                   va="center", fontsize=7.5)

paired_ax.set_xlabel("Paired change in the seen − SDUA gap (first minus second)")
paired_ax.text(1.10, 1.035, "Estimate [nominal 95% CI]",
               transform=paired_ax.transAxes, fontsize=7.5, weight="bold")
fig.legend(
    handles=[
        Line2D([], [], linestyle="none", marker=pair_styles[name][1],
               markersize=4.5, color=pair_styles[name][0], label=name)
        for name in pair_styles
    ],
    loc="lower center", bbox_to_anchor=(0.53, 0.025), ncol=4,
    frameon=False, handlelength=0.65, handletextpad=0.4,
    columnspacing=1.1, fontsize=7.2, title="Comparison type (panel c)",
)

fig.savefig(OUT / "Figure3_model_and_paired_comparisons.svg",
            facecolor="white", metadata={"Title": "Figure 3 numerical redraw"})
fig.savefig(OUT / "Figure3_model_and_paired_comparisons.png",
            dpi=320, facecolor="white")
