"""Generate labeled, data-driven exhibits for the notebook and report."""

import json
from pathlib import Path
import textwrap

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
import numpy as np
import pandas as pd

from .penguins import CLASSES, load_data

INK = "#183241"
MUTED = "#496677"
TEAL = "#006D6A"
AMBER = "#A64827"
BLUE = "#526AC7"
GRID = "#DCE7EA"
PALE = "#ECF5F5"
COLORS = dict(zip(CLASSES, (BLUE, AMBER, TEAL)))


def draw(fig, path):
    fig.savefig(path, dpi=185, bbox_inches="tight", pad_inches=0.16, facecolor="white")
    plt.close(fig)


def tidy(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.set_axisbelow(True)


def eda(path):
    raw, _ = load_data()
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.2), layout="constrained")
    for species, subset in raw.groupby("species", sort=True):
        color = COLORS[species]
        axes[0].scatter(subset.bill_length_mm, subset.bill_depth_mm, s=19, alpha=.72,
                        label=species, color=color, linewidths=0)
    axes[0].set(xlabel="Длина клюва, мм", ylabel="Глубина клюва, мм")
    axes[0].legend(frameon=False, loc="best")
    axes[0].set_title("Геометрия клюва", loc="left")
    boxes = axes[1].boxplot([raw.loc[raw.species.eq(c), "flipper_length_mm"].dropna() for c in CLASSES],
                           tick_labels=CLASSES, patch_artist=True, widths=0.55,
                           medianprops={"color": "white", "linewidth": 2})
    for box, color in zip(boxes["boxes"], COLORS.values()):
        box.set(facecolor=color, edgecolor=color, alpha=0.85)
    axes[1].set(ylabel="Длина ласта, мм")
    axes[1].set_title("Распределение длины ласта", loc="left")
    axes[1].grid(axis="y", color=GRID, lw=0.6)
    for ax in axes:
        tidy(ax)
    draw(fig, path)


def comparison(scores, path):
    summary = scores.groupby("model").macro_f1.agg(["mean", "std"]).sort_values("mean")
    axis_min = min(.88, np.floor((summary["mean"] - summary["std"]).min() * 20) / 20 - .01)
    fig, ax = plt.subplots(figsize=(7.1, 3.5), layout="constrained")
    for i, (name, row) in enumerate(summary.iterrows()):
        highlight = name.startswith("Neural FCA")
        col = TEAL if highlight else BLUE
        ax.errorbar(row["mean"], i, xerr=row["std"], color=col, fmt="o", markersize=6,
                    ecolor=col, elinewidth=1.5, capsize=3)
        ax.text(1.015, i, f"{row['mean']:.3f}".replace(".", ","), color=col, va="center", fontsize=9)
    ax.set_yticks(range(len(summary)), summary.index.tolist())
    ax.set(xlabel="Macro-F1 на тестовых выборках", xlim=(axis_min, 1.055), ylim=(-.6, len(summary) - .4))
    ax.set_xticks([x for x in ax.get_xticks() if axis_min <= x <= 1.00001])
    ax.grid(axis="x", color=GRID, lw=.7)
    tidy(ax)
    draw(fig, path)


def budget_study(tuning, path):
    base = tuning[tuning.name.isin(["n04", "n10", "reference", "n30"])]
    result = base.groupby("budget")[["macro_f1", "train_coverage", "concept_count"]].agg(["mean", "std"])
    x = result.index.to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 2.85), layout="constrained")
    for ax, col, title, color in zip(axes, ["macro_f1", "train_coverage"],
                                     ["Macro-F1 на внутренней валидации", "Покрытие inner train"], [TEAL, AMBER]):
        mean, sd = result[(col, "mean")].to_numpy(), result[(col, "std")].to_numpy()
        ax.plot(x, mean, marker="o", color=color, linewidth=1.9)
        ax.fill_between(x, np.maximum(0, mean - sd), np.minimum(1, mean + sd), color=color, alpha=.14)
        ax.set(xlabel="Лимит числа понятий N", xticks=x)
        ax.set_ylim(min(.96, max(0, (mean - sd).min() - .02)), 1.015)
        lower = ax.get_ylim()[0]
        ax.set_yticks([y for y in ax.get_yticks() if lower <= y <= 1.00001])
        ax.set_title(title, fontsize=11, loc="left")
        ax.grid(axis="y", color=GRID, lw=.65)
        tidy(ax)
    draw(fig, path)


def learning_curves(curves, selected, path):
    fig, ax = plt.subplots(figsize=(7.5, 2.7), layout="constrained")
    names = list(dict.fromkeys(["reference", selected]))
    for name, color in zip(names, (TEAL, AMBER)):
        series = curves[(curves.seed == 35) & curves.name.eq(name)]
        ax.plot(series.epoch, series.train_log_loss, label=f"{name} · train", color=color)
        ax.plot(series.epoch, series.val_log_loss, label=f"{name} · validation", color=color, linestyle="--")
    ax.set(xlabel="Эпоха", ylabel="Log loss", yscale="log")
    ax.legend(frameon=False, loc="upper right", ncol=2, fontsize=8)
    ax.grid(axis="y", color=GRID, lw=.65)
    tidy(ax)
    draw(fig, path)


def confusion_plot(matrix, path):
    fig, ax = plt.subplots(figsize=(4.4, 3.6), layout="constrained")
    values = matrix.to_numpy()
    ax.imshow(values, cmap="GnBu", vmin=0)
    for (i, j), n in np.ndenumerate(values):
        ax.text(j, i, f"{n}", ha="center", va="center", fontsize=15, fontweight="bold",
                color="white" if n >= values.max() * .58 else INK)
    ax.set(xticks=range(len(CLASSES)), yticks=range(len(CLASSES)),
           xticklabels=CLASSES, yticklabels=CLASSES, xlabel="Предсказано", ylabel="Истинный класс")
    ax.tick_params(length=0, pad=5)
    ax.spines[:].set_visible(False)
    draw(fig, path)


def network_fragment(graph, example, path):
    nodes, edges = graph["nodes"], graph["edges"]
    indices = {n["label"]: i for i, n in enumerate(nodes)}
    keep = {indices[n] for n in [example["node"], example["predicted"], example["runner_up"]]}
    for trace in example["path"]:
        keep.update((indices[trace["source"]], indices[trace["destination"]]))
    internal = [e for e in edges if nodes[e["source"]]["type"] == "concept"
                and nodes[e["destination"]]["type"] == "concept"]
    if internal:
        adjacent = [e for e in internal if {e["source"], e["destination"]} & keep]
        bridge = max(adjacent or internal, key=lambda e: abs(e["trained"]))
        keep.update((bridge["source"], bridge["destination"]))
    for concept in sorted(idx for idx in keep if nodes[idx]["type"] == "concept"):
        direct = [e for e in edges if e["destination"] == concept and nodes[e["source"]]["type"] == "attribute"]
        if direct:
            keep.add(max(direct, key=lambda e: abs(e["trained"]))["source"])
    buckets = {}
    last = max(n.get("level", 0) for n in nodes) + 1
    for i in sorted(keep):
        node = nodes[i]
        layer = last if node["type"] == "class" else node.get("level", 0)
        buckets.setdefault(layer, []).append(i)
    columns = sorted(buckets)
    positions = {}
    for j, layer in enumerate(columns):
        basket = buckets[layer]
        for idx, y in zip(basket, np.linspace(0.82, 0.19, len(basket)) if len(basket) > 1 else [.51]):
            positions[idx] = (0.08 + j * 0.84 / (len(columns) - 1), y)

    fig, ax = plt.subplots(figsize=(9.0, 3.25))
    for edge in edges:
        a, b = edge["source"], edge["destination"]
        if a not in keep or b not in keep:
            continue
        x1, y1 = positions[a]
        x2, y2 = positions[b]
        color = TEAL if edge["trained"] >= 0 else AMBER
        ax.add_patch(FancyArrowPatch((x1 + .055, y1), (x2 - .060, y2), arrowstyle="-|>",
                                    color=color, alpha=.66, linewidth=.65 + min(abs(edge["trained"]), 3) * .55,
                                    mutation_scale=11, zorder=1, shrinkA=4, shrinkB=4))
    for idx, (x, y) in positions.items():
        node = nodes[idx]
        label = node["label"]
        if node["type"] == "concept":
            label += "\n" + "\n".join(textwrap.wrap(node["intent"], 21))
        elif node["type"] == "attribute":
            label = "\n".join(textwrap.wrap(label, 22))
        color = TEAL if idx == indices[example["node"]] else INK
        face = "#DCEFED" if node["type"] == "concept" else "#EFF4F9"
        ax.text(x, y, label, fontsize=8.3, color=color, ha="center", va="center",
                bbox={"boxstyle": "round,pad=.43", "fc": face, "ec": "white", "lw": 1.25}, zorder=3)
    for j, layer in enumerate(columns):
        title = "Бинарный вход" if layer == 0 else ("Класс" if layer == last else f"Слой понятий {layer}")
        ax.text(0.08 + j * 0.84 / (len(columns)-1), 1.01, title, ha="center",
                color=MUTED, fontweight="bold", fontsize=8.5)
    ax.legend(handles=[Line2D([0], [0], color=TEAL, label="Вес > 0"),
                       Line2D([0], [0], color=AMBER, label="Вес < 0")],
              loc="lower center", ncol=2, fontsize=8, frameon=False, bbox_to_anchor=(.5, -.11))
    ax.set(xlim=(-.05, 1.05), ylim=(.06, 1.10))
    ax.axis("off")
    draw(fig, path)


def render_figures(directory):
    directory = Path(directory)
    with plt.rc_context({"font.family": "DejaVu Sans", "axes.labelcolor": INK,
                         "axes.titlecolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                         "text.color": INK, "font.size": 9}):
        read = lambda name, **kwargs: pd.read_csv(directory / f"{name}.csv", **kwargs)
        meta = json.loads((directory / "reference.json").read_text())
        graph = json.loads((directory / "network.json").read_text())
        example = json.loads((directory / "examples.json").read_text())[0]
        eda(directory / "eda.png")
        comparison(read("metrics_test"), directory / "test_scores.png")
        budget_study(read("ablation_validation"), directory / "budget.png")
        learning_curves(read("train_curves"), meta["chosen"]["name"], directory / "learning.png")
        confusion_plot(read("confusion_seed35", index_col=0), directory / "confusion.png")
        network_fragment(graph, example, directory / "network_fragment.png")
