"""Plot the final resolution pilot and audited study JSON using only aggregate scores."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.ticker import MaxNLocator


BLUE, ORANGE, GRAY = "#17688C", "#AE4E16", "#526170"


def set_style():
    installed = {font.name for font in font_manager.fontManager.ttflist}
    cjk = next((name for name in ("Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC",
                                  "PingFang SC", "SimHei") if name in installed), None)
    plt.rcParams.update({
        "font.family": cjk or "DejaVu Sans", "font.size": 10, "axes.unicode_minus": False,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#A8B1B9",
        "axes.titlepad": 14, "axes.axisbelow": True, "axes.labelcolor": "#263746",
        "xtick.color": "#374754", "ytick.color": "#374754", "legend.frameon": False,
    })
    return lambda zh, en: zh if cjk else en


def score_axis(axis, values):
    low, high = min(values), max(values)
    span = max(high - low, .05)
    mid = (high + low) / 2
    axis.set_ylim(max(-.015, mid - .85 * span), min(1.015, mid + .85 * span))
    axis.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
    axis.grid(axis="y", color="#D8DEE2", linewidth=.7)


def plot_results(resolution, study, out, tr):
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.8, 4.5), layout="constrained")
    sizes = sorted(map(int, resolution["per_size"]))
    metrics = [resolution["per_size"][str(size)]["metrics"] for size in sizes]
    focus = [sum(m["per_class_recall"][key] for key in ("undamaged", "EF0")) / 2 for m in metrics]
    macro = [m["macro_f1"] for m in metrics]
    choice = resolution["resolution_selection"]["recommended_size"]
    x = list(range(len(sizes)))
    left.plot(x, focus, "o-", ms=8, mfc="white", mew=1.5, color=BLUE,
              label=tr("无损与 EF0 的平均召回率", "Mean recall, undamaged and EF0"))
    left.plot(x, macro, "D--", ms=4.5, color=ORANGE, label=tr("五类宏平均 F1", "Five-class macro F1"))
    for i, (a, b) in enumerate(zip(focus, macro)):
        for value, dy, color in ((a, 8 if a >= b else -15, BLUE), (b, -15 if a >= b else 8, ORANGE)):
            left.annotate(f"{value:.3f}", (i, value), xytext=(0, dy), textcoords="offset points",
                          ha="center", fontsize=8, color=color)
    ticks = [f"{s}\n" + tr("建议档", "recommended") if s == choice else str(s) for s in sizes]
    left.set(xticks=x, xticklabels=ticks, xlabel=tr("输入边长（像素）", "Input side length (pixels)"),
             title=tr("开发集上的分辨率对照", "Resolution comparison on the diagnosis set"))
    left.set_xlim(-.35, max(x) + .35)
    score_axis(left, focus + macro)
    left.legend(loc="upper center", bbox_to_anchor=(.5, -.27), fontsize=8, ncol=2)

    held = study["held_out"]
    initial = held["initial"]["macro_f1"]
    right.axhline(initial, color=GRAY, ls=":", lw=1.5,
                  label=tr("初始指引", "Initial rule") + f" {initial:.3f}")
    points = []
    for i, seed in enumerate(study["seeds"]):
        blind = held[f"blind-{seed}"]["macro_f1"]
        feedback = held[f"feedback-{seed}"]["macro_f1"]
        points.extend((blind, feedback))
        right.plot([i - .17, i + .17], [blind, feedback], color="#99A5AC", lw=1.7)
        for offset, value, marker, color, name in (
            (-.17, blind, "o", BLUE, tr("盲改", "Blind")),
            (.17, feedback, "D", ORANGE, tr("错例反馈", "Error feedback")),
        ):
            right.plot(i + offset, value, marker=marker, ms=6.5, color=color,
                       linestyle="none", label=name if i == 0 else None)
            right.annotate(f"{value:.3f}", (i + offset, value), xytext=(0, 8 if offset > 0 else -15),
                           textcoords="offset points", ha="center", fontsize=8, color=color,
                           bbox={"facecolor": "white", "edgecolor": "none", "pad": .4})
    right.set(xticks=range(len(study["seeds"])), xticklabels=study["seeds"],
              xlabel=tr("随机种子", "Random seed"), ylabel=tr("五类宏平均 F1", "Five-class macro F1"),
              title=tr("独立测试集上的配对结果", "Paired results on the held-out test set"))
    right.set_xlim(-.5, len(study["seeds"]) - .5)
    score_axis(right, points + [initial])
    right.legend(loc="upper center", bbox_to_anchor=(.5, -.27), fontsize=8, ncol=3)
    fig.savefig(out / "study_results.png", dpi=240)
    plt.close(fig)


def plot_selection(study, out, tr):
    seeds = study["seeds"]
    fig, axes = plt.subplots(1, len(seeds), figsize=(3.4 * len(seeds) + .7, 3.7),
                             sharey=True, squeeze=False, layout="constrained")
    values = []
    for ax, seed in zip(axes[0], seeds):
        ticks = set()
        for mode, style, color, name, ms in (
            ("blind", "o-", BLUE, tr("盲改", "Blind"), 8.5),
            ("feedback", "D--", ORANGE, tr("错例反馈", "Error feedback"), 4.5),
        ):
            run = study["search"][f"{mode}-{seed}"]
            x = [0] + [r["round"] for r in run["rounds"]]
            y = [run["initial_selection_macro_f1"]] + [r["selection_after"] for r in run["rounds"]]
            ticks.update(x)
            values.extend(y)
            ax.plot(x, y, style, color=color, ms=ms, mfc="white" if mode == "blind" else color,
                    mew=1.4, linewidth=1.7, label=name)
        ax.set(xticks=sorted(ticks), title=tr("种子", "Seed") + f" {seed}",
               xlabel=tr("迭代轮次", "Iteration"))
    for ax in axes[0]:
        score_axis(ax, values)
    axes[0, 0].set_ylabel(tr("选优集宏平均 F1", "Selection-set macro F1"))
    fig.suptitle(tr("各轮保留指引在选优集上的表现", "Selection scores of the retained rules"))
    axes[0, len(seeds) // 2].legend(loc="upper center", bbox_to_anchor=(.5, -.23), ncol=2, fontsize=9)
    fig.savefig(out / "selection_curves.png", dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resolution", type=Path, required=True, help="Final resolution summary.json")
    parser.add_argument("--study", type=Path, required=True, help="JSON produced by study_report.py")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for both PNGs")
    args = parser.parse_args()
    resolution = json.loads(args.resolution.read_text(encoding="utf-8-sig"))
    study = json.loads(args.study.read_text(encoding="utf-8-sig"))
    args.out.mkdir(parents=True, exist_ok=True)
    translate = set_style()
    plot_results(resolution, study, args.out, translate)
    plot_selection(study, args.out, translate)
