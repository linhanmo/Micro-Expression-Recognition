"""Compare the saved evaluations without touching any training or prediction file."""

import os
from pathlib import Path

import pandas as pd

from .common import REPORTS, ROOT, atomic_path, digest, read_json, save_csv
from .evaluate import PAIRS


def verify_reports(folder):
    for root, file in [
        (folder, "loso_receipt.json"),
        (folder, "partb_receipt.json"),
        (folder / "analysis", "receipt.json"),
    ]:
        records = read_json(root / file)
        if not all(digest(root / k) == v for k, v in records["files"].items()):
            raise ValueError(f"Changed results in {root / file}")


def paired_predictions(frame):
    paired = frame.pivot(
        index=["sample_id", "seed", "target"], columns="experiment", values="correct"
    ).reset_index()
    if paired.isna().any().any():
        raise ValueError("Unpaired model predictions")
    output = []
    for name, ref in PAIRS:
        for seed, block in paired.groupby("seed"):
            delta = block[name] - block[ref]
            counts = delta.groupby(block["target"]).sum()
            output.append(
                {
                    "comparison": name + "-" + ref,
                    "seed": int(seed),
                    "clips": len(block),
                    "corrected": int((delta > 0).sum()),
                    "new_errors": int((delta < 0).sum()),
                    "net_correct": int(delta.sum()),
                    **{
                        "net_" + label: int(counts[i])
                        for i, label in enumerate(["positive", "negative", "surprise"])
                    },
                }
            )
    return output


def plot_effects(folder, inputs):
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/mpl"))
    from matplotlib import rc_context
    from matplotlib.figure import Figure
    from matplotlib.font_manager import FontProperties
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter

    path = Path("C:/Windows/Fonts/msyh.ttc")
    zh = path.exists()
    font = FontProperties(fname=path).get_name() if zh else "DejaVu Sans"
    seeds = sorted(inputs["loso"].seed.unique())
    colors = ["#1765a4", "#bb5300", "#178272"]
    names = {"loso": "CASME II  ·  LOSO", "partb": "CAS(ME)²  ·  Part B"}
    models = [a + "-" + b for a, b in PAIRS]
    with rc_context(
        {
            "font.family": font,
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "svg.fonttype": "path",
        }
    ):
        fig = Figure(figsize=(12.6, 7.6), facecolor="white")
        axes = fig.subplots(2, 2)
        fig.subplots_adjust(
            left=0.135, right=0.935, bottom=0.122, top=0.80, wspace=0.30, hspace=0.40
        )
        fig.text(
            0.047,
            0.938,
            "四组消融对照的同种子差值" if zh else "Paired differences by training seed",
            fontsize=19,
            fontweight="bold",
            color="#19314c",
        )
        fig.text(
            0.047,
            0.883,
            "以百分点计。正值表示前一个模型得分更高。"
            if zh
            else "Percentage points. Positive favours the first model.",
            fontsize=11,
            color="#50637b",
        )
        fig.legend(
            handles=[
                Line2D([], [], ls="", marker=marker, color=c, markersize=7, label=str(seed))
                for c, seed, marker in zip(colors, seeds, ["o", "s", "^"], strict=True)
            ]
            + [Line2D([], [], marker="D", color="#182b43", ls="", label="均值" if zh else "Mean")],
            loc="upper right",
            bbox_to_anchor=(0.965, 0.968),
            ncol=4,
            frameon=False,
            fontsize=11,
            handlelength=1.0,
            columnspacing=1.3,
        )
        for row, domain in enumerate(("loso", "partb")):
            for col, k in enumerate(("uf1", "uar")):
                ax = axes[row, col]
                df = inputs[domain]
                ax.set_title(
                    names[domain] + "    /    Δ" + k.upper(),
                    fontsize=12.5,
                    loc="left",
                    pad=11,
                    fontweight="bold",
                    color="#19314c",
                )
                for i, m in enumerate(models):
                    vals = (
                        df.loc[df.comparison == m].set_index("seed").loc[seeds, k].to_numpy() * 100
                    )
                    y = 3 - i
                    ax.plot([vals.min(), vals.max()], [y, y], lw=1.35, color="#b7c8d6", zorder=1)
                    for v, c, marker, dist in zip(
                        vals, colors, ["o", "s", "^"], [-0.12, 0.12, -0.12], strict=True
                    ):
                        ax.scatter(
                            v,
                            y + dist,
                            marker=marker,
                            s=40,
                            color=c,
                            edgecolor="white",
                            linewidth=0.55,
                            zorder=3,
                        )
                    ax.scatter(
                        vals.mean(),
                        y,
                        marker="D",
                        s=44,
                        color="#182b43",
                        edgecolor="white",
                        linewidth=0.5,
                        zorder=4,
                    )
                    ax.text(
                        18.5,
                        y,
                        f"{vals.mean():+.2f}",
                        ha="left",
                        va="center",
                        fontsize=10,
                        color="#182b43",
                        fontweight="bold",
                        clip_on=False,
                    )
                ax.set_yticks([3, 2, 1, 0], [m.replace("-", " − ") for m in models])
                ax.set_ylim(-0.46, 3.46)
                ax.set_xlim(-14, 18)
                ax.set_xticks([-10, -5, 0, 5, 10, 15])
                ax.xaxis.set_major_formatter(
                    FuncFormatter(lambda v, _: "0" if v == 0 else f"{v:+.0f}")
                )
                ax.set_axisbelow(True)
                ax.grid(axis="x", lw=0.6, color="#d7e1ec")
                ax.axvline(0, lw=1.25, color="#54677b", zorder=0)
                ax.spines[:].set_visible(False)
                ax.tick_params(length=0, pad=6, labelcolor="#384e66", labelsize=10)
        fig.text(
            0.047,
            0.025,
            "圆点、方块和三角形为各训练种子的配对结果。横线连接最小值与最大值，菱形及右侧数字为均值。"
            if zh
            else "Line: range of three paired differences. Diamond and label: mean.",
            fontsize=10,
            color="#50637b",
        )
        for suffix in ("png", "svg"):
            with atomic_path(folder / f"p5_paired.{suffix}") as tmp:
                fig.savefig(tmp, format=suffix, dpi=180)


def compare(folder=REPORTS):
    verify_reports(folder)
    pairs = {}
    changes = []
    for tag in ["loso", "partb"]:
        pairs[tag] = pd.read_csv(folder / f"{tag}_paired.csv")
        predictions = pd.read_csv(folder / f"{tag}_predictions.csv")
        changes.extend({"dataset": tag, **r} for r in paired_predictions(predictions))
    save_csv(folder / "p5_changes.csv", changes)
    plot_effects(folder, pairs)
    print("Paired comparisons:", folder / "p5_paired.png")
