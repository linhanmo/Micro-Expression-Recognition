"""Build P6 analysis from archived measurements and verified P4/P5 summaries."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from .benchmark import CFG, OUT, RUN, check_trials
from .common import (
    MANIFESTS,
    REPORTS,
    ROOT,
    atomic_path,
    digest,
    read_csv,
    read_json,
    save_csv,
    save_json,
)
from .compare import verify_reports
from .runtime import STAGES, clip_from_row

MODELS = ("E0", "E3")
FIGDIR = REPORTS / "figures"


def quantiles(values):
    data = np.asarray(values, dtype=float)
    if not len(data) or not np.isfinite(data).all():
        raise ValueError("Expected a nonempty, finite sample")
    q = np.percentile(data, [5, 25, 50, 75, 95], method="linear")
    return {
        "n": len(data),
        "mean_ms": float(data.mean()),
        "p05_ms": float(q[0]),
        "q1_ms": float(q[1]),
        "median_ms": float(q[2]),
        "q3_ms": float(q[3]),
        "p95_ms": float(q[4]),
    }


def summarize(pipeline, network, specs):
    summary = []
    stages = []
    paired = []
    for m in MODELS:
        timings = pipeline.loc[pipeline.model == m]
        speed = network.loc[network.model == m, "network_ms"]
        net = quantiles(speed)
        total = quantiles(timings.total_ms)
        s = specs[m]
        summary.append(
            {
                "model": m,
                "parameters": s["parameters"],
                "macs": s["macs"],
                "weights_bytes": s["weights_bytes"],
                "weights_kib": s["weights_bytes"] / 1024,
                "tensor_bytes": s["tensor_bytes"],
                "peak_mib": s["peak_rss_bytes"] / 1024**2,
                "warm_mib": s["warm_rss_bytes"] / 1024**2,
                **{"network_" + k: v for k, v in net.items()},
                **{"total_" + k: v for k, v in total.items()},
            }
        )
        for key, label in STAGES.items():
            values = timings[key + "_ms"]
            stages.append(
                {
                    "model": m,
                    "stage": key,
                    "name": label,
                    **quantiles(values),
                    "share": float(values.sum() / timings.total_ms.sum()),
                }
            )
    for data, k, fields in [
        (pipeline, "total_ms", ["sample_id", "round"]),
        (network, "network_ms", ["sample_id", "round", "call"]),
    ]:
        vals = data.pivot(index=fields, columns="model", values=k)
        if vals.isnull().any().any():
            raise ValueError("Missing E0/E3 pair")
        paired.append({"scope": k, "comparison": "E3-E0", **quantiles(vals.E3 - vals.E0)})
    return summary, stages, paired


def load_measurements():
    tag = read_json(RUN / "latest.json")
    directory = RUN / tag["id"]
    if not all(
        (directory / f).is_file() and digest(directory / f) == v for f, v in tag["files"].items()
    ):
        raise ValueError("A recorded benchmark file is missing or has changed")
    info = read_json(directory / "environment.json")
    if info["parameters"] != CFG or info["id"] != tag["id"]:
        raise ValueError("Project settings differ from measured P6 protocol")
    if (
        info["refit_id"] != read_json(REPORTS / "partb_receipt.json")["refit"]
        or info["p4_id"] != read_json(REPORTS / "loso_receipt.json")["protocol_id"]
    ):
        raise ValueError("Inconsistent P4/P5 input versions")
    if digest(MANIFESTS / "partb_inputs.csv") != info["manifest_sha256"]:
        raise ValueError("Input manifest changed")
    for m, record in info["models"].items():
        if (directory / (m + ".pt")).stat().st_size != record["weights_bytes"] or record[
            "weights_sha256"
        ] != tag["files"][m + ".pt"]:
            raise ValueError("Serialized model size or digest mismatch")
        if record["macs"] != sum(record["mac_components"].values()):
            raise ValueError("Inconsistent MAC count")
        if info["affinity"] is not None and record["affinity"] != [info["affinity"]]:
            raise ValueError("CPU affinity mismatch")
    clips = [clip_from_row(r) for r in read_csv(MANIFESTS / "partb_inputs.csv")]
    pipeline, network = (read_csv(directory / f) for f in ["pipeline.csv", "network.csv"])
    error = check_trials(pipeline, network, info["models"], clips)
    np.testing.assert_allclose(error, info["max_error"], atol=1e-12)
    p = pd.read_csv(directory / "pipeline.csv")
    n = pd.read_csv(directory / "network.csv")
    if (
        p.groupby(["round", "position"]).sample_id.nunique().max() != 1
        or p.duplicated(["model", "round", "position"]).any()
    ):
        raise ValueError("Input orders differ")
    if n.duplicated(["model", "round", "call", "sample_id"]).any() or set(p.seed) != {CFG["seed"]}:
        raise ValueError("Duplicate network trials or mixed seeds")
    return info, p, n


def save_fig(figure, name):
    for ext in ("svg", "png"):
        with atomic_path(FIGDIR / (name + "." + ext)) as tmp:
            figure.savefig(
                tmp, format=ext, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.14
            )


def figures(p, n, stages, performance):
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/mpl"))
    from matplotlib import rc_context
    from matplotlib.figure import Figure
    from matplotlib.font_manager import FontProperties
    from matplotlib.lines import Line2D
    from matplotlib.ticker import PercentFormatter

    font_path = Path("C:/Windows/Fonts/msyh.ttc")
    if not font_path.is_file():
        font_path = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    family = FontProperties(fname=font_path).get_name() if font_path.is_file() else "sans-serif"
    ink = "#1c354c"
    muted = "#486075"
    colors = ["#446a98", "#007c72"]
    grid = "#dbe4eb"

    def setup(ax):
        ax.tick_params(colors=muted, length=0, pad=6, labelsize=10)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)

    with rc_context(
        {
            "font.family": family,
            "axes.unicode_minus": False,
            "svg.fonttype": "path",
            "text.color": ink,
            "axes.labelcolor": muted,
        }
    ):
        # Empirical distribution from raw calls; axes deliberately have separate ranges.
        fig = Figure(figsize=(11.8, 4.6))
        axes = fig.subplots(1, 2)
        fig.subplots_adjust(left=0.07, right=0.969, top=0.81, bottom=0.18, wspace=0.24)
        for i, (data, k, label) in enumerate(
            [(n, "network_ms", "(a)  独立网络前向"), (p, "total_ms", "(b)  完整片段识别")]
        ):
            ax = axes[i]
            setup(ax)
            ax.grid(color=grid, lw=0.65)
            ax.set_title(label, fontsize=14, loc="left", pad=12, color=ink)
            for model, col in zip(MODELS, colors, strict=True):
                x = np.sort(data.loc[data.model == model, k])
                q = np.arange(1, len(x) + 1) / len(x)
                ax.step(
                    x,
                    q,
                    where="post",
                    color=col,
                    lw=1.9,
                    ls="-" if model == "E3" else "--",
                    label=model,
                )
                ax.scatter(
                    np.percentile(x, [50, 95]),
                    [0.5, 0.95],
                    s=30,
                    edgecolors="white",
                    linewidth=0.6,
                    color=col,
                    zorder=4,
                )
            ax.set_ylim(0, 1.025)
            ax.set_yticks([0, 0.25, 0.5, 0.75, 0.95])
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.set_xlim(0, np.ceil(data[k].max() * 1.03 * 10) / 10)
            ax.set_xlabel("耗时（ms）", fontsize=11, labelpad=7)
            if not i:
                ax.set_ylabel("累计比例", fontsize=11)
            ax.legend(frameon=False, loc="lower right", fontsize=10)
        save_fig(fig, "p6_latency")

        fig = Figure(figsize=(11.8, 4.6))
        ax = fig.subplots()
        fig.subplots_adjust(left=0.08, right=0.94, top=0.73, bottom=0.16)
        setup(ax)
        ax.grid(axis="x", color=grid, lw=0.7)
        parts = [
            ("帧读取", ["read"], "#93b2c9"),
            ("人脸对齐", ["align"], "#426a9a"),
            ("运动估计", ["motion"], "#047b73"),
            ("网络前向", ["forward"], "#d29a45"),
            ("标准化与输出", ["normalize", "output"], "#634783"),
        ]
        stage_df = pd.DataFrame(stages)
        for y, m in enumerate(MODELS):
            base = 0.0
            for title, keys, color in parts:
                val = stage_df[(stage_df.model == m) & stage_df.stage.isin(keys)].mean_ms.sum()
                ax.barh(
                    1 - y, val, left=base, height=0.5, color=color, label=title if y == 0 else None
                )
                if val > 3:
                    ax.text(
                        base + val / 2,
                        1 - y,
                        f"{val:.2f}",
                        ha="center",
                        va="center",
                        color="white" if base else "#122d4a",
                        fontsize=11,
                        fontweight="bold",
                    )
                base += val
            ax.text(
                base + 0.65, 1 - y, f"{base:.2f} ms", ha="left", va="center", color=ink, fontsize=11
            )
        ax.set_ylim(-0.6, 1.6)
        ax.set_xlim(0, p.groupby("model").total_ms.mean().max() * 1.18)
        ax.set_yticks([1, 0], ["E0", "E3"])
        ax.set_xlabel("各阶段平均耗时（ms）", fontsize=11, labelpad=8)
        ax.legend(frameon=False, ncol=5, loc="lower left", bbox_to_anchor=(0, 1.045), fontsize=10)
        save_fig(fig, "p6_stages")

        fig = Figure(figsize=(11.8, 4.9))
        axes = fig.subplots(1, 2)
        fig.subplots_adjust(left=0.085, right=0.975, wspace=0.28, top=0.80, bottom=0.17)
        for ax, domain, title in zip(
            axes,
            ["loso", "partb"],
            ["(a)  CASME II 留一受试者验证", "(b)  CAS(ME)² Part B 跨库验证"],
            strict=True,
        ):
            setup(ax)
            ax.set_title(title, loc="left", pad=14, fontsize=13, color=ink)
            ax.grid(axis="x", color=grid, lw=0.6)
            for i, k in enumerate(["uf1", "uar"]):
                vals = np.array([r[domain + "_" + k + "_mean"] for r in performance]) * 100
                sd = np.array([r[domain + "_" + k + "_std"] for r in performance]) * 100
                ys = np.array([3, 2, 1, 0]) + (0.125 if i == 0 else -0.125)
                ax.errorbar(
                    vals,
                    ys,
                    xerr=sd,
                    fmt="o" if not i else "s",
                    markersize=6,
                    color=colors[i],
                    lw=1.35,
                    capsize=3,
                    label=k.upper(),
                )
            ax.set_yticks([3, 2, 1, 0], ["E0", "E1", "E2", "E3"])
            ax.set_ylim(-0.5, 3.5)
            ax.set_xlim(40, 75)
            ax.set_xlabel("均值 ± 种子间样本标准差（%）", labelpad=9)
        fig.legend(
            handles=[
                Line2D([], [], marker=shape, lw=1.4, color=color, label=k)
                for k, shape, color in zip(["UF1", "UAR"], ["o", "s"], colors, strict=True)
            ],
            ncol=2,
            loc="upper right",
            bbox_to_anchor=(0.99, 1),
            frameon=False,
        )
        save_fig(fig, "p6_recognition")


def benchmark_report(info, summary, stages, paired):
    a, b = summary
    n = info["samples"]
    cfg = info["parameters"]
    m = cfg["rounds"]
    t = cfg["network_calls_per_clip"]
    diff = b["total_median_ms"] - a["total_median_ms"]
    major = sum(
        r["share"] for r in stages if r["model"] == "E3" and r["stage"] in ("motion", "align")
    )
    raw = "../../runs/benchmark/" + info["id"]
    lines = [
        "# E0 与 E3 的 CPU 识别开销",
        "",
        f"E3 单次网络前向中位数为 {b['network_median_ms']:.3f} ms。从两张原始 JPEG 读取至类别输出，中位数为 {b['total_median_ms']:.2f} ms，P95 为 {b['total_p95_ms']:.2f} ms。两组完整流程中位数相差 {diff:+.3f} ms（E3 − E0）。E3 的对齐与运动估计合计占总耗时的 {major:.2%}。",
        "",
        "## 测量条件",
        "",
        f"- 硬件：{info['cpu']}，逻辑处理器 {info['affinity']}。两个独立子进程绑定同一逻辑处理器，按片段交替执行；每对轮次交换先后顺序。",
        f"- 软件：Python {info['python']}、PyTorch {info['versions']['torch']} CPU 后端、OpenCV {info['versions']['opencv-contrib-python']}、MediaPipe {info['versions']['mediapipe']}。PyTorch 算子线程、线程间并行度与 OpenCV 线程均为 1，FP32，批量 1。",
        f"- 模型：以 CASME II 的 118 段重训并冻结 E0、E3，均使用种子 {cfg['seed']}。单独加载各自的归一化参数。",
        f"- 输入：CAS(ME)² Part B 的 {n} 个片段，给定两帧文件路径，图像分辨率 640 × 480。每个模型预热 {cfg['warmup_clips']} 次，随后测 {m} 轮，共 {n * m} 次完整推理。每次推理后用刚生成的标准化输入单独调用网络 {t} 次，每模型共 {n * m * t} 次。",
        "- 完整流程从访问帧文件开始，重新解码、对齐并计算 TV-L1 与应变，至输出概率和类别结束。不含等待事件、选择关键帧、加载模型和绘图。采用系统正常文件缓存，不复用预计算运动图。视频顺序解码成本另随片段和帧号变化。",
        "",
        "## 模型与完整进程",
        "",
        "| 指标 | E0 | E3 | E3 − E0 |",
        "| --- | ---: | ---: | ---: |",
    ]
    for label, k, fmt in [
        ("可训练参数", "parameters", ",d"),
        ("网络乘加数（MAC）", "macs", ",d"),
        ("权重文件（KiB）", "weights_kib", ".2f"),
        ("进程峰值工作集（MiB）", "peak_mib", ".2f"),
        ("独立前向 P50（ms）", "network_median_ms", ".3f"),
        ("独立前向 P95（ms）", "network_p95_ms", ".3f"),
        ("完整流程 P50（ms）", "total_median_ms", ".3f"),
        ("完整流程 P95（ms）", "total_p95_ms", ".3f"),
    ]:
        lines.append(f"| {label} | {a[k]:{fmt}} | {b[k]:{fmt}} | {b[k] - a[k]:+{fmt}} |")
    lines += [
        "",
        f"权重按相同 PyTorch `state_dict` 格式保存，含批归一化缓冲区及 E3 固定掩膜。纯张量占用分别为 {a['tensor_bytes']:,} 和 {b['tensor_bytes']:,} 字节。两组共用的 Face Landmarker 文件为 {info['landmarker_bytes'] / 2**20:.2f} MiB，另计。峰值为各自进程从启动到采样结束的 Windows 峰值工作集，包含解释器、依赖库、关键点提取器、光流和识别网络。",
        "",
        "MAC 采用点积口径，一次乘加计 1。卷积和线性层按实际调用次数计算，另计类别注意力的通道点积、四区稠密汇聚、区域打分和加权求和。偏置、逐元素操作、池化比较、非线性和预处理不计入 MAC。",
        "",
        "| MAC 分项 | E0 | E3 |",
        "| --- | ---: | ---: |",
    ]
    for name, label in [
        ("conv", "卷积（包括循环块的两次调用）"),
        ("linear", "全脸及区域分类层"),
        ("class_attention", "类别注意力点积"),
        ("region_pool", "区域汇聚"),
        ("region_scoring", "共享打分"),
        ("region_fusion", "加权求和"),
    ]:
        values = [info["models"][m]["mac_components"][name] for m in MODELS]
        lines.append(f"| {label} | {values[0]:,} | {values[1]:,} |")
    lines += [
        "",
        "## 单片段耗时",
        "",
        f"独立前向中位数相差 {b['network_median_ms'] - a['network_median_ms']:+.3f} ms。完整流程先在相同轮次、相同片段上做差，再取中位数，得到 {paired[0]['median_ms']:+.3f} ms；配对差的四分位区间为 [{paired[0]['q1_ms']:+.3f}, {paired[0]['q3_ms']:+.3f}] ms。该统计量与两组中位数之差采用不同的运算顺序。",
        "",
        "![时延累计分布](../figures/p6_latency.png)",
        "",
        "表中阶段耗时来自完整流程，包含切换阶段的开销。中位数和 P95 分别从各列计算；占比按该阶段总时间除以全部片段总时间计算。",
        "",
        "| 阶段 | E0 均值 | E3 均值 | E0 中位数 | E3 中位数 | E0 P95 | E3 P95 | E3 占比 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, label in STAGES.items():
        s0, s3 = [r for r in stages if r["stage"] == key]
        lines.append(
            f"| {label} | {s0['mean_ms']:.3f} | {s3['mean_ms']:.3f} | {s0['median_ms']:.3f} | {s3['median_ms']:.3f} | {s0['p95_ms']:.3f} | {s3['p95_ms']:.3f} | {s3['share']:.2%} |"
        )
    lines += [
        "",
        "![阶段耗时，单位毫秒](../figures/p6_stages.png)",
        "",
        f"共 {2 * m * n} 次完整输出与 P5 同权重预测逐条对照，类别全部一致，概率和区域权重的最大绝对误差为 {info['max_error']:.2e}。",
        "",
        f"[测量环境]({raw}/environment.json) · [完整逐次计时]({raw}/pipeline.csv) · [网络逐次计时]({raw}/network.csv) · [统计表](cost.csv) · [阶段表](stages.csv) · [配对差](paired.csv)",
    ]
    return "\n".join(lines) + "\n"


def performance_table():
    data = []
    for tag in ("loso", "partb"):
        frame = pd.read_csv(REPORTS / f"{tag}_summary.csv").set_index("experiment")
        data.append(frame.add_prefix(tag + "_"))
    table = pd.concat(data, axis=1).loc[["E0", "E1", "E2", "E3"]]
    if table.isna().any().any():
        raise ValueError("Incomplete P4/P5 metrics")
    return table.reset_index().to_dict("records")


def material(info, cost, stages, tables):
    a, b = cost
    delta = {
        tag: pd.read_csv(REPORTS / f"{tag}_deltas.csv").set_index("comparison")
        for tag in ("loso", "partb")
    }
    mech = pd.read_csv(REPORTS / "analysis/mechanisms.csv")
    mech = mech[mech.group == "all"].set_index("metric")
    evidence = mech.loc["excess"]
    occ = mech.loc["D_occlusion"]
    share = sum(
        r["share"] for r in stages if r["model"] == "E3" and r["stage"] in ("motion", "align")
    )

    def d(tag, pair, key):
        return 100 * delta[tag].loc[pair, key + "_mean"]

    lines = [
        "# 基于细粒度区域运动的轻量化面部微表情识别",
        "",
        "## 实验结果与系统实现",
        "",
        f"在 CASME II 的留一受试者评测中，AU 引导区域融合模型 E3 的 UF1 和 UAR 分别为 {tables[-1]['loso_uf1_mean']:.2%} 和 {tables[-1]['loso_uar_mean']:.2%}，相较 RCN-A 全脸基线提高 {d('loso', 'E3-E0', 'uf1'):.2f} 和 {d('loso', 'E3-E0', 'uar'):.2f} 个百分点。固定 CPU 测量时，E3 处理一个已给定起始帧与峰值帧的片段，中位耗时为 {b['total_median_ms']:.2f} ms。",
        "",
        "### 1. 数据与实验设置",
        "",
        "CASME II 本地标注表包含 255 条记录。其中高兴、厌恶和惊讶共 120 条，剔除峰值缺失和起始帧与峰值帧相同的片段各 1 条，纳入 21 名受试者的 118 段视频，三类样本数分别为 32、61 和 25。每折留出 1 名受试者测试，其余按受试者划分训练集与验证集。标准化参数仅从当折训练集计算。对每个种子汇总所有折外预测后，计算三类 F1 的算术平均值 UF1 和三类召回率的算术平均值 UAR。",
        "",
        "输入由起始帧至峰值帧的水平光流、垂直光流和光学应变幅值组成。全脸基线 E0 采用 RCN-A 的第 3 版前向路径。E1 在共享的 16 × 14 × 14 特征图上进行四区等权分类，E2 采用逐片段自适应加权，E3 增加训练期 AU 监督。三组种子为 42、2024、2026，批量为 16，使用 Adam 优化器和 0.001 学习率。E3 在各折的验证集上从 0.1、0.3、1.0 中选择辅助损失系数。",
        "",
        "**表 1　库内与跨库识别结果（均值 ± 三个种子的样本标准差）**",
        "",
        "| 模型 | 库内 UF1 | 库内 UAR | 跨库 UF1 | 跨库 UAR |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in tables:
        metrics = [
            f"{row[k + '_mean']:.2%} ± {row[k + '_std']:.2%}"
            for k in ("loso_uf1", "loso_uar", "partb_uf1", "partb_uar")
        ]
        lines.append("| " + row["experiment"] + " | " + " | ".join(metrics) + " |")
    lines += [
        "",
        "![库内与跨库识别性能](figures/p6_recognition.png)",
        "",
        "### 2. 细粒度区域运动的作用",
        "",
        f"在库内实验中，E1 相对 E0 的 UF1 差值为 {d('loso', 'E1-E0', 'uf1'):+.2f} 个百分点，E2 相对 E1 为 {d('loso', 'E2-E1', 'uf1'):+.2f} 个百分点。使用相同的推理网络时，E3 相对 E2 的 UF1 提高 {d('loso', 'E3-E2', 'uf1'):.2f} 个百分点。对 {int(evidence.clips)} 段可区分标注区域与对照区域的片段进行配对分析，E3 分配给标注部位的权重较 E2 平均提高 {100 * evidence.delta_mean:.2f} 个百分点。遮挡标注区域与遮挡同面积对照区域的真实类概率降幅之差，由 E0 的 {100 * occ.base_mean:.2f} 个百分点增加至 E3 的 {100 * occ.treatment_mean:.2f} 个百分点。",
        "",
        f"跨库实验固定源库选出的训练轮数和 AU 系数，以全部 118 段源库样本重新训练并冻结模型，在 CAS(ME)² Part B 的 38 段微表情上验证。E3 相对 E2 的平均 UF1 差值为 {d('partb', 'E3-E2', 'uf1'):+.2f} 个百分点，相对 E0 为 {d('partb', 'E3-E0', 'uf1'):+.2f} 个百分点。两库均观察到 AU 监督对同结构模型的平均增益，完整模型相对全脸基线的优势集中在库内。",
        "",
        "### 3. 轻量化与响应时间",
        "",
        f"在 {info['cpu']} 的同一逻辑处理器上以批量 1、FP32 运行种子 {CFG['seed']} 的两个全源库模型。对 Part B 的 {info['samples']} 段逐对解码 640 × 480 的 JPEG 关键帧，每个模型预热 {CFG['warmup_clips']} 次，再交替执行 {CFG['rounds']} 轮。网络前向从已标准化的输入开始；片段处理从读取图片开始，覆盖关键点检测、配准、光流与应变估计、标准化、模型前向及类别输出。",
        "",
        "**表 2　同模型配置的精度与运行开销**",
        "",
        "| 模型 | 库内 UF1 | 参数量 | MAC（百万） | 权重（KiB） | 进程峰值（MiB） | 前向 P50 / P95（ms） | 片段 P50 / P95（ms） |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in cost:
        uf1 = next(u["loso_uf1_mean"] for u in tables if u["experiment"] == r["model"])
        lines.append(
            f"| {r['model']} | {uf1:.2%} | {r['parameters']:,} | {r['macs'] / 1e6:.4f} | {r['weights_kib']:.2f} | {r['peak_mib']:.2f} | {r['network_median_ms']:.3f} / {r['network_p95_ms']:.3f} | {r['total_median_ms']:.2f} / {r['total_p95_ms']:.2f} |"
        )
    lines += [
        "",
        "表中精度为三种子库内均值，开销为固定种子实测。权重以 PyTorch 同格式保存，进程峰值包含 Python 运行时、依赖库及预处理。",
        "",
        f"E3 增加 {b['parameters'] - a['parameters']} 个可训练参数和 {b['macs'] - a['macs']:,} 次乘加，增幅分别为 {b['parameters'] / a['parameters'] - 1:.2%} 和 {b['macs'] / a['macs'] - 1:.2%}。独立网络前向中位数增加 {b['network_median_ms'] - a['network_median_ms']:.3f} ms，完整流程中位数增加 {b['total_median_ms'] - a['total_median_ms']:.3f} ms。人脸对齐和运动估计合计占 E3 平均片段耗时的 {share:.2%}，是后续降低端到端时延的主要优化对象。片段输入条件下的处理时间不含连续视频事件定位和峰值等待。",
        "",
        "![各阶段耗时](figures/p6_stages.png)",
        "",
        "### 4. 离线 Web 演示",
        "",
        "用户只需指定起始帧和结束帧。以起始帧为参照，逐帧配准并计算光流与应变，右侧与原片同步显示区域权重、应变热图或双帧叠加。每帧分别取四区光学应变的第 90 百分位数，以其中最大值刻画局部运动强度。经三角窗平滑后，取强度最高的有效帧作为估计峰值。片段结论来自起始帧与估计峰值帧的分类结果，回放时当前帧的预测与片段结论分别显示。",
        "",
        "论文主实验使用标注峰值评测分类器。演示中的选峰是独立的区间处理步骤，界面给出全段累计处理耗时，表中的基准耗时对应一个已知帧对。",
        "",
    ]
    web = REPORTS / "web"
    if (web / "verification.csv").is_file():
        records = read_csv(web / "verification.csv")
        if not records or any(r["match"] != "True" for r in records):
            raise ValueError("Web verification incomplete")
        lines += [
            f"Web 复核逐帧扫描原始 JPEG 序列，覆盖 {len({r['sample_id'] for r in records})} 个片段、两个模型和三个种子，共 {len(records)} 次。扫描后取出原标注峰值对应的帧对，分类结果均与离线记录一致。",
            "",
        ]
    for name in ("mouth", "sequence"):
        if not all((web / f"{name}.{ext}").is_file() for ext in ("json", "png")):
            continue
        r = read_json(web / f"{name}.json")
        if not r.get("region_weights") or "offset" not in r:
            continue
        weights = r["region_weights"]
        top = max(weights, key=weights.get)
        part = {"left_eye": "左眉眼", "right_eye": "右眉眼", "nose": "鼻部", "mouth": "口部"}[top]
        lines += [
            f"片段 `{r['matched_event']}`（{r['onset']}–{r['offset']}）估计峰值为第 {r['apex']} 帧。种子 {r['seed']} 的折外 E3 中，{part}权重最高，为 {weights[top]:.2%}。",
            "",
            f"![Web 片段识别界面](web/{name}.png)",
            "",
        ]
    lines += [
        "### 数据索引",
        "",
        "[库内结果](loso_summary.md) · [跨库结果](partb_summary.md) · [区域分析](analysis/summary.md) · [测量配置与原始计时](benchmark/summary.md) · [精度和开销 CSV](benchmark/accuracy_cost.csv)",
    ]
    return "\n".join(lines) + "\n"


def report():
    verify_reports(REPORTS)
    env, p, n = load_measurements()
    cost, stages, paired = summarize(p, n, env["models"])
    table = performance_table()
    save_csv(OUT / "cost.csv", cost)
    save_csv(OUT / "stages.csv", stages)
    save_csv(OUT / "paired.csv", paired)
    save_csv(OUT / "recognition.csv", table)
    merged = [{**r, **next(m for m in table if m["experiment"] == r["model"])} for r in cost]
    save_csv(OUT / "accuracy_cost.csv", merged)
    figures(p, n, stages, table)
    with atomic_path(OUT / "summary.md") as tmp:
        tmp.write_text(benchmark_report(env, cost, stages, paired), encoding="utf8")
    with atomic_path(REPORTS / "p6_summary.md") as tmp:
        tmp.write_text(material(env, cost, stages, table), encoding="utf8")
    files = [
        *OUT.glob("*.csv"),
        OUT / "summary.md",
        REPORTS / "p6_summary.md",
        *FIGDIR.glob("p6_*"),
    ]
    save_json(
        OUT / "receipt.json",
        {
            "id": env["id"],
            "refit": env["refit_id"],
            "source": env["p4_id"],
            "files": {f.relative_to(REPORTS).as_posix(): digest(f) for f in files},
        },
    )
    print("Paper materials:", REPORTS / "p6_summary.md")
    for r in cost:
        print(
            f"{r['model']}: network P50/P95 {r['network_median_ms']:.3f}/{r['network_p95_ms']:.3f} ms; pipeline {r['total_median_ms']:.3f}/{r['total_p95_ms']:.3f} ms; peak {r['peak_mib']:.2f} MiB"
        )
