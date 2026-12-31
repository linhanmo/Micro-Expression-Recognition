"""Render the pre-specified representative CASME II cases and paired checks."""

from pathlib import Path
from statistics import median

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .common import MANIFESTS, ROOT, atomic_path, read_csv, save_csv
from .regions import REGIONS, geometry, grid_centers, region_masks

NAMES = ("正性", "负性", "惊讶")
PARTS = ("左眉眼", "右眉眼", "鼻部", "口部")
COLORS = ("#0571ad", "#985e00", "#00806a", "#ba4267")


def representative_cases(rows, seed):
    selected = []
    for correct in [1, 0]:
        pool = [
            r
            for r in rows
            if r["experiment"] == "E3" and r["seed"] == seed and r["correct"] == correct
        ]
        if not pool:
            continue
        centre = median([r["final_gap"] for r in pool])
        selected.append(min(pool, key=lambda r: (abs(r["final_gap"] - centre), r["sample_id"])))
    return selected


def render_case(out, row, source, files):
    key = row["sample_id"]
    with np.load(ROOT / files[key]["file"], allow_pickle=False) as data:
        a, b = data["onset"], data["apex"]
        u, v, s = data["x"]
    board = Image.new("RGB", (1592, 1000), "white")
    draw = ImageDraw.Draw(board)
    ink = "#19304c"
    muted = "#495e76"

    def text(x, y, txt, size=28, color=ink, bold=False, anchor="lm"):
        font = Path("C:/Windows/Fonts") / ("msyhbd.ttc" if bold else "msyh.ttc")
        if not font.exists():
            font = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
        face = (
            ImageFont.truetype(str(font), size)
            if font.exists()
            else ImageFont.load_default(size=size)
        )
        draw.text((x, y), txt, font=face, fill=color, anchor=anchor)

    verdict = "正确识别" if row["correct"] else "误判"
    text(44, 52, f"{verdict}    {key.split('/', 1)[1]}", 37, bold=True)
    text(
        1548,
        54,
        f"E3     留出 {row['fold']}     种子 {row['seed']}     AU {source['au_raw']}",
        25,
        muted,
        anchor="rm",
    )
    text(
        44,
        114,
        f"真实类别：{NAMES[row['target']]}       模型预测：{NAMES[row['prediction']]}       比较类别：{NAMES[row['rival']]}",
        29,
    )
    draw.line((44, 154, 1548, 154), fill="#a1b6ca", width=2)
    # Common symmetric scale for u and v; positive is red, negative is blue.
    scale = max(float(np.max(np.abs([u, v]))), 1e-8)

    def flow_color(d):
        q = np.clip(d / scale, -1, 1)
        rgb = np.ones((*q.shape, 3), dtype=np.float32) * 245
        rgb -= np.maximum(q, 0)[..., None] * [52, 187, 203]
        rgb -= np.maximum(-q, 0)[..., None] * [218, 136, 46]
        return Image.fromarray(rgb.astype(np.uint8))

    heat = Image.fromarray(
        cv2.applyColorMap(
            cv2.normalize(s, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U), cv2.COLORMAP_VIRIDIS
        )[:, :, ::-1].copy()
    )
    images = [
        Image.fromarray(a),
        Image.fromarray(b),
        flow_color(u),
        flow_color(v),
        heat,
        Image.fromarray(a),
    ]
    names = ["起始帧", "峰值帧", "水平光流 u", "垂直光流 v", "应变幅值", "四区掩膜"]
    masks = region_masks().numpy()
    axis = grid_centers().tolist()
    for i, (im, title) in enumerate(zip(images, names, strict=True)):
        x = 44 + 254 * i
        size = 232
        tile = im.resize((size, size), Image.Resampling.BICUBIC).convert("RGB")
        if i == 5:
            pen = ImageDraw.Draw(tile)
            sc = size / 60
            for mask, (cx, cy, rx, ry), col in zip(
                masks, geometry(), ["#00d9ff", "#ffc53c", "#64f19a", "#ff7199"], strict=True
            ):
                pen.ellipse(
                    (
                        (cx + 0.5 - rx) * sc,
                        (cy + 0.5 - ry) * sc,
                        (cx + 0.5 + rx) * sc,
                        (cy + 0.5 + ry) * sc,
                    ),
                    outline=col,
                    width=2,
                )
                for yy, xx in np.argwhere(mask > 0):
                    tx, ty = (axis[xx] + 0.5) * sc, (axis[yy] + 0.5) * sc
                    r = 3.8 * float((mask[yy, xx] / mask.max()) ** 0.5)
                    pen.ellipse((tx - r, ty - r, tx + r, ty + r), fill=col)
        board.paste(tile, (x, 184))
        text(x + size / 2, 449, title, 25, anchor="mm")
    text(
        44,
        501,
        f"光流共用 ±{scale:.2f} 像素色标，蓝负红正；应变由紫至黄递增。左右按受试者视角。",
        23,
        muted,
    )
    draw.rectangle((44, 544, 1548, 599), fill="#eaf0f6")
    text(75, 571, "区域", 26, bold=True)
    text(383, 571, "区域权重", 26, bold=True)
    text(1007, 571, "对真实类分数间隔的贡献", 26, bold=True)
    peak = max(max(abs(row["contribution_" + r]) for r in REGIONS), 0.0001)
    draw.line((1195, 609, 1195, 839), fill="#8d9cac", width=2)
    for i, (r, name) in enumerate(zip(REGIONS, PARTS, strict=True)):
        y = 632 + i * 58
        weight = row["weight_" + r]
        term = row["contribution_" + r]
        text(75, y, name, 26, COLORS[i], True)
        text(383, y, f"{weight:.2%}", 25)
        draw.rectangle((514, y - 8, 848, y + 8), fill="#e7edf3")
        draw.rectangle((514, y - 8, 514 + 334 * weight, y + 8), fill=COLORS[i])
        d = 147 * term / peak
        draw.rectangle(
            (min(1195, 1195 + d), y - 8, max(1195, 1195 + d), y + 8),
            fill="#137769" if term >= 0 else "#b33c31",
        )
        text(1468, y, f"{term:+.4f}", 26, anchor="rm")
    draw.line((44, 854, 1548, 854), fill="#a1b6ca", width=2)
    text(
        44,
        899,
        f"全脸间隔 {row['full_gap']:+.4f}     +     区域合计 ({row['local_gap']:+.4f})     =     融合间隔 {row['final_gap']:+.4f}",
        29,
        bold=True,
    )
    text(
        44,
        957,
        "间隔为真实类别分数减去得分最高的其他类别分数；正贡献支持真实类，负贡献支持比较类。",
        23,
        muted,
    )
    filename = "case_correct.png" if row["correct"] else "case_error.png"
    with atomic_path(out / filename) as tmp:
        board.save(tmp, format="PNG")
    return filename


def write_analysis(out, run, results, details, files, records, interventions):
    manifest = {r["sample_id"]: r for r in read_csv(MANIFESTS / "casme2.csv")}
    cases = representative_cases(details, run["interventions"]["case_seed"])
    save_csv(out / "cases.csv", cases)
    figures = [render_case(out, r, manifest[r["sample_id"]], files) for r in cases]

    def pretty(row):
        def fmt(k):
            return f"{row[k + '_mean'] * 100:+.3f} ± {row[k + '_std'] * 100:.3f}"

        return f"{row['clips']} | {fmt('base')} | {fmt('treatment')} | {fmt('delta')} |"

    def get(key, group="all"):
        return [r for r in results if r["group"] == group and r["metric"] == key]

    def name(regions):
        return "、".join(PARTS[REGIONS.index(k)] for k in regions.split("+"))

    common = "所有指标先逐片段配对，再在种子内取均值。表中为三个种子的均值 ± 样本标准差，单位为百分点。片段数按唯一片段统计。"
    lines = [
        "# CASME II 折外模型的局部运动分析",
        "",
        f"从 P4 读取 {run['n_source']} 个片段及其折外预测。复核 E0 和 E3 共 {run['fold_models_checked']} 个入选模型，原输入分数最大复算误差为 {run['max_original_logit_error']:.2e}。",
        "",
        common,
        "",
        "## 1. 标注部位获得的权重",
        "",
        "将 AU 映射到部位集合 S，计算分给 S 的权重之和减去四区等权值 |S|/4。数值越高，标注区域相对等权获得的权重越多。只纳入标注涉及 1 至 3 区的片段；无有效 AU 或四区全部有标注的片段单列在排除表。",
        "",
        "| 区域集合 | 片段 | E2 | E3 | E3 − E2 |",
        "| --- | ---: | ---: | ---: | ---: |",
        "| 全部有效 | " + pretty(get("excess")[0]),
    ]
    for group in ("size", "marked"):
        for r in get("excess", group):
            label = f"{r['level']} 个区域" if group == "size" else name(r["level"])
            lines.append(f"| {label} | " + pretty(r))
    lines += [
        "",
        "## 2. 等面积遮挡与配准偏差",
        "",
        "遮挡量 D 为遮挡标注区造成的真实类概率降幅，减去遮挡对照区造成的降幅。D 为正时，标注部位受遮挡的影响更大。配准敏感度取正、反扰动相对于同流程恒等变换的真实类概率绝对变化均值，越小越稳定。",
        "",
        "| 指标 | 片段 | E0 | E3 | E3 − E0 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for key, label in [
        ("D_occlusion", "遮挡差 D"),
        ("D_shift", "水平平移敏感度"),
        ("D_brow", "眉部形变敏感度"),
    ]:
        lines.append(f"| {label} | " + pretty(get(key)[0]))
    size = run["interventions"]["occlusion"]["side"]
    lines += [
        "",
        f"遮挡窗口为 {size}×{size} 像素，标准化前三通道同时清零。遍历所有可用的标注区与对照区中心，逐片段分别求平均。对照窗口不与标注椭圆重叠。",
        "",
        "平移和眉部形变的最大位移均为 1 像素。眉部在固定椭圆内使用余弦衰减的水平位移。所有条件共用横向第 1–58 列（零起始）及双线性采样，左右边缘各镜像补 1 列；用同一张起始帧重新计算光流与应变。",
        "",
        "## 3. 区域权重与类别贡献",
        "",
        "设 y 为真实类、k 为最终得分最高的其他类。每个区域的贡献为该区域权重乘以区域分数差（y 减 k）。图中的全脸间隔取自同一模型的全脸分支。",
        "",
        f"固定种子 {run['interventions']['case_seed']}，在 E3 判对与判错的片段内，分别选择融合间隔最接近组内中位数的案例。",
    ]
    for r, filename in zip(cases, figures, strict=True):
        top = max(REGIONS, key=lambda k: r["weight_" + k])
        part = PARTS[REGIONS.index(top)]
        lines += [
            "",
            f"### {r['sample_id']}：{NAMES[r['target']]} → {NAMES[r['prediction']]}",
            "",
            f"{part}权重最高，为 {r['weight_' + top]:.2%}，对真实类间隔的贡献为 {r['contribution_' + top]:+.4f}。四区合计贡献 {r['local_gap']:+.4f}，最终间隔 {r['final_gap']:+.4f}。",
            "",
            f"![区域证据]({filename})",
        ]
    lines += [
        "",
        "## 数据文件",
        "",
        "[按种子与分组汇总](by_seed.csv) · [配对差值](mechanisms.csv) · [区域权重](region_mass.csv) · [类别间隔](contributions.csv) · [配准扰动](perturbation.csv) · [等面积遮挡](occlusion.csv) · [排除原因](exclusions.csv) · [固定配置](protocol.json)",
    ]
    with atomic_path(out / "summary.md") as tmp:
        tmp.write_text("\n".join(lines) + "\n", encoding="utf8")
