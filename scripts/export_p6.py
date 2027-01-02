# /// script
# requires-python = ">=3.11"
# dependencies = ["python-docx==1.2.0"]
# ///
"""Optional independent export: uv run scripts/export_p6.py. No training dependencies."""

import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement as Elem
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports"
DOC = REP / "郭书辰_微表情识别_实验结果与系统实现.docx"
PACK = REP / "郭书辰_P6_论文图表与演示材料.zip"
INK = "182E45"
TEAL = "076F68"
MUTED = "455F74"
BODY = "182735"


def data(path):
    with (REP / path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def obj(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def verify():
    for f in [
        "loso_receipt.json",
        "partb_receipt.json",
        "analysis/receipt.json",
        "benchmark/receipt.json",
    ]:
        base = REP / "analysis" if f.startswith("analysis/") else REP
        for file, sha in obj(REP / f)["files"].items():
            if hashlib.sha256((base / file).read_bytes()).hexdigest() != sha:
                raise RuntimeError("Report source mismatch: " + file)


def write(p, s, sz=11.5, color=BODY, bold=False, face="宋体"):
    r = p.add_run(str(s))
    r.font.name = "Times New Roman"
    r.bold = bold
    r.font.size = Pt(sz)
    r.font.color.rgb = RGBColor.from_string(color)
    r._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), face)
    return r


def spacing(p, line=20, before=0, after=5):
    pf = p.paragraph_format
    pf.line_spacing = Pt(line)
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    pf.widow_control = False


def paragraph(doc, s):
    p = doc.add_paragraph()
    spacing(p, 19, 0, 5)
    p.paragraph_format.first_line_indent = Pt(23)
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    write(p, s)


def title(doc, n, s):
    p = doc.add_paragraph()
    spacing(p, 31, 0, 8)
    if n != 1:
        p.paragraph_format.page_break_before = True
    write(p, f"{n:02d}    ", 16, TEAL, True, "微软雅黑")
    write(p, s, 17, INK, True, "微软雅黑")


def caption(doc, s):
    p = doc.add_paragraph()
    spacing(p, 16, 4, 5)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    write(p, s, 10, MUTED, True, "微软雅黑")


def figure(doc, path, cap, width=16.0):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.line_spacing = 1.0
    p.paragraph_format.space_before = Pt(5)
    p.paragraph_format.space_after = Pt(0)
    p.add_run().add_picture(str(REP / path), width=Cm(width))
    caption(doc, cap)


def note(doc, s):
    p = doc.add_paragraph()
    spacing(p, 15, 3, 5)
    write(p, s, 9.5, MUTED)


def table(doc, cap, widths, rows):
    caption(doc, cap)
    tab = doc.add_table(rows=0, cols=len(widths))
    tab.alignment = WD_TABLE_ALIGNMENT.CENTER
    tab.autofit = False
    for column, w in zip(tab.columns, widths, strict=True):
        column.width = Cm(w)
    borders = Elem("w:tblBorders")
    for name in ["top", "bottom", "insideH"]:
        b = Elem("w:" + name)
        b.set(qn("w:val"), "single")
        b.set(qn("w:sz"), "5" if name == "insideH" else "9")
        b.set(qn("w:color"), "D7E1E6" if name == "insideH" else "6B8C99")
        borders.append(b)
    tab._tbl.tblPr.append(borders)
    for n, row in enumerate(rows):
        tr = tab.add_row()
        if n == 0:
            tr._tr.get_or_add_trPr().append(Elem("w:tblHeader"))
        for j, (c, v, w) in enumerate(zip(tr.cells, row, widths, strict=True)):
            c.width = Cm(w)
            c.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            if n == 0 or n % 2 == 0:
                sh = Elem("w:shd")
                sh.set(qn("w:fill"), "E1EFF0" if n == 0 else "F5F8FA")
                c._tc.get_or_add_tcPr().append(sh)
            p = c.paragraphs[0]
            spacing(p, 16, 2, 2)
            p.alignment = (
                WD_ALIGN_PARAGRAPH.RIGHT if j and len(widths) > 2 else WD_ALIGN_PARAGRAPH.LEFT
            )
            write(p, v, 10 if n == 0 else 10.5, INK, n == 0, "微软雅黑" if n == 0 else "宋体")


def document():
    doc = Document()
    sec = doc.sections[0]
    sec.page_width = Cm(21)
    sec.page_height = Cm(29.7)
    sec.left_margin = Cm(2.25)
    sec.right_margin = Cm(2.25)
    sec.top_margin = Cm(2.0)
    sec.bottom_margin = Cm(1.95)
    sec.header_distance = Cm(0.86)
    sec.footer_distance = Cm(0.86)
    for part in (sec.header, sec.footer):
        p = part.paragraphs[0]
        p.style = doc.styles["Normal"]
        spacing(p, 15, 0, 0)
        p.paragraph_format.tab_stops.add_tab_stop(Cm(16.43), WD_TAB_ALIGNMENT.RIGHT)
    h = sec.header.paragraphs[0]
    write(h, "基于细粒度区域运动的轻量化面部微表情识别", 9.5, INK, False, "微软雅黑")
    write(h, "\t郭书辰", 9.5, TEAL, True, "微软雅黑")
    f = sec.footer.paragraphs[0]
    write(f, "本科毕业设计    /    实验结果与系统实现", 9, MUTED, False, "微软雅黑")
    write(f, "\t", 9, MUTED)
    for field in ["PAGE", "NUMPAGES"]:
        if field == "NUMPAGES":
            write(f, "  /  ", 9, MUTED)
        node = Elem("w:fldSimple")
        node.set(qn("w:instr"), field)
        f._p.append(node)
    doc.core_properties.title = "基于细粒度区域运动的轻量化面部微表情识别：实验结果与系统实现"
    doc.core_properties.author = "郭书辰"
    return doc


def section_results(doc):
    rows = data("benchmark/recognition.csv")
    d = {v["comparison"]: v for v in data("loso_deltas.csv")}
    tb = {v["comparison"]: v for v in data("partb_deltas.csv")}
    title(doc, 1, "库内识别与跨库验证")
    paragraph(
        doc,
        "本文以 RCN-A [1] 为全脸基线 E0，依次加入四区等权分类 E1、区域自适应加权 E2 和训练期动作单元（AU）监督 E3，比较四种模型对微表情片段的分类表现。",
    )
    paragraph(
        doc,
        "CASME II [2] 的高兴、厌恶和惊讶映射为正性、负性和惊讶。排除峰值缺失和两帧重合的片段各 1 段，三类分别纳入 32、61、25 段。每折留出一人测试，其余按人划分训练集与验证集。对每个种子汇总折外预测，计算三类 F1 和召回率的均值（UF1、UAR）。",
    )
    grid = [["模型", "库内 UF1", "库内 UAR", "跨库 UF1", "跨库 UAR"]]
    for row in rows:
        vals = [
            f"{float(row[k + '_mean']):.2%} ± {float(row[k + '_std']):.2%}"
            for k in ("loso_uf1", "loso_uar", "partb_uf1", "partb_uar")
        ]
        grid.append([row["experiment"], *vals])
    table(
        doc, "表 1　四组模型的识别结果（均值 ± 种子间样本标准差）", [1.65, 3.7, 3.7, 3.7, 3.7], grid
    )
    note(doc, "随机种子为 42、2024、2026。各方法的差值在相同种子内按未舍入值计算后取均值。")
    paragraph(
        doc,
        f"库内 E3 的 UF1 和 UAR 较 E0 分别提高 {float(d['E3-E0']['uf1_mean']) * 100:.2f} 和 {float(d['E3-E0']['uar_mean']) * 100:.2f} 个百分点。E2 的 UF1 较 E1 下降 {abs(float(d['E2-E1']['uf1_mean'])) * 100:.2f} 个百分点；E3 加入 AU 监督后，UF1 较 E2 提高 {float(d['E3-E2']['uf1_mean']) * 100:.2f} 个百分点。",
    )
    paragraph(
        doc,
        f"以 CASME II 验证结果确定训练轮数和区域监督系数，在全部源库样本上重新训练并冻结模型。对 CAS(ME)² Part B [3] 的 38 段样本进行推理，E3 较 E2 的平均 UF1 提高 {float(tb['E3-E2']['uf1_mean']) * 100:.2f} 个百分点，较 E0 低 {abs(float(tb['E3-E0']['uf1_mean'])) * 100:.2f} 个百分点。完整方法相对全脸基线的优势集中在库内。",
    )
    figure(
        doc,
        "figures/p6_recognition.png",
        "图 1　两种评测条件下的 UF1 和 UAR，误差线表示种子间样本标准差",
        15.5,
    )


def section_mechanism(doc):
    title(doc, 2, "局部动作的区域证据")
    data_rows = {v["metric"]: v for v in data("analysis/mechanisms.csv") if v["group"] == "all"}
    paragraph(
        doc,
        "区域分支从全脸池化前的 16 × 14 × 14 共享特征中分别汇聚左眉眼、右眉眼、鼻部和口部信息。模型为四区分配权重后，将加权分类分数加到全脸分数上。训练阶段利用动作单元（AU）标注指导部位选择，推理阶段仅使用运动图。",
    )
    paragraph(
        doc,
        "折外分析先将动作编码映射到部位集合，再计算标注部位的总权重相对等权分配的增量。在 118 段样本中，2 段没有可映射 AU，另 2 段的标注涉及全部四个区域。其余 114 段参与位置与遮挡比较。",
    )
    grid = [["指标", "对照", "片段数", "对照均值", "E3 均值", "配对差值"]]
    for k, lab, compare in [
        ("excess", "标注区超额权重", "E2"),
        ("D_occlusion", "等面积遮挡差", "E0"),
        ("D_shift", "整体平移敏感度", "E0"),
        ("D_brow", "眉部形变敏感度", "E0"),
    ]:
        r = data_rows[k]
        grid.append(
            [
                lab,
                compare,
                r["clips"],
                f"{100 * float(r['base_mean']):.2f}",
                f"{100 * float(r['treatment_mean']):.2f}",
                f"{100 * float(r['delta_mean']):+.2f}",
            ]
        )
    table(
        doc,
        "表 2　区域选择、遮挡和配准偏差的配对分析（单位：百分点）",
        [4.5, 1.8, 2, 2.7, 2.6, 2.9],
        grid,
    )
    note(
        doc,
        "遮挡差为遮挡标注区与对照区造成的真实类概率降幅之差。敏感度为正反扰动下真实类概率绝对变化的平均值。",
    )
    paragraph(
        doc,
        "两组等面积遮挡均在标准化前将 9 × 9 窗口的三通道运动清零。E3 的标注区遮挡影响相对更大。最大位移为 1 像素时，E3 对整体平移的敏感度降低，对眉部局部形变的敏感度上升。",
    )
    figure(doc, "analysis/case_error.png", "图 2　惊讶误判为负性的折外案例（种子 42）", 14.35)
    note(
        doc,
        "同一模型中，左眉眼权重最高，但它对真实类相对于负性类的分数间隔贡献为负。权重大小与类别支持方向应分开解释。",
    )


def section_cost(doc, info):
    title(doc, 3, "识别模型的计算与存储开销")
    a, b = data("benchmark/cost.csv")
    stats = info["parameters"]
    paragraph(
        doc,
        f"在 {info['cpu']} 上对比种子 {stats['seed']} 的 E0 和 E3 全源库模型。两个独立进程绑定同一逻辑处理器，PyTorch 和 OpenCV 均按单线程配置运行，批量为 1，数值精度为 FP32。两组使用相同的原始片段和次序，每对轮次交换执行先后。",
    )
    paragraph(
        doc,
        f"输入为 CAS(ME)² Part B 的 {info['samples']} 段视频所对应的关键帧图片。每个模型先预热 {stats['warmup_clips']} 次，再重复 {stats['rounds']} 轮，每轮重新读取两张 640 × 480 的 JPEG 图像并计算运动。每次完整推理后，使用相同的标准化输入额外执行 {stats['network_calls_per_clip']} 次网络前向，分别记录两种时延。",
    )
    grid = [["指标", "E0", "E3", "E3 − E0"]]
    for name, key, fmt in [
        ("可训练参数量", "parameters", ",.0f"),
        ("网络乘加数（MAC）", "macs", ",.0f"),
        ("权重文件（KiB）", "weights_kib", ".2f"),
        ("进程峰值工作集（MiB）", "peak_mib", ".2f"),
        ("独立前向中位数（ms）", "network_median_ms", ".3f"),
        ("独立前向 P95（ms）", "network_p95_ms", ".3f"),
        ("片段识别中位数（ms）", "total_median_ms", ".3f"),
        ("片段识别 P95（ms）", "total_p95_ms", ".3f"),
    ]:
        x, y = float(a[key]), float(b[key])
        grid.append([name, format(x, fmt), format(y, fmt), format(y - x, "+" + fmt)])
    table(doc, "表 3　模型规模与 CPU 实测开销", [6.45, 3.35, 3.35, 3.35], grid)
    note(doc, "P95 为第 95 百分位。MAC 计入卷积、线性层、注意力点积、区域汇聚、打分与融合。")
    paragraph(
        doc,
        f"E3 的可训练参数量比 E0 增加 {float(b['parameters']) / float(a['parameters']) - 1:.2%}，乘加数增加 {float(b['macs']) / float(a['macs']) - 1:.2%}。两组使用相同的 PyTorch 权重文件格式，包含批归一化缓冲区及 E3 的固定区域掩膜。共用的关键点模型另占 {info['landmarker_bytes'] / 2**20:.2f} MiB。进程峰值工作集还包含 Python 运行时、依赖库与预处理模块。",
    )
    figure(
        doc,
        "figures/p6_latency.png",
        "图 3　单次前向与片段识别时延的经验累计分布，圆点标出中位数和 P95",
    )
    note(
        doc,
        f"每个模型共记录 {a['total_n']} 次完整片段推理和 {a['network_n']} 次独立网络前向。同一片段的重复计时用于描述运行波动。",
    )


def section_timing(doc, info):
    title(doc, 4, "单片段识别的耗时构成")
    parts = data("benchmark/stages.csv")
    a, b = data("benchmark/cost.csv")
    delta = data("benchmark/paired.csv")[0]
    paragraph(
        doc,
        "完整流程从读取指定帧文件开始，依次执行图像解码、面部关键点检测与对齐、TV-L1 光流与应变估计、标准化及三分类，至输出类别与概率结束。计时在模型预热后进行，不含界面绘制、连续视频事件定位和峰值等待。",
    )
    grid = [["处理阶段", "E0：均值 / P95", "E3：均值 / P95", "E3 占比"]]
    for v in parts:
        if v["model"] != "E0":
            continue
        u = next(r for r in parts if r["model"] == "E3" and r["stage"] == v["stage"])
        grid.append(
            [
                v["name"],
                *[f"{float(q['mean_ms']):.3f} / {float(q['p95_ms']):.3f}" for q in (v, u)],
                f"{float(u['share']):.2%}",
            ]
        )
    table(doc, "表 4　各阶段耗时（ms）与总时间占比", [4.0, 4.65, 4.65, 3.2], grid)
    note(doc, "各阶段的 P95 根据逐次记录单独计算；阶段占比使用该阶段时间之和除以全部片段总时间。")
    figure(doc, "figures/p6_stages.png", "图 4　单片段平均耗时构成。柱端为完整流程平均耗时。")
    share = sum(
        float(r["share"]) for r in parts if r["model"] == "E3" and r["stage"] in ["align", "motion"]
    )
    paragraph(
        doc,
        f"E3 的网络独立前向中位数为 {float(b['network_median_ms']):.3f} ms，片段识别中位数为 {float(b['total_median_ms']):.2f} ms。人脸对齐与运动估计共占 E3 总时间的 {share:.2%}。后续优化应优先考虑关键点定位和光流估计。",
    )
    paragraph(
        doc,
        f"将同一轮次、同一片段的 E3 与 E0 耗时相减，配对差中位数为 {float(delta['median_ms']):+.3f} ms，四分位区间为 [{float(delta['q1_ms']):+.3f}, {float(delta['q3_ms']):+.3f}] ms。两组独立中位数之差为 {float(b['total_median_ms']) - float(a['total_median_ms']):+.3f} ms。两种统计量均显示区域融合带来的片段处理增量较小。",
    )
    note(
        doc,
        f"{int(a['total_n']) + int(b['total_n'])} 次预测均与离线分类一致，类别概率和区域权重的最大绝对差为 {info['max_error']:.2e}。",
    )


def section_web(doc):
    title(doc, 5, "离线 Web 识别与案例")
    paragraph(
        doc,
        "选定起止范围后，系统以起始帧为参照，逐帧显示运动与分类结果。对四区局部应变强度进行时间平滑，选取最强时刻作为估计峰值，以该帧对的分类结果作为片段结论。",
    )
    web = REP / "web"
    names = ("mouth", "sequence")
    if not all((web / f"{name}.{ext}").is_file() for name in names for ext in ("json", "png")):
        return
    for i, name in enumerate(names, 1):
        row = obj(web / f"{name}.json")
        label = {"positive": "正性", "negative": "负性", "surprise": "惊讶"}[row["prediction"]]
        filename = (row.get("matched_event") or row["input"]).split("/", 1)[-1]
        regions = row["region_weights"]
        part = {"left_eye": "左眉眼", "right_eye": "右眉眼", "nose": "鼻部", "mouth": "口部"}[
            max(regions, key=regions.get)
        ]
        figure(
            doc,
            f"web/{name}.png",
            f"图 {4 + i}　{filename}：第 {row['apex']} 帧，预测为{label}，{part}权重 {max(row['region_weights'].values()):.2%}",
            14.7,
        )
    if not (web / "verification.csv").is_file():
        return
    checks = data("web/verification.csv")
    if not checks or any(r["match"] != "True" for r in checks):
        raise ValueError("Web verification incomplete")
    note(
        doc,
        f"两例采用种子 {row['seed']} 的折外 E3。{len(checks)} 次扫描中，取原标注峰值帧对复核，分类结果均与离线记录一致。图中显示区间累计处理耗时，表 3 统计单个帧对的耗时。",
    )


def sources(doc, info):
    title(doc, 6, "实验设置与资料来源")
    paragraph(
        doc,
        "网络输入由起始帧与峰值帧的水平光流、垂直光流和光学应变幅值组成。使用眼角和鼻梁的五个参照点配准到统一模板，输入分辨率为 60 × 60。四个区域在模板中固定，片段间变化的是区域权重。",
    )
    table(
        doc,
        "表 5　实验设置与可复核记录",
        [4.2, 12.3],
        [
            ["项目", "实际设置"],
            ["库内评测", "21 折；42、2024、2026 三个种子；118 个有效片段"],
            ["训练策略", "Adam，学习率 0.001，批量 16；最多 100 轮，连续 15 轮无改善则停止"],
            ["模型选择", "先按验证 UF1，再按 UAR、较早轮次与较小 AU 系数选模"],
            ["跨库验证", "38 个片段：正性 8、负性 21、惊讶 9；共 12 个冻结模型"],
            ["区域监督", "左眉眼、右眉眼、鼻部、口部；无有效 AU 时保留类别损失"],
            [
                "CPU 计时环境",
                f"Python {info['python']}，PyTorch {info['versions']['torch']}，OpenCV {info['versions']['opencv-contrib-python']}",
            ],
            ["计时批次", info["id"]],
        ],
    )
    paragraph(
        doc,
        "本次比较以已截取的片段为单位。源库训练与外部测试采用同一处理配置，标准化参数来自源库。跨库重训时，对每个种子选择跨折平均验证 UF1 最高的 AU 系数，再取对应最佳轮次的中位数。",
    )
    records = data("../runs/transfer/selection.csv")
    items = []
    for seed in ("42", "2024", "2026"):
        sel = {r["experiment"]: r for r in records if r["seed"] == seed}
        items.append(
            "种子 "
            + seed
            + "："
            + "、".join(sel[m]["epochs"] for m in ("E0", "E1", "E2", "E3"))
            + " 轮，λ = "
            + sel["E3"]["lambda_au"]
        )
    paragraph(doc, "按 E0、E1、E2、E3 的顺序，各种子的训练轮数和 E3 的区域监督系数如下。")
    for item in items:
        p = doc.add_paragraph()
        spacing(p, 19, 0, 2)
        p.paragraph_format.first_line_indent = Pt(23)
        write(p, item + "。", 11)
    p = doc.add_paragraph()
    spacing(p, 23, 11, 5)
    write(p, "参考文献", 13, INK, True, "微软雅黑")
    for entry in [
        "[1] Xia Z, Peng W, Khor H Q, et al. Revealing the invisible with model and data shrinking for composite-database micro-expression recognition[J]. IEEE Transactions on Image Processing, 2020, 29: 8590–8605. DOI: 10.1109/TIP.2020.3018222.",
        "[2] Yan W J, Li X, Wang S J, et al. CASME II: An improved spontaneous micro-expression database and the baseline evaluation[J]. PLoS ONE, 2014, 9(1): e86041. DOI: 10.1371/journal.pone.0086041.",
        "[3] Qu F, Wang S J, Yan W J, et al. CAS(ME)²: A database for spontaneous macro-expression and micro-expression spotting and recognition[J]. IEEE Transactions on Affective Computing, 2018, 9(4): 424–436. DOI: 10.1109/TAFFC.2017.2654440.",
    ]:
        note(doc, entry)


def main():
    verify()
    run = obj(ROOT / "runs/benchmark/latest.json")["id"]
    info = obj(ROOT / "runs/benchmark" / run / "environment.json")
    if obj(REP / "benchmark/receipt.json")["id"] != run:
        raise RuntimeError("Run python -B -m src.mer report first")
    doc = document()
    section_results(doc)
    section_mechanism(doc)
    section_cost(doc, info)
    section_timing(doc, info)
    section_web(doc)
    sources(doc, info)
    doc.save(DOC)
    files = [
        DOC,
        REP / "p6_summary.md",
        REP / "p5_summary.md",
        REP / "partb_summary.md",
        REP / "loso_summary.md",
        REP / "p5_paired.png",
        REP / "p5_paired.svg",
        REP / "p5_changes.csv",
    ]
    for d in ("benchmark", "figures", "web", "analysis"):
        if not (REP / d).is_dir():
            continue
        files.extend(
            p for p in (REP / d).iterdir() if p.suffix in [".csv", ".json", ".md", ".svg", ".png"]
        )
    if (REP / "web/interval_demo.mp4").is_file():
        files.append(REP / "web/interval_demo.mp4")
    files.extend(
        p for pattern in ["loso_*.csv", "partb_*.csv", "*_confusion.png"] for p in REP.glob(pattern)
    )
    files.extend(
        [ROOT / "runs/transfer/selection.csv", ROOT / "configs/p6.yaml", ROOT / "README.md"]
    )
    files.extend(
        ROOT / "runs/benchmark" / run / name
        for name in ("network.csv", "pipeline.csv", "environment.json")
    )
    with ZipFile(PACK, "w", ZIP_DEFLATED) as z:
        for file in sorted(set(files)):
            z.write(file, file.relative_to(ROOT).as_posix())
    print("Exported Word report and ZIP under reports/.")


if __name__ == "__main__":
    main()
