"""Render geometric support separately from learned per-clip region weights."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .common import ART, CONFIG, ROOT, read_csv, save_json
from .motion import CACHE
from .regions import REGIONS, geometry, grid_centers, region_masks


def save_region_preview(train_ids, folder):
    """Draw fixed masks only on training frames from the specified split."""
    masks = region_masks().numpy()
    grid = grid_centers().tolist()
    ellipses = geometry()
    out = ART / "template"
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "region_masks.npy", masks, allow_pickle=False)
    save_json(
        out / "regions.json",
        {
            "order": REGIONS,
            "perspective": "subject",
            "grid_centers_xy": grid,
            "template": CONFIG["regions"],
            "ellipses_cx_cy_rx_ry": ellipses,
            "support": (masks > 0).sum((1, 2)).tolist(),
            "sums": masks.sum((1, 2)).tolist(),
        },
    )
    paths = {r["sample_id"]: ROOT / r["file"] for r in read_csv(CACHE / "index.csv")}
    examples = [f"casme2/{s}" for s in ("sub03/EP09_03", "sub19/EP01_01f", "sub25/EP10_10")]
    ids = [k for k in examples if k in train_ids]
    for k in train_ids:
        if len(ids) == 3:
            break
        if k not in ids:
            ids.append(k)
    scale = 6
    size = 60 * scale
    width = 3 * (size + 24) + 24
    image = Image.new("RGB", (width, 554), "white")
    draw = ImageDraw.Draw(image)
    font_root = Path("C:/Windows/Fonts")
    chinese = (font_root / "msyh.ttc").is_file()

    def font(px):
        return (
            ImageFont.truetype(str(font_root / "msyh.ttc"), px)
            if chinese
            else ImageFont.load_default(size=px)
        )

    def line(x, y, txt, px, color="#203758"):
        draw.text((x, y), txt, font=font(px), fill=color, anchor="lm")

    title = (
        "四区软掩膜在起始帧上的投影"
        if chinese
        else "Fixed pooling masks projected onto onset frames"
    )
    line(24, 32, title, 26)
    colors = ("#00D2FF", "#FFC53C", "#64F19A", "#FF7199")
    labels = ("左眉眼", "右眉眼", "鼻部", "口部") if chinese else REGIONS
    for i, (label, color, mask) in enumerate(zip(labels, colors, masks, strict=True)):
        x = 24 + 190 * i
        draw.rectangle((x, 68, x + 18, 86), fill=color, outline="#324558")
        line(x + 29, 76, f"{label}  ({np.count_nonzero(mask)})", 19)
    line(804, 76, "左右按受试者自身视角标记" if chinese else "Left/right: subject view", 18)
    for i, key in enumerate(ids):
        origin = 24 + i * (size + 24)
        with np.load(paths[key], allow_pickle=False) as f:
            face = (
                Image.fromarray(f["onset"])
                .resize((size, size), Image.Resampling.BICUBIC)
                .convert("RGB")
            )
        pen = ImageDraw.Draw(face, "RGBA")
        for color, mask, (cx, cy, rx, ry) in zip(colors, masks, ellipses, strict=True):
            x, y = (cx + 0.5) * scale, (cy + 0.5) * scale
            pen.ellipse(
                (x - rx * scale, y - ry * scale, x + rx * scale, y + ry * scale),
                outline=color,
                width=3,
            )
            for row, col in np.argwhere(mask > 0):
                x, y = (grid[col] + 0.5) * scale, (grid[row] + 0.5) * scale
                r = scale * float((mask[row, col] / mask.max()) ** 0.5)
                pen.ellipse((x - r, y - r, x + r, y + r), fill=color + "C8")
        image.paste(face, (origin, 104))
        draw.text(
            (origin + size // 2, 487),
            key.split("/", 1)[1],
            font=font(18),
            fill="#203758",
            anchor="mm",
        )
    line(
        24,
        528,
        "椭圆为模板范围，圆点为采样中心。点面积表示各区内相对池化系数；括号内为有效网格数。"
        if chinese
        else "Dots show relative pooling coefficients within each ellipse. Counts denote active grid cells.",
        17,
    )
    folder.mkdir(parents=True, exist_ok=True)
    image.save(folder / "masks.png")
    return ids
