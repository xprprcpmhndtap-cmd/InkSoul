"""
物理纸张与真实渗墨质感引擎（纯 NumPy + Pillow，兼容 Pillow 13+）：
- 4 种真实纸张模板：8mm 道林横线纸 / 5mm 手账方格 / 素白信纸 / 复古暖黄稿纸
- 纸浆纤维微凹凸、自然翻阅微折痕、极淡背面透字、正片叠底渗墨与自然光晕渐晕
"""
from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .presets import PaperStyle, PenStyle


def gaussian_2d(arr: np.ndarray, sigma: float) -> np.ndarray:
    """纯 NumPy 可分离 1D 高斯卷积（避免 Pillow 13 float32 GaussianBlur 兼容报错）。"""
    if sigma <= 0.1:
        return arr.copy()
    radius = max(1, int(math.ceil(sigma * 3.0)))
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    k = np.exp(-(x * x) / (2.0 * sigma * sigma))
    k /= k.sum()

    def conv1d_axis(a: np.ndarray, axis: int) -> np.ndarray:
        pad = [(0, 0)] * a.ndim
        pad[axis] = (radius, radius)
        ap = np.pad(a, pad, mode="edge")
        out = np.zeros_like(a, dtype=np.float32)
        for i, w in enumerate(k):
            sl = [slice(None)] * a.ndim
            sl[axis] = slice(i, i + a.shape[axis])
            out += w * ap[tuple(sl)]
        return out

    return conv1d_axis(conv1d_axis(arr.astype(np.float32), 1), 0)


def value_noise(h: int, w: int, scale: float, rng: np.random.Generator) -> np.ndarray:
    gh = max(2, int(math.ceil(h / scale)) + 2)
    gw = max(2, int(math.ceil(w / scale)) + 2)
    grid = rng.uniform(-1.0, 1.0, (gh, gw)).astype(np.float32)
    im = Image.fromarray(((grid + 1.0) * 127.5).astype(np.uint8), "L").resize((w, h), Image.BICUBIC)
    return (np.asarray(im, np.float32) / 127.5) - 1.0


def make_paper_canvas(
    w: int,
    h: int,
    dpi: int,
    style: PaperStyle,
    rng: np.random.Generator,
    aging: float | None = None,
) -> tuple[np.ndarray, list[float], float, float]:
    """
    生成物理真实纸面底图，并返回 (paper_rgb_float32, line_ys, left_x, right_x)。
    """
    ag = style.aging_default if aging is None else float(aging)
    mm = dpi / 25.4
    base = np.array(style.base_rgb, dtype=np.float32)
    img = np.ones((h, w, 3), dtype=np.float32) * base[None, None, :]

    # 1. 多尺度纸浆肌理与细腻纤维噪声
    n_coarse = value_noise(h, w, max(70.0, w / 8.0), rng)
    n_mid = value_noise(h, w, max(16.0, w / 55.0), rng)
    n_fine = rng.normal(0.0, 1.0, (h, w)).astype(np.float32)
    tex = (2.8 * n_coarse + 2.0 * n_mid + 2.4 * n_fine) * (0.45 + 0.55 * ag)
    img += tex[..., None]
    img[..., 0] += 0.9 * n_coarse * ag
    img[..., 2] -= 1.0 * n_coarse * ag

    # 2. 定义排版安全区与行线位置
    left_x = 18.0 * mm
    right_x = w - 15.0 * mm
    top_header_y = 26.0 * mm
    pitch = style.pitch_mm * mm
    bottom_limit = h - 18.0 * mm

    line_ys: list[float] = []
    y = top_header_y
    while y <= bottom_limit:
        line_ys.append(y)
        y += pitch

    # 3. 按纸张类型绘制真实油墨横线/方格/页眉
    pil = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), "RGB")
    draw = ImageDraw.Draw(pil)
    lc = tuple(int(c) for c in style.line_rgb)
    mc = tuple(int(c) for c in style.margin_rgb)
    lw = max(1, int(round(0.24 * mm)))

    if style.kind in ("lined", "vintage"):
        # 页眉细双线
        hdr_y = top_header_y - 9.0 * mm
        draw.line([(12 * mm, hdr_y), (w - 12 * mm, hdr_y)], fill=lc, width=lw)
        draw.line([(12 * mm, hdr_y + 1.2 * mm), (w - 12 * mm, hdr_y + 1.2 * mm)], fill=lc, width=max(1, lw // 2))
        try:
            f_hdr = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", max(14, int(round(2.4 * mm))))
        except Exception:
            f_hdr = ImageFont.load_default()
        draw.text((w - 58 * mm, hdr_y - 3.6 * mm), "No. ________   Date ___/___/___", fill=lc, font=f_hdr)

        # 左竖红/暖棕装订留白线
        draw.line([(left_x - 3.0 * mm, hdr_y + 1.2 * mm), (left_x - 3.0 * mm, h - 14 * mm)], fill=mc, width=lw)

        for ly in line_ys:
            iy = int(round(ly))
            draw.line([(12 * mm, iy), (w - 12 * mm, iy)], fill=lc, width=lw)

    elif style.kind == "grid":
        g_step = 5.0 * mm
        gx0, gy0 = 14.0 * mm, 18.0 * mm
        gx1, gy1 = w - 14.0 * mm, h - 16.0 * mm
        x = gx0
        while x <= gx1 + 1:
            ix = int(round(x))
            draw.line([(ix, int(gy0)), (ix, int(gy1))], fill=lc, width=max(1, lw // 2))
            x += g_step
        yg = gy0
        while yg <= gy1 + 1:
            iy = int(round(yg))
            draw.line([(int(gx0), iy), (int(gx1), iy)], fill=lc, width=max(1, lw // 2))
            yg += g_step

    # 4. 让印刷线条轻微融入纸张微凹凸（避免“电脑画的死板矢量直线”）
    paper = np.asarray(pil, np.float32)
    paper += (n_fine[..., None] * 1.15 * (0.4 + 0.6 * ag))
    return np.clip(paper, 0, 255), line_ys, left_x, right_x


def fuse_ink_and_paper(
    paper: np.ndarray,
    ink_alpha: np.ndarray,
    pen: PenStyle,
    paper_style: PaperStyle,
    rng: np.random.Generator,
    aging: float | None = None,
    vignette: float = 0.12,
) -> np.ndarray:
    """将物理笔锋墨迹与纸面做渗墨、整页压感、纸张微起伏折痕、淡背面透墨与自然光晕融合。"""
    h, w = ink_alpha.shape
    ag = paper_style.aging_default if aging is None else float(aging)

    # 整页自然手写压感缓慢起伏
    pressure_page = 0.91 + 0.11 * np.clip(0.5 + 0.5 * value_noise(h, w, max(140.0, w / 4.5), rng), 0.0, 1.0)
    soft_bleed = gaussian_2d(ink_alpha, pen.bleed_sigma) * pen.bleed_alpha
    ink_eff = np.clip(ink_alpha * 0.93 + soft_bleed, 0.0, 1.0) * pressure_page

    ink_rgb = np.array(pen.ink_rgb, dtype=np.float32)[None, None, :]
    ink_layer = np.clip(ink_rgb + rng.normal(0.0, 3.2, (h, w, 1)).astype(np.float32), 8, 120)

    # 正片叠底 + 混合覆盖（保留纸纹微透墨质感）
    mult = paper * (ink_layer / 255.0 + (1.0 - ink_eff[..., None]) * (1.0 - ink_layer / 255.0))
    blended = paper * (1.0 - ink_eff[..., None] * 0.88) + ink_layer * (ink_eff[..., None] * 0.88)
    page_rgb = 0.56 * mult + 0.44 * blended

    # 纸张柔和起伏与微折痕
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xn, yn = xx / max(1, w - 1), yy / max(1, h - 1)
    fold = value_noise(h, w, max(140.0, w / 3.8), rng)
    fold_grad = np.gradient(fold, axis=1) * 42.0 * ag
    page_rgb = page_rgb * (1.0 + np.clip(fold_grad, -0.045, 0.045))[..., None]

    # 极淡的背面透字感（真实 70–80g 道林纸特征）
    if ag > 0.25 and ink_eff.max() > 0.1:
        ghost = gaussian_2d(np.fliplr(ink_eff), 2.2)
        ghost_shift = np.roll(np.roll(ghost, int(h * 0.012), axis=0), int(w * 0.015), axis=1)
        page_rgb -= ghost_shift[..., None] * (5.2 * ag)

    # 页边自然翻阅微暗 + 方向光照明
    edge = np.exp(-((xn - 0.5) * 2.0) ** 6 * 0.18) * np.exp(-((yn - 0.5) * 2.0) ** 6 * 0.16)
    if paper_style.light_mode == "warm":
        light = 1.02 - 0.08 * ((xn - 0.35) ** 2 + (yn - 0.30) ** 2)
        tint = np.array([1.005, 1.000, 0.988], dtype=np.float32)[None, None, :]
    elif paper_style.light_mode == "cool":
        light = 1.01 - 0.07 * ((xn - 0.45) ** 2 + (yn - 0.35) ** 2)
        tint = np.array([0.988, 0.996, 1.012], dtype=np.float32)[None, None, :]
    else:
        light = 1.015 - 0.075 * ((xn - 0.40) ** 2 + (yn - 0.32) ** 2)
        tint = np.array([1.000, 1.000, 0.996], dtype=np.float32)[None, None, :]

    vig = 1.0 - vignette * (((xn - 0.5) * 2.0) ** 2 + ((yn - 0.5) * 2.0) ** 2) * 0.48
    out = page_rgb * (light * vig * (0.975 + 0.025 * edge))[..., None] * tint
    return np.clip(out, 0, 255)
