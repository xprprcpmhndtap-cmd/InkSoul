"""
物理笔锋渲染器：
- Catmull-Rom 样条曲线等弧长细分（消除折线棱角）
- 速度/曲率耦合笔压模型：起笔轻顿切锋、中段微收腰、转折蓄墨有骨力、末段提锋出尖
- 支持 0.38mm 中性笔 / 0.50mm 签字笔 / F 尖蓝黑钢笔 / 2B 石墨铅笔颗粒质感
"""
from __future__ import annotations

import math

import numpy as np

from .presets import PenStyle


def resample_stroke(pts: np.ndarray, step_px: float = 1.2) -> np.ndarray:
    """对单条原始轨迹做 Catmull-Rom 样条平滑并按等弧长细分。"""
    pts = np.asarray(pts, dtype=np.float32)
    if len(pts) <= 1:
        return pts

    keep = [pts[0]]
    for p in pts[1:]:
        if float(np.hypot(*(p - keep[-1]))) > 0.30:
            keep.append(p)
    pts = np.array(keep, dtype=np.float32)
    if len(pts) <= 1:
        return pts

    if len(pts) == 2:
        d = float(np.hypot(*(pts[1] - pts[0])))
        n = max(2, int(math.ceil(d / step_px)) + 1)
        t = np.linspace(0.0, 1.0, n, dtype=np.float32)[:, None]
        return pts[0] * (1.0 - t) + pts[1] * t

    ext = np.vstack([2.0 * pts[0] - pts[1], pts, 2.0 * pts[-1] - pts[-2]])
    out = []
    for i in range(1, len(ext) - 2):
        p0, p1, p2, p3 = ext[i - 1], ext[i], ext[i + 1], ext[i + 2]
        seg_len = float(np.hypot(*(p2 - p1)))
        n = max(2, int(math.ceil(seg_len / step_px)))
        t = np.linspace(0.0, 1.0, n, endpoint=(i == len(ext) - 3), dtype=np.float32)[:, None]
        t2 = t * t
        t3 = t2 * t
        c = 0.5 * (
            (2.0 * p1)
            + (-p0 + p2) * t
            + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
            + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
        )
        out.append(c)
    return np.vstack(out)


def _stamp_soft_disc(
    canvas: np.ndarray,
    cx: float,
    cy: float,
    r: float,
    strength: float,
    grain: float = 0.0,
    rng: np.random.Generator | None = None,
) -> None:
    h, w = canvas.shape
    x0 = max(0, int(math.floor(cx - r - 1.1)))
    x1 = min(w, int(math.ceil(cx + r + 1.1)) + 1)
    y0 = max(0, int(math.floor(cy - r - 1.1)))
    y1 = min(h, int(math.ceil(cy + r + 1.1)) + 1)
    if x1 <= x0 or y1 <= y0:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    dist = np.hypot(xx - cx, yy - cy)
    cov = np.clip((r + 0.45 - dist) / 0.90, 0.0, 1.0) * strength
    if grain > 0.0 and rng is not None:
        # 2B 铅笔石墨纸纹颗粒
        noise = rng.uniform(1.0 - grain, 1.0 + 0.15 * grain, size=cov.shape).astype(np.float32)
        cov = np.clip(cov * noise, 0.0, 1.0)
    canvas[y0:y1, x0:x1] = np.maximum(canvas[y0:y1, x0:x1], cov)


def draw_physical_stroke(
    canvas: np.ndarray,
    pts_px: np.ndarray,
    base_radius: float,
    rng: np.random.Generator,
    pen: PenStyle,
    ink_strength: float = 0.96,
    scratch_dropout: float = 0.0,
    start_blob: bool = False,
) -> None:
    """在 float32 墨迹强度画布上绘制单条具备物理笔锋（及可选起笔蓄墨/刮纸飞白）的笔画。"""
    if len(pts_px) == 0:
        return
    if len(pts_px) == 1:
        _stamp_soft_disc(
            canvas,
            float(pts_px[0, 0]),
            float(pts_px[0, 1]),
            max(0.8, base_radius * (1.24 if start_blob else 1.08)),
            min(1.0, ink_strength * (1.06 if start_blob else 1.0)),
            pen.pencil_grain,
            rng,
        )
        return

    dense = resample_stroke(pts_px, step_px=max(0.65, base_radius * 0.40))
    n = len(dense)
    if n <= 1:
        _stamp_soft_disc(canvas, float(dense[0, 0]), float(dense[0, 1]), base_radius, ink_strength, pen.pencil_grain, rng)
        return

    diffs = np.diff(dense, axis=0)
    lens = np.hypot(diffs[:, 0], diffs[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(lens)])
    total = max(1e-5, float(cum[-1]))
    u = cum / total

    dirs = diffs / (lens[:, None] + 1e-5)
    curv = np.zeros(n, dtype=np.float32)
    if len(dirs) > 1:
        dots = np.clip(np.sum(dirs[:-1] * dirs[1:], axis=1), -1.0, 1.0)
        curv[1:-1] = np.arccos(dots) / math.pi
        curv = np.convolve(curv, np.array([0.2, 0.6, 0.2], np.float32), mode="same")

    short_factor = min(1.0, total / max(10.0, base_radius * 10.0))

    start_w = 1.0 + pen.start_boost * np.exp(-((u / 0.09) ** 2))
    mid_waist = 1.0 - 0.11 * short_factor * np.sin(np.pi * np.clip(u, 0.0, 1.0))
    tail_t = np.clip((u - pen.tail_start) / max(0.05, 1.0 - pen.tail_start), 0.0, 1.0)
    end_w = 1.0 - pen.tail_taper * short_factor * (tail_t ** 1.45)
    corner_w = 1.0 + pen.corner_boost * np.clip(curv * 2.5, 0.0, 1.0)
    tremor = 1.0 + float(rng.normal(0.0, 0.03))

    radii = np.clip(base_radius * start_w * mid_waist * end_w * corner_w * tremor, 0.45, base_radius * 1.42)
    alphas = np.clip(
        ink_strength
        * (0.90 + 0.10 * np.exp(-((u / 0.12) ** 2)) + 0.10 * np.clip(curv * 2.2, 0.0, 1.0))
        * (1.0 - 0.26 * (tail_t ** 1.8)),
        0.25,
        1.0,
    )
    if scratch_dropout > 0.01 and total > base_radius * 8.0:
        u_mid = float(rng.uniform(0.36, 0.72))
        dip = 1.0 - scratch_dropout * np.exp(-(((u - u_mid) / 0.085) ** 2))
        alphas = np.clip(alphas * dip, 0.18, 1.0)
    if start_blob:
        radii[0] = min(base_radius * 1.48, radii[0] * 1.16)
        alphas[0] = min(1.0, alphas[0] * 1.08)

    for i in range(n):
        _stamp_soft_disc(
            canvas,
            float(dense[i, 0]),
            float(dense[i, 1]),
            float(radii[i]),
            float(alphas[i]),
            pen.pencil_grain,
            rng,
        )
