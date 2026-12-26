"""
真实场景实拍合成、扫描复印件效果、以及「实拍空本子自动识线贴字」模块（零 OpenCV 依赖）：
1. compose_desk_photo: 本子自然拱曲 + 同步 Alpha 遮罩（绝无黑边穿帮）+ 真实原木书桌柔和落地阴影
2. make_scan_effect: 高对比黑白/灰度复印机扫描件效果
3. detect_notebook_lines & paste_ink_onto_photo:
   自动识别用户实拍空白横线本照片的横线位置与行距，把神经手写笔画精确落到真实横线上并正片叠底融合！
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from .paper import gaussian_2d
from .presets import PenStyle


def _homography(src: list[tuple[float, float]], dst: list[tuple[float, float]]) -> np.ndarray:
    a, b = [], []
    for (x, y), (u, v) in zip(src, dst):
        a.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        a.append([0, 0, 0, x, y, 1, -v * x, -v * y])
        b += [u, v]
    return np.linalg.solve(np.array(a, np.float64), np.array(b, np.float64))


def curl_page_with_alpha(page_pil: Image.Image, amount: float = 0.022) -> tuple[Image.Image, Image.Image]:
    """模拟摊开笔记本纸页的自然轻微卷曲与折光阴影，并同步变换 Alpha 遮罩杜绝黑边穿帮！"""
    w, h = page_pil.size
    cols = 24
    mesh = []
    for i in range(cols):
        x0 = int(round(w * i / cols))
        x1 = int(round(w * (i + 1) / cols))
        u0 = i / cols
        u1 = (i + 1) / cols
        # 左侧装订边微向下压、中右部微向上轻拱
        dy0 = h * amount * math.sin(u0 * math.pi)
        dy1 = h * amount * math.sin(u1 * math.pi)
        mesh.append(((x0, 0, x1, h), (x0, dy0, x0, h + dy0, x1, h + dy1, x1, dy1)))

    curled_rgb = page_pil.transform((w, h), Image.MESH, mesh, Image.BICUBIC)
    alpha_full = Image.new("L", (w, h), 255)
    curled_alpha = alpha_full.transform((w, h), Image.MESH, mesh, Image.BILINEAR)

    # 叠加上柔和的本子书脊与拱起明暗渐变
    arr = np.asarray(curled_rgb, np.float32)
    u = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :, None]
    shade = 1.0 - 0.11 * np.exp(-((u / 0.14) ** 2)) + 0.03 * np.sin(u * math.pi)
    arr = np.clip(arr * shade, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, "RGB"), curled_alpha


def compose_desk_photo(
    page_rgb: np.ndarray,
    desk_bg_path: Path,
    out_path: Path,
    seed: int = 2026,
    target_w: int = 2250,
    target_h: int = 3000,
) -> Path:
    """将 300dpi 真实手写纸面自然摆放到真实原木书桌实景中，带透视、本子微卷曲与柔和自然落影。"""
    rng = np.random.default_rng(seed)
    bg = Image.open(desk_bg_path).convert("RGB")
    bw, bh = bg.size
    # 居中裁切适配 3:4 竖拍比例
    target_ratio = target_w / target_h
    cur_ratio = bw / bh
    if cur_ratio > target_ratio:
        nw = int(round(bh * target_ratio))
        x0 = (bw - nw) // 2
        bg = bg.crop((x0, 0, x0 + nw, bh))
    else:
        nh = int(round(bw / target_ratio))
        y0 = (bh - nh) // 2
        bg = bg.crop((0, y0, bw, y0 + nh))
    bg = bg.resize((target_w, target_h), Image.LANCZOS)

    page_pil = Image.fromarray(np.clip(page_rgb, 0, 255).astype(np.uint8), "RGB")
    curled, curled_a = curl_page_with_alpha(page_pil, amount=0.018)
    pw, ph = curled.size

    # 微俯拍自然透视四角（略有随机手拿微偏角）
    jx = lambda a: float(rng.normal(0.0, a * target_w))
    jy = lambda a: float(rng.normal(0.0, a * target_h))
    dst_quad = [
        (target_w * 0.185 + jx(0.004), target_h * 0.112 + jy(0.004)),
        (target_w * 0.875 + jx(0.004), target_h * 0.132 + jy(0.004)),
        (target_w * 0.888 + jx(0.004), target_h * 0.892 + jy(0.004)),
        (target_w * 0.125 + jx(0.004), target_h * 0.868 + jy(0.004)),
    ]
    src_quad = [(0.0, 0.0), (float(pw), 0.0), (float(pw), float(ph)), (0.0, float(ph))]
    coeffs = tuple(_homography(dst_quad, src_quad))

    warped_page = curled.transform((target_w, target_h), Image.PERSPECTIVE, coeffs, Image.BICUBIC)
    warped_mask = curled_a.transform((target_w, target_h), Image.PERSPECTIVE, coeffs, Image.BILINEAR)
    # 纸边 1px 微抗锯齿柔化，避免生硬贴纸边缘
    warped_mask = warped_mask.filter(ImageFilter.GaussianBlur(0.65))

    # 双层自然阴影（贴边接触暗影 + 柔和扩散桌影）
    sh_far = warped_mask.filter(ImageFilter.GaussianBlur(26.0))
    sh_near = warped_mask.filter(ImageFilter.GaussianBlur(6.0))
    bg_arr = np.asarray(bg, np.float32)

    sh_far_arr = np.roll(np.roll(np.asarray(sh_far, np.float32) / 255.0, 18, axis=0), 14, axis=1)
    sh_near_arr = np.roll(np.roll(np.asarray(sh_near, np.float32) / 255.0, 5, axis=0), 4, axis=1)
    shadow = np.clip(1.0 - 0.24 * sh_far_arr - 0.18 * sh_near_arr, 0.55, 1.0)
    bg_arr *= shadow[..., None]

    # 匹配环境暖日光色调，让纸面融入木桌真实光线
    pg_arr = np.asarray(warped_page, np.float32)
    yy, xx = np.mgrid[0:target_h, 0:target_w].astype(np.float32)
    # 模拟左上窗光柔和照度梯度
    env_light = 1.03 - 0.11 * (xx / target_w) - 0.05 * (yy / target_h)
    pg_arr = np.clip(pg_arr * env_light[..., None], 0, 255)

    m = (np.asarray(warped_mask, np.float32) / 255.0)[..., None]
    comp = bg_arr * (1.0 - m) + pg_arr * m

    # 手机摄像头微颗粒感（极细腻 ISO 噪声）
    comp += rng.normal(0.0, 1.6, comp.shape).astype(np.float32)
    out = Image.fromarray(np.clip(comp, 0, 255).astype(np.uint8), "RGB")
    out.save(out_path, quality=93)
    return out_path


def make_scan_effect(page_rgb: np.ndarray, out_path: Path, seed: int = 2026) -> Path:
    """将手写页转换为真实的办公室/图书馆扫描复印件效果（略高对比、微噪点、轻微倾斜）。"""
    rng = np.random.default_rng(seed)
    im = Image.fromarray(np.clip(page_rgb, 0, 255).astype(np.uint8), "RGB").convert("L")
    im = ImageEnhance.Contrast(im).enhance(1.55)
    im = ImageEnhance.Brightness(im).enhance(1.06)
    arr = np.asarray(im, np.float32)
    # 压白纸底、保留自然碳粉微噪点
    arr = np.clip((arr - 18.0) * 1.12, 0, 252)
    arr += rng.normal(0.0, 2.5, arr.shape).astype(np.float32)
    scan_im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "L")
    angle = float(rng.uniform(-0.55, 0.55))
    scan_im = scan_im.rotate(angle, resample=Image.BICUBIC, fillcolor=248)
    scan_im.convert("RGB").save(out_path, quality=92)
    return out_path


def detect_notebook_lines(photo_path: Path) -> dict:
    """
    从用户实拍/扫描的空白横线纸照片中自动检测横线纵坐标、行距与左右边界（纯 NumPy）。
    返回 {"width", "height", "line_ys", "pitch", "left_x", "right_x"}。
    """
    im = Image.open(photo_path).convert("RGB")
    w, h = im.size
    gray = np.asarray(im.convert("L"), np.float32)

    # 水平谷值响应：横线比上下相邻像素更暗
    valley = np.zeros_like(gray)
    for k in (2, 3, 5, 7):
        up = np.pad(gray, ((k, 0), (0, 0)), mode="edge")[:h, :]
        dn = np.pad(gray, ((0, k), (0, 0)), mode="edge")[k:, :]
        valley = np.maximum(valley, np.minimum(up, dn) - gray)

    # 取页面中部 15%~85% 宽度做水平投影，避免页边阴影干扰
    x0, x1 = int(w * 0.15), int(w * 0.85)
    prof = valley[:, x0:x1].mean(axis=1)
    prof = gaussian_2d(prof[:, None], 1.2)[:, 0]

    # 自相关估计主行距（合理范围：图高的 1.8% ~ 9.5%）
    ac = np.correlate(prof - prof.mean(), prof - prof.mean(), mode="full")[h - 1 :]
    lo = max(14, int(h * 0.018))
    hi = min(h // 3, int(h * 0.095))
    pitch = float(lo + int(np.argmax(ac[lo:hi]))) if hi > lo + 2 else float(h * 0.035)

    # 找局部峰值作为横线 y 坐标
    thr = float(np.percentile(prof, 65) + 0.25 * (prof.max() - np.percentile(prof, 65)))
    min_dist = pitch * 0.72
    cand = np.flatnonzero((prof[1:-1] >= prof[:-2]) & (prof[1:-1] > prof[2:]) & (prof[1:-1] > thr)) + 1
    cand = sorted(cand.tolist(), key=lambda i: -prof[i])
    picked: list[int] = []
    for y in cand:
        if y < h * 0.06 or y > h * 0.96:
            continue
        if all(abs(y - py) >= min_dist for py in picked):
            picked.append(int(y))
    picked.sort()

    # 若检测太少（如白纸或极淡横线），回退均匀网格
    if len(picked) < 5:
        pitch = h * 0.036
        picked = [int(round(h * 0.12 + i * pitch)) for i in range(int((h * 0.78) / pitch))]
    else:
        diffs = np.diff(picked)
        valid_d = diffs[(diffs > pitch * 0.65) & (diffs < pitch * 1.45)]
        if len(valid_d) > 0:
            pitch = float(np.median(valid_d))

    return {
        "width": w,
        "height": h,
        "line_ys": [float(y) for y in picked],
        "pitch": float(pitch),
        "left_x": float(w * 0.11),
        "right_x": float(w * 0.90),
    }


def paste_ink_onto_photo(
    photo_path: Path,
    ink_alpha: np.ndarray,
    pen: PenStyle,
    out_path: Path,
    seed: int = 2026,
) -> Path:
    """将精确对齐横线的手写墨迹以正片叠底 + 局部纸色自适应融合贴到用户自己的实拍纸张上。"""
    rng = np.random.default_rng(seed)
    base = np.asarray(Image.open(photo_path).convert("RGB"), np.float32)
    h, w, _ = base.shape

    soft_bleed = gaussian_2d(ink_alpha, pen.bleed_sigma) * pen.bleed_alpha
    ink_eff = np.clip(ink_alpha * 0.92 + soft_bleed, 0.0, 1.0)

    # 根据纸面局部光照亮度微调墨色深度（暗处阴影里的墨迹同步变深，亮处略透纸色）
    local_lum = np.clip(base.mean(axis=2, keepdims=True) / 235.0, 0.45, 1.12)
    ink_rgb = np.array(pen.ink_rgb, np.float32)[None, None, :] * local_lum
    ink_layer = np.clip(ink_rgb + rng.normal(0.0, 3.0, (h, w, 1)).astype(np.float32), 6, 120)

    mult = base * (ink_layer / 255.0 + (1.0 - ink_eff[..., None]) * (1.0 - ink_layer / 255.0))
    blended = base * (1.0 - ink_eff[..., None] * 0.86) + ink_layer * (ink_eff[..., None] * 0.86)
    out = np.clip(0.62 * mult + 0.38 * blended, 0, 255).astype(np.uint8)
    Image.fromarray(out, "RGB").save(out_path, quality=94)
    return out_path
