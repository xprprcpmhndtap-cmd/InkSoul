"""
逐笔书写过程动画导出引擎：
- 支持导出高清 H.264 MP4（兼容 B 站、小红书、剪映、微信）与流畅 GIF
- 按真实笔顺逐步渲染，呈现“一笔一划凭空写出来”的惊艳视觉效果
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from .nib import draw_physical_stroke
from .presets import PenStyle


def render_writing_animation(
    paper_rgb: np.ndarray,
    recorded_strokes: list[tuple[np.ndarray, float]],
    pen: PenStyle,
    out_gif: Path | None = None,
    out_mp4: Path | None = None,
    width_px: int = 1280,
    max_frames: int = 120,
    fps: int = 24,
    crop_box_ratio: tuple[float, float, float, float] = (0.06, 0.055, 0.94, 0.42),
) -> dict[str, Path]:
    """
    将记录的绝对像素坐标笔画列表渲染为逐笔书写动画（GIF / MP4）。
    """
    outputs: dict[str, Path] = {}
    if not recorded_strokes or (out_gif is None and out_mp4 is None):
        return outputs

    H, W, _ = paper_rgb.shape
    x0 = int(W * crop_box_ratio[0])
    y0 = int(H * crop_box_ratio[1])
    x1 = int(W * crop_box_ratio[2])
    y1 = int(H * crop_box_ratio[3])

    # 自动适配高度，保证为 16 的倍数（H.264 编码器友好）
    cw_hi, ch_hi = max(1, x1 - x0), max(1, y1 - y0)
    vid_w = (width_px // 16) * 16
    vid_h = max(16, (int(round(vid_w * ch_hi / cw_hi)) // 16) * 16)
    sx, sy = vid_w / cw_hi, vid_h / ch_hi

    paper_crop = Image.fromarray(
        np.clip(paper_rgb[y0:y1, x0:x1], 0, 255).astype(np.uint8), "RGB"
    ).resize((vid_w, vid_h), Image.LANCZOS)
    paper_base_f = np.asarray(paper_crop, np.float32)

    vis_strokes: list[tuple[np.ndarray, float]] = []
    for st_abs, pr in recorded_strokes:
        if len(st_abs) == 0:
            continue
        if st_abs[:, 1].max() <= y1 and st_abs[:, 1].min() >= y0:
            st_s = st_abs.copy()
            st_s[:, 0] = (st_s[:, 0] - x0) * sx
            st_s[:, 1] = (st_s[:, 1] - y0) * sy
            vis_strokes.append((st_s, max(0.75, pr * sx * 1.05)))

    if not vis_strokes:
        return outputs

    anim_ink = np.zeros((vid_h, vid_w), dtype=np.float32)
    rgb_frames: list[np.ndarray] = []
    n_st = len(vis_strokes)
    stride = max(1, n_st // max(24, max_frames))
    rng = np.random.default_rng(19)
    ink_c = np.array(pen.ink_rgb, np.float32)[None, None, :]

    # 先放 3 帧干净空纸作为开场呼吸
    blank_u8 = np.clip(paper_base_f, 0, 255).astype(np.uint8)
    for _ in range(3):
        rgb_frames.append(blank_u8)

    for i, (st_s, pr_s) in enumerate(vis_strokes):
        draw_physical_stroke(anim_ink, st_s, base_radius=pr_s, rng=rng, pen=pen, ink_strength=0.95)
        if i % stride == 0 or i == n_st - 1:
            fr = paper_base_f * (1.0 - anim_ink[..., None] * 0.91) + ink_c * (anim_ink[..., None] * 0.91)
            rgb_frames.append(np.clip(fr, 0, 255).astype(np.uint8))

    if out_mp4 is not None:
        import imageio.v2 as imageio

        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        # 尾帧定格 1.5 秒
        hold_n = max(1, int(round(fps * 1.5)))
        writer = imageio.get_writer(
            str(out_mp4),
            fps=fps,
            codec="libx264",
            quality=8,
            pixelformat="yuv420p",
            macro_block_size=16,
        )
        try:
            for fr in rgb_frames:
                writer.append_data(fr)
            for _ in range(hold_n):
                writer.append_data(rgb_frames[-1])
        finally:
            writer.close()
        outputs["mp4"] = out_mp4

    if out_gif is not None:
        out_gif.parent.mkdir(parents=True, exist_ok=True)
        # GIF 压缩宽度至 <=960 并抽帧至 <=65 帧，保持体积轻巧流畅
        gif_w = min(960, vid_w)
        gif_h = int(round(gif_w * vid_h / vid_w))
        step = max(1, len(rgb_frames) // 62)
        sampled = rgb_frames[::step]
        if sampled[-1] is not rgb_frames[-1]:
            sampled.append(rgb_frames[-1])
        pil_frames = [
            Image.fromarray(f, "RGB").resize((gif_w, gif_h), Image.LANCZOS).quantize(colors=128)
            for f in sampled
        ]
        durations = [65] * (len(pil_frames) - 1) + [1500]
        pil_frames[0].save(
            out_gif,
            save_all=True,
            append_images=pil_frames[1:],
            duration=durations,
            loop=0,
            optimize=True,
        )
        outputs["gif"] = out_gif

    return outputs
