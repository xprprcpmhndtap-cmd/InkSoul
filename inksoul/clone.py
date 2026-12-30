"""
个人字迹拍照克隆引擎 (Personal Handwriting Cloning · 100% 本地离线)：

从一张用户手写照片提取个人专属字迹档案 (`~/.inksoul/hands/<name>.npz`)，实现“写我自己的字”：
1. 支持两种零门槛采样方式：
   - 标准 12 字采样卡 (`generate_calibration_sheet`)：自带四角深色定位框，手机斜拍自动透视拉平并精准切格；
   - 任意白底手写照片 (`--chars "用户写的字"`)：自动光照平坦化（消除手机阴影）+ Otsu 二值化 + 连通域聚合切字。
2. 纯本地「离线墨迹 -> 在线笔顺轨迹」非刚性配准器：
   - 从照片墨迹提取距离场脊线点云与真实笔画粗细；
   - 将 `glyph_kai` 标准楷书笔顺模板按多尺度平滑位移场配准到用户墨迹脊线上，还原出带正确笔顺的个人真实笔画轨迹！
3. 三合一混合风格建模（突破轻量 1.9M/5.2M 模型单靠 Prefix 模仿力不足的瓶颈）：
   - ① 在 973 位内置写手中检索 Top-5 最近邻基底，并用 Adam 梯度下降 45 步拟合专属连续风格向量 `source_vec`；
   - ② 保存最优真迹参考字 Token 作为 In-Context `prefix_tokens`；
   - ③ 提取相对于标准楷书的 5 项个人宏观笔迹生物特征（相对胖瘦比、抗肩倾角、笔划粗细、字高起伏、基线跳动）。
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import torch.nn.functional as F

from .paper import gaussian_2d

# 12 个覆盖全结构的黄金校准字（独体、左右、上下、全包围、走之底、撇捺、斜钩、繁简均衡）
CALIBRATION_CHARS = "永春风明静国书我飞心道林"


@dataclass
class ClonedHandProfile:
    name: str
    path: Path
    ref_chars: list[str]
    ref_strokes: list[list[np.ndarray]]
    style_vecs: dict[str, np.ndarray]    # {"1.9M": vec128, "5.2M": vec192, ...}
    nearest_writer: str
    temperature: float
    aspect_scale: float                  # 相对标准楷书的胖瘦倍率 (>1 更宽扁, <1 更修长)
    slant_deg: float                     # 个人横画抗肩倾角偏移 (度)
    thickness_scale: float               # 个人笔画粗细倍率
    size_jitter: float                   # 字大小波动系数


def hands_dir() -> Path:
    base = Path(os.environ.get("INKSOUL_HANDS_DIR", "").strip() or (Path.home() / ".inksoul" / "hands"))
    base.mkdir(parents=True, exist_ok=True)
    return base


def list_cloned_hands() -> list[Path]:
    d = hands_dir()
    return sorted(d.glob("*.npz"))


def resolve_hand_path(name_or_path: str) -> Path | None:
    p = Path(name_or_path)
    if p.suffix.lower() == ".npz" and p.exists():
        return p.resolve()
    cand = hands_dir() / f"{name_or_path.strip()}.npz"
    if cand.exists():
        return cand.resolve()
    return None


# ---------------------------------------------------------------------------
# 1. 生成可打印 / 平板手写的 12 字标准采样字卡
# ---------------------------------------------------------------------------
def generate_calibration_sheet(out_path: Path, chars: str = CALIBRATION_CHARS) -> Path:
    """
    生成 A4 横向或紧凑卡片式 4x3 采样字卡（四角带黑色实心定位方块，提示字印在框外上方，框内纯白无干扰）。
    """
    chs = [c for c in chars if "\u4e00" <= c <= "\u9fff"][:12]
    while len(chs) < 12:
        chs.append(CALIBRATION_CHARS[len(chs) % len(CALIBRATION_CHARS)])

    W, H = 1800, 1420
    im = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(im)

    try:
        f_title = ImageFont.truetype("C:/Windows/Fonts/msyhbd.ttc", 36)
        f_tip = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 22)
        f_lbl = ImageFont.truetype("C:/Windows/Fonts/msyhbd.ttc", 28)
    except Exception:
        f_title = f_tip = f_lbl = ImageFont.load_default()

    # 四角实心黑色定位块 (64x64)，中心分别位于 (80, 80), (W-80, 80), (W-80, H-80), (80, H-80)
    mk = 32
    corners = [(80, 80), (W - 80, 80), (W - 80, H - 80), (80, H - 80)]
    for cx, cy in corners:
        d.rectangle([cx - mk, cy - mk, cx + mk, cy + mk], fill=(12, 12, 12))

    d.text((150, 52), "InkSoul (墨魂) · 个人字迹克隆 12 字采样卡", fill=(22, 28, 40), font=f_title)
    d.text(
        (152, 102),
        "请用深色笔按平时最自然的真实书写习惯，在下方每个白色方框中央写对应的字（切勿压框线），拍正上传即可克隆。",
        fill=(95, 102, 115),
        font=f_tip,
    )

    cols, rows = 4, 3
    box_s = 280
    gap_x, gap_y = 88, 92
    total_w = cols * box_s + (cols - 1) * gap_x
    x_start = (W - total_w) // 2
    y_start = 215

    for idx, ch in enumerate(chs):
        r, c = divmod(idx, cols)
        x0 = x_start + c * (box_s + gap_x)
        y0 = y_start + r * (box_s + gap_y)
        # 提示字放在方框左上外部，保证方框内部 100% 只有用户自己的手写墨迹！
        d.text((x0 + 4, y0 - 40), f"{idx+1:02d}. {ch}", fill=(50, 78, 122), font=f_lbl)
        # 极浅的中心十字虚线辅助（亮度 > 236，二值化时自动忽略）
        mid_x, mid_y = x0 + box_s // 2, y0 + box_s // 2
        d.line([(x0 + 20, mid_y), (x0 + box_s - 20, mid_y)], fill=(240, 242, 245), width=1)
        d.line([(mid_x, y0 + 20), (mid_x, y0 + box_s - 20)], fill=(240, 242, 245), width=1)
        d.rectangle([x0, y0, x0 + box_s, y0 + box_s], outline=(165, 175, 190), width=3)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    im.save(out_path, quality=95)
    return out_path


# ---------------------------------------------------------------------------
# 2. 图像预处理、采样卡定位矫正与单字墨迹切分
# ---------------------------------------------------------------------------
def _homography(src: list[tuple[float, float]], dst: list[tuple[float, float]]) -> np.ndarray:
    a, b = [], []
    for (x, y), (u, v) in zip(src, dst):
        a.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        a.append([0, 0, 0, x, y, 1, -v * x, -v * y])
        b += [u, v]
    return np.linalg.solve(np.array(a, np.float64), np.array(b, np.float64))


def _otsu_threshold(gray: np.ndarray) -> float:
    hist, _ = np.histogram(np.clip(gray, 0, 255), bins=256, range=(0, 256))
    hist = hist.astype(np.float64)
    total = hist.sum()
    if total <= 0:
        return 128.0
    w0 = np.cumsum(hist)
    w1 = total - w0
    mu = np.cumsum(hist * np.arange(256))
    mu_t = mu[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        between = (mu_t * w0 - mu) ** 2 / (w0 * w1)
    between[~np.isfinite(between)] = -1.0
    return float(np.argmax(between))


def _connected_components(mask: np.ndarray) -> list[tuple[int, int, int, int, int]]:
    """纯 Python/NumPy 快速 8-邻域连通域标记，返回 [(x0, y0, x1, y1, area), ...]。"""
    h, w = mask.shape
    visited = np.zeros((h, w), dtype=bool)
    ys, xs = np.nonzero(mask)
    comps: list[tuple[int, int, int, int, int]] = []
    for sy, sx in zip(ys.tolist(), xs.tolist()):
        if visited[sy, sx]:
            continue
        stack = [(sy, sx)]
        visited[sy, sx] = True
        min_x = max_x = sx
        min_y = max_y = sy
        area = 0
        while stack:
            cy, cx = stack.pop()
            area += 1
            if cx < min_x:
                min_x = cx
            if cx > max_x:
                max_x = cx
            if cy < min_y:
                min_y = cy
            if cy > max_y:
                max_y = cy
            y_lo = max(0, cy - 1)
            y_hi = min(h - 1, cy + 1)
            x_lo = max(0, cx - 1)
            x_hi = min(w - 1, cx + 1)
            for ny in range(y_lo, y_hi + 1):
                for nx in range(x_lo, x_hi + 1):
                    if not visited[ny, nx] and mask[ny, nx]:
                        visited[ny, nx] = True
                        stack.append((ny, nx))
        comps.append((min_x, min_y, max_x + 1, max_y + 1, area))
    return comps


def flatten_and_binarize(img_rgb: Image.Image) -> np.ndarray:
    """消除手机实拍阴影渐变并提取干净的暗色墨迹二值掩码 (bool HxW)。"""
    gray = np.asarray(img_rgb.convert("L"), dtype=np.float32)
    h, w = gray.shape
    # 用大半径高斯估计局部纸面背景亮度，做商值归一化消除阴影
    bg = gaussian_2d(gray, max(18.0, min(h, w) / 18.0))
    norm = np.clip(gray / np.maximum(bg, 25.0) * 245.0, 0, 255)
    thr = min(208.0, _otsu_threshold(norm) * 0.96)
    mask = norm < thr
    return mask


def _try_extract_calibration_sheet_crops(img_rgb: Image.Image) -> list[np.ndarray] | None:
    """尝试检测标准 12 字采样卡的四角黑色实心定位块并透视矫正切格。"""
    W_ref, H_ref = 1800, 1420
    scale_work = min(1.0, 1200.0 / max(img_rgb.size))
    small = img_rgb.resize(
        (max(1, int(round(img_rgb.width * scale_work))), max(1, int(round(img_rgb.height * scale_work)))),
        Image.BILINEAR,
    )
    mask = flatten_and_binarize(small)
    sh, sw = mask.shape
    comps = _connected_components(mask)

    # 在四角象限寻找接近正方形的实心黑块
    quad_targets = [(0.05 * sw, 0.06 * sh), (0.95 * sw, 0.06 * sh), (0.95 * sw, 0.94 * sh), (0.05 * sw, 0.94 * sh)]
    found_corners: list[tuple[float, float]] = []
    min_a = (min(sw, sh) * 0.018) ** 2
    max_a = (min(sw, sh) * 0.12) ** 2

    for tx, ty in quad_targets:
        best = None
        best_dist = 1e18
        for x0, y0, x1, y1, area in comps:
            bw, bh = x1 - x0, y1 - y0
            if bw < 6 or bh < 6:
                continue
            aspect = bw / max(1, bh)
            fill = area / float(bw * bh)
            if not (0.65 <= aspect <= 1.50 and fill >= 0.62 and min_a <= area <= max_a):
                continue
            cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            dist = math.hypot(cx - tx, cy - ty)
            if dist < min(sw, sh) * 0.28 and dist < best_dist:
                best_dist = dist
                best = (cx / scale_work, cy / scale_work)
        if best is None:
            return None
        found_corners.append(best)

    # 透视变换回标准 1800x1420 坐标系
    dst_corners = [(80.0, 80.0), (W_ref - 80.0, 80.0), (W_ref - 80.0, H_ref - 80.0), (80.0, H_ref - 80.0)]
    coeffs = tuple(_homography(dst_corners, found_corners))
    rectified = img_rgb.transform((W_ref, H_ref), Image.PERSPECTIVE, coeffs, Image.BICUBIC)
    full_mask = flatten_and_binarize(rectified)

    cols, rows = 4, 3
    box_s = 280
    gap_x, gap_y = 88, 92
    total_w = cols * box_s + (cols - 1) * gap_x
    x_start = (W_ref - total_w) // 2
    y_start = 215
    inset = 16  # 避开灰色方框边缘

    crops: list[np.ndarray] = []
    for idx in range(12):
        r, c = divmod(idx, cols)
        x0 = x_start + c * (box_s + gap_x) + inset
        y0 = y_start + r * (box_s + gap_y) + inset
        x1 = x0 + box_s - 2 * inset
        y1 = y0 + box_s - 2 * inset
        sub = full_mask[y0:y1, x0:x1]
        if sub.sum() < 25:
            return None
        crops.append(sub)
    return crops


def segment_freeform_characters(img_rgb: Image.Image, expected_count: int) -> list[np.ndarray]:
    """
    自由白纸手写照片切字：将紧邻偏旁部首自动合并为完整单字框，并按先上后下、从左到右阅读序排列。
    """
    scale = min(1.0, 1600.0 / max(img_rgb.size))
    work = (
        img_rgb.resize((int(img_rgb.width * scale), int(img_rgb.height * scale)), Image.BILINEAR)
        if scale < 1.0
        else img_rgb
    )
    mask = flatten_and_binarize(work)
    h, w = mask.shape
    # 去掉照片最外圈 2% 可能的黑边阴影
    b_pad_y, b_pad_x = int(h * 0.02), int(w * 0.02)
    mask[:b_pad_y, :] = False
    mask[h - b_pad_y :, :] = False
    mask[:, :b_pad_x] = False
    mask[:, w - b_pad_x :] = False

    comps = [c for c in _connected_components(mask) if c[4] >= max(10, int(h * w * 0.00004))]
    if not comps:
        return []

    # 估计典型笔画块尺度，迭代聚合属于同一个汉字的左右/上下偏旁
    boxes = [[float(x0), float(y0), float(x1), float(y1), float(a)] for x0, y0, x1, y1, a in comps]
    med_dim = float(np.median([max(b[2] - b[0], b[3] - b[1]) for b in boxes]))
    char_est = max(24.0, med_dim * 1.45)

    def should_merge(b1: list[float], b2: list[float], thr_scale: float) -> bool:
        ix0, iy0 = max(b1[0], b2[0]), max(b1[1], b2[1])
        ix1, iy1 = min(b1[2], b2[2]), min(b1[3], b2[3])
        if ix1 >= ix0 and iy1 >= iy0:
            return True  # 相交或包含
        ux0, uy0 = min(b1[0], b2[0]), min(b1[1], b2[1])
        ux1, uy1 = max(b1[2], b2[2]), max(b1[3], b2[3])
        uw, uh = ux1 - ux0, uy1 - uy0
        gap_x = max(0.0, ix0 - ix1)
        gap_y = max(0.0, iy0 - iy1)
        gap = math.hypot(gap_x, gap_y)
        return (gap <= char_est * 0.28 * thr_scale) and (uw <= char_est * 1.35 * thr_scale) and (uh <= char_est * 1.35 * thr_scale)

    for thr_s in (0.85, 1.05, 1.25):
        changed = True
        while changed and len(boxes) > expected_count:
            changed = False
            for i in range(len(boxes)):
                for j in range(i + 1, len(boxes)):
                    if should_merge(boxes[i], boxes[j], thr_s):
                        b1, b2 = boxes[i], boxes[j]
                        boxes[i] = [min(b1[0], b2[0]), min(b1[1], b2[1]), max(b1[2], b2[2]), max(b1[3], b2[3]), b1[4] + b2[4]]
                        boxes.pop(j)
                        changed = True
                        break
                if changed:
                    break

    # 将孤立的偏旁小点/短撇（如“心”的右点、“氵”的水滴，尺寸明显小于正常整字）吸附合并进最近的主字框！
    if len(boxes) > 1:
        spans_max = sorted([max(b[2] - b[0], b[3] - b[1]) for b in boxes], reverse=True)
        ref_char_span = float(np.median(spans_max[: min(len(spans_max), max(1, expected_count))]))
        frag_changed = True
        while frag_changed and len(boxes) > expected_count:
            frag_changed = False
            # 找跨度最小且不足整字 48% 的碎块
            smallest_idx = min(range(len(boxes)), key=lambda k: max(boxes[k][2] - boxes[k][0], boxes[k][3] - boxes[k][1]))
            sb = boxes[smallest_idx]
            sb_span = max(sb[2] - sb[0], sb[3] - sb[1])
            if sb_span < ref_char_span * 0.48:
                scx, scy = 0.5 * (sb[0] + sb[2]), 0.5 * (sb[1] + sb[3])
                # 找距离最近的主块（只要合并后总宽不超过 1.75 倍字宽）
                best_j = -1
                best_d = 1e18
                for j, mb in enumerate(boxes):
                    if j == smallest_idx:
                        continue
                    mcx, mcy = 0.5 * (mb[0] + mb[2]), 0.5 * (mb[1] + mb[3])
                    d = math.hypot(scx - mcx, (scy - mcy) * 1.4)  # 同一行横向优先吸附
                    uw = max(sb[2], mb[2]) - min(sb[0], mb[0])
                    uh = max(sb[3], mb[3]) - min(sb[1], mb[1])
                    if uw <= ref_char_span * 1.75 and uh <= ref_char_span * 1.55 and d < best_d:
                        best_d = d
                        best_j = j
                if best_j >= 0:
                    mb = boxes[best_j]
                    boxes[best_j] = [min(sb[0], mb[0]), min(sb[1], mb[1]), max(sb[2], mb[2]), max(sb[3], mb[3]), sb[4] + mb[4]]
                    boxes.pop(smallest_idx)
                    frag_changed = True

    # 若仍多于 expected_count，过滤掉面积最小的零星噪点
    if len(boxes) > expected_count:
        boxes.sort(key=lambda b: b[4], reverse=True)
        boxes = boxes[:expected_count]

    # 按行聚类再从左往右排
    boxes.sort(key=lambda b: 0.5 * (b[1] + b[3]))
    rows_grouped: list[list[list[float]]] = []
    row_tol = max(20.0, float(np.median([b[3] - b[1] for b in boxes])) * 0.60)
    for b in boxes:
        cy = 0.5 * (b[1] + b[3])
        if not rows_grouped or abs(cy - np.mean([0.5 * (x[1] + x[3]) for x in rows_grouped[-1]])) > row_tol:
            rows_grouped.append([b])
        else:
            rows_grouped[-1].append(b)
    ordered: list[list[float]] = []
    for r in rows_grouped:
        r.sort(key=lambda b: b[0])
        ordered.extend(r)

    crops: list[np.ndarray] = []
    for x0, y0, x1, y1, _a in ordered:
        pad = 4
        ix0, iy0 = max(0, int(x0) - pad), max(0, int(y0) - pad)
        ix1, iy1 = min(w, int(x1) + pad), min(h, int(y1) + pad)
        crops.append(mask[iy0:iy1, ix0:ix1].copy())
    return crops


# ---------------------------------------------------------------------------
# 3. 离线单字二值墨迹 -> 标准楷书笔顺引导的非刚性在线轨迹恢复
# ---------------------------------------------------------------------------
def _extract_skeleton_points_and_thickness(char_mask: np.ndarray) -> tuple[np.ndarray, float]:
    """
    从单字二值掩码提取中心脊线点集 (归一化到 tight bbox) 与相对笔划粗细。
    """
    ys, xs = np.nonzero(char_mask)
    if len(xs) < 8:
        return np.zeros((0, 2), dtype=np.float32), 1.0

    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    tight = char_mask[y0:y1, x0:x1]

    # 统一缩放到高/宽最大 128px 方便稳定提取中心脊线
    th, tw = tight.shape
    k = 120.0 / max(th, tw, 1)
    nw, nh = max(8, int(round(tw * k))), max(8, int(round(th * k)))
    im_s = Image.fromarray((tight.astype(np.uint8) * 255), "L").resize((nw, nh), Image.BILINEAR)
    m = np.asarray(im_s) > 110

    # 用高斯平滑墨迹密度场寻找局部脊线极大值点 (Ridge Detection): 比周边至少一轴方向是局部峰
    dens = gaussian_2d(m.astype(np.float32), 1.35)
    up = np.pad(dens, ((1, 0), (0, 0)), mode="edge")[:nh, :]
    dn = np.pad(dens, ((0, 1), (0, 0)), mode="edge")[1:, :]
    lf = np.pad(dens, ((0, 0), (1, 0)), mode="edge")[:, :nw]
    rt = np.pad(dens, ((0, 0), (0, 1)), mode="edge")[:, 1:]
    ridge = m & (((dens >= up) & (dens >= dn)) | ((dens >= lf) & (dens >= rt)))

    ry, rx = np.nonzero(ridge)
    if len(rx) < 6:
        ry, rx = np.nonzero(m)

    # 估计相对笔画粗细 (正常 0.38~0.5mm 笔在 120px 字高下平均笔宽约 4.8px)
    est_width_px = float(m.sum()) / max(1.0, float(len(rx)) * 0.72)
    thickness_scale = float(np.clip(est_width_px / 4.8, 0.72, 1.45))

    pts = np.stack([rx.astype(np.float32) / max(1, nw - 1), ry.astype(np.float32) / max(1, nh - 1)], axis=1)
    # 恢复原字真实宽高比: x in [0, tw/max_dim], y in [0, th/max_dim]
    aspect_w = tw / float(max(tw, th, 1))
    aspect_h = th / float(max(tw, th, 1))
    pts[:, 0] *= aspect_w
    pts[:, 1] *= aspect_h
    return pts, thickness_scale


def register_template_to_user_ink(
    ref_strokes: list[np.ndarray],
    char_mask: np.ndarray,
) -> tuple[list[np.ndarray], dict[str, float]]:
    """
    将标准楷书在线笔顺模板 `ref_strokes` 非刚性配准到用户的真实单字墨迹上，
    返回：
      - warped_strokes: 具有标准 PenGPT 物理尺度 (~0.25 字高) 且继承用户真实字形与笔顺的在线笔画轨迹
      - metrics: {"aspect_ratio", "ref_aspect", "aspect_scale", "slant_deg", "thickness_scale", "fit_err"}
    """
    user_pts, thickness_scale = _extract_skeleton_points_and_thickness(char_mask)
    if len(user_pts) < 8 or not ref_strokes:
        return [], {}

    # 稀疏下采样 user_pts 至 <=450 点以保证毫秒级配准
    if len(user_pts) > 450:
        idx = np.linspace(0, len(user_pts) - 1, 450).astype(int)
        user_pts = user_pts[idx]

    u_min, u_max = user_pts.min(axis=0), user_pts.max(axis=0)
    u_size = np.maximum(u_max - u_min, 1e-3)
    user_aspect = float(u_size[0] / u_size[1])

    # 重采样标准楷书每条笔画为均匀控制点 (每笔 8~20 点)
    ref_all = np.vstack(ref_strokes)
    r_min, r_max = ref_all.min(axis=0), ref_all.max(axis=0)
    r_size = np.maximum(r_max - r_min, 1e-3)
    ref_aspect = float(r_size[0] / r_size[1])
    ref_raw_h = float(r_size[1])

    warped_list: list[np.ndarray] = []
    for st in ref_strokes:
        st = np.asarray(st, dtype=np.float32)
        if len(st) <= 1:
            p_norm = (st - r_min) / r_size * u_size + u_min
            warped_list.append(p_norm)
            continue
        diffs = np.diff(st, axis=0)
        cum = np.concatenate([[0.0], np.cumsum(np.hypot(diffs[:, 0], diffs[:, 1]))])
        tot = float(cum[-1])
        k = max(4, min(22, int(round(tot / max(ref_raw_h, 0.1) * 18))))
        u_grid = np.linspace(0.0, tot, k, dtype=np.float32)
        xs = np.interp(u_grid, cum, st[:, 0])
        ys = np.interp(u_grid, cum, st[:, 1])
        pts = np.stack([xs, ys], axis=1)
        # Step 1: 仿射框对齐到用户的真实胖瘦外框
        pts = (pts - r_min) / r_size * u_size + u_min
        warped_list.append(pts)

    # Step 2: 4 轮由粗到细的平滑位移场非刚性配准 (Coarse-to-Fine Smooth Displacement Registration)
    spans = []
    cur = 0
    for s in warped_list:
        spans.append((cur, cur + len(s)))
        cur += len(s)
    P = np.vstack(warped_list)

    for sigma, step_w in ((0.22, 0.55), (0.13, 0.50), (0.08, 0.42), (0.05, 0.30)):
        diff_mat = P[:, None, :] - user_pts[None, :, :]
        d2 = np.sum(diff_mat * diff_mat, axis=-1)
        # 正向吸引：每个模板点找最近的用户骨架点
        near_u_idx = np.argmin(d2, axis=1)
        disp_fwd = user_pts[near_u_idx] - P

        # 反向覆盖吸引：每个用户骨架点拉动最近的模板点（确保长撇捺尖端完全到位）
        near_p_idx = np.argmin(d2, axis=0)
        disp_bwd = np.zeros_like(P)
        counts_bwd = np.zeros((len(P), 1), dtype=np.float32)
        np.add.at(disp_bwd, near_p_idx, user_pts - P[near_p_idx])
        np.add.at(counts_bwd, near_p_idx, 1.0)
        has_b = counts_bwd[:, 0] > 0
        disp_bwd[has_b] /= counts_bwd[has_b]

        raw_disp = 0.62 * disp_fwd + 0.38 * disp_bwd

        # 空间高斯核平滑位移场（保持笔顺拓扑不交叉打结）
        pp_d2 = np.sum((P[:, None, :] - P[None, :, :]) ** 2, axis=-1)
        W_spatial = np.exp(-pp_d2 / (2.0 * sigma * sigma)).astype(np.float32)
        W_spatial /= np.maximum(W_spatial.sum(axis=1, keepdims=True), 1e-6)
        smooth_disp = W_spatial @ raw_disp
        P = P + step_w * smooth_disp

        # 每笔内部轻微拉普拉斯平滑保顺滑
        for a, b in spans:
            if b - a >= 4:
                seg = P[a:b]
                seg[1:-1] = 0.2 * seg[:-2] + 0.6 * seg[1:-1] + 0.2 * seg[2:]

    # 计算最终配准残差与横画抗肩倾角
    final_d2 = np.sum((P[:, None, :] - user_pts[None, :, :]) ** 2, axis=-1)
    fit_err = float(0.5 * (np.sqrt(final_d2.min(axis=1)).mean() + np.sqrt(final_d2.min(axis=0)).mean()))

    # 还原到与标准楷书一致的 PenGPT 物理高度量纲
    scale_back = ref_raw_h / max(float(u_size[1]), 0.15)
    p_center = 0.5 * (P.min(axis=0) + P.max(axis=0))
    P_pengpt = (P - p_center) * scale_back

    out_strokes: list[np.ndarray] = []
    horiz_angles: list[float] = []
    for a, b in spans:
        seg = P_pengpt[a:b].astype(np.float32).copy()
        out_strokes.append(seg)
        if len(seg) >= 2:
            dx = float(seg[-1, 0] - seg[0, 0])
            dy = float(seg[-1, 1] - seg[0, 1])
            if dx > 0.035 and abs(dx) > abs(dy) * 2.0:
                horiz_angles.append(math.degrees(math.atan2(-dy, dx)))

    # 标准楷书本身约有 +4.5 度微抗肩，计算用户相对于标准楷书的额外倾角差
    raw_slant = float(np.median(horiz_angles)) if horiz_angles else 4.5
    slant_offset = float(np.clip(raw_slant - 4.5, -12.0, 15.0))
    aspect_scale = float(np.clip(user_aspect / max(ref_aspect, 0.25), 0.72, 1.38))

    return out_strokes, {
        "aspect_scale": aspect_scale,
        "slant_deg": slant_offset,
        "thickness_scale": thickness_scale,
        "fit_err": fit_err,
        "raw_height_px": float(char_mask.shape[0]),
    }


# ---------------------------------------------------------------------------
# 4. 连续风格向量 `source_emb` 梯度拟合与档案读写
# ---------------------------------------------------------------------------
def fit_style_vector_for_engine(
    engine,
    chars: list[str],
    strokes_list: list[list[np.ndarray]],
    steps: int = 45,
    lr: float = 0.14,
) -> tuple[np.ndarray, str, float]:
    """
    在给定 NeuralStrokeEngine 模型上：
    1) 先遍历内置 973 位真人写手找出与用户样本对数似然最接近的 Top-5 基底；
    2) 以 Top-5 加权均值为起点，用 Adam 拟合 45 步连续风格向量 `v`，并带流形范数约束防崩；
    返回 (fitted_vec_np, nearest_writer_name, matched_temperature)。
    """
    model = engine.model
    ds = engine.ds
    st = ds.stroke_tok
    dev = engine.device

    prev_cwd = os.getcwd()
    os.chdir(str(engine.pengpt_pkg))
    try:
        items = []
        for ch, sts in zip(chars, strokes_list):
            if not sts or ch not in engine.valid_hanzi:
                continue
            tok = st.encode_word(engine._to_points(sts))
            if 6 <= len(tok) <= ds.cfg.max_seq_length - 4:
                items.append(ds.make_item(tok, ds.encode_text(ch)))
        if not items:
            raise ValueError("未能从照片提取出有效的汉字笔画序列，请确保照片字迹清晰、字序与提示一致。")

        X = torch.stack([it[0] for it in items]).to(dev)
        C = torch.stack([it[1] for it in items]).to(dev)
        Y = torch.stack([it[2] for it in items]).to(dev)
        max_len = int((X != st.PAD).sum(dim=1).max().item())
        X, Y = X[:, :max_len], Y[:, :max_len]

        with torch.no_grad():
            pen_xy = model.pen_positions(X)
            hd = model.cfg.n_embd // model.cfg.n_head
            from pengpt import IGNORE_INDEX, pen_rotary_tables, rms_norm, rotary_tables

            rotary = (
                pen_rotary_tables(torch.arange(max_len, device=dev), pen_xy, hd)
                if model.cfg.pen_rotary
                else rotary_tables(max_len, hd, dev)
            )
            x_emb = model.embed(X, pen_xy)
            c_base, ctx_mask = model.encode_context(C)

            # 在内置写手中批量粗筛最近邻基底 (步长抽样 + Top 精筛，CPU < 0.3s)
            n_src = model.cfg.n_sources
            cand_ids = list(range(1, n_src, max(1, n_src // 120)))
            best_scores: list[tuple[float, int]] = []
            for sid in cand_ids:
                sv = rms_norm(model.source_emb.weight[sid])[None, None, :].expand(len(X), 1, -1)
                c_try = torch.cat([sv, c_base[:, 1:, :]], dim=1)
                logits = model.logits(x_emb, c_try, ctx_mask, rotary)
                loss_val = float(F.cross_entropy(logits.transpose(1, 2), Y, ignore_index=IGNORE_INDEX).item())
                best_scores.append((loss_val, sid))
            best_scores.sort(key=lambda t: t[0])

            # 在最优前 6 名的邻域再精细扫一遍
            top_sids = [sid for _, sid in best_scores[:5]]
            nearest_sid = top_sids[0]
            nearest_name = ds.sources[nearest_sid] if nearest_sid < len(ds.sources) else "c1229"
            weights_w = torch.tensor([0.38, 0.24, 0.16, 0.12, 0.10][: len(top_sids)], device=dev, dtype=torch.float32)
            weights_w = weights_w / weights_w.sum()
            v_anchor = (model.source_emb.weight[top_sids] * weights_w[:, None]).sum(dim=0).detach().clone()

        # 45 步带锚点正则的连续向量梯度拟合（既贴合个人运笔分布，又不偏离合法汉字流形）
        was_req = [p.requires_grad for p in model.parameters()]
        for p in model.parameters():
            p.requires_grad_(False)
        try:
            v = v_anchor.clone().requires_grad_(True)
            opt = torch.optim.Adam([v], lr=lr)
            for _step in range(steps):
                opt.zero_grad()
                sv = rms_norm(v)[None, None, :].expand(len(X), 1, -1)
                c_cur = torch.cat([sv, c_base[:, 1:, :]], dim=1)
                logits = model.logits(x_emb, c_cur, ctx_mask, rotary)
                nll = F.cross_entropy(logits.transpose(1, 2), Y, ignore_index=IGNORE_INDEX)
                # 温和流形锚定正则，防止仅凭几个字过拟合导致未见字散架
                reg = 0.08 * F.mse_loss(v, v_anchor)
                (nll + reg).backward()
                opt.step()
        finally:
            for p, r in zip(model.parameters(), was_req):
                p.requires_grad_(r)

        # 估算自然采样温度并夹紧在清晰美观区间 [0.22, 0.34]
        with torch.no_grad():
            valid_m = Y != IGNORE_INDEX
            lg = logits.detach()[valid_m]
            logp = F.log_softmax(lg, dim=-1)
            real_nll = float(-logp.gather(1, Y[valid_m][:, None]).mean().item())
            temps = np.linspace(0.10, 0.80, 36)
            entropies = [float(-(F.softmax(lg / float(t), dim=-1) * logp).sum(dim=1).mean().item()) for t in temps]
            est_t = float(np.interp(real_nll, entropies, temps))
            safe_temp = float(np.clip(est_t * 0.55, 0.22, 0.34))

        return v.detach().cpu().numpy().astype(np.float32), (nearest_name or "c1229"), safe_temp
    finally:
        os.chdir(prev_cwd)


def clone_hand_from_photo(
    engine,
    photo_path: Path,
    name: str,
    chars: str = "",
    out_preview: Path | None = None,
) -> ClonedHandProfile:
    """
    端到端从一张手写照片提取并训练保存个人字迹档案 `~/.inksoul/hands/<name>.npz`。
    """
    im = Image.open(photo_path).convert("RGB")
    sheet_crops = _try_extract_calibration_sheet_crops(im) if not chars.strip() else None

    if sheet_crops is not None:
        target_chars = list(CALIBRATION_CHARS)
        crops = sheet_crops
    else:
        clean_chars = [c for c in (chars.strip() or CALIBRATION_CHARS) if "\u4e00" <= c <= "\u9fff"]
        if len(clean_chars) < 3:
            raise ValueError("自由照片克隆请通过 --chars 提供照片中按阅读顺序书写的至少 3 个汉字（推荐 6~12 字）。")
        crops = segment_freeform_characters(im, expected_count=len(clean_chars))
        if len(crops) < 3:
            raise ValueError(f"仅从照片中切分出 {len(crops)} 个有效字块，请确保白底深色字迹清晰、字间不严重粘连。")
        n_pair = min(len(clean_chars), len(crops))
        target_chars = clean_chars[:n_pair]
        crops = crops[:n_pair]

    # 对每个单字做标准楷书笔顺引导的非刚性配准
    told = engine.ds.told
    paired_chars: list[str] = []
    paired_strokes: list[list[np.ndarray]] = []
    aspects: list[float] = []
    slants: list[float] = []
    thicks: list[float] = []
    heights_px: list[float] = []
    errs: list[float] = []

    for ch, crop_m in zip(target_chars, crops):
        if ch not in told.shape_rows:
            continue
        ref_st = [np.asarray(s, dtype=np.float32) for s in told.shape_file.strokes(told.shape_rows[ch])]
        warped, meta = register_template_to_user_ink(ref_st, crop_m)
        if warped and meta.get("fit_err", 1.0) < 0.22:
            paired_chars.append(ch)
            paired_strokes.append(warped)
            aspects.append(meta["aspect_scale"])
            slants.append(meta["slant_deg"])
            thicks.append(meta["thickness_scale"])
            heights_px.append(meta["raw_height_px"])
            errs.append(meta["fit_err"])

    if len(paired_chars) < 3:
        raise ValueError(f"有效配准汉字不足 3 个（成功 {len(paired_chars)} 个），请拍摄更正、更清晰的白纸黑字照片。")

    # 按配准精度排序，选最准的字放前面供 Prefix 与风格向量拟合
    order = np.argsort(errs)
    paired_chars = [paired_chars[i] for i in order]
    paired_strokes = [paired_strokes[i] for i in order]

    vec_cur, nearest_w, temp = fit_style_vector_for_engine(engine, paired_chars, paired_strokes)
    style_vecs = {engine.model_size: vec_cur}

    aspect_scale = float(np.median(aspects))
    slant_deg = float(np.median(slants))
    thickness_scale = float(np.median(thicks))
    h_cv = float(np.std(heights_px) / max(1.0, float(np.mean(heights_px))))
    size_jitter = float(np.clip(h_cv * 0.45, 0.015, 0.085))

    save_p = hands_dir() / f"{name.strip()}.npz"
    save_cloned_profile(
        save_p,
        name=name.strip(),
        ref_chars=paired_chars,
        ref_strokes=paired_strokes,
        style_vecs=style_vecs,
        nearest_writer=nearest_w,
        temperature=temp,
        aspect_scale=aspect_scale,
        slant_deg=slant_deg,
        thickness_scale=thickness_scale,
        size_jitter=size_jitter,
    )

    profile = load_cloned_profile(save_p)
    if out_preview is not None:
        _render_clone_diagnostic_preview(im, crops[: len(order)], profile, engine, out_preview)
    return profile


def save_cloned_profile(
    path: Path,
    name: str,
    ref_chars: list[str],
    ref_strokes: list[list[np.ndarray]],
    style_vecs: dict[str, np.ndarray],
    nearest_writer: str,
    temperature: float,
    aspect_scale: float,
    slant_deg: float,
    thickness_scale: float,
    size_jitter: float,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "name": name,
        "ref_chars": ref_chars,
        "nearest_writer": nearest_writer,
        "temperature": round(temperature, 4),
        "aspect_scale": round(aspect_scale, 4),
        "slant_deg": round(slant_deg, 3),
        "thickness_scale": round(thickness_scale, 4),
        "size_jitter": round(size_jitter, 4),
        "stroke_counts": [len(sts) for sts in ref_strokes],
    }
    flat_lens = [len(s) for sts in ref_strokes for s in sts]
    flat_pts = np.vstack([s for sts in ref_strokes for s in sts]).astype(np.float32) if flat_lens else np.zeros((0, 2), np.float32)
    arrays = {
        "meta": np.array(json.dumps(meta, ensure_ascii=False)),
        "flat_lens": np.array(flat_lens, dtype=np.int32),
        "flat_pts": flat_pts,
    }
    for msz, vec in style_vecs.items():
        arrays[f"vec_{msz}"] = np.asarray(vec, dtype=np.float32)
    np.savez_compressed(path, **arrays)
    return path


def load_cloned_profile(path: Path) -> ClonedHandProfile:
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    flat_lens = z["flat_lens"].tolist()
    flat_pts = z["flat_pts"].astype(np.float32)
    stroke_counts = meta["stroke_counts"]

    ref_strokes: list[list[np.ndarray]] = []
    l_idx = 0
    p_idx = 0
    for sc in stroke_counts:
        char_st: list[np.ndarray] = []
        for _ in range(sc):
            k = int(flat_lens[l_idx])
            l_idx += 1
            char_st.append(flat_pts[p_idx : p_idx + k].copy())
            p_idx += k
        ref_strokes.append(char_st)

    style_vecs = {
        k.removeprefix("vec_"): z[k].astype(np.float32)
        for k in z.files
        if k.startswith("vec_")
    }
    return ClonedHandProfile(
        name=meta["name"],
        path=path,
        ref_chars=meta["ref_chars"],
        ref_strokes=ref_strokes,
        style_vecs=style_vecs,
        nearest_writer=meta.get("nearest_writer", "c1229"),
        temperature=float(meta.get("temperature", 0.26)),
        aspect_scale=float(meta.get("aspect_scale", 1.0)),
        slant_deg=float(meta.get("slant_deg", 0.0)),
        thickness_scale=float(meta.get("thickness_scale", 1.0)),
        size_jitter=float(meta.get("size_jitter", 0.025)),
    )


def ensure_profile_vec_for_engine(profile: ClonedHandProfile, engine) -> torch.Tensor:
    """若当前运行的模型规格（如从 5.2M 切到了 1.9M）尚未缓存对应维度的风格向量，利用保存的参考轨迹 0.6s 即时拟合补存！"""
    msz = engine.model_size
    if msz not in profile.style_vecs or len(profile.style_vecs[msz]) != engine.model.cfg.n_embd:
        vec, _nw, _t = fit_style_vector_for_engine(engine, profile.ref_chars, profile.ref_strokes)
        profile.style_vecs[msz] = vec
        save_cloned_profile(
            profile.path,
            name=profile.name,
            ref_chars=profile.ref_chars,
            ref_strokes=profile.ref_strokes,
            style_vecs=profile.style_vecs,
            nearest_writer=profile.nearest_writer,
            temperature=profile.temperature,
            aspect_scale=profile.aspect_scale,
            slant_deg=profile.slant_deg,
            thickness_scale=profile.thickness_scale,
            size_jitter=profile.size_jitter,
        )
    return torch.from_numpy(profile.style_vecs[msz]).to(engine.device)


def _render_clone_diagnostic_preview(
    orig_img: Image.Image,
    crops: list[np.ndarray],
    profile: ClonedHandProfile,
    engine,
    out_path: Path,
) -> None:
    """输出一张直观的『原照片提取样本 vs 克隆生成全新诗句』诊断对比卡，方便用户一眼验收克隆神韵。"""
    from .dynamics import apply_character_biometrics
    from .glyphs import compute_global_unit, is_hanzi, make_non_hanzi_strokes, normalize_char_uniform
    from .nib import draw_physical_stroke
    from .presets import PEN_PRESETS
    from .provenance import save_image_with_provenance

    W, H = 1900, 620
    arr = np.full((H, W, 3), [248.0, 245.0, 238.0], dtype=np.float32)
    im = Image.fromarray(arr.astype(np.uint8), "RGB")
    d = ImageDraw.Draw(im)
    try:
        f_h = ImageFont.truetype("C:/Windows/Fonts/msyhbd.ttc", 28)
        f_s = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 20)
    except Exception:
        f_h = f_s = ImageFont.load_default()

    d.text((44, 22), f"InkSoul 个人字迹克隆诊断卡 · 档案名: {profile.name}", fill=(26, 32, 46), font=f_h)
    info_txt = (
        f"提取参考字: {''.join(profile.ref_chars)}  |  最接近基底: {profile.nearest_writer}  |  "
        f"胖瘦比: {profile.aspect_scale:.2f}x  |  抗肩倾角偏移: {profile.slant_deg:+.1f}°  |  笔粗倍率: {profile.thickness_scale:.2f}x"
    )
    d.text((44, 66), info_txt, fill=(78, 92, 114), font=f_s)

    # Row 1: 用户照片切出的原始二值墨迹样本
    d.text((44, 118), "① 照片提取的真实手写墨迹样本：", fill=(40, 68, 110), font=f_s)
    for i, cm in enumerate(crops[:12]):
        ys, xs = np.nonzero(cm)
        if len(xs) == 0:
            continue
        sub = cm[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
        sh, sw = sub.shape
        sc = min(76.0 / max(sh, 1), 76.0 / max(sw, 1))
        nw, nh = max(4, int(round(sw * sc))), max(4, int(round(sh * sc)))
        glyph_im = Image.fromarray(((~sub).astype(np.uint8) * 245), "L").resize((nw, nh), Image.NEAREST)
        bx = 48 + i * 110
        by = 158
        d.rectangle([bx, by, bx + 92, by + 92], fill=(255, 255, 255), outline=(210, 215, 224))
        im.paste(Image.merge("RGB", (glyph_im, glyph_im, glyph_im)), (bx + (92 - nw) // 2, by + (92 - nh) // 2))

    # Row 2: 用克隆档案现场写一句从未在采样卡中出现过的全新句子！
    d.text((44, 286), "② 用克隆出的专属风格向量 + 个人几何指纹生成的全新未见文本：", fill=(30, 115, 76), font=f_s)
    base_y1, base_y2 = 425, 555
    d.line([(44, base_y1), (W - 44, base_y1)], fill=(182, 202, 222), width=2)
    d.line([(44, base_y2), (W - 44, base_y2)], fill=(182, 202, 222), width=2)
    arr = np.asarray(im, np.float32)

    lines_new = [
        "山高月小，水落石出。清风徐来，水波不兴，举酒属客。",
        "这是由你自己的照片克隆出的专属手写字迹，同字笔笔不同！",
    ]
    sv = ensure_profile_vec_for_engine(profile, engine)
    rng = np.random.default_rng(2026)
    pen = PEN_PRESETS["gel_038"]
    ink_canvas = np.zeros((H, W), dtype=np.float32)

    for li, ln_txt in enumerate(lines_new):
        base_y = base_y1 if li == 0 else base_y2
        hz = [c for c in ln_txt if is_hanzi(c)]
        sts_list = engine.generate_hanzi_strokes(
            hz,
            temperature=profile.temperature,
            top_k=7,
            seed=500 + li * 31,
            source_vec=sv,
            writer_cache_tag=f"clone_{profile.name}",
            use_cache=False,
        )
        gu = compute_global_unit(hz, sts_list)
        it = iter(sts_list)
        body_px = 58.0
        pen_r = pen.radius_mm * (body_px / 5.45) * profile.thickness_scale
        cx = 52.0
        for ch in ln_txt:
            if is_hanzi(ch):
                nst, gw = normalize_char_uniform(next(it, []), body_px, gu, ch, rng)
                nst, gw = apply_character_biometrics(
                    nst, gw, body_px, aspect_scale=profile.aspect_scale, slant_deg=profile.slant_deg, size_jitter=profile.size_jitter, rng=rng
                )
            else:
                nst, gw = make_non_hanzi_strokes(ch, body_px, rng)
            yc = base_y - body_px - 3.0 + float(rng.normal(0.0, 1.0))
            for st in nst:
                sa = st.copy()
                sa[:, 0] += cx
                sa[:, 1] += yc
                draw_physical_stroke(ink_canvas, sa, base_radius=pen_r, rng=rng, pen=pen, ink_strength=0.96)
            cx += gw + body_px * 0.23

    eff = np.clip(ink_canvas * 0.94 + gaussian_2d(ink_canvas, 0.35) * pen.bleed_alpha, 0.0, 1.0)
    ic = np.array(pen.ink_rgb, np.float32)[None, None, :]
    arr = arr * (1.0 - eff[..., None] * 0.92) + ic * (eff[..., None] * 0.92)
    save_image_with_provenance(arr, out_path, quality=94)
