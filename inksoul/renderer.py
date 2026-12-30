"""
InkSoul 整页排版、多页自动分页、10 大风格图鉴与实拍贴字总控。
"""
from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .animate import render_writing_animation
from .clone import ensure_profile_vec_for_engine, load_cloned_profile
from .dynamics import (
    DynamicsConfig,
    InkFlowSimulator,
    apply_character_biometrics,
    compute_line_state,
    effective_sampling_temperature,
    inject_line_mistakes,
)
from .engine import NeuralStrokeEngine, get_repo_root
from .glyphs import (
    CLOSE_PUNCT,
    OPEN_PUNCT,
    compute_global_unit,
    is_hanzi,
    make_non_hanzi_strokes,
    normalize_char_uniform,
)
from .nib import draw_physical_stroke
from .paper import fuse_ink_and_paper, gaussian_2d, make_paper_canvas
from .photo import compose_desk_photo, detect_notebook_lines, make_scan_effect, paste_ink_onto_photo
from .presets import PAPER_PRESETS, PEN_PRESETS, WRITER_PRESETS, PaperStyle, PenStyle, WriterPreset
from .provenance import save_image_with_provenance


@dataclass
class RenderResult:
    pages_flat: list[Path]
    pages_desk: list[Path]
    pages_scan: list[Path]
    animation: dict[str, Path]
    hanzi_count: int
    gen_seconds: float


_EN_WORD_RE = re.compile(r"[A-Za-z]+(?:['’\-][A-Za-z]+)*")

# 为中文风格智能匹配高颜值英文真人写手（也可显式指定 en_writer）
EN_WRITER_MAP: dict[str, str] = {
    "S1": "tbgxs",   # 清爽工整英文正楷
    "S2": "8auhv",   # 清秀英伦半连笔斜体
    "S3": "8auhv",   # 优雅钢笔斜体
    "S4": "tbgxs",
    "S5": "8auhv",
    "S6": "m9ul3",
    "S7": "8auhv",
    "S8": "oi5r0",   # 古典英文花体连笔 Cursive
    "S9": "8auhv",
    "S10": "8auhv",
}


def _normalize_en_word_strokes(
    strokes: list[np.ndarray],
    target_h_px: float,
    rng: np.random.Generator,
) -> tuple[list[np.ndarray], float]:
    """
    将英文 PenGPT 原生坐标（y=0 为英文基线，大写高 ~0.22）映射到单行像素坐标系 (0..target_h_px)，
    使英文基线稳稳落在横线上方，下伸字母 (g, y, p, j, q) 自然微越横线！
    """
    if not strokes:
        return [], target_h_px * 0.5
    all_p = np.vstack(strokes)
    min_x, max_x = float(all_p[:, 0].min()), float(all_p[:, 0].max())
    scale = (target_h_px * 0.80 / 0.22) * float(rng.uniform(0.98, 1.02))
    baseline_y = target_h_px * 0.96
    out = []
    for st in strokes:
        s = st.copy().astype(np.float32)
        s[:, 0] = (s[:, 0] - min_x) * scale
        s[:, 1] = s[:, 1] * scale + baseline_y
        out.append(s)
    adv_w = max(target_h_px * 0.28, (max_x - min_x) * scale)
    return out, adv_w


def _tokenize_mixed_segment(segment: str, use_en_neural: bool) -> list[tuple[str, str]]:
    """
    将一段文本切分为 ('hanzi'|'en_word'|'other', text) 序列。
    当启用英文神经网络模型时，连续英文词（如 "Shall", "summer's", "day?"）作为整词 token，
    既能写出真人连笔英文，又能天然避免英文单词在行尾被拦腰截断！
    """
    if not use_en_neural:
        return [("hanzi" if is_hanzi(ch) else "other", ch) for ch in segment]
    items: list[tuple[str, str]] = []
    pos = 0
    for m in _EN_WORD_RE.finditer(segment):
        for ch in segment[pos : m.start()]:
            items.append(("hanzi" if is_hanzi(ch) else "other", ch))
        word = m.group(0).replace("’", "'")
        items.append(("en_word", word))
        pos = m.end()
    for ch in segment[pos:]:
        items.append(("hanzi" if is_hanzi(ch) else "other", ch))
    return items
def _load_ui_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in (
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "/System/Library/Fonts/PingFang.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    ):
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    return ImageFont.load_default()


def render_style_gallery(
    engine: NeuralStrokeEngine,
    out_path: Path,
    presets: list[WriterPreset] | None = None,
    sample_text: str = "春风拂面，传承弘扬“两路”精神，在平凡中坚守担当。2026 AI笔记！",
) -> Path:
    """渲染全部精选高颜值真人字迹（默认 S1~S10 共 10 组）的横向高清对比图。"""
    plist = presets or WRITER_PRESETS
    row_h = 186
    W = 2280
    H = 104 + len(plist) * row_h + 24

    arr = np.full((H, W, 3), [248.0, 245.0, 238.0], dtype=np.float32)
    im_hdr = Image.fromarray(arr.astype(np.uint8), "RGB")
    dh = ImageDraw.Draw(im_hdr)
    f_hdr = _load_ui_font(30)
    f_lbl = _load_ui_font(22)
    f_sub = _load_ui_font(18)

    dh.text(
        (52, 26),
        f"InkSoul (墨魂) · {len(plist)} 大精选高颜值真人手写体图鉴（神经网络真笔画 + 物理笔锋 + 中英数混排）",
        fill=(28, 34, 48),
        font=f_hdr,
    )
    dh.line([(52, 76), (W - 52, 76)], fill=(214, 208, 196), width=2)
    arr = np.asarray(im_hdr, np.float32)

    rng = np.random.default_rng(2026)
    hanzi_only = [c for c in sample_text if is_hanzi(c)]

    for r_i, p in enumerate(plist):
        pen = PEN_PRESETS[p.pen]
        y_top = 96 + r_i * row_h
        base_y = y_top + 146

        tmp = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")
        dt = ImageDraw.Draw(tmp)
        dt.text((52, y_top + 10), f"{p.key} · {p.title}", fill=(34, 62, 102), font=f_lbl)
        dt.text((380, y_top + 14), f"（写手 {p.writer} | {pen.name} | {p.desc}）", fill=(108, 114, 124), font=f_sub)
        dt.line([(52, base_y), (W - 52, base_y)], fill=(182, 202, 222), width=2)
        arr = np.asarray(tmp, np.float32)

        t0 = time.time()
        strokes_list = engine.generate_hanzi_strokes(
            hanzi_only, writer=p.writer, temperature=p.temperature, top_k=p.top_k, seed=100 + r_i * 17
        )
        print(f"  [{p.key}] {p.title} ({p.writer}) -> {len(hanzi_only)} hanzi in {time.time()-t0:.2f}s")
        g_unit = compute_global_unit(hanzi_only, strokes_list)
        it = iter(strokes_list)

        body_px = 54.0 * p.size_scale
        pen_r = pen.radius_mm * (body_px / 5.45)
        ink_row = np.zeros((H, W), dtype=np.float32)

        cx = 58.0
        for ch in sample_text:
            if is_hanzi(ch):
                sts = next(it, [])
                nst, gw = normalize_char_uniform(sts, body_px, g_unit, ch, rng)
            else:
                nst, gw = make_non_hanzi_strokes(ch, body_px, rng)
            y_char = base_y - body_px - 3.0 + float(rng.normal(0.0, 0.85))
            if ch in CLOSE_PUNCT:
                cx -= body_px * 0.06
            for st in nst:
                st_abs = st.copy()
                st_abs[:, 0] += cx
                st_abs[:, 1] += y_char
                draw_physical_stroke(ink_row, st_abs, base_radius=pen_r, rng=rng, pen=pen, ink_strength=0.96)
            gap = body_px * (0.06 if ch in OPEN_PUNCT else (0.16 if ch in CLOSE_PUNCT else (0.08 if ch.isascii() else p.char_gap)))
            cx += gw + gap

        soft = gaussian_2d(ink_row, 0.35) * pen.bleed_alpha
        eff = np.clip(ink_row * 0.94 + soft, 0.0, 1.0)
        ink_col = np.array(pen.ink_rgb, np.float32)[None, None, :]
        arr = arr * (1.0 - eff[..., None] * 0.92) + ink_col * (eff[..., None] * 0.92)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    return save_image_with_provenance(arr, out_path, quality=94)


def render_document(
    engine: NeuralStrokeEngine,
    text: str,
    out_dir: Path,
    preset: WriterPreset,
    title: str = "",
    pen_override: str | None = None,
    paper_key: str = "lined",
    mode: str = "desk",             # paper | desk | scan | all
    desk_bg: Path | None = None,
    out_mp4: Path | None = None,
    out_gif: Path | None = None,
    dpi: int = 300,
    aging: float | None = None,
    seed: int = 2026,
    prefix: str = "page",
    en_writer: str | None = None,
    poem_indent: bool = False,
    dynamics: DynamicsConfig | None = None,
) -> RenderResult:
    """
    将任意长文本自动分段、自动多页分页渲染为高拟真手写纸面、书桌实拍、扫描件与逐笔书写动画。
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    dyn = dynamics or DynamicsConfig()
    pen: PenStyle = PEN_PRESETS[pen_override or preset.pen]
    paper_style: PaperStyle = PAPER_PRESETS[paper_key]
    bg_path = desk_bg or (get_repo_root() / "assets" / "backgrounds" / "study_desk_daylight.jpg")

    cloned_prof = load_cloned_profile(Path(preset.cloned_path)) if preset.cloned_path else None
    source_vec = ensure_profile_vec_for_engine(cloned_prof, engine) if cloned_prof is not None else None
    eff_dyn = DynamicsConfig(
        neatness=dyn.neatness,
        slant_deg=dyn.slant_deg + (cloned_prof.slant_deg if cloned_prof else 0.0),
        aspect_scale=dyn.aspect_scale * (cloned_prof.aspect_scale if cloned_prof else 1.0),
        spacing_scale=dyn.spacing_scale,
        thickness_scale=dyn.thickness_scale * (cloned_prof.thickness_scale if cloned_prof else 1.0),
        size_jitter=max(dyn.size_jitter, cloned_prof.size_jitter) if cloned_prof else dyn.size_jitter,
        fatigue=dyn.fatigue,
        human_flaws=dyn.human_flaws,
    )
    eff_temp = effective_sampling_temperature(preset.temperature, eff_dyn)
    cache_tag = f"clone_{cloned_prof.name}" if cloned_prof else preset.writer

    rng = np.random.default_rng(seed)
    mm = dpi / 25.4
    W, H = round(210 * mm), round(297 * mm)

    # 切分段落（保留连续空行中的单个空行标记 ""，用于诗词分阕或章节留白）
    raw_lines = [ln.strip() for ln in text.replace("\r\n", "\n").split("\n")]
    # 去掉首尾空行，并将连续多个空行折叠为单个 ""
    while raw_lines and not raw_lines[0]:
        raw_lines.pop(0)
    while raw_lines and not raw_lines[-1]:
        raw_lines.pop()
    paragraphs: list[str] = []
    for ln in raw_lines:
        if ln == "":
            if paragraphs and paragraphs[-1] != "":
                paragraphs.append("")
        else:
            paragraphs.append(ln)

    if not title and len(paragraphs) > 1 and paragraphs[0] and len(paragraphs[0]) <= 26 and paragraphs[0][-1] not in "。！？.!?":
        # 自动识别首行短标题（当用户未显式传 --title 且首行无句末标点）
        title = paragraphs[0]
        paragraphs = paragraphs[1:]
        while paragraphs and paragraphs[0] == "":
            paragraphs.pop(0)

    # 1) 一次性批量用神经网络生成全文所有汉字与各行英文单词的真实笔画轨迹
    use_en = engine.has_english_neural()
    chosen_en_writer = en_writer or EN_WRITER_MAP.get(preset.key, "8auhv")

    title_units = _tokenize_mixed_segment(title, use_en) if title else []
    para_units_list = [(_tokenize_mixed_segment(p, use_en) if p else []) for p in paragraphs]
    all_units = title_units + [u for pu in para_units_list for u in pu]

    all_hanzi = [val for kind, val in all_units if kind == "hanzi"]

    t0 = time.time()
    all_strokes = engine.generate_hanzi_strokes(
        all_hanzi,
        writer=preset.writer,
        temperature=eff_temp,
        top_k=preset.top_k,
        seed=seed,
        source_vec=source_vec,
        writer_cache_tag=cache_tag,
    )
    # 按行独立生成英文词组，避免上一行尾标点干扰下一行首字母大写
    title_en_words = [val for kind, val in title_units if kind == "en_word"]
    en_strokes: list[list[np.ndarray]] = []
    if title_en_words:
        en_strokes.extend(
            engine.generate_english_words(title_en_words, en_writer=chosen_en_writer, temperature=0.0, top_k=5, seed=seed)
        )
    for li, pu in enumerate(para_units_list):
        line_en = [val for kind, val in pu if kind == "en_word"]
        if line_en:
            en_strokes.extend(
                engine.generate_english_words(line_en, en_writer=chosen_en_writer, temperature=0.0, top_k=5, seed=seed + 31 * (li + 1))
            )
    gen_sec = time.time() - t0
    g_unit = compute_global_unit(all_hanzi, all_strokes)
    stroke_iter = iter(all_strokes)
    en_iter = iter(en_strokes)

    body_px = 5.25 * mm * preset.size_scale
    title_px = 6.05 * mm * preset.size_scale
    pen_r_body = pen.radius_mm * mm * eff_dyn.thickness_scale
    pen_r_title = pen.radius_mm * 1.15 * mm * eff_dyn.thickness_scale

    def build_tokens(units: list[tuple[str, str]], px: float, inject_flaws: bool = False):
        toks = []
        for kind, val in units:
            if kind == "hanzi":
                sts = next(stroke_iter, [])
                nst, gw = normalize_char_uniform(sts, px, g_unit, val, rng)
                toks.append((val, nst, gw))
            elif kind == "en_word":
                sts = next(en_iter, [])
                if sts:
                    nst, gw = _normalize_en_word_strokes(sts, px, rng)
                    toks.append((val, nst, gw))
                else:
                    for ch in val:
                        nst, gw = make_non_hanzi_strokes(ch, px, rng)
                        toks.append((ch, nst, gw))
            else:
                nst, gw = make_non_hanzi_strokes(val, px, rng)
                toks.append((val, nst, gw))
        if inject_flaws and eff_dyn.human_flaws > 0.01:
            toks = inject_line_mistakes(toks, px, eff_dyn.human_flaws, rng)
        return toks

    title_toks = build_tokens(title_units, title_px, inject_flaws=False) if title_units else []
    para_toks_list = [build_tokens(pu, body_px, inject_flaws=True) for pu in para_units_list]

    # 2) 按行排版并自动分页
    paper_ref, line_ys_ref, left_x, right_x = make_paper_canvas(W, H, dpi, paper_style, rng, aging=aging)
    lines_per_page = len(line_ys_ref)

    # 每页存储: list[(line_idx, start_x, tokens, px, pen_r)]
    pages_layout: list[list[tuple[int, float, list, float, float]]] = [[]]
    cur_line = 0

    if title_toks:
        tw = sum(gw + title_px * 0.20 for _, _, gw in title_toks)
        t_start = left_x + max(0.0, (right_x - left_x - tw) * 0.5)
        pages_layout[-1].append((0, t_start, title_toks, title_px, pen_r_title))
        cur_line = 2

    for toks in para_toks_list:
        if not toks:
            # 空行：若不在页首则自然空出一行横线
            if cur_line > 0 and cur_line < lines_per_page:
                cur_line += 1
            continue
        drift_x = float(rng.normal(0.0, 0.38 * mm))
        idx = 0
        first_line = True
        while idx < len(toks):
            if cur_line >= lines_per_page:
                pages_layout.append([])
                cur_line = 0
            if poem_indent:
                indent = body_px * 1.20 if first_line else body_px * 2.20
            else:
                indent = (body_px * 2.10) if first_line else 0.0
            drift_x = max(-0.8 * mm, min(2.2 * mm, drift_x + float(rng.normal(0.16 * mm, 0.24 * mm))))
            start_x = left_x + 1.8 * mm + indent + drift_x
            max_w = right_x - start_x - float(rng.uniform(0.0, 2.2 * mm))

            buf = []
            acc = 0.0
            gap_eff = preset.char_gap * eff_dyn.spacing_scale
            while idx < len(toks):
                ch, nst, gw = toks[idx]
                est_w = gw * eff_dyn.aspect_scale if (ch == "\u0000" or is_hanzi(ch)) else gw
                step = est_w + body_px * (0.09 * eff_dyn.spacing_scale if (ch != "\u0000" and ch.isascii()) else gap_eff)
                if buf and acc + step > max_w:
                    if ch in CLOSE_PUNCT and acc + est_w < max_w + body_px * 0.65:
                        buf.append(toks[idx])
                        idx += 1
                    break
                buf.append(toks[idx])
                acc += step
                idx += 1

            pages_layout[-1].append((cur_line, start_x, buf, body_px, pen_r_body))
            cur_line += 1
            first_line = False

    # 3) 逐页渲染纸面、实拍、扫描件与首页书写动画
    pages_flat: list[Path] = []
    pages_desk: list[Path] = []
    pages_scan: list[Path] = []
    anim_out: dict[str, Path] = {}

    for pi, page_lines in enumerate(pages_layout, start=1):
        p_rng = np.random.default_rng(seed + pi * 97)
        if pi == 1:
            paper, line_ys = paper_ref, line_ys_ref
        else:
            paper, line_ys, _, _ = make_paper_canvas(W, H, dpi, paper_style, p_rng, aging=aging)

        ink_alpha = np.zeros((H, W), dtype=np.float32)
        recorded_strokes: list[tuple[np.ndarray, float]] = []
        ink_sim = InkFlowSimulator(eff_dyn.human_flaws, p_rng)

        for line_idx, start_x, tokens, px, pen_r in page_lines:
            is_title_line = bool(title_toks and line_idx == 0 and pi == 1)
            page_prog = line_idx / float(max(1, lines_per_page - 1))
            lstate = compute_line_state(eff_dyn, page_prog, is_title=is_title_line)
            ink_sim.notify_pause()

            y_line = line_ys[line_idx]
            n = max(1, len(tokens))
            phase = float(p_rng.uniform(0, 2 * math.pi))
            slope = float(p_rng.normal(0.0, 0.22 * mm * lstate.wave_amp_mult))
            cx = start_x
            for i, (ch, nst, gw) in enumerate(tokens):
                t = i / max(1, n - 1)
                wave = math.sin(phase + t * math.pi * 1.35) * 0.24 * mm * lstate.wave_amp_mult + (t - 0.5) * slope
                px_eff = px * lstate.size_mult
                y_char = y_line - px_eff - 0.42 * mm + wave + float(p_rng.normal(0.0, 0.11 * mm * lstate.jitter_mult))

                if nst and (ch == "\u0000" or is_hanzi(ch)):
                    nst_cur, gw_cur = apply_character_biometrics(
                        nst,
                        gw,
                        px,
                        aspect_scale=lstate.aspect_scale * lstate.size_mult,
                        slant_deg=lstate.slant_deg,
                        size_jitter=eff_dyn.size_jitter * lstate.jitter_mult,
                        rng=p_rng,
                    )
                else:
                    nst_cur, gw_cur = nst, gw

                if ch in CLOSE_PUNCT:
                    cx -= px * 0.06
                elif ch in OPEN_PUNCT:
                    cx += px * 0.04

                char_strength, scratch_drop, has_blob = ink_sim.next_char_ink_profile()
                if ch in "。！？.!?;；":
                    ink_sim.notify_pause()

                for s_idx, st in enumerate(nst_cur):
                    st_abs = st.copy()
                    st_abs[:, 0] += cx
                    st_abs[:, 1] += y_char
                    draw_physical_stroke(
                        ink_alpha,
                        st_abs,
                        base_radius=pen_r,
                        rng=p_rng,
                        pen=pen,
                        ink_strength=char_strength,
                        scratch_dropout=(scratch_drop if s_idx == len(nst_cur) - 1 else 0.0),
                        start_blob=(has_blob and s_idx == 0),
                    )
                    if pi == 1 and (out_mp4 is not None or out_gif is not None):
                        recorded_strokes.append((st_abs, pen_r))

                if ch in OPEN_PUNCT:
                    gap = px * float(p_rng.uniform(0.04, 0.09)) * lstate.gap_mult
                elif ch in CLOSE_PUNCT:
                    gap = px * float(p_rng.uniform(0.18, 0.26)) * lstate.gap_mult
                elif ch != "\u0000" and ch.isascii():
                    gap = px * float(p_rng.uniform(0.05, 0.10)) * lstate.gap_mult
                else:
                    gap = px * float(p_rng.uniform(preset.char_gap - 0.04, preset.char_gap + 0.05)) * lstate.gap_mult
                cx += gw_cur + gap

        final_rgb = fuse_ink_and_paper(paper, ink_alpha, pen, paper_style, p_rng, aging=aging)
        tag = f"{prefix}-{pi}" if len(pages_layout) > 1 else prefix

        if mode in ("paper", "all"):
            fp = out_dir / f"{tag}_paper.jpg"
            save_image_with_provenance(final_rgb, fp, quality=93)
            pages_flat.append(fp)

        if mode in ("desk", "all"):
            if not bg_path.exists():
                raise FileNotFoundError(f"未找到书桌实拍背景图: {bg_path}")
            dp = out_dir / f"{tag}_desk.jpg"
            compose_desk_photo(final_rgb, bg_path, dp, seed=seed + pi)
            pages_desk.append(dp)

        if mode in ("scan", "all"):
            sp = out_dir / f"{tag}_scan.jpg"
            make_scan_effect(final_rgb, sp, seed=seed + pi)
            pages_scan.append(sp)

        if pi == 1 and (out_mp4 is not None or out_gif is not None):
            anim_out = render_writing_animation(
                paper, recorded_strokes, pen, out_gif=out_gif, out_mp4=out_mp4
            )

    return RenderResult(
        pages_flat=pages_flat,
        pages_desk=pages_desk,
        pages_scan=pages_scan,
        animation=anim_out,
        hanzi_count=len(all_hanzi),
        gen_seconds=gen_sec,
    )


def render_onto_photo(
    engine: NeuralStrokeEngine,
    photo_path: Path,
    text: str,
    out_path: Path,
    preset: WriterPreset,
    pen_override: str | None = None,
    start_line: int = 1,
    seed: int = 2026,
    dynamics: DynamicsConfig | None = None,
) -> tuple[Path, dict]:
    """
    自动识别用户实拍空白横线纸照片中的横线与行距，把真实神经手写体精确写到真实横线上并融纸！
    """
    info = detect_notebook_lines(photo_path)
    W, H = info["width"], info["height"]
    line_ys: list[float] = info["line_ys"]
    pitch: float = info["pitch"]
    left_x: float = info["left_x"]
    right_x: float = info["right_x"]

    dyn = dynamics or DynamicsConfig()
    cloned_prof = load_cloned_profile(Path(preset.cloned_path)) if preset.cloned_path else None
    source_vec = ensure_profile_vec_for_engine(cloned_prof, engine) if cloned_prof is not None else None
    eff_dyn = DynamicsConfig(
        neatness=dyn.neatness,
        slant_deg=dyn.slant_deg + (cloned_prof.slant_deg if cloned_prof else 0.0),
        aspect_scale=dyn.aspect_scale * (cloned_prof.aspect_scale if cloned_prof else 1.0),
        spacing_scale=dyn.spacing_scale,
        thickness_scale=dyn.thickness_scale * (cloned_prof.thickness_scale if cloned_prof else 1.0),
        size_jitter=max(dyn.size_jitter, cloned_prof.size_jitter) if cloned_prof else dyn.size_jitter,
        fatigue=dyn.fatigue,
        human_flaws=dyn.human_flaws,
    )
    eff_temp = effective_sampling_temperature(preset.temperature, eff_dyn)
    cache_tag = f"clone_{cloned_prof.name}" if cloned_prof else preset.writer

    pen: PenStyle = PEN_PRESETS[pen_override or preset.pen]
    rng = np.random.default_rng(seed)

    paragraphs = [ln.strip() for ln in text.replace("\r\n", "\n").split("\n") if ln.strip()]
    all_hanzi = [c for c in "".join(paragraphs) if is_hanzi(c)]
    all_strokes = engine.generate_hanzi_strokes(
        all_hanzi,
        writer=preset.writer,
        temperature=eff_temp,
        top_k=preset.top_k,
        seed=seed,
        source_vec=source_vec,
        writer_cache_tag=cache_tag,
    )
    g_unit = compute_global_unit(all_hanzi, all_strokes)
    stroke_iter = iter(all_strokes)

    body_px = pitch * 0.66 * preset.size_scale
    px_per_mm = pitch / 8.0
    pen_r = max(0.85, pen.radius_mm * px_per_mm * eff_dyn.thickness_scale)

    ink_alpha = np.zeros((H, W), dtype=np.float32)
    cur_line = max(0, start_line - 1)

    for para in paragraphs:
        toks = []
        for ch in para:
            if is_hanzi(ch):
                sts = next(stroke_iter, [])
                nst, gw = normalize_char_uniform(sts, body_px, g_unit, ch, rng)
                nst, gw = apply_character_biometrics(
                    nst, gw, body_px, aspect_scale=eff_dyn.aspect_scale, slant_deg=eff_dyn.slant_deg, size_jitter=eff_dyn.size_jitter, rng=rng
                )
            else:
                nst, gw = make_non_hanzi_strokes(ch, body_px, rng)
            toks.append((ch, nst, gw))
        if eff_dyn.human_flaws > 0.01:
            toks = inject_line_mistakes(toks, body_px, eff_dyn.human_flaws, rng)

        idx = 0
        first_line = True
        while idx < len(toks) and cur_line < len(line_ys):
            indent = (body_px * 2.0) if first_line else 0.0
            start_x = left_x + indent + float(rng.normal(0.0, body_px * 0.06))
            max_w = right_x - start_x

            buf = []
            acc = 0.0
            while idx < len(toks):
                ch, nst, gw = toks[idx]
                step = gw + body_px * (0.09 if ch.isascii() else preset.char_gap)
                if buf and acc + step > max_w:
                    if ch in CLOSE_PUNCT and acc + gw < max_w + body_px * 0.65:
                        buf.append(toks[idx])
                        idx += 1
                    break
                buf.append(toks[idx])
                acc += step
                idx += 1

            y_line = line_ys[cur_line]
            cx = start_x
            for ch, nst, gw in buf:
                y_char = y_line - body_px - pitch * 0.05 + float(rng.normal(0.0, pitch * 0.015))
                if ch in CLOSE_PUNCT:
                    cx -= body_px * 0.06
                for st in nst:
                    st_abs = st.copy()
                    st_abs[:, 0] += cx
                    st_abs[:, 1] += y_char
                    draw_physical_stroke(ink_alpha, st_abs, base_radius=pen_r, rng=rng, pen=pen, ink_strength=0.95)
                gap = body_px * (0.06 if ch in OPEN_PUNCT else (0.16 if ch in CLOSE_PUNCT else (0.08 if ch.isascii() else preset.char_gap)))
                cx += gw + gap

            cur_line += 1
            first_line = False

    out_path.parent.mkdir(parents=True, exist_ok=True)
    paste_ink_onto_photo(photo_path, ink_alpha, pen, out_path, seed=seed)
    return out_path, info
