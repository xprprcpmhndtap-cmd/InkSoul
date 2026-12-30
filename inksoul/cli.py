#!/usr/bin/env python3
"""
InkSoul (墨魂) 命令行工具 (v0.3)。
定位：开源离线的个人学习与非商业视觉创作引擎（上游 CASIA 权重严禁商业用途）。

常用命令：
  inksoul doctor                         检查 GPU/CPU、已装模型规格、缓存与已克隆字迹
  inksoul styles                         列出 10 大精选高颜值字迹、个人克隆字迹、4 笔型、4 纸型
  inksoul clone-sheet -o sheet.jpg       生成 12 字标准个人字迹采样卡（带四角自动定位矫正框）
  inksoul clone --photo p.jpg --name me  从一张手写照片提取个人风格向量与几何指纹，克隆专属字迹
  inksoul hands                          查看本地已克隆的全部个人专属字迹档案
  inksoul write --text "..." -o out/     一键生成手写纸面/实拍/扫描/MP4（支持 --style me 与状态瑕疵滑杆）
  inksoul paste-photo --photo p.jpg ...  自动识别实拍空本横线并把真实手写字贴上去
  inksoul gallery -o gallery.jpg         生成 10 大精选字迹高清对比图
  inksoul verify out/inksoul_desk.jpg    检验图片的 AI 溯源元数据与隐式频域盲水印
  inksoul cache --clear                  查看或清空本地多变体笔画轨迹缓存池
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from . import __version__
from .cache import StrokeVariantCache, default_cache_path
from .clone import (
    CALIBRATION_CHARS,
    clone_hand_from_photo,
    generate_calibration_sheet,
    hands_dir,
    list_cloned_hands,
    load_cloned_profile,
)
from .dynamics import DynamicsConfig
from .engine import NeuralStrokeEngine, find_pengpt_root, list_installed_models, resolve_model_size
from .presets import PAPER_PRESETS, PEN_PRESETS, WRITER_PRESETS, resolve_writer_preset
from .provenance import verify_provenance
from .renderer import render_document, render_onto_photo, render_style_gallery


def cmd_doctor(_args: argparse.Namespace) -> int:
    print(f"InkSoul (墨魂) v{__version__}  [Personal & Research Non-Commercial Use Only]")
    print(f"Python      : {sys.version.split()[0]}")
    print(f"PyTorch     : {torch.__version__}")
    cuda_ok = torch.cuda.is_available()
    dev = "cuda" if cuda_ok else "cpu"
    print(f"CUDA GPU    : {'YES - ' + torch.cuda.get_device_name(0) if cuda_ok else 'NO (CPU fast mode)'}")
    try:
        root = find_pengpt_root()
        installed = list_installed_models(root)
        auto_sz = resolve_model_size(root, dev, "auto")
        en_ok = (root / "weights" / "hand.npz").exists()
        print(f"Model Dir   : OK -> {root}")
        print(f"ZH Weights  : {', '.join(installed)} (auto default on {dev}: {auto_sz})")
        print(f"EN Weights  : {'OK (hand.npz)' if en_ok else 'Not installed (ASCII fallback)'}")
    except FileNotFoundError as exc:
        print(f"Model Dir   : MISSING\n{exc}")
        return 1
    db = default_cache_path()
    sz_kb = (db.stat().st_size / 1024.0) if db.exists() else 0.0
    print(f"StrokeCache : {db} ({sz_kb:.1f} KB)")
    cloned = list_cloned_hands()
    print(f"ClonedHands : {len(cloned)} saved in {hands_dir()}")
    try:
        import imageio_ffmpeg
        print(f"MP4 Export  : OK -> {imageio_ffmpeg.get_ffmpeg_exe()}")
    except Exception:
        print("MP4 Export  : imageio-ffmpeg not installed (GIF still works)")
    print(f"Presets     : {len(WRITER_PRESETS)} built-in writers (S1~S{len(WRITER_PRESETS)}), {len(PEN_PRESETS)} pens, {len(PAPER_PRESETS)} papers")
    return 0


def cmd_styles(_args: argparse.Namespace) -> int:
    print("=== 10 大精选高颜值真人字迹 (S1~S10) ===")
    for p in WRITER_PRESETS:
        print(f"  {p.key:<4} {p.title:<8} (写手 {p.writer:<5} | 默认笔 {p.pen:<18}) - {p.desc}")
    cloned = list_cloned_hands()
    if cloned:
        print("\n=== 已克隆的个人专属字迹 (--style <name>) ===")
        for hp in cloned:
            prof = load_cloned_profile(hp)
            print(
                f"  {prof.name:<12} (参考字 {len(prof.ref_chars)} 个 | 基底 {prof.nearest_writer} | "
                f"胖瘦 {prof.aspect_scale:.2f}x | 倾角 {prof.slant_deg:+.1f}° | 笔粗 {prof.thickness_scale:.2f}x)"
            )
    print("\n=== 4 种物理笔型 (--pen) ===")
    for k, pen in PEN_PRESETS.items():
        print(f"  {k:<20} {pen.name}")
    print("\n=== 4 种物理纸张 (--paper) ===")
    for k, pap in PAPER_PRESETS.items():
        print(f"  {k:<12} {pap.name}")
    return 0


def cmd_clone_sheet(args: argparse.Namespace) -> int:
    out = generate_calibration_sheet(Path(args.out), chars=args.chars)
    print(f"已生成 12 字标准采样卡 -> {out.resolve()}")
    print("请打印或在平板上用深色笔在方框中央自然书写对应汉字，拍照后运行：")
    print(f"  inksoul clone --photo <你的照片.jpg> --name my_hand --preview clone_check.jpg")
    return 0


def cmd_clone(args: argparse.Namespace) -> int:
    engine = NeuralStrokeEngine(device=args.device, model_size=args.model_size, use_cache=False)
    preview_p = Path(args.preview) if args.preview else None
    prof = clone_hand_from_photo(
        engine=engine,
        photo_path=Path(args.photo),
        name=args.name,
        chars=args.chars,
        out_preview=preview_p,
    )
    print(f"=== 个人字迹克隆成功: {prof.name} ===")
    print(f"  档案路径     : {prof.path}")
    print(f"  成功配准参考字: {''.join(prof.ref_chars)} ({len(prof.ref_chars)} 字)")
    print(f"  最接近基底   : {prof.nearest_writer} (自适应温度 {prof.temperature:.2f})")
    print(f"  个人几何指纹 : 胖瘦比 {prof.aspect_scale:.2f}x | 抗肩倾角偏移 {prof.slant_deg:+.1f}° | 笔粗 {prof.thickness_scale:.2f}x | 大小波动 {prof.size_jitter:.3f}")
    if preview_p is not None:
        print(f"  诊断对比预览 : {preview_p.resolve()}")
    print(f"\n现在即可使用 `--style {prof.name}` 写任意新文章！")
    return 0


def cmd_hands(_args: argparse.Namespace) -> int:
    cloned = list_cloned_hands()
    if not cloned:
        print(f"当前尚无已克隆的个人字迹（目录: {hands_dir()}）。")
        print("可运行 `inksoul clone-sheet -o sheet.jpg` 或 `inksoul clone --photo p.jpg --chars ... --name me` 创建。")
        return 0
    print(f"共找到 {len(cloned)} 个已克隆个人字迹档案（目录: {hands_dir()}）：")
    for hp in cloned:
        prof = load_cloned_profile(hp)
        print(
            f"  - {prof.name:<12} | 参考字: {''.join(prof.ref_chars)} | 基底: {prof.nearest_writer} | "
            f"胖瘦: {prof.aspect_scale:.2f}x | 倾角: {prof.slant_deg:+.1f}° | 笔粗: {prof.thickness_scale:.2f}x"
        )
    return 0


def cmd_gallery(args: argparse.Namespace) -> int:
    engine = NeuralStrokeEngine(device=args.device, model_size=args.model_size, use_cache=not args.no_cache)
    out = Path(args.out)
    render_style_gallery(engine, out, sample_text=args.text)
    print(f"Saved 10-style gallery ({engine.model_size} on {engine.device}) -> {out.resolve()}")
    return 0


def _build_dynamics_from_args(args: argparse.Namespace) -> DynamicsConfig:
    return DynamicsConfig(
        neatness=args.neatness,
        slant_deg=args.slant,
        aspect_scale=args.aspect,
        spacing_scale=args.spacing,
        fatigue=args.fatigue,
        human_flaws=args.human_flaws,
    )


def cmd_write(args: argparse.Namespace) -> int:
    if args.file:
        text = Path(args.file).read_text(encoding="utf-8")
    elif args.text:
        text = args.text
    else:
        text = sys.stdin.read()
    if not text.strip():
        raise SystemExit("输入文本为空，请通过 --text、--file 或 stdin 提供内容。")

    preset = resolve_writer_preset(args.style)
    dyn = _build_dynamics_from_args(args)
    engine = NeuralStrokeEngine(device=args.device, model_size=args.model_size, use_cache=not args.no_cache)
    res = render_document(
        engine=engine,
        text=text,
        out_dir=Path(args.out_dir),
        preset=preset,
        title=args.title or "",
        pen_override=args.pen,
        paper_key=args.paper,
        mode=args.mode,
        desk_bg=Path(args.desk_bg) if args.desk_bg else None,
        out_mp4=Path(args.mp4) if args.mp4 else None,
        out_gif=Path(args.gif) if args.gif else None,
        dpi=args.dpi,
        aging=args.aging,
        seed=args.seed,
        prefix=args.prefix,
        en_writer=args.en_writer or None,
        poem_indent=args.poem,
        dynamics=dyn,
    )
    cache_str = "cache=OFF" if args.no_cache else "cache=ON"
    print(
        f"Generated {res.hanzi_count} hanzi in {res.gen_seconds:.2f}s "
        f"[{engine.model_size} on {engine.device}, {cache_str}, style={preset.key} {preset.title}]"
    )
    for p in res.pages_flat:
        print(f"  [paper] {p.resolve()}")
    for p in res.pages_desk:
        print(f"  [desk]  {p.resolve()}")
    for p in res.pages_scan:
        print(f"  [scan]  {p.resolve()}")
    for k, p in res.animation.items():
        print(f"  [{k}]   {p.resolve()}")
    return 0


def cmd_paste_photo(args: argparse.Namespace) -> int:
    text = Path(args.file).read_text(encoding="utf-8") if args.file else (args.text or sys.stdin.read())
    if not text.strip():
        raise SystemExit("输入文本为空。")
    preset = resolve_writer_preset(args.style)
    dyn = _build_dynamics_from_args(args)
    engine = NeuralStrokeEngine(device=args.device, model_size=args.model_size, use_cache=not args.no_cache)
    out_p, info = render_onto_photo(
        engine=engine,
        photo_path=Path(args.photo),
        text=text,
        out_path=Path(args.out),
        preset=preset,
        pen_override=args.pen,
        start_line=args.start_line,
        seed=args.seed,
        dynamics=dyn,
    )
    print(f"Detected {len(info['line_ys'])} ruled lines (pitch={info['pitch']:.1f}px) -> pasted onto {out_p.resolve()}")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    res = verify_provenance(Path(args.image))
    print(json.dumps(res, ensure_ascii=False, indent=2))
    if res["is_inksoul_ai"]:
        print(
            f"=> 检出 InkSoul AI 生成溯源标识！(元数据={res['metadata_detected']}, "
            f"隐式盲水印 Z={res['blind_watermark_zscore']} >= {res['threshold']})"
        )
    else:
        print("=> 未检出 InkSoul AI 溯源标识。")
    return 0


def cmd_cache(args: argparse.Namespace) -> int:
    cache = StrokeVariantCache()
    if args.clear:
        cache.clear()
        print(f"已清空本地多变体轨迹缓存池: {cache.db_path}")
        return 0
    with cache._connect() as conn:
        n_rows = conn.execute("SELECT COUNT(*) FROM variants").fetchone()[0]
        n_chars = conn.execute("SELECT COUNT(DISTINCT ch) FROM variants").fetchone()[0]
    sz_kb = (cache.db_path.stat().st_size / 1024.0) if cache.db_path.exists() else 0.0
    print(f"Cache Path   : {cache.db_path} ({sz_kb:.1f} KB)")
    print(f"Cached Items : {n_rows} variants across {n_chars} unique characters")
    return 0


def _add_engine_flags(sp: argparse.ArgumentParser) -> None:
    sp.add_argument("--device", default=None, choices=["cuda", "cpu"], help="运行设备（默认自动检测 CUDA/CPU）")
    sp.add_argument(
        "--model-size",
        default="auto",
        choices=["auto", "0.83M", "1.9M", "5.2M"],
        help="中文模型大小（默认 auto：CPU 用 1.9M 极速模型，GPU 用 5.2M）",
    )
    sp.add_argument("--no-cache", action="store_true", help="禁用本地多变体轨迹缓存池（每次强制全量现场推理）")


def _add_dynamics_flags(sp: argparse.ArgumentParser) -> None:
    sp.add_argument("--neatness", type=float, default=0.78, help="工整度滑杆 0.0(潇洒随性) ~ 1.0(严谨工整)，默认 0.78")
    sp.add_argument("--slant", type=float, default=0.0, help="手腕倾斜/抗肩额外角度偏移 (-12 ~ +15 度)")
    sp.add_argument("--aspect", type=float, default=1.0, help="字形胖瘦比例滑杆 (<1 修长, >1 宽扁，默认 1.0)")
    sp.add_argument("--spacing", type=float, default=1.0, help="字距疏密倍率 (0.65 ~ 1.55，默认 1.0)")
    sp.add_argument("--fatigue", type=float, default=0.32, help="整页书写状态放松曲线强度 0.0 ~ 1.0（标题认真->页尾放松）")
    sp.add_argument("--human-flaws", type=float, default=0.0, help="真实人类瑕疵强度 0.0 ~ 1.0（偶发写错半字划掉重写 + 墨水浓淡与飞白）")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="inksoul",
        description="InkSoul (墨魂) · 开源离线的个人学习与非商业神经网络手写与字迹克隆引擎",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    p_doc = sub.add_parser("doctor", help="环境、模型规格、缓存与已克隆字迹自检")
    p_doc.set_defaults(func=cmd_doctor)

    p_st = sub.add_parser("styles", help="列出内置 10 大高颜值字迹、已克隆个人字迹、4 笔型与 4 纸型")
    p_st.set_defaults(func=cmd_styles)

    p_cs = sub.add_parser("clone-sheet", help="导出 12 字标准个人字迹采样卡（带四角自动定位矫正框）")
    p_cs.add_argument("-o", "--out", default="calibration_sheet.jpg", help="采样卡图片输出路径")
    p_cs.add_argument("--chars", default=CALIBRATION_CHARS, help="自定义 12 个采样汉字")
    p_cs.set_defaults(func=cmd_clone_sheet)

    p_cl = sub.add_parser("clone", help="从手写采样卡照片或任意白纸黑字照片克隆个人专属字迹")
    p_cl.add_argument("--photo", required=True, help="用户手写照片路径")
    p_cl.add_argument("--name", required=True, help="保存的个人字迹名称（如 me、my_hand）")
    p_cl.add_argument("--chars", default="", help="若是任意白纸手写照片（非标准采样卡），按阅读序写出照片中的汉字")
    p_cl.add_argument("--preview", default="", help="可选：生成一张『照片原字 vs 克隆新句子』诊断对比卡图片路径")
    _add_engine_flags(p_cl)
    p_cl.set_defaults(func=cmd_clone)

    p_hd = sub.add_parser("hands", help="查看本地已克隆的全部个人专属字迹档案")
    p_hd.set_defaults(func=cmd_hands)

    p_gal = sub.add_parser("gallery", help="生成 10 大精选高颜值字迹对比图")
    p_gal.add_argument("-o", "--out", default="examples/inksoul_10_styles_gallery.jpg")
    p_gal.add_argument("--text", default="春风拂面，传承弘扬“两路”精神，在平凡中坚守担当。2026 AI笔记！")
    _add_engine_flags(p_gal)
    p_gal.set_defaults(func=cmd_gallery)

    p_wr = sub.add_parser("write", help="将文本渲染为高拟真手写笔记、书桌实拍、扫描件或逐笔动画")
    p_wr.add_argument("--text", default="", help="直接传入文本（支持 \\n 分段）")
    p_wr.add_argument("--file", default="", help="从 UTF-8 文本/Markdown 文件读取内容")
    p_wr.add_argument("--title", default="", help="可选居中标题")
    p_wr.add_argument("--style", default="S1", help="字迹预设 S1~S10、已克隆个人字迹名（如 me）或原始写手 ID")
    p_wr.add_argument("--pen", default=None, choices=list(PEN_PRESETS.keys()), help="覆盖笔型/墨色")
    p_wr.add_argument("--paper", default="lined", choices=list(PAPER_PRESETS.keys()), help="纸张模板")
    p_wr.add_argument("--mode", default="desk", choices=["paper", "desk", "scan", "all"], help="输出形态")
    p_wr.add_argument("--desk-bg", default="", help="自定义真实书桌背景图路径")
    p_wr.add_argument("--out-dir", "-o", default="outputs", help="输出目录")
    p_wr.add_argument("--prefix", default="inksoul", help="输出文件名前缀")
    p_wr.add_argument("--mp4", default="", help="可选：导出高清 H.264 逐笔书写视频路径（.mp4）")
    p_wr.add_argument("--gif", default="", help="可选：导出逐笔书写动画路径（.gif）")
    p_wr.add_argument("--dpi", type=int, default=300, help="渲染分辨率（默认 300）")
    p_wr.add_argument("--aging", type=float, default=None, help="纸张做旧肌理强度 0.0~1.0")
    p_wr.add_argument("--seed", type=int, default=2026, help="随机种子")
    p_wr.add_argument("--en-writer", default="", help="可选：指定英文神经网络写手 ID（如 8auhv、oi5r0、tbgxs）")
    p_wr.add_argument("--poem", action="store_true", help="启用古典诗歌排版缩进（适合每句一行的中英文诗词）")
    _add_dynamics_flags(p_wr)
    _add_engine_flags(p_wr)
    p_wr.set_defaults(func=cmd_write)

    p_ps = sub.add_parser("paste-photo", help="自动识别实拍空白横线本照片并精准贴字")
    p_ps.add_argument("--photo", required=True, help="用户实拍空白本子图片路径")
    p_ps.add_argument("--text", default="", help="要写入的文本")
    p_ps.add_argument("--file", default="", help="从文本文件读取内容")
    p_ps.add_argument("--style", default="S2", help="字迹预设 S1~S10 或已克隆个人字迹名")
    p_ps.add_argument("--pen", default=None, choices=list(PEN_PRESETS.keys()))
    p_ps.add_argument("--start-line", type=int, default=1, help="从第几条横线开始写（1-based）")
    p_ps.add_argument("-o", "--out", default="outputs/pasted_notebook.jpg")
    p_ps.add_argument("--seed", type=int, default=2026)
    _add_dynamics_flags(p_ps)
    _add_engine_flags(p_ps)
    p_ps.set_defaults(func=cmd_paste_photo)

    p_vf = sub.add_parser("verify", help="检验图片的 InkSoul AI 生成元数据与不可见频域盲水印")
    p_vf.add_argument("image", help="待检验的图片路径")
    p_vf.set_defaults(func=cmd_verify)

    p_ca = sub.add_parser("cache", help="查看或清空本地多变体轨迹缓存池")
    p_ca.add_argument("--clear", action="store_true", help="清空缓存")
    p_ca.set_defaults(func=cmd_cache)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
