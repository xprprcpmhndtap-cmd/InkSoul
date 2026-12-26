#!/usr/bin/env python3
"""
InkSoul (墨魂) 命令行工具。

常用命令：
  inksoul doctor                         检查 GPU/CPU、模型权重与依赖环境
  inksoul styles                         列出 10 大精选高颜值字迹、4 种笔型、4 种纸型
  inksoul gallery -o gallery.jpg         生成 10 大精选字迹高清对比图
  inksoul write --text "..." -o out/     一键生成手写纸面 / 书桌实拍 / 扫描件 / MP4 / GIF
  inksoul paste-photo --photo p.jpg ...  自动识别实拍空本横线并把真实手写字贴上去
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

from . import __version__
from .engine import NeuralStrokeEngine, find_pengpt_root
from .presets import PAPER_PRESETS, PEN_PRESETS, WRITER_PRESETS, resolve_writer_preset
from .renderer import render_document, render_onto_photo, render_style_gallery


def cmd_doctor(_args: argparse.Namespace) -> int:
    print(f"InkSoul (墨魂) v{__version__}")
    print(f"Python      : {sys.version.split()[0]}")
    print(f"PyTorch     : {torch.__version__}")
    cuda_ok = torch.cuda.is_available()
    print(f"CUDA GPU    : {'YES - ' + torch.cuda.get_device_name(0) if cuda_ok else 'NO (CPU fallback)'}")
    try:
        root = find_pengpt_root()
        print(f"Model Dir   : OK -> {root}")
    except FileNotFoundError as exc:
        print(f"Model Dir   : MISSING\n{exc}")
        return 1
    try:
        import imageio_ffmpeg
        print(f"MP4 Export  : OK -> {imageio_ffmpeg.get_ffmpeg_exe()}")
    except Exception:
        print("MP4 Export  : imageio-ffmpeg not installed (GIF still works)")
    print(f"Presets     : {len(WRITER_PRESETS)} writers (S1~S{len(WRITER_PRESETS)}), {len(PEN_PRESETS)} pens, {len(PAPER_PRESETS)} papers")
    return 0


def cmd_styles(_args: argparse.Namespace) -> int:
    print("=== 10 大精选高颜值真人字迹 (S1~S10) ===")
    for p in WRITER_PRESETS:
        print(f"  {p.key:<4} {p.title:<8} (写手 {p.writer:<5} | 默认笔 {p.pen:<18}) - {p.desc}")
    print("\n=== 4 种物理笔型 (--pen) ===")
    for k, pen in PEN_PRESETS.items():
        print(f"  {k:<20} {pen.name}")
    print("\n=== 4 种物理纸张 (--paper) ===")
    for k, pap in PAPER_PRESETS.items():
        print(f"  {k:<12} {pap.name}")
    return 0


def cmd_gallery(args: argparse.Namespace) -> int:
    engine = NeuralStrokeEngine(device=args.device)
    out = Path(args.out)
    render_style_gallery(engine, out, sample_text=args.text)
    print(f"Saved 10-style gallery -> {out.resolve()}")
    return 0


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
    engine = NeuralStrokeEngine(device=args.device)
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
    )
    print(f"Generated {res.hanzi_count} neural hanzi in {res.gen_seconds:.2f}s on {engine.device} (style={preset.key} {preset.title})")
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
    engine = NeuralStrokeEngine(device=args.device)
    out_p, info = render_onto_photo(
        engine=engine,
        photo_path=Path(args.photo),
        text=text,
        out_path=Path(args.out),
        preset=preset,
        pen_override=args.pen,
        start_line=args.start_line,
        seed=args.seed,
    )
    print(f"Detected {len(info['line_ys'])} ruled lines (pitch={info['pitch']:.1f}px) -> pasted onto {out_p.resolve()}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="inksoul", description="InkSoul (墨魂) · 100% 开源离线神经网络手写生成引擎")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_doc = sub.add_parser("doctor", help="环境与 GPU/模型自检")
    p_doc.set_defaults(func=cmd_doctor)

    p_st = sub.add_parser("styles", help="列出内置 10 大高颜值字迹、4 笔型与 4 纸型")
    p_st.set_defaults(func=cmd_styles)

    p_gal = sub.add_parser("gallery", help="生成 10 大精选高颜值字迹对比图")
    p_gal.add_argument("-o", "--out", default="examples/inksoul_10_styles_gallery.jpg")
    p_gal.add_argument("--text", default="春风拂面，传承弘扬“两路”精神，在平凡中坚守担当。2026 AI笔记！")
    p_gal.add_argument("--device", default=None, choices=["cuda", "cpu"])
    p_gal.set_defaults(func=cmd_gallery)

    p_wr = sub.add_parser("write", help="将文本渲染为高拟真手写笔记、书桌实拍、扫描件或逐笔动画")
    p_wr.add_argument("--text", default="", help="直接传入文本（支持 \\n 分段）")
    p_wr.add_argument("--file", default="", help="从 UTF-8 文本/Markdown 文件读取内容")
    p_wr.add_argument("--title", default="", help="可选居中标题")
    p_wr.add_argument("--style", default="S1", help="字迹预设 S1~S10、中文名或原始写手 ID（如 c1229）")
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
    p_wr.add_argument("--device", default=None, choices=["cuda", "cpu"])
    p_wr.set_defaults(func=cmd_write)

    p_ps = sub.add_parser("paste-photo", help="自动识别实拍空白横线本照片并精准贴字")
    p_ps.add_argument("--photo", required=True, help="用户实拍空白本子图片路径")
    p_ps.add_argument("--text", default="", help="要写入的文本")
    p_ps.add_argument("--file", default="", help="从文本文件读取内容")
    p_ps.add_argument("--style", default="S2", help="字迹预设 S1~S10")
    p_ps.add_argument("--pen", default=None, choices=list(PEN_PRESETS.keys()))
    p_ps.add_argument("--start-line", type=int, default=1, help="从第几条横线开始写（1-based）")
    p_ps.add_argument("-o", "--out", default="outputs/pasted_notebook.jpg")
    p_ps.add_argument("--seed", type=int, default=2026)
    p_ps.add_argument("--device", default=None, choices=["cuda", "cpu"])
    p_ps.set_defaults(func=cmd_paste_photo)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
