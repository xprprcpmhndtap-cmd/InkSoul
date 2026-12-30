"""
InkSoul 精选预设库：
- 10 大精选高颜值真人写手（从 PenGPT-Chinese 973 位真实写手全量海选 + 肉眼严选）
- 4 种真实物理笔型与墨色（0.38mm 细黑中性笔 / 0.50mm 炭黑签字笔 / F 尖蓝黑钢笔 / 2B 铅笔）
- 4 种物理纸张模板（道林 8mm 横线纸 / 5mm 手账方格 / 素白信纸 / 复古暖黄稿纸）
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PenStyle:
    key: str
    name: str
    radius_mm: float
    start_boost: float
    corner_boost: float
    tail_taper: float
    tail_start: float
    ink_rgb: tuple[float, float, float]
    bleed_sigma: float
    bleed_alpha: float
    pencil_grain: float = 0.0  # >0 时启用铅笔纸纹断续石墨颗粒感


@dataclass(frozen=True)
class PaperStyle:
    key: str
    name: str
    kind: str                  # lined | grid | blank | vintage
    base_rgb: tuple[float, float, float]
    line_rgb: tuple[float, float, float]
    margin_rgb: tuple[float, float, float]
    pitch_mm: float
    aging_default: float
    light_mode: str            # warm | daylight | cool


@dataclass(frozen=True)
class WriterPreset:
    key: str
    title: str
    aliases: tuple[str, ...]
    desc: str
    writer: str
    temperature: float = 0.28
    top_k: int = 8
    pen: str = "gel_038"
    char_gap: float = 0.24
    size_scale: float = 1.0
    cloned_path: str = ""


PEN_PRESETS: dict[str, PenStyle] = {
    "gel_038": PenStyle(
        key="gel_038",
        name="0.38mm 清爽细黑中性笔",
        radius_mm=0.165,
        start_boost=0.14,
        corner_boost=0.18,
        tail_taper=0.62,
        tail_start=0.76,
        ink_rgb=(26.0, 31.0, 42.0),
        bleed_sigma=0.32,
        bleed_alpha=0.18,
    ),
    "gel_050": PenStyle(
        key="gel_050",
        name="0.50mm 顺滑炭黑签字笔",
        radius_mm=0.195,
        start_boost=0.18,
        corner_boost=0.22,
        tail_taper=0.58,
        tail_start=0.77,
        ink_rgb=(22.0, 26.0, 36.0),
        bleed_sigma=0.38,
        bleed_alpha=0.22,
    ),
    "fountain_blueblack": PenStyle(
        key="fountain_blueblack",
        name="F尖蓝黑钢笔（墨韵笔锋）",
        radius_mm=0.190,
        start_boost=0.28,
        corner_boost=0.30,
        tail_taper=0.68,
        tail_start=0.72,
        ink_rgb=(22.0, 38.0, 68.0),
        bleed_sigma=0.44,
        bleed_alpha=0.28,
    ),
    "pencil_2b": PenStyle(
        key="pencil_2b",
        name="2B 考试石墨铅笔",
        radius_mm=0.205,
        start_boost=0.10,
        corner_boost=0.14,
        tail_taper=0.50,
        tail_start=0.78,
        ink_rgb=(76.0, 78.0, 82.0),
        bleed_sigma=0.25,
        bleed_alpha=0.10,
        pencil_grain=0.36,
    ),
}


PAPER_PRESETS: dict[str, PaperStyle] = {
    "lined": PaperStyle(
        key="lined",
        name="8mm 暖白道林横线笔记纸",
        kind="lined",
        base_rgb=(241.0, 236.0, 224.0),
        line_rgb=(172.0, 187.0, 200.0),
        margin_rgb=(208.0, 152.0, 148.0),
        pitch_mm=8.0,
        aging_default=0.88,
        light_mode="warm",
    ),
    "grid": PaperStyle(
        key="grid",
        name="5mm 淡灰方格手账纸",
        kind="grid",
        base_rgb=(245.0, 243.0, 237.0),
        line_rgb=(196.0, 202.0, 206.0),
        margin_rgb=(196.0, 202.0, 206.0),
        pitch_mm=8.0,  # 视觉行距仍约 8mm，底纹绘 5mm 淡方格
        aging_default=0.75,
        light_mode="daylight",
    ),
    "blank": PaperStyle(
        key="blank",
        name="纯净素白信纸",
        kind="blank",
        base_rgb=(246.0, 244.0, 238.0),
        line_rgb=(246.0, 244.0, 238.0),
        margin_rgb=(246.0, 244.0, 238.0),
        pitch_mm=8.4,
        aging_default=0.70,
        light_mode="daylight",
    ),
    "vintage": PaperStyle(
        key="vintage",
        name="复古暖黄牛皮信笺",
        kind="vintage",
        base_rgb=(236.0, 224.0, 198.0),
        line_rgb=(188.0, 168.0, 140.0),
        margin_rgb=(184.0, 128.0, 114.0),
        pitch_mm=8.4,
        aging_default=1.0,
        light_mode="warm",
    ),
}


WRITER_PRESETS: list[WriterPreset] = [
    WriterPreset(
        key="S1",
        title="硬笔字帖楷",
        aliases=("s1", "kaishu", "字帖楷", "硬笔字帖楷", "c1229"),
        desc="横平竖直、舒展大气，如练过硬笔字帖的工整笔记",
        writer="c1229",
        temperature=0.24,
        top_k=6,
        pen="gel_038",
        char_gap=0.24,
        size_scale=1.0,
    ),
    WriterPreset(
        key="S2",
        title="清爽学霸笔记",
        aliases=("s2", "student", "学霸笔记", "清爽学霸笔记", "清爽", "c1238"),
        desc="清秀利落、干干净净，典型高颜值学生日常笔记风",
        writer="c1238",
        temperature=0.28,
        top_k=8,
        pen="gel_038",
        char_gap=0.25,
        size_scale=0.98,
    ),
    WriterPreset(
        key="S3",
        title="隽秀蓝黑钢笔",
        aliases=("s3", "fountain", "蓝黑钢笔", "隽秀蓝黑钢笔", "钢笔", "c052"),
        desc="抗肩优雅、撇捺舒展，搭配蓝黑钢笔浓淡笔锋",
        writer="c052",
        temperature=0.28,
        top_k=8,
        pen="fountain_blueblack",
        char_gap=0.24,
        size_scale=1.02,
    ),
    WriterPreset(
        key="S4",
        title="温润日常圆楷",
        aliases=("s4", "warm", "圆楷", "温润日常圆楷", "c060"),
        desc="方正饱满、柔和自然，大段正文阅读极舒适",
        writer="c060",
        temperature=0.28,
        top_k=8,
        pen="gel_050",
        char_gap=0.24,
        size_scale=1.0,
    ),
    WriterPreset(
        key="S5",
        title="文艺清瘦手账",
        aliases=("s5", "journal", "手账", "文艺清瘦手账", "c004"),
        desc="细劲修长、留白通透，适合读书摘抄与手写信",
        writer="c004",
        temperature=0.26,
        top_k=8,
        pen="gel_038",
        char_gap=0.27,
        size_scale=1.0,
    ),
    WriterPreset(
        key="S6",
        title="阳光少年硬笔",
        aliases=("s6", "boy", "少年硬笔", "阳光少年硬笔", "c509"),
        desc="折笔清脆、挺拔精神，清爽男生中性笔笔记",
        writer="c509",
        temperature=0.30,
        top_k=8,
        pen="gel_050",
        char_gap=0.24,
        size_scale=1.0,
    ),
    WriterPreset(
        key="S7",
        title="端雅清朗行楷",
        aliases=("s7", "xingkai", "行楷", "端雅清朗行楷", "c089"),
        desc="结体端方、略带行意，工整与流畅的黄金平衡",
        writer="c089",
        temperature=0.28,
        top_k=8,
        pen="gel_038",
        char_gap=0.24,
        size_scale=1.0,
    ),
    WriterPreset(
        key="S8",
        title="潇洒连笔行书",
        aliases=("s8", "cursive", "行书", "潇洒连笔行书", "c1161"),
        desc="自然牵丝连笔、行云流水又不失清晰易读",
        writer="c1161",
        temperature=0.32,
        top_k=10,
        pen="fountain_blueblack",
        char_gap=0.23,
        size_scale=1.02,
    ),
    WriterPreset(
        key="S9",
        title="俊逸清朗钢笔",
        aliases=("s9", "33", "#33", "俊逸", "俊逸清朗钢笔", "c218"),
        desc="抗肩飒爽、高度极稳，自带潇洒利落的硬笔钢笔劲道",
        writer="c218",
        temperature=0.28,
        top_k=8,
        pen="fountain_blueblack",
        char_gap=0.24,
        size_scale=1.0,
    ),
    WriterPreset(
        key="S10",
        title="清丽修长女楷",
        aliases=("s10", "34", "#34", "清丽", "清丽修长女楷", "女楷", "c704"),
        desc="结构极工整、修长清雅，兼具秀气与精致课堂笔记美感",
        writer="c704",
        temperature=0.26,
        top_k=8,
        pen="gel_038",
        char_gap=0.25,
        size_scale=1.0,
    ),
]


def resolve_writer_preset(name: str) -> WriterPreset:
    """按编号/别名/中文名解析精选写手；若传入任意合法原始写手 ID（如 c1218），也可动态构造预设。"""
    key = name.strip()
    low = key.lower()
    for p in WRITER_PRESETS:
        if low == p.key.lower() or low in (a.lower() for a in p.aliases) or key == p.title:
            return p
    if low.startswith("c") and low[1:].isdigit():
        return WriterPreset(
            key=low.upper(),
            title=f"自定义写手 {low}",
            aliases=(low,),
            desc=f"PenGPT-Chinese 原始真人写手 {low}",
            writer=low,
        )
    from .clone import load_cloned_profile, resolve_hand_path

    hp = resolve_hand_path(key)
    if hp is not None:
        prof = load_cloned_profile(hp)
        return WriterPreset(
            key=prof.name,
            title=f"个人字迹({prof.name})",
            aliases=(prof.name,),
            desc=f"从照片克隆的专属个人字迹 (基底 {prof.nearest_writer}, 胖瘦 {prof.aspect_scale:.2f}x, 倾角 {prof.slant_deg:+.1f}°)",
            writer=prof.nearest_writer,
            temperature=prof.temperature,
            top_k=7,
            pen="gel_038",
            char_gap=0.24,
            size_scale=1.0,
            cloned_path=str(hp),
        )
    raise ValueError(
        f"未知字迹预设 {name!r}。可选 S1~S10、已克隆的个人字迹名（`inksoul hands` 查看）或原始写手 ID（如 c1229）。"
    )
