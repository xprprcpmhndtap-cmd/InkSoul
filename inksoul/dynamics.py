"""
书写状态曲线、风格滑杆与真实人类瑕疵层 (Writing Dynamics & Human Imperfections)：

解决“整页机械匀速、太干净就是假”的核心体验痛点：
1. 宏观风格滑杆 (`StyleSliders`)：
   - `neatness` (0.0~1.0)：工整 ↔ 潇洒潦草（联动采样温度、行线波动、字大小错落度）
   - `slant_deg` (-12~+15°)：手腕倾斜与横画抗肩剪切微调
   - `aspect_scale` (0.72~1.35)：字形修长 ↔ 扁宽比例控制
   - `spacing_scale` (0.65~1.55)：字距疏密呼吸控制
   - `fatigue` (0.0~1.0)：一页之内的书写状态疲劳曲线（标题认真端正 -> 开篇拘谨 -> 页中流畅 -> 页尾手腕放松微倾微草）
2. 真实人类瑕疵层 (`human_flaws` 0.0~1.0)：
   - 偶发写错半个字 -> 手绘双横线/斜线自然划掉 -> 紧接着重写正确字（自动避让行宽，绝不重叠撞字）
   - 连续书写下墨量低频起伏、换行停顿起笔微积墨、长笔画末段偶发笔尖刮纸微飞白
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


@dataclass
class DynamicsConfig:
    neatness: float = 0.78          # 0.0 (最随性潦草) ~ 1.0 (最严谨工整)
    slant_deg: float = 0.0          # 额外倾角偏移（度，正值向右上倾/右斜）
    aspect_scale: float = 1.0       # 字宽缩放 (>1 更扁宽, <1 更修长)
    spacing_scale: float = 1.0      # 字距缩放倍率
    thickness_scale: float = 1.0    # 笔锋粗细倍率
    size_jitter: float = 0.025      # 单字大小起伏标准差
    fatigue: float = 0.32           # 0.0~1.0: 整页从头到尾的放松/疲劳状态曲线强度
    human_flaws: float = 0.0        # 0.0~1.0: 涂改划掉重写 + 出墨不均飞白瑕疵强度


@dataclass
class LineState:
    """某一行的实时书写状态（由整页进度 page_progress in [0,1] 与 DynamicsConfig 共同决定）。"""
    size_mult: float
    slant_deg: float
    aspect_scale: float
    wave_amp_mult: float
    jitter_mult: float
    gap_mult: float


def compute_line_state(cfg: DynamicsConfig, page_progress: float, is_title: bool = False) -> LineState:
    """
    计算当前行的书写状态曲线：
    - 标题行：格外认真端正（波动更小，字更稳）
    - 正文随 page_progress (0->1) 推进：手腕逐渐放松，字微放大舒展、倾角略增、基线与字距波动渐增
    """
    neat = float(np.clip(cfg.neatness, 0.0, 1.0))
    mess = 1.0 - neat
    fat = float(np.clip(cfg.fatigue, 0.0, 1.0))
    p = 0.0 if is_title else float(np.clip(page_progress, 0.0, 1.0))

    # 非线性疲劳曲线：前 25% 保持专注，中后段柔和放松
    relax = (p ** 1.35) * fat

    if is_title:
        return LineState(
            size_mult=1.0,
            slant_deg=cfg.slant_deg * 0.85,
            aspect_scale=cfg.aspect_scale,
            wave_amp_mult=0.55 + 0.50 * mess,
            jitter_mult=0.55 + 0.55 * mess,
            gap_mult=cfg.spacing_scale * 1.05,
        )

    return LineState(
        size_mult=1.0 + 0.055 * relax,
        slant_deg=cfg.slant_deg + 2.8 * relax + 1.8 * (mess - 0.22),
        aspect_scale=cfg.aspect_scale * (1.0 + 0.045 * relax),
        wave_amp_mult=(0.65 + 1.45 * mess) * (1.0 + 0.65 * relax),
        jitter_mult=(0.65 + 1.50 * mess) * (1.0 + 0.60 * relax),
        gap_mult=cfg.spacing_scale * (1.0 + 0.10 * relax),
    )


def effective_sampling_temperature(base_temp: float, cfg: DynamicsConfig) -> float:
    """将工整度滑杆映射为神经网络采样温度：neatness=1.0 时极稳重，neatness=0.2 时更潇洒多连笔。"""
    neat = float(np.clip(cfg.neatness, 0.0, 1.0))
    # neat=0.78 时倍率约为 1.0；neat=1.0 -> 0.80x；neat=0.0 -> 1.55x
    mult = 1.55 - 0.75 * neat
    return float(np.clip(base_temp * mult, 0.16, 0.58))


def apply_character_biometrics(
    strokes: list[np.ndarray],
    adv_w: float,
    target_h_px: float,
    aspect_scale: float,
    slant_deg: float,
    size_jitter: float,
    rng: np.random.Generator,
) -> tuple[list[np.ndarray], float]:
    """
    将个人几何指纹 / 风格滑杆（胖瘦宽高比、手腕倾斜/抗肩角度、字大小自然起伏）施加到归一化后的单字笔画上。
    """
    if not strokes:
        return strokes, adv_w

    s_jit = float(np.clip(1.0 + rng.normal(0.0, size_jitter), 0.88, 1.14))
    sx = aspect_scale * s_jit
    sy = s_jit
    # 围绕底部基线附近做轻微水平右倾剪切 + 抗肩微旋
    rad = math.radians(float(np.clip(slant_deg, -16.0, 18.0)))
    shear_x = math.tan(rad * 0.65)
    rot_rad = -rad * 0.35  # 抗肩：横画轻微向右上抬
    ca, sa = math.cos(rot_rad), math.sin(rot_rad)

    cx = adv_w * 0.5
    cy = target_h_px * 0.62
    base_y = target_h_px * 0.92

    out: list[np.ndarray] = []
    for st in strokes:
        p = st.astype(np.float32).copy()
        # 1) 胖瘦与大小起伏
        x = (p[:, 0] - cx) * sx + cx * sx
        y = (p[:, 1] - base_y) * sy + base_y
        # 2) 斜体手腕剪切 + 抗肩微旋
        x = x + (base_y - y) * shear_x
        dx = x - cx * sx
        dy = y - cy
        px_new = cx * sx + dx * ca - dy * sa
        py_new = cy + dx * sa + dy * ca
        out.append(np.stack([px_new, py_new], axis=1).astype(np.float32))

    return out, max(target_h_px * 0.36, adv_w * sx)


def make_strikethrough_mistake_token(
    orig_strokes: list[np.ndarray],
    orig_w: float,
    body_px: float,
    rng: np.random.Generator,
) -> tuple[list[np.ndarray], float]:
    """
    构造一个极其逼真的“写错半个字立刻划掉”瑕疵 Token：
    1. 截取原字前 45%~75% 的笔画（并故意略微写歪一点点，像人手滑写错的一瞬间）；
    2. 叠加上自然手绘的『双横划掉线』或『Z 字急促斜涂改线』；
    返回 (mistake_strokes, advance_width) 供排版器直接插在正确字前面！
    """
    if not orig_strokes:
        return [], 0.0

    n_keep = max(1, int(round(len(orig_strokes) * float(rng.uniform(0.45, 0.78)))))
    partial: list[np.ndarray] = []
    slip_dx = float(rng.normal(0.0, body_px * 0.03))
    slip_dy = float(rng.normal(0.0, body_px * 0.03))
    for st in orig_strokes[:n_keep]:
        s = st.copy()
        s[:, 0] = s[:, 0] * 0.94 + slip_dx
        s[:, 1] = s[:, 1] * 0.96 + slip_dy
        partial.append(s)

    all_p = np.vstack(partial)
    x0 = max(0.0, float(all_p[:, 0].min()) - body_px * 0.05)
    x1 = max(x0 + body_px * 0.38, float(all_p[:, 0].max()) + body_px * 0.07)
    ym = float(0.5 * (all_p[:, 1].min() + all_p[:, 1].max()))

    style_pick = int(rng.integers(0, 3))
    strike_strokes: list[np.ndarray] = []
    j = lambda a: float(rng.normal(0.0, a * body_px))

    if style_pick in (0, 1):
        # 经典学生日常：两条干脆利落微带弧度的双横线完整划过错字
        b1 = np.array(
            [
                [x0 - 0.09 * body_px, ym - 0.07 * body_px + j(0.015)],
                [0.5 * (x0 + x1), ym - 0.09 * body_px + j(0.015)],
                [x1 + 0.11 * body_px, ym - 0.08 * body_px + j(0.015)],
            ],
            dtype=np.float32,
        )
        b2 = np.array(
            [
                [x0 - 0.08 * body_px, ym + 0.07 * body_px + j(0.015)],
                [0.5 * (x0 + x1), ym + 0.06 * body_px + j(0.015)],
                [x1 + 0.12 * body_px, ym + 0.05 * body_px + j(0.015)],
            ],
            dtype=np.float32,
        )
        strike_strokes.extend([b1, b2])
    else:
        # 三道紧凑斜线划掉
        y_top = max(0.12 * body_px, float(all_p[:, 1].min()) - 0.03 * body_px)
        y_bot = min(0.95 * body_px, float(all_p[:, 1].max()) + 0.04 * body_px)
        for k in range(3):
            u = (k + 0.5) / 3.0
            sx_top = x0 + u * (x1 - x0) + 0.09 * body_px
            sx_bot = x0 + u * (x1 - x0) - 0.09 * body_px
            sl = np.array([[sx_top + j(0.01), y_top + j(0.01)], [sx_bot + j(0.01), y_bot + j(0.01)]], dtype=np.float32)
            strike_strokes.append(sl)

    return partial + strike_strokes, max(orig_w * 0.90, x1 + 0.06 * body_px)


def inject_line_mistakes(
    tokens: list[tuple[str, list[np.ndarray], float]],
    body_px: float,
    human_flaws: float,
    rng: np.random.Generator,
) -> list[tuple[str, list[np.ndarray], float]]:
    """
    在正文 token 列表中按 human_flaws (0.0~1.0) 低概率自然插入“写错划掉重写”：
    flaws=0.5 时平均约每 110~140 个汉字出现 1~2 处自然涂改，恰到好处不显脏乱。
    """
    flaw = float(np.clip(human_flaws, 0.0, 1.0))
    if flaw <= 0.01 or len(tokens) < 6:
        return tokens

    # 单字触发概率：flaw=0.5 -> ~0.0085 (整页 260 字约 2 处)；flaw=1.0 -> ~0.018 (整页约 4-5 处)
    prob = 0.018 * (flaw ** 1.15)
    out: list[tuple[str, list[np.ndarray], float]] = []
    cooldown = 0
    for idx, (ch, nst, gw) in enumerate(tokens):
        if cooldown > 0:
            cooldown -= 1
        # 只在笔画数 >= 4 的中间汉字上触发错字划掉，绝不在句首第一字或标点上触发
        if (
            cooldown == 0
            and idx >= 2
            and ("\u4e00" <= ch <= "\u9fff")
            and len(nst) >= 4
            and float(rng.random()) < prob
        ):
            m_st, m_w = make_strikethrough_mistake_token(nst, gw, body_px, rng)
            if m_st:
                out.append(("\u0000", m_st, m_w))  # 特殊标记，排版当作普通汉字留间距
                cooldown = 28  # 至少隔 28 字才可能再错一次，避免扎堆
        out.append((ch, nst, gw))
    return out


class InkFlowSimulator:
    """模拟一整页连续书写过程中的真实墨水流动起伏、停顿起笔微积墨与偶发飞白。"""

    def __init__(self, human_flaws: float, rng: np.random.Generator):
        self.flaw = float(np.clip(human_flaws, 0.0, 1.0))
        self.rng = rng
        self.flow = 0.96
        self.since_pause = 0

    def notify_pause(self) -> None:
        """换行或句末标点停顿后，笔尖重新蓄满墨水。"""
        self.since_pause = 0
        self.flow = min(1.0, self.flow + 0.04)

    def next_char_ink_profile(self) -> tuple[float, float, bool]:
        """
        返回当前字的 (ink_strength, scratch_dropout, has_start_blob):
        - ink_strength: 墨色浓淡 (0.78 ~ 1.0)
        - scratch_dropout: 笔尖偶发刮纸微飞白强度 (0.0 ~ 0.35)
        - has_start_blob: 停顿后落笔第一点是否有极轻微的蓄墨浓点
        """
        if self.flaw <= 0.01:
            return float(self.rng.uniform(0.92, 1.0)), 0.0, False

        # 随机游走模拟滚珠下墨缓慢变淡再恢复
        self.flow += float(self.rng.normal(-0.004 * self.flaw, 0.018 * (0.4 + 0.6 * self.flaw)))
        if self.flow < 0.80:
            self.flow += 0.06  # 手腕微加力回墨
        self.flow = float(np.clip(self.flow, 0.78, 1.0))

        has_blob = (self.since_pause == 0) and (float(self.rng.random()) < 0.28 * self.flaw)
        scratch = (
            float(self.rng.uniform(0.14, 0.32)) * self.flaw
            if (self.since_pause > 6 and float(self.rng.random()) < 0.06 * self.flaw)
            else 0.0
        )
        self.since_pause += 1
        return self.flow, scratch, has_blob
