"""
同字多变体轨迹缓存池 (Variant Pool Cache · SQLite WAL 单文件引擎)：

设计目标：
1. 彻底消除高频汉字在长文与日常多次生成中的重复神经网络推理，将 CPU 整页耗时压进数秒至二十余秒；
2. 严守“拒绝静态字库重复感”底线：每个 (model_tag, writer_tag, char) 维护最多 MAX_VARIANTS (默认 4) 个
   不同随机种子推理出的真实神经网络变体，并且每次取出时再施加极其细腻的有机微仿射手腕扰动，
   确保同一页上 10 个“的”字依然笔笔不同！
"""
from __future__ import annotations

import io
import math
import os
import sqlite3
from pathlib import Path

import numpy as np


def default_cache_path() -> Path:
    env_dir = os.environ.get("INKSOUL_CACHE_DIR", "").strip()
    base = Path(env_dir) if env_dir else (Path.home() / ".inksoul")
    base.mkdir(parents=True, exist_ok=True)
    return base / "stroke_variants_v1.sqlite3"


def _serialize_strokes(strokes: list[np.ndarray]) -> bytes:
    buf = io.BytesIO()
    lengths = np.array([len(s) for s in strokes], dtype=np.int32)
    pts = np.vstack(strokes).astype(np.float32) if strokes else np.zeros((0, 2), dtype=np.float32)
    np.save(buf, lengths, allow_pickle=False)
    np.save(buf, pts, allow_pickle=False)
    return buf.getvalue()


def _deserialize_strokes(blob: bytes) -> list[np.ndarray]:
    buf = io.BytesIO(blob)
    lengths = np.load(buf, allow_pickle=False)
    pts = np.load(buf, allow_pickle=False)
    out: list[np.ndarray] = []
    idx = 0
    for ln in lengths:
        k = int(ln)
        if k > 0:
            out.append(pts[idx : idx + k].copy())
        idx += k
    return out


def apply_organic_micro_variation(
    strokes: list[np.ndarray],
    rng: np.random.Generator,
    rot_deg_std: float = 1.1,
    scale_xy_std: float = 0.022,
) -> list[np.ndarray]:
    """对缓存取出的真实神经网络笔画施加极轻微的手腕角度与横纵呼吸弹性，消除任何完全像素重合。"""
    if not strokes:
        return []
    all_p = np.vstack(strokes)
    cx = float(0.5 * (all_p[:, 0].min() + all_p[:, 0].max()))
    cy = float(0.5 * (all_p[:, 1].min() + all_p[:, 1].max()))

    ang = math.radians(float(np.clip(rng.normal(0.0, rot_deg_std), -2.6, 2.6)))
    ca, sa = math.cos(ang), math.sin(ang)
    sx = float(np.clip(1.0 + rng.normal(0.0, scale_xy_std), 0.94, 1.06))
    sy = float(np.clip(1.0 + rng.normal(0.0, scale_xy_std), 0.94, 1.06))

    out: list[np.ndarray] = []
    for st in strokes:
        p = st.astype(np.float32).copy()
        dx = (p[:, 0] - cx) * sx
        dy = (p[:, 1] - cy) * sy
        p[:, 0] = cx + dx * ca - dy * sa
        p[:, 1] = cy + dx * sa + dy * ca
        out.append(p)
    return out


class StrokeVariantCache:
    def __init__(self, db_path: Path | None = None, max_variants: int = 4):
        self.db_path = db_path or default_cache_path()
        self.max_variants = max_variants
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_db(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS variants (
                    model_tag TEXT NOT NULL,
                    writer_tag TEXT NOT NULL,
                    ch TEXT NOT NULL,
                    v_idx INTEGER NOT NULL,
                    blob BLOB NOT NULL,
                    PRIMARY KEY (model_tag, writer_tag, ch, v_idx)
                )
                """
            )

    def fetch_pool(self, model_tag: str, writer_tag: str, chars: set[str]) -> dict[str, list[list[np.ndarray]]]:
        """批量查出指定字符集在当前 (model, writer) 下已缓存的所有真实轨迹变体列表。"""
        if not chars:
            return {}
        out: dict[str, list[list[np.ndarray]]] = {}
        char_list = list(chars)
        with self._connect() as conn:
            for i in range(0, len(char_list), 400):
                sub = char_list[i : i + 400]
                qmarks = ",".join("?" for _ in sub)
                rows = conn.execute(
                    f"SELECT ch, v_idx, blob FROM variants WHERE model_tag=? AND writer_tag=? AND ch IN ({qmarks}) ORDER BY ch, v_idx",
                    [model_tag, writer_tag, *sub],
                ).fetchall()
                for ch, _v_idx, blob in rows:
                    out.setdefault(ch, []).append(_deserialize_strokes(blob))
        return out

    def store_variants(self, model_tag: str, writer_tag: str, new_items: list[tuple[str, int, list[np.ndarray]]]) -> None:
        """批量写入新推理出的 (ch, v_idx, strokes) 变体。"""
        if not new_items:
            return
        rows = [
            (model_tag, writer_tag, ch, int(v_idx), _serialize_strokes(sts))
            for ch, v_idx, sts in new_items
            if sts and 0 <= v_idx < self.max_variants
        ]
        if not rows:
            return
        with self._connect() as conn:
            conn.executemany(
                "INSERT OR REPLACE INTO variants (model_tag, writer_tag, ch, v_idx, blob) VALUES (?, ?, ?, ?, ?)",
                rows,
            )

    def clear(self) -> None:
        if self.db_path.exists():
            with self._connect() as conn:
                conn.execute("DELETE FROM variants;")
