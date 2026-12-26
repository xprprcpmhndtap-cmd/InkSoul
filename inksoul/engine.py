"""
神经网络在线笔画轨迹推理引擎（基于 PenGPT-Chinese 5.2M）：
- 自动发现模型目录（支持环境变量 INKSOUL_MODEL_DIR、仓库内置 vendor/PenGPT-Chinese 与兼容路径）
- 自动适配 CUDA GPU（如 RTX 5060）或平滑降级 CPU
- 原生 Batch 批量双字联写推理 + 漏字自动单字兜底自愈，兼顾笔势连贯性与 100% 不丢字
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch


def get_repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def find_pengpt_root() -> Path:
    """按优先级定位 PenGPT-Chinese 目录（须含 pengpt/pengpt.py 与 weights/pengpt-chinese-5.2M.pt）。"""
    candidates: list[Path] = []
    env_dir = os.environ.get("INKSOUL_MODEL_DIR", "").strip()
    if env_dir:
        candidates.append(Path(env_dir))

    root = get_repo_root()
    candidates.extend([
        root / "vendor" / "PenGPT-Chinese",
        root.parent / "PenGPT-Chinese",
        Path.home() / ".inksoul" / "PenGPT-Chinese",
    ])

    for cand in candidates:
        if (cand / "pengpt" / "pengpt.py").exists() and (cand / "weights" / "pengpt-chinese-5.2M.pt").exists():
            return cand

    searched = "\n  - ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        "未找到 PenGPT-Chinese 模型目录与权重 weights/pengpt-chinese-5.2M.pt。\n"
        f"已检索路径：\n  - {searched}\n"
        "请运行 `python scripts/setup_model.py` 一键准备模型，或设置环境变量 INKSOUL_MODEL_DIR。"
    )


class NeuralStrokeEngine:
    def __init__(self, device: str | None = None, model_dir: str | Path | None = None):
        self.pengpt_root = Path(model_dir) if model_dir else find_pengpt_root()
        self.pengpt_pkg = self.pengpt_root / "pengpt"
        self.ckpt_path = self.pengpt_root / "weights" / "pengpt-chinese-5.2M.pt"

        if str(self.pengpt_pkg) not in sys.path:
            sys.path.insert(0, str(self.pengpt_pkg))

        from pengpt import load_for_sampling
        from strokes import to_strokes

        self._to_strokes = to_strokes
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if self.device == "cpu":
            torch.set_num_threads(min(4, os.cpu_count() or 4))

        prev_cwd = os.getcwd()
        try:
            os.chdir(str(self.pengpt_pkg))
            self.model, self.ds, self.cfg, self.ckpt = load_for_sampling(str(self.ckpt_path), self.device)
        finally:
            os.chdir(prev_cwd)

        self.sources: list[str] = list(self.ds.sources)
        self.valid_hanzi: set[str] = set(self.ds.told.shape_rows.keys())
        self._en_pen = None
        self._en_mod = None

    def _get_en_pen(self):
        """按需懒加载英文神经网络手写模型 (PenGPT hand.npz，纯 NumPy 推理)。"""
        if self._en_pen is not None:
            return self._en_pen, self._en_mod
        hand_npz = self.pengpt_root / "weights" / "hand.npz"
        inf_dir = self.pengpt_pkg / "inference"
        if not hand_npz.exists() or not (inf_dir / "pen.py").exists():
            return None, None
        if str(inf_dir) not in sys.path:
            sys.path.insert(0, str(inf_dir))
        import pen as en_pen_mod

        self._en_mod = en_pen_mod
        self._en_pen = en_pen_mod.Pen(str(hand_npz))
        return self._en_pen, self._en_mod

    def has_english_neural(self) -> bool:
        pen, _ = self._get_en_pen()
        return pen is not None

    def generate_english_words(
        self,
        words: list[str],
        en_writer: str = "8auhv",
        temperature: float = 0.04,
        top_k: int = 5,
        seed: int = 2026,
    ) -> list[list[np.ndarray]]:
        """
        使用英文 PenGPT (hand.npz) 按词连贯生成英文单词的真实在线笔画轨迹。
        返回的每个坐标数组仍在模型原生单位下（其中 y=0 为英文基线，大写顶约 -0.22，下伸底约 +0.08）。
        """
        if not words:
            return []
        pen, en_mod = self._get_en_pen()
        if pen is None:
            return [[] for _ in words]
        wname = en_writer if en_writer in pen.writers else "8auhv"
        pts_list = pen.write(" ".join(words), writer=wname, temperature=temperature, top_k=top_k, seed=seed)
        result: list[list[np.ndarray]] = []
        for pts in pts_list:
            pts = np.asarray(pts, dtype=np.float32)
            if len(pts) == 0:
                result.append([])
                continue
            st_list = [pts[a:b, :2].copy() for a, b in en_mod.strokes(pts) if b > a]
            result.append(st_list)
        while len(result) < len(words):
            result.append([])
        return result[: len(words)]

    def source_id(self, writer: str) -> int:
        if not writer:
            return 0
        if writer not in self.sources:
            raise ValueError(f"未知写手 ID: {writer!r}（当前权重共内置 {len(self.sources)-1} 位真人写手）")
        return self.sources.index(writer)

    @torch.inference_mode()
    def generate_hanzi_strokes(
        self,
        chars: list[str],
        writer: str = "c1229",
        temperature: float = 0.26,
        top_k: int = 8,
        seed: int = 2026,
        batch_size: int | None = None,
    ) -> list[list[np.ndarray]]:
        """
        为输入汉字序列批量生成真实在线笔画轨迹。
        - 返回列表与输入 chars 等长（不在 6,864 字标准笔顺表中的字符返回空列表，由上层兜底）。
        """
        if not chars:
            return []

        bs = batch_size or (64 if self.device == "cuda" else 16)
        st = self.ds.stroke_tok
        sid = self.source_id(writer)
        max_new = min(self.cfg.max_seq_length - 1, 240)

        # 只将模型支持的汉字送入神经网络，记住原始下标
        valid_positions = [i for i, c in enumerate(chars) if c in self.valid_hanzi]
        valid_chars = [chars[i] for i in valid_positions]
        final_strokes: list[list[np.ndarray]] = [[] for _ in range(len(chars))]
        if not valid_chars:
            return final_strokes

        prev_cwd = os.getcwd()
        os.chdir(str(self.pengpt_pkg))
        try:
            def run_batch(text_list: list[str], seed_offset: int) -> list[list[list[np.ndarray]]]:
                res: list[list[list[np.ndarray]]] = []
                for start in range(0, len(text_list), bs):
                    sub = text_list[start : start + bs]
                    B = len(sub)
                    ctxs = np.stack([self.ds.encode_text(t) for t in sub])
                    ctx_t = torch.from_numpy(ctxs).to(self.device)
                    src_t = torch.full((B,), sid, dtype=torch.long, device=self.device)
                    idx_t = torch.full((B, 1), st.BOS, dtype=torch.long, device=self.device)
                    gen = torch.Generator(device=self.device).manual_seed(seed + seed_offset + start * 17)
                    out = self.model.generate(
                        idx_t,
                        ctx_t,
                        max_new_tokens=max_new,
                        temperature=max(1e-4, temperature),
                        top_k=top_k,
                        do_sample=(temperature > 0),
                        end_token=st.END,
                        pad_token=st.PAD,
                        source=src_t,
                        generator=gen,
                    )
                    out_np = out[:, 1:].cpu().numpy()
                    for row in out_np:
                        end = np.flatnonzero(row == st.END)
                        seq = row[: end[0]] if end.size else row
                        seq = seq[seq != st.PAD]
                        toks = [w[w != st.WORD] for w in np.split(seq, np.flatnonzero(seq == st.WORD))]
                        toks = [t for t in toks if len(t)]
                        words_st = []
                        for t in toks:
                            pts = st.decode_word(t, smooth=True)
                            words_st.append(self._to_strokes(np.asarray(pts, dtype=np.float32)) if len(pts) > 0 else [])
                        res.append(words_st)
                return res

            chunks = [valid_chars[i : i + 2] for i in range(0, len(valid_chars), 2)]
            pair_res = run_batch([" ".join(p) for p in chunks], seed_offset=0)

            out_valid: list[list[np.ndarray]] = [[] for _ in range(len(valid_chars))]
            missing: list[int] = []
            for ci, (pair, words_st) in enumerate(zip(chunks, pair_res)):
                base = ci * 2
                for k in range(len(pair)):
                    if k < len(words_st) and len(words_st[k]) > 0:
                        out_valid[base + k] = words_st[k]
                    else:
                        missing.append(base + k)

            if missing:
                retry_res = run_batch([valid_chars[idx] for idx in missing], seed_offset=9999)
                for idx, words_st in zip(missing, retry_res):
                    if words_st and len(words_st[0]) > 0:
                        out_valid[idx] = words_st[0]

            for pos, sts in zip(valid_positions, out_valid):
                final_strokes[pos] = sts
        finally:
            os.chdir(prev_cwd)

        return final_strokes
