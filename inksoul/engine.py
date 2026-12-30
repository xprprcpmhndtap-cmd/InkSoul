"""
神经网络在线笔画轨迹极速推理引擎 (v0.2)：
- 设备自适应模型选择：CUDA GPU 默认 `5.2M`（20MB 高精度），纯 CPU 默认 `1.9M`（7.4MB 极速，官方识别率同为 98.8%），亦可选 `0.83M`
- 极速自回归解码 (`fast_generate`)：预计算去 PAD Cross-Attention KV + 动态切片 Self-Attention KV
- 骨架长度分桶 Batch + 自适应步长上限（消除短字陪跑长字的 Batch 气泡）
- SQLite 同字多变体池缓存 (`StrokeVariantCache`) + 有机手腕微仿射扰动（兼顾毫秒级复用与同字笔笔不同）
- 原生预留自定义连续风格向量 `source_vec` 与前导参考 token `prefix_tokens`，支持个人字迹克隆
"""
from __future__ import annotations

from collections import Counter
import os
import sys
from pathlib import Path

import numpy as np
import torch

from .cache import StrokeVariantCache, apply_organic_micro_variation
from .fast_decode import fast_generate

MODEL_SIZES = ("5.2M", "1.9M", "0.83M")


def get_repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def list_installed_models(pengpt_root: Path) -> list[str]:
    wdir = pengpt_root / "weights"
    return [sz for sz in MODEL_SIZES if (wdir / f"pengpt-chinese-{sz}.pt").exists()]


def find_pengpt_root() -> Path:
    """按优先级定位 PenGPT-Chinese 目录（须含 pengpt/pengpt.py 与至少一款 pengpt-chinese-*.pt）。"""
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
        if (cand / "pengpt" / "pengpt.py").exists() and list_installed_models(cand):
            return cand

    searched = "\n  - ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        "未找到 PenGPT-Chinese 模型目录与权重文件 (weights/pengpt-chinese-*.pt)。\n"
        f"已检索路径：\n  - {searched}\n"
        "请运行 `python scripts/setup_model.py` 一键多源断点续传下载模型，或设置环境变量 INKSOUL_MODEL_DIR。"
    )


def resolve_model_size(pengpt_root: Path, device: str, requested: str = "auto") -> str:
    installed = list_installed_models(pengpt_root)
    if not installed:
        raise FileNotFoundError(f"{pengpt_root / 'weights'} 下未找到任何 pengpt-chinese-*.pt 权重文件。")

    req = (requested or "auto").strip()
    if req != "auto":
        if req not in installed:
            raise FileNotFoundError(
                f"请求的模型规格 {req!r} 尚未下载（已安装: {', '.join(installed)}）。\n"
                f"请运行: python scripts/setup_model.py --models {req}"
            )
        return req

    # auto: GPU 优先 5.2M，CPU 优先 1.9M（速度提升 ~3x 且识别率同为 98.8%）
    prefer = ("5.2M", "1.9M", "0.83M") if device == "cuda" else ("1.9M", "0.83M", "5.2M")
    for p in prefer:
        if p in installed:
            return p
    return installed[0]


class NeuralStrokeEngine:
    def __init__(
        self,
        device: str | None = None,
        model_dir: str | Path | None = None,
        model_size: str = "auto",
        use_cache: bool = True,
    ):
        self.pengpt_root = Path(model_dir) if model_dir else find_pengpt_root()
        self.pengpt_pkg = self.pengpt_root / "pengpt"
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_size = resolve_model_size(self.pengpt_root, self.device, model_size)
        self.ckpt_path = self.pengpt_root / "weights" / f"pengpt-chinese-{self.model_size}.pt"
        self.use_cache = use_cache
        self.cache = StrokeVariantCache() if use_cache else None

        if str(self.pengpt_pkg) not in sys.path:
            sys.path.insert(0, str(self.pengpt_pkg))

        from pengpt import load_for_sampling
        from strokes import to_points, to_strokes

        self._to_strokes = to_strokes
        self._to_points = to_points
        if self.device == "cpu":
            # 小宽度 Transformer 在 CPU 上 4 线程最快，过多线程反而被 OpenMP 同步屏障拖慢
            torch.set_num_threads(min(4, os.cpu_count() or 4))

        prev_cwd = os.getcwd()
        try:
            os.chdir(str(self.pengpt_pkg))
            self.model, self.ds, self.cfg, self.ckpt = load_for_sampling(str(self.ckpt_path), self.device)
        finally:
            os.chdir(prev_cwd)

        self.sources: list[str] = list(self.ds.sources)
        self.valid_hanzi: set[str] = set(self.ds.told.shape_rows.keys())
        self._skel_len_cache: dict[str, int] = {}
        self._en_pen = None
        self._en_mod = None

    def source_id(self, writer: str) -> int:
        if not writer:
            return 0
        if writer not in self.sources:
            raise ValueError(f"未知写手 ID: {writer!r}（当前权重共内置 {len(self.sources)-1} 位真人写手）")
        return self.sources.index(writer)

    def _skeleton_token_len(self, ch: str) -> int:
        """获取标准楷书骨架的 token 长度，用于按复杂度分桶与自适应设置最大解码步数。"""
        if ch in self._skel_len_cache:
            return self._skel_len_cache[ch]
        told = self.ds.told
        st = self.ds.stroke_tok
        if ch not in told.shape_tokens:
            ink = self._to_points(told.shape_file.strokes(told.shape_rows[ch]))
            told.shape_tokens[ch] = st.encode_word(ink)[: self.cfg.glyph_len]
        ln = len(told.shape_tokens[ch])
        self._skel_len_cache[ch] = ln
        return ln

    def _infer_single_chars_bucketed(
        self,
        jobs: list[tuple[str, int]],
        writer: str,
        temperature: float,
        top_k: int,
        seed: int,
        batch_size: int,
        source_vec: torch.Tensor | None = None,
        prefix_tokens: list[int] | None = None,
    ) -> list[list[np.ndarray]]:
        """
        对一批 (char, seed_tag) 任务按标准骨架长度排序分桶，使用 fast_generate 极速并行解码。
        """
        if not jobs:
            return []

        st = self.ds.stroke_tok
        sid = 0 if source_vec is not None else self.source_id(writer)

        # 记录原序并按骨架复杂度升序排列，消除短字陪跑长字
        indexed = [(idx, ch, stag, self._skeleton_token_len(ch)) for idx, (ch, stag) in enumerate(jobs)]
        indexed.sort(key=lambda x: x[3])

        results: list[list[np.ndarray]] = [[] for _ in range(len(jobs))]
        prefix_seq = [st.BOS, *(prefix_tokens or [])]
        T0 = len(prefix_seq)

        prev_cwd = os.getcwd()
        os.chdir(str(self.pengpt_pkg))
        try:
            for start in range(0, len(indexed), batch_size):
                sub = indexed[start : start + batch_size]
                B = len(sub)
                max_skel = max(item[3] for item in sub)
                # 单字真实手写 token 数通常在骨架 token 数的 0.85~1.45 倍之间，留足余量并严控上限
                room = min(self.cfg.max_seq_length - T0, max(48, int(max_skel * 1.75) + 28))

                ctxs = np.stack([self.ds.encode_text(item[1]) for item in sub])
                ctx_t = torch.from_numpy(ctxs).to(self.device)
                src_t = torch.full((B,), sid, dtype=torch.long, device=self.device)
                idx_t = torch.tensor([prefix_seq] * B, dtype=torch.long, device=self.device)
                gen = torch.Generator(device=self.device).manual_seed(seed + start * 37 + sub[0][2] * 101)

                out = fast_generate(
                    self.model,
                    idx_t,
                    ctx_t,
                    max_new_tokens=room,
                    temperature=max(1e-4, temperature),
                    top_k=top_k,
                    do_sample=(temperature > 0),
                    end_token=st.END,
                    pad_token=st.PAD,
                    source=src_t,
                    source_vec=source_vec,
                    generator=gen,
                )
                out_np = out[:, T0:].cpu().numpy()
                for (orig_idx, ch, stag, _slen), row in zip(sub, out_np):
                    end = np.flatnonzero(row == st.END)
                    seq = row[: end[0]] if end.size else row
                    seq = seq[(seq != st.PAD) & (seq != st.WORD)]
                    if len(seq) > 0:
                        pts = st.decode_word(seq, smooth=True)
                        if len(pts) > 0:
                            results[orig_idx] = self._to_strokes(np.asarray(pts, dtype=np.float32))

            # 极少数长连笔截断空字兜底重试
            retry_idx = [i for i, sts in enumerate(results) if not sts]
            if retry_idx:
                B = len(retry_idx)
                ctxs = np.stack([self.ds.encode_text(jobs[i][0]) for i in retry_idx])
                ctx_t = torch.from_numpy(ctxs).to(self.device)
                src_t = torch.full((B,), sid, dtype=torch.long, device=self.device)
                idx_t = torch.tensor([prefix_seq] * B, dtype=torch.long, device=self.device)
                gen = torch.Generator(device=self.device).manual_seed(seed + 88888)
                out = fast_generate(
                    self.model,
                    idx_t,
                    ctx_t,
                    max_new_tokens=min(self.cfg.max_seq_length - T0, 220),
                    temperature=max(1e-4, temperature * 0.85),
                    top_k=max(4, (top_k or 8) - 2),
                    do_sample=True,
                    end_token=st.END,
                    pad_token=st.PAD,
                    source=src_t,
                    source_vec=source_vec,
                    generator=gen,
                )
                for r_i, row in zip(retry_idx, out[:, T0:].cpu().numpy()):
                    end = np.flatnonzero(row == st.END)
                    seq = row[: end[0]] if end.size else row
                    seq = seq[(seq != st.PAD) & (seq != st.WORD)]
                    if len(seq) > 0:
                        pts = st.decode_word(seq, smooth=True)
                        if len(pts) > 0:
                            results[r_i] = self._to_strokes(np.asarray(pts, dtype=np.float32))
        finally:
            os.chdir(prev_cwd)

        return results

    @torch.inference_mode()
    def generate_hanzi_strokes(
        self,
        chars: list[str],
        writer: str = "c1229",
        temperature: float = 0.26,
        top_k: int = 8,
        seed: int = 2026,
        batch_size: int | None = None,
        use_cache: bool | None = None,
        source_vec: torch.Tensor | None = None,
        writer_cache_tag: str | None = None,
        prefix_tokens: list[int] | None = None,
    ) -> list[list[np.ndarray]]:
        """
        为输入汉字序列批量生成真实在线笔画轨迹：
        - 开启变体池缓存时：自动复用/补齐最多 4 个独立真神经网络变体 + 有机手腕微扰，既快又保同字异形；
        - 关闭缓存 (--no-cache) 时：按骨架长度分桶全量现场执行 fast_generate。
        """
        if not chars:
            return []

        bs = batch_size or (96 if self.device == "cuda" else 24)
        cache_enabled = self.use_cache if use_cache is None else use_cache
        valid_positions = [i for i, c in enumerate(chars) if c in self.valid_hanzi]
        valid_chars = [chars[i] for i in valid_positions]
        final_strokes: list[list[np.ndarray]] = [[] for _ in range(len(chars))]
        if not valid_chars:
            return final_strokes

        if not cache_enabled or self.cache is None:
            jobs = [(ch, idx) for idx, ch in enumerate(valid_chars)]
            gen_list = self._infer_single_chars_bucketed(
                jobs, writer, temperature, top_k, seed, bs, source_vec=source_vec, prefix_tokens=prefix_tokens
            )
            for pos, sts in zip(valid_positions, gen_list):
                final_strokes[pos] = sts
            return final_strokes

        # 启用 SQLite 多变体池缓存
        model_tag = f"{self.model_size}_t{int(round(temperature*100))}"
        w_tag = writer_cache_tag or (writer or "default")
        counts = Counter(valid_chars)
        unique_set = set(counts.keys())
        pool = self.cache.fetch_pool(model_tag, w_tag, unique_set)

        # 计算每个字尚需新推理几个独立真变体（单篇高频字最多现场补到 3 个变体，下次遇到再渐进补到 4 个）
        missing_jobs: list[tuple[str, int]] = []
        for ch, cnt in counts.items():
            have = len(pool.get(ch, []))
            target_n = min(self.cache.max_variants, max(min(cnt, 3), min(have + 1, cnt)))
            if have < target_n:
                for v_idx in range(have, target_n):
                    missing_jobs.append((ch, v_idx))

        if missing_jobs:
            inferred = self._infer_single_chars_bucketed(
                missing_jobs, writer, temperature, top_k, seed, bs, source_vec=source_vec, prefix_tokens=prefix_tokens
            )
            to_store: list[tuple[str, int, list[np.ndarray]]] = []
            for (ch, v_idx), sts in zip(missing_jobs, inferred):
                if sts:
                    pool.setdefault(ch, []).append(sts)
                    to_store.append((ch, v_idx, sts))
            self.cache.store_variants(model_tag, w_tag, to_store)

        # 按出现次序轮换取不同真变体，并对第 2 轮及以上复用施加极轻微手腕仿射呼吸变化
        occ_counter: dict[str, int] = {}
        rng = np.random.default_rng(seed + 7919)
        for pos, ch in zip(valid_positions, valid_chars):
            variants = pool.get(ch, [])
            if not variants:
                continue
            occ = occ_counter.get(ch, 0)
            occ_counter[ch] = occ + 1
            chosen = variants[occ % len(variants)]
            if occ >= len(variants):
                final_strokes[pos] = apply_organic_micro_variation(chosen, rng)
            else:
                final_strokes[pos] = [s.copy() for s in chosen]

        return final_strokes

    def _get_en_pen(self):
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
        temperature: float = 0.0,
        top_k: int = 5,
        seed: int = 2026,
    ) -> list[list[np.ndarray]]:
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
