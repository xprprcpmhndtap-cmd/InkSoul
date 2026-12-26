#!/usr/bin/env python3
"""
一键准备 PenGPT-Chinese (Apache 2.0 源码 + 20MB 权重与 6,864 字标准笔顺表) 到 vendor/PenGPT-Chinese。
注意：PenGPT-Chinese 预训练权重基于中科院 CASIA 在线手写数据集，按上游仓库声明仅限研究与个人非商业体验用途。
"""
from __future__ import annotations

import os
import shutil
import subprocess
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TARGET_DIR = REPO_ROOT / "vendor" / "PenGPT-Chinese"
WEIGHT_URL = "https://github.com/tomsilver/PenGPT-Chinese/releases/download/v0.1/pengpt-chinese-5.2M.pt"
GLYPH_URL = "https://github.com/tomsilver/PenGPT-Chinese/releases/download/v0.1/glyph_kai.hand.parquet"
EN_HAND_URL = "https://github.com/greydanus/pengpt/releases/download/models-2026-11-16/hand.npz"


def run(cmd: list[str], cwd: Path | None = None) -> None:
    print(">", " ".join(cmd))
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


def download(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 100_000:
        print(f"Already exists: {dst}")
        return
    print(f"Downloading {url} -> {dst}")
    urllib.request.urlretrieve(url, dst)


def main() -> int:
    # 1) 若目标已完整，直接退出
    if (TARGET_DIR / "pengpt" / "pengpt.py").exists() and (TARGET_DIR / "weights" / "pengpt-chinese-5.2M.pt").exists():
        print(f"PenGPT-Chinese already ready at {TARGET_DIR}")
        return 0

    # 2) 若通过环境变量 INKSOUL_MODEL_CACHE 指定了本地缓存目录，则优先拷贝
    cache_env = os.environ.get("INKSOUL_MODEL_CACHE", "").strip()
    if cache_env:
        local_cache = Path(cache_env)
        if (local_cache / "pengpt" / "pengpt.py").exists() and (local_cache / "weights" / "pengpt-chinese-5.2M.pt").exists():
            print(f"Copying cached PenGPT-Chinese from {local_cache} -> {TARGET_DIR} ...")
            shutil.copytree(local_cache, TARGET_DIR, ignore=shutil.ignore_patterns(".git", "__pycache__"))
            download(EN_HAND_URL, TARGET_DIR / "weights" / "hand.npz")
            print("Done!")
            return 0

    # 3) 从 GitHub 克隆并打补丁 + 下载 20MB 权重
    TARGET_DIR.parent.mkdir(parents=True, exist_ok=True)
    if not TARGET_DIR.exists():
        run(["git", "clone", "--depth", "1", "https://github.com/tomsilver/PenGPT-Chinese.git", str(TARGET_DIR)])
    pengpt_sub = TARGET_DIR / "pengpt"
    if not (pengpt_sub / "pengpt.py").exists():
        run(["git", "clone", "--depth", "1", "https://github.com/tomsilver/pengpt.git", str(pengpt_sub)])
        patch = TARGET_DIR / "pengpt-zh.patch"
        if patch.exists():
            run(["git", "apply", str(patch)], cwd=pengpt_sub)

    download(WEIGHT_URL, TARGET_DIR / "weights" / "pengpt-chinese-5.2M.pt")
    download(GLYPH_URL, TARGET_DIR / "data" / "glyph_kai.hand.parquet")
    download(EN_HAND_URL, TARGET_DIR / "weights" / "hand.npz")
    print(f"Setup complete! Model ready at {TARGET_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
