#!/usr/bin/env python3
"""
InkSoul (墨魂) · 零失败多源断点续传模型准备工具 (v0.2)

核心特性：
1. 真实官方上游：AllenReder/PenGPT-Chinese + greydanus/pengpt (精确锁定 commit 1f53c20e 保证 patch 100% 成功)
2. 三源自动故障切换：GitHub Releases -> Hugging Face -> hf-mirror.com（国内无代理也可满速直连）
3. 真·HTTP Range 断点续传 (.part 文件续写) + 指数退避自动重试 + 文件魔数完整性校验（杜绝半截损坏文件）
4. 免 Git 兜底：若本机未安装 git 或 git 克隆超时，自动回退 ZIP 归档下载 + 纯 Python Unified-Diff 补丁器

合规提醒：
PenGPT-Chinese 预训练权重基于中科院 CASIA-OLHWDB 数据集训练，按上游许可【仅限学术研究与个人非商业学习创作用途】。
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TARGET = REPO_ROOT / "vendor" / "PenGPT-Chinese"

ZH_GIT_URL = "https://github.com/AllenReder/PenGPT-Chinese.git"
ZH_ZIP_URL = "https://codeload.github.com/AllenReder/PenGPT-Chinese/zip/refs/heads/main"

PENGPT_GIT_URL = "https://github.com/greydanus/pengpt.git"
PENGPT_COMMIT = "1f53c20efb2d652c7bba2e7ed80ccfcbdcb6c72c"
PENGPT_ZIP_URL = f"https://codeload.github.com/greydanus/pengpt/zip/{PENGPT_COMMIT}"

# 三源镜像模板（按连通性与速度自动轮询切换）
ZH_WEIGHT_MIRRORS = [
    "https://github.com/AllenReder/PenGPT-Chinese/releases/download/v0.1/{name}",
    "https://huggingface.co/AllenReder/PenGPT-Chinese/resolve/main/{name}",
    "https://hf-mirror.com/AllenReder/PenGPT-Chinese/resolve/main/{name}",
]

EN_HAND_URLS = [
    "https://github.com/greydanus/pengpt/releases/download/models-2026-11-16/hand.npz",
]

# 各文件最低合法字节数阈值与魔数类型，防止错误页面(HTML)被当成权重保存
ASSET_SPECS: dict[str, tuple[int, str]] = {
    "pengpt-chinese-5.2M.pt": (18_000_000, "zip"),
    "pengpt-chinese-1.9M.pt": (6_500_000, "zip"),
    "pengpt-chinese-0.83M.pt": (2_800_000, "zip"),
    "glyph_kai.hand.parquet": (900_000, "parquet"),
    "hand.npz": (5_000_000, "zip"),
}

USER_AGENT = "InkSoul-ModelSetup/0.2 (+https://github.com/xprprcpmhndtap-cmd/InkSoul)"


def verify_file_integrity(path: Path, min_bytes: int, kind: str) -> bool:
    """校验文件体积与二进制格式魔数，拦截残缺文件或网关报错 HTML。"""
    if not path.exists():
        return False
    size = path.stat().st_size
    if size < min_bytes:
        return False
    try:
        if kind == "zip":
            return zipfile.is_zipfile(path)
        if kind == "parquet":
            with open(path, "rb") as f:
                head = f.read(4)
                f.seek(-4, os.SEEK_END)
                tail = f.read(4)
            return head == b"PAR1" and tail == b"PAR1"
    except OSError:
        return False
    return True


def download_with_resume(
    urls: list[str],
    dst: Path,
    min_bytes: int = 1024,
    kind: str = "raw",
    retries_per_url: int = 3,
    timeout: int = 25,
) -> Path:
    """支持多镜像自动故障转移、HTTP Range 断点续传、指数退避重试与原子落盘的下载器。"""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if verify_file_integrity(dst, min_bytes, kind):
        print(f"  [OK] 已存在且校验通过: {dst.name} ({dst.stat().st_size / 1e6:.2f} MB)")
        return dst

    part = dst.with_suffix(dst.suffix + ".part")
    last_err: Exception | None = None

    for u_idx, url in enumerate(urls, start=1):
        for attempt in range(1, retries_per_url + 1):
            offset = part.stat().st_size if part.exists() else 0
            headers = {"User-Agent": USER_AGENT}
            if offset > 0:
                headers["Range"] = f"bytes={offset}-"

            req = urllib.request.Request(url, headers=headers)
            try:
                tag = f"[源{u_idx}/{len(urls)} 尝试{attempt}/{retries_per_url}]"
                print(f"  {tag} 下载 {dst.name} <- {url}" + (f" (断点续传自 {offset/1e6:.2f} MB)" if offset else ""))
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    code = getattr(resp, "status", resp.getcode())
                    content_range = resp.headers.get("Content-Range", "")
                    if offset > 0 and code == 206 and content_range:
                        mode = "ab"
                        total = int(content_range.split("/")[-1]) if "/" in content_range and content_range.split("/")[-1].isdigit() else 0
                    else:
                        # 服务器不支持 Range 或返回全量 200，重新从 0 写入
                        offset = 0
                        mode = "wb"
                        cl = resp.headers.get("Content-Length", "")
                        total = int(cl) if cl.isdigit() else 0

                    downloaded = offset
                    t_last = time.time()
                    with open(part, mode) as f:
                        while True:
                            chunk = resp.read(256 * 1024)
                            if not chunk:
                                break
                            f.write(chunk)
                            downloaded += len(chunk)
                            now = time.time()
                            if now - t_last >= 0.8:
                                pct = f" ({downloaded * 100 / total:.1f}%)" if total else ""
                                print(f"    进度: {downloaded / 1e6:.2f} MB{pct}", flush=True)
                                t_last = now

                if verify_file_integrity(part, min_bytes, kind):
                    os.replace(part, dst)
                    print(f"  [完成] {dst.name} ({dst.stat().st_size / 1e6:.2f} MB) 校验通过！")
                    return dst
                else:
                    # 文件内容损坏（如镜像返回了 HTML 错误页），清理损坏的 .part 后换下一尝试
                    bad_sz = part.stat().st_size if part.exists() else 0
                    part.unlink(missing_ok=True)
                    raise RuntimeError(f"下载文件校验未通过 (size={bad_sz}, expected>={min_bytes}, kind={kind})")

            except urllib.error.HTTPError as exc:
                last_err = exc
                if exc.code == 416:
                    # Range 越界，重置 .part 重试
                    part.unlink(missing_ok=True)
                print(f"    [警告] HTTP {exc.code}: {exc.reason}")
            except Exception as exc:
                last_err = exc
                print(f"    [警告] 传输中断: {exc}")

            if attempt < retries_per_url:
                wait_s = min(8.0, 1.5 ** attempt)
                time.sleep(wait_s)

    raise RuntimeError(f"所有镜像源均无法完成下载 {dst.name}，最后错误: {last_err}")


def apply_unified_patch_python(patch_file: Path, target_dir: Path) -> None:
    """纯 Python Unified-Diff 补丁器（当用户环境无 git 命令时的零依赖兜底）。"""
    lines = patch_file.read_text(encoding="utf-8").splitlines(keepends=True)
    i = 0
    cur_file: Path | None = None
    file_lines: list[str] = []
    offset = 0

    def flush_current():
        if cur_file is not None:
            cur_file.parent.mkdir(parents=True, exist_ok=True)
            cur_file.write_text("".join(file_lines), encoding="utf-8", newline="\n")

    hunk_re = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
    while i < len(lines):
        line = lines[i]
        if line.startswith("--- "):
            flush_current()
            plus_line = lines[i + 1]
            rel = plus_line[4:].strip()
            if rel.startswith("b/"):
                rel = rel[2:]
            cur_file = target_dir / rel
            file_lines = cur_file.read_text(encoding="utf-8").splitlines(keepends=True) if cur_file.exists() else []
            # 统一换行为 \n 便于匹配
            file_lines = [ln.replace("\r\n", "\n") for ln in file_lines]
            offset = 0
            i += 2
            continue
        m = hunk_re.match(line)
        if m and cur_file is not None:
            orig_start = int(m.group(1))
            idx = max(0, orig_start - 1 + offset)
            i += 1
            new_chunk: list[str] = []
            remove_count = 0
            while i < len(lines) and not lines[i].startswith(("@@ ", "--- ", "diff --git ")):
                hl = lines[i].replace("\r\n", "\n")
                if hl.startswith("\\ No newline"):
                    i += 1
                    continue
                tag = hl[0] if hl else " "
                body = hl[1:] if hl else "\n"
                if tag == " ":
                    new_chunk.append(body)
                    remove_count += 1
                elif tag == "-":
                    remove_count += 1
                elif tag == "+":
                    new_chunk.append(body)
                i += 1
            file_lines[idx : idx + remove_count] = new_chunk
            offset += len(new_chunk) - remove_count
            continue
        i += 1
    flush_current()


def _extract_zip_root(zip_path: Path, dst_dir: Path) -> None:
    with tempfile.TemporaryDirectory() as td:
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(td)
        subs = [p for p in Path(td).iterdir() if p.is_dir()]
        src = subs[0] if len(subs) == 1 else Path(td)
        if dst_dir.exists():
            shutil.rmtree(dst_dir)
        shutil.copytree(src, dst_dir)


def prepare_source_code(target_dir: Path) -> None:
    """准备 AllenReder/PenGPT-Chinese 与精确锁定的 greydanus/pengpt@1f53c20e 并应用中文补丁。"""
    marker = target_dir / "pengpt" / ".zh_patched"
    if (target_dir / "pengpt" / "pengpt.py").exists() and marker.exists():
        print(f"  [OK] PenGPT-Chinese 源码与中文补丁已就绪: {target_dir}")
        return

    # 校验旧版本是否已经应用过补丁（检查 pengpt.py 中是否含 glyph_len 字段）
    pengpt_py = target_dir / "pengpt" / "pengpt.py"
    if pengpt_py.exists() and "glyph_len" in pengpt_py.read_text(encoding="utf-8", errors="ignore"):
        marker.write_text(PENGPT_COMMIT, encoding="utf-8")
        print(f"  [OK] 检测到已打好补丁的 PenGPT-Chinese 源码: {target_dir}")
        return

    has_git = shutil.which("git") is not None
    target_dir.parent.mkdir(parents=True, exist_ok=True)

    # 1) 拉取 AllenReder/PenGPT-Chinese 外层仓库
    if not (target_dir / "pengpt-zh.patch").exists():
        cloned = False
        if has_git and not target_dir.exists():
            try:
                print(f"  [Git] 克隆 {ZH_GIT_URL} ...")
                subprocess.run(["git", "clone", "--depth", "1", ZH_GIT_URL, str(target_dir)], check=True, timeout=60)
                cloned = True
            except Exception as exc:
                print(f"    [提示] Git 克隆未成功 ({exc})，自动切换 HTTP ZIP 断点下载...")
        if not cloned:
            with tempfile.TemporaryDirectory() as td:
                zp = Path(td) / "pengpt_zh.zip"
                download_with_resume([ZH_ZIP_URL], zp, min_bytes=20_000, kind="zip")
                _extract_zip_root(zp, target_dir)

    # 2) 拉取 greydanus/pengpt 精确锁定 commit 1f53c20efb2d652c7bba2e7ed80ccfcbdcb6c72c 并打补丁
    pengpt_sub = target_dir / "pengpt"
    if pengpt_sub.exists():
        shutil.rmtree(pengpt_sub)

    sub_ready = False
    if has_git:
        try:
            print(f"  [Git] 获取 greydanus/pengpt @ {PENGPT_COMMIT[:10]} ...")
            pengpt_sub.mkdir(parents=True, exist_ok=True)
            subprocess.run(["git", "init", "-q"], cwd=str(pengpt_sub), check=True)
            subprocess.run(["git", "remote", "add", "origin", PENGPT_GIT_URL], cwd=str(pengpt_sub), check=True)
            subprocess.run(["git", "fetch", "--depth", "1", "origin", PENGPT_COMMIT], cwd=str(pengpt_sub), check=True, timeout=60)
            subprocess.run(["git", "checkout", "-q", "FETCH_HEAD"], cwd=str(pengpt_sub), check=True)
            subprocess.run(["git", "apply", str(target_dir / "pengpt-zh.patch")], cwd=str(pengpt_sub), check=True)
            sub_ready = True
        except Exception as exc:
            print(f"    [提示] Git 子模块拉取/补丁未完成 ({exc})，自动切换 ZIP + Python 补丁器...")
            shutil.rmtree(pengpt_sub, ignore_errors=True)

    if not sub_ready:
        with tempfile.TemporaryDirectory() as td:
            zp = Path(td) / "pengpt_base.zip"
            download_with_resume([PENGPT_ZIP_URL], zp, min_bytes=50_000, kind="zip")
            _extract_zip_root(zp, pengpt_sub)
        apply_unified_patch_python(target_dir / "pengpt-zh.patch", pengpt_sub)

    if "glyph_len" not in (pengpt_sub / "pengpt.py").read_text(encoding="utf-8", errors="ignore"):
        raise RuntimeError("pengpt-zh.patch 应用后校验失败，请检查目标目录权限。")

    marker.write_text(PENGPT_COMMIT, encoding="utf-8")
    print("  [完成] 源码与 pengpt-zh.patch 应用成功！")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="InkSoul 模型与笔顺表多源断点续传准备脚本")
    ap.add_argument(
        "--models",
        default="1.9M,5.2M",
        help="要下载的中文模型规格，逗号分隔：可选 0.83M, 1.9M (CPU极速默认), 5.2M (GPU高精默认) 或 all（默认: 1.9M,5.2M）",
    )
    ap.add_argument("--skip-english", action="store_true", help="跳过 5.5MB 英文连笔模型 hand.npz")
    ap.add_argument("--target-dir", default=str(DEFAULT_TARGET), help="安装目标目录（默认 vendor/PenGPT-Chinese）")
    args = ap.parse_args(argv)

    target_dir = Path(args.target_dir).resolve()
    print(f"=== InkSoul 模型环境准备 -> {target_dir} ===")
    print("提示：上游 PenGPT-Chinese 权重训练自 CASIA 数据集，仅供学术研究与个人非商业创作使用。\n")

    # 若指定了本地缓存环境变量，可先拷贝已有文件，缺失文件仍继续走多源校验补齐
    cache_env = os.environ.get("INKSOUL_MODEL_CACHE", "").strip()
    if cache_env and Path(cache_env).exists() and not target_dir.exists():
        print(f"  [缓存] 从 INKSOUL_MODEL_CACHE 预拷贝基础文件: {cache_env}")
        shutil.copytree(cache_env, target_dir, ignore=shutil.ignore_patterns(".git", "__pycache__"))

    # 1. 源码与补丁
    prepare_source_code(target_dir)

    # 2. 标准楷书 6,864 字笔顺骨架表
    glyph_name = "glyph_kai.hand.parquet"
    min_b, kind = ASSET_SPECS[glyph_name]
    download_with_resume(
        [tpl.format(name=glyph_name) for tpl in ZH_WEIGHT_MIRRORS],
        target_dir / "data" / glyph_name,
        min_bytes=min_b,
        kind=kind,
    )

    # 3. 中文模型权重
    wanted = ["0.83M", "1.9M", "5.2M"] if args.models.strip().lower() == "all" else [m.strip() for m in args.models.split(",") if m.strip()]
    for sz in wanted:
        fname = f"pengpt-chinese-{sz}.pt"
        if fname not in ASSET_SPECS:
            raise SystemExit(f"未知模型规格 {sz!r}，可选: 0.83M, 1.9M, 5.2M, all")
        min_b, kind = ASSET_SPECS[fname]
        download_with_resume(
            [tpl.format(name=fname) for tpl in ZH_WEIGHT_MIRRORS],
            target_dir / "weights" / fname,
            min_bytes=min_b,
            kind=kind,
        )

    # 4. 英文 PenGPT 连笔模型
    if not args.skip_english:
        min_b, kind = ASSET_SPECS["hand.npz"]
        download_with_resume(
            EN_HAND_URLS,
            target_dir / "weights" / "hand.npz",
            min_bytes=min_b,
            kind=kind,
        )

    print("\n=== 全部模型与数据校验就绪！可运行 `inksoul doctor` 开始使用 ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
