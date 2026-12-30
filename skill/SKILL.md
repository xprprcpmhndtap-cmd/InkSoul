---
name: inksoul-handwriting
description: 100% 开源离线的高拟真神经网络手写生成引擎（InkSoul 墨魂）。基于 PenGPT-Chinese 在线笔画轨迹 + 物理笔锋 + 真实纸墨与实拍合成 + 逐笔书写视频。当用户需要用本地开源模型生成真实感极强的手写笔记、手账、读书摘抄、金句卡片、木桌手机实拍图、扫描复印件、实拍空本子识线贴字，或生成逐笔手写过程动画（MP4/GIF）时使用。
---

# InkSoul (墨魂) · 开源神经网络手写 Skill

100% 本地开源离线运行、无需外部闭源 API Key，用神经网络真实在线笔画轨迹（拒绝静态电脑字库重复感）+ 物理笔锋 + 真实纸墨纹理，一键产出**真假难辨的高颜值手写笔记、实拍书桌照片、扫描件与逐笔书写动画**。

## 运行命令基准

确保已在 InkSoul 虚拟环境中执行 `pip install -e .` 与 `python scripts/setup_model.py`。可直接通过 `inksoul <subcommand>`（或在仓库目录下 `python -m inksoul <subcommand>`）调用：

```bash
inksoul doctor
inksoul styles
```

## 10 大精选高颜值字迹（`--style`）

全部从 973 位真实中国人写手里海选并肉眼严选，同字笔笔不同：

| 编号 | 风格名 | 写手 ID | 默认笔型 | 适用场景 |
| :--- | :--- | :--- | :--- | :--- |
| `S1` | **硬笔字帖楷** | `c1229` | `gel_038` | 横平竖直、舒展大气，最工整耐看的课堂/学习笔记 |
| `S2` | **清爽学霸笔记** | `c1238` | `gel_038` | 清秀轻盈、干干净净，高颜值学生日常笔记首选 |
| `S3` | **隽秀蓝黑钢笔** | `c052` | `fountain_blueblack` | 抗肩优雅、撇捺舒展，蓝黑钢笔墨韵，适合摘抄与书信 |
| `S4` | **温润日常圆楷** | `c060` | `gel_050` | 方正饱满、柔和自然，大段正文阅读极舒适 |
| `S5` | **文艺清瘦手账** | `c004` | `gel_038` | 细劲修长、留白通透，手账/金句卡片绝配 |
| `S6` | **阳光少年硬笔** | `c509` | `gel_050` | 折笔清脆、挺拔精神，清爽男生中性笔风 |
| `S7` | **端雅清朗行楷** | `c089` | `gel_038` | 结体端方、略带行意，工整与流畅的平衡点 |
| `S8` | **潇洒连笔行书** | `c1161` | `fountain_blueblack` | 自然牵丝连笔，行云流水且清晰易读 |
| `S9` | **俊逸清朗钢笔** | `c218` | `fountain_blueblack` | 抗肩飒爽、高度极稳，潇洒利落的硬笔钢笔劲道 |
| `S10` | **清丽修长女楷** | `c704` | `gel_038` | 结构极工整、修长清雅，精致女生课堂笔记感 |

- 笔型（`--pen`）：`gel_038`（0.38mm 细黑中性笔）、`gel_050`（0.50mm 炭黑签字笔）、`fountain_blueblack`（F 尖蓝黑钢笔）、`pencil_2b`（2B 石墨铅笔）。
- 纸张（`--paper`）：`lined`（8mm 暖白道林横线）、`grid`（5mm 淡灰方格手账）、`blank`（素白信纸）、`vintage`（复古暖黄信笺）。
- 形态（`--mode`）：`desk`（真实原木书桌 + 本子卷曲实拍）、`paper`（300dpi 满幅真实纸面）、`scan`（黑白高对比扫描复印件）、`all`（三套全出）。
- 英文与诗词增强：内置 `hand.npz` 英文神经网络连笔模型（支持 `--en-writer 8auhv` 英伦斜体 / `oi5r0` 古典花体连笔 / `tbgxs` 清爽正楷，默认自动随中文风格配对）；写中英文诗词时加 `--poem` 启用诗句缩进并保留节间空行。

## 常用工作流

### 1. 环境自检与查看风格
```bash
inksoul doctor
inksoul styles
```

### 2. 一键生成手写笔记 + 真实书桌实拍 + 逐笔书写视频（MP4/GIF）
```bash
inksoul write \
  --file "note.txt" \
  --title "读书笔记" \
  --style S2 \
  --paper lined \
  --mode all \
  --mp4 "out/writing.mp4" \
  --gif "out/writing.gif" \
  -o "out"
```

### 3. 实拍空本子自动识线贴字
```bash
inksoul paste-photo \
  --photo "empty_notebook.jpg" \
  --text "今天的学习复盘：坚持每天深耕一个硬核知识点。" \
  --style S10 \
  --start-line 2 \
  -o "out/pasted.jpg"
```

### 4. 个人字迹拍照克隆（生成“用户自己的字”）
```bash
# 方式 A：生成 12 字标准校准卡，用户手写拍照后自动透视矫正并克隆
inksoul clone-sheet -o "out/calibration_sheet.jpg"
inksoul clone --photo "my_written_sheet.jpg" --name "my_hand" --preview "out/clone_preview.jpg"

# 方式 B：任意白底手写照片（传入照片中按阅读序写的 4~12 个汉字）
inksoul clone --photo "free_sample.jpg" --chars "春风拂面静心致远" --name "my_hand" --preview "out/clone_preview.jpg"

# 查看已克隆字迹并用自己的字迹（叠加书写状态疲劳曲线与自然涂改瑕疵）写任意新文章
inksoul hands
inksoul write --file "note.txt" --style "my_hand" --neatness 0.72 --fatigue 0.45 --human-flaws 0.45 -o "out"
```

### 5. 生成 10 大字迹横向对比图 & AI 溯源盲水印检验
```bash
inksoul gallery -o "out/gallery.jpg"
inksoul verify "out/inksoul_desk.jpg"
```

## 视觉质检与合规红线

- **出图必质检**：每次交付实拍或贴字成片前，须读取输出图片核验字迹是否清晰、横线对齐是否准确、边缘无穿帮。
- **极速推理与缓存**：`--model-size auto|0.83M|1.9M|5.2M`（CPU 默认 `1.9M` 极速模型，GPU 默认 `5.2M`），默认启用本地 SQLite 多变体轨迹缓存池（可加 `--no-cache` 强制全量现场推理）。
- **可信 AI 溯源与合规红线**：输出图片默认嵌入 AI 溯源元数据与隐式频域盲水印（可用 `inksoul verify <img.jpg>` 校验）；上游 CASIA 权重严格仅限学术研究与个人非商业创作使用，严禁任何商用或伪造签字/合同/借条/代写作业等违规行为。
