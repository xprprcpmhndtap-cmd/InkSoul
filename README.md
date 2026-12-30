# InkSoul (墨魂) · 开源离线神经网络手写创作引擎

> **个人学习与非商业创作工具（Personal & Research Non-Commercial Use Only）** —— 用中英双核轻量神经网络在线笔画轨迹 + 物理笔锋 + 真实道林纸墨实拍 + 逐笔书写动画，100% 本地离线制作读书摘抄卡、手账美学与短视频手写素材。

![InkSoul 10 大精选高颜值真人字迹总览](examples/inksoul_10_styles_gallery.jpg)

## 核心特性

| 维度 | 传统 TTF 字体方案 | **InkSoul (墨魂) 神经网络笔画引擎** |
| :--- | :--- | :--- |
| **同字差异** | 相同字完全像素复制，一眼假 | **中英双核神经网络逐笔生成真实笔顺坐标（中文 5.2M + 英文 hand.npz），同字/同词笔笔不同** |
| **字迹颜值与个人克隆** | 印刷体 / 只能用别人的字 | **内置 10 大海选高颜值字迹（S1–S10）+ 拍一张照片即可克隆专属个人字迹（`inksoul clone`）** |
| **书写状态与真实瑕疵** | 整页匀速机械、干净到失真 | **状态疲劳曲线（标题认真→页尾放松微草）+ 真实人类瑕疵层（写错半字划掉重写、下墨浓淡波动、偶发飞白）** |
| **物理笔锋** | 固定等宽轮廓，缺少顿挫提锋 | **Catmull-Rom 细分 + 曲率笔压模型**（0.38mm 中性笔 / 0.50mm 签字笔 / F 尖蓝黑钢笔 / 2B 铅笔） |
| **纸张与实拍** | 纯白背景 + 塑料感直线 | **4 种真实物理纸张**（道林横线/手账方格/素白信纸/复古信笺）+ 纸浆折痕 + 淡背面透墨 + **原木书桌本子卷曲实拍** + **扫描复印件** + **实拍空本子自动识线贴字** |
| **视频特效** | 不支持 | **原生记录全部真实笔顺坐标，一键导出 1080p MP4 / 流畅 GIF 逐笔书写动画** |
| **隐私与性能** | 依赖闭源云端 API / CPU 极慢 | **100% 本地离线；CPU 默认 `1.9M` 极速模型 + 去 PAD 预计算解码 + 多变体缓存池，纯 CPU 整页 300 字冷启动仅需十余秒、热启动数秒（GPU 自动启用 `5.2M`）** |
| **可信溯源防伪** | 无标识易被滥用 | **主动嵌入 Exif/XMP (`trainedAlgorithmicMedia`) 声明与不可见 2D 频域盲水印，内置 `inksoul verify` 一键验真** |

---

## 实拍与动画效果预览

| 真实原木书桌实拍（S1 硬笔字帖楷） | 俊逸清朗钢笔实拍（S9 #33 c218） | 清丽修长女楷实拍（S10 #34 c704） |
| :---: | :---: | :---: |
| ![S1 书桌实拍](examples/demo_S1_desk.jpg) | ![S9 书桌实拍](examples/demo_S9_desk.jpg) | ![S10 书桌实拍](examples/demo_S10_desk.jpg) |

| 复古信笺宋词（柳永《雨霖铃》· S3 蓝黑钢笔） | 中英双语古诗词同页手抄（《雨霖铃》× 莎士比亚 *Sonnet 18*） | 实拍空本子自动识线贴字（S10） |
| :---: | :---: | :---: |
| ![柳永雨霖铃复古信笺](examples/demo_poem_yulinling_desk.jpg) | ![中英双语古诗词同页手抄](examples/demo_poem_bilingual_desk.jpg) | ![空本自动识线贴字](examples/demo_paste_photo.jpg) |

逐笔书写过程动画（同时支持导出高清 H.264 `.mp4`）：

![InkSoul 逐笔书写过程动画](examples/demo_S1_writing.gif)

---

## 10 大内置高颜值字迹（`S1`–`S10`）

| 编号 | 风格名 | 写手 ID | 默认笔型 | 风格特征 |
| :--- | :--- | :--- | :--- | :--- |
| **S1** | 硬笔字帖楷 | `c1229` | `gel_038` | 横平竖直、舒展大气，如练过硬笔字帖的工整笔记 |
| **S2** | 清爽学霸笔记 | `c1238` | `gel_038` | 清秀利落、干干净净，典型高颜值学生日常笔记风 |
| **S3** | 隽秀蓝黑钢笔 | `c052` | `fountain_blueblack` | 抗肩优雅、撇捺舒展，搭配蓝黑钢笔浓淡笔锋 |
| **S4** | 温润日常圆楷 | `c060` | `gel_050` | 方正饱满、柔和自然，大段正文阅读极舒适 |
| **S5** | 文艺清瘦手账 | `c004` | `gel_038` | 细劲修长、留白通透，适合读书摘抄与手写信 |
| **S6** | 阳光少年硬笔 | `c509` | `gel_050` | 折笔清脆、挺拔精神，清爽男生中性笔笔记 |
| **S7** | 端雅清朗行楷 | `c089` | `gel_038` | 结体端方、略带行意，工整与流畅的黄金平衡 |
| **S8** | 潇洒连笔行书 | `c1161` | `fountain_blueblack` | 自然牵丝连笔、行云流水又不失清晰易读 |
| **S9** | 俊逸清朗钢笔 | `c218` | `fountain_blueblack` | 抗肩飒爽、高度极稳，自带潇洒利落的硬笔钢笔劲道 |
| **S10** | 清丽修长女楷 | `c704` | `gel_038` | 结构极工整、修长清雅，兼具秀气与精致课堂笔记美感 |

> 除了 10 大精选预设，还支持直接传入 PenGPT-Chinese 内置的任意全部 973 位写手 ID（例如 `--style c766`）。

---

## 快速开始

### 1. 安装依赖

```bash
git clone <your-repo-url> InkSoul
cd InkSoul
python -m venv .venv
# Windows: .venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

> **NVIDIA 显卡加速（强烈推荐）**：若配备 RTX 显卡（如 RTX 40/50 系列），请按 PyTorch 官网安装对应 CUDA 版本（例如 RTX 50 系列安装 `--index-url https://download.pytorch.org/whl/cu128`），整页生成速度可提升 25–30 倍。

### 2. 一键准备底层轨迹模型（三源自动切换 + HTTP Range 断点续传）

```bash
# 默认下载 1.9M (7.6MB, CPU 极速默认) + 5.2M (20MB, GPU 默认) + 英文 hand.npz (5.5MB)
# 内置 GitHub Releases / Hugging Face / hf-mirror.com 自动故障转移与断点续传
python scripts/setup_model.py
inksoul doctor
```

### 3. 命令行使用

```bash
# 查看全部 10 大字迹、4 种笔型与 4 种纸张
inksoul styles

# 生成 10 大字迹横向对比图
inksoul gallery -o examples/inksoul_10_styles_gallery.jpg

# 将文本一键生成真实书桌实拍 + 满幅纸面 + 扫描件 + 逐笔书写 MP4/GIF
inksoul write \
  --file my_note.txt \
  --title "读书笔记 · 2026" \
  --style S9 \
  --paper lined \
  --mode all \
  --mp4 outputs/writing.mp4 \
  --gif outputs/writing.gif \
  -o outputs/

# 换 5mm 手账方格纸 + 2B 铅笔 / 复古信笺 + 蓝黑钢笔
inksoul write --text "春风拂面，静心致远。" --style S10 --paper grid --pen pencil_2b --mode paper -o outputs/

# 中英文古诗词排版（--poem 开启诗句缩进与分节空行，--en-writer 可选英文斜体 8auhv / 花体连笔 oi5r0 / 正楷 tbgxs）
inksoul write --file poem.txt --style S3 --en-writer 8auhv --paper vintage --poem --mode all -o outputs/

# 实拍空白横线本自动识线贴字
inksoul paste-photo --photo my_empty_notebook.jpg --text "把这段话写到我自己的本子上！" --style S2 -o outputs/pasted.jpg

# 【杀手锏】克隆你自己的个人字迹（导出 12 字采样卡 -> 手写拍照 -> 克隆为 my_hand 并用来写任意新文章！）
inksoul clone-sheet -o my_sheet.jpg
inksoul clone --photo my_sheet_photo.jpg --name my_hand --preview outputs/clone_check.jpg
inksoul write --file my_note.txt --style my_hand --fatigue 0.45 --human-flaws 0.5 -o outputs/

# 检验任意图片的 InkSoul AI 生成元数据与抗压缩隐式频域盲水印
inksoul verify outputs/inksoul_desk.jpg
```

---

## 作为 AI Agent Skill 使用

直接将本仓库的 [`skill/SKILL.md`](skill/SKILL.md) 复制到你的 Agent 技能目录（如 `.agents/skills/inksoul-handwriting/SKILL.md`），即可在对话中一句话驱动：

- *“用 S10 清丽修长女楷把这段读书笔记写成 8mm 横线纸，做成真实木桌实拍并导出一份逐笔书写 MP4”*
- *“把这段英语单词和中文复盘贴到我拍的这张空白笔记本照片的第 3 行起”*

---

## 开源许可与合规声明

- **本项目原创代码**：采用 **MIT License** 开源（极速解码器、多变体缓存池、物理笔锋渲染、纸墨物理模拟、实拍合成、空本识线贴字、MP4/GIF 逐笔动画、频域盲水印溯源与 CLI/Skill）。
- **上游神经网络模型致谢与严格非商用许可**：
  - 中文汉字在线笔画轨迹模型基于 [AllenReder/PenGPT-Chinese](https://github.com/AllenReder/PenGPT-Chinese)（Apache-2.0 代码；Hugging Face 镜像：[AllenReder/PenGPT-Chinese](https://huggingface.co/AllenReder/PenGPT-Chinese)），英文连笔模型基于 [greydanus/pengpt](https://github.com/greydanus/pengpt)（Apache-2.0）。
  - **非商用红线**：`PenGPT-Chinese` 预训练权重（`0.83M` / `1.9M` / `5.2M`）训练自中科院 CASIA-OLHWDB 数据集，按上游与数据集许可**严格仅限学术研究与个人非商业学习/创作使用（No Commercial Use）**。本仓库不打包分发任何权重二进制，不可用于任何商业产品、付费代写服务或商业宣传。
- **可信 AI 溯源与禁止滥用声明**：InkSoul 生成的所有图像默认嵌入 IPTC/C2PA 兼容的 `trainedAlgorithmicMedia` 元数据与不可见频域盲水印（可通过 `inksoul verify` 核验），**严禁移除防伪溯源标识，严禁用于伪造签名、合同、借条、病假条、代写作业或任何违法及学术不端行为**。
