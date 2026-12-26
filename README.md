# InkSoul (墨魂) · 开源离线神经网络手写生成引擎

> **告别塑料感电脑字体与闭源 API** —— 用 5.2M 神经网络在线笔画轨迹 + 物理笔锋 + 真实道林纸墨实拍 + 逐笔书写动画，100% 本地离线写出真假难辨的高颜值中文手写笔记、手账卡片与视频素材。

![InkSoul 10 大精选高颜值真人字迹总览](examples/inksoul_10_styles_gallery.jpg)

## 核心特性

| 维度 | 传统 TTF 字体方案 | **InkSoul (墨魂) 神经网络笔画引擎** |
| :--- | :--- | :--- |
| **同字差异** | 相同字完全像素复制，一眼假 | **中英双核神经网络逐笔生成真实笔顺坐标（中文 5.2M + 英文 hand.npz），同字/同词笔笔不同** |
| **字迹颜值** | 印刷体/呆板书法感 | **中文 973 人海选 10 大精选字迹（S1–S10）+ 英文 1,193 位真人连笔/斜体自动配对** |
| **物理笔锋** | 固定等宽轮廓，缺少顿挫提锋 | **Catmull-Rom 细分 + 曲率笔压模型**（0.38mm 中性笔 / 0.50mm 签字笔 / F 尖蓝黑钢笔 / 2B 铅笔） |
| **纸张与实拍** | 纯白背景 + 塑料感直线 | **4 种真实物理纸张**（道林横线/手账方格/素白信纸/复古信笺）+ 纸浆折痕 + 淡背面透墨 + **原木书桌本子卷曲实拍** + **扫描复印件** + **实拍空本子自动识线贴字** |
| **视频特效** | 不支持 | **原生记录全部真实笔顺坐标，一键导出 1080p MP4 / 流畅 GIF 逐笔书写动画** |
| **隐私与成本** | 依赖闭源云端 API / 收费 | **100% 本地离线运行，支持 NVIDIA CUDA GPU 批量加速（RTX 5060 整页 300 字仅需 ~16 秒），无 GPU 自动回退 CPU** |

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

### 2. 一键准备底层轨迹模型（仅 ~20 MB）

```bash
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
```

---

## 作为 AI Agent Skill 使用

直接将本仓库的 [`skill/SKILL.md`](skill/SKILL.md) 复制到你的 Agent 技能目录（如 `.agents/skills/inksoul-handwriting/SKILL.md`），即可在对话中一句话驱动：

- *“用 S10 清丽修长女楷把这段读书笔记写成 8mm 横线纸，做成真实木桌实拍并导出一份逐笔书写 MP4”*
- *“把这段英语单词和中文复盘贴到我拍的这张空白笔记本照片的第 3 行起”*

---

## 开源许可与合规声明

- **本项目原创代码**：采用 **MIT License** 开源（物理笔锋渲染、中英数全字符轨迹生成、纸墨物理模拟、实拍合成、空本识线贴字、MP4/GIF 逐笔动画与 CLI/Skill）。
- **上游神经网络模型致谢与许可**：汉字在线笔画轨迹推理基于开源项目 [PenGPT-Chinese](https://github.com/tomsilver/PenGPT-Chinese)（源码为 Apache 2.0）。其官方预训练权重 `pengpt-chinese-5.2M.pt` 训练自中科院 CASIA-OLHWDB 数据集，按上游仓库说明**仅限学术研究与个人非商业体验用途**，本仓库不直接分发权重文件，用户运行 `scripts/setup_model.py` 自行按上游许可获取。
- **合理使用声明**：InkSoul 旨在服务读书笔记视觉卡片、手账美学、设计演示与短视频手写特效创作，**严禁用于伪造签名、合同、借条、病假条或任何违法及学术不端行为**。
