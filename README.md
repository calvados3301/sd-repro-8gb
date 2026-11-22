# 扩散模型与语义缓存：把论文结论搬到一台 8GB 笔记本上

> **EN** — A single-machine reproduction study of diffusion models (DDPM → DDIM → LDM / Stable Diffusion → DiT) and LLM semantic caching, on one **RTX 4060 Laptop GPU with 8 GB VRAM**. 15 controlled experiments, measured numbers, plots, and an explicit list of negative results.

**它回答一个问题**：这些论文报的数字，在 8GB 单卡上还成立吗？不成立的地方，是论文错了，还是我的实验尺度不够？

不是新方法，不追 SOTA。每个实验都只改一个变量，每条结论标注 **支持 / 不可判 / 不支持**，负结果与正结果同等保留。

---

## 关键结果

| # | 实验 | 实测 | 结论 |
|---|---|---|---|
| 1 | 官方 DDIM · CIFAR-10 · 5 万样本 | 10 步 FID：**quad 22.76** / uniform **30.24** | 时间步间隔值 25% FID；diffusers 默认用 uniform，这解释了"总比论文差一点" |
| 2 | 同分布对照（test 10k vs train 50k） | **FID 3.15** | 先证明评测管线正确，再谈与论文的差距 |
| 3 | SD1.5 LoRA 微调 | 800 步 / **7 分 47 秒** / **2.8 GB** / 产物 **3.2 MB**（全参 0.06%） | 8GB 能训，0.06% 参数即可改写成像风格 |
| 4 | DiT-XL/2 推理 | 4 图 × 250 步 = **23.4 s**，峰值 **2.25 GB** | 8GB 完全吃得下 DiT-XL，瓶颈不是显存 |
| 5 | VAE 潜空间 | 512²×3 → **4×64²**（**48×**），PSNR **30.73 dB** | LDM 的核心赌注成立 |
| 6 | 语义缓存阈值扫描 | 正负样本距离中位数 **0.250 vs 0.265**（重叠） | 误命中 ≤10% 时命中率为 0 —— **阈值不是杠杆** |
| 7 | 语义缓存端到端（45 条真实查询） | 省 **18% token**、917→**748 ms**，但 **4% 错答** | 高命中率 ≠ 收益 |
| 8 | 0.5B 复核模型 | 8/8 全判"命中"，对陷阱 **0% 准确** | 复核须 ≥7B 或专用 NLI |

完整 15 行见 [`REPORT.md`](REPORT.md) §0，论文逐条对照见 §5，失败清单见 §6。

---

## 三个最有信息量的发现

**① 同一组实验，换个时间步间隔，FID 差 25%。**
复现官方 `ermongroup/ddim` 的 CIFAR-10 协议（每组 5 万样本、官方 Inception FID）：10 步时 `quad` 间隔 22.76、`uniform` 30.24。之前一直用 diffusers 的默认（`timestep_spacing="leading"`，即 uniform），所以自测图总比论文"差一点"——不是模型的问题，是采样网格的问题。

**② 语义缓存的命中率与收益是两回事。**
自建 63 条带干扰项的评测集（15 基准问 / 30 改写 / 15 "形似神不似"陷阱 / 3 OOD）。放宽阈值时，改写命中率从 17% 涨到 93%，**陷阱误命中同样从 13% 涨到 93%**；正负样本的距离分布几乎重合，所以任何阈值都在拿误命中换命中。端到端只省 18% token，却引入 4% 错误答案。

**③ "冻结主干挂 LoRA" 能改风格，改不了强条件。**
SD1.5 上 3.2 MB 适配器换掉整个成像风格；同样方法挂到 DiT-XL/2，只学到了数据集的背景色彩，生成的仍是"金毛"——采样时 class token 的语义强于 LoRA 的修正量。要换概念，得全量微调或改文本条件（即 PixArt 那条路线）。

---

## 结果图

![采样器对比：同 seed 下 DDIM / Euler / DPM++ 构图一致](out/01_samplers.png)
![LoRA 前后：base / scale 0.6 / scale 1.0](out/06_lora_compare.png)
![语义缓存阈值扫描：两条曲线几乎重叠](out/15_cache_curve.png)
![官方 DDIM 生成的 CIFAR-10 样本（32×32，最近邻放大 4 倍）](out/17_cifar_official.png)

---

## 仓库结构

```
.
├── REPORT.md                 # 主报告：15 组实验的动机、数字、解读与边界
├── REPOS_REVIEW.md           # 官方/开源仓库的实跑与读码记录（含上面第 1、2 行结果）
├── sd_demo.py                # 实验 ①②③：采样器 / CFG / VAE 潜空间
├── sd_edit.py                # 实验 ④⑤：img2img strength / 中英文 prompt
├── sd_lora_eval.py           # 实验 ⑦：base vs LoRA@0.6/@1.0
├── sd_sampler_ablation.py    # 实验 ①b：DDPM 随机基线（补做的对照）
├── dit_demo.py               # 实验 ⑧⑨⑩：DiT-XL/2 类别 / 步数 / CFG
├── dit_train.py              # 实验 ⑪⑫：从零训 DiT-S/2 + adaLN-Zero 消融
├── dit_finetune.py           # 实验 ⑬：DiT-XL/2 的 LoRA 微调
├── cache_eval.py             # 实验 ⑭：语义缓存阈值扫描
├── cache_e2e.py              # 实验 ⑮：端到端 4 策略对比
├── fetch.py / dl_multi.py    # 工具：断点续传 / 多线程分块下载
├── dit_src/                  # 官方 DiT 代码（见 NOTICE.md）
├── docs/report-2p.md         # 两页技术笔记：语义缓存的收益边界（可直接发给老师）
└── out/                      # 图 18 张 + 指标文件 12 个（CSV / JSON / TXT）
```

**怎么读**：只有 2 分钟就看 [`docs/report-2p.md`](docs/report-2p.md)（语义缓存那条线的完整笔记）；3 分钟看 `REPORT.md` §0 / §5 / §6；要看每段代码在干什么，看 §9 附录。

---

## 环境（全部实测，不是抄的推荐配置）

| 项 | 值 |
|---|---|
| GPU | RTX 4060 Laptop，8188 MiB |
| 系统 | WSL2，内存默认只分到 7 GB |
| 栈 | PyTorch (cu128 wheel) · diffusers · transformers · PEFT · redisvl |

依赖版本踩过的坑（transformers 5.x 的 `apply_chat_template` 返回 dict、diffusers 0.41 的 `dtype`、fp16 下 beta 表污染 `x_t`、`hf_transfer` 经镜像 401 等）集中在 `REPORT.md` §1，复现前先看那一节。

---

## 快速开始

```bash
git clone <this-repo> && cd <repo>
python -m venv .venv && source .venv/bin/activate   # 或自行准备环境

# 1) 权重与数据（体积原因未入库，需自备）
#    models/sd15   ← runwayml/stable-diffusion-v1-5（或 ModelScope 镜像，可用 fetch.py 多线程下载）
#    models/dit    ← facebookresearch/DiT 的 DiT-XL-2-256x256.pt
#    models/qwen05 ← Qwen2.5-0.5B（仅 cache_e2e.py 需要）
#    data/butterflies ← 1000 张带 caption 的图片 + metadata.jsonl

# 2) 跑实验（脚本内的 ROOT 指本仓库根目录，路径无需再改）
python sd_demo.py all
python sd_edit.py
python sd_sampler_ablation.py      # 约 5 分钟（DDPM-1000 单图就占 98.6 s）
python dit_demo.py all
python cache_eval.py
python cache_e2e.py

# 3) 产物：全部写回 out/
```

需要 `--train_data_dir` 的 LoRA 训练用的是 diffusers 官方脚本（未修改），完整命令见 `REPORT.md` §7。

---

## 结论的边界

这份仓库最该被记住的部分，是它**不**能证明什么：

1. **全部是单机、单 seed、小样本**：缓存 45 条查询，LoRA 1000 张图，DiT-S/2 只训 1000 步。
2. **绝对 FID 不可跨实现比较**：同分布对照 3.15 证明管线正确，但本机绝对值系统性高 1.7–2.0×，嫌疑人（TF 版 FID、checkpoint 版本）未能排除。
3. **负结果多数是"尺度不够"，不是"论文错了"**：adaLN-Zero 在 1000 步尺度上测不出差异；从零训 DiT 不可行指的是算力（约 58 小时），不是显存。
4. **语义缓存的结论依赖领域**：评测集刻意放了高密度"形似神不似"陷阱，所以 18% 收益 / 4% 错答不能外推到闲聊类场景。

---

## 第三方代码与许可

`dit_src/` 来自 [facebookresearch/DiT](https://github.com/facebookresearch/DiT)（**CC-BY-NC**，未修改），版权归 Meta Platforms, Inc.；LoRA 训练脚本使用 [diffusers](https://github.com/huggingface/diffusers) 官方示例（Apache-2.0，未随本仓库分发）。本仓库自有代码与文档采用 MIT，详见 [`LICENSE`](LICENSE) 与 [`NOTICE.md`](NOTICE.md)。

## 参考

DDPM (Ho et al., 2020) · DDIM (Song et al., 2021) · LDM / Stable Diffusion (Rombach et al., 2022) · DiT (Peebles & Xie, 2023) · LoRA (Hu et al., 2021)
