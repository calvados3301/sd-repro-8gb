# 第三方代码与数据归属

本仓库是个人复现项目，其中包含的第三方内容及其许可如下。自有代码与文档见 `LICENSE`（MIT）。

## 代码

| 路径 | 来源 | 许可 | 说明 |
|---|---|---|---|
| `dit_src/` | [facebookresearch/DiT](https://github.com/facebookresearch/DiT) | **CC-BY-NC 4.0** | 官方 DiT 实现，**未修改**（原文件版权头保留）。仅用于非商业的研究与复现。 |
| 无（未入库） | [huggingface/diffusers `examples/text_to_image/train_text_to_image_lora.py`](https://github.com/huggingface/diffusers) | Apache-2.0 | 实验 ⑥ 的 LoRA 训练脚本，未做任何修改，因此未随仓库分发；命令见 `REPORT.md` §7。 |

## 模型权重（未随仓库分发）

| 模型 | 来源 | 许可 |
|---|---|---|
| Stable Diffusion 1.5 | runwayml / ModelScope 镜像 | CreativeML OpenRAIL-M |
| DiT-XL/2 (256×256) | facebookresearch/DiT | CC-BY-NC 4.0 |
| Qwen2.5-0.5B | Qwen 官方 | Apache-2.0 |
| bge-small / base（语义缓存 embedding） | BAAI | MIT |

## 数据

- `data/butterflies`：Smithsonian 蝴蝶图集 1000 张，未随仓库分发（体积原因）。
- CIFAR-10：用于 `REPOS_REVIEW.md` 中的官方 DDIM 复现，从官方站点下载，未随仓库分发。

## 生成样本

`out/*.png` 中的图像由上述模型生成，其使用同时受对应模型许可约束。

## 引用

若这些实验对你有用，请优先引用其中的原始论文：

```bibtex
@article{ho2020ddpm,  title={Denoising Diffusion Probabilistic Models}, author={Ho, Jonathan and Jain, Ajay and Abbeel, Pieter}, year={2020}}
@article{song2021ddim, title={Denoising Diffusion Implicit Models}, author={Song, Jiaming and Meng, Chenlin and Ermon, Stefano}, year={2021}}
@article{rombach2022ldm, title={High-Resolution Image Synthesis with Latent Diffusion Models}, author={Rombach, Robin and Blattmann, Andreas and Lorenz, Dominik and Esser, Patrick and Ommer, Bj{\"o}rn}, year={2022}}
@article{peebles2023dit, title={Scalable Diffusion Models with Transformers}, author={Peebles, William and Xie, Saining}, year={2023}}
@article{hu2021lora, title={LoRA: Low-Rank Adaptation of Large Language Models}, author={Hu, Edward J. and others}, year={2021}}
```
