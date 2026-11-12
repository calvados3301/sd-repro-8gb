# 扩散模型 & 语义缓存：从论文到实机

> 环境：WSL2 / RTX 4060 Laptop **8GB** / 主机 16GB / torch 2.14.1+cu130 / diffusers 0.41.0 / transformers 5.20.1 / redisvl 0.28.0
> 全部结果在本机跑出，代码与图见本仓库，指标在 `out/*.txt|csv|json`。

**怎么读这份报告**

| 你想知道的 | 看哪 |
|---|---|
| 结论是什么 | §0 一页摘要（15 行） |
| 机器跑得动吗、下载多慢 | §1 |
| 每个实验的数字与图 | §2–§4 |
| 论文结论对得上吗 | §5 对照表（✅/⚠️/❌） |
| 哪里失败了 | §6 负结果汇总 |
| **代码怎么写的、每段在干什么、结论边界在哪** | **§9 附录：实验详解** |
| 想自己复现 | §7 命令 |

---

## 0. 一页摘要

| # | 实验 | 关键数字 | 结论 |
|---|---|---|---|
| 1 | SD1.5 采样器对比 | DDIM 3.30s / Euler 2.62s / DPM++ 2.53s @25步 | 同 seed 构图一致，只差细节 —— "换 sampler = 换 ODE 求解器" |
| 1b | **随机基线 DDPM / η=1.0** | DDPM-1000 **98.5s/图**（34×），两次差 **100% 像素**；DDIM η=0 两次差 **0** | DDIM 的确定性是**它自己的性质**，不是扩散采样的共性 |
| 2 | CFG 扫描 | 3 / 7 / 12 | 3 灰暗细节丢失，7 平衡，12 过饱和 —— 论文选 w=7.5 的理由 |
| 3 | VAE 潜空间 | 512²×3 → **4×64²**，**48×**，PSNR **30.73dB** | LDM 的核心赌注成立：丢的只是人眼不敏感的高频 |
| 4 | img2img strength | 0.2 / 0.5 / 0.8 | strength = DDIM 起噪步数，0.8 已接近重画 |
| 5 | 中文 prompt | 同图同强度，中文跑飞成建筑 | SD1.5 的 CLIP 只认英文，被直接验证 |
| 6 | SD1.5 LoRA | 800 步 / **7分47秒** / **2.8GB** 显存 / **3.2MB** 产物 | 训 0.06% 参数改掉整个成像风格 |
| 7 | DiT-XL/2 推理 | 4 图 @250步 = **23.4s**，**2.25GB** | 8GB 完全吃得下 DiT-XL |
| 8 | DiT CFG | 1.5 / 4.0 / 8.0 | 1.5 类别崩溃、8.0 过饱和 —— 论文 w=4.0 |
| 9 | DiT-S/2 从零训 | 1000 步 / 1.9 it/s / 6.8GB → **纯噪声** | 论文要 40 万步 = 本机 58 小时，**不可行** |
| 10 | adaLN-Zero 消融 | 50 步 0.1399 vs 0.1454，之后重合 | 1000 步尺度上**测不出**论文报告的加速 |
| 11 | DiT-XL LoRA 微调 | 2000 步 / **5.8 it/s** / **1.9GB** | 学到数据集的背景色彩，**但覆盖不了类别 token** |
| 12 | 语义缓存阈值扫描 | POS 中位 0.250 / NEG 0.265 | 两分布重叠 → 骗高命中率必骗来误命中 |
| 13 | 语义缓存端到端 | 省 18% token，引入 **4% 错误答案** | 陷阱密度高时**不划算** |
| 14 | 0.5B 复核模型 | 8/8 全判"是"，陷阱 **0%** 准确 | 复核必须 ≥7B 或专用 NLI |
| 15 | 真 Redis | apt / 解包 / packages.redis.io 三条路全不通 | 必须 Docker redis-stack 或 Redis Cloud |

**一句话**：8GB 显卡对**推理 / LoRA / 小模型微调**完全够（2–3GB 量级），真正的瓶颈是**网络**（4GB 模型 26 分钟）和**从零训练的算力**（DiT 要 58 小时），不是显存。

---

## 1. 环境与资源实测

| 项 | 实测值 |
|---|---|
| 显存 | 8188 MiB 标称 / torch 报 8.6GB |
| WSL2 内存 | 默认只分到 **7GB**（主机 16GB 的一半），没写 `.wslconfig` |
| 磁盘 | Linux 侧 952GB 可用 |
| torch 源 | `mirrors.aliyun.com/pytorch-wheels/cu128` **1.65MB/s**，装 torch+torchvision **17 分钟**（直连 pytorch.org 超时） |
| ModelScope 8 线程 | **2.78MB/s**，SD1.5 fp32 4.0GB / **26 分钟** |
| hf-mirror 8 线程 | **1.55MB/s**，DiT-XL 3.2GB / **40.5 分钟** |
| cs.toronto.edu（torchvision 默认源） | **7KB/s**，CIFAR-10 无法下载 → 改用本地数据集 |
| raw.githubusercontent / jsDelivr | 18KB/s / 2KB-s（小文件可用，大仓库拉不动） |

**踩坑清单**（复用这套环境时必看）

| 组件 | 变化 |
|---|---|
| transformers 5.x | `apply_chat_template(return_tensors="pt")` 返回 **dict**，不是 tensor |
| accelerate | `--report_to=none` 已废，须装 tensorboard 并传 `tensorboard` |
| diffusers 0.41 | `torch_dtype` 弃用改 `dtype`；DiT 输出 **8 通道**（eps+方差），只用前 4 |
| redisvl 0.28 | 导入路径改为 `redisvl.extensions.cache.llm` |
| fp16 训练 | fp32 的 beta 表会把 `x_t` 污染成 fp32，然后在 conv 报 dtype 错 |
| hf_transfer | 经 hf-mirror 会 401（CDN 需鉴权），只能多线程 Range 下载 |
| scheduler 构造 | **不能在循环里层层 `from_config`**：SD1.5 的 PNDM config 带 `steps_offset=1`，被 `DDPMScheduler` 继承后 timesteps 变成 1..1000，直接 IndexError。DDPM 必须显式按训练调度重建 |

---

## 2. LDM / Stable Diffusion

### 2.1 采样器（图 `out/01_samplers.png`）

同一 prompt、同 seed、25 步，只换 scheduler：

| sampler | 耗时 | 现象 |
|---|---|---|
| DDIM | 3.30s | 构图最"稳"，即 DDIM 论文那个确定性采样 |
| Euler | 2.62s | 细节更锐，边缘微噪 |
| DPM++ | 2.53s | 25 步下质量最好、最快 |

**构图完全一致**——因为种子锁定了初始噪声，差异只来自 ODE 离散化。这就是"同一 ε_θ，换 solver"的物理意义。

![采样器对比](out/01_samplers.png)

> 对照 DDIM 论文 §4：DDIM 的卖点是**少步数 + 确定性**。这里 25 步 3 个采样器都能出可用图，侧面印证了"不必 1000 步"。

#### ①b 缺失的随机基线：DDPM 与 DDIM η=1.0（`out/01b_ddpm_vs_ddim.png`）

上面三个采样器**全是确定性求解器**，所以"同 seed 一致"证明力很弱——那本来就该一致。真正需要验证的是：**DDIM 的确定性是它区别于 DDPM 的性质，而不是所有扩散采样的共性。**

做法：**固定初始 latent**，两次运行只换"每步方差噪声"的随机流。

| 配置 | 步数 | 单图耗时 | 两次运行 max\|Δ\| | 变化像素 |
|---|---|---|---|---|
| DDIM **η=0** | 25 | 2.9s | **0** | 0.0% |
| DDIM **η=1.0** | 25 | 2.6s | 255 | 100.0% |
| Euler | 25 | 2.6s | 0 | 0.0% |
| DPM++ | 25 | 2.6s | 0 | 0.0% |
| DDPM | 50 | 5.1s | 255 | 100.0% |
| DDPM | **1000** | **98.5s** | 255 | 99.7% |

三个结论：
1. **确定性只属于 η=0 的 DDIM 和两个确定性 solver**，DDPM 与 η=1.0 两次结果 100% 像素不同。
2. **η 是"确定性→随机性"的连续旋钮**：同一个 scheduler，η 从 0 到 1 就从可复现变成不可复现，不用换模型。
3. **DDPM-1000 要 98.5 秒，DDIM-25 只要 2.9 秒 —— 34× 加速。** 这才是 DDIM 论文表 1 的实质，而第 ① 组实验（都是 25 步）完全看不到这一点。

![确定性检验：每行一个配置，左右两次运行。DDIM η=0 / Euler / DPM++ 左右完全一致；η=1.0 与 DDPM 左右完全不同](out/01b_ddpm_vs_ddim.png)

> **方法论记录（两个错都值得记）**
> 1. **原实验设计缺口**：只对比了三个确定性 solver，等于默认"步数固定"，而 DDIM 论文反驳的恰恰是这一点。
> 2. **第一次补做也错了**：我用同一个 seed 重建 generator 跑两次，结果**连 DDPM 都是 diff=0**——因为 generator 同时决定了初始 latent 和每步方差噪声，seed 把两者一起锁死了。正确做法是**固定初始 latent、只放开步噪声**（或两次不同 seed 但复用同一初始 latent）。测"确定性"时没想清楚随机性的来源，就会得出"DDPM 也是确定性的"这种荒谬结论。

### 2.2 CFG（图 `out/02_cfg.png`）

| cfg | 现象 |
|---|---|
| 3 | 整张图发灰、细节糊 —— 欠引导 |
| 7 | 正常 |
| 12 | 对比度/饱和度飙升，开始"烧"色 |

对照 LDM 论文：正文用 **w=7.5**，附录扫描 3–15。曲线形状与这里一致。

![CFG 对比](out/02_cfg.png)

### 2.3 VAE 潜空间（图 `out/03_vae_roundtrip.png`、`out/03_latent_4x64x64.png`）

```
512×512×3  →  4×64×64        压缩 48×
重建 PSNR 30.73 dB           肉眼几乎无差别
latent 每通道 mean/std: (-0.05,0.662) (-0.12,0.713) (-0.146,0.618) (0.185,0.596)
```

**4 个通道全都携带信息（std≈0.6），没有死通道**——这正是 LDM 敢在 48 倍压缩下做扩散的前提：丢弃的主要是人眼不敏感的高频。

![VAE 往返](out/03_vae_roundtrip.png)

![latent 4x64x64](out/03_latent_4x64x64.png)

对照 LDM 论文 §4.1「Perceptual Compression vs Semantic Compression」：f=8 压缩率下重建质量与像素空间相当，算力降一个量级。

### 2.4 img2img strength = DDIM 的另一面（图 `out/04_strength.png`）

| strength | 效果 |
|---|---|
| 0 | 原图 |
| 0.2 | 只换风格，构图锁死 |
| 0.5 | 换场景，布局仍可辨 |
| 0.8 | 接近完全重画 |

**strength × T 就是"从第几步开始反噪"**，和 DDIM 的 `{τ_i}` 子序列是同一件事，只是方向反过来。

![strength 扫描](out/04_strength.png)

### 2.5 中文 prompt 失效（图 `out/05_zh_vs_en.png`）

同一张图、同 strength=0.9：
- 英文 "a photo of an astronaut riding a horse on the moon" → 正常
- 中文 "一只在月球上骑马的宇航员" → **完全跑飞，生成了中式建筑**

SD1.5 的 CLIP 文本编码器把中文 token 当噪声。要中文须换 SDXL/SD3 或多语言 text encoder——这也是国内做文生图必须换底座的原因。

![中文 vs 英文 prompt](out/05_zh_vs_en.png)

### 2.6 LoRA 微调（图 `out/06_lora_compare.png`）

| 项 | 数字 |
|---|---|
| 数据 | Smithsonian 蝴蝶 1000 张（caption 自动拼接） |
| 训练 | 800 步 / **7 分 47 秒** / 1.71 it/s |
| 显存 | **2.8GB / 8GB**（grad ckpt + bs1 + 梯度累积 2） |
| 产物 | `pytorch_lora_weights.safetensors` **3.2MB** |
| 效果 | base 有重叠双腹、模糊腿；LoRA@1.0 修掉，且明显向"标本微距 + 居中展翅"靠拢 |

**LoRA 论文的假说在 LDM 上成立**：3.2MB / 5GB 参数 = 只训 0.06%，改掉整个成像风格，且原模型能力不丢。

![LoRA 前后对比：列 1 base / 列 2 scale0.6 / 列 3 scale1.0](out/06_lora_compare.png)

---

## 3. DiT

### 3.1 推理 + 类别条件（图 `out/08_dit_classes.png`）

```
4 类（金毛/水獭/熊猫/灯塔）× 250 步 = 23.4s，峰值显存 2.25GB
```

类别全部正确。**8GB 完全吃得下 DiT-XL/2 推理**——之前"必须租云卡"的顾虑只为省 40 分钟下载。

![DiT 四类别](out/08_dit_classes.png)

### 3.2 步数（图 `out/09_dit_steps50.png`）与 CFG（图 `out/10_dit_cfg1.5.png` / `out/10_dit_cfg8.0.png`）

| 设置 | 耗时 | 现象 |
|---|---|---|
| 50 步 | 5.0s | 质量明显下降 |
| 250 步 | 23.4s | 正常 |
| cfg=1.5 | 23.2s | **类别崩溃**："金毛"变成"婴儿+狗"混合体 |
| cfg=4.0 | 23.4s | 自然照片感 |
| cfg=8.0 | 22.7s | 过饱和、插画化（灯塔变成红白条纹） |

对照 DiT 论文 §4：采样用 **w=4.0**。cfg 过低类别约束失效、过高色彩失真，两端都能在本机 30 秒内复现。

![cfg=1.5 类别崩溃](out/10_dit_cfg1.5.png)

![cfg=8.0 过饱和](out/10_dit_cfg8.0.png)

![50 步](out/09_dit_steps50.png)

### 3.3 从零训练 DiT-S/2（负结果，图 `out/11_dit_s2_zero.png`、`out/16_dit_loss.png`）

用**官方 `models.py` + `diffusion/` 代码**，本地 1000 张图降 32px，无条件，bs64：

```
1.9 it/s，显存 6.8GB，1000 步 = 8.9 分钟
输出：纯噪声
```

论文 DiT-S/2 在 CIFAR-10 上训 40 万步 → 本机需 **58 小时**。**8GB 上从零训 DiT 不可行**，这不是显存问题而是算力问题。

![从零训 1000 步的结果：纯噪声](out/11_dit_s2_zero.png)

### 3.4 adaLN-Zero 消融（图 `out/16_dit_loss.png`）

把 `adaLN_modulation[-1]` 的零初始化改回普通随机初始化（`models.py:209-214` 那 6 行），其余完全不变：

| step | adaLN-Zero | adaLN-random |
|---|---|---|
| 1 | 0.9996 | 0.9996 |
| 50 | 0.1399 | 0.1454 |
| 150 | 0.0636 | 0.0629 |
| 350 | 0.0525 | 0.0481 |

**两条曲线重合**。论文 §3.2 说 adaLN-Zero 让训练更稳更快——在 1000 步、1000 张图的尺度上**测不出差异**。这不是否证论文，而是说明该消融需要论文量级的训练步数才有信噪比。**这是本次实验最该记住的方法论教训**：能复现图表 ≠ 能复现结论，尺度不够时消融是噪声。

![adaLN-Zero 消融 loss 曲线](out/16_dit_loss.png)

### 3.5 DiT-XL/2 LoRA 微调（负结果，图 `out/13_dit_finetune_compare.png`）

论文没有 finetune 脚本，这里自己写：冻结 750M 主权重，只在 `qkv/proj/fc1/fc2` 挂 LoRA。

| 配置 | 结果 |
|---|---|
| rank16 / 400步 / 固定 class=207 | 5.8 it/s、1.9GB、1 分钟；**几乎无变化** |
| rank32 / 2000步 / 随机类别 / lr 2e-4 | 6 分钟；**学到数据集的背景花丛与色彩统计，但生成物仍是金毛** |

原因很清楚：采样时 class token 207（golden retriever）的语义强于 LoRA 的修正量。要真换成蝴蝶，得
1. 全量微调（8GB 放不下 optimizer states），或
2. **去掉类别条件、改成文本条件** —— 那就是 DiT → PixArt 那条演进路线。

**副产品**：DiT 微调的算力成本极低（1.9GB / 5.8 it/s），latent 预编码后 1000 张只占 8.2MB，说明"冻结主干的适配"在 8GB 上完全可行。

![DiT 微调对比：上 base / 下 LoRA（仍是狗，但背景与色彩已被数据集带偏）](out/13_dit_finetune_compare.png)

---

## 4. 语义缓存

### 4.1 阈值扫描（图 `out/15_cache_curve.png`，数据 `out/07_cache_sweep.csv`，τ 扫 0.02–0.50）

测试集：15 条缓存客服问题 + 30 条改写（该命中）+ 15 条"形似神不似"陷阱（不该命中）+ 3 条 OOD。

| 阈值 | 改写命中率 | 陷阱误命中 | OOD 误命中 |
|---|---|---|---|
| 0.14 | 17% | 13% | 0% |
| 0.24 | 47% | 40% | 0% |
| 0.30 | 80% | 73% | 0% |
| 0.40 | 93% | 93% | 0% |

```
距离中位数：POS 0.250 / NEG 0.265 / OOD 0.621
精确匹配基线：改写命中 0%
单次查询延迟：20ms（含 embedding）  vs  LLM 1200ms → 60×
```

**POS 与 NEG 的分布几乎完全重叠。** 加 bge 官方的 query instruction 前缀也没用（0.348 vs 0.342，误命≤10% 时命中率 13%）。

结论：**在"形近意不同"密集的领域，调阈值不可能同时拿到高命中率和低误命中率。** 误命中 ≤10% 时命中率为 0%。

![两条曲线重叠](out/15_cache_curve.png)

### 4.2 端到端（本地 Qwen2.5-0.5B，45 条查询）

| 策略 | 改写命中 | 陷阱误命中 | 答案正确率 | 平均延迟 | 生成 token |
|---|---|---|---|---|---|
| 无缓存 | 0% | 0% | 100% | 917ms | 586 |
| 精确匹配 | 0% | 0% | 100% | 908ms | 586 |
| 语义缓存 T=0.15 | 20% | 13% | 96% | 748ms | 479 |
| 语义缓存+小模型复核 | 20% | 13% | 96% | 787ms | 495 |

- 精确匹配在自然语言上命中 **0%** —— 语义缓存的全部价值确实在这儿
- 但 T=0.15 只省 **18% token**，换来 **4% 错误答案**
- **0.5B 复核模型完全无效**：8 次判定全说"是"，对 2 个陷阱 0% 准确率

正确配方：**强 embedding（bge-base/large、m3e 或领域微调）+ 按 intent 分区做 filter 隔离 + ≥7B 或专用 NLI 模型复核**，三者缺一都会漏。

### 4.3 真 Redis：三条路都不通

| 尝试 | 结果 |
|---|---|
| apt `redis-server` 8.0.5 | 能启动，**`FT._LIST` 未知命令**（Ubuntu 构建未编译查询引擎） |
| 解包 deb 在 userland 直接跑（绕过 sudo，补 `liblzf.so.1`） | 能跑，同样无向量检索 |
| `packages.redis.io` | 只有核心 redis 7.2/7.4，**无 redis-stack 包** |
| apt `redis-redisearch` | 只有 **1.2.2（2021）**，redisvl 要求 ≥2.6 |

可用路径只有 **Docker `redis/redis-stack-server`** 或 **Redis Cloud 免费版**。代码已就绪，一个环境变量切换：

```bash
REDIS_URL=redis://<host>:6379 python cache_eval.py    # 自动走 redisvl SemanticCache
```

---

## 5. 论文结论 ↔ 实测对照

| 论文结论 | 出处 | 本机实测 | 是否支持 |
|---|---|---|---|
| 少步数即可采样，不必 1000 步 | DDIM §4 | 25 步三采样器均可用，2.5–3.3s | ✅ |
| 确定性采样使同 seed 结果可复现 | DDIM §4.1 | 三 sampler 构图一致，细节分叉 | ✅ |
| f=8 潜空间重建几乎无损 | LDM §4.1 | 48× 压缩，PSNR 30.73dB | ✅ |
| CFG 有最优区间，过大烧色 | LDM App. | 3 欠/7 中/12 过饱和 | ✅ |
| 引导尺度换到 DiT 仍是 w≈4 | DiT §4 | 1.5 崩溃 / 8.0 过饱和 / 4.0 正常 | ✅ |
| adaLN-Zero 加速收敛 | DiT §3.2 | 1000 步测不出差异（尺度不够） | ⚠️ 不可判 |
| 少量参数适配即可改风格 | LoRA | SD1.5: 3.2MB 改掉风格 | ✅ |
| 同法适配可改类别条件 | —（推演） | DiT: 覆盖不了 class token | ❌ |
| 语义缓存可大幅省成本 | Andrew Ng 课 | 陷阱密集时只省 18% 且引入错误 | ⚠️ 依赖领域 |
| 阈值是主要旋钮 | 常见教程 | 两分布重叠，阈值不是杠杆 | ❌ |

---

## 6. 负结果汇总（比正结果更有信息量）

1. **从零训 DiT 在 8GB 上不可行**：1000 步 → 纯噪声；论文量级需 58 小时。要复现 FID 曲线必须租卡。
2. **adaLN-Zero 的收益在 1000 步尺度上不可测**：两条 loss 曲线重合。能复现"图"不等于能复现"结论"。
3. **LoRA 覆盖不了类别条件**：DiT-XL 上 rank32/2000 步只学到背景统计，生成物仍是狗。要么全量微调，要么去掉类别条件。
4. **语义缓存阈值调参是伪杠杆**：POS/NEG 距离分布重叠（0.250 vs 0.265），误命中 ≤10% 时命中率 0%。
5. **0.5B 复核模型无效**：8/8 判"是"，陷阱 0% 准确率。
6. **Ubuntu 的 redis 8 不带查询引擎**：三条免 Docker 路径全不通。
7. **原采样器实验缺少随机基线**（已补，见 §2.1 ①b）：只测三个确定性 solver，无法证明"确定性是 DDIM 的特性"。补做时第一次检验设计也错了——seed 同时锁定初始 latent 和步噪声，导致连 DDPM 都显示 diff=0；改为固定 latent 后才看到真实差异。
8. **scheduler 层层继承 config 会出错**：SD1.5 的 `steps_offset=1` 被 `DDPMScheduler` 继承后 timesteps 越界。教训：涉及多个 scheduler 对比时，每个都要从**原始 config** 重建，不能链式取上一个的 config。

---

## 7. 复现命令

```bash
cd ~/projects/sd && source .venv/bin/activate

python sd_demo.py all        # 采样器 / CFG / VAE 潜空间
python sd_edit.py            # img2img strength + 中英文对比
python sd_lora_eval.py       # LoRA 前后对比（需先跑训练，见下）
python dit_demo.py all       # DiT-XL 推理 + 步数/CFG 消融
python dit_train.py --init zero --steps 1000      # adaLN-Zero
python dit_train.py --init random --steps 1000    # 消融对照组
python dit_finetune.py --steps 2000 --rank 32 --lr 2e-4 --random-class
python cache_eval.py         # 阈值扫描（REDIS_URL 存在则走真 Redis）
python cache_e2e.py          # 真 LLM 端到端 4 策略对比

# LoRA 训练（SD1.5）
accelerate launch --mixed_precision=fp16 train_text_to_image_lora.py \
  --pretrained_model_name_or_path=models/sd15 --train_data_dir=data/butterflies \
  --caption_column=text --resolution=512 --center_crop --random_flip \
  --train_batch_size=1 --gradient_accumulation_steps=2 --gradient_checkpointing \
  --max_train_steps=800 --learning_rate=1e-4 --lr_scheduler=cosine --lr_warmup_steps=80 \
  --mixed_precision=fp16 --output_dir=lora-butterfly --report_to=tensorboard
```

## 8. 未做 / 下一步

| 项 | 说明 |
|---|---|
| DDPM CIFAR 步数扫描 | 原计划用 `google/ddpm-cifar10-32` 跑 1000/100/50/20/10 步对比，后改为直接上 SD1.5，**未执行** |
| 从零训 DiT 到可用质量 | 需 ≥80 GPU·小时，建议 AutoDL 4090（¥1.6/h）跑 DiT-S/2 40 万步 |
| DiT 换成文本条件 | 即 PixArt 路线，是"让 LoRA 真的生效"的正确解法 |
| 真 Redis 实例 | Docker redis-stack 或 Redis Cloud，代码已就绪 |
| 语义缓存正确解法 | 强 embedding + intent 分区 + 大模型复核，需要 A/B 实验验证 |
| ControlNet / inpaint | 换 pipeline 类 + 下几百 MB 小模型，本机可跑 |

---

## 9. 附录：实验详解（逐实验）

> 本附录回答四个问题：**每个实验为什么做、代码在哪、每段代码在干什么、结论的边界在哪**。
> 图已嵌入第 2–4 节，此处仅用反引号引用文件名，避免重复。

### 9.0 代码地图

| 文件 | 包含实验 | 产出图 | 核心作用 |
|---|---|---|---|
| `sd_demo.py` | ①采样器 ②CFG ③VAE潜空间 | `01` `02` `03` | 把 LDM 三个关键设计单独隔离验证 |
| `sd_sampler_ablation.py` | ①b 随机基线（DDPM / η=1.0） | `01b` | 确定性 vs 随机性的逐像素检验 |
| `sd_edit.py` | ④strength ⑤中英prompt | `04` `05` | img2img = DDIM 的反向；CLIP 语言边界 |
| `train_text_to_image_lora.py` | ⑥LoRA 训练 | — | diffusers 官方脚本，一行未改 |
| `sd_lora_eval.py` | ⑦LoRA 效果对比 | `06` | base vs LoRA@0.6/@1.0 |
| `dit_demo.py` | ⑧类别 ⑨步数 ⑩CFG | `08` `09` `10` | DiT 推理 + 两个超参消融 |
| `dit_train.py` | ⑪从零训 DiT-S/2 ⑫adaLN-Zero 消融 | `11` `16` | 官方 DiT 代码跑通；负结果 |
| `dit_finetune.py` | ⑬DiT-XL LoRA 微调 | `12` `13` | 论文没给的 finetune 脚本；负结果 |
| `cache_eval.py` | ⑭阈值扫描 | `07` `15` | 语义缓存的本质上限 |
| `cache_e2e.py` | ⑮端到端 4 策略 | `cache_e2e.json` | 真 LLM、真延迟、真错误答案 |
| `dit_src/` | 官方 `models.py` + `diffusion/` | — | 论文原始代码，未改 |

---

### 9.1 `sd_demo.py`

#### 实验 ① 采样器对比（`exp_samplers`）

**目的**：证明"同一份 UNet 权重，只换 ODE 求解器"。这是 DDIM 论文的核心论点——DDIM 不是新模型，是同一个 ε_θ 的另一条采样轨迹。

**代码结构**（三个函数分工）

```python
PROMPT = "a photo of an astronaut riding a horse on the moon, highly detailed"
NEG    = "blurry, low quality, watermark"
SEED   = 42

def load():          # 只负责加载：fp32 权重加载时直接转 fp16
def gen(...):        # 唯一出口：prompt/负向词/cfg/步数/seed 全从参数进来
def exp_samplers():  # 用 scheduler 的**配置**重建三个 scheduler，共用同一个 unet
```

关键一行：

```python
pipe.scheduler = cls.from_config(pipe.scheduler.config)
```

`from_config` 意味着 **beta 表参数完全相同**（同一套 noise schedule），只有采样公式变了，unet 一个参数没动。三个模型在数学上是「同一概率流 ODE 的三把不同尺子」。

`gen()` 里每次都 `torch.Generator("cuda").manual_seed(SEED)` 重建 generator —— 这是"构图一致"的前提：初始 latent 是同一个张量。

**参数**：512×512 / 25 步 / cfg=7 / seed=42

**结果**：DDIM 3.30s · Euler 2.62s · DPM++ 2.53s

**结论**：三张图构图、姿态、月面沙丘位置完全一致，只有质感与边缘不同。

**边界**：不能说明 DPM++ 更好。25 步是人為设定的点；10 步时 DPM++ 优势更大，250 步时三者趋同。要下结论必须扫步数曲线（未做）。

**①b 补做的随机基线（`sd_sampler_ablation.py`）**

原实验的真实缺口：三个采样器全是确定性 solver，所以"同 seed 一致"是必然的，无法证明"确定性是 DDIM 的性质"。补做时加入 DDPM（原始 1000 步）与 DDIM η=1.0。

代码要点——**固定初始 latent，只放开步噪声**：

```python
def fixed_latent():                      # 初始噪声固定
    g = torch.Generator("cuda").manual_seed(SEED)
    return torch.randn((1,4,64,64), generator=g, dtype=torch.float16)

for k in (1, 2):                         # 两次不同的噪声流
    g = torch.Generator("cuda").manual_seed(SEED + 1000*k)
    img = pipe(..., latents=latent.clone(), generator=g).images[0]
```

`latents=` 参数是这里的关键：pipeline 默认自己用 generator 造初始噪声，那样 seed 会同时锁定初始噪声与步噪声，**连 DDPM 都会显示 diff=0**（我第一次就是这样错的）。

还有一个隐藏坑：不能在循环里 `DDPMScheduler.from_config(pipe.scheduler.config)`——SD1.5 的 PNDM config 带 `steps_offset=1`，继承后 timesteps 变成 1..1000，`alphas_cumprod[1000]` 直接越界。DDPM 必须显式按训练调度重建：

```python
DDPMScheduler(num_train_timesteps=1000, beta_start=0.00085, beta_end=0.012,
              beta_schedule="scaled_linear", variance_type="fixed_small",
              clip_sample=False, prediction_type="epsilon", steps_offset=0)
```

**结果**：η=0 / Euler / DPM++ 两次 max|Δ|=**0**；η=1.0 / DDPM-50 / DDPM-1000 两次 **100% 像素不同**。耗时 2.9s vs **98.5s（34×）**。

**结论**：DDIM 的确定性来自 η=0（σ=0），是可开关的旋钮；DDPM 的 1000 步代价在这里第一次被量化。

**边界**：DDPM-50 是 diffusers 的 stride 抽稀，相邻步假设被破坏，只能当"不自洽的参照"，不能当"DDPM 在 50 步的质量"。

---

#### 实验 ② CFG 扫描（`exp_cfg`）

**目的**：验证无分类器引导的双刃剑。LDM 正文用 w=7.5，要亲眼看见两端坏在哪。

**代码**：复用 `gen()`，且**先把 scheduler 固定回 DDIM**

```python
pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
for cfg in [3.0, 7.0, 12.0]:
    img, dt = gen(pipe, cfg=cfg, steps=25)
```

固定 scheduler 是必须的——否则变量不止一个，差异无法归因。

CFG 公式（在 `gen` 内部由 pipeline 实现）：

```
ε̂ = ε_θ(x, ∅) + w · (ε_θ(x, c) − ε_θ(x, ∅))
```

- w=3：条件项被压缩 → 发灰、细节不足（欠引导）
- w=12：条件项被放大 → 过饱和、塑料感（过引导）

**结果**：cfg=3 整图蒙灰、马腿与宇航服细节糊；cfg=7 正常；cfg=12 沙丘橙红、天空对比极强。

**结论**：与 LDM 附录一致，w≈7.5 是**画质与文本贴合度的折中**，不是越大越听话。

**边界**：CFG 上限受文本编码器限制。SD1.5 的 CLIP 只有 77 token，w 太高会放大 CLIP 自身偏差。

---

#### 实验 ③ VAE 潜空间（`exp_vae`）

**目的**：量化 LDM 的地基假设——512×512×3 压到 4×64×64 丢了多少信息。

**代码**：不走 pipeline，直接用 VAE

```python
lat = vae.encode(x).latent_dist.sample() * vae.config.scaling_factor
rec = vae.decode(lat / vae.config.scaling_factor).sample
mse  = F.mse_loss(rec.clamp(-1,1), x)
psnr = 10 * log10(4.0 / mse)      # 动态范围 2.0 的平方 = 4.0
```

三处细节：
1. **`.latent_dist.sample()` 而非 `.mode()`** —— VAE 输出是分布，采样更接近训练行为
2. **乘/除 `scaling_factor`（0.18215）** —— VAE 输出方差极小，不缩放会让扩散过程的 log-SNR 完全错位（LDM 论文 App. G）
3. **MSE 用 `clamp(-1,1)` 后算** —— 避免越界像素污染指标

**结果**：`(1,3,512,512) → (1,4,64,64)`，压缩 **48×**，MSE 0.003380，**PSNR 30.73dB**，4 通道 std 0.662/0.713/0.618/0.596

**结论**：48 倍压缩后 PSNR 仍 >30dB（肉眼难辨），且**4 通道全部活跃、无死通道**——这是 LDM 能工作的必要条件。

**边界**：PSNR 对纹理压缩不敏感，真正该看 FID/LPIPS（未跑）。`03_latent_4x64x64.png` 只是前 3 通道 min-max 归一化的**可视化**，颜色无语义，不能推断「哪个通道是边缘」。

---

### 9.2 `sd_edit.py`

#### 实验 ④ strength 扫描

**目的**：把 img2img 的 `strength` 和 DDIM 的 τ 子序列对上。

**代码**

```python
pipe = StableDiffusionImg2ImgPipeline.from_pretrained(...)   # 换成 Img2Img 管道
init = Image.open(SRC).resize((512,512))                     # 输入是上一步的宇航员图
img = pipe(prompt=PROMPT, image=init, strength=s,
           guidance_scale=7.5, num_inference_steps=30, generator=g).images[0]
```

pipeline 的差别就在这一步：先把输入图编码成 latent、按 strength 加噪到第 t 步、再从 t 步去噪。等价于 `t_start = int(strength × num_inference_steps)`，只用 `t_start → 0` 这一段。

**结果**

| strength | 保留了什么 |
|---|---|
| 0 | 原图 |
| 0.2 | 只换风格，构图/姿态/沙丘锁死 |
| 0.5 | 换赛博朋克夜景，"有人骑马"的轮廓还在 |
| 0.8 | 几乎重画，只剩语义级关联（人+街道） |

**结论**：strength 是**信息保留比例的旋钮**，线性对应留给模型改写的噪声步数。

**边界**：strength 与 prompt 强度耦合。想"保留构图但大幅换风格"，正确做法是低 strength + 高 cfg，不是中 strength。

---

#### 实验 ⑤ 中文 prompt

**目的**：确认 SD1.5 文本编码器的语言边界。

**代码**：同图、同 strength=0.9、同 seed=7，只换文本

```python
zh = "一只在月球上骑马的宇航员，高清细节"
en = "a photo of an astronaut riding a horse on the moon, highly detailed"
```

**结果**：英文正常；中文**生成了一个中式建筑**，完全脱离输入图。

**机理**：CLIP ViT-L/14 的 BPE 词表以英文为主，中文被切成大量字节级 token，embedding 落在训练分布之外，文本条件≈噪声，CFG 项被无效文本主导。

**结论**：中文场景必须换底座（SDXL/SD3 多语言 text encoder 或中文 CLIP），**不能靠翻译 prompt 蒙混**——即使用户翻译对了，真实中文 query 分布仍不匹配。

---

### 9.3 LoRA（`train_text_to_image_lora.py` + `sd_lora_eval.py`）

#### 实验 ⑥ LoRA 训练

**代码来源**：diffusers 官方 `examples/text_to_image/train_text_to_image_lora.py`，**一行未改**，只调命令行。

**关键参数（每个都为 8GB 而选）**

| 参数 | 值 | 为什么 |
|---|---|---|
| `--resolution` | 512 | 再大显存吃不住 |
| `--train_batch_size` | 1 | 8GB 的现实 |
| `--gradient_accumulation_steps` | 2 | 用累积换等效 bs=2 |
| `--gradient_checkpointing` | on | 用算力换显存，约省 1.5GB |
| `--mixed_precision` | fp16 | 权重/激活减半 |
| `--max_train_steps` | 800 | 千步内可见风格迁移 |
| `--learning_rate` | 1e-4 | LoRA 标准区间，配 cosine + warmup 80 |

**脚本内部做的四件事**（懂这四点就懂 LoRA）：
1. 加载 SD1.5，**冻结 unet/vae/text_encoder 全部参数**
2. 用 peft 在 cross-attention 的 `to_q/to_k/to_v/to_out.0` 插低秩矩阵（A: 768×r, B: r×768）
3. 只更新这些 A/B（可训练参数 ~0.06%）
4. 保存时**只存 LoRA 权重**（3.2MB），不存基座

**数据侧**（我另写的转换）：Smithsonian 蝴蝶 1000 张 → 方形裁切 512 → caption 由元数据拼成 `a photo of a {name} butterfly, {scientific_name}` → 写成 `metadata.jsonl`（`file_name` + `text` 两列，这是 `--train_data_dir` 要求的格式）。

**踩的坑**：缺 `peft`；`--report_to=none` 已废弃（要装 tensorboard）；`load_lora_weights` 调两次报 adapter 重名。

**结果**：800 步 / **7 分 47 秒** / 1.71 it/s / 显存 2795MiB / 产物 3.2MB

---

#### 实验 ⑦ LoRA 效果对比（`sd_lora_eval.py`）

**代码**：先 base，再加载一次 LoRA 用两个强度

```python
pipe.load_lora_weights(LORA, weight_name="pytorch_lora_weights.safetensors", adapter_name="bfly")
for scale in [0.6, 1.0]:
    pipe.set_adapters(["bfly"], adapter_weights=[scale])
```

`adapter_weights` 缩放 LoRA 的 ΔW；1.0 是训练原始强度，0.6 是"够风格但不僵"的折中。

**结果**：base 有重叠双腹、腿部结构错误；LoRA@1.0 修掉并明显向数据集的"标本微距 + 居中展翅 + 花丛背景"靠拢。

**结论**：LoRA 论文假说在 LDM 上成立——只训 0.06% 参数改掉整体成像风格，基座能力不丢。

**边界**：**LoRA 极易学到数据集偏差而非概念**。这里学到的更多是"史密森尼标本照的打光与构图"，不是"蝴蝶解剖结构"；scale=1.0 时过拟明显（背景永远是花丛）。判断学到什么必须用训练集外的 prompt 做留出测试。

---

### 9.4 `dit_demo.py`

#### 实验 ⑧ 类别条件采样

**目的**：确认 DiT 是**类别条件**而非文本条件，且 adaLN 条件注入真生效。

**代码**

```python
CLASSES = ["golden retriever", "otter", "giant panda", "lighthouse"]
ids = pipe.get_label_ids(CLASSES)          # 映射到 ImageNet id: 207/360/388/437
imgs = pipe(class_labels=ids, num_inference_steps=250, guidance_scale=4.0, generator=g).images
```

两点实现细节：
- **DiT 没有文本编码器**：条件是 `y ∈ {0..999}` 的类别 id，经 `LabelEmbedder` 变成 embedding 加到 timestep embedding 上。它只画 ImageNet 1000 类，无法用自然语言指挥。
- **模型输出 8 通道**（eps 4 + 方差 4），pipeline 里 `eps, rest = noise_pred[:, :4], noise_pred[:, 4:]` 才做 CFG。

**结果**：4 类全对；250 步 × 4 图 = **23.4 秒**，峰值显存 **2.25GB**。

**结论**：8GB 完全吃得下 DiT-XL/2 推理；之前"必须租云卡"只为省 40 分钟下载。

---

#### 实验 ⑨ 步数（50 步）

**代码**：`run(ids, 50, 4.0, "s50")`，只改步数。

**结果**：5.0 秒，画面明显退化（结构松散、纹理糊、类别仍可辨）。

**结论**：DiT-XL 默认 250 步有道理。**这也是 DiT 比 SD 慢的原因**——没有蒸馏过的 sampler，只能靠堆步数。

---

#### 实验 ⑩ CFG（1.5 / 8.0）

**结果**

| cfg | 现象 |
|---|---|
| 1.5 | **类别崩溃**："金毛"变成"婴儿+狗"混合体，水獭糊掉 |
| 4.0 | 自然照片感（论文基准） |
| 8.0 | 过饱和、插画化，灯塔变成红白条纹宣传画 |

**结论**：与 DiT §4 一致，w=4.0。两端失效模式清楚：太低 → 类别约束不足（在 1000 类里摇摆）；太高 → 过拟合类别 embedding 的极端特征。

**边界**：“CFG 太低”在无文本模型上表现为"混合体"，在有文本模型上表现为"不听话"——同一现象两种外部表现。

---

### 9.5 `dit_train.py`

#### 实验 ⑪ 从零训 DiT-S/2

**目的**：亲手把论文代码跑起来，测"8GB 能不能训 DiT"。

**代码结构**（这个文件最像"论文复现容器"）

```python
sys.path.insert(0, ".../dit_src")
from models import DiT                    # 官方模型（含 adaLN-Zero 初始化）
from diffusion import create_diffusion    # 官方高斯扩散（含 loss 权重）

class ImgFolder(Dataset):                 # 唯一自己写的是 dataloader：本地 1000 张 → 32px
def build_model(init):                    # 官方模型 + 可选的反向 patch
def main():                               # 训练循环 + EMA + 采样
```

训练循环关键四行：

```python
t = torch.randint(0, 1000, (x.shape[0],), device=dev)      # 每张图独立随机 t
loss = diffusion.training_losses(model, x, t, dict(y=y))["loss"].mean()
for pe, pm in zip(ema.parameters(), model.parameters()):   # EMA 0.999
    pe.mul_(0.999).add_(pm.detach(), alpha=0.001)
```

EMA 不能省：扩散模型原始权重噪声大，直接采样远差于 EMA 权重。

**参数**：DiT-S/2（input 32 / patch 2 / hidden 384 / depth 12 / heads 6，33M）；bs64、AdamW lr 1e-4、wd 0、clip 1.0、EMA 0.999

**结果**：1.9 it/s、显存 6.8GB、1000 步 8.9 分钟；loss 0.9996→0.1399(50)→0.0488(200)→0.0305(1000)；**输出纯噪声**。

**结论**：loss 曲线"看起来很好"但图是噪声——训练量差三个数量级。论文 DiT-S/2 训 40 万步，本机需 **58 小时**。8GB 从零训 DiT 不可行，卡的是算力不是显存。

**边界**：不能说明 DiT 训不出来，也不能说明代码有 bug，只说明"1000 步不够"。判断训练是否正常应看 loss 下降形态 + 大 t 采样，而不是最终出图。

---

#### 实验 ⑫ adaLN-Zero 消融（`--init random`）

**目的**：验证 DiT §3.2——adaLN 调制层零初始化能让训练更稳更快。

**代码**：官方 `models.py:209-214` 的零初始化

```python
nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
nn.init.constant_(block.adaLN_modulation[-1].bias, 0)
nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
```

它把 `gate_msa / gate_mlp` 置 0，于是每个 block 初始时**等价于恒等映射**（残差分支被门控关掉），网络一开始"什么都没做"，训练从零慢慢加。

对照：构建完模型后，把 12 个 block 的 `adaLN_modulation[-1]` 加上 `FinalLayer` 的那个共 13 个线性层 `reset_parameters()` 回默认初始化，其余完全相同。

**结果**

| step | adaLN-Zero | adaLN-random |
|---|---|---|
| 1 | 0.9996 | 0.9996 |
| 50 | 0.1399 | 0.1454 |
| 150 | 0.0636 | 0.0629 |
| 350 | 0.0525 | 0.0481 |

**两条曲线重合**。

**结论（方法论上最重要的一条）**：adaLN-Zero 的收益在 1000 步尺度上**不可测**。论文报告的是"更快收敛到更低 FID"，需要几万步才有信噪比。这不是否证论文，而是说明**能复现图表 ≠ 能复现结论**——消融对算力的要求常比主实验更高，因为差异本身是二阶小量。

**边界**：严格消融还需多 seed、报方差。单 seed 单训练只能看趋势。

---

### 9.6 `dit_finetune.py`

#### 实验 ⑬ DiT-XL/2 的 LoRA 微调

**目的**：论文没给 finetune 脚本，自己写一个，验证"冻结主干 + 低秩适配"在 DiT 上是否像在 LDM 上一样有效。

**代码结构**（四段，每段解一个具体问题）

```python
# ① 预编码 latent：1000 张 512px → 4×32×32，只做一次，8.2MB
lat.append(vae.encode(x).latent_dist.sample() * vae.config.scaling_factor)

# ② 挂 LoRA，只训这些
lcfg = LoraConfig(r=32, lora_alpha=32, target_modules=["qkv","proj","fc1","fc2"])
tf = get_peft_model(tf, lcfg)

# ③ 与 checkpoint 一致的线性 beta 加噪
xt = a.sqrt() * x0 + (1 - a).sqrt() * eps
out = tf(xt, timestep=t, class_labels=y).sample[:, :4]   # 只取前 4 通道算 eps loss

# ④ 采样：PeftModel 包一层再丢进 DiTPipeline
```

四个坑都在这里：
1. **latent 形状**：`torch.stack` 得 `[N,1,4,32,32]`，多一维 → 改 `torch.cat`
2. **dtype**：`alphas_cumprod` 是 fp32，把 `xt` 提升成 fp32，在 PatchEmbed 的 conv 报类型错 → 转 fp16
3. **8 通道输出**：DiT-XL 同时预测 eps 与方差 → 只取 `[:, :4]`
4. **加载适配器**：普通 `DiTTransformer2DModel` 没有 `load_adapter`，必须 `PeftModel.from_pretrained`

**参数**：rank32、target `qkv/proj/fc1/fc2`、bs4、lr 2e-4、2000 步、随机类别标签、DiT-XL/2 750M

**结果**

| 配置 | 速度 | 显存 | 结果 |
|---|---|---|---|
| rank16 / 400 步 / 固定 cls=207 | 5.77 it/s | 1.9GB | 几乎无变化 |
| rank32 / 2000 步 / 随机 cls / lr2e-4 | 5.74 it/s | 1.9GB | 学到背景/色彩统计，生成物仍是金毛 |

loss 从 0.13 降到 **0.0023**（step 1500）——训练确实在"成功"拟合，但采样时 class token 207 的语义压过 LoRA 的修正量。

**结论**：LoRA 能低成本吸收**风格/背景统计**，但**覆盖不了强类别条件**。要改域只有两条路：全量微调（需 15GB+），或**把类别条件换成文本条件**——正是 DiT → PixArt 的演进动机。

**副产品（正面结论）**：latent 预编码 + 冻结主干让 DiT 微调成本降到 1.9GB / 5.8 it/s，说明 8GB 上做适配完全可行，不可行的是从零训练与全量微调。

---

### 9.7 `cache_eval.py`

#### 实验 ⑭ 阈值扫描

**目的**：弄清语义缓存的**上限**。不是调出一个阈值，而是测"阈值到底是不是杠杆"。

**数据设计**（最花心思、也最容易被作弊的部分）

```python
CACHE          = 15 条客服问题 + 标准答案
POS_PARAPHRASE = 30 条改写      # 该命中：同一意图，不同说法
NEG_TRAP       = 15 条陷阱      # 不该命中：“怎么申请退货” vs 缓存里的“怎么申请退款”
OOD            = 3 条           # 完全无关
```

陷阱是关键：只测 paraphrase 的话，任何 embedding 都能 90% 命中，结论会变成"语义缓存很好用"。加上"形近意不同"的硬负例，才反映真实客服场景（用户问题高度同构）。

**代码结构**

```python
def embed(texts):        # bge-small-zh-v1.5，normalize 后算余弦
class LocalStore:        # 与 redisvl SemanticCache 等价：1 - cos 的 top-1 + 阈值
class RedisStore:        # REDIS_URL 存在时切到这里（同一套指标）
for t in arange(0.02, 0.52, 0.02):   # 算 pos_hit / neg_false_hit / ood_false_hit
```

`LocalStore` 能当替身的原因：`SemanticCache.check()` 内部就是「embedding → top-1 → distance ≤ threshold」，公式完全一样，差的只是检索发生在 numpy 还是 RediSearch。

**结果**

| 阈值 | 改写命中 | 陷阱误命中 |
|---|---|---|
| 0.14 | 17% | 13% |
| 0.24 | 47% | 40% |
| 0.34 | 87% | 80% |

```
距离中位数：POS 0.250 / NEG 0.265 / OOD 0.621
精确匹配基线：0%
延迟：20ms vs LLM 1200ms
```

**结论（本轮最重要的负结果）**：POS 与 NEG 分布几乎完全重叠（0.250 vs 0.265），所以：
- 阈值调高命中率涨、误命中同步涨，两条曲线贴在一起
- 误命中 ≤10% 时，命中率是 **0%**
- 加 bge 官方 query 前缀也没用（0.348 vs 0.342）

**边界**：15 条缓存 + 45 条测试是小样本，且 NEG 是我人工构造的**对抗性**集合。真实业务陷阱密度可能更低，命中率会好看些。但方法论有效：先测两个分布的重叠度，再决定要不要上语义缓存。

---

### 9.8 `cache_e2e.py`

#### 实验 ⑮ 端到端 4 策略

**目的**：把"省不省钱"和"答不答对"放进同一个实验。前一个只测距离，这个测**错误答案的代价**。

**代码结构**

```python
def ask(tok, model, question):     # 真 LLM 调用，返回 (答案, 耗时, 生成 token 数)
def verify(tok, model, q1, q2):    # 小模型复核：只生成 4 token
# 主循环：45 条查询 × 4 策略，逐条记 (是否命中, 是否正确, token 数, 延迟)
```

**正确性的定义是核心**（第一版写错，已改）

```python
if kind == "pos":
    correct = (not hit) or (j == gt)   # 没命中→LLM 现答，也对（只是贵）
else:
    correct = not hit                  # 陷阱：一旦命中就是用别人的答案回答 → 错
```

关键点：**没命中不是错误，只是贵**。只统计命中率会掩盖问题；把"错误答案"单列，才能算清真实收益。

**结果**

| 策略 | 改写命中 | 陷阱误命中 | 答案正确率 | 延迟 | token |
|---|---|---|---|---|---|
| 无缓存 | 0% | 0% | 100% | 917ms | 586 |
| 精确匹配 | 0% | 0% | 100% | 908ms | 586 |
| 语义 T=0.15 | 20% | 13% | 96% | 748ms | 479 |
| 语义 + 复核 | 20% | 13% | 96% | 787ms | 495 |

**三个结论**
1. **精确匹配命中 0%** —— 自然语言几乎不会字面重复，这条基线必须测，否则会高估语义缓存价值
2. **语义缓存省 18% token，换 4% 错答** —— 陷阱密集时不划算
3. **0.5B 复核模型完全无效**：8 次全说"是"，对 2 个陷阱 0% 准确率。复核必须 ≥7B 或专用 NLI

**边界**：延迟只降 18%（917→748ms），因为本地 0.5B 生成本来就短。换真 API（1.5s+/按 token 计费）收益会放大，但**错答率不变**——这是要害。

---

### 9.9 把这些实验串成一句话

| 实验组 | 证明了什么 | 最容易怎么被误读 |
|---|---|---|
| ①②③ | LDM 三个设计选择可逐项隔离验证 | 以为 25 步就是最优 |
| ④⑤ | img2img 与 DDIM 是同一套数学；CLIP 有硬语言边界 | 以为翻译 prompt 就能解决中文 |
| ⑥⑦ | LoRA 用 0.06% 参数改风格，成本 3.2MB | 以为学到的是"概念"，其实常是数据集打光 |
| ⑧⑨⑩ | DiT-XL 在 8GB 上推理只要 2.25GB / 4 图 23 秒 | 以为 DiT 也能小步数 |
| ⑪ | 从零训 DiT 要 58 小时 | 以为 loss 降了就训好了 |
| ⑫ | 消融对算力的要求比主实验更高 | 以为曲线重合就是论文错了 |
| ⑬ | LoRA 能改风格统计，改不了强类别条件 | 以为挂了 LoRA 就该变 |
| ⑭ | 阈值不是语义缓存的杠杆 | 以为调参能救 |
| ⑮ | 省 18% 钱换 4% 错答 | 以为命中率就是收益 |

---

*图表索引：`01` 采样器 · `02` CFG · `03` VAE · `04` strength · `05` 中英 · `06` LoRA · `07` 阈值CSV · `08` DiT类别 · `09` DiT步数 · `10` DiT-CFG · `11` DiT-S训练 · `12/13` DiT微调 · `15` 缓存曲线 · `16` adaLN消融*
