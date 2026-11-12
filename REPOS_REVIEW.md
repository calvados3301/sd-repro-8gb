# 相关仓库：跑了什么、读到了什么

> 承接《扩散模型 & 语义缓存：从论文到实机》。本文档只做两件事：
> ① 把**该跑的官方代码真的跑起来**并给出数字；② 把**该读的仓库读透**并指出对我们已有结论的影响。
> 时间：一次会话内完成。环境同前（RTX 4060 8GB / WSL2）。

---

## 0. 一页结论

| 仓库 | 我们的处理 | 关键结论 |
|---|---|---|
| **`ermongroup/ddim`**（1854★） | **真跑**：官方代码 + 官方权重 + 官方 FID 权重，CIFAR-10 各 50k 样本 | 步数趋势与论文一致；**绝对 FID 系统性偏高 1.7–2.0×**（未完全归因）。顺带量化了论文的 **quad vs uniform** 间隔：30.24 → **22.76** |
| `upstash/semantic-cache`（306★） | 读完（108 行） | 主流开源语义缓存就是「top-1 + 静态阈值」，**没有任何校验**——正是我们测出 13% 误命中的那种形态 |
| `vcache-project/vCache`（83★） | 读 + 验证可用性 | **仓库里没有实现**（只有 benchmarks，README 的 `pip install -e .` 跑不通）；但它发布的 **SemBenchmark 四个数据集**可以用，正好替代我手写的 15+45 测试集 |
| `crowsonkb/k-diffusion`（2598★） | 读采样器实现 | 14 个采样器，全部在 **σ 空间**求解；DPM++(2M) 的 multistep 修正在这里最清楚 |
| `kohya-ss/sd-scripts`（7246★） | 读参数面 | 8GB 上训练 LoRA 的正确工具，`--lowram / --fp8_base / --blocks_to_swap` 这些开关 diffusers 官方脚本没有 |

**一句话**：官方 DDIM 代码能跑、能对上趋势、对不上绝对值；语义缓存这边的开源实现全部停留在"静态阈值"，而我们要的那套客观评测集是现成的。

---

## 1. 官方 DDIM：真跑了一次

### 1.1 为什么之前说"跑不了"，后来跑通了

上一份报告里我判断复现受限于三个源：CIFAR 图（7KB/s）、Inception 权重（5KB/s）、官方 checkpoint。实测发现**后两个都能用多线程绕开**：

| 依赖 | 来源 | 单连接 | 多线程实测 | 体积 |
|---|---|---|---|---|
| DDIM 官方 CIFAR checkpoint | `heibox.uni-heidelberg.de`（海德堡大学） | 16 KB/s | **571 KB/s**（12 线程） | 143 MB / 6 分钟 |
| CIFAR-10 原始集 | `cs.toronto.edu` | 7 KB/s | 571 KB/s（8 线程）→ 实际 110 KB/s（12 线程也上不去） | 170 MB / 26 分钟 |
| 官方 FID 权重 | `github.com/mseitzer/pytorch-fid/releases` | 连通失败 | **310 KB/s**（经 `gh-proxy.com`） | 91 MB / 5 分钟 |

**经验**：国内环境下，**限速往往按连接**。8–12 个 Range 请求并行能把 16 KB/s 拉到 0.5 MB/s（30 倍）。这次三个源全部靠这一招。

### 1.2 跑的命令

```bash
# 官方代码原样，只打两个补丁（见 1.5）
python main.py --config cifar10.yml --exp exp --doc run_s10q --sample --fid \
  --timesteps 10 --eta 0 --skip_type quad --use_pretrained --image_folder s10q --ni
```

`--skip_type` 是本文档最值钱的发现（见 1.4）。

### 1.3 结果

每组 **50,000 张**（论文协议），FID 用官方 Inception（`pool3`, 2048 维），参考集为 CIFAR-10 train 50k：

| 配置 | 步数 | 间隔 | 样本 | 生成耗时 | **我们的 FID** | 论文表 1 | 比值 |
|---|---|---|---|---|---|---|---|
| DDIM η=0 | 10 | **quad** | 50k | 24:52 | **22.76** | 13.73 | 1.66× |
| DDIM η=0 | 10 | uniform | 50k | 26:25 | **30.24** | — | — |
| DDIM η=0 | 20 | **quad** | 50k | 38:26 | **13.16** | 6.53 | 2.01× |
| DDIM η=0 | 50 | quad | — | 未跑完（约 100 分钟/组，主动停止） | — | 4.16 | — |

![官方 DDIM CIFAR-10 样本：上=10步quad，中=10步uniform，下=20步quad（32×32，最近邻放大4倍）](out/17_cifar_official.png)

### 1.4 三个结论

**① 趋势复现，绝对值没复现。**
10 步 → 20 步 FID 从 22.76 降到 13.16（**降 42%**），论文对应 13.73 → 6.53（**降 52%**）。变化的方向和量级都对，但我们的绝对值系统性高 1.7–2.0 倍。

**② 论文的 `quad` 间隔是真的有效，而且我们第一次量化了它。**
同样 10 步，`uniform` 30.24 vs `quad` **22.76**，**quad 便宜了 25% 的 FID**。这正是 DDIM 论文 §4 与附录强调的"非均匀时间步"——而我们之前用 diffusers 时一直用的是 uniform（默认 `timestep_spacing="leading"`），所以那批图看起来总比论文"差一点"。**这是对上一份报告最实质的修正。**

**③ 绝对值偏差没归因，但排除了三个嫌疑。**
- ✅ 流程没坏：同分布对照 **CIFAR test(10k) vs train(50k) = FID 3.15**，说明 Inception/统计量/公式都正确
- ✅ 参考集不是主因：换成 test 作参考，三个数变成 24.89 / 32.31 / 15.28（更高，不是更低）
- ✅ 样本数没问题：我们就是 50k，和论文协议一致
- ❓ 剩下两个嫌疑：**原论文用的是 TensorFlow 版 FID**（与 PyTorch 移植版存在已知偏差）；以及论文表格对应的 checkpoint 可能与我们能拿到的 `ema_diffusion_cifar10_model/model-790000.ckpt` 不是同一份

**结论等级：L2.5** —— 趋势与机制对上，绝对数值不可比。这正是上一份报告 §0 里定义的档位，现在有了实测支撑。

### 1.5 工程坑（5 条，都要打补丁）

| 问题 | 原因 | 处理 |
|---|---|---|
| `ModuleNotFoundError: lmdb` | `datasets/__init__.py` 无条件 import FFHQ | `uv pip install lmdb` |
| `FileNotFoundError: exp/logs/*/ckpt.pth` | 忘了 `--use_pretrained`，代码就去读训练快照 | 加 `--use_pretrained`，并把权重放到 `$XDG_CACHE_HOME/diffusion_models_converted/ema_diffusion_cifar10_model/` |
| `weights_only` 报错 | torch ≥2.6 默认 `weights_only=True`，老 ckpt 存的是完整 dict | 在 `runners/diffusion.py` 顶部 monkeypatch `torch.load` 补 `weights_only=False` |
| `pytorch-fid` 跑不起来 | ① 新版 SciPy 移除 `sqrtm(disp=)`；② 新版返回单值而非元组 | 直接不用它的 CLI，自己算 stats + FID（`fid_tool.py`） |
| FID 高到 502 | pytorch-fid 的 Inception 要求输入 **0–1**，我先喂了 0–255 | `/255.0` |

**最后一条值得单独说**：FID=502 这种离谱数值，一定要先用"同分布对照"验证管线（我们做出来 3.15），否则会误判成"论文不可复现"。

---

## 2. 读到的代码要点

### 2.1 `ermongroup/ddim`（官方，1854★，2024-07 停更）

| 项 | 内容 |
|---|---|
| 结构 | `main.py`（入口）+ `functions/denoising.py`（采样公式）+ `models/diffusion.py`（UNet）+ `runners/diffusion.py`（流程） |
| 采样公式 | `x0_t = (xt − √(1−ᾱ_t)·ε_θ)/√ᾱ_t`，再 `x_{t−1} = √ᾱ_next·x0_t + c1·noise + c2·ε_θ`，其中 `c1 = η·√((1−ᾱ_t/ᾱ_next)(1−ᾱ_next)/(1−ᾱ_t))` |
| η 的作用 | `η=0` → `c1=0`，确定性；`η=1` → 退化成 DDPM 的祖先采样。**一个参数就是"确定性↔随机性"的旋钮**，和我们在 SD 上测的结论一致 |
| 时间步间隔 | `--skip_type uniform`（默认）或 `quad`：`seq = (linspace(0, √(0.8·T), steps))²`，把步数集中在小 t 附近 |
| FID 协议 | **代码只负责生成 50k 张 PNG**，FID 要另外用 `pytorch-fid` 算，参考集 CIFAR train 50k |
| 样本数 | 硬编码 `total_n_samples = 50000`（我改成读环境变量 `N_FID` 以便先做小规模冒烟） |

**对我们的影响**：上一份报告 §9.1 里"DDIM 论文没有公开代码"是错的，要向读者更正；同时我们之前"同一 ε_θ 换 solver"的结论仍然成立，但**少了 `quad` 这个维度**。

### 2.2 `upstash/semantic-cache`（306★，2024-11 停更）

全文 108 行（TypeScript），核心就 8 行：

```ts
const result = await this.index.query({ data: key, topK: 1, includeMetadata: true });
if (result.length > 0 && result[0].score > this.minProximity) {   // 默认 0.9
  return result[0]?.metadata?.value as string;
}
```

- `minProximity` **默认 0.9**，注释自己写着"设 1.0 就是哈希表、设 0.0 就是全文检索"
- **没有意图、没有校验、没有过期策略**
- README 自称 "a fuzzy key value store"

**对我们的影响**：这印证了我们在 §4.1 测出的问题不是实现瑕疵，而是**整个开源生态的默认形态**——`topK=1 + 静态阈值`。任何人照这个写，就会拿到我们测到的 13% 误命中。

### 2.3 `vcache-project/vCache`（83★，2026-07；论文 ICLR 系）

**先说验证结果：这个仓库跑不起来。**

- 目录只有 `benchmarks/`、`docs/`、空的 `__init__.py`
- **没有 `setup.py` / `pyproject.toml`**，README 的 `pip install -e .` 必然失败
- `benchmarks/benchmark.py` 却 `from vcache.main import VCache` —— 依赖一个**不在本仓库**的包

**但它有两个东西非常有用：**

1. **主张正好命中我们的痛点**
   > "replaces static thresholds with **online-learned, embedding-specific decision boundaries**" + "guarantees **user-defined error rate bounds**"
   
   翻译：不用手调阈值，而是**在线学习一个绑定到具体 embedding 的决策边界，并保证错误率上界**（`VerifiedDecisionPolicy(delta=0.01)`）。这就是我们那 15 条陷阱问题的解法方向。

2. **公开评测集（可直接用）**——验证过 hf-mirror 上都在：

   | 数据集 | 用途 |
   |---|---|
   | `vCache/SemBenchmarkClassification` | 分类任务的相似问句 |
   | `vCache/SemBenchmarkLmArena` | 真实聊天模型 query |
   | `vCache/SemBenchmarkSearchQueries` | 搜索 query（与我们的客服场景最像） |
   | `vCache/SemBenchmarkCombo` | 混合 |

   基线也列得清楚：`GPTCache`（静态阈值）、`VCacheLocal`、`BerkeleyEmbedding`（微调 embedding + 静态阈值）、`VCacheBerkeleyEmbedding`。

**对我们的影响**：§4 那套"15 条缓存 + 30 改写 + 15 陷阱"的手写集可以**换成公开集**，结论就从"作者的构造"变成"任何人可复现"。这是上一份报告 §8 里"待办：语义缓存换客观数据集"的直接答案——不用自己造，用 `SemBenchmarkSearchQueries`。

⚠️ 注意：`benchmark.py` 里 `KEEP_SPLIT = 100`，如果照默认跑，**评测集只有 100 条**，样本量太小，必须先改大再引用它的数字。

### 2.4 `crowsonkb/k-diffusion`（2598★，2026-02 仍活跃）

- 14 个采样器：`euler`、`euler_ancestral`、`heun`、`dpm_2`、`dpm_2_ancestral`、`lms`、`dpmpp_2s_ancestral`、`dpmpp_sde`、`dpmpp_2m`、`dpmpp_2m_sde`、`dpmpp_3m_sde`、`dpm_fast`、`dpm_adaptive`
- 全部在 **σ 空间**：`sigma_fn = exp(−t)`、`t_fn = −log(σ)`，与 diffusers 的"时间步空间"实现不同
- `sample_dpmpp_2m` 的 multistep 修正是最漂亮的一段：

```python
h = t_next - t
if old_denoised is None or sigmas[i + 1] == 0:
    x = (sigma_fn(t_next)/sigma_fn(t)) * x - (-h).expm1() * denoised
else:
    r = h_last / h
    denoised_d = (1 + 1/(2*r)) * denoised - (1/(2*r)) * old_denoised   # 二阶外推
    x = (sigma_fn(t_next)/sigma_fn(t)) * x - (-h).expm1() * denoised_d
```

**对我们的影响**：解释了为什么"diffusers 的 DPM++ 与 k-diffusion 的 DPM++ 结果不完全一致"——两者用不同的 σ 间距（`karras` vs `leading`）。我们 §2.1 的 2.53s/张只是 diffusers 口径，**不能直接与 ComfyUI/k-diffusion 的耗时对比**。

### 2.5 `kohya-ss/sd-scripts`（7246★，2026-10 仍活跃，20MB）

与 8GB 显存直接相关的开关（diffusers 官方 LoRA 脚本没有这些）：

| 开关 | 作用 |
|---|---|
| `--lowram` | 参数/梯度尽量留 CPU，省主机内存（我们 WSL 只有 7GB） |
| `--fp8_base` / `--fp8_base_unet` | 基座权重 fp8，显存再降一档 |
| `--blocks_to_swap` / `--block_swap_h2d_only` | 逐 block 换入换出，**能在 8GB 上训 SDXL/FLUX LoRA**（需配 `--gradient_checkpointing`） |
| `--min_snr_gamma` | Min-SNR 加权，小数据上明显更稳 |
| `--network_dim/--network_alpha` | LoRA rank/alpha（我们用的是 diffusers 的 `r=32`） |
| `network_module` | `networks.lora` / `dylora` / `lokr` / `boft`，同一条命令换算法 |

**对我们的影响**：上一份报告 §3.6「LoRA 800 步 2.8GB」是 diffusers 口径。若要往上走（512→768 分辨率、rank 32→64、或换 SDXL），**应该换 sd-scripts 而不是继续调 diffusers 脚本**。

---

## 3. 对已有报告的修正

| 位置 | 原结论 | 修正 |
|---|---|---|
| §9.1 实验① | "DDIM 论文根本没有公开代码" | **错**。`ermongroup/ddim` 是官方实现，含 CIFAR 的采样与 FID 流程 |
| §9.1 实验① | "三采样器共用同一 scheduler config" | 仍然成立，但**间隔策略（uniform/quad）是一个独立维度**，之前完全没考虑 |
| §2.1 | 25 步的图"看起来不如论文" | 部分原因是**我们用了 uniform 间隔**；官方 quad 在 10 步上就能把 FID 从 30.24 压到 22.76 |
| §4 | 语义缓存测试集是手写的 | 可换成 `vCache/SemBenchmark*`，变成公开可复现 |
| §4.3 | "必须 Docker/Redis Cloud" | 不变（本次未涉及） |
| §6 负结果 | — | 新增一条：**FID 绝对值未复现**（趋势对、数值偏高 1.7–2.0×） |

---

## 4. 下一步（按性价比）

| 建议 | 成本 | 收益 |
|---|---|---|
| 用 `--skip_type quad` 重跑我们之前 25 步的 SD 对比图 | 5 分钟 | 让"和论文观感一致"这件事有实据 |
| 语义缓存换成 `SemBenchmarkSearchQueries` 重跑阈值扫描 | 半天 | 结论从"我造的 45 条"升级为"公开集可复现" |
| 补 `vCache` 的 `VerifiedDecisionPolicy` 思路（在线学边界） | 1–2 天 | 直接回应我们测出的 13% 误命中 |
| 用 sd-scripts 在 8GB 上试 768px / rank64 | 半天 | 突破 diffusers 脚本的分辨率天花板 |
| 追查 FID 偏差（TF 版 FID 复算一次） | 1 天 | 把 L2.5 推到 L3；但需要 TF 环境，收益低于上面四项 |

---

## 附：产物位置

```
~/projects/repos/
├── ddim/                    官方 DDIM（含补丁、exp/ 下的 15 万张样本与 stats）
│   ├── fid_tool.py          自己写的 stats/FID 工具（避开 pytorch-fid 的 SciPy 兼容坑）
│   └── cifar_compare.png    10步quad / 10步uniform / 20步quad 对比
├── upstash-sc/              108 行语义缓存（读完）
├── vcache/                  只有 benchmarks，无实现
├── k-diffusion/             采样器参考实现
└── sd-scripts/              8GB LoRA 的正确工具

~/projects/sd/out/17_cifar_official.png    （同上对比图，已并入主报告图序）
```
