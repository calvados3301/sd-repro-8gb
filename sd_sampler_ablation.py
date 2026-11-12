"""补实验：DDPM 作为随机基线，以及"确定性 vs 随机性"的逐像素检验

六组配置，每组用**同一个 seed 跑两次**，比较两次结果：

  A. DDIM η=0   @25 步   —— 确定性（DDIM 论文主推）
  B. DDIM η=1.0 @25 步   —— 退化成 ancestral，等价 DDPM 的后验方差
  C. Euler      @25 步   —— 确定性求解器
  D. DPM++      @25 步   —— 确定性求解器
  E. DDPM       @50 步   —— diffusers 的 stride 抽稀，相邻步假设被破坏（不自洽）
  F. DDPM       @1000 步 —— 忠实的 DDPM 原始采样（SD1.5 的训练调度）

指标：两次运行的最大像素差 / 平均像素差 / 变化的像素占比
用法: python sd_sampler_ablation.py
"""
import os, time, json
import numpy as np
import torch
from PIL import Image
from diffusers import (StableDiffusionPipeline, DDIMScheduler, DDPMScheduler,
                       EulerDiscreteScheduler, DPMSolverMultistepScheduler)
from diffusers.utils import make_image_grid

ROOT = os.path.dirname(os.path.abspath(__file__))   # 仓库根目录：权重/数据/结果都在其下
MODEL = os.path.join(ROOT, "models/sd15")
OUT = os.path.join(ROOT, "out")
PROMPT = "a photo of an astronaut riding a horse on the moon, highly detailed"
NEG = "blurry, low quality, watermark"
SEED = 42
HW = 512

# 必须从 SD1.5 的**原始** scheduler config 构造，不能在循环里层层继承：
# DDIM 的 steps_offset=1 会被 DDPMScheduler 继承，导致 timesteps 变成 1..1000 越界
BASE_CFG = json.load(open(os.path.join(MODEL, "scheduler/scheduler_config.json")))


def make_scheduler(cls):
    """SD1.5 的 PNDM config 里 steps_offset=1，DDPM 继承后 timesteps 会变成 1..1000 越界。
    DDPM 必须按它**训练时**的调度重建（无 offset、clip_sample=False）。"""
    if cls is DDPMScheduler:
        return DDPMScheduler(num_train_timesteps=1000, beta_start=0.00085, beta_end=0.012,
                             beta_schedule="scaled_linear", variance_type="fixed_small",
                             clip_sample=False, prediction_type="epsilon",
                             steps_offset=0, timestep_spacing="leading")
    return cls.from_config(BASE_CFG)

CONFIGS = [
    # (标签, scheduler 类, 步数, eta)
    ("DDIM_eta0_25",   DDIMScheduler,                 25,   0.0),
    ("DDIM_eta1_25",   DDIMScheduler,                 25,   1.0),
    ("Euler_25",       EulerDiscreteScheduler,        25,   0.0),
    ("DPMpp_25",       DPMSolverMultistepScheduler,   25,   0.0),
    ("DDPM_50",        DDPMScheduler,                 50,   0.0),
    ("DDPM_1000",      DDPMScheduler,                 1000, 0.0),
]


def load():
    pipe = StableDiffusionPipeline.from_pretrained(
        MODEL, torch_dtype=torch.float16, safety_checker=None, feature_extractor=None,
        requires_safety_checker=False, local_files_only=True).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    return pipe


def fixed_latent(steps):
    """固定初始 latent：这样两次运行唯一的差别是"每步的方差噪声"，才能测出
    采样器**自身**是否注入随机性。（第一次跑时我用了同 seed 重建 generator，
    结果连 DDPM 都是 diff=0——因为 seed 把初始噪声和步噪声一起锁死了。）"""
    g = torch.Generator("cuda").manual_seed(SEED)
    return torch.randn((1, 4, HW // 8, HW // 8), generator=g, device="cuda", dtype=torch.float16)


def generate(pipe, sched_cls, steps, eta):
    """固定 latent，换 step 噪声流跑两次，返回 (img1, img2, 单次耗时)"""
    pipe.scheduler = make_scheduler(sched_cls)
    latent = fixed_latent(steps)
    outs, dt = [], 0.0
    for k in (1, 2):                      # 两个不同的噪声流
        g = torch.Generator("cuda").manual_seed(SEED + 1000 * k)
        t0 = time.time()
        img = pipe(prompt=PROMPT, negative_prompt=NEG, guidance_scale=7.0,
                   num_inference_steps=steps, eta=eta, height=HW, width=HW,
                   latents=latent.clone(), generator=g).images[0]
        dt += time.time() - t0
        outs.append(img)
    return outs[0], outs[1], dt / 2


def pixel_stats(a, b):
    x = np.asarray(a).astype(np.int16)
    y = np.asarray(b).astype(np.int16)
    d = np.abs(x - y)
    return (int(d.max()), float(d.mean()), float((d.max(axis=2) > 0).mean()), float((d.max(axis=2) > 8).mean()))


if __name__ == "__main__":
    pipe = load()
    rows, grid = [], []
    for tag, cls, steps, eta in CONFIGS:
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        a, b, dt = generate(pipe, cls, steps, eta)
        mx, mean, frac_any, frac_vis = pixel_stats(a, b)
        a.save(f"{OUT}/ab_{tag}_1.png"); b.save(f"{OUT}/ab_{tag}_2.png")
        grid += [a, b]
        rows.append((tag, steps, eta, dt, mx, mean, frac_any, frac_vis,
                     torch.cuda.max_memory_allocated() / 1e9))
        print(f"{tag:14s} steps={steps:4d} eta={eta:.1f}  {dt:6.1f}s/img  "
              f"max|Δ|={mx:3d}  mean|Δ|={mean:6.3f}  "
              f"变化像素={frac_any*100:5.1f}%  |Δ|>8 的像素={frac_vis*100:5.1f}%", flush=True)

    make_image_grid(grid, len(CONFIGS), 2).save(f"{OUT}/01b_ddpm_vs_ddim.png")

    with open(f"{OUT}/01b_ddpm_vs_ddim.txt", "w") as f:
        f.write("配置,步数,eta,单图耗时s,最大像素差,平均像素差,变化像素占比,|Δ|>8占比,峰值显存GB\n")
        f.write("# 固定初始 latent，两次运行使用不同 seed 的 generator（只影响每步方差噪声）\n")
        for r in rows:
            f.write(",".join([str(r[0])] + [f"{v:.4f}" if isinstance(v, float) else str(v) for v in r[1:]]) + "\n")
    print("\n->", f"{OUT}/01b_ddpm_vs_ddim.png")
