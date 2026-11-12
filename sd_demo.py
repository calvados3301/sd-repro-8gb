"""SD1.5 三组核心实验（对应 LDM 论文 §3 / §4）:
  1) 采样器对比: DDIM / Euler / DPM++ —— 同样 seed、同样步数
  2) CFG 对比:    3 / 7 / 12
  3) VAE 潜空间:  512x512x3 <-> 4x64x64，重建误差 + latent 可视化
用法: python sd_demo.py [1|2|3|all]
"""
import os, sys, time, torch
from diffusers import (StableDiffusionPipeline, AutoencoderKL,
                       DDIMScheduler, EulerDiscreteScheduler, DPMSolverMultistepScheduler)
from diffusers.utils import make_image_grid
from PIL import Image

ROOT = os.path.dirname(os.path.abspath(__file__))   # 仓库根目录：权重/数据/结果都在其下
MODEL = os.path.join(ROOT, "models/sd15")
OUT = os.path.join(ROOT, "out")
os.makedirs(OUT, exist_ok=True)
PROMPT = "a photo of an astronaut riding a horse on the moon, highly detailed"
NEG = "blurry, low quality, watermark"
SEED = 42


def load():
    t = time.time()
    pipe = StableDiffusionPipeline.from_pretrained(
        MODEL, torch_dtype=torch.float16, safety_checker=None,
        feature_extractor=None, requires_safety_checker=False, local_files_only=True,
    ).to("cuda")
    # UNet 半精度 + 关闭安全检查器后显存约 3.5~4GB；不够时再加 attention slicing
    print(f"[load] {time.time()-t:.1f}s, VRAM {torch.cuda.max_memory_allocated()/1e9:.2f}GB")
    return pipe


def gen(pipe, prompt=PROMPT, cfg=7.0, steps=25, seed=SEED, h=512, w=512):
    g = torch.Generator("cuda").manual_seed(seed)
    t = time.time()
    out = pipe(prompt=prompt, negative_prompt=NEG, guidance_scale=cfg,
               num_inference_steps=steps, generator=g, height=h, width=w)
    return out.images[0], time.time() - t


def exp_samplers(pipe):
    scheds = {
        "DDIM": DDIMScheduler,
        "Euler": EulerDiscreteScheduler,
        "DPM++": DPMSolverMultistepScheduler,
    }
    imgs, rows = [], []
    for name, cls in scheds.items():
        pipe.scheduler = cls.from_config(pipe.scheduler.config)
        img, dt = gen(pipe, steps=25)
        img.save(f"{OUT}/sampler_{name}.png")
        imgs.append(img)
        rows.append(f"{name}: {dt:.2f}s @ 25 steps")
        print("[sampler]", rows[-1], flush=True)
    make_image_grid(imgs, 1, 3).save(f"{OUT}/01_samplers.png")
    open(f"{OUT}/01_samplers.txt", "w").write("\n".join(rows))


def exp_cfg(pipe):
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    imgs, rows = [], []
    for cfg in [3.0, 7.0, 12.0]:
        img, dt = gen(pipe, cfg=cfg, steps=25)
        img.save(f"{OUT}/cfg_{cfg}.png")
        imgs.append(img)
        rows.append(f"cfg={cfg}: {dt:.2f}s")
        print("[cfg]", rows[-1], flush=True)
    make_image_grid(imgs, 1, 3).save(f"{OUT}/02_cfg.png")
    open(f"{OUT}/02_cfg.txt", "w").write("\n".join(rows))


def exp_vae(pipe, img_path=None):
    """512x512x3 -> 4x64x64 -> 512x512x3，量化 LDM 的压缩率与重建代价。"""
    vae = pipe.vae.eval()
    img = Image.open(img_path or f"{OUT}/sampler_DDIM.png").convert("RGB").resize((512, 512))
    x = torch.from_numpy(__import__("numpy").array(img)).float() / 127.5 - 1.0
    x = x.permute(2, 0, 1)[None].to("cuda", torch.float16)

    with torch.no_grad():
        lat = vae.encode(x).latent_dist.sample() * vae.config.scaling_factor
        rec = vae.decode(lat / vae.config.scaling_factor).sample

    mse = torch.nn.functional.mse_loss(rec.clamp(-1, 1), x).item()
    psnr = 10 * torch.log10(torch.tensor(4.0 / mse)).item()
    print(f"[vae] {tuple(x.shape)} -> {tuple(lat.shape)}  (压缩 {x[0].numel()/lat[0].numel():.1f}x)  "
          f"MSE {mse:.5f}  PSNR {psnr:.2f}dB")

    # latent 前 3 个通道可视化（4 通道里 4 个都存了信息，这里只是方便肉眼看）
    vis = lat[0, :3].float().cpu()
    vis = (vis - vis.min()) / (vis.max() - vis.min())
    Image.fromarray((vis.permute(1, 2, 0).numpy() * 255).astype("uint8")).resize(
        (256, 256), Image.NEAREST).save(f"{OUT}/03_latent_4x64x64.png")
    rec_img = Image.fromarray(
        ((rec[0].clamp(-1, 1).float().cpu().permute(1, 2, 0).numpy() + 1) * 127.5).astype("uint8"))
    make_image_grid([img, rec_img], 1, 2).save(f"{OUT}/03_vae_roundtrip.png")
    open(f"{OUT}/03_vae.txt", "w").write(
        f"latent shape: {tuple(lat.shape)}\ncompression: {x[0].numel()/lat[0].numel():.1f}x\n"
        f"MSE: {mse:.6f}\nPSNR: {psnr:.2f} dB\n"
        f"latent 每通道 mean/std: "
        + str([(round(lat[0, c].mean().item(), 3), round(lat[0, c].std().item(), 3)) for c in range(4)]))


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    pipe = load()
    if which in ("1", "all"):
        exp_samplers(pipe)
    if which in ("2", "all"):
        exp_cfg(pipe)
    if which in ("3", "all"):
        exp_vae(pipe)
    print("done ->", OUT)
