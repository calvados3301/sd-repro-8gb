"""img2img + 中文 prompt 测试（不需要新模型，复用 SD1.5）
  1) strength 扫描: 0.2 / 0.5 / 0.8  —— strength 就是 DDIM 从第几步开始（加噪比例）
  2) 中英文 prompt 对比 —— 验证 SD1.5 的 CLIP 文本编码器只认英文
用法: python sd_edit.py
"""
import os, torch
from diffusers import StableDiffusionImg2ImgPipeline, DPMSolverMultistepScheduler
from diffusers.utils import make_image_grid
from PIL import Image

ROOT = os.path.dirname(os.path.abspath(__file__))   # 仓库根目录：权重/数据/结果都在其下
MODEL = os.path.join(ROOT, "models/sd15")
OUT = os.path.join(ROOT, "out")
SRC = f"{OUT}/sampler_DDIM.png"          # 上一步生成的宇航员图
os.makedirs(OUT, exist_ok=True)
NEG = "blurry, low quality, watermark"

pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
    MODEL, torch_dtype=torch.float16, safety_checker=None,
    feature_extractor=None, requires_safety_checker=False, local_files_only=True,
).to("cuda")
pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)

init = Image.open(SRC).convert("RGB").resize((512, 512))
PROMPT = "a cyberpunk astronaut riding a horse, neon city, night, rain"

# --- 1) strength 扫描: 0 完全不变, 1 完全重新生成 ---
imgs = [init]
names = ["original (strength=0)"]
for s in [0.2, 0.5, 0.8]:
    torch.cuda.empty_cache()
    g = torch.Generator("cuda").manual_seed(42)
    img = pipe(prompt=PROMPT, negative_prompt=NEG, image=init, strength=s,
               guidance_scale=7.5, num_inference_steps=30, generator=g).images[0]
    img.save(f"{OUT}/edit_strength_{s}.png")
    imgs.append(img)
    names.append(f"strength={s}")
    print(f"[strength] {s}  peak {torch.cuda.max_memory_allocated()/1e9:.2f}GB", flush=True)
make_image_grid(imgs, 1, 4).save(f"{OUT}/04_strength.png")
open(f"{OUT}/04_strength.txt", "w").write(" | ".join(names))

# --- 2) 中英文 prompt 对比 ---
zh = "一只在月球上骑马的宇航员，高清细节"
en = "a photo of an astronaut riding a horse on the moon, highly detailed"
torch.cuda.empty_cache()
pair = []
for lang, p in [("zh", zh), ("en", en)]:
    g = torch.Generator("cuda").manual_seed(7)
    img = pipe(prompt=p, negative_prompt=NEG, image=init, strength=0.9,
               guidance_scale=7.5, num_inference_steps=30, generator=g).images[0]
    img.save(f"{OUT}/lang_{lang}.png")
    pair.append(img)
    print(f"[lang] {lang} done", flush=True)
make_image_grid(pair, 1, 2).save(f"{OUT}/05_zh_vs_en.png")
print("done ->", OUT)
