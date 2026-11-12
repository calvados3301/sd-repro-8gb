"""LoRA 前后对比：base SD1.5 vs +butterfly LoRA(scale 0.6 / 1.0)
用法: python sd_lora_eval.py
"""
import os, torch
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
from diffusers.utils import make_image_grid

ROOT = os.path.dirname(os.path.abspath(__file__))   # 仓库根目录：权重/数据/结果都在其下
MODEL = os.path.join(ROOT, "models/sd15")
LORA = os.path.join(ROOT, "lora-butterfly")
OUT = os.path.join(ROOT, "out")
NEG = "blurry, low quality, watermark"

PROMPTS = [
    "a photo of a Monarch butterfly",
    "a photo of a Blue Morpho butterfly on a green leaf",
]

pipe = StableDiffusionPipeline.from_pretrained(
    MODEL, torch_dtype=torch.float16, safety_checker=None,
    feature_extractor=None, requires_safety_checker=False, local_files_only=True,
).to("cuda")
pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)

def run(tag):
    rows = []
    for p in PROMPTS:
        g = torch.Generator("cuda").manual_seed(123)
        img = pipe(prompt=p, negative_prompt=NEG, guidance_scale=7,
                   num_inference_steps=30, generator=g).images[0]
        img.save(f"{OUT}/lora_{tag}_{len(rows)}.png")
        rows.append(img)
    return rows

# 1) base
base = run("base")

# 2) + LoRA，两个强度（只加载一次权重，用 adapter_weights 调强度）
pipe.load_lora_weights(LORA, weight_name="pytorch_lora_weights.safetensors", adapter_name="bfly")
outs = {"base": base}
for scale in [0.6, 1.0]:
    pipe.set_adapters(["bfly"], adapter_weights=[scale])
    outs[f"lora{scale}"] = run(f"lora{scale}")
    print(f"[ok] LoRA scale={scale}", flush=True)

# 拼图: 每行一个 prompt，每列一种配置
grid = []
for i in range(len(PROMPTS)):
    grid += [outs["base"][i], outs["lora0.6"][i], outs["lora1.0"][i]]
make_image_grid(grid, len(PROMPTS), 3).save(f"{OUT}/06_lora_compare.png")
open(f"{OUT}/06_lora.txt", "w").write(
    "列: base | lora@0.6 | lora@1.0\n" + "\n".join(f"行{i+1}: {p}" for i, p in enumerate(PROMPTS)))
print("done ->", OUT)
