"""DiT-XL/2 256x256 推理 + 三组消融（论文 §4 的 class-conditional 采样）
  1) 多类别生成（看它是不是真的按类别生成）
  2) 步数消融: 250 vs 50
  3) CFG 消融: 1.5 / 4.0 / 8.0（DiT 论文用 w=4.0）
用法: python dit_demo.py [1|2|3|all]
"""
import os, sys, time, torch
from diffusers import DiTPipeline
from diffusers.utils import make_image_grid

ROOT = os.path.dirname(os.path.abspath(__file__))   # 仓库根目录：权重/数据/结果都在其下
MODEL = os.path.join(ROOT, "models/dit")
OUT = os.path.join(ROOT, "out")
os.makedirs(OUT, exist_ok=True)
CLASSES = ["golden retriever", "otter", "giant panda", "lighthouse"]

pipe = DiTPipeline.from_pretrained(MODEL, torch_dtype=torch.float16, local_files_only=True)
# VAE 保持 fp16（转 fp32 会与 fp16 latents 冲突；256x256 下 fp16 不会 NaN）
pipe = pipe.to("cuda")
ids = pipe.get_label_ids(CLASSES)
print("[ids]", dict(zip(CLASSES, ids)), flush=True)


def run(class_ids, steps, cfg, tag):
    g = torch.Generator("cuda").manual_seed(0)
    t = time.time()
    imgs = pipe(class_labels=class_ids, num_inference_steps=steps,
                guidance_scale=cfg, generator=g).images
    dt = time.time() - t
    for im, name in zip(imgs, [CLASSES[class_ids.index(c)] for c in class_ids]):
        im.save(f"{OUT}/dit_{tag}_{name.replace(' ', '_')}.png")
    print(f"[{tag}] steps={steps} cfg={cfg} -> {dt:.1f}s, peak "
          f"{torch.cuda.max_memory_allocated()/1e9:.2f}GB", flush=True)
    return imgs


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"

    if which in ("1", "all"):
        torch.cuda.reset_peak_memory_stats()
        imgs = run(ids, 250, 4.0, "main")
        make_image_grid(imgs, 1, 4).save(f"{OUT}/08_dit_classes.png")
        print("[1] 类别:", CLASSES)

    if which in ("2", "all"):
        torch.cuda.reset_peak_memory_stats()
        fast = run(ids, 50, 4.0, "s50")
        make_image_grid(fast, 1, 4).save(f"{OUT}/09_dit_steps50.png")

    if which in ("3", "all"):
        torch.cuda.reset_peak_memory_stats()
        for cfg in [1.5, 8.0]:
            imgs = run(ids, 250, cfg, f"cfg{cfg}")
            make_image_grid(imgs, 1, 4).save(f"{OUT}/10_dit_cfg{cfg}.png")

    print("done ->", OUT)
