"""用官方 DiT 代码（models.py + diffusion/）在本地小数据集上训练 DiT-S/2，
并做论文 §3.2 的核心消融：adaLN-Zero 零初始化 vs 随机初始化。

数据: <repo>/data/butterflies (1000 张)，降到 32x32，无条件生成
模型: DiT-S/2 (33M 参数, hidden 384, depth 12, patch 2)
用法: python dit_train.py --init zero|random --steps 1500 --tag zero
"""
import os, sys, time, math, argparse, csv, copy
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/dit_src")
from models import DiT                                  # 官方模型
from diffusion import create_diffusion                   # 官方扩散过程

ROOT = os.path.dirname(os.path.abspath(__file__))   # 仓库根目录：权重/数据/结果都在其下
OUT = os.path.join(ROOT, "out")
DATA = os.path.join(ROOT, "data/butterflies")
IMG = 32
NUM_CLASSES = 1        # 无条件


class ImgFolder(Dataset):
    def __init__(self, root, size):
        self.files = sorted(f for f in os.listdir(root) if f.endswith(".jpg"))
        self.tf = transforms.Compose([
            transforms.Resize(size + 8, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(size),
            transforms.ToTensor(),
            transforms.Normalize([0.5] * 3, [0.5] * 3),      # -> [-1, 1]
        ])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        return self.tf(Image.open(os.path.join(DATA, self.files[i])).convert("RGB"))


def build_model(init):
    m = DiT(input_size=IMG, patch_size=2, in_channels=3, hidden_size=384, depth=12,
            num_heads=6, learn_sigma=False, num_classes=NUM_CLASSES)
    if init == "random":
        # 消融: 把 adaLN-Zero 的零初始化改回普通随机初始化（其余完全相同）
        n = 0
        for blk in m.blocks:
            for lin in blk.adaLN_modulation[-1:]:
                lin.reset_parameters(); n += 1
        for lin in m.final_layer.adaLN_modulation[-1:]:
            lin.reset_parameters(); n += 1
        print(f"[ablation] {n} 个 adaLN 线性层改回随机初始化", flush=True)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default="zero", choices=["zero", "random"])
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    tag = args.tag or args.init

    torch.manual_seed(0); np.random.seed(0)
    dev = "cuda"
    ds = ImgFolder(DATA, IMG)
    dl = DataLoader(ds, batch_size=args.bs, shuffle=True, drop_last=True, num_workers=4,
                    pin_memory=True, persistent_workers=True)
    print(f"[data] {len(ds)} 张 {IMG}x{IMG}", flush=True)

    model = build_model(args.init).to(dev)
    n_par = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[model] DiT-S/2 {n_par:.1f}M 参数, init={args.init}", flush=True)

    diffusion = create_diffusion(timestep_respacing="", learn_sigma=False)  # 训练用 1000 步
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)

    log = []
    it = iter(dl)
    t_start = time.time()
    for step in range(1, args.steps + 1):
        try:
            x = next(it)
        except StopIteration:
            it = iter(dl); x = next(it)
        x = x.to(dev, non_blocking=True)
        t = torch.randint(0, 1000, (x.shape[0],), device=dev)
        y = torch.zeros(x.shape[0], dtype=torch.long, device=dev)   # 无条件
        loss = diffusion.training_losses(model, x, t, dict(y=y))["loss"].mean()

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.mul_(0.999).add_(pm.detach(), alpha=0.001)
            for be, bm in zip(ema.buffers(), model.buffers()):
                be.copy_(bm)

        if step % 50 == 0 or step == 1:
            sps = step / (time.time() - t_start)
            eta = (args.steps - step) / sps
            log.append((step, float(loss), sps))
            print(f"step {step:5d}/{args.steps}  loss {loss.item():.4f}  "
                  f"{sps:.1f} it/s  ETA {eta/60:.1f}min  "
                  f"VRAM {torch.cuda.max_memory_allocated()/1e9:.1f}GB", flush=True)

    torch.save({"model": ema.state_dict(), "init": args.init}, f"{OUT}/dit_s2_{tag}.pt")

    # 采样: EMA 权重，50 步 DDIM
    print("[sample] 生成 8 张 ...", flush=True)
    diffusion_s = create_diffusion(timestep_respacing="50", learn_sigma=False)
    with torch.no_grad():
        samples = diffusion_s.p_sample_loop(
            ema.forward, (8, 3, IMG, IMG),
            model_kwargs=dict(y=torch.zeros(8, dtype=torch.long, device=dev)),
            progress=False, device=dev, clip_denoised=False)
    samples = ((samples.clamp(-1, 1) + 1) * 127.5).cpu().permute(0, 2, 3, 1).numpy().astype("uint8")
    grid = Image.new("RGB", (IMG * 8, IMG))
    for i in range(8):
        grid.paste(Image.fromarray(samples[i]), (i * IMG, 0))
    grid.resize((IMG * 8 * 3, IMG * 3), Image.NEAREST).save(f"{OUT}/11_dit_s2_{tag}.png")

    with open(f"{OUT}/dit_s2_{tag}_loss.csv", "w", newline="") as f:
        csv.writer(f).writerows(log)
    print(f"[done] {args.steps} 步 {(time.time()-t_start)/60:.1f} 分钟 -> {OUT}/11_dit_s2_{tag}.png",
          flush=True)


if __name__ == "__main__":
    main()
