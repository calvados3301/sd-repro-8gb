"""DiT-XL/2 LoRA 微调（论文没有给 finetune 脚本，这是"改论文代码"的实际形态）
  - 冻结 DiT-XL/2 全部权重，只在注意力 qkv/proj 上挂 LoRA
  - 数据: 本地 1000 张蝴蝶图 -> VAE 压到 4x32x32 latent 后缓存
  - 采样: 用 diffusers DiTPipeline 直接出 256x256
用法: python dit_finetune.py --steps 400
"""
import os, time, argparse
import torch, torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from diffusers import DiTTransformer2DModel, AutoencoderKL, DiTPipeline, DDPMScheduler
from diffusers.utils import make_image_grid
from peft import LoraConfig, get_peft_model

ROOT = os.path.dirname(os.path.abspath(__file__))   # 仓库根目录：权重/数据/结果都在其下
DIT = os.path.join(ROOT, "models/dit")
DATA = os.path.join(ROOT, "data/butterflies")
OUT = os.path.join(ROOT, "out")
CLS = 207           # 固定用 "golden retriever" 这个类别 token 当占位条件


class Folder(Dataset):
    def __init__(self, root, size=256):
        self.files = sorted(f for f in os.listdir(root) if f.endswith(".jpg"))
        self.tf = transforms.Compose([
            transforms.Resize(size, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(size), transforms.ToTensor(),
            transforms.Normalize([0.5] * 3, [0.5] * 3),
        ])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        return self.tf(Image.open(os.path.join(DATA, self.files[i])).convert("RGB"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--random-class", action="store_true")
    args = ap.parse_args()
    dev = "cuda"
    torch.manual_seed(0)

    vae = AutoencoderKL.from_pretrained(f"{DIT}/vae", torch_dtype=torch.float16, local_files_only=True).to(dev).eval()
    tf = DiTTransformer2DModel.from_pretrained(f"{DIT}/transformer", torch_dtype=torch.float16, local_files_only=True)
    cfg = tf.config
    print(f"[model] DiT-XL/2  {sum(p.numel() for p in tf.parameters())/1e6:.0f}M 参数, "
          f"{cfg.num_layers} 层, hidden {cfg.num_attention_heads}x{cfg.attention_head_dim}", flush=True)

    # ---- 1) 预编码 latent（只做一次，省显存也省时间）----
    ds = Folder(DATA)
    lat = []
    with torch.no_grad():
        for i in range(len(ds)):
            x = ds[i][None].to(dev, torch.float16)
            lat.append(vae.encode(x).latent_dist.sample() * vae.config.scaling_factor)
    lat = torch.cat(lat, dim=0)          # [N,1,4,32,32] -> [N,4,32,32]
    print(f"[data] {len(ds)} 张 -> latent {tuple(lat.shape)}, {lat.numel()*2/1e6:.1f}MB", flush=True)

    # ---- 2) LoRA ----
    lcfg = LoraConfig(r=args.rank, lora_alpha=args.rank, lora_dropout=0.0,
                      target_modules=["qkv", "proj", "fc1", "fc2"], bias="none")
    tf = get_peft_model(tf, lcfg)
    tf.to(dev).train()
    tf.print_trainable_parameters()
    tf.enable_gradient_checkpointing() if hasattr(tf, "enable_gradient_checkpointing") else None

    # ---- 3) 训练（DDPM 线性 beta，与 checkpoint 一致）----
    sch = DDPMScheduler(num_train_timesteps=1000, beta_start=0.0001, beta_end=0.02,
                        beta_schedule="linear")
    ab = sch.alphas_cumprod.to(dev, torch.float16)   # 必须跟 latent 同 dtype，否则 conv 报类型错
    opt = torch.optim.AdamW([p for p in tf.parameters() if p.requires_grad], lr=args.lr)

    dl = DataLoader(lat, batch_size=args.bs, shuffle=True, drop_last=True)
    it = iter(dl); t0 = time.time(); losses = []
    for step in range(1, args.steps + 1):
        try:
            x0 = next(it)
        except StopIteration:
            it = iter(dl); x0 = next(it)
        t = torch.randint(0, 1000, (x0.shape[0],), device=dev)
        eps = torch.randn_like(x0)
        a = ab[t][:, None, None, None]
        xt = a.sqrt() * x0 + (1 - a).sqrt() * eps
        # DiT-XL 输出 8 通道（eps + 方差），只用前 4 通道算 eps 的 MSE（与 DiTPipeline 一致）
        y = (torch.randint(0, 1000, (x0.shape[0],), device=dev) if args.random_class
             else torch.full((x0.shape[0],), CLS, device=dev))
        out = tf(xt, timestep=t, class_labels=y).sample[:, :x0.shape[1]]
        loss = F.mse_loss(out.float(), eps.float())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(loss.item())
        if step % 50 == 0 or step == 1:
            print(f"step {step:4d}/{args.steps} loss {loss.item():.4f} "
                  f"{step/(time.time()-t0):.2f} it/s VRAM {torch.cuda.max_memory_allocated()/1e9:.1f}GB "
                  f"ETA {(args.steps-step)/(step/(time.time()-t0))/60:.1f}min", flush=True)

    suffix = "_rc" if args.random_class else ""
    tf.save_pretrained(f"{OUT}/dit_lora_butterfly{suffix}")
    print(f"[save] {OUT}/dit_lora_butterfly", flush=True)

    # ---- 4) 采样：base vs +LoRA ----
    from diffusers import DDIMScheduler
    from peft import PeftModel
    sched = DDIMScheduler.from_pretrained(f"{DIT}/scheduler", local_files_only=True)

    def make_pipe(transformer):
        return DiTPipeline(vae=vae, transformer=transformer, scheduler=sched).to(dev)

    base_tf = DiTTransformer2DModel.from_pretrained(f"{DIT}/transformer",
                                                   torch_dtype=torch.float16, local_files_only=True)
    g = torch.Generator("cuda").manual_seed(0)
    base = make_pipe(base_tf)(class_labels=[CLS] * 4, num_inference_steps=50,
                              guidance_scale=4.0, generator=g).images
    base_grid = make_image_grid(base, 1, 4)
    base_grid.save(f"{OUT}/12_dit_ft_base.png")

    tuned_tf = PeftModel.from_pretrained(
        DiTTransformer2DModel.from_pretrained(f"{DIT}/transformer",
                                              torch_dtype=torch.float16, local_files_only=True),
        f"{OUT}/dit_lora_butterfly" + ("_rc" if args.random_class else ""))
    g = torch.Generator("cuda").manual_seed(0)
    tuned = make_pipe(tuned_tf)(class_labels=[CLS] * 4, num_inference_steps=50,
                                guidance_scale=4.0, generator=g).images
    tuned_grid = make_image_grid(tuned, 1, 4)
    tuned_grid.save(f"{OUT}/13_dit_ft_lora.png")

    top = Image.new("RGB", (1024, 512))
    top.paste(base_grid.resize((1024, 256)), (0, 0))
    top.paste(tuned_grid.resize((1024, 256)), (0, 256))
    top.save(f"{OUT}/13_dit_finetune_compare.png")
    print("[done] 上=base 下=LoRA微调", flush=True)


if __name__ == "__main__":
    main()
