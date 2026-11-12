"""ModelScope 多线程分块下载 SD1.5 diffusers 目录（可断点续传）。
用法: python fetch.py
"""
import os, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

REPO = "AI-ModelScope/stable-diffusion-v1-5"
BASE = f"https://www.modelscope.cn/models/{REPO}/resolve/master"
ROOT = os.path.dirname(os.path.abspath(__file__))   # 仓库根目录：权重/数据/结果都在其下
OUT = os.path.join(ROOT, "models/sd15")
FILES = [
    "model_index.json",
    "scheduler/scheduler_config.json",
    "tokenizer/tokenizer_config.json",
    "tokenizer/special_tokens_map.json",
    "tokenizer/vocab.json",
    "tokenizer/merges.txt",
    "text_encoder/config.json",
    "text_encoder/model.safetensors",
    "unet/config.json",
    "unet/diffusion_pytorch_model.safetensors",
    "vae/config.json",
    "vae/diffusion_pytorch_model.safetensors",
]

WORKERS = 8
CHUNK = 8 * 1024 * 1024


def url_of(rel):
    return f"{BASE}/{rel}"


def size_of(rel):
    """用 Range: bytes=0-0 拿 Content-Range 里的总长度；拿不到就返回 -1（走单连接）。"""
    req = urllib.request.Request(url_of(rel), headers={"Range": "bytes=0-0", "User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        cr = r.headers.get("Content-Range")
        if cr and "/" in cr:
            return int(cr.split("/")[-1])
        cl = r.headers.get("Content-Length")
        if cl:
            return int(cl)
    return -1


def get_range(url, start, end, dest, tries=4):
    for a in range(tries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}", "User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
                while True:
                    b = r.read(1 << 16)
                    if not b:
                        break
                    f.write(b)
            if os.path.getsize(dest) == end - start + 1:
                return
        except Exception as e:
            if a == tries - 1:
                raise RuntimeError(f"{dest}: {e}")
            time.sleep(2 * (a + 1))


def fetch(rel):
    dst = os.path.join(OUT, rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    total = size_of(rel)
    if os.path.exists(dst) and (total < 0 or os.path.getsize(dst) == total):
        print(f"[skip] {rel}", flush=True)
        return
    if total < 0:  # 长度未知 -> 直接整体下载
        t0 = time.time()
        urllib.request.urlretrieve(url_of(rel), dst)
        print(f"[ok] {rel}  {os.path.getsize(dst)/1e6:.2f}MB  {time.time()-t0:.0f}s", flush=True)
        return
    tmpdir = dst + ".parts"
    os.makedirs(tmpdir, exist_ok=True)
    spans = [(s, min(s + CHUNK, total) - 1) for s in range(0, total, CHUNK)]
    t0 = time.time()
    with ThreadPoolExecutor(WORKERS) as ex:
        list(ex.map(lambda sp: get_range(url_of(rel), sp[0], sp[1], f"{tmpdir}/{sp[0]}"), spans))
    with open(dst, "wb") as out:
        for s, _ in spans:
            with open(f"{tmpdir}/{s}", "rb") as f:
                out.write(f.read())
    import shutil
    shutil.rmtree(tmpdir)
    dt = time.time() - t0
    print(f"[ok] {rel}  {total/1e6:.0f}MB  {dt:.0f}s  {total/1e6/max(dt,1e-9):.2f}MB/s", flush=True)


if __name__ == "__main__":
    # 用法: python fetch.py                     # 默认下 SD1.5
    #       python fetch.py <BASE> <OUT> <f1> <f2> ...   # 任意仓库
    if len(sys.argv) > 3:
        BASE, OUT, FILES = sys.argv[1].rstrip("/"), os.path.expanduser(sys.argv[2]), sys.argv[3:]
    t0 = time.time()
    for rel in FILES:
        fetch(rel)
    print(f"全部完成, 用时 {(time.time()-t0)/60:.1f} 分钟 -> {OUT}", flush=True)
