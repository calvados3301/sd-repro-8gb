"""多线程分块下载单文件（对限速的源能提速 10-30 倍）
用法: python dl_multi.py <URL> <输出路径> [线程数]
"""
import os, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

UA = {"User-Agent": "Mozilla/5.0"}

def total_size(url):
    for rng in ("bytes=0-0", "bytes=0-1"):
        req = urllib.request.Request(url, headers={**UA, "Range": rng})
        with urllib.request.urlopen(req, timeout=60) as r:
            cr = r.headers.get("Content-Range")
            if cr and "/" in cr:
                return int(cr.split("/")[-1])
            cl = r.headers.get("Content-Length")
            if cl and int(cl) > 2:
                return int(cl)
    raise RuntimeError("无法获取文件大小")

def get(url, s, e, dest, tries=4):
    for a in range(tries):
        try:
            req = urllib.request.Request(url, headers={**UA, "Range": f"bytes={s}-{e}"})
            with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
                while (b := r.read(1 << 16)):
                    f.write(b)
            if os.path.getsize(dest) == e - s + 1:
                return
        except Exception as ex:
            if a == tries - 1:
                raise RuntimeError(f"{dest}: {ex}")
            time.sleep(2 * (a + 1))

def main():
    url, out = sys.argv[1], os.path.expanduser(sys.argv[2])
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    total = total_size(url)
    step = -(-total // n)
    spans = [(s, min(s + step, total) - 1) for s in range(0, total, step)]
    tmp = out + ".parts"; os.makedirs(tmp, exist_ok=True)
    t0 = time.time()
    with ThreadPoolExecutor(n) as ex:
        list(ex.map(lambda sp: get(url, sp[0], sp[1], f"{tmp}/{sp[0]}"), spans))
    with open(out, "wb") as f:
        for s, _ in spans:
            with open(f"{tmp}/{s}", "rb") as g:
                f.write(g.read())
    import shutil; shutil.rmtree(tmp)
    dt = time.time() - t0
    print(f"{total/1e6:.0f}MB in {dt:.0f}s ({total/1e6/max(dt,1e-9):.2f}MB/s) -> {out}", flush=True)

main()
