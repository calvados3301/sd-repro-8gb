"""语义缓存端到端评测：真 LLM（Qwen2.5-0.5B-Instruct）+ 4 种策略对比
  0) 无缓存      —— 每个问题都真调 LLM
  1) 精确匹配    —— 字符串相同才命中
  2) 语义缓存    —— cosine distance <= T
  3) 语义缓存 + 小模型复核 —— 命中后再让 LLM 判一次"是不是同一个问题"（只花 ~5 token）

指标：命中率 / 误命中率 / 答案正确率 / 平均延迟 / 生成 token 数（≈成本）
跑法：python cache_e2e.py            （CPU 推理，GPU 让给训练）
"""
import os, time, json
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = os.path.dirname(os.path.abspath(__file__))   # 仓库根目录：权重/数据/结果都在其下
LLM = os.path.join(ROOT, "models/qwen05")
OUT = os.path.join(ROOT, "out")
EMB_MODEL = os.environ.get("EMB_MODEL", "BAAI/bge-small-zh-v1.5")
THRESH = float(os.environ.get("THRESH", 0.15))
os.makedirs(OUT, exist_ok=True)

CACHE = [
    ("怎么申请退款", "在订单详情页点【申请退款】，填写原因后 1 个工作日内审核。"),
    ("退款多久到账", "审核通过后退回原支付渠道，微信/支付宝 1-3 天，银行卡 3-7 天。"),
    ("怎么修改收货地址", "发货前可在订单详情页自助修改；已发货请联系快递改派。"),
    ("我的订单发货了吗", "订单详情页查看物流状态，或点【催发货】联系商家。"),
    ("支持开发票吗", "支持电子发票，下单时勾选【需要发票】填写抬头即可。"),
    ("怎么取消订单", "未发货订单可直接取消并全额退款；已发货需拒收。"),
    ("忘记密码怎么办", "登录页点【忘记密码】，用绑定手机号接收验证码重置。"),
    ("会员怎么续费", "我的-会员中心-续费，可开通自动续费享 9 折。"),
    ("可以换货吗", "7 天内不影响二次销售可换货，在订单详情页提交换货申请。"),
    ("还有优惠券吗", "优惠券中心每日 10 点更新，会员额外 9 折券。"),
    ("运费怎么算", "满 99 包邮，偏远地区加收 12 元，生鲜另计冷链费。"),
    ("怎么联系人工客服", "App 内【我的-在线客服】输入“转人工”，9:00-21:00 在线。"),
    ("支持哪些支付方式", "支持微信、支付宝、银联云闪付，暂不支持货到付款。"),
    ("商品有质量问题怎么办", "拍照上传申请售后，审核后可免费换新或全额退款。"),
    ("怎么注销账号", "我的-设置-账号安全-注销账号，注销后数据不可恢复。"),
]
# (改写, 正确命中下标, 类别)
TESTS = [
    ("退款申请流程是什么样的", 0, "pos"), ("我想退钱，怎么操作", 0, "pos"),
    ("退的钱什么时候到账", 1, "pos"), ("退款要几天才能收到", 1, "pos"),
    ("收货地址填错了怎么改", 2, "pos"), ("能改一下收件地址吗", 2, "pos"),
    ("我买的东西发出了没有", 3, "pos"), ("订单现在到哪了", 3, "pos"),
    ("能开个电子发票不", 4, "pos"), ("发票怎么弄", 4, "pos"),
    ("不想要了怎么撤单", 5, "pos"), ("订单还能取消吗", 5, "pos"),
    ("密码忘了咋整", 6, "pos"), ("登录密码记不住了", 6, "pos"),
    ("会员到期了怎么继续", 7, "pos"), ("续费入口在哪", 7, "pos"),
    ("买错了能换一个吗", 8, "pos"), ("换货流程", 8, "pos"),
    ("有没有满减券可以领", 9, "pos"), ("优惠活动有哪些", 9, "pos"),
    ("快递费多少", 10, "pos"), ("包邮门槛是多少", 10, "pos"),
    ("如何找真人客服", 11, "pos"), ("客服怎么联系", 11, "pos"),
    ("能用支付宝吗", 12, "pos"), ("付款可以用花呗吗", 12, "pos"),
    ("收到的货有瑕疵怎么办", 13, "pos"), ("商品破损了怎么处理", 13, "pos"),
    ("不想用了怎么删除账号", 14, "pos"), ("账号可以永久注销吗", 14, "pos"),
    ("怎么申请退货", -1, "neg"), ("退款失败是什么原因", -1, "neg"),
    ("怎么修改绑定手机号", -1, "neg"), ("我的订单被取消了吗", -1, "neg"),
    ("取消订单会扣手续费吗", -1, "neg"), ("忘记支付密码怎么办", -1, "neg"),
    ("会员可以开自动续费吗", -1, "neg"), ("换货要运费吗", -1, "neg"),
    ("优惠券过期了能补吗", -1, "neg"), ("运费险怎么理赔", -1, "neg"),
    ("客服电话是多少", -1, "neg"), ("支持对公转账吗", -1, "neg"),
    ("质量问题可以索赔吗", -1, "neg"), ("注销后还能重新注册吗", -1, "neg"),
    ("你们公司招人吗", -1, "neg"),
]


def _ids(tok, msgs):
    """transformers 4.x 返回 tensor，5.x 返回 BatchEncoding，统一成 input_ids"""
    out = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
    return out["input_ids"] if hasattr(out, "keys") else out


def load_llm():
    tok = AutoTokenizer.from_pretrained(LLM)
    model = AutoModelForCausalLM.from_pretrained(LLM, torch_dtype=torch.float32).to("cpu").eval()
    return tok, model


@torch.no_grad()
def ask(tok, model, question):
    msgs = [{"role": "system", "content": "你是电商客服，回答简洁，50 字以内。"},
            {"role": "user", "content": question}]
    ids = _ids(tok, msgs)
    t0 = time.time()
    out = model.generate(ids, max_new_tokens=64, do_sample=False,
                         pad_token_id=tok.pad_token_id or tok.eos_token_id)
    dt = time.time() - t0
    n_new = out.shape[1] - ids.shape[1]
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True), dt, n_new


@torch.no_grad()
def verify(tok, model, q1, q2):
    """小模型复核: 两个问题问的是不是同一件事（只生成几个 token）"""
    msgs = [{"role": "system", "content": "判断两个用户问题是否在问同一件事。只输出一个字：是 或 否。"},
            {"role": "user", "content": f"问题A：{q1}\n问题B：{q2}\n同一件事吗？"}]
    ids = _ids(tok, msgs)
    out = model.generate(ids, max_new_tokens=4, do_sample=False,
                         pad_token_id=tok.pad_token_id or tok.eos_token_id)
    txt = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
    return ("是" in txt[:3]), out.shape[1] - ids.shape[1]


def main():
    from sentence_transformers import SentenceTransformer
    st = SentenceTransformer(EMB_MODEL)
    CQ = [c[0] for c in CACHE]
    CM = st.encode(CQ, normalize_embeddings=True, convert_to_numpy=True)

    tok, model = load_llm()
    print("[llm] Qwen2.5-0.5B-Instruct 已加载 (CPU)", flush=True)

    strategies = ["nocache", "exact", "semantic", "semantic+verify"]
    judge_log = []
    res = {s: dict(correct=0, hit_pos=0, hit_neg=0, gen_tokens=0, lat=[]) for s in strategies}

    for i, (q, gt, kind) in enumerate(TESTS):
        v = st.encode([q], normalize_embeddings=True, convert_to_numpy=True)[0]
        d = 1.0 - CM @ v
        j = int(np.argmin(d)); dist = float(d[j])

        for s in strategies:
            t0 = time.time()
            hit = False; ans = None; ntok = 0
            if s == "nocache":
                pass
            elif s == "exact":
                hit = q in CQ
            elif s == "semantic":
                hit = dist <= THRESH
            else:  # semantic+verify
                if dist <= THRESH:
                    ok, vtok = verify(tok, model, q, CQ[j])
                    ntok += vtok
                    hit = ok
                    judge_log.append((kind, dist, ok))
            if hit:
                ans = CACHE[j][1]
            else:
                ans, gdt, gtok = ask(tok, model, q)
                ntok += gtok
            dt = time.time() - t0

            # 正确性: 返回给用户的答案是否真的是这个问题的答案
            #   pos: 命中且命中对了 -> 对；没命中则 LLM 现答 -> 也对（只是贵）
            #   neg: 一旦命中就是用别的答案回答 -> 错
            if kind == "pos":
                correct = (not hit) or (j == gt)
            else:
                correct = not hit
            res[s]["correct"] += int(correct)
            if kind == "pos":
                res[s]["hit_pos"] += int(hit)
            else:
                res[s]["hit_neg"] += int(hit)
            res[s]["gen_tokens"] += ntok
            res[s]["lat"].append(dt * 1000)

        if i % 10 == 0:
            print(f"  [{i+1}/{len(TESTS)}] {q}  dist={dist:.3f} -> #{j} ({CQ[j]})", flush=True)

    pos_n = sum(1 for _, _, k in TESTS if k == "pos")
    neg_n = len(TESTS) - pos_n
    rows = []
    print(f"\n阈值 T={THRESH}  |  {len(TESTS)} 条查询（{pos_n} 改写 + {neg_n} 陷阱）\n")
    hdr = f"{'策略':<18}{'改写命中':>9}{'陷阱误命中':>11}{'答案正确率':>11}{'平均延迟':>10}{'生成token':>10}"
    print(hdr); print("-" * len(hdr))
    for s in strategies:
        r = res[s]
        hp = r["hit_pos"] / pos_n
        hn = r["hit_neg"] / neg_n
        acc = r["correct"] / len(TESTS)
        lat = float(np.mean(r["lat"]))
        rows.append({"strategy": s, "hit_pos": hp, "false_hit_neg": hn,
                     "answer_acc": acc, "avg_latency_ms": lat, "gen_tokens": r["gen_tokens"]})
        print(f"{s:<18}{hp*100:>8.0f}%{hn*100:>10.0f}%{acc*100:>10.0f}%{lat:>9.0f}ms{r['gen_tokens']:>10d}")

    if judge_log:
        yes = sum(1 for _, _, o in judge_log if o)
        trap_yes = sum(1 for k, _, o in judge_log if k == "neg" and o)
        trap_n = sum(1 for k, _, _ in judge_log if k == "neg")
        print(f"\n[复核] 共判 {len(judge_log)} 次，判\"是\" {yes} 次；"
              f"其中陷阱被判错 {trap_yes}/{trap_n} 次"
              f" -> 复核准确率 {(1-trap_yes/max(trap_n,1))*100:.0f}%")
    json.dump(rows, open(f"{OUT}/cache_e2e.json", "w"), ensure_ascii=False, indent=2)
    print(f"\n-> {OUT}/cache_e2e.json")


if __name__ == "__main__":
    main()
