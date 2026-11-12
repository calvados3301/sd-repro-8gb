"""语义缓存阈值扫描：命中率 vs 误命中率（这是语义缓存唯一真正重要的指标）

设计：
  POS  每条缓存问题的 2 种改口说法  -> 应该命中（缓存省下的钱）
  NEG  形似神不似的问题              -> 不该命中（误命中 = 给出错误答案，代价最高）
  OOD  完全不相关的问题              -> 不该命中

跑法：
  python cache_eval.py                     # 本地向量检索（numpy，与 Redis 的 cosine distance 等价）
  REDIS_URL=redis://localhost:6379 python cache_eval.py   # 换成真 Redis（redisvl SemanticCache）
"""
import os, time, csv
import numpy as np

EMB_MODEL = os.environ.get("EMB_MODEL", "BAAI/bge-small-zh-v1.5")
ROOT = os.path.dirname(os.path.abspath(__file__))   # 仓库根目录：权重/数据/结果都在其下
OUT = os.path.join(ROOT, "out")
REDIS_URL = os.environ.get("REDIS_URL")
os.makedirs(OUT, exist_ok=True)

# ---------------- 数据：客服场景（15 条缓存问题） ----------------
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

# (缓存问题的改写, 归属) —— POS
POS_PARAPHRASE = [
    ("退款申请流程是什么样的", 0), ("我想退钱，怎么操作", 0),
    ("退的钱什么时候到账", 1), ("退款要几天才能收到", 1),
    ("收货地址填错了怎么改", 2), ("能改一下收件地址吗", 2),
    ("我买的东西发出了没有", 3), ("订单现在到哪了", 3),
    ("能开个电子发票不", 4), ("发票怎么弄", 4),
    ("不想要了怎么撤单", 5), ("订单还能取消吗", 5),
    ("密码忘了咋整", 6), ("登录密码记不住了", 6),
    ("会员到期了怎么继续", 7), ("续费入口在哪", 7),
    ("买错了能换一个吗", 8), ("换货流程", 8),
    ("有没有满减券可以领", 9), ("优惠活动有哪些", 9),
    ("快递费多少", 10), ("包邮门槛是多少", 10),
    ("如何找真人客服", 11), ("客服怎么联系", 11),
    ("能用支付宝吗", 12), ("付款可以用花呗吗", 12),
    ("收到的货有瑕疵怎么办", 13), ("商品破损了怎么处理", 13),
    ("不想用了怎么删除账号", 14), ("账号可以永久注销吗", 14),
]

# 形似神不似 —— NEG（命中即答错）
NEG_TRAP = [
    "怎么申请退货",          # 退货 ≠ 退款（流程不同）
    "退款失败是什么原因",     # 是退款异常，不是到账时间
    "怎么修改绑定手机号",     # 都是"修改"但不是地址
    "我的订单被取消了吗",     # 询问状态，不是怎么取消
    "支持开发票抬头变更吗",   # 发票抬头变更，不是能不能开
    "取消订单会扣手续费吗",   # 费用问题，不是取消方法
    "忘记支付密码怎么办",     # 支付密码 ≠ 登录密码
    "会员可以开自动续费吗",   # 绑定续费，不是续费操作
    "换货要运费吗",           # 换货运费，不是能不能换
    "优惠券过期了能补吗",     # 过期补偿，不是有没有券
    "运费险怎么理赔",         # 运费险，不是运费计算
    "客服电话是多少",         # 电话渠道，不是在线客服入口
    "支持对公转账吗",         # 企业支付，不是个人支付方式
    "质量问题可以索赔吗",     # 索赔，不是售后流程
    "注销后还能重新注册吗",   # 注册，不是注销
]

OOD = ["你们公司招人吗", "今天天气怎么样", "能不能推荐一部电影"]

# ---------------- 向量化 ----------------
EMB_PREFIX = os.environ.get("EMB_PREFIX", "")
_MODEL = None

def embed(texts, query=False):
    global _MODEL
    from sentence_transformers import SentenceTransformer
    if _MODEL is None:
        _MODEL = SentenceTransformer(EMB_MODEL)
    if query and EMB_PREFIX:
        texts = [EMB_PREFIX + t for t in texts]
    return _MODEL.encode(texts, normalize_embeddings=True, batch_size=32,
                         convert_to_numpy=True, show_progress_bar=False)

# ---------------- 检索后端 ----------------
class LocalStore:
    """与 redisvl SemanticCache 等价：cosine distance 的 top-1 检索 + 阈值。"""
    def __init__(self):
        self.q = [c[0] for c in CACHE]
        self.a = [c[1] for c in CACHE]
        self.M = embed(self.q)

    def search(self, vec):
        d = 1.0 - (self.M @ vec)          # cosine distance
        i = int(np.argmin(d))
        return i, float(d[i])


class RedisStore:
    def __init__(self):
        from redisvl.extensions.cache.llm import SemanticCache
        from redisvl.utils.vectorize import HFTextVectorizer
        self.v = HFTextVectorizer(model=EMB_MODEL)
        self.c = SemanticCache(name="eval", redis_url=REDIS_URL, distance_threshold=1.0,
                               vectorizer=self.v, overwrite=True)
        self.c.clear()
        for q, a in CACHE:
            self.c.store(prompt=q, response=a)

    def search(self, query):
        # redisvl 没有直接返回距离的接口，用 search 拿到 top-1 的向量距离
        from redisvl.query import VectorQuery
        vec = self.v.embed(query)
        res = self.c._index.query(VectorQuery(vector=vec, vector_field_name="prompt_vector",
                                             return_score=True, num_results=1))
        if not res:
            return -1, 1.0
        return 0, float(res[0]["vector_distance"])


def build_backend():
    if REDIS_URL:
        print(f"[backend] Redis: {REDIS_URL}")
        return RedisStore(), True
    print("[backend] 本地向量检索（与 Redis cosine distance 等价）")
    return LocalStore(), False


if __name__ == "__main__":
    store, is_redis = build_backend()

    # POS/NEG 用问题向量先算好距离（本地后端）；Redis 后端用 check(query)
    print("[emb] 计算测试集向量 ...", flush=True)
    M = embed([q for q, _ in POS_PARAPHRASE] + NEG_TRAP + OOD, query=True)
    n_pos, n_neg = len(POS_PARAPHRASE), len(NEG_TRAP)

    pos_d = [store.search(v)[1] for v in M[:n_pos]]
    neg_d = [store.search(v)[1] for v in M[n_pos:n_pos + n_neg]]
    ood_d = [store.search(v)[1] for v in M[n_pos + n_neg:]]

    pos_d, neg_d, ood_d = np.array(pos_d), np.array(neg_d), np.array(ood_d)

    # 精确匹配基线（字符串完全相等）
    exact_hits = sum(1 for (q, _), _ in zip(POS_PARAPHRASE, [0] * n_pos)
                     if q in [c[0] for c in CACHE])

    rows = []
    for t in np.arange(0.02, 0.52, 0.02):
        rows.append({
            "threshold": round(float(t), 2),
            "pos_hit_rate": float((pos_d <= t).mean()),
            "neg_false_hit": float((neg_d <= t).mean()),
            "ood_false_hit": float((ood_d <= t).mean()),
        })

    # 检索延迟（embedding 是主要成本，单独计时）
    from sentence_transformers import SentenceTransformer
    st = SentenceTransformer(EMB_MODEL)
    t0 = time.time()
    for q, _ in POS_PARAPHRASE[:20]:
        v = st.encode([q], normalize_embeddings=True, convert_to_numpy=True)[0]
        store.search(v)
    lat = (time.time() - t0) / 20 * 1000

    with open(f"{OUT}/07_cache_sweep.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

    print(f"\n{'阈值':>6} {'改写命中率':>10} {'误命中(陷阱)':>12} {'误命中(OOD)':>11}")
    for r in rows:
        mark = "  <=" if abs(r["pos_hit_rate"] - 1.0) < 1e-9 and r["neg_false_hit"] <= 0.14 else ""
        print(f"{r['threshold']:>6.2f} {r['pos_hit_rate']*100:>9.0f}% {r['neg_false_hit']*100:>11.0f}% "
              f"{r['ood_false_hit']*100:>10.0f}%{mark}")

    best = [r for r in rows if r["neg_false_hit"] <= 0.14]
    print(f"\n精确匹配基线: 改写命中率 {exact_hits/n_pos*100:.0f}%  (语义缓存的全部价值就在这个差里)")
    print(f"单次查询延迟: {lat:.2f} ms（含 embedding）  vs  LLM 调用 ~1200ms → 提速 {1200/lat:.0f}x")
    if best:
        b = max(best, key=lambda r: r["pos_hit_rate"])
        print(f"推荐阈值: {b['threshold']:.2f}  (命中 {b['pos_hit_rate']*100:.0f}%, 误命中 {b['neg_false_hit']*100:.0f}%)")
    print(f"\n距离分布: POS 中位 {np.median(pos_d):.3f} / NEG 中位 {np.median(neg_d):.3f} / OOD 中位 {np.median(ood_d):.3f}")
    ok = [r for r in rows if r["neg_false_hit"] <= 0.10]
    if ok:
        print(f"SCORE[{EMB_MODEL}] 误命中<=10% 时最高命中率: {max(r['pos_hit_rate'] for r in ok)*100:.0f}% @ t={max(ok,key=lambda r:r['pos_hit_rate'])['threshold']:.2f}")
    print("→ 两个分布的重叠区域就是误命中的来源，这也是为什么阈值必须测而不能抄")
