# -*- coding: utf-8 -*-
"""
CMPAL T+1 next-order dataset builder (seller 211302).

Source (already on server): ConvGenRec/data_v6_seq/user_sequences_<seller>.parquet
  columns: customer_id, sku_ids(list), dates(list), item_names(list), n_events
Item attributes for axis anchoring: data_v6/axis_labels_v3_<seller>.jsonl  (item_name -> backend_cate, price_median)

Outputs (npz) under OUT_DIR:
  meta.json
  items.npz        : item_name, cate_id, price_bucket, pop  (index 0 = PAD)
  train.npz / val.npz / test.npz : hist (N,L) int32, hlen (N,), target (N,), hist_set padded for repeat metrics

Protocol (no leakage):
  global temporal cutoff. TEST_CUT, VAL_CUT (calendar).
  test  : target = first order with date >= TEST_CUT ; history = all orders date < TEST_CUT  (>=2 hist)
  val   : target = first order in [VAL_CUT, TEST_CUT) ; history = orders date < VAL_CUT      (>=2 hist)
  train : every adjacent transition with target date < VAL_CUT (teacher forcing along sequence)
Data distillation: sample N_USERS active users with n_events >= MIN_EVENTS.
"""
import os, json, sys, argparse
import numpy as np
import pandas as pd

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seller", default="211302")
    ap.add_argument("--seq", default="/root/autodl-tmp/ConvGenRec/data_v6_seq")
    ap.add_argument("--axis", default="/root/autodl-tmp/ConvGenRec/data_v6")
    ap.add_argument("--out", default="/root/autodl-tmp/cmpal_run/data")
    ap.add_argument("--n_users", type=int, default=120000)
    ap.add_argument("--min_events", type=int, default=3)
    ap.add_argument("--maxlen", type=int, default=50)
    ap.add_argument("--val_cut", default="2026-02-01")
    ap.add_argument("--test_cut", default="2026-03-01")
    ap.add_argument("--price_buckets", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()

def main():
    a = parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    val_cut = np.datetime64(a.val_cut); test_cut = np.datetime64(a.test_cut)

    print("[1] load sequences", flush=True)
    df = pd.read_parquet(os.path.join(a.seq, f"user_sequences_{a.seller}.parquet"))
    df = df[df["n_events"] >= a.min_events]
    print("   active users:", len(df), flush=True)
    if len(df) > a.n_users:
        idx = rng.choice(len(df), size=a.n_users, replace=False)
        df = df.iloc[idx].reset_index(drop=True)
    print("   distilled cohort:", len(df), flush=True)

    print("[2] item vocab from cohort", flush=True)
    from collections import Counter
    pop = Counter()
    name_of = {}
    for ids, names in zip(df["sku_ids"].values, df["item_names"].values):
        for g, nm in zip(ids.tolist(), names.tolist()):
            pop[g] += 1
            name_of[g] = nm
    # index: 0=PAD, 1..V
    goods = sorted(pop.keys())
    g2i = {g: i + 1 for i, g in enumerate(goods)}
    V = len(goods)
    print("   item vocab V =", V, flush=True)

    print("[3] item attributes (axis anchors)", flush=True)
    cate_of_name = {}; price_of_name = {}
    with open(os.path.join(a.axis, f"axis_labels_v3_{a.seller}.jsonl")) as f:
        for line in f:
            o = json.loads(line)
            cate_of_name[o["item_name"]] = o.get("backend_cate", "") or "其他"
            price_of_name[o["item_name"]] = o.get("price_median", None)
    # build per-index attributes
    item_name = ["<PAD>"] + [name_of[g] for g in goods]
    cates = []; prices = []
    for g in goods:
        nm = name_of[g]
        cates.append(cate_of_name.get(nm, "其他") or "其他")
        p = price_of_name.get(nm, None)
        prices.append(float(p) if p not in (None, "", 0) else np.nan)
    cate_list = sorted(set(cates))
    c2i = {c: i for i, c in enumerate(cate_list)}
    cate_id = np.array([0] + [c2i[c] for c in cates], dtype=np.int32)  # 0 for PAD
    # price buckets by quantile over known prices
    pr = np.array(prices, dtype=np.float64)
    known = pr[~np.isnan(pr)]
    qs = np.quantile(known, np.linspace(0, 1, a.price_buckets + 1))
    qs[0] = -np.inf; qs[-1] = np.inf
    pbk = np.zeros(len(pr), dtype=np.int32)
    med = float(np.median(known))
    for j, p in enumerate(pr):
        v = p if not np.isnan(p) else med
        pbk[j] = int(np.clip(np.searchsorted(qs, v, side="right") - 1, 0, a.price_buckets - 1))
    price_bucket = np.concatenate([[0], pbk]).astype(np.int32)  # 0 for PAD (placeholder)
    pop_arr = np.zeros(V + 1, dtype=np.float64)
    for g, c in pop.items():
        pop_arr[g2i[g]] = c

    np.savez(os.path.join(a.out, "items.npz"),
             item_name=np.array(item_name, dtype=object),
             cate_id=cate_id, price_bucket=price_bucket, pop=pop_arr,
             n_cate=np.int64(len(cate_list)), n_price=np.int64(a.price_buckets), V=np.int64(V))
    print("   n_cate =", len(cate_list), "n_price =", a.price_buckets, flush=True)

    print("[4] build samples (no-leakage temporal split)", flush=True)
    L = a.maxlen
    tr_h, tr_l, tr_t, tr_u, tr_c = [], [], [], [], []
    va_h, va_l, va_t, va_u, va_c = [], [], [], [], []
    te_h, te_l, te_t, te_u, te_c = [], [], [], [], []

    def pack(seq):
        seq = seq[-L:]                 # keep most recent L
        h = np.zeros(L, dtype=np.int32)
        h[:len(seq)] = seq             # RIGHT-pad: real items first, pads at end
        return h, len(seq)

    DAY = np.timedelta64(1, "D")
    def ctxvec(td, ld):
        # g(c_t): context of the prediction moment, WITHHELD from the item encoder (dates never seen by encoder)
        gap = float((td - ld) / DAY)
        dint = int(td.astype("datetime64[D]").astype("int64"))
        dow = (dint + 4) % 7                                  # 1970-01-01 = Thursday -> Monday=0
        mon = int(td.astype("datetime64[M]").astype("int64")) % 12
        twpi = 2 * np.pi
        return [np.log1p(max(gap, 0.0)),
                np.sin(twpi * dow / 7), np.cos(twpi * dow / 7),
                np.sin(twpi * mon / 12), np.cos(twpi * mon / 12)]

    n_drop = 0
    for uidx, (ids, dates) in enumerate(zip(df["sku_ids"].values, df["dates"].values)):
        items = [g2i[g] for g in ids.tolist()]
        d = np.array(dates, dtype="datetime64[s]")
        order = np.argsort(d, kind="stable")
        items = [items[k] for k in order]; d = d[order]
        n = len(items)
        # train transitions: target date < val_cut ; context from target date vs previous order date
        for i in range(1, n):
            if d[i] < val_cut:
                h, ln = pack(items[:i])
                tr_h.append(h); tr_l.append(ln); tr_t.append(items[i]); tr_u.append(uidx)
                tr_c.append(ctxvec(d[i], d[i - 1]))
            else:
                break
        pre_idx_val = [j for j in range(n) if d[j] < val_cut]
        if len(pre_idx_val) >= 2:
            cand = [j for j in range(n) if val_cut <= d[j] < test_cut]
            if cand:
                h, ln = pack([items[j] for j in pre_idx_val])
                va_h.append(h); va_l.append(ln); va_t.append(items[cand[0]]); va_u.append(uidx)
                va_c.append(ctxvec(d[cand[0]], d[pre_idx_val[-1]]))
        pre_idx_test = [j for j in range(n) if d[j] < test_cut]
        if len(pre_idx_test) >= 2:
            cand = [j for j in range(n) if d[j] >= test_cut]
            if cand:
                h, ln = pack([items[j] for j in pre_idx_test])
                te_h.append(h); te_l.append(ln); te_t.append(items[cand[0]]); te_u.append(uidx)
                te_c.append(ctxvec(d[cand[0]], d[pre_idx_test[-1]]))

    def save(name, H, Ln, T, U, C):
        np.savez(os.path.join(a.out, name + ".npz"),
                 hist=np.asarray(H, dtype=np.int32),
                 hlen=np.asarray(Ln, dtype=np.int32),
                 target=np.asarray(T, dtype=np.int32),
                 uid=np.asarray(U, dtype=np.int32),
                 ctx=np.asarray(C, dtype=np.float32))
        print(f"   {name}: {len(T)} samples", flush=True)

    save("train", tr_h, tr_l, tr_t, tr_u, tr_c)
    save("val", va_h, va_l, va_t, va_u, va_c)
    save("test", te_h, te_l, te_t, te_u, te_c)

    meta = dict(seller=a.seller, V=V, n_cate=len(cate_list), n_price=a.price_buckets,
                maxlen=L, n_users=len(df), val_cut=a.val_cut, test_cut=a.test_cut,
                n_train=len(tr_t), n_val=len(va_t), n_test=len(te_t), seed=a.seed)
    with open(os.path.join(a.out, "meta.json"), "w") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print("[done]", json.dumps(meta, ensure_ascii=False), flush=True)

if __name__ == "__main__":
    main()
