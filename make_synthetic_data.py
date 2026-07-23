# -*- coding: utf-8 -*-
"""
Synthetic order-sequence generator for CMPAL.

The real experiments in the paper use proprietary instant-retail order logs that
cannot be released. This script fabricates a *fully synthetic* dataset with the
exact on-disk schema that ``train.py`` / ``models.py`` expect, so the entire
Stage-A pipeline (and the ablations) can be exercised end-to-end without any
proprietary data:

    python make_synthetic_data.py --out synth_data
    python train.py --data synth_data --out /tmp/cmpal_synth.json --model CMPAL_full --epochs 5

The data-generating process is deliberately aligned with the paper's model so
that the thermodynamic components have something to find: each synthetic
consumer has a stable per-axis *preference potential* and a per-axis
*construction temperature* that governs how strictly that preference is executed
(low T -> habitual repeats, high T -> exploration). No claim is made that these
synthetic numbers reproduce the paper's tables; the generator is for smoke-
testing and reproducibility of the *code path*, not the results.

Output DIR contents (matching build_dataset.py):
    meta.json
    items.npz   : item_name, cate_id, price_bucket, pop, n_cate, n_price, V
    train.npz / val.npz / test.npz : hist (N,L) int32, hlen (N,), target (N,),
                                     uid (N,), ctx (N,5) float32
"""
import os, json, argparse
import numpy as np


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="synth_data")
    ap.add_argument("--n_users", type=int, default=5000)
    ap.add_argument("--V", type=int, default=200, help="item vocabulary size (excl. PAD)")
    ap.add_argument("--n_cate", type=int, default=8)
    ap.add_argument("--n_price", type=int, default=8)
    ap.add_argument("--maxlen", type=int, default=50)
    ap.add_argument("--min_events", type=int, default=4)
    ap.add_argument("--max_events", type=int, default=24)
    ap.add_argument("--d", type=int, default=16, help="latent affinity dim for the DGP")
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def main():
    a = parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    V, L = a.V, a.maxlen

    # ---- item table (index 0 = PAD) ----
    cate_id = np.concatenate([[0], rng.integers(0, a.n_cate, size=V)]).astype(np.int32)
    price_bucket = np.concatenate([[0], rng.integers(0, a.n_price, size=V)]).astype(np.int32)
    item_name = np.array(["<PAD>"] + [f"sku_{i:04d}" for i in range(1, V + 1)], dtype=object)

    # latent item embeddings on the affinity axes (category / price / two identity axes)
    K = 4
    item_emb = rng.normal(size=(V + 1, a.d)).astype(np.float32)
    item_emb[0] = 0.0

    # ---- consumers: stable potential phi_u (unit norm) + per-axis temperature ----
    phi = rng.normal(size=(a.n_users, a.d)).astype(np.float32)
    phi /= np.linalg.norm(phi, axis=1, keepdims=True) + 1e-8
    # per-user scalar temperature (heavier tail -> some very habitual, some exploratory)
    temp = np.exp(rng.normal(0.4, 0.6, size=a.n_users)).astype(np.float32)  # median ~1.5

    def gibbs_sample(u, avail):
        """Sample one item from the tempered affinity over an available set."""
        a_s = item_emb[avail] @ phi[u]           # affinity
        logits = a_s / max(temp[u], 1e-3)
        logits -= logits.max()
        p = np.exp(logits); p /= p.sum()
        return int(avail[rng.choice(len(avail), p=p)])

    pop = np.zeros(V + 1, dtype=np.float64)
    all_items = np.arange(1, V + 1)

    def gen_sequence(u):
        n = int(rng.integers(a.min_events, a.max_events + 1))
        seq = []
        for _ in range(n):
            if seq and rng.random() < np.exp(-temp[u]):
                # habit: with prob decaying in temperature, repeat a past item
                seq.append(int(rng.choice(seq)))
            else:
                # construct: tempered draw over a random available menu of the moment
                menu = rng.choice(all_items, size=min(40, V), replace=False)
                seq.append(gibbs_sample(u, menu))
        for g in seq:
            pop[g] += 1
        return seq

    def pack(items):
        items = items[-L:]
        h = np.zeros(L, dtype=np.int32)
        h[: len(items)] = items
        return h, len(items)

    def ctxvec():
        # 5-dim context: log1p(gap), sin/cos day-of-week, sin/cos month (synthetic)
        gap = float(rng.exponential(3.0))
        dow = int(rng.integers(0, 7)); mon = int(rng.integers(0, 12))
        tp = 2 * np.pi
        return [np.log1p(gap),
                np.sin(tp * dow / 7), np.cos(tp * dow / 7),
                np.sin(tp * mon / 12), np.cos(tp * mon / 12)]

    tr, va, te = ([], [], [], [], []), ([], [], [], [], []), ([], [], [], [], [])

    def add(buf, h, ln, t, u):
        buf[0].append(h); buf[1].append(ln); buf[2].append(t); buf[3].append(u); buf[4].append(ctxvec())

    for u in range(a.n_users):
        seq = gen_sequence(u)
        n = len(seq)
        # temporal holdout: last step -> test, second-to-last -> val, earlier transitions -> train
        for i in range(1, n - 2):
            h, ln = pack(seq[:i]); add(tr, h, ln, seq[i], u)
        if n >= 3:
            h, ln = pack(seq[: n - 2]); add(va, h, ln, seq[n - 2], u)
            h, ln = pack(seq[: n - 1]); add(te, h, ln, seq[n - 1], u)

    def save(name, buf):
        np.savez(os.path.join(a.out, name + ".npz"),
                 hist=np.asarray(buf[0], dtype=np.int32),
                 hlen=np.asarray(buf[1], dtype=np.int32),
                 target=np.asarray(buf[2], dtype=np.int32),
                 uid=np.asarray(buf[3], dtype=np.int32),
                 ctx=np.asarray(buf[4], dtype=np.float32))
        print(f"   {name}: {len(buf[2])} samples", flush=True)

    save("train", tr); save("val", va); save("test", te)

    np.savez(os.path.join(a.out, "items.npz"),
             item_name=item_name, cate_id=cate_id, price_bucket=price_bucket,
             pop=pop, n_cate=np.int64(a.n_cate), n_price=np.int64(a.n_price), V=np.int64(V))

    meta = dict(seller="SYNTHETIC", V=V, n_cate=a.n_cate, n_price=a.n_price,
                maxlen=L, n_users=a.n_users, val_cut="synthetic", test_cut="synthetic",
                n_train=len(tr[2]), n_val=len(va[2]), n_test=len(te[2]), seed=a.seed)
    with open(os.path.join(a.out, "meta.json"), "w") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print("[done]", json.dumps(meta, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
