# -*- coding: utf-8 -*-
"""Unified trainer/evaluator for one (model, seed) config.

Usage:
  python train.py --data DIR --out RESULTS.json --model SASRec --seed 0
  python train.py ... --model CMPAL_full   (full thermodynamic model)
  ablation models: CMPAL_nodecouple / CMPAL_nognn / CMPAL_globalT / CMPAL_staticT /
                   CMPAL_notemp / CMPAL_novarw / CMPAL_gru
"""
import os, json, time, argparse, math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from models import build_model
NEG = -1e9

def load_split(d, name):
    z = np.load(os.path.join(d, name + ".npz"))
    n = len(z["target"])
    uid = z["uid"] if "uid" in z.files else np.zeros(n, dtype=np.int32)
    ctx = z["ctx"] if "ctx" in z.files else np.zeros((n, 5), dtype=np.float32)
    return (torch.tensor(z["hist"], dtype=torch.long),
            torch.tensor(z["hlen"], dtype=torch.long),
            torch.tensor(z["target"], dtype=torch.long),
            torch.tensor(uid, dtype=torch.long),
            torch.tensor(ctx, dtype=torch.float32))

def load_items(d):
    z = np.load(os.path.join(d, "items.npz"), allow_pickle=True)
    return {k: z[k] for k in z.files}

@torch.no_grad()
def evaluate(model, hist, hlen, tgt, uid, ctx, device, bs=4096, Ks=(5, 10, 20), buckets=True, is_cmpal=False):
    model.eval()
    N = hist.size(0)
    metrics = {f"Recall@{k}": 0.0 for k in Ks}
    metrics.update({f"NDCG@{k}": 0.0 for k in Ks}); metrics["MRR"] = 0.0
    metrics["NLL"] = 0.0  # test cross-entropy (negative log-likelihood) -> distribution/calibration metric
    # repeat vs explore subsets (target in history or not)
    sub = {"repeat": {"R@10": 0.0, "N@10": 0.0, "n": 0}, "explore": {"R@10": 0.0, "N@10": 0.0, "n": 0}}
    # bucket accumulators by history length
    bdef = [(1, 1), (2, 4), (5, 9), (10, 10 ** 9)]
    bacc = {f"{lo}-{hi if hi<10**9 else 'inf'}": {f"Recall@10": 0.0, "NDCG@10": 0.0, "n": 0} for lo, hi in bdef}
    ranks_all = []
    for i in range(0, N, bs):
        h = hist[i:i + bs].to(device); hl = hlen[i:i + bs].to(device); t = tgt[i:i + bs].to(device)
        u = uid[i:i + bs].to(device); c = ctx[i:i + bs].to(device)
        logits = model(h, hl, uid=u, ctx=c) if is_cmpal else model(h, hl)
        logits = torch.nan_to_num(logits, nan=NEG, posinf=1e9, neginf=NEG)
        # test NLL = -log p(target): the model's own likelihood objective; captures distribution quality /
        # calibration that the thermodynamic refinements (temperature, varw, OU) shape but coarse top-k ranking misses
        logp = torch.log_softmax(logits.float(), dim=1)
        metrics["NLL"] += (-logp.gather(1, t.unsqueeze(1)).squeeze(1)).sum().item()
        # tie-safe mid-rank: strictly-greater + half of equal-scored (excluding self)
        tgt_score = logits.gather(1, t.unsqueeze(1))
        gt = (logits > tgt_score).sum(1).float()
        eq = (logits == tgt_score).sum(1).float() - 1.0  # exclude target itself
        rank = gt + eq / 2.0 + 1.0  # 1-based expected rank under ties
        ranks_all.append(rank.cpu())
        for k in Ks:
            hit = (rank <= k).float()
            metrics[f"Recall@{k}"] += hit.sum().item()
            metrics[f"NDCG@{k}"] += (hit / torch.log2(rank.float() + 1)).sum().item()
        metrics["MRR"] += (1.0 / rank.float()).sum().item()
        # repeat/explore subset
        in_hist = (h == t.unsqueeze(1)).any(1).cpu()
        r10 = (rank.cpu() <= 10).float(); n10 = r10 / torch.log2(rank.cpu().float() + 1)
        for nm, msel in (("repeat", in_hist), ("explore", ~in_hist)):
            if msel.any():
                sub[nm]["R@10"] += r10[msel].sum().item(); sub[nm]["N@10"] += n10[msel].sum().item(); sub[nm]["n"] += int(msel.sum())
        if buckets:
            hlc = hl.cpu()
            for lo, hi in bdef:
                key = f"{lo}-{hi if hi<10**9 else 'inf'}"
                sel = (hlc >= lo) & (hlc <= hi)
                if sel.any():
                    r = rank.cpu()[sel]
                    bacc[key]["Recall@10"] += (r <= 10).float().sum().item()
                    bacc[key]["NDCG@10"] += ((r <= 10).float() / torch.log2(r.float() + 1)).sum().item()
                    bacc[key]["n"] += int(sel.sum())
    for k in metrics: metrics[k] /= N
    for nm in sub:
        n = max(sub[nm]["n"], 1); sub[nm]["R@10"] /= n; sub[nm]["N@10"] /= n
    metrics["_sub"] = sub
    if buckets:
        for key in bacc:
            n = max(bacc[key]["n"], 1)
            bacc[key]["Recall@10"] /= n; bacc[key]["NDCG@10"] /= n
    return metrics, bacc

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-5)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--lam_ou", type=float, default=1e-3)
    ap.add_argument("--lam_phi", type=float, default=1e-4)
    ap.add_argument("--shrink_bias", type=float, default=0.0)
    ap.add_argument("--save_ckpt", default="")  # if set, dump best model state_dict + cfg here (for interpretability/economic analysis)
    ap.add_argument("--subsample", type=int, default=0)  # if >0, randomly subsample this many TRAIN rows (for fast sensitivity sweeps); val/test untouched
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = args.device if torch.cuda.is_available() else "cpu"
    meta = json.load(open(os.path.join(args.data, "meta.json")))
    items = load_items(args.data)
    cfg = dict(V=meta["V"], d=args.d, maxlen=meta["maxlen"], dropout=args.dropout, K=args.K)

    # ablation flag mapping.
    # CANONICAL Stage-A full = STATIC temperature readout (ou=False): per framework §1.1 the amortized causal
    # encoder already *implements* the SSM, so the explicit OU recursion degrades to an encoder-output
    # regularizer and is redundant for Stage-A accuracy. OU is added back only as the CMPAL_addou variant
    # (a Stage-B / generative component) to demonstrate that redundancy. Ablations remove one component from
    # this canonical base.
    base_flags = dict(decouple=True, temperature=True, per_axis_T=True, ou=False, gnn=True, varw=True, readout=True, exploit=True,
                      lam_ou=args.lam_ou, lam_phi=args.lam_phi, shrink_bias=args.shrink_bias,
                      temp_mode="learned", exploit_mode="gated")
    backbone = "transformer"
    name = "CMPAL"
    m = args.model
    if m == "CMPAL_full": pass                                              # canonical: static temperature (ou off)
    elif m == "CMPAL_addou": base_flags.update(ou=True)                     # +OU recursion back (Stage-B; redundant for Stage-A)
    elif m == "CMPAL_nodecouple": base_flags.update(decouple=False, temperature=False)
    elif m == "CMPAL_noexploit": base_flags.update(exploit=False)
    elif m == "CMPAL_nognn": base_flags.update(gnn=False)
    elif m == "CMPAL_globalT": base_flags.update(per_axis_T=False)
    elif m == "CMPAL_notemp": base_flags.update(temperature=False, exploit=False)
    elif m == "CMPAL_novarw": base_flags.update(varw=False)
    elif m == "CMPAL_gru": backbone = "gru"
    # ---- robustness module-replacement variants (task: swap a core module for >=3 alternatives, expect drop) ----
    elif m == "CMPAL_lstm": backbone = "lstm"                               # encoder backbone: LSTM
    elif m == "CMPAL_tcn": backbone = "tcn"                                 # encoder backbone: dilated causal TCN
    elif m == "CMPAL_fixedT": base_flags.update(temp_mode="fixedT")         # choice head: drop learned temperature (T=1)
    elif m == "CMPAL_mlp": base_flags.update(temp_mode="mlp")               # choice head: MLP scorer replaces Gibbs a/T
    elif m == "CMPAL_expfixed": base_flags.update(exploit_mode="fixed")     # exploit channel: ungated constant weight
    elif m == "CMPAL_explast": base_flags.update(exploit_mode="lastitem")   # exploit channel: last-item-only boost
    else: name = m  # a baseline
    cfg["flags"] = base_flags; cfg["backbone"] = backbone; cfg["K"] = args.K
    cfg["n_users"] = int(meta.get("n_users", 1))

    model = build_model(name, cfg, items).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    trainable = getattr(model, "trainable", True)
    is_cmpal = name == "CMPAL"

    tr = load_split(args.data, "train"); va = load_split(args.data, "val"); te = load_split(args.data, "test")
    if args.subsample and 0 < args.subsample < tr[0].size(0):
        g = torch.Generator().manual_seed(args.seed)
        sidx = torch.randperm(tr[0].size(0), generator=g)[:args.subsample]
        tr = tuple(t[sidx] for t in tr)
    print(f"[{args.model} seed{args.seed}] params={n_params} train={tr[0].size(0)} val={va[0].size(0)} test={te[0].size(0)} dev={device}", flush=True)

    result = dict(model=args.model, seed=args.seed, n_params=int(n_params), meta=meta)

    if not trainable:
        tm, tb = evaluate(model, *te, device=device, is_cmpal=False)
        result["test"] = tm; result["test_buckets"] = tb
        json.dump(result, open(args.out, "w"), ensure_ascii=False, indent=2)
        print(f"[{args.model}] TEST {json.dumps(tm)}", flush=True); return

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    H, Hl, T, U, C = tr
    N = H.size(0)
    # keep training tensors GPU-resident (one-time copy) to avoid per-batch host->device transfer
    gpu_resident = device != "cpu" and N * H.size(1) < 250_000_000
    if gpu_resident:
        H = H.to(device); Hl = Hl.to(device); T = T.to(device); U = U.to(device); C = C.to(device)
    best_val = -1; best_state = None; bad = 0
    for ep in range(args.epochs):
        model.train(); t0 = time.time()
        perm = torch.randperm(N, device=H.device)
        tot = 0.0; nb = 0
        for i in range(0, N, args.bs):
            b = perm[i:i + args.bs]
            h = H[b].to(device); hl = Hl[b].to(device); t = T[b].to(device)
            opt.zero_grad()
            if is_cmpal:
                logits, aux = model(h, hl, uid=U[b].to(device), ctx=C[b].to(device), return_aux=True)
                loss = F.cross_entropy(logits, t) + aux
            else:
                logits = model(h, hl)
                loss = F.cross_entropy(logits, t)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += loss.item(); nb += 1
        sched.step()
        vm, _ = evaluate(model, *va, device=device, buckets=False, is_cmpal=is_cmpal)
        score = vm["NDCG@10"]
        msg = f"  ep{ep+1} loss={tot/nb:.4f} val_NDCG@10={score:.4f} val_R@10={vm['Recall@10']:.4f} ({time.time()-t0:.1f}s)"
        print(msg, flush=True)
        if score > best_val:
            best_val = score; best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}; bad = 0
        else:
            bad += 1
            if bad >= args.patience:
                print("  early stop", flush=True); break
    if best_state is not None:
        model.load_state_dict(best_state)
    if args.save_ckpt:
        torch.save({"state_dict": model.state_dict(), "cfg": cfg, "model": args.model, "seed": args.seed}, args.save_ckpt)
        print(f"[saved ckpt] {args.save_ckpt}", flush=True)
    tm, tb = evaluate(model, *te, device=device, is_cmpal=is_cmpal)
    result["test"] = tm; result["test_buckets"] = tb; result["best_val_ndcg10"] = best_val
    json.dump(result, open(args.out, "w"), ensure_ascii=False, indent=2)
    print(f"[{args.model} seed{args.seed}] TEST {json.dumps(tm)}", flush=True)

if __name__ == "__main__":
    main()
