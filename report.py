# -*- coding: utf-8 -*-
"""Build final markdown report (main/ablation/bucket/repeat-explore tables) from results/*.json."""
import os, json, glob, argparse
from collections import defaultdict
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--res", default="/root/autodl-tmp/cmpal_run/results")
ap.add_argument("--data", default="/root/autodl-tmp/cmpal_run/data")
ap.add_argument("--out", default="/root/autodl-tmp/cmpal_run/RESULTS.md")
args = ap.parse_args()

runs = defaultdict(list)
for fn in glob.glob(os.path.join(args.res, "*.json")):
    o = json.load(open(fn)); runs[o["model"]].append(o)

META = ["Recall@5", "Recall@10", "Recall@20", "NDCG@5", "NDCG@10", "NDCG@20", "MRR"]
def agg(model):
    lst = runs[model]; out = {}
    for mt in META:
        v = [r["test"][mt] for r in lst if mt in r.get("test", {})]
        if v: out[mt] = (np.mean(v) * 100, np.std(v) * 100)
    # subsets
    rr = [r["test"]["_sub"]["repeat"]["N@10"] for r in lst if "_sub" in r.get("test", {})]
    re = [r["test"]["_sub"]["explore"]["N@10"] for r in lst if "_sub" in r.get("test", {})]
    rrr = [r["test"]["_sub"]["repeat"]["R@10"] for r in lst if "_sub" in r.get("test", {})]
    rer = [r["test"]["_sub"]["explore"]["R@10"] for r in lst if "_sub" in r.get("test", {})]
    out["_rep_N10"] = (np.mean(rr) * 100, np.std(rr) * 100) if rr else None
    out["_exp_N10"] = (np.mean(re) * 100, np.std(re) * 100) if re else None
    out["_rep_R10"] = (np.mean(rrr) * 100,) if rrr else None
    out["_exp_R10"] = (np.mean(rer) * 100,) if rer else None
    out["_seeds"] = len(lst); out["_params"] = int(np.mean([r["n_params"] for r in lst]))
    bk = defaultdict(lambda: defaultdict(list))
    for r in lst:
        for k, d in r.get("test_buckets", {}).items():
            bk[k]["R"].append(d["Recall@10"]); bk[k]["N"].append(d["NDCG@10"]); bk[k]["n"].append(d["n"])
    out["_buckets"] = {k: (np.mean(v["R"]) * 100, np.mean(v["N"]) * 100, int(np.mean(v["n"]))) for k, v in bk.items()}
    return out

S = {m: agg(m) for m in runs}
meta = json.load(open(os.path.join(args.data, "meta.json")))

def cell(model, mt, bold_best=None):
    if mt not in S[model]: return "–"
    mu, sd = S[model][mt]
    s = f"{mu:.2f}±{sd:.2f}"
    return f"**{s}**" if bold_best == model else s

L = []
L.append("# CMPAL T+1 Next-Order Recommendation — Experimental Results\n")
L.append(f"**Dataset**: seller {meta['seller']} (砂锅饭/中式快餐), {meta['V']} SKUs, distilled cohort {meta['n_users']:,} active users (≥3 orders).")
L.append(f"**Protocol**: global temporal cutoff (no leakage) — train < {meta['val_cut']}, val ∈ [{meta['val_cut']}, {meta['test_cut']}), test ≥ {meta['test_cut']} (first order). "
         f"Train {meta['n_train']:,} / Val {meta['n_val']:,} / Test {meta['n_test']:,}. Full softmax over all SKUs. GPU: RTX 5090, torch2.11+cu128.")
L.append("Metrics ×100, mean±std over seeds. Tie-safe expected rank.\n")

cols = ["Recall@5", "Recall@10", "Recall@20", "NDCG@5", "NDCG@10", "NDCG@20", "MRR"]
MAIN = ["POP", "RepeatLast", "GRU4Rec", "Caser", "NARM", "STAMP", "SASRec", "BERT4Rec", "SRGNN", "BlackBoxSSM", "CMPAL_full"]
ABL = ["CMPAL_full", "CMPAL_nodecouple", "CMPAL_noexploit", "CMPAL_nognn", "CMPAL_globalT", "CMPAL_staticT", "CMPAL_notemp", "CMPAL_novarw", "CMPAL_gru"]

def best(models, mt):
    cand = [(S[m][mt][0], m) for m in models if mt in S[m]]
    return max(cand)[1] if cand else None

L.append("## Main Table — CMPAL vs 10 SOTA baselines\n")
L.append("| Model | " + " | ".join(cols) + " |")
L.append("|" + "---|" * (len(cols) + 1))
bestmap = {mt: best(MAIN, mt) for mt in cols}
disp = {"CMPAL_full": "**CMPAL (ours)**", "RepeatLast": "Repeat-Last", "BlackBoxSSM": "Black-box SSM"}
for m in MAIN:
    if m not in S: continue
    name = disp.get(m, m)
    L.append(f"| {name} | " + " | ".join(cell(m, c, bestmap[c]) for c in cols) + " |")
L.append("")
L.append("## Ablation Table — full vs variants (component removed)\n")
L.append("| Variant | " + " | ".join(cols) + " | seeds |")
L.append("|" + "---|" * (len(cols) + 2))
bestmap2 = {mt: best(ABL, mt) for mt in cols}
ablname = {"CMPAL_full": "**Full model**", "CMPAL_nodecouple": "− φ-T decoupling", "CMPAL_noexploit": "− exploit channel (repeat)",
           "CMPAL_nognn": "− GNN shrinkage", "CMPAL_globalT": "− per-axis T (global T)", "CMPAL_staticT": "− OU dynamics (static T)",
           "CMPAL_notemp": "− temperature (φ only)", "CMPAL_novarw": "− uncertainty weighting", "CMPAL_gru": "GRU backbone (vs Transformer)"}
for m in ABL:
    if m not in S: continue
    L.append(f"| {ablname.get(m,m)} | " + " | ".join(cell(m, c, bestmap2[c]) for c in cols) + f" | {S[m]['_seeds']} |")
L.append("")
L.append("## History-length buckets (CMPAL full)\n")
L.append("| history len | n | Recall@10 | NDCG@10 |")
L.append("|---|---|---|---|")
for k in sorted(S["CMPAL_full"]["_buckets"], key=lambda x: (len(x), x)):
    r, n_, cnt = S["CMPAL_full"]["_buckets"][k]
    if cnt > 0: L.append(f"| {k} | {cnt} | {r:.2f} | {n_:.2f} |")
L.append("")
L.append("## Repeat vs Explore subsets (NDCG@10 / Recall@10, key models)\n")
L.append("| Model | repeat NDCG@10 | repeat Recall@10 | explore NDCG@10 | explore Recall@10 |")
L.append("|---|---|---|---|---|")
for m in ["RepeatLast", "SASRec", "BERT4Rec", "CMPAL_notemp", "CMPAL_full"]:
    if m not in S or S[m].get("_rep_N10") is None: continue
    rn = S[m]["_rep_N10"][0]; rr = S[m]["_rep_R10"][0]; en = S[m]["_exp_N10"][0]; er = S[m]["_exp_R10"][0]
    L.append(f"| {disp.get(m, ablname.get(m, m))} | {rn:.2f} | {rr:.2f} | {en:.2f} | {er:.2f} |")
L.append("")
# win summary
L.append("## Win summary\n")
for mt in ["NDCG@10", "NDCG@20", "MRR", "Recall@10"]:
    bb = best(MAIN, mt); fm = S["CMPAL_full"][mt][0]
    L.append(f"- **{mt}**: CMPAL = {fm:.2f}; best baseline = {max((S[m][mt][0],m) for m in MAIN if m!='CMPAL_full' and mt in S[m])[0]:.2f} → "
             + ("CMPAL best" if bb == "CMPAL_full" else f"({bb} higher)"))
open(args.out, "w").write("\n".join(L))
print("wrote", args.out, "\n")
print("\n".join(L))
