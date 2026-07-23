# -*- coding: utf-8 -*-
"""Aggregate results/*.json into main table, ablation table, bucket table (mean±std over seeds)."""
import os, json, glob, argparse
from collections import defaultdict
import numpy as np

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="/root/autodl-tmp/cmpal_run/results")
    ap.add_argument("--out", default="/root/autodl-tmp/cmpal_run/summary.json")
    args = ap.parse_args()
    runs = defaultdict(list)
    for fn in glob.glob(os.path.join(args.res, "*.json")):
        o = json.load(open(fn))
        runs[o["model"]].append(o)
    METRICS = ["Recall@5", "Recall@10", "Recall@20", "NDCG@5", "NDCG@10", "NDCG@20", "MRR"]
    summary = {}
    for model, lst in runs.items():
        agg = {}
        for mt in METRICS:
            vals = [r["test"][mt] for r in lst if "test" in r and mt in r["test"]]
            if vals: agg[mt] = [float(np.mean(vals)), float(np.std(vals)), len(vals)]
        # buckets (mean over seeds)
        bk = defaultdict(lambda: defaultdict(list))
        for r in lst:
            for key, d in r.get("test_buckets", {}).items():
                bk[key]["Recall@10"].append(d["Recall@10"]); bk[key]["NDCG@10"].append(d["NDCG@10"]); bk[key]["n"].append(d["n"])
        buckets = {key: {"Recall@10": float(np.mean(v["Recall@10"])), "NDCG@10": float(np.mean(v["NDCG@10"])), "n": int(np.mean(v["n"]))} for key, v in bk.items()}
        agg["_buckets"] = buckets; agg["_n_params"] = int(np.mean([r["n_params"] for r in lst])); agg["_seeds"] = len(lst)
        summary[model] = agg
    json.dump(summary, open(args.out, "w"), ensure_ascii=False, indent=2)

    MAIN = ["POP", "RepeatLast", "GRU4Rec", "Caser", "NARM", "STAMP", "SASRec", "BERT4Rec", "SRGNN", "BlackBoxSSM", "CMPAL_full"]
    ABL = ["CMPAL_nodecouple", "CMPAL_noexploit", "CMPAL_nognn", "CMPAL_globalT", "CMPAL_staticT", "CMPAL_notemp", "CMPAL_novarw", "CMPAL_gru", "CMPAL_full"]
    def fmt(model, mt):
        if model not in summary or mt not in summary[model]: return "  -  "
        mu, sd, n = summary[model][mt]; return f"{mu*100:.2f}±{sd*100:.2f}"
    def table(title, models, cols):
        print("\n" + "=" * 100); print(title); print("=" * 100)
        print(f"{'Model':<18}" + "".join(f"{c:>14}" for c in cols))
        for m in models:
            if m not in summary: continue
            print(f"{m:<18}" + "".join(f"{fmt(m,c):>14}" for c in cols))
    cols = ["Recall@10", "NDCG@10", "Recall@20", "NDCG@20", "MRR"]
    table("MAIN TABLE (test, %, mean±std over seeds)", MAIN, cols)
    table("ABLATION TABLE (test, %)", ABL, cols)
    # bucket table for full model + best baseline
    print("\n" + "=" * 100); print("HISTORY-LENGTH BUCKETS (Recall@10 %, full model)"); print("=" * 100)
    if "CMPAL_full" in summary:
        for key, d in sorted(summary["CMPAL_full"]["_buckets"].items()):
            print(f"  hist {key:<8} n={d['n']:<8} Recall@10={d['Recall@10']*100:.2f} NDCG@10={d['NDCG@10']*100:.2f}")
    # winner check
    print("\n" + "=" * 100); print("WIN CHECK"); print("=" * 100)
    for mt in ["NDCG@10", "Recall@10", "MRR"]:
        best = max(((summary[m][mt][0], m) for m in summary if mt in summary[m]), default=(0, "?"))
        full = summary.get("CMPAL_full", {}).get(mt, [0])[0]
        print(f"  {mt}: best={best[1]} ({best[0]*100:.2f})  CMPAL_full={full*100:.2f}  -> {'OURS WINS' if best[1]=='CMPAL_full' else 'NOT WINNING'}")

if __name__ == "__main__":
    main()
