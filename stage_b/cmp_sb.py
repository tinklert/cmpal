import json, os, glob
d="/root/autodl-tmp/cmpal_run/stage_b/eval"
order=["sft","dpo","dpo_w20","grpo"]
keys=[("hit@1","hit@1"),("win","win_rate_vs_sft"),("T_pi","prop2_Tpi_mean"),
      ("T_cat","prop2_Tsa_mean"),("corr","prop2_Tpi_Tsa_pearson"),
      ("GoFkl","prop2_gibbs_gof_meanKL"),("agree","prop2_policy_SA_agreement"),
      ("nov_T","novelty_T_corr")]
print("%-8s "%"model" + " ".join("%8s"%k[0] for k in keys))
for t in order:
    p=os.path.join(d,"eval_%s.json"%t)
    if not os.path.exists(p): print("%-8s MISSING"%t); continue
    j=json.load(open(p))
    row=[]
    for _,kk in keys:
        v=j.get(kk)
        row.append("%8.3f"%v if isinstance(v,(int,float)) else "%8s"%("NA"))
    print("%-8s "%t + " ".join(row))
