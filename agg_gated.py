import json,glob,collections,statistics as st,os,sys
BASE="/root/autodl-tmp/cmpal_run"
DIRS=[("217930","results_217930_g"),("211302","results_211302_g"),("50161","results_50161_g")]
CMPAL_VARIANTS={"CMPAL_full","CMPAL_nodecouple","CMPAL_noexploit","CMPAL_nognn","CMPAL_globalT","CMPAL_staticT","CMPAL_notemp","CMPAL_novarw","CMPAL_gru"}
for tag,dd in DIRS:
    d=os.path.join(BASE,dd)
    if not os.path.isdir(d): print(f"[{tag}] MISSING {dd}"); continue
    agg=collections.defaultdict(dict)  # model -> metric -> list
    for f in glob.glob(os.path.join(d,"*.json")):
        try: js=json.load(open(f))
        except: continue
        m=os.path.basename(f).rsplit("_s",1)[0]
        for k in ("NDCG@10","NDCG@20","MRR","Recall@10"):
            agg[m].setdefault(k,[]).append(js["test"][k]*100)
    def mean(m,k): return st.mean(agg[m][k]) if m in agg and k in agg[m] else float("nan")
    full_n=mean("CMPAL_full","NDCG@10")
    variants=[m for m in agg if m in CMPAL_VARIANTS and m!="CMPAL_full"]
    baselines=[m for m in agg if m not in CMPAL_VARIANTS]
    worse_var=[m for m in variants if mean(m,"NDCG@10")>full_n+1e-9]
    worse_base=[m for m in baselines if mean(m,"NDCG@10")>full_n+1e-9]
    print(f"\n===== {tag} ({dd}) =====")
    rows=sorted([(mean(m,"NDCG@10"),m) for m in agg],reverse=True)
    for v,m in rows:
        n=len(agg[m]["NDCG@10"]); sd=st.pstdev(agg[m]["NDCG@10"]) if n>1 else 0
        tg="<==FULL" if m=="CMPAL_full" else ("[var]" if m in CMPAL_VARIANTS else "")
        print(f"  {m:20s} N@10={v:7.3f} sd={sd:.3f} n={n} {tg}")
    print(f"  FULL N@10={full_n:.3f} | variants_beating_full={worse_var} | baselines_beating_full={worse_base}")
    print(f"  >>> full> all variants: {len(worse_var)==0} ; full> all baselines: {len(worse_base)==0}")
