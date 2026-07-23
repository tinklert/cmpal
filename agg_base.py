import json,glob,collections,statistics as st,os
BASE="/root/autodl-tmp/cmpal_run"
CMPAL={"CMPAL_full","CMPAL_addou","CMPAL_nodecouple","CMPAL_noexploit","CMPAL_nognn","CMPAL_globalT","CMPAL_notemp","CMPAL_novarw","CMPAL_gru"}
for tag,dd in (("217930","results_canon_217930"),("211302","results_canon_211302"),("50161","results_canon_50161")):
    d=os.path.join(BASE,dd)
    if not os.path.isdir(d): continue
    agg=collections.defaultdict(list)
    for f in glob.glob(d+"/*.json"):
        m=os.path.basename(f).rsplit("_s",1)[0]
        try: agg[m].append(json.load(open(f))["test"]["NDCG@10"]*100)
        except: pass
    if "CMPAL_full" not in agg: continue
    full=st.mean(agg["CMPAL_full"])
    bl={k:st.mean(v) for k,v in agg.items() if k not in CMPAL}
    beat=[k for k,v in bl.items() if v>full]
    best=max(bl.items(),key=lambda x:x[1]) if bl else ("-",0)
    print("%s: full=%.3f best_baseline=%s(%.3f) full>all_baselines=%s %s"%(tag,full,best[0],best[1],len(beat)==0,beat))
