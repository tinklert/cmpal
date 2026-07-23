import json,glob,collections,statistics as st,os
BASE="/root/autodl-tmp/cmpal_run"
CMPAL={"CMPAL_full","CMPAL_addou","CMPAL_nodecouple","CMPAL_noexploit","CMPAL_nognn","CMPAL_globalT","CMPAL_notemp","CMPAL_novarw","CMPAL_gru"}
MET=["Recall@10","NDCG@10","NDCG@20","MRR","NLL"]
def m100(k): return 1 if k=="NLL" else 100
for tag,dd in (("211302","results_canon_211302"),("217930","results_canon_217930"),("50161","results_canon_50161")):
    d=os.path.join(BASE,dd); agg=collections.defaultdict(lambda:collections.defaultdict(list))
    for f in glob.glob(d+"/*.json"):
        m=os.path.basename(f).rsplit("_s",1)[0]
        try: js=json.load(open(f))["test"]
        except: continue
        for k in MET:
            if k in js: agg[m][k].append(js[k]*m100(k))
    print("\n##### %s #####"%tag)
    def cell(m,k): return "%7.3f"%st.mean(agg[m][k]) if agg[m][k] else "   -   "
    def row(m): return m.ljust(20)+" ".join(cell(m,k) for k in MET)
    print("model".ljust(20)+" ".join("%7s"%k for k in MET))
    for m in sorted(k for k in agg if k not in CMPAL): print(row(m))
    print("  -- CMPAL --")
    for m in ["CMPAL_full"]+sorted(k for k in CMPAL if k!="CMPAL_full"):
        if m in agg: print(row(m))
