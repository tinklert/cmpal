# -*- coding: utf-8 -*-
"""Parse results_sens/*.json into compact grids for H1(lr x dropout), H2(lam_phi x lam_ou), H3(K x lr)."""
import json, glob, os, re, collections
BASE="/root/autodl-tmp/cmpal_run/results_sens"
def val(f,k="NDCG@10",sc=100):
    try: return json.load(open(f))["test"][k]*sc
    except: return None
out={"H1":{},"H2":{},"H3":{}}
# H1_lr0.001_do0.2.json
for f in glob.glob(BASE+"/H1_*.json"):
    m=re.search(r"H1_lr([0-9.]+)_do([0-9.]+)\.json",os.path.basename(f))
    if not m: continue
    out["H1"][f"{m.group(1)}|{m.group(2)}"]={"lr":float(m.group(1)),"dropout":float(m.group(2)),
        "ndcg":val(f,"NDCG@10",100),"nll":val(f,"NLL",1)}
for f in glob.glob(BASE+"/H2_*.json"):
    m=re.search(r"H2_lp([0-9.eE-]+)_lo([0-9.eE-]+)\.json",os.path.basename(f))
    if not m: continue
    out["H2"][f"{m.group(1)}|{m.group(2)}"]={"lam_phi":float(m.group(1)),"lam_ou":float(m.group(2)),
        "ndcg":val(f,"NDCG@10",100),"nll":val(f,"NLL",1)}
for f in glob.glob(BASE+"/H3_*.json"):
    m=re.search(r"H3_K(\d+)_lr([0-9.]+)\.json",os.path.basename(f))
    if not m: continue
    out["H3"][f"{m.group(1)}|{m.group(2)}"]={"K":int(m.group(1)),"lr":float(m.group(2)),
        "ndcg":val(f,"NDCG@10",100),"nll":val(f,"NLL",1)}
for h in out:
    vals=[c["ndcg"] for c in out[h].values() if c["ndcg"] is not None]
    print(h,"cells=%d"%len(out[h]),"ndcg range %.3f-%.3f"%(min(vals),max(vals)) if vals else "none")
json.dump(out,open("/root/autodl-tmp/cmpal_run/sens_summary.json","w"),indent=2)
print("[saved] sens_summary.json")
