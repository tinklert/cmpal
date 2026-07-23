# -*- coding: utf-8 -*-
"""Robustness module-replacement: per dataset, 3 modules x (canonical + 3 alternatives).
full/gru/globalT/noexploit reused from results_canon_*, new variants from results_robust_*.
Reports mean+/-std NDCG@10 & NLL, drop vs full (delta, %), paired-t p. Verifies replacements degrade."""
import json, glob, os, math, collections
try:
    from scipy import stats; HAVE=True
except Exception: HAVE=False
BASE="/root/autodl-tmp/cmpal_run"
DS=[("211302","results_canon_211302","results_robust_211302"),
    ("217930","results_canon_217930","results_robust_217930")]
MODULES={
 "M1_encoder(主干)":[("CMPAL_full","Transformer*"),("CMPAL_gru","GRU"),("CMPAL_lstm","LSTM"),("CMPAL_tcn","TCN")],
 "M2_choice(温度/选择头)":[("CMPAL_full","逐轴Gibbs温度*"),("CMPAL_globalT","全局单一T"),("CMPAL_fixedT","固定T=1(余弦)"),("CMPAL_mlp","MLP打分")],
 "M3_exploit(利用通道)":[("CMPAL_full","温度门控计数*"),("CMPAL_noexploit","去利用"),("CMPAL_expfixed","无门控固定权重"),("CMPAL_explast","仅末项")],
}
def load(*dirs):
    by=collections.defaultdict(dict)
    for d in dirs:
        for f in glob.glob(os.path.join(BASE,d,"*.json")):
            b=os.path.basename(f)[:-5]
            if "_s" not in b: continue
            m,s=b.rsplit("_s",1)
            try: s=int(s); by[m][s]=json.load(open(f))["test"]
            except: pass
    return by
def mean(x): return sum(x)/len(x) if x else float("nan")
def sd(x):
    if len(x)<2: return 0.0
    mu=mean(x); return math.sqrt(sum((v-mu)**2 for v in x)/(len(x)-1))
def pval(a,b):
    if len(a)<2 or len(a)!=len(b): return float("nan")
    if HAVE:
        try: return float(stats.ttest_rel(a,b).pvalue)
        except: return float("nan")
    return float("nan")
OUT={}
for tag,cdir,rdir in DS:
    by=load(cdir,rdir); OUT[tag]={}
    print("\n========== %s =========="%tag)
    seeds=sorted(by.get("CMPAL_full",{}))[:3]  # 3 seeds for robustness (new variants have s0-2)
    for mod,variants in MODULES.items():
        print("\n[%s]"%mod)
        OUT[tag][mod]=[]
        fnd=[by["CMPAL_full"][s]["NDCG@10"]*100 for s in seeds if s in by.get("CMPAL_full",{})]
        for mname,label in variants:
            if mname not in by: print("  %-26s MISSING"%label); continue
            com=sorted(set(seeds)&set(by[mname]))
            nd=[by[mname][s]["NDCG@10"]*100 for s in com]; nl=[by[mname][s]["NLL"] for s in com]
            ndf=[by["CMPAL_full"][s]["NDCG@10"]*100 for s in com]
            d=mean(nd)-mean(ndf); dpct=d/abs(mean(ndf))*100 if ndf else 0
            p=pval(nd,ndf) if mname!="CMPAL_full" else float("nan")
            tagm="(canonical)" if mname=="CMPAL_full" else ("DROP" if d<0 else "up")
            print("  %-26s NDCG=%6.3f+/-%5.3f  NLL=%6.3f  d=%+6.3f(%+5.1f%%) p=%.3f %s"%(label,mean(nd),sd(nd),mean(nl),d,dpct,p,tagm))
            OUT[tag][mod].append(dict(model=mname,label=label,ndcg=mean(nd),ndcg_sd=sd(nd),nll=mean(nl),
                                      delta=d,delta_pct=dpct,p=p,n=len(com),is_full=mname=="CMPAL_full"))
json.dump(OUT,open(os.path.join(BASE,"robust_summary.json"),"w"),ensure_ascii=False,indent=2)
print("\n[saved] robust_summary.json scipy=%s"%HAVE)
