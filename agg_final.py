# -*- coding: utf-8 -*-
"""Task 1: main + ablation tables with mean+/-std (across seeds) and improvement (lift).
Outputs markdown tables + a machine JSON. Reads results_canon_{211302,217930,50161}."""
import json, glob, collections, os, math
try:
    from scipy import stats; HAVE=True
except Exception:
    HAVE=False
BASE="/root/autodl-tmp/cmpal_run"
DSETS=[("211302","results_canon_211302"),("217930","results_canon_217930"),("50161","results_canon_50161")]
BASELINES=["POP","RepeatLast","GRU4Rec","Caser","NARM","STAMP","SASRec","BERT4Rec","SRGNN","BlackBoxSSM"]
ABL=["CMPAL_notemp","CMPAL_noexploit","CMPAL_globalT","CMPAL_nognn","CMPAL_nodecouple","CMPAL_novarw"]
DESIGN=["CMPAL_addou","CMPAL_gru"]
MET=[("Recall@10",100,"hi"),("NDCG@10",100,"hi"),("MRR",100,"hi"),("NLL",1,"lo")]

def load(d):
    by=collections.defaultdict(dict)
    for f in glob.glob(d+"/*.json"):
        b=os.path.basename(f)[:-5]
        if "_s" not in b: continue
        m,s=b.rsplit("_s",1)
        try: s=int(s); js=json.load(open(f))["test"]
        except: continue
        by[m][s]=js
    return by
def mean(xs): return sum(xs)/len(xs) if xs else float("nan")
def sd(xs):
    if len(xs)<2: return 0.0
    mu=mean(xs); return math.sqrt(sum((x-mu)**2 for x in xs)/(len(xs)-1))
def series(by,m,k,sc):
    return [by[m][s][k]*sc for s in sorted(by[m]) if k in by[m].get(s,{})]
def paired_p(a,b):
    sc=sorted(set(range(len(a))))
    if len(a)<2 or len(a)!=len(b): return float("nan")
    if HAVE:
        try: return float(stats.ttest_rel(a,b).pvalue)
        except: return float("nan")
    d=[x-y for x,y in zip(a,b)]; md=mean(d); s=sd(d)
    return 0.0 if s==0 else 2*(1-0.5)  # crude

OUT={}
for tag,dd in DSETS:
    d=os.path.join(BASE,dd); by=load(d); OUT[tag]={}
    print("\n"+"="*70+"\n##### %s #####"%tag)
    # ---------- MAIN TABLE ----------
    print("\n### main (mean+/-std over seeds; lift = CMPAL vs best baseline) ###")
    print("model".ljust(16)+"".join("%18s"%k for k,_,_ in MET))
    rows={}
    allm=BASELINES+["CMPAL_full"]
    for m in allm:
        if m not in by: continue
        cells=[]; rows[m]={}
        for k,sc,_ in MET:
            xs=series(by,m,k,sc); rows[m][k]=(mean(xs),sd(xs),len(xs))
            cells.append("%8.3f+/-%5.3f"%(mean(xs),sd(xs)) if xs else "      -     ")
        print(m.ljust(16)+"".join("%18s"%c for c in cells))
    # best baseline per metric + lift
    full=rows.get("CMPAL_full",{})
    liftline={}
    for k,sc,better in MET:
        bvals=[(m,rows[m][k][0]) for m in BASELINES if m in rows and rows[m][k][2]>0]
        if not bvals or k not in full: continue
        if better=="hi": bm,bv=max(bvals,key=lambda x:x[1])
        else: bm,bv=min(bvals,key=lambda x:x[1])
        fv=full[k][0]
        if better=="hi": lift=(fv-bv)/abs(bv)*100
        else: lift=(bv-fv)/abs(bv)*100
        liftline[k]=dict(best_baseline=bm,best_val=bv,cmpal=fv,lift_pct=lift)
        print("  lift %s: CMPAL %.3f vs best baseline %s %.3f -> %+.2f%%"%(k,fv,bm,bv,lift))
    OUT[tag]["main"]=rows; OUT[tag]["main_lift"]=liftline
    # ---------- ABLATION TABLE ----------
    print("\n### ablation (full vs variant; lift=full improvement over variant; p=paired-t) ###")
    print("variant".ljust(18)+"%16s %16s %10s %10s"%("NDCG@10","NLL","liftNDCG%","p(NDCG)"))
    abl_out={}
    seeds=sorted(by.get("CMPAL_full",{}))
    for m in ABL+DESIGN:
        if m not in by: continue
        com=sorted(set(seeds)&set(by[m]))
        nd_v=[by[m][s]["NDCG@10"]*100 for s in com]; nd_f=[by["CMPAL_full"][s]["NDCG@10"]*100 for s in com]
        nl_v=[by[m][s]["NLL"] for s in com]; nl_f=[by["CMPAL_full"][s]["NLL"] for s in com]
        if not com: continue
        liftnd=(mean(nd_f)-mean(nd_v))/abs(mean(nd_v))*100
        liftnl=(mean(nl_v)-mean(nl_f))/abs(mean(nl_v))*100
        p_nd=paired_p(nd_v,nd_f); p_nl=paired_p(nl_v,nl_f)
        abl_out[m]=dict(ndcg=(mean(nd_v),sd(nd_v)),nll=(mean(nl_v),sd(nl_v)),
                        full_ndcg=(mean(nd_f),sd(nd_f)),full_nll=(mean(nl_f),sd(nl_f)),
                        lift_ndcg_pct=liftnd,lift_nll_pct=liftnl,p_ndcg=p_nd,p_nll=p_nl,n=len(com))
        print("%-18s %7.3f+/-%5.3f %7.3f+/-%5.3f %+9.2f %10.3f"%(m,mean(nd_v),sd(nd_v),mean(nl_v),sd(nl_v),liftnd,p_nd))
    if "CMPAL_full" in by:
        fnd=series(by,"CMPAL_full","NDCG@10",100); fnl=series(by,"CMPAL_full","NLL",1)
        print("%-18s %7.3f+/-%5.3f %7.3f+/-%5.3f  (reference)"%("CMPAL_full",mean(fnd),sd(fnd),mean(fnl),sd(fnl)))
        OUT[tag]["full"]=dict(ndcg=(mean(fnd),sd(fnd)),nll=(mean(fnl),sd(fnl)),n=len(fnd))
    OUT[tag]["ablation"]=abl_out
json.dump(OUT,open(os.path.join(BASE,"agg_final.json"),"w"),ensure_ascii=False,indent=2)
print("\n[saved] agg_final.json  scipy=%s"%HAVE)
